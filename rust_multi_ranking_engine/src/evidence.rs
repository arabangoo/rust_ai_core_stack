//! 결과와 탈락 사유, 그리고 감사 출력.
//!
//! 조용히 사라지는 후보가 없다. 모든 후보는 결과에 들어가거나 사유와 함께 기록되거나
//! 둘 중 하나다. 중간은 없다. 탈락 사유 출력은 부가 기능이 아니라 이 엔진이 규제
//! 도메인에서 쓰일 수 있는 최소 요건이다.
//!
//! # 감사 JSON 스키마
//!
//! 모든 JSON 덩어리의 첫 키는 `schema_version` 이다. 지금 값은 [`AUDIT_SCHEMA_VERSION`] 이다.
//! 버전 2 부터 후보 식별자는 문자열 하나가 아니라 `{"type":"num","value":"42"}` 또는
//! `{"type":"text","value":"doc-1"}` 모양이다. 숫자 식별자 `1` 과 문자열 식별자 `"1"` 이
//! 같은 출력으로 뭉개지지 않게 하려는 것이고, 숫자를 문자열로 싣는 것은 64비트 정수가
//! 자바스크립트 숫자에서 잘리지 않게 하려는 것이다.

use std::fmt::Write as _;

use crate::budget::BudgetTrace;
use crate::candidate::CandidateId;
use crate::constraint::ConstraintId;
use crate::engine::AdmissionPolicy;
use crate::fuse::{FusionInput, FusionTrace, MissingPolicy};
use crate::score::{ScoreSet, ScorerId};

/// 감사 JSON 의 스키마 버전. 0.1 은 1 이었다(필드 없음).
pub const AUDIT_SCHEMA_VERSION: u32 = 2;

/// 최종 결과 하나. 왜 이 순위인지 재현 가능해야 한다.
#[derive(Clone, Debug)]
pub struct Ranked<C> {
    /// 골라진 후보.
    pub candidate: C,
    /// 1 부터 시작하는 순위.
    pub rank: u32,
    /// 융합 점수.
    pub fused: f32,
    /// 융합 전 원본 점수.
    pub scores: ScoreSet,
    /// 어떻게 합쳤는가.
    pub fusion: FusionTrace,
    /// 이 후보가 통과한 집합 제약들.
    ///
    /// 설계서의 `Ranked` 에는 없었지만 감사 출력 예시가
    /// `"constraints": { "max_per_source": "pass" }` 를 요구하므로 근거를 실어 둔다.
    pub constraints: Vec<ConstraintId>,
}

impl<C> Ranked<C> {
    /// 감사 출력용 JSON 한 덩어리.
    ///
    /// 의존성 없이 직접 쓴다. 유한하지 않은 값은 `null` 이 된다.
    pub fn to_json(&self, id: &CandidateId) -> String {
        let mut s = String::with_capacity(256);
        s.push('{');
        write!(s, "\"schema_version\":{AUDIT_SCHEMA_VERSION}").ok();
        write!(s, ",\"candidate\":{}", json_candidate(id)).ok();
        write!(s, ",\"rank\":{}", self.rank).ok();
        write!(s, ",\"fused\":{}", json_f32(self.fused)).ok();

        s.push_str(",\"scores\":{");
        for (i, (name, value)) in self.scores.iter().enumerate() {
            if i > 0 {
                s.push(',');
            }
            write!(
                s,
                "{}:{}",
                json_string(name.as_str()),
                value.map_or_else(|| "null".to_string(), json_f32)
            )
            .ok();
        }
        s.push('}');

        write!(
            s,
            ",\"missing_policy\":{}",
            json_string(missing_policy_name(self.fusion.missing))
        )
        .ok();

        write!(
            s,
            ",\"fusion\":{{\"method\":{}",
            json_string(self.fusion.method.name())
        )
        .ok();
        if let Some(k) = self.fusion.k {
            write!(s, ",\"k\":{}", json_f32(k)).ok();
        }
        s.push_str(",\"terms\":[");
        for (i, t) in self.fusion.terms.iter().enumerate() {
            if i > 0 {
                s.push(',');
            }
            write!(
                s,
                "{{\"scorer\":{},\"input\":{},\"weight\":{},\"contribution\":{}",
                json_string(t.scorer.as_str()),
                json_fusion_input(t.input),
                json_f32(t.weight),
                json_f32(t.contribution)
            )
            .ok();
            // 축이 기본값과 다른 k 를 썼을 때만 싣는다.
            if let Some(k) = t.k.filter(|k| Some(*k) != self.fusion.k) {
                write!(s, ",\"k\":{}", json_f32(k)).ok();
            }
            s.push('}');
        }
        s.push_str("]}");

        s.push_str(",\"constraints\":{");
        for (i, c) in self.constraints.iter().enumerate() {
            if i > 0 {
                s.push(',');
            }
            write!(s, "{}:\"pass\"", json_string(c.as_str())).ok();
        }
        s.push('}');

        s.push('}');
        s
    }
}

/// 떨어진 후보.
#[derive(Clone, Debug)]
pub struct Rejected<C> {
    /// 떨어진 후보.
    pub candidate: C,
    /// 왜 떨어졌는가.
    pub reason: RejectReason,
    /// 융합까지 갔다면 그 점수. 1단계에서 떨어졌으면 `None`.
    pub fused: Option<f32>,
}

impl<C> Rejected<C> {
    /// 감사 출력용 JSON 한 덩어리.
    pub fn to_json(&self, id: &CandidateId) -> String {
        let mut s = String::with_capacity(128);
        s.push('{');
        write!(s, "\"schema_version\":{AUDIT_SCHEMA_VERSION}").ok();
        write!(s, ",\"candidate\":{}", json_candidate(id)).ok();
        write!(s, ",\"reason\":{}", self.reason.to_json()).ok();
        write!(
            s,
            ",\"fused\":{}",
            self.fused.map_or_else(|| "null".to_string(), json_f32)
        )
        .ok();
        s.push('}');
        s
    }
}

/// 후보가 떨어진 이유.
#[derive(Clone, PartialEq, Eq, Debug)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum RejectReason {
    /// 채점기가 값을 내지 못했다. 0 점과 다르다.
    NotScored(ScorerId),
    /// 단항 제약에 걸렸다.
    UnaryConstraint(ConstraintId),
    /// 집합 제약 때문에 자리를 못 얻었다.
    SetConstraint(ConstraintId),
    /// 점수가 문턱 아래다.
    BelowThreshold,
    /// 더 높은 후보에게 밀렸다.
    Outranked,
    /// 1단계 풀에 들지 못했다.
    OutOfPool,
}

impl RejectReason {
    /// 사유의 종류 이름. 개수 집계의 키다.
    pub fn kind(&self) -> &'static str {
        match self {
            RejectReason::NotScored(_) => "not_scored",
            RejectReason::UnaryConstraint(_) => "unary_constraint",
            RejectReason::SetConstraint(_) => "set_constraint",
            RejectReason::BelowThreshold => "below_threshold",
            RejectReason::Outranked => "outranked",
            RejectReason::OutOfPool => "out_of_pool",
        }
    }

    fn to_json(&self) -> String {
        match self {
            RejectReason::NotScored(id) => format!(
                "{{\"kind\":\"not_scored\",\"scorer\":{}}}",
                json_string(id.as_str())
            ),
            RejectReason::UnaryConstraint(id) => format!(
                "{{\"kind\":\"unary_constraint\",\"constraint\":{}}}",
                json_string(id.as_str())
            ),
            RejectReason::SetConstraint(id) => format!(
                "{{\"kind\":\"set_constraint\",\"constraint\":{}}}",
                json_string(id.as_str())
            ),
            other => format!("{{\"kind\":\"{}\"}}", other.kind()),
        }
    }
}

/// 탈락 후보를 얼마나 보관할지.
///
/// # 설계서에서 달라진 점
///
/// 설계서는 "모든 후보는 결과에 들어가거나 사유와 함께 기록된다"고 적었고 다른 자리에서는
/// "후보를 전부 메모리에 올리지 않는 것"이 더 중요하다고 적었다. 후보가 1,000만이면
/// 둘은 그대로 충돌한다.
///
/// 그래서 **개수는 언제나 정확히 세고**(그래서 완전성 불변식은 규모와 무관하게
/// 성립한다) 상세를 얼마나 남길지만 고를 수 있게 했다.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum Rejections {
    /// 전부 보관한다. 규제 도메인과 소규모 입력의 기본값.
    #[default]
    Keep,
    /// 개수만 센다. 후보가 아주 많을 때.
    Count,
    /// 처음 만난 `n` 건만 보관하고 나머지는 센다.
    Sample(usize),
}

/// 사유별 탈락 개수. 보관 정책과 무관하게 언제나 정확하다.
#[derive(Clone, PartialEq, Eq, Debug, Default)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct RejectCounts {
    /// 채점기가 값을 내지 못해 떨어진 수.
    pub not_scored: u64,
    /// 단항 제약에 걸린 수.
    pub unary_constraint: u64,
    /// 집합 제약 때문에 자리를 못 얻은 수.
    pub set_constraint: u64,
    /// 문턱 아래로 떨어진 수.
    pub below_threshold: u64,
    /// 더 높은 후보에게 밀린 수.
    pub outranked: u64,
    /// 1단계 풀에 못 든 수.
    pub out_of_pool: u64,
}

impl RejectCounts {
    /// 사유 하나를 더 센다.
    pub fn record(&mut self, reason: &RejectReason) {
        match reason {
            RejectReason::NotScored(_) => self.not_scored += 1,
            RejectReason::UnaryConstraint(_) => self.unary_constraint += 1,
            RejectReason::SetConstraint(_) => self.set_constraint += 1,
            RejectReason::BelowThreshold => self.below_threshold += 1,
            RejectReason::Outranked => self.outranked += 1,
            RejectReason::OutOfPool => self.out_of_pool += 1,
        }
    }

    /// 전체 탈락 수.
    pub fn total(&self) -> u64 {
        self.not_scored
            + self.unary_constraint
            + self.set_constraint
            + self.below_threshold
            + self.outranked
            + self.out_of_pool
    }
}

/// 마지막 자리를 다툰 두 값의 차와 그 값이 왜 없는지.
#[derive(Clone, Copy, PartialEq, Debug)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[non_exhaustive]
pub enum CutMargin {
    /// 마지막으로 고른 것의 값에서 그 자리를 실제로 다툰 후보 중 가장 높은 값을 뺀 것.
    Margin(f32),
    /// 고른 것은 있는데 그 자리를 다툰 후보가 없었다(남은 후보가 없거나 전부 제약에 막힘).
    NoRunnerUp,
    /// 배낭형 예산에서 비율 탐욕이 아닌 갈래가 이겼다. 한 줄로 그은 절단선이 없다.
    NoCutLine,
    /// 아무것도 고르지 않았다.
    NothingSelected,
}

impl CutMargin {
    /// 차가 있으면 그 값.
    pub fn value(&self) -> Option<f32> {
        match self {
            CutMargin::Margin(v) => Some(*v),
            _ => None,
        }
    }

    /// 감사 출력에 쓰이는 상태 이름.
    pub fn name(&self) -> &'static str {
        match self {
            CutMargin::Margin(_) => "margin",
            CutMargin::NoRunnerUp => "no_runner_up",
            CutMargin::NoCutLine => "no_cut_line",
            CutMargin::NothingSelected => "nothing_selected",
        }
    }
}

/// 보장 계수가 어느 정리에서 왔는가.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[non_exhaustive]
pub enum GuaranteeBasis {
    /// 근거가 없다. `exact` 는 거짓이고 `guarantee` 는 `None` 이다.
    None,
    /// 모듈러 목적함수와 매트로이드 하나 이하에서 탐욕이 정확하다(매트로이드 탐욕 정리).
    ModularMatroid,
    /// 그룹 할당량을 확장 가능 매트로이드로 다뤘다. El Halabi, Mitrović, Norouzi-Fard,
    /// Tardos, Tarnawski, Fair Submodular Maximization in Streaming and Distributed
    /// Settings, NeurIPS 2020, Lemma 4.1. 모듈러면 정확, 서브모듈러면 `1/2`.
    FairMatroid,
    /// 서브모듈러와 개수 제한. Nemhauser, Wolsey, Fisher (1978). `1 - 1/e`.
    Cardinality,
    /// 매트로이드 `p` 개의 교집합. Fisher, Nemhauser, Wolsey (1978). 모듈러 `1/p`,
    /// 서브모듈러 `1/(p+1)`.
    MatroidIntersection,
    /// 배낭형 예산 하나와 Greedy+Max. Avdiukhin, Yaroslavtsev, Zhou, "Bring Your Own
    /// Greedy"+Max, AISTATS 2020, Theorem 1.1. 단조 서브모듈러에서 `1/2`.
    KnapsackGreedyPlusMax,
    /// 배낭형 예산 하나와 1-Guess Greedy+. Feldman, Nutov, Shoham, Practical Budgeted
    /// Submodular Maximization(arXiv:2007.04937), Theorem 2. 단조 서브모듈러에서
    /// `(3 - ln 4) / (4 - ln 4)`, 약 0.6174.
    KnapsackOneGuess,
}

impl GuaranteeBasis {
    /// 감사 출력에 쓰이는 이름.
    pub fn name(&self) -> &'static str {
        match self {
            GuaranteeBasis::None => "none",
            GuaranteeBasis::ModularMatroid => "modular_matroid",
            GuaranteeBasis::FairMatroid => "fair_matroid",
            GuaranteeBasis::Cardinality => "cardinality",
            GuaranteeBasis::MatroidIntersection => "matroid_intersection",
            GuaranteeBasis::KnapsackGreedyPlusMax => "knapsack_greedy_plus_max",
            GuaranteeBasis::KnapsackOneGuess => "knapsack_one_guess",
        }
    }
}

/// 보장이 어느 범위에서 성립하는가.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[non_exhaustive]
pub enum GuaranteeScope {
    /// 1단계가 아무것도 밀어내지 않았다. 풀이 곧 단항 제약을 통과한 입력 전체다.
    FullInput,
    /// 1단계가 후보를 밀어냈다. 최적성과 계수는 풀 위에서만 성립한다.
    Pool,
}

impl GuaranteeScope {
    /// 감사 출력에 쓰이는 이름.
    pub fn name(&self) -> &'static str {
        match self {
            GuaranteeScope::FullInput => "full_input",
            GuaranteeScope::Pool => "pool",
        }
    }
}

/// 배낭형 예산에서 어느 갈래가 이겼는가.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[non_exhaustive]
pub enum KnapsackBranch {
    /// 비용 대비 이득 탐욕.
    Ratio,
    /// 비용을 무시한 이득 탐욕.
    Gain,
    /// 혼자 예산에 들어가는 것 중 이득이 가장 큰 하나.
    Single,
    /// 비율 탐욕의 중간 해 하나에 들어가는 것 중 이득이 가장 큰 하나를 붙인 것.
    GreedyPlusMax,
    /// 후보 하나를 먼저 넣고 Greedy+ 를 돌린 것. 시작 후보를 바꿔 가며 가장 좋은 것을 썼다.
    OneGuess,
}

impl KnapsackBranch {
    /// 감사 출력에 쓰이는 이름.
    pub fn name(&self) -> &'static str {
        match self {
            KnapsackBranch::Ratio => "ratio",
            KnapsackBranch::Gain => "gain",
            KnapsackBranch::Single => "single",
            KnapsackBranch::GreedyPlusMax => "greedy_plus_max",
            KnapsackBranch::OneGuess => "one_guess",
        }
    }
}

/// 실행 중에 관측한 전제 위반.
///
/// 보장 계수는 단조 서브모듈러 함수에서만 성립한다. 엔진은 그 성질을 증명하지 않고
/// 선언받지만, **계산하면서 본 값이 선언과 어긋나면** 계수를 싣지 않는다. 음수 이득은
/// 단조성 위반이고 유한하지 않은 이득은 비교 자체가 성립하지 않는다.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct AssumptionChecks {
    /// 음수 이득(융합 점수 + 한계 이득)을 본 횟수.
    pub negative_gain: u64,
    /// 유한하지 않은 이득을 본 횟수.
    pub non_finite_gain: u64,
    /// 목적함수가 스스로 전제 위반을 알렸는가([`SetObjective::assumptions_hold`](crate::SetObjective::assumptions_hold)).
    pub objective_flagged: bool,
}

impl AssumptionChecks {
    /// 관측한 범위에서 전제가 지켜졌는가.
    pub fn hold(&self) -> bool {
        self.negative_gain == 0 && self.non_finite_gain == 0 && !self.objective_flagged
    }
}

/// 선택이 어떤 성질을 가졌는가.
///
/// 조용히 부족한 답을 주는 대신 말한다.
#[derive(Clone, Copy, PartialEq, Debug)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[non_exhaustive]
pub struct Selection {
    /// 풀 위에서 탐욕이 최적이었는가.
    ///
    /// **엔진이 그렇게 선언받았다는 뜻이지 엔진이 증명했다는 뜻이 아니다.** 사용자가
    /// 직접 구현한 제약의 `is_matroid` 선언을 그대로 믿는다. 범위는 [`scope`](Self::scope) 가 말한다.
    pub exact: bool,
    /// 근사 보장 계수. `exact` 가 거짓일 때만 값이 있다.
    ///
    /// | 목적함수 | 제약 | 계수 | 근거 |
    /// | --- | --- | --- | --- |
    /// | 모듈러 | 매트로이드 1개 이하 | 정확 (`exact = true`) | 매트로이드 탐욕 |
    /// | 모듈러 | 그룹 할당량 1개, 다른 제약 없음 | 정확 (`exact = true`) | El Halabi 외 2020 |
    /// | 모듈러 | 매트로이드 `p` 개(할당량 포함) | `1/p` | Fisher 외 1978 |
    /// | 모듈러 | `Budget::Tokens`만 | `0.5` | Greedy+Max |
    /// | 서브모듈러 | 개수 제한만 | `1 - 1/e` (약 0.632) | Nemhauser 외 1978 |
    /// | 서브모듈러 | 매트로이드 1개(할당량 포함) | `0.5` | Fisher 외 1978 |
    /// | 서브모듈러 | 매트로이드 `p` 개 | `1/(p+1)` | Fisher 외 1978 |
    /// | 서브모듈러 | `Budget::Tokens`만 | `0.5` | Avdiukhin 외 2020 |
    /// | 모듈러, 서브모듈러 | `Budget::Tokens`만, `knapsack_one_guess` 를 켬 | 약 `0.6174` | Feldman 외 2020 |
    ///
    /// 위 표에 없는 조합(일반 비매트로이드 제약, 매트로이드와 배낭형의 혼합,
    /// 서브모듈러라고 선언되지 않은 목적함수, 술어 하한을 교체로 채운 경우)에는 계수를
    /// 주지 않는다. 실행 중 전제 위반을 관측해도([`assumptions`](Self::assumptions)) 주지 않는다.
    /// `CostBudget`을 일반 집합 제약으로 등록한 경우에도 계수를 주지 않는다.
    pub guarantee: Option<f32>,
    /// 계수 또는 정확성 선언의 근거.
    pub basis: GuaranteeBasis,
    /// 선언이 성립하는 범위.
    pub scope: GuaranteeScope,
    /// 실행 중에 관측한 전제 위반.
    pub assumptions: AssumptionChecks,
    /// 이번 실행의 인증 비율. `값 / 최적값의 상한` 이고, 실제 근사 비율은 이 값 이상이다.
    ///
    /// 상한은 단조 서브모듈러 성질에서 나온다. 개수 예산이면 탐욕의 중간 해 `S` 마다
    /// `f(S) + 선택 밖 후보의 한계 이득 상위 K 개 합` 을, 배낭형이면 `f(S) + 한계 이득을
    /// 밀도순으로 채운 분수 배낭` 을 계산해 가장 작은 것을 쓴다. 다른 집합 제약은 상한을
    /// 느슨하게 할 뿐 틀리게 하지 않는다. `exact` 가 참이면 1.0 이다.
    ///
    /// 목적함수가 서브모듈러로 선언되지 않았거나 전제 위반을 관측했으면 `None` 이다.
    /// 범위는 [`scope`](Self::scope) 와 같다.
    pub certified_ratio: Option<f32>,
    /// 배낭형 예산에서 이긴 갈래. 개수 예산이면 `None`.
    pub branch: Option<KnapsackBranch>,
    /// 다양성 문의 판정. 문을 달지 않았으면 `None`.
    pub diversity: Option<DiversityTrace>,
    /// 1단계가 남긴 풀의 크기.
    pub pool_size: u32,
    /// 풀을 다 쓰고도 K 를 못 채웠다. 참이면 풀 배수를 키워야 한다.
    pub pool_exhausted: bool,
    /// 마지막 자리를 다툰 두 값의 차.
    ///
    /// 거의 0 이면 그 선택은 흔들린다. **34 개를 골랐다는 것과 34 번째와 35 번째가
    /// 사실상 같았다는 것은 다른 사건이다.**
    ///
    /// 비교 대상은 **그 자리를 실제로 다툰 후보** 중 가장 높은 것이다. 마지막 하나를 뺀
    /// 집합을 기준으로 다시 판정하므로, 집합 제약에 막혀 애초에 자리를 다툰 적이 없는
    /// 후보는 여기 들어오지 않는다. 제약에 막힌 쪽의 규모는
    /// [`RejectCounts::set_constraint`] 가 따로 낸다.
    ///
    /// **잣대는 선택기가 실제로 쓴 기준이다.** 개수 예산이면 총 이득(융합 점수 + 목적함수의
    /// 한계 이득)이고 배낭형이면 비용 대비 이득이다.
    pub cut_margin: CutMargin,
}

impl Selection {
    /// 감사 출력용 JSON 한 덩어리.
    pub fn to_json(&self) -> String {
        let mut s = String::with_capacity(256);
        s.push('{');
        write!(s, "\"schema_version\":{AUDIT_SCHEMA_VERSION}").ok();
        write!(s, ",\"exact\":{}", self.exact).ok();
        write!(s, ",\"guarantee\":{}", json_opt(self.guarantee)).ok();
        write!(s, ",\"basis\":{}", json_string(self.basis.name())).ok();
        write!(s, ",\"scope\":{}", json_string(self.scope.name())).ok();
        write!(
            s,
            ",\"assumptions\":{{\"hold\":{},\"negative_gain\":{},\"non_finite_gain\":{},\"objective_flagged\":{}}}",
            self.assumptions.hold(),
            self.assumptions.negative_gain,
            self.assumptions.non_finite_gain,
            self.assumptions.objective_flagged
        )
        .ok();
        write!(s, ",\"certified_ratio\":{}", json_opt(self.certified_ratio)).ok();
        match self.branch {
            Some(b) => write!(s, ",\"branch\":{}", json_string(b.name())).ok(),
            None => write!(s, ",\"branch\":null").ok(),
        };
        match self.diversity {
            Some(d) => write!(
                s,
                ",\"diversity\":{{\"examined\":{},\"effective_distinct\":{},\"required\":{},\"applied\":{}}}",
                d.examined,
                json_f32(d.effective_distinct),
                json_f32(d.required),
                d.applied
            )
            .ok(),
            None => write!(s, ",\"diversity\":null").ok(),
        };
        write!(s, ",\"pool_size\":{}", self.pool_size).ok();
        write!(s, ",\"pool_exhausted\":{}", self.pool_exhausted).ok();
        write!(
            s,
            ",\"cut_margin\":{{\"state\":{},\"value\":{}}}",
            json_string(self.cut_margin.name()),
            json_opt(self.cut_margin.value())
        )
        .ok();
        s.push('}');
        s
    }
}

/// 다양성 문([`DiversityGate`](crate::DiversityGate))의 판정 기록.
#[derive(Clone, Copy, PartialEq, Debug)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct DiversityTrace {
    /// 융합 점수 상위 몇 개를 봤는가.
    pub examined: u32,
    /// 그것들이 사실상 몇 개의 서로 다른 후보인가(Vendi 점수). 1 이상 `examined` 이하.
    pub effective_distinct: f32,
    /// 다양화하지 않으려면 필요했던 수. 필요한 증거 수와 `examined` 중 작은 쪽이다.
    pub required: f32,
    /// 목적함수를 썼는가. 거짓이면 이 실행은 융합 점수만으로 골랐다.
    pub applied: bool,
}

/// 채점기 하나의 실행 기록.
#[derive(Clone, PartialEq, Debug)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct ScorerTrace {
    /// 어느 채점기인가.
    pub scorer: ScorerId,
    /// 몇 번 불렸는가.
    pub calls: u64,
    /// 값을 못 낸 횟수.
    pub missing: u64,
    /// 누적 소요 나노초. 싼 축은 후보 묶음마다 한 번 재므로 묶음을 도는 시간이 함께 든다.
    pub elapsed_nanos: u128,
}

/// 이번 실행이 어떻게 굴러갔는가.
#[derive(Clone, PartialEq, Debug)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct RunTrace {
    /// 1단계가 훑은 후보 수.
    pub input_count: u64,
    /// 1단계 유계 힙의 크기 상한 M.
    pub pool_capacity: u32,
    /// 1단계 절단에 쓴 승인 채점기. 하나의 축으로 잘랐을 때만 값이 있다. 값 기반 융합을
    /// 스트리밍으로 계산했거나 축마다 따로 잘랐거나 자르지 않았으면 `None`.
    pub admission_scorer: Option<ScorerId>,
    /// 1단계가 실제로 쓴 절단 정책. 지정하지 않았으면 엔진이 고른 값이 실린다.
    pub admission_policy: AdmissionPolicy,
    /// 주 절단에서는 밀려났지만 요구 조건의 예약 자리 덕분에 풀에 남은 후보 수.
    pub reserve_admitted: u32,
    /// 채점기가 낸 상한이 절단선에 못 미쳐 채점하지 않고 떨어뜨린 후보 수.
    /// [`Scorer::upper_bound`](crate::Scorer::upper_bound) 를 구현한 채점기가 없으면 0 이다.
    pub bound_skipped: u64,
    /// 채점기별 기록. 등록 순서대로다.
    pub scorers: Vec<ScorerTrace>,
    /// 예산을 어떻게 정했는가. 고정 K 였으면 `None`.
    pub budget: Option<BudgetTrace>,
}

/// 실행 결과 전부.
#[derive(Debug)]
#[non_exhaustive]
pub struct Outcome<C> {
    /// 골라진 것들. 순위 오름차순이다.
    pub ranked: Vec<Ranked<C>>,
    /// 떨어진 것들. 보관 정책이 정한 만큼만 들어 있다.
    pub rejected: Vec<Rejected<C>>,
    /// 사유별 탈락 개수. 보관 정책과 무관하게 언제나 정확하다.
    pub rejected_counts: RejectCounts,
    /// 선택의 성질.
    pub selection: Selection,
    /// 실행 기록.
    pub trace: RunTrace,
}

impl<C> Outcome<C> {
    /// 완전성 불변식. 결과 수와 탈락 수의 합이 입력 수와 같은가.
    pub fn is_complete(&self) -> bool {
        self.ranked.len() as u64 + self.rejected_counts.total() == self.trace.input_count
    }
}

fn missing_policy_name(p: MissingPolicy) -> &'static str {
    match p {
        MissingPolicy::Skip => "skip",
        MissingPolicy::Impute(_) => "impute",
        MissingPolicy::Reject => "reject",
    }
}

fn json_fusion_input(input: FusionInput) -> String {
    match input {
        FusionInput::Value(v) => format!("{{\"kind\":\"value\",\"value\":{}}}", json_f32(v)),
        FusionInput::Rank(r) => format!("{{\"kind\":\"rank\",\"rank\":{r}}}"),
        FusionInput::TiedRank { first, last } => {
            format!("{{\"kind\":\"tied_rank\",\"first\":{first},\"last\":{last}}}")
        }
        FusionInput::Normalized {
            raw,
            value,
            method,
            imputed,
        } => format!(
            "{{\"kind\":\"normalized\",\"value\":{},\"raw\":{},\"method\":\"{}\",\"imputed\":{imputed}}}",
            json_f32(value),
            json_f32(raw),
            method.name()
        ),
        FusionInput::Imputed(v) => format!("{{\"kind\":\"imputed\",\"value\":{}}}", json_f32(v)),
        FusionInput::Skipped => "{\"kind\":\"skipped\"}".to_string(),
    }
}

/// 후보 식별자를 타입이 남는 모양으로 낸다.
fn json_candidate(id: &CandidateId) -> String {
    match id {
        CandidateId::Num(v) => format!("{{\"type\":\"num\",\"value\":\"{v}\"}}"),
        CandidateId::Text(v) => format!("{{\"type\":\"text\",\"value\":{}}}", json_string(v)),
    }
}

fn json_opt(v: Option<f32>) -> String {
    v.map_or_else(|| "null".to_string(), json_f32)
}

/// 유한하지 않은 값은 JSON 이 표현하지 못하므로 `null` 로 낸다.
fn json_f32(v: f32) -> String {
    if v.is_finite() {
        let s = format!("{v}");
        // 정수로 찍히면 JSON 에서 정수형으로 읽히므로 소수점을 붙여 둔다.
        if s.contains('.') || s.contains('e') || s.contains('E') {
            s
        } else {
            format!("{s}.0")
        }
    } else {
        "null".to_string()
    }
}

/// JSON 문자열 리터럴로 감싼다. 제어문자까지 이스케이프한다.
fn json_string(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 2);
    out.push('"');
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                write!(out, "\\u{:04x}", c as u32).ok();
            }
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fuse::{FusionMethod, FusionTerm};

    #[test]
    fn json_escapes_quotes_and_control_characters() {
        assert_eq!(json_string("a\"b"), "\"a\\\"b\"");
        assert_eq!(json_string("a\nb"), "\"a\\nb\"");
        assert_eq!(json_string("a\u{1}b"), "\"a\\u0001b\"");
    }

    #[test]
    fn non_finite_scores_become_null() {
        assert_eq!(json_f32(f32::NAN), "null");
        assert_eq!(json_f32(f32::INFINITY), "null");
        assert_eq!(json_f32(1.0), "1.0");
        assert_eq!(json_f32(0.5), "0.5");
    }

    #[test]
    fn a_ranked_row_carries_the_missing_axis_and_its_policy() {
        let ranked = Ranked {
            candidate: (),
            rank: 3,
            fused: 0.913,
            scores: ScoreSet::new(vec![
                (ScorerId::new("semantic"), Some(0.94)),
                (ScorerId::new("recency"), None),
            ]),
            fusion: FusionTrace {
                method: FusionMethod::Rrf,
                k: Some(60.0),
                missing: MissingPolicy::Skip,
                terms: vec![FusionTerm {
                    scorer: ScorerId::new("semantic"),
                    input: FusionInput::Rank(1),
                    weight: 1.0,
                    contribution: 0.016_393,
                    k: Some(60.0),
                }],
            },
            constraints: vec![ConstraintId::new("max_per_source")],
        };

        let json = ranked.to_json(&CandidateId::text("doc-3141"));
        assert!(json.starts_with("{\"schema_version\":2,"));
        assert!(json.contains("\"candidate\":{\"type\":\"text\",\"value\":\"doc-3141\"}"));
        assert!(json.contains("\"recency\":null"));
        assert!(json.contains("\"missing_policy\":\"skip\""));
        assert!(json.contains("\"method\":\"rrf\""));
        assert!(json.contains("\"max_per_source\":\"pass\""));
    }

    #[test]
    fn numeric_and_text_identifiers_do_not_collapse() {
        assert_eq!(
            json_candidate(&CandidateId::num(1)),
            "{\"type\":\"num\",\"value\":\"1\"}"
        );
        assert_eq!(
            json_candidate(&CandidateId::text("1")),
            "{\"type\":\"text\",\"value\":\"1\"}"
        );
        // u64 최댓값도 잘리지 않고 문자열로 그대로 남는다.
        assert!(json_candidate(&CandidateId::num(u64::MAX)).contains("18446744073709551615"));
    }

    #[test]
    fn counts_stay_exact_whatever_the_retention_policy_is() {
        let mut counts = RejectCounts::default();
        counts.record(&RejectReason::OutOfPool);
        counts.record(&RejectReason::OutOfPool);
        counts.record(&RejectReason::Outranked);
        assert_eq!(counts.total(), 3);
        assert_eq!(counts.out_of_pool, 2);
    }
}
