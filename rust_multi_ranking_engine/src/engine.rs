//! 빌더와 오케스트레이션.
//!
//! 사용자가 만나는 표면은 여기 하나다. 채점기와 제약을 등록하고 융합·예산을 고른 뒤
//! [`Engine::run`] 을 부르면 두 단계가 순서대로 돈다.

use std::cell::Cell;
use std::time::Instant;

use crate::budget::{derive_budget, Budget, BudgetTrace, DEFAULT_MIN_FIT};
use crate::candidate::{Candidate, CandidateId};
use crate::constraint::{ConstraintId, GroupQuota, Requirement, SetConstraint, UnaryConstraint};
use crate::error::{Error, Result};
use crate::evidence::{
    AssumptionChecks, DiversityTrace, GuaranteeBasis, GuaranteeScope, Outcome, Ranked,
    RejectCounts, RejectReason, Rejected, Rejections, RunTrace, ScorerTrace, Selection,
};
use crate::fuse::{
    Fusion, FusionInput, FusionTerm, FusionTrace, MissingPolicy, PoolNorm, PoolStats,
};
use crate::objective::{DiversityGate, SetObjective};
use crate::score::{ScoreScale, ScoreSet, Scorer, ScorerCost, ScorerId};
use crate::select::{
    guarantee_of, BoundedBuffer, BoundedHeap, HeapPush, PoolEntry, Selector, Structure,
};

/// 1단계 풀 배수의 기본값. `M = K * 32`.
pub const DEFAULT_POOL_MULTIPLIER: u32 = 32;

/// 후보별 비용 함수. [`Budget::Tokens`] 예산이 쓴다.
type CostFn<C> = Box<dyn Fn(&C) -> u32 + Sync>;

struct ScorerMeta {
    id: ScorerId,
    scale: ScoreScale,
    cost: ScorerCost,
    has_bound: bool,
}

/// 1단계를 통과해 힙에 앉은 후보.
struct Staged<C> {
    candidate: C,
    id: CandidateId,
    scores: Vec<Option<f32>>,
}

/// 1단계 보관함의 한 칸. 이 후보를 붙들고 있는 힙의 수를 함께 센다.
struct Held<C> {
    staged: Staged<C>,
    /// 주 절단 힙 중 이 후보를 가진 수.
    main: u32,
    /// 요구 조건 예약 힙 중 이 후보를 가진 수.
    reserve: u32,
}

/// 1단계 절단을 어떻게 할 것인가.
///
/// 순위 융합은 순위를 입력으로 쓰고 순위는 풀이 있어야 나오므로, 1단계가 상위 `M` 개를
/// 무엇으로 자를지 따로 정해야 한다. 지정하지 않으면 순위 융합은 [`PerAxis`](Self::PerAxis),
/// 값 기반 융합은 [`StreamingFusion`](Self::StreamingFusion) 이 쓰인다.
#[derive(Clone, PartialEq, Debug)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[non_exhaustive]
pub enum AdmissionPolicy {
    /// 싼 축마다 따로 상위 `ceil(M / A)` 개를 남기고 그 합집합을 풀로 쓴다(`A` 는 싼 축의
    /// 수). 한 축에서만 뛰어난 후보도 풀에 남는다. 순위 융합의 기본값이다.
    PerAxis,
    /// 지정한 싼 채점기 하나의 값으로 자른다.
    Scorer(ScorerId),
    /// 등록된 첫 싼 채점기 하나로 자른다. 0.1 판의 순위 융합 기본 동작이다.
    FirstCheap,
    /// 싼 축들만으로 계산한 융합 값으로 자른다. 값 기반 융합의 기본값이다.
    StreamingFusion,
    /// 자르지 않는다. 입력 전부가 풀이 되고, 비싼 채점기도 전부에 돈다.
    All,
}

impl AdmissionPolicy {
    /// 감사 출력에 쓰는 이름.
    pub fn name(&self) -> &'static str {
        match self {
            AdmissionPolicy::PerAxis => "per_axis",
            AdmissionPolicy::Scorer(_) => "scorer",
            AdmissionPolicy::FirstCheap => "first_cheap",
            AdmissionPolicy::StreamingFusion => "streaming_fusion",
            AdmissionPolicy::All => "all",
        }
    }
}

/// 절단 힙 하나가 쓰는 키.
#[derive(Clone, Copy)]
enum Channel {
    /// 채점기 하나의 값.
    Axis(usize),
    /// 싼 축들만으로 계산한 융합 값.
    Streaming,
}

/// 다축 점수 융합과 제약 아래 상위 K 선택 엔진.
///
/// ```
/// use rust_multi_ranking_engine::{
///     Budget, Candidate, CandidateId, Engine, Fusion, ScoreScale, Scorer, ScorerCost, ScorerId,
/// };
///
/// struct Doc { id: u64, hits: f32 }
/// impl Candidate for Doc {
///     fn id(&self) -> CandidateId { CandidateId::num(self.id) }
/// }
///
/// struct Relevance;
/// impl Scorer<Doc> for Relevance {
///     fn id(&self) -> ScorerId { ScorerId::new("relevance") }
///     fn scale(&self) -> ScoreScale { ScoreScale::Unit }
///     fn cost(&self) -> ScorerCost { ScorerCost::Cheap }
///     fn score(&self, d: &Doc) -> Option<f32> { Some(d.hits) }
/// }
///
/// let out = Engine::new()
///     .scorer(Relevance)
///     .fuse(Fusion::weighted_sum())
///     .budget(Budget::TopK(2))
///     .run(vec![
///         Doc { id: 1, hits: 0.2 },
///         Doc { id: 2, hits: 0.9 },
///         Doc { id: 3, hits: 0.5 },
///     ])
///     .unwrap();
///
/// assert_eq!(out.ranked.len(), 2);
/// assert_eq!(out.ranked[0].candidate.id, 2);
/// assert!(out.is_complete());
/// ```
pub struct Engine<C> {
    scorers: Vec<Box<dyn Scorer<C>>>,
    meta: Vec<ScorerMeta>,
    unary: Vec<Box<dyn UnaryConstraint<C>>>,
    set_constraints: Vec<Box<dyn SetConstraint<C>>>,
    objective: Option<Box<dyn SetObjective<C>>>,
    gate: Option<DiversityGate<C>>,
    requirements: Vec<Requirement<C>>,
    quotas: Vec<GroupQuota<C>>,
    cost: Option<CostFn<C>>,
    fusion: Fusion,
    missing: MissingPolicy,
    budget: Budget,
    pool_norms: Vec<(ScorerId, PoolNorm)>,
    one_guess: bool,
    pool_multiplier: u32,
    admission: Option<AdmissionPolicy>,
    rejections: Rejections,
    threshold: Option<f32>,
    min_fit: f32,
}

impl<C> Default for Engine<C> {
    fn default() -> Self {
        Engine {
            scorers: Vec::new(),
            meta: Vec::new(),
            unary: Vec::new(),
            set_constraints: Vec::new(),
            objective: None,
            gate: None,
            requirements: Vec::new(),
            quotas: Vec::new(),
            cost: None,
            fusion: Fusion::default(),
            missing: MissingPolicy::default(),
            budget: Budget::default(),
            pool_norms: Vec::new(),
            one_guess: false,
            pool_multiplier: DEFAULT_POOL_MULTIPLIER,
            admission: None,
            rejections: Rejections::default(),
            threshold: None,
            min_fit: DEFAULT_MIN_FIT,
        }
    }
}

impl<C: Candidate + Sync> Engine<C> {
    /// 빈 엔진을 만든다.
    pub fn new() -> Self {
        Engine::default()
    }

    /// 채점기를 등록한다. 등록 순서가 융합 기록과 감사 출력의 축 순서다.
    pub fn scorer<S: Scorer<C> + 'static>(mut self, scorer: S) -> Self {
        self.meta.push(ScorerMeta {
            id: scorer.id(),
            scale: scorer.scale(),
            cost: scorer.cost(),
            has_bound: scorer.has_upper_bound(),
        });
        self.scorers.push(Box::new(scorer));
        self
    }

    /// 융합 방식을 고른다. 기본값은 관례 상수의 순위 융합이다.
    pub fn fuse(mut self, fusion: Fusion) -> Self {
        self.fusion = fusion;
        self
    }

    /// 한 축의 값을 2단계 풀의 분포로 고쳐서 융합에 넣는다. 값 기반 융합에서만 쓴다.
    ///
    /// 범위가 정해지지 않은 축([`ScoreScale::Unbounded`])도
    /// 이렇게 고치면 가중합과 최댓값 융합에 넣을 수 있다. 방법과 주의할 점은 [`PoolNorm`] 에 있다.
    ///
    /// 싼 축을 이렇게 고치면 1단계에서 값을 섞어 자를 수 없다. 풀이 정해지기 전에는 고친 값을
    /// 알 수 없기 때문이다. 그래서 기본 입장 정책이 축별 절단([`AdmissionPolicy::PerAxis`])으로
    /// 바뀌고, [`AdmissionPolicy::StreamingFusion`] 을 직접 고르면 설정 오류다.
    pub fn normalize_in_pool(mut self, scorer: impl Into<ScorerId>, norm: PoolNorm) -> Self {
        self.pool_norms.push((scorer.into(), norm));
        self
    }

    /// 값이 없는 축을 어떻게 다룰지 고른다. 기본값은 건너뛰기다.
    pub fn missing(mut self, policy: MissingPolicy) -> Self {
        self.missing = policy;
        self
    }

    /// 단항 제약을 건다. 1단계에서 채점보다 먼저 돈다.
    pub fn unary<U: UnaryConstraint<C> + 'static>(mut self, constraint: U) -> Self {
        self.unary.push(Box::new(constraint));
        self
    }

    /// 집합 제약을 건다.
    pub fn set_constraint<S: SetConstraint<C> + 'static>(mut self, constraint: S) -> Self {
        self.set_constraints.push(Box::new(constraint));
        self
    }

    /// 집합 목적함수를 건다. 총 이득은 융합 점수에 이 함수의 한계 이득을 더한 값이다.
    pub fn objective<O: SetObjective<C> + 'static>(mut self, objective: O) -> Self {
        self.objective = Some(Box::new(objective));
        self
    }

    /// 다양화가 필요한 풀에서만 목적함수를 쓰게 한다. [`objective`](Self::objective) 와 함께 쓴다.
    ///
    /// 융합 점수 상위 후보들이 이미 서로 충분히 다르면 목적함수를 끄고 융합 점수만으로
    /// 고른다. 판정 방법과 주의할 점은 [`DiversityGate`] 에 있다.
    pub fn diversity_gate(mut self, gate: DiversityGate<C>) -> Self {
        self.gate = Some(gate);
        self
    }

    /// 최종 집합이 만족해야 할 하한 조건을 건다.
    ///
    /// 탐욕이 고른 뒤 모자라면 교체로 채운다. 교체가 일어나면 최적성 선언과 보장 계수가
    /// 내려간다. 서로 겹치지 않는 그룹마다 하한을 두려면 [`quota`](Self::quota) 가 낫다.
    pub fn require(mut self, requirement: Requirement<C>) -> Self {
        self.requirements.push(requirement);
        self
    }

    /// 그룹 할당량을 건다. 후보를 서로 겹치지 않는 그룹으로 나누고 그룹마다 하한을 둔다.
    ///
    /// 할당량이 하나뿐이고 술어 하한과 배낭형 예산이 없으면, 탐욕이 처음부터 하한을 채울 수
    /// 있는 후보만 받는다(확장 가능 탐욕, El Halabi 외 2020). 이 집합족은 매트로이드라서
    /// 모듈러 목적함수면 결과가 여전히 정확하다. 다른 조합에서는 술어 하한처럼 교체로 채운다.
    pub fn quota(mut self, quota: GroupQuota<C>) -> Self {
        self.quotas.push(quota);
        self
    }

    /// 몇 개를 고를지 정한다.
    pub fn budget(mut self, budget: Budget) -> Self {
        self.budget = budget;
        self
    }

    /// 후보별 비용. [`Budget::Tokens`] 를 쓸 때 필요하다.
    pub fn cost<F: Fn(&C) -> u32 + Sync + 'static>(mut self, cost: F) -> Self {
        self.cost = Some(Box::new(cost));
        self
    }

    /// 배낭형 예산에서 더 비싸고 더 좋은 탐색을 쓴다. [`Budget::Tokens`] 에서만 뜻이 있다.
    ///
    /// 풀의 후보를 하나씩 먼저 넣은 채로 비용 대비 이득 탐욕을 돌려 가장 좋은 것을 고른다
    /// (1-Guess Greedy+). 보장 계수가 `1/2` 에서
    /// [`GUARANTEE_KNAPSACK_ONE_GUESS`](crate::GUARANTEE_KNAPSACK_ONE_GUESS)(약 0.6174)로
    /// 오른다. 한계 이득 평가가 풀 크기의 제곱에 선택 개수를 곱한 만큼 들므로, 풀이 크거나
    /// 목적함수가 비싸면 풀 배수를 줄여서 쓴다. 기본 갈래들도 함께 돌려 더 좋은 쪽을 쓰므로
    /// 결과가 기본 설정보다 나빠지지 않는다.
    pub fn knapsack_one_guess(mut self, on: bool) -> Self {
        self.one_guess = on;
        self
    }

    /// 1단계 풀 배수. `M = K * multiplier` 다. 기본값은 32.
    pub fn pool_multiplier(mut self, multiplier: u32) -> Self {
        self.pool_multiplier = multiplier;
        self
    }

    /// 1단계 절단에 쓸 승인 채점기 하나를 지정한다.
    /// [`admission_policy`](Self::admission_policy)`(AdmissionPolicy::Scorer(id))` 와 같다.
    pub fn admission(mut self, scorer: impl Into<ScorerId>) -> Self {
        self.admission = Some(AdmissionPolicy::Scorer(scorer.into()));
        self
    }

    /// 1단계 절단 정책을 고른다. 기본값은 [`AdmissionPolicy`] 문서에 있다.
    pub fn admission_policy(mut self, policy: AdmissionPolicy) -> Self {
        self.admission = Some(policy);
        self
    }

    /// 융합 점수의 하한. 이 아래는 [`RejectReason::BelowThreshold`] 로 떨어진다.
    pub fn threshold(mut self, value: f32) -> Self {
        self.threshold = Some(value);
        self
    }

    /// 탈락 후보를 얼마나 보관할지. 개수는 정책과 무관하게 언제나 정확하다.
    pub fn rejections(mut self, policy: Rejections) -> Self {
        self.rejections = policy;
        self
    }

    /// 꼬리 질량 예산의 적합도 문턱. 기본값은 [`DEFAULT_MIN_FIT`].
    pub fn min_fit(mut self, value: f32) -> Self {
        self.min_fit = value;
        self
    }

    /// 설정이 성립하는지 검사한다. [`run`](Self::run) 이 후보를 한 건도 읽기 전에 이것을 먼저 부른다.
    pub fn validate(&self) -> Result<()> {
        if self.scorers.is_empty() {
            return Err(Error::NoScorers);
        }
        for (i, m) in self.meta.iter().enumerate() {
            if self.meta[..i].iter().any(|other| other.id == m.id) {
                return Err(Error::DuplicateScorer(m.id.clone()));
            }
            // 풀 정규화를 건 축은 범위가 없어도 값 기반 융합에 들어갈 수 있다. 순위 척도는
            // 방향부터 달라 고쳐도 더할 수 없다.
            let lifted = m.scale == ScoreScale::Unbounded && self.pool_norm(i).is_some();
            if !self.fusion.accepts(m.scale) && !lifted {
                return Err(Error::IncompatibleScale {
                    scorer: m.id.clone(),
                    scale: m.scale,
                    fusion: self.fusion.name(),
                });
            }
        }

        self.validate_fusion()?;

        let has_cheap = self.meta.iter().any(|m| m.cost == ScorerCost::Cheap);
        match self.policy() {
            AdmissionPolicy::Scorer(id) => match self.meta.iter().position(|m| m.id == id) {
                None => return Err(Error::UnknownAdmissionScorer(id)),
                Some(i) if self.meta[i].cost == ScorerCost::Expensive => {
                    return Err(Error::ExpensiveAdmissionScorer(id))
                }
                Some(_) => {}
            },
            AdmissionPolicy::PerAxis | AdmissionPolicy::FirstCheap if !has_cheap => {
                return Err(Error::NoAdmissionScorer)
            }
            AdmissionPolicy::StreamingFusion if matches!(self.fusion, Fusion::Rrf { .. }) => {
                return Err(Error::InvalidSetting(
                    "StreamingFusion 절단은 값 기반 융합에서만 쓸 수 있다",
                ))
            }
            AdmissionPolicy::StreamingFusion if self.cheap_axis_is_pool_normalized() => {
                return Err(Error::InvalidSetting(
                    "풀 정규화를 건 싼 축이 있으면 StreamingFusion 절단을 쓸 수 없다",
                ))
            }
            _ => {}
        }

        if let Some(gate) = &self.gate {
            if self.objective.is_none() {
                return Err(Error::InvalidSetting(
                    "diversity_gate 는 objective 와 함께 써야 한다",
                ));
            }
            if gate.evidence() == 0 || gate.examined() == Some(0) {
                return Err(Error::InvalidSetting(
                    "diversity_gate 의 증거 수와 top 은 1 이상이어야 한다",
                ));
            }
            if self.budget.is_knapsack() && gate.examined().is_none() {
                return Err(Error::InvalidSetting(
                    "배낭형 예산에서는 diversity_gate 에 top 을 줘야 한다",
                ));
            }
        }
        if self.one_guess && !self.budget.is_knapsack() {
            return Err(Error::InvalidSetting(
                "knapsack_one_guess 는 Budget::Tokens 에서만 쓸 수 있다",
            ));
        }
        if self.pool_multiplier == 0 {
            return Err(Error::InvalidPoolMultiplier);
        }

        match self.budget {
            Budget::TopK(0) => return Err(Error::InvalidBudget("TopK 는 1 이상이어야 한다")),
            Budget::TailMass { epsilon, .. } if !(0.0..1.0).contains(&epsilon) => {
                return Err(Error::InvalidBudget("epsilon 은 0 이상 1 미만이어야 한다"))
            }
            Budget::TailMass { fallback_k: 0, .. } => {
                return Err(Error::InvalidBudget("fallback_k 는 1 이상이어야 한다"))
            }
            Budget::Tokens { .. } if self.cost.is_none() => {
                return Err(Error::InvalidBudget(
                    "Tokens 예산은 Engine::cost 로 후보별 비용을 함께 받아야 한다",
                ))
            }
            _ => {}
        }

        if self.threshold.is_some_and(f32::is_nan) {
            return Err(Error::InvalidSetting("threshold 는 NaN 일 수 없다"));
        }
        if !(0.0..=1.0).contains(&self.min_fit) {
            return Err(Error::InvalidSetting("min_fit 은 0 이상 1 이하여야 한다"));
        }
        if let MissingPolicy::Impute(v) = self.missing {
            if !v.is_finite() {
                return Err(Error::InvalidSetting("Impute 대체값은 유한해야 한다"));
            }
        }

        self.validate_constraint_ids()
    }

    /// 융합 설정을 검사한다. 순위 융합의 `k` 와 두 융합 방식의 가중치 목록이 대상이다.
    fn validate_fusion(&self) -> Result<()> {
        if let Fusion::Rrf { k, axis_k, .. } = &self.fusion {
            if !k.is_finite() || *k < 0.0 {
                return Err(Error::InvalidFusion(
                    "RRF 의 k 는 유한한 0 이상의 값이어야 한다",
                ));
            }
            for (i, (id, k)) in axis_k.iter().enumerate() {
                if !self.meta.iter().any(|m| &m.id == id) {
                    return Err(Error::UnknownScorer(id.clone()));
                }
                if !k.is_finite() || *k < 0.0 {
                    return Err(Error::InvalidFusion(
                        "RRF 의 축별 k 는 유한한 0 이상의 값이어야 한다",
                    ));
                }
                if axis_k[..i].iter().any(|(other, _)| other == id) {
                    return Err(Error::InvalidFusion(
                        "RRF 의 축별 k 가 같은 축에 두 번 걸렸다",
                    ));
                }
            }
        }
        for (i, (id, norm)) in self.pool_norms.iter().enumerate() {
            if !self.meta.iter().any(|m| &m.id == id) {
                return Err(Error::UnknownScorer(id.clone()));
            }
            if self.pool_norms[..i].iter().any(|(other, _)| other == id) {
                return Err(Error::InvalidSetting("풀 정규화가 같은 축에 두 번 걸렸다"));
            }
            if matches!(norm, PoolNorm::FloorMax { floor } if !floor.is_finite()) {
                return Err(Error::InvalidSetting("FloorMax 의 floor 는 유한해야 한다"));
            }
        }
        if !self.pool_norms.is_empty() && matches!(self.fusion, Fusion::Rrf { .. }) {
            return Err(Error::InvalidSetting(
                "풀 정규화는 값 기반 융합에서만 쓸 수 있다. 순위 융합은 값의 크기를 보지 않는다",
            ));
        }
        let weights = self.fusion.weights();
        for (i, (id, w)) in weights.iter().enumerate() {
            if !self.meta.iter().any(|m| &m.id == id) {
                return Err(Error::UnknownWeight(id.clone()));
            }
            if !w.is_finite() || *w < 0.0 {
                return Err(Error::InvalidWeight(id.clone()));
            }
            if weights[..i].iter().any(|(other, _)| other == id) {
                return Err(Error::DuplicateWeight(id.clone()));
            }
        }
        if !weights.is_empty() && weights.iter().all(|(_, w)| *w == 0.0) {
            return Err(Error::InvalidFusion("가중치가 모두 0 이다"));
        }
        Ok(())
    }

    /// 같은 종류의 제약 안에서 식별자가 겹치지 않는지 본다. 감사 기록과 탈락 사유가
    /// 식별자로 제약을 가리키므로, 겹치면 어느 제약이 막았는지 가릴 수 없다.
    fn validate_constraint_ids(&self) -> Result<()> {
        fn first_duplicate(ids: Vec<String>) -> Option<String> {
            let mut sorted = ids;
            sorted.sort();
            sorted
                .windows(2)
                .find(|w| w[0] == w[1])
                .map(|w| w[0].clone())
        }
        let groups: [Vec<String>; 4] = [
            self.unary.iter().map(|c| c.id().to_string()).collect(),
            self.set_constraints
                .iter()
                .map(|c| c.id().to_string())
                .collect(),
            self.requirements
                .iter()
                .map(|r| r.id().to_string())
                .collect(),
            self.quotas.iter().map(|q| q.id().to_string()).collect(),
        ];
        for ids in groups {
            if let Some(id) = first_duplicate(ids) {
                return Err(Error::DuplicateConstraint(id));
            }
        }
        for q in &self.quotas {
            let ids = (0..q.len()).map(|i| q.group_id(i)).collect();
            if let Some(id) = first_duplicate(ids) {
                return Err(Error::DuplicateConstraint(id));
            }
        }
        Ok(())
    }

    /// 후보를 훑어 고른다.
    pub fn run(&self, candidates: impl IntoIterator<Item = C>) -> Result<Outcome<C>> {
        self.validate()?;

        let policy = self.policy();
        let channels = self.channels(&policy);
        let admission_scorer = match channels.as_slice() {
            [Channel::Axis(i)] => Some(self.meta[*i].id.clone()),
            _ => None,
        };

        // 할당량을 술어 하한으로 바꾼 것. 예약 힙과 교체 경로가 함께 쓴다.
        let quota_requirements: Vec<Requirement<C>> = self
            .quotas
            .iter()
            .flat_map(|q| q.to_requirements())
            .collect();

        let mut stats: Vec<ScorerTrace> = self
            .meta
            .iter()
            .map(|m| ScorerTrace {
                scorer: m.id.clone(),
                calls: 0,
                missing: 0,
                elapsed_nanos: 0,
            })
            .collect();

        let mut counts = RejectCounts::default();
        let mut rejected: Vec<Rejected<C>> = Vec::new();
        let mut input_count: u64 = 0;

        // ── 1단계: 스트리밍 ────────────────────────────────────────
        // 주 절단 힙은 채널마다 하나다. 자르지 않는 정책이면 하나도 없다.
        let per_channel = if channels.is_empty() {
            0
        } else {
            // usize::div_ceil 은 1.73 부터라 선언한 최소 버전(1.71)에서 못 쓴다.
            (self.pool_capacity() + channels.len() - 1) / channels.len()
        };
        // 탈락 상세를 남길 때만 밀려난 순서를 맞춘다. 개수만 셀 때는 순서가 보이지 않는다.
        let ordered = !matches!(self.rejections, Rejections::Count);
        let mut heaps: Vec<BoundedBuffer> = channels
            .iter()
            .map(|_| BoundedBuffer::new(per_channel, ordered))
            .collect();

        // 요구 조건마다, 채널마다 하한만큼의 예약 자리를 둔다. 주 절단에서 밀려도 조건을
        // 채우는 후보가 풀에 남아, 입력에 해가 있는데 풀에서 사라지는 일을 막는다.
        let reserved: Vec<&Requirement<C>> = if channels.is_empty() {
            Vec::new()
        } else {
            self.requirements
                .iter()
                .chain(&quota_requirements)
                .filter(|r| r.needed() > 0)
                .collect()
        };
        let mut reserve_heaps: Vec<Vec<BoundedHeap>> = reserved
            .iter()
            .map(|r| {
                channels
                    .iter()
                    .map(|_| BoundedHeap::new(r.needed()))
                    .collect()
            })
            .collect();

        let mut slab: Vec<Option<Held<C>>> = Vec::new();
        let mut free: Vec<usize> = Vec::new();
        let mut keys: Vec<f32> = Vec::with_capacity(channels.len());
        let mut touched: Vec<usize> = Vec::new();
        let mut evicted: Vec<usize> = Vec::new();
        let mut arena: Vec<Option<f32>> = Vec::new();
        let mut hits: Vec<bool> = Vec::with_capacity(reserved.len());

        // 후보를 작은 묶음으로 끊어 읽는다. 축마다 묶음 전체를 이어서 채점하므로 시간을
        // 후보마다가 아니라 묶음마다 한 번 재고, 점수는 묶음 공용 표에 적었다가 풀에 드는
        // 후보만 제 벡터를 받는다. 후보 대부분이 풀에 못 드는 1단계에서 후보마다 하던
        // 할당 한 번과 시계 호출 두 번이 사라진다. 탈락 기록과 힙 처리는 도착 순서 그대로다.
        let width = self.scorers.len();
        let cheap: Vec<usize> = (0..width)
            .filter(|&i| self.meta[i].cost == ScorerCost::Cheap)
            .collect();
        // 싼 축의 가중치는 실행 내내 같으므로 후보마다 이름으로 찾지 않고 한 번만 찾는다.
        let cheap_weights: Vec<(usize, f32)> = cheap
            .iter()
            .map(|&i| (i, self.fusion.raw_weight(&self.meta[i].id)))
            .collect();
        let reject_missing = self.missing == MissingPolicy::Reject;
        // 채널마다 상한으로 절단 키의 상한을 만드는 법. 한 채널이라도 만들 수 없으면 그 채널로
        // 들어올 수 있으므로 미리 떨어뜨리지 않는다.
        let bound_plans: Option<Vec<BoundPlan>> = channels
            .iter()
            .map(|ch| self.bound_plan(*ch, &cheap_weights))
            .collect::<Option<Vec<_>>>()
            .filter(|plans| !plans.is_empty());
        let mut bound_skipped: u64 = 0;
        let mut batch: Vec<C> = Vec::with_capacity(STREAM_BATCH);
        let mut fates: Vec<Fate> = Vec::with_capacity(STREAM_BATCH);
        let mut table: Vec<Option<f32>> = vec![None; STREAM_BATCH * width];
        let mut source = candidates.into_iter();
        let mut exhausted = false;

        while !exhausted {
            while batch.len() < STREAM_BATCH {
                let Some(candidate) = source.next() else {
                    exhausted = true;
                    break;
                };
                input_count += 1;
                let mut fate = match self.unary.iter().find(|c| !c.allows(&candidate)) {
                    Some(c) => Fate::Barred(RejectReason::UnaryConstraint(c.id())),
                    None => Fate::Live,
                };
                if let (Fate::Live, Some(plans)) = (&fate, &bound_plans) {
                    // 예약 자리에 앉을 수 있는 후보는 주 절단선과 무관하게 남을 수 있다.
                    let below = !reserved.iter().any(|r| r.satisfied_by(&candidate))
                        && plans.iter().zip(&heaps).all(|(plan, heap)| {
                            self.bound_key(plan, &candidate)
                                .is_some_and(|key| heap.clears(key) == Some(false))
                        });
                    if below {
                        bound_skipped += 1;
                        fate = Fate::Barred(RejectReason::OutOfPool);
                    }
                }
                fates.push(fate);
                batch.push(candidate);
            }

            table[..batch.len() * width].fill(None);
            for &i in &cheap {
                let mut calls = 0;
                let mut missing = 0;
                let start = Instant::now();
                for (slot, candidate) in batch.iter().enumerate() {
                    if !matches!(fates[slot], Fate::Live) {
                        continue;
                    }
                    let v = sanitize(self.scorers[i].score(candidate));
                    calls += 1;
                    if v.is_none() {
                        missing += 1;
                        if reject_missing {
                            let reason = RejectReason::NotScored(self.meta[i].id.clone());
                            fates[slot] = Fate::Barred(reason);
                        }
                    }
                    table[slot * width + i] = v;
                }
                stats[i].elapsed_nanos += start.elapsed().as_nanos();
                stats[i].calls += calls;
                stats[i].missing += missing;
            }

            for (slot, (candidate, fate)) in batch.drain(..).zip(fates.drain(..)).enumerate() {
                if let Fate::Barred(reason) = fate {
                    self.record(&mut rejected, &mut counts, candidate, reason, None);
                    continue;
                }
                let scores = &table[slot * width..(slot + 1) * width];

                keys.clear();
                keys.extend(
                    channels
                        .iter()
                        .map(|ch| self.channel_key(*ch, scores, &cheap_weights)),
                );
                hits.clear();
                hits.extend(reserved.iter().map(|r| r.satisfied_by(&candidate)));

                // 어느 힙에도 못 들고 예약 자리도 없는 후보는 보관함을 거치지 않고 바로
                // 떨어진다. 식별자는 키가 문턱과 같을 때만 순서를 가르므로 그때만 만든다.
                let mut id: Option<CandidateId> = None;
                let mut wanted = channels.is_empty() || hits.contains(&true);
                if !wanted {
                    for (heap, key) in heaps.iter().zip(&keys) {
                        let accepts = match heap.clears(*key) {
                            Some(verdict) => verdict,
                            None => {
                                heap.would_accept(*key, id.get_or_insert_with(|| candidate.id()))
                            }
                        };
                        if accepts {
                            wanted = true;
                            break;
                        }
                    }
                }
                if !wanted {
                    self.record(
                        &mut rejected,
                        &mut counts,
                        candidate,
                        RejectReason::OutOfPool,
                        None,
                    );
                    continue;
                }
                let id = id.unwrap_or_else(|| candidate.id());
                let held = Held {
                    staged: Staged {
                        candidate,
                        id: id.clone(),
                        // 점수는 보관함 색인으로 찾는 공용 배열에 둔다. 끝까지 남은 후보만
                        // 제 벡터를 받으므로 들어왔다 밀려나는 후보는 할당하지 않는다.
                        scores: Vec::new(),
                    },
                    // 자르지 않는 정책이면 들어온 것은 모두 남는다.
                    main: u32::from(channels.is_empty()),
                    reserve: 0,
                };

                let idx = match free.pop() {
                    Some(i) => {
                        slab[i] = Some(held);
                        i
                    }
                    None => {
                        slab.push(Some(held));
                        slab.len() - 1
                    }
                };
                let at = idx * width;
                if arena.len() < at + width {
                    arena.resize(at + width, None);
                }
                arena[at..at + width].copy_from_slice(scores);

                touched.clear();
                touched.push(idx);
                for (c, heap) in heaps.iter_mut().enumerate() {
                    evicted.clear();
                    if heap.push(keys[c], id.clone(), idx, &mut evicted) {
                        held_mut(&mut slab, idx).main += 1;
                    }
                    for &e in &evicted {
                        held_mut(&mut slab, e).main -= 1;
                        touched.push(e);
                    }
                }
                for (r, per_req) in reserve_heaps.iter_mut().enumerate() {
                    if !hits[r] {
                        continue;
                    }
                    for (c, heap) in per_req.iter_mut().enumerate() {
                        if let HeapPush::Accepted(evicted) = heap.push(keys[c], id.clone(), idx) {
                            held_mut(&mut slab, idx).reserve += 1;
                            if let Some(e) = evicted {
                                held_mut(&mut slab, e).reserve -= 1;
                                touched.push(e);
                            }
                        }
                    }
                }

                self.release(&mut slab, &mut free, &touched, &mut rejected, &mut counts);
            }
        }

        // 입력이 끝났다. 버퍼마다 상위만 남기고 나머지를 내보낸다.
        touched.clear();
        for heap in heaps.iter_mut() {
            evicted.clear();
            heap.finish(&mut evicted);
            for &e in &evicted {
                held_mut(&mut slab, e).main -= 1;
                touched.push(e);
            }
        }
        self.release(&mut slab, &mut free, &touched, &mut rejected, &mut counts);
        drop(heaps);
        drop(reserve_heaps);

        // 풀 순서는 식별자 오름차순이다. 입력 순서와 무관하게 같은 풀이 같은 순서로 나온다.
        let mut held: Vec<Held<C>> = slab
            .into_iter()
            .enumerate()
            .filter_map(|(i, cell)| {
                cell.map(|mut h| {
                    h.staged.scores = arena[i * width..(i + 1) * width].to_vec();
                    h
                })
            })
            .collect();
        held.sort_by(|a, b| a.staged.id.cmp(&b.staged.id));
        if let Some(w) = held.windows(2).find(|w| w[0].staged.id == w[1].staged.id) {
            return Err(Error::DuplicateCandidate(w[0].staged.id.clone()));
        }
        let pool_size = held.len() as u32;
        let reserve_admitted = held.iter().filter(|h| h.main == 0 && h.reserve > 0).count() as u32;
        let capacity: u32 = if channels.is_empty() {
            u32::try_from(input_count).unwrap_or(u32::MAX)
        } else {
            u32::try_from(per_channel.saturating_mul(channels.len())).unwrap_or(u32::MAX)
        };
        let mut staged: Vec<Staged<C>> = held.into_iter().map(|h| h.staged).collect();

        // ── 2단계: 풀 위에서 ──────────────────────────────────────
        self.score_expensive(&mut staged, &mut stats)?;

        let mut survivors: Vec<Staged<C>> = Vec::with_capacity(staged.len());
        for s in staged {
            let mut failed: Option<ScorerId> = None;
            if self.missing == MissingPolicy::Reject {
                for (i, v) in s.scores.iter().enumerate() {
                    if v.is_none() {
                        failed = Some(self.meta[i].id.clone());
                        break;
                    }
                }
            }
            match failed {
                Some(id) => self.record(
                    &mut rejected,
                    &mut counts,
                    s.candidate,
                    RejectReason::NotScored(id),
                    None,
                ),
                None => survivors.push(s),
            }
        }

        let traces = self.fuse_all(&survivors);
        let mut pool: Vec<PoolEntry<C>> = survivors
            .into_iter()
            .zip(traces)
            .map(|(s, trace)| PoolEntry {
                fused: trace.recompute(),
                candidate: s.candidate,
                id: s.id,
                scores: s.scores,
                trace,
            })
            .collect();

        if let Some(threshold) = self.threshold {
            let mut kept = Vec::with_capacity(pool.len());
            for e in pool {
                if e.fused < threshold {
                    self.record(
                        &mut rejected,
                        &mut counts,
                        e.candidate,
                        RejectReason::BelowThreshold,
                        Some(e.fused),
                    );
                } else {
                    kept.push(e);
                }
            }
            pool = kept;
        }

        // 융합 점수 내림차순, 동점은 식별자 오름차순. 탐욕의 동점 처리도 이 순서를 딛는다.
        pool.sort_by(|a, b| b.fused.total_cmp(&a.fused).then_with(|| a.id.cmp(&b.id)));

        let budget_trace = self.resolve_budget(&pool);
        let k = match self.budget {
            Budget::Tokens { .. } => None,
            _ => Some(budget_trace.as_ref().map_or_else(
                || match self.budget {
                    Budget::TopK(k) => k as usize,
                    _ => pool.len(),
                },
                |t| t.derived_k as usize,
            )),
        };

        // 다양성 문이 있으면 융합 점수 상위 후보들이 충분히 서로 다른지 먼저 본다. 충분하면
        // 이 실행은 목적함수 없이 고른다.
        let mut objective: Option<&dyn SetObjective<C>> = self.objective.as_deref();
        let diversity = match (&self.gate, objective) {
            (Some(gate), Some(_)) => {
                let n = gate.examined().or(k).unwrap_or(0).min(pool.len());
                let top: Vec<&C> = pool[..n].iter().map(|e| &e.candidate).collect();
                let (effective_distinct, required, applied) = gate.judge(&top);
                if !applied {
                    objective = None;
                }
                Some(DiversityTrace {
                    examined: n as u32,
                    effective_distinct,
                    required,
                    applied,
                })
            }
            _ => None,
        };

        let structure = match objective {
            None => Structure::Modular,
            Some(o) if o.is_submodular() => Structure::Submodular,
            Some(_) => Structure::Unknown,
        };

        // 할당량 하나만 있고 술어 하한과 배낭형 예산이 없을 때만 확장 가능 탐욕을 쓴다.
        // 그 밖의 조합에서는 할당량도 술어 하한으로 바꿔 교체 경로에 넘긴다.
        let fair_path =
            self.quotas.len() == 1 && self.requirements.is_empty() && !self.budget.is_knapsack();
        let (requirements, fair, fair_fallback): (Vec<&Requirement<C>>, _, Vec<&Requirement<C>>) =
            if fair_path {
                (
                    Vec::new(),
                    self.quotas.first(),
                    quota_requirements.iter().collect(),
                )
            } else {
                (
                    self.requirements
                        .iter()
                        .chain(&quota_requirements)
                        .collect(),
                    None,
                    Vec::new(),
                )
            };

        let selector = Selector {
            set_constraints: &self.set_constraints,
            objective,
            requirements,
            fair,
            fair_fallback,
            quotas: &self.quotas,
            k,
            token_budget: match self.budget {
                Budget::Tokens { max } => Some(max),
                _ => None,
            },
            cost: self.cost.as_deref(),
            certify: structure != Structure::Unknown,
            one_guess: self.one_guess,
            checks: Cell::new(AssumptionChecks::default()),
        };
        let chosen = selector.run(&pool)?;
        let mut assumptions = selector.checks.get();
        assumptions.objective_flagged = objective.is_some_and(|o| !o.assumptions_hold());

        // ── 결과 조립 ─────────────────────────────────────────────
        let constraint_ids: Vec<ConstraintId> =
            self.set_constraints.iter().map(|c| c.id()).collect();
        let mut ranked: Vec<Ranked<C>> = Vec::with_capacity(chosen.selected.len());
        let mut taken = vec![false; pool.len()];
        for i in &chosen.selected {
            taken[*i] = true;
        }

        let mut kept: Vec<Option<PoolEntry<C>>> = Vec::with_capacity(pool.len());
        for (i, entry) in pool.into_iter().enumerate() {
            if taken[i] {
                kept.push(Some(entry));
            } else {
                kept.push(None);
                let reason = match &chosen.blocked_by[i] {
                    Some(id) => RejectReason::SetConstraint(id.clone()),
                    None => RejectReason::Outranked,
                };
                let fused = entry.fused;
                self.record(
                    &mut rejected,
                    &mut counts,
                    entry.candidate,
                    reason,
                    Some(fused),
                );
            }
        }

        for (rank, index) in chosen.selected.iter().enumerate() {
            let entry = kept[*index].take().expect("선택된 색인은 한 번씩만 나온다");
            ranked.push(Ranked {
                rank: rank as u32 + 1,
                fused: entry.fused,
                scores: ScoreSet::new(
                    self.meta
                        .iter()
                        .zip(entry.scores.iter())
                        .map(|(m, v)| (m.id.clone(), *v))
                        .collect(),
                ),
                fusion: entry.trace,
                constraints: constraint_ids.clone(),
                candidate: entry.candidate,
            });
        }

        let matroids = self
            .set_constraints
            .iter()
            .filter(|c| c.is_matroid())
            .count();
        let non_matroids = self.set_constraints.len() - matroids;
        let (mut exact, mut guarantee, mut basis) = guarantee_of(
            structure,
            matroids,
            non_matroids,
            self.budget.is_knapsack(),
            chosen.repaired,
            fair_path,
            self.one_guess,
        );

        // 전제(음이 아닌 한계 이득, 유한한 값)가 깨졌으면 어떤 선언도 하지 않는다.
        // 상한 계산도 같은 전제 위에 서 있으므로 인증 비율도 함께 내린다.
        let holds = assumptions.hold();
        if !holds {
            exact = false;
            guarantee = None;
            basis = GuaranteeBasis::None;
        }
        let certified_ratio = if !holds {
            None
        } else if exact {
            Some(1.0)
        } else {
            chosen.upper_bound.map(|ub| {
                if ub <= 0.0 {
                    1.0
                } else {
                    (chosen.value / ub).clamp(0.0, 1.0) as f32
                }
            })
        };
        let scope = if counts.out_of_pool == 0 {
            GuaranteeScope::FullInput
        } else {
            GuaranteeScope::Pool
        };

        Ok(Outcome {
            ranked,
            rejected,
            rejected_counts: counts,
            selection: Selection {
                exact,
                guarantee,
                basis,
                scope,
                assumptions,
                certified_ratio,
                branch: chosen.branch,
                diversity,
                pool_size,
                pool_exhausted: chosen.pool_exhausted,
                cut_margin: chosen.cut_margin,
            },
            trace: RunTrace {
                input_count,
                pool_capacity: capacity,
                admission_scorer,
                admission_policy: policy,
                reserve_admitted,
                bound_skipped,
                scorers: stats,
                budget: budget_trace,
            },
        })
    }

    // ── 내부 ──────────────────────────────────────────────────────

    fn pool_capacity(&self) -> usize {
        let k = match self.budget {
            Budget::TopK(k) => k as usize,
            Budget::TailMass { fallback_k, .. } => fallback_k.max(1) as usize,
            // 배낭형은 몇 개가 들어갈지 미리 모른다. 비용이 1 인 최악을 상정한다.
            Budget::Tokens { max } => max as usize,
        };
        k.saturating_mul(self.pool_multiplier as usize).max(1)
    }

    /// 실제로 쓸 절단 정책. 지정하지 않았으면 융합 방식이 정한다.
    fn policy(&self) -> AdmissionPolicy {
        match &self.admission {
            Some(p) => p.clone(),
            None if matches!(self.fusion, Fusion::Rrf { .. }) => AdmissionPolicy::PerAxis,
            // 고친 값은 풀이 정해진 뒤에야 나오므로 1단계에서 값을 섞어 자를 수 없다.
            None if self.cheap_axis_is_pool_normalized() => AdmissionPolicy::PerAxis,
            None => AdmissionPolicy::StreamingFusion,
        }
    }

    /// 이 채널의 절단 키에 상한을 줄 수 있으면 그 방법을 돌려준다.
    fn bound_plan(&self, channel: Channel, cheap_weights: &[(usize, f32)]) -> Option<BoundPlan> {
        match channel {
            Channel::Axis(i) => self.meta[i].has_bound.then_some(BoundPlan::Axis(i)),
            Channel::Streaming => {
                // 가중치 0 인 축은 가중합의 키에 들어가지 않는다. 최댓값 융합은 모든 축을 본다.
                let is_max = matches!(self.fusion, Fusion::Max);
                let axes: Vec<(usize, f32)> = cheap_weights
                    .iter()
                    .copied()
                    .filter(|(_, w)| is_max || *w > 0.0)
                    .collect();
                if axes.is_empty() || axes.iter().any(|(i, _)| !self.meta[*i].has_bound) {
                    return None;
                }
                let weight_sum: f32 = axes.iter().map(|(_, w)| w).sum();
                // 빠진 축을 건너뛰면 남은 축의 가중 평균이 되므로 전체 평균으로는 묶이지 않는다.
                // 어느 부분집합의 평균도 가장 큰 상한을 넘지 못한다.
                if is_max || self.missing == MissingPolicy::Skip {
                    Some(BoundPlan::Largest(
                        axes.into_iter().map(|(i, _)| i).collect(),
                    ))
                } else {
                    Some(BoundPlan::Mean(axes, weight_sum))
                }
            }
        }
    }

    /// 상한으로 만든 절단 키의 상한. 상한을 모르는 축이 하나라도 있으면 `None`.
    fn bound_key(&self, plan: &BoundPlan, candidate: &C) -> Option<f32> {
        let bound = |axis: usize| -> Option<f32> {
            let b = self.scorers[axis].upper_bound(candidate)?;
            if b.is_nan() {
                return None;
            }
            // 결측을 대체하는 정책이면 대체값이 상한보다 클 수 있다.
            Some(match self.missing {
                MissingPolicy::Impute(v) => b.max(v),
                _ => b,
            })
        };
        match plan {
            BoundPlan::Axis(i) => bound(*i),
            BoundPlan::Mean(axes, weight_sum) => {
                let mut sum = 0.0f32;
                for &(i, w) in axes {
                    sum += w * bound(i)?;
                }
                Some(sum / weight_sum)
            }
            BoundPlan::Largest(axes) => {
                // 참여한 축이 없을 때 가중합의 키가 0 이 되는 경우까지 덮는다.
                let mut top = 0.0f32;
                for &i in axes {
                    top = top.max(bound(i)?);
                }
                Some(top)
            }
        }
    }

    /// 이 축에 건 풀 정규화.
    fn pool_norm(&self, axis: usize) -> Option<PoolNorm> {
        let id = &self.meta[axis].id;
        self.pool_norms
            .iter()
            .find(|(other, _)| other == id)
            .map(|(_, norm)| *norm)
    }

    fn cheap_axis_is_pool_normalized(&self) -> bool {
        (0..self.meta.len())
            .any(|i| self.meta[i].cost == ScorerCost::Cheap && self.pool_norm(i).is_some())
    }

    /// 정책을 절단 힙의 목록으로 푼다. [`validate`](Self::validate) 를 통과한 뒤에만 부른다.
    fn channels(&self, policy: &AdmissionPolicy) -> Vec<Channel> {
        let cheap = || {
            self.meta
                .iter()
                .enumerate()
                .filter(|(_, m)| m.cost == ScorerCost::Cheap)
                .map(|(i, _)| Channel::Axis(i))
        };
        match policy {
            AdmissionPolicy::Scorer(id) => vec![Channel::Axis(
                self.meta
                    .iter()
                    .position(|m| &m.id == id)
                    .expect("validate 가 이미 확인했다"),
            )],
            AdmissionPolicy::FirstCheap => cheap().take(1).collect(),
            AdmissionPolicy::PerAxis => cheap().collect(),
            AdmissionPolicy::StreamingFusion => vec![Channel::Streaming],
            AdmissionPolicy::All => Vec::new(),
        }
    }

    /// 1단계 절단 키. 값이 없는 축은 결측 정책을 따르고, 그래도 값이 없으면
    /// 가장 나쁜 키를 준다 -- 자리가 남을 때만 들어간다는 뜻이다.
    fn channel_key(
        &self,
        channel: Channel,
        scores: &[Option<f32>],
        cheap_weights: &[(usize, f32)],
    ) -> f32 {
        match channel {
            Channel::Axis(i) => match (scores[i], self.missing) {
                (Some(v), _) => v,
                (None, MissingPolicy::Impute(v)) => v,
                (None, _) => f32::NEG_INFINITY,
            },
            Channel::Streaming => {
                let mut sum = 0.0f32;
                let mut weight_sum = 0.0f32;
                let mut max = f32::NEG_INFINITY;
                let mut used = 0usize;
                for &(i, w) in cheap_weights {
                    let v = match (scores[i], self.missing) {
                        (Some(v), _) => v,
                        (None, MissingPolicy::Impute(v)) => v,
                        (None, _) => continue,
                    };
                    sum += w * v;
                    weight_sum += w;
                    max = max.max(v);
                    used += 1;
                }
                if used == 0 {
                    return f32::NEG_INFINITY;
                }
                match self.fusion {
                    Fusion::Max => max,
                    _ if weight_sum > 0.0 => sum / weight_sum,
                    _ => 0.0,
                }
            }
        }
    }

    /// 비싼 축을 2단계 풀에만 돌린다.
    ///
    /// 후보 하나씩이 아니라 [`Scorer::score_batch`] 로 넘긴다. 기본 구현은 그대로 하나씩
    /// 부르지만, 배치 추론을 쓰는 채점기는 이 한 번의 호출로 풀 전체를 처리할 수 있다.
    #[cfg(not(feature = "parallel"))]
    fn score_expensive(&self, staged: &mut [Staged<C>], stats: &mut [ScorerTrace]) -> Result<()> {
        // 채점을 먼저 다 받아 두고 나서 쓴다. 배치 호출이 후보를 빌려 보는 동안에는
        // 결과를 되돌려 쓸 수 없기 때문이다.
        let mut collected: Vec<(usize, Vec<Option<f32>>, u128)> = Vec::new();
        {
            let refs: Vec<&C> = staged.iter().map(|s| &s.candidate).collect();
            for (i, m) in self.meta.iter().enumerate() {
                if m.cost != ScorerCost::Expensive {
                    continue;
                }
                let start = Instant::now();
                let values = self.scorers[i].score_batch(&refs);
                self.check_batch(&m.id, refs.len(), values.len())?;
                collected.push((i, values, start.elapsed().as_nanos()));
            }
        }
        self.absorb(staged, stats, collected);
        Ok(())
    }

    /// 병렬 채점. 풀을 덩어리로 나눠 배치 호출을 동시에 돌리고 색인 순서로 다시 모으므로
    /// 결정성은 유지된다. 덩어리 하나가 곧 배치 하나라, 배치 추론을 쓰는 채점기에도 맞는다.
    #[cfg(feature = "parallel")]
    fn score_expensive(&self, staged: &mut [Staged<C>], stats: &mut [ScorerTrace]) -> Result<()> {
        use rayon::prelude::*;

        let mut collected: Vec<(usize, Vec<Option<f32>>, u128)> = Vec::new();
        {
            let refs: Vec<&C> = staged.iter().map(|s| &s.candidate).collect();
            // usize::div_ceil 은 1.73 부터라 선언한 최소 버전(1.71)에서 못 쓴다.
            let threads = rayon::current_num_threads().max(1);
            let chunk = ((refs.len() + threads - 1) / threads).max(1);

            for (i, m) in self.meta.iter().enumerate() {
                if m.cost != ScorerCost::Expensive {
                    continue;
                }
                let start = Instant::now();
                let scorer = &self.scorers[i];
                let chunks: Vec<Result<Vec<Option<f32>>>> = refs
                    .par_chunks(chunk)
                    .map(|part| {
                        let values = scorer.score_batch(part);
                        self.check_batch(&m.id, part.len(), values.len())?;
                        Ok(values)
                    })
                    .collect();
                // 오류도 입력 덩어리 순서로 확인한다. 길이 오차가 서로 상쇄되어
                // 다른 후보에게 점수가 붙는 것을 전체 길이 검사만으로는 막지 못한다.
                let mut values = Vec::with_capacity(refs.len());
                for part in chunks {
                    values.extend(part?);
                }
                collected.push((i, values, start.elapsed().as_nanos()));
            }
        }
        self.absorb(staged, stats, collected);
        Ok(())
    }

    /// 받아 둔 배치 결과를 풀에 써넣고 기록을 갱신한다.
    fn absorb(
        &self,
        staged: &mut [Staged<C>],
        stats: &mut [ScorerTrace],
        collected: Vec<(usize, Vec<Option<f32>>, u128)>,
    ) {
        for (i, values, elapsed) in collected {
            for (s, v) in staged.iter_mut().zip(values) {
                s.scores[i] = sanitize(v);
            }
            stats[i].elapsed_nanos += elapsed;
            stats[i].calls += staged.len() as u64;
            stats[i].missing += staged.iter().filter(|s| s.scores[i].is_none()).count() as u64;
        }
    }

    /// 배치 결과의 길이가 입력과 같은지 본다. 어긋나면 조용히 쓰지 않고 멈춘다.
    fn check_batch(&self, scorer: &ScorerId, expected: usize, got: usize) -> Result<()> {
        if expected == got {
            Ok(())
        } else {
            Err(Error::BatchLengthMismatch {
                scorer: scorer.clone(),
                expected,
                got,
            })
        }
    }

    /// 풀 전체를 한꺼번에 융합한다. 순위 융합은 풀이 있어야 순위가 나오므로 여기서 돈다.
    fn fuse_all(&self, staged: &[Staged<C>]) -> Vec<FusionTrace> {
        let n = staged.len();
        let axes = self.meta.len();

        // 순위 융합용 기여표. ranks[axis][entry] = (입력, 기여값), 값 없으면 None.
        //
        // 같은 값은 같은 순위 구간을 함께 차지하고, 기여값은 그 구간 역수의 평균이다.
        // 그래서 동점 후보끼리는 식별자와 무관하게 같은 기여를 받는다. 구간이 한 자리면
        // 평균을 거치지 않고 `1 / (k + r)` 을 그대로 써서 동점 없는 입력의 값이 0.1 판과
        // 비트 단위로 같다.
        let mut ranks: Vec<Vec<Option<(FusionInput, f32)>>> = Vec::new();
        if matches!(self.fusion, Fusion::Rrf { .. }) {
            for (axis, m) in self.meta.iter().enumerate() {
                let w = self.fusion.raw_weight(&m.id);
                let k = self.fusion.k_of(&m.id).expect("순위 융합이다");
                let mut order: Vec<(usize, f32)> = (0..n)
                    .filter_map(|i| self.effective(staged[i].scores[axis]).map(|v| (i, v)))
                    .collect();
                order.sort_by(|a, b| {
                    b.1.total_cmp(&a.1)
                        .then_with(|| staged[a.0].id.cmp(&staged[b.0].id))
                });
                let mut column = vec![None; n];
                let mut start = 0;
                while start < order.len() {
                    let mut end = start + 1;
                    while end < order.len() && order[end].1 == order[start].1 {
                        end += 1;
                    }
                    let first = start as u32 + 1;
                    let last = end as u32;
                    let term = if first == last {
                        (FusionInput::Rank(first), w * (1.0 / (k + first as f32)))
                    } else {
                        let k = f64::from(k);
                        let mean = (first..=last)
                            .map(|r| 1.0 / (k + f64::from(r)))
                            .sum::<f64>()
                            / f64::from(last - first + 1);
                        (FusionInput::TiedRank { first, last }, w * mean as f32)
                    };
                    for &(i, _) in &order[start..end] {
                        column[i] = Some(term);
                    }
                    start = end;
                }
                ranks.push(column);
            }
        }

        // 풀 정규화를 건 축의 통계. 그 실행의 풀에서 실제로 관측된 값으로만 낸다.
        let norms: Vec<Option<(PoolNorm, PoolStats)>> = (0..axes)
            .map(|axis| {
                self.pool_norm(axis).map(|norm| {
                    let stats = PoolStats::of(staged.iter().filter_map(|s| s.scores[axis]));
                    (norm, stats)
                })
            })
            .collect();
        let shaped = |axis: usize, raw: Option<f32>, v: f32| -> (FusionInput, f32) {
            match norms[axis] {
                Some((method, stats)) => {
                    let value = stats.apply(method, v);
                    let input = FusionInput::Normalized {
                        raw: v,
                        value,
                        method,
                        imputed: raw.is_none(),
                    };
                    (input, value)
                }
                None => (self.input_kind(raw, v), v),
            }
        };

        (0..n)
            .map(|i| {
                let mut terms: Vec<FusionTerm> = Vec::with_capacity(axes);

                // 가중합은 참여한 축의 가중치로 재정규화한다.
                let mut weight_sum = 0.0f32;
                if matches!(self.fusion, Fusion::WeightedSum { .. }) {
                    for (axis, m) in self.meta.iter().enumerate() {
                        if self.effective(staged[i].scores[axis]).is_some() {
                            weight_sum += self.fusion.raw_weight(&m.id);
                        }
                    }
                }

                for (axis, m) in self.meta.iter().enumerate() {
                    let raw = staged[i].scores[axis];
                    let effective = self.effective(raw);

                    let (input, weight, contribution) = match (&self.fusion, effective) {
                        (_, None) => (FusionInput::Skipped, 0.0, 0.0),
                        (Fusion::Rrf { .. }, Some(_)) => match ranks[axis][i] {
                            Some((input, contribution)) => {
                                (input, self.fusion.raw_weight(&m.id), contribution)
                            }
                            None => (FusionInput::Skipped, 0.0, 0.0),
                        },
                        (Fusion::WeightedSum { .. }, Some(v)) => {
                            let w = if weight_sum > 0.0 {
                                self.fusion.raw_weight(&m.id) / weight_sum
                            } else {
                                0.0
                            };
                            let (input, v) = shaped(axis, raw, v);
                            (input, w, w * v)
                        }
                        (Fusion::Max, Some(v)) => {
                            let (input, v) = shaped(axis, raw, v);
                            (input, 1.0, v)
                        }
                    };

                    terms.push(FusionTerm {
                        scorer: m.id.clone(),
                        input,
                        weight,
                        contribution,
                        k: self.fusion.k_of(&m.id).filter(|_| input.is_used()),
                    });
                }

                FusionTrace {
                    method: self.fusion.method(),
                    k: match self.fusion {
                        Fusion::Rrf { k, .. } => Some(k),
                        _ => None,
                    },
                    missing: self.missing,
                    terms,
                }
            })
            .collect()
    }

    /// 결측 정책까지 반영한 값.
    fn effective(&self, raw: Option<f32>) -> Option<f32> {
        match (raw, self.missing) {
            (Some(v), _) => Some(v),
            (None, MissingPolicy::Impute(v)) => Some(v),
            (None, _) => None,
        }
    }

    fn input_kind(&self, raw: Option<f32>, effective: f32) -> FusionInput {
        match raw {
            Some(_) => FusionInput::Value(effective),
            None => FusionInput::Imputed(effective),
        }
    }

    fn resolve_budget(&self, pool: &[PoolEntry<C>]) -> Option<BudgetTrace> {
        match self.budget {
            Budget::TailMass {
                epsilon,
                fallback_k,
            } => {
                let mass: Vec<f64> = pool.iter().map(|e| e.fused as f64).collect();
                Some(derive_budget(&mass, epsilon, fallback_k, self.min_fit))
            }
            _ => None,
        }
    }

    /// 어느 힙에도 남지 않은 후보를 풀에서 내보낸다. 한 후보가 여러 힙에서 밀려 `touched`
    /// 에 여러 번 들어 있을 수 있으나, 처음 꺼낼 때 칸이 비므로 한 번만 기록된다.
    fn release(
        &self,
        slab: &mut [Option<Held<C>>],
        free: &mut Vec<usize>,
        touched: &[usize],
        rejected: &mut Vec<Rejected<C>>,
        counts: &mut RejectCounts,
    ) {
        for &i in touched {
            let gone = slab[i]
                .as_ref()
                .is_some_and(|h| h.main == 0 && h.reserve == 0);
            if gone {
                let h = slab[i].take().expect("방금 확인한 칸은 차 있다");
                free.push(i);
                self.record(
                    rejected,
                    counts,
                    h.staged.candidate,
                    RejectReason::OutOfPool,
                    None,
                );
            }
        }
    }

    fn record(
        &self,
        rejected: &mut Vec<Rejected<C>>,
        counts: &mut RejectCounts,
        candidate: C,
        reason: RejectReason,
        fused: Option<f32>,
    ) {
        counts.record(&reason);
        let keep = match self.rejections {
            Rejections::Keep => true,
            Rejections::Count => false,
            Rejections::Sample(n) => rejected.len() < n,
        };
        if keep {
            rejected.push(Rejected {
                candidate,
                reason,
                fused,
            });
        }
    }
}

/// 1단계가 한 번에 읽어 채점하는 후보 수. 메모리는 풀 크기에 이만큼만 더 든다.
const STREAM_BATCH: usize = 64;

/// 채널 하나의 절단 키에 상한을 주는 방법.
enum BoundPlan {
    /// 축 하나로 자르는 채널. 그 축의 상한이 곧 키의 상한이다.
    Axis(usize),
    /// 모든 축이 참여하는 가중 평균. 상한의 가중 평균이 키의 상한이다.
    Mean(Vec<(usize, f32)>, f32),
    /// 축이 빠질 수 있는 가중 평균이나 최댓값 융합. 가장 큰 상한이 키의 상한이다.
    Largest(Vec<usize>),
}

/// 묶음 안 후보의 처지. 단항 제약이나 결측 정책에 걸리면 이유를 들고 기다렸다가
/// 도착 순서대로 기록된다.
enum Fate {
    Live,
    Barred(RejectReason),
}

/// 보관함에서 살아 있는 칸을 꺼낸다. 힙이 가리키는 칸은 언제나 차 있다.
fn held_mut<C>(slab: &mut [Option<Held<C>>], i: usize) -> &mut Held<C> {
    slab[i].as_mut().expect("힙이 가리키는 칸은 차 있다")
}

/// `NaN` 은 순서를 매길 수 없으므로 결측과 같이 다룬다.
fn sanitize(v: Option<f32>) -> Option<f32> {
    v.filter(|x| !x.is_nan())
}
