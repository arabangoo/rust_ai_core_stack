//! 융합 방식과 융합 기록.
//!
//! 축이 서로 다른 곳에서 왔다면 값을 더하는 것보다 순위를 합치는 편이 안전하다. 그래서
//! [`Fusion::Rrf`] 가 기본값이고, 값 기반 융합은 척도가 맞을 때만 허용된다.
//!
//! 융합 결과만 남기면 "왜 이 순위인가"에 답할 수 없다. 그래서 모든 융합은
//! [`FusionTrace`] 를 함께 낸다. 그 기록과 융합 전 원본 점수만으로 최종 점수를 다시
//! 계산할 수 있어야 한다는 것이 근거 재현 불변식이다.

use crate::score::{ScoreScale, ScorerId};

/// 값이 없는 축을 만났을 때의 정책.
///
/// 채점 불가와 0 점은 다르다. 모델이 돌지 않았는데 0 점으로 세면 그 후보는 부당하게 죽는다.
#[derive(Clone, Copy, PartialEq, Debug, Default)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum MissingPolicy {
    /// 그 축을 빼고 나머지로 융합한다. 가중합이면 가중치를 재정규화한다.
    /// 축이 선택적일 때 쓴다.
    #[default]
    Skip,
    /// 지정한 값으로 대체한다. 결측이 의미를 갖는 경우에 쓴다.
    Impute(f32),
    /// 후보를 [`RejectReason::NotScored`](crate::RejectReason::NotScored) 로 탈락시킨다.
    /// 필수 축일 때 쓴다.
    Reject,
}

/// 순위 융합의 관례 상수.
pub const DEFAULT_RRF_K: f32 = 60.0;

/// 여러 축을 하나의 점수로 합치는 방법.
///
/// 척도 조합표. 거부는 실행 시점 오류가 아니라 설정 오류라, 후보를 한 건도 처리하기 전에 걸린다.
///
/// | 융합 방식 | `Unit` 만 | `Unbounded` 포함 | `Rank` 포함 |
/// | --- | --- | --- | --- |
/// | [`WeightedSum`](Self::WeightedSum) | 허용 | 거부 | 거부 |
/// | [`Rrf`](Self::Rrf) | 허용 | 허용 | 허용 |
/// | [`Max`](Self::Max) | 허용 | 거부 | 거부 |
#[derive(Clone, PartialEq, Debug)]
pub enum Fusion {
    /// 가중합. 값을 더하므로 모든 축이 단위 척도여야 한다.
    WeightedSum {
        /// 축별 가중치. 비어 있으면 모든 축이 1.0 이다. 등록되지 않은 채점기를
        /// 가리키면 설정 오류다.
        weights: Vec<(ScorerId, f32)>,
    },
    /// 순위 융합(Reciprocal Rank Fusion). 각 축에서의 순위 `r` 에 대해 `w / (k + r)` 을
    /// 더한다. 값을 쓰지 않고 순서만 쓰므로 어떤 척도 조합에도 걸린다.
    ///
    /// **동점은 평균으로 나눈다.** 한 축에서 `a` 위부터 `b` 위까지가 같은 값이면 그 구간의
    /// 후보는 모두 `w / (b - a + 1) * Σ_{r=a..b} 1 / (k + r)` 을 받는다. 식별자로 갈라 순위를
    /// 주면 같은 값인데 식별자가 작은 쪽이 이득을 보고, 평균 순위를 대입하면 축의 기여 총합이
    /// 달라진다. 역수의 평균은 둘 다 피한다.
    Rrf {
        /// 상위 순위의 영향력을 조절한다. 값이 크면 순위 차이가 완만해진다. 유한한 0 이상.
        k: f32,
        /// 축별 가중치. 비어 있으면 모든 축이 1.0 이다. 주면 목록에 없는 축은 0 이다.
        /// 가중합과 달리 재정규화하지 않는다. 순위 융합의 점수는 평균이 아니라 합이다.
        weights: Vec<(ScorerId, f32)>,
        /// 축마다 따로 쓰는 `k`. 목록에 없는 축은 위의 `k` 를 쓴다. 순위 융합은 `k` 에
        /// 민감하고 검색원마다 맞는 값이 다를 수 있다(Bruch 외 2023, arXiv:2210.11934).
        axis_k: Vec<(ScorerId, f32)>,
    },
    /// 축들 중 최댓값. 값을 비교하므로 모든 축이 단위 척도여야 한다.
    Max,
}

impl Default for Fusion {
    fn default() -> Self {
        Fusion::rrf()
    }
}

impl Fusion {
    /// 가중치 없는 가중합(모든 축 1.0).
    pub fn weighted_sum() -> Self {
        Fusion::WeightedSum {
            weights: Vec::new(),
        }
    }

    /// 관례 상수 `k = 60` 의 순위 융합. 모든 축의 가중치는 1.0 이다.
    pub fn rrf() -> Self {
        Fusion::rrf_with_k(DEFAULT_RRF_K)
    }

    /// `k` 를 정한 순위 융합. 모든 축의 가중치는 1.0 이다.
    pub fn rrf_with_k(k: f32) -> Self {
        Fusion::Rrf {
            k,
            weights: Vec::new(),
            axis_k: Vec::new(),
        }
    }

    /// 축별 가중치를 준 순위 융합. 목록에 없는 축의 가중치는 0 이다.
    pub fn rrf_weighted(k: f32, weights: Vec<(ScorerId, f32)>) -> Self {
        Fusion::Rrf {
            k,
            weights,
            axis_k: Vec::new(),
        }
    }

    /// 축마다 `k` 를 따로 준 순위 융합. `axis_k` 에 없는 축은 `k` 를 쓴다. `weights` 가
    /// 비어 있으면 모든 축이 1.0 이다.
    pub fn rrf_per_axis(
        k: f32,
        weights: Vec<(ScorerId, f32)>,
        axis_k: Vec<(ScorerId, f32)>,
    ) -> Self {
        Fusion::Rrf { k, weights, axis_k }
    }

    /// 이 축이 쓰는 순위 융합의 `k`. 순위 융합이 아니면 `None`.
    pub fn k_of(&self, id: &ScorerId) -> Option<f32> {
        match self {
            Fusion::Rrf { k, axis_k, .. } => Some(
                axis_k
                    .iter()
                    .find(|(axis, _)| axis == id)
                    .map_or(*k, |(_, v)| *v),
            ),
            _ => None,
        }
    }

    /// 사용자가 준 가중치 목록. 최댓값 융합에는 없다.
    pub fn weights(&self) -> &[(ScorerId, f32)] {
        match self {
            Fusion::WeightedSum { weights } | Fusion::Rrf { weights, .. } => weights,
            Fusion::Max => &[],
        }
    }

    /// 이 축의 원래 가중치. 목록이 비어 있으면 1.0, 목록에 없으면 0 이다.
    pub(crate) fn raw_weight(&self, id: &ScorerId) -> f32 {
        let weights = self.weights();
        if weights.is_empty() {
            return 1.0;
        }
        weights
            .iter()
            .find(|(k, _)| k == id)
            .map_or(0.0, |(_, w)| *w)
    }

    /// 이 방식의 이름. 오류 메시지와 감사 출력에 쓰인다.
    pub fn name(&self) -> &'static str {
        self.method().name()
    }

    /// 이 척도를 받아들이는가.
    pub fn accepts(&self, scale: ScoreScale) -> bool {
        match self {
            Fusion::Rrf { .. } => true,
            Fusion::WeightedSum { .. } | Fusion::Max => scale == ScoreScale::Unit,
        }
    }

    pub(crate) fn method(&self) -> FusionMethod {
        match self {
            Fusion::WeightedSum { .. } => FusionMethod::WeightedSum,
            Fusion::Rrf { .. } => FusionMethod::Rrf,
            Fusion::Max => FusionMethod::Max,
        }
    }
}

/// 풀 안의 분포로 한 축의 값을 고쳐 놓는 방법.
///
/// 로짓이나 BM25 점수처럼 범위가 정해지지 않은 축은 그대로 더할 수 없다. 고정된 변환
/// ([`Normalizer`](crate::Normalizer))을 알면 그것을 쓰고, 모르면 2단계 풀에 들어온 값들의
/// 분포로 맞춘다. 값 기반 융합에서 순위 융합보다 나은 결과를 낼 수 있고 정규화 방법의 선택에는
/// 덜 민감하다는 분석이 있다(Bruch 외 2023, arXiv:2210.11934).
///
/// **풀이 달라지면 값이 달라진다.** 통계는 그 실행의 풀에서 실제로 관측된 값으로만 낸다.
/// 결측을 대체한 값은 통계에 넣지 않고 같은 변환만 거친다. 풀은 입력 순서와 무관하게 정해지므로
/// 결정성은 유지된다. 감사 기록에는 원래 값과 고친 값이 함께 남는다.
///
/// 값이 모두 같아 퍼짐이 없을 때는 아래 표의 고정값을 준다. 그 축은 순위를 가르지 못한다.
///
/// | 방법 | 식 | 퍼짐이 없을 때 |
/// | --- | --- | --- |
/// | [`MinMax`](Self::MinMax) | `(v - min) / (max - min)` | 0.5 |
/// | [`FloorMax`](Self::FloorMax) | `(v - floor) / (max - floor)` | 0 |
/// | [`ZScore`](Self::ZScore) | `(v - 평균) / 표준편차` | 0 |
/// | [`ThreeSigma`](Self::ThreeSigma) | `(v - (평균 - 3σ)) / 6σ`, 0 과 1 사이로 자름 | 0.5 |
#[derive(Clone, Copy, PartialEq, Debug)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[non_exhaustive]
pub enum PoolNorm {
    /// 풀의 최솟값을 0, 최댓값을 1 로.
    MinMax,
    /// 최솟값 자리에 그 축이 이론적으로 가질 수 있는 가장 작은 값을 쓴다. 풀에서 가장 나쁜
    /// 후보가 0 으로 눌리지 않는다. 내적 유사도면 -1, BM25 면 0 이다.
    FloorMax {
        /// 그 축의 이론적 최솟값.
        floor: f32,
    },
    /// 평균 0, 표준편차 1 로. 결과가 0 과 1 사이에 묶이지 않는다.
    ZScore,
    /// 평균에서 표준편차 셋만큼 아래를 0, 위를 1 로. 벗어난 값은 잘린다.
    ThreeSigma,
}

impl PoolNorm {
    /// 감사 출력에 쓰는 이름.
    pub fn name(&self) -> &'static str {
        match self {
            PoolNorm::MinMax => "min_max",
            PoolNorm::FloorMax { .. } => "floor_max",
            PoolNorm::ZScore => "z_score",
            PoolNorm::ThreeSigma => "three_sigma",
        }
    }
}

/// 한 축의 풀 통계. 관측된 값이 없으면 모두 0 이다.
#[derive(Clone, Copy, Default)]
pub(crate) struct PoolStats {
    min: f64,
    max: f64,
    mean: f64,
    std: f64,
}

impl PoolStats {
    pub(crate) fn of(values: impl Iterator<Item = f32>) -> Self {
        let v: Vec<f64> = values.map(f64::from).collect();
        if v.is_empty() {
            return PoolStats::default();
        }
        let n = v.len() as f64;
        let mean = v.iter().sum::<f64>() / n;
        let var = v.iter().map(|x| (x - mean) * (x - mean)).sum::<f64>() / n;
        PoolStats {
            min: v.iter().copied().fold(f64::INFINITY, f64::min),
            max: v.iter().copied().fold(f64::NEG_INFINITY, f64::max),
            mean,
            std: var.sqrt(),
        }
    }

    pub(crate) fn apply(&self, norm: PoolNorm, value: f32) -> f32 {
        let v = f64::from(value);
        let out = match norm {
            PoolNorm::MinMax if self.max > self.min => (v - self.min) / (self.max - self.min),
            PoolNorm::MinMax => 0.5,
            PoolNorm::FloorMax { floor } if self.max > f64::from(floor) => {
                (v - f64::from(floor)) / (self.max - f64::from(floor))
            }
            PoolNorm::FloorMax { .. } => 0.0,
            PoolNorm::ZScore if self.std > 0.0 => (v - self.mean) / self.std,
            PoolNorm::ZScore => 0.0,
            PoolNorm::ThreeSigma if self.std > 0.0 => {
                ((v - (self.mean - 3.0 * self.std)) / (6.0 * self.std)).clamp(0.0, 1.0)
            }
            PoolNorm::ThreeSigma => 0.5,
        };
        out as f32
    }
}

/// 융합 기록에 실리는 방식 이름.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum FusionMethod {
    /// 가중합.
    WeightedSum,
    /// 순위 융합.
    Rrf,
    /// 최댓값.
    Max,
}

impl FusionMethod {
    /// 감사 출력에 쓰이는 이름.
    pub fn name(&self) -> &'static str {
        match self {
            FusionMethod::WeightedSum => "weighted_sum",
            FusionMethod::Rrf => "rrf",
            FusionMethod::Max => "max",
        }
    }
}

/// 한 축이 융합에 실제로 넣은 입력.
#[derive(Clone, Copy, PartialEq, Debug)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum FusionInput {
    /// 채점기가 낸 값 그대로.
    Value(f32),
    /// 풀 안에서의 순위(1 부터). 순위 융합에서만 나온다.
    Rank(u32),
    /// 같은 값이 여럿이라 `first` 위부터 `last` 위까지를 함께 차지한 순위 구간.
    /// 기여값은 그 구간 역수 `1 / (k + r)` 의 평균에 가중치를 곱한 것이다.
    TiedRank {
        /// 구간의 첫 순위(1 부터).
        first: u32,
        /// 구간의 마지막 순위.
        last: u32,
    },
    /// 풀 분포로 고친 값. 융합에는 `value` 가 들어갔다.
    Normalized {
        /// 고치기 전의 값. 결측을 대체했다면 그 대체값이다.
        raw: f32,
        /// 고친 뒤의 값.
        value: f32,
        /// 어떤 방법으로 고쳤는가.
        method: PoolNorm,
        /// `raw` 가 채점기가 낸 값이 아니라 [`MissingPolicy::Impute`] 의 대체값인가.
        imputed: bool,
    },
    /// 값이 없어 [`MissingPolicy::Impute`] 로 대체된 값.
    Imputed(f32),
    /// 값이 없어 [`MissingPolicy::Skip`] 으로 빠진 축.
    Skipped,
}

impl FusionInput {
    /// 이 축이 융합에 실제로 참여했는가.
    pub fn is_used(&self) -> bool {
        !matches!(self, FusionInput::Skipped)
    }
}

/// 융합에 참여한 축 하나의 기록.
#[derive(Clone, PartialEq, Debug)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct FusionTerm {
    /// 어느 축인가.
    pub scorer: ScorerId,
    /// 무엇을 넣었는가.
    pub input: FusionInput,
    /// 재정규화까지 반영된 실효 가중치. 빠진 축은 0 이다.
    pub weight: f32,
    /// 이 축이 최종 점수에 실제로 기여한 값.
    pub contribution: f32,
    /// 이 축이 쓴 순위 융합의 `k`. 순위 융합에 참여한 축에만 있다.
    pub k: Option<f32>,
}

/// 어떻게 합쳤는가.
///
/// [`recompute`](Self::recompute) 가 이 기록만으로 최종 점수를 다시 만들어 낸다.
/// 근거 재현 불변식이 그 값과 [`Ranked::fused`](crate::Ranked::fused) 의 일치를 요구한다.
#[derive(Clone, PartialEq, Debug)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct FusionTrace {
    /// 어떤 방식으로 합쳤는가.
    pub method: FusionMethod,
    /// 순위 융합의 기본 `k`. 다른 방식에서는 `None`. 축마다 따로 준 값은
    /// [`FusionTerm::k`] 에 있다.
    pub k: Option<f32>,
    /// 결측을 어떻게 다뤘는가.
    pub missing: MissingPolicy,
    /// 축별 기록. 등록 순서대로다.
    pub terms: Vec<FusionTerm>,
}

impl FusionTrace {
    /// 기록만으로 최종 점수를 다시 계산한다.
    ///
    /// 가중합과 순위 융합은 기여값의 합이고, 최댓값은 기여값의 최대다. 참여한 축이
    /// 하나도 없으면 0 이다.
    pub fn recompute(&self) -> f32 {
        let used = self
            .terms
            .iter()
            .filter(|t| t.input.is_used())
            .map(|t| t.contribution);

        match self.method {
            FusionMethod::WeightedSum | FusionMethod::Rrf => used.sum(),
            FusionMethod::Max => used
                .fold(None::<f32>, |acc, v| Some(acc.map_or(v, |a| a.max(v))))
                .unwrap_or(0.0),
        }
    }

    /// 실제로 융합에 참여한 축의 수.
    pub fn used_axes(&self) -> usize {
        self.terms.iter().filter(|t| t.input.is_used()).count()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn term(name: &str, input: FusionInput, weight: f32, contribution: f32) -> FusionTerm {
        FusionTerm {
            scorer: ScorerId::new(name),
            input,
            weight,
            contribution,
            k: None,
        }
    }

    #[test]
    fn pool_statistics_follow_the_table() {
        let s = PoolStats::of([2.0f32, 4.0, 6.0].into_iter());
        assert_eq!(s.apply(PoolNorm::MinMax, 2.0), 0.0);
        assert_eq!(s.apply(PoolNorm::MinMax, 5.0), 0.75);
        assert_eq!(s.apply(PoolNorm::FloorMax { floor: 0.0 }, 3.0), 0.5);
        assert_eq!(s.apply(PoolNorm::ZScore, 4.0), 0.0);
        assert!((s.apply(PoolNorm::ZScore, 6.0) - 1.224_744_9).abs() < 1e-6);
        assert_eq!(s.apply(PoolNorm::ThreeSigma, 4.0), 0.5);
        assert_eq!(s.apply(PoolNorm::ThreeSigma, 100.0), 1.0);

        // 퍼짐이 없으면 표의 고정값이다.
        let flat = PoolStats::of([3.0f32, 3.0].into_iter());
        assert_eq!(flat.apply(PoolNorm::MinMax, 3.0), 0.5);
        assert_eq!(flat.apply(PoolNorm::FloorMax { floor: 3.0 }, 3.0), 0.0);
        assert_eq!(flat.apply(PoolNorm::ZScore, 3.0), 0.0);
        assert_eq!(flat.apply(PoolNorm::ThreeSigma, 3.0), 0.5);
    }

    #[test]
    fn an_axis_without_its_own_k_uses_the_default() {
        let f = Fusion::rrf_per_axis(60.0, Vec::new(), vec![(ScorerId::new("bm25"), 20.0)]);
        assert_eq!(f.k_of(&ScorerId::new("bm25")), Some(20.0));
        assert_eq!(f.k_of(&ScorerId::new("dense")), Some(60.0));
        assert_eq!(Fusion::Max.k_of(&ScorerId::new("dense")), None);
    }

    #[test]
    fn weighted_sum_recomputes_from_the_trace_alone() {
        let trace = FusionTrace {
            method: FusionMethod::WeightedSum,
            k: None,
            missing: MissingPolicy::Skip,
            terms: vec![
                term("a", FusionInput::Value(0.8), 0.5, 0.4),
                term("b", FusionInput::Value(0.6), 0.5, 0.3),
                term("c", FusionInput::Skipped, 0.0, 0.0),
            ],
        };
        assert!((trace.recompute() - 0.7).abs() < 1e-6);
        assert_eq!(trace.used_axes(), 2);
    }

    #[test]
    fn max_recomputes_as_the_largest_contribution() {
        let trace = FusionTrace {
            method: FusionMethod::Max,
            k: None,
            missing: MissingPolicy::Skip,
            terms: vec![
                term("a", FusionInput::Value(0.3), 1.0, 0.3),
                term("b", FusionInput::Value(0.9), 1.0, 0.9),
            ],
        };
        assert!((trace.recompute() - 0.9).abs() < 1e-6);
    }

    #[test]
    fn an_all_skipped_trace_recomputes_to_zero() {
        let trace = FusionTrace {
            method: FusionMethod::Max,
            k: None,
            missing: MissingPolicy::Skip,
            terms: vec![term("a", FusionInput::Skipped, 0.0, 0.0)],
        };
        assert_eq!(trace.recompute(), 0.0);
    }

    #[test]
    fn rrf_accepts_every_scale_and_the_others_do_not() {
        let rrf = Fusion::rrf();
        let sum = Fusion::weighted_sum();
        for scale in [ScoreScale::Unit, ScoreScale::Unbounded, ScoreScale::Rank] {
            assert!(rrf.accepts(scale));
        }
        assert!(sum.accepts(ScoreScale::Unit));
        assert!(!sum.accepts(ScoreScale::Unbounded));
        assert!(!sum.accepts(ScoreScale::Rank));
        assert!(!Fusion::Max.accepts(ScoreScale::Rank));
    }
}
