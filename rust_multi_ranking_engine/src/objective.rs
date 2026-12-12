//! 집합 목적함수와 한계 이득.
//!
//! 후보별 독립 점수의 합이 아닌 목적함수를 지원한다. 검색 결과를 고를 때 실제 목표는
//! 보통 이런 모양이다.
//!
//! ```text
//! 목표:  관련성(S) + 포괄성(S) + 연결성(S) - 중복성(S)  을 최대화
//! ```
//!
//! 관련성과 연결성은 후보별로 계산되지만 포괄성과 중복성은 집합 전체의 함수다.
//! 세 번째 문서의 가치는 앞의 둘이 무엇이었느냐에 달려 있다.
//!
//! # 설계서에서 달라진 점: 목적함수는 대체가 아니라 덧셈이다
//!
//! 설계서는 목적함수를 주지 않으면 기본값이 모듈러(융합 점수의 합)라고 적었다.
//! 그런데 [`SetObjective::marginal_gain`] 은 `selected` 와 `candidate` 만 받고 융합
//! 점수를 못 본다. 목적함수가 모듈러 항을 **대체**하면 위 식의 관련성 항을 쓸 방법이
//! 사라진다.
//!
//! 그래서 엔진은 이렇게 합친다.
//!
//! ```text
//! 총 이득(S, c) = 융합점수(c) + marginal_gain(S, c)
//! ```
//!
//! 목적함수를 주지 않으면 `marginal_gain` 이 항상 0 인 것과 같아 총 이득이 융합 점수가
//! 되고, 설계서가 말한 "기본값은 모듈러"가 그대로 성립한다. 목적함수는 모듈러 항 위에
//! 얹는 보정이 된다.
//!
//! 보장 계수도 이 합성 위에서 성립한다. 모듈러 함수와 서브모듈러 함수의 합은
//! 서브모듈러이고, 융합 점수가 음이 아니면 단조성도 유지된다.

use std::collections::HashSet;
use std::hash::Hash;
use std::sync::atomic::{AtomicBool, Ordering};

/// 원소별 가중치 함수. [`Coverage::weighted`] 가 받는다.
type WeightFn<K> = Box<dyn Fn(&K) -> f32 + Sync>;

/// 집합 전체를 보는 목적함수.
///
/// # 계약
///
/// `marginal_gain(S, c)` 는 `S` 에 `c` 를 더했을 때 늘어나는 값이다. 같은 `(S, c)` 에
/// 대해 항상 같은 값을 돌려줘야 한다. `S` 의 원소 순서가 달라도 값이 같아야 한다 --
/// 순서에 의존하면 결정성이 탐욕의 진행 순서에 묶인다.
///
/// `is_submodular` 를 참으로 선언하는 것은 [`SetConstraint::is_matroid`](crate::SetConstraint::is_matroid)
/// 와 같은 성격의 약속이다. 엔진이 증명하지 않고 선언받는다. 잘못 선언하면 결과에
/// 실리는 보장 계수가 근거를 잃는다.
pub trait SetObjective<C>: Sync {
    /// 현재 선택에 이 후보를 더했을 때의 이득.
    fn marginal_gain(&self, selected: &[&C], candidate: &C) -> f32;

    /// 서브모듈러인가. 참이면 탐욕에 보장 계수가 붙는다.
    ///
    /// 개수 제한만 있으면 `1 - 1/e`(약 0.632), 매트로이드 하나가 걸리면 `1/2`,
    /// 추가 집합 제약 없이 `Budget::Tokens`를 쓰면 `1/2` 다. 자세한 표는
    /// [`Selection::guarantee`](crate::Selection::guarantee) 문서에 있다.
    fn is_submodular(&self) -> bool;

    /// 지금까지 계산하는 동안 서브모듈러 선언의 전제가 지켜졌는가.
    ///
    /// 엔진은 실행이 끝난 뒤 이 값을 묻고, 거짓이면 보장 계수를 결과에 싣지 않는다.
    /// 기본 구현은 언제나 참이다. [`Coverage`] 는 음수나 유한하지 않은 원소 가중치를 만나면
    /// 거짓을 돌려준다. 음수 가중치가 섞인 피복 함수는 서브모듈러가 아니기 때문이다.
    fn assumptions_hold(&self) -> bool {
        true
    }
}

/// 포괄성 목적함수. 후보가 덮는 원소들의 합집합 크기를 최대화한다.
///
/// 이미 덮인 원소를 다시 덮어도 이득이 없으므로 한계 이득이 단조 감소한다. 그것이
/// 서브모듈러의 정의이고, 이 함수는 그 성질이 증명된 형태(최대 피복, maximum coverage)라
/// [`is_submodular`](SetObjective::is_submodular) 가 참이어도 근거가 있다.
///
/// 원소별 가중치를 주지 않으면 전부 1.0 이다.
pub struct Coverage<C, K, F> {
    cover: F,
    weight: Option<WeightFn<K>>,
    /// 음수나 유한하지 않은 가중치를 한 번이라도 만났는가. 한 번 서면 내려가지 않는다.
    bad_weight: AtomicBool,
    _marker: std::marker::PhantomData<fn(&C) -> K>,
}

impl<C, K, F> Coverage<C, K, F>
where
    K: Eq + Hash,
    F: Fn(&C) -> Vec<K> + Sync,
{
    /// 후보가 덮는 원소들을 뽑는 함수로 목적함수를 만든다.
    pub fn new(cover: F) -> Self {
        Coverage {
            cover,
            weight: None,
            bad_weight: AtomicBool::new(false),
            _marker: std::marker::PhantomData,
        }
    }

    /// 원소별 가중치를 준다.
    ///
    /// 가중치는 유한한 0 이상이어야 서브모듈러 보장이 성립한다. 어긋난 값도 그대로 쓰지만
    /// 만난 사실을 기록해 두고, 엔진은 그 실행 결과에 보장 계수를 싣지 않는다.
    pub fn weighted(mut self, weight: impl Fn(&K) -> f32 + Sync + 'static) -> Self {
        self.weight = Some(Box::new(weight));
        self
    }

    fn weight_of(&self, k: &K) -> f32 {
        let w = match &self.weight {
            Some(f) => f(k),
            None => 1.0,
        };
        if !(w.is_finite() && w >= 0.0) {
            self.bad_weight.store(true, Ordering::Relaxed);
        }
        w
    }
}

impl<C, K, F> SetObjective<C> for Coverage<C, K, F>
where
    C: Sync,
    K: Eq + Hash + Sync,
    F: Fn(&C) -> Vec<K> + Sync,
{
    fn marginal_gain(&self, selected: &[&C], candidate: &C) -> f32 {
        let mut covered: HashSet<K> = HashSet::new();
        for s in selected {
            covered.extend((self.cover)(s));
        }

        let mut gain = 0.0f32;
        let mut fresh: HashSet<K> = HashSet::new();
        for k in (self.cover)(candidate) {
            if !covered.contains(&k) && !fresh.contains(&k) {
                gain += self.weight_of(&k);
                fresh.insert(k);
            }
        }
        gain
    }

    fn is_submodular(&self) -> bool {
        true
    }

    fn assumptions_hold(&self) -> bool {
        !self.bad_weight.load(Ordering::Relaxed)
    }
}

/// 수요 가중 시설 입지 목적함수.
///
/// 채워야 할 정보 수요가 `m` 개 있고 수요 `j` 의 무게가 `w_j` 일 때, 고른 집합의 값은 수요마다
/// 그 수요를 가장 잘 받쳐 주는 후보의 유사도를 무게로 더한 것이다.
///
/// ```text
/// F(S) = Σ_j  w_j · max_{s ∈ S} max(sim(s, j), 0)
/// ```
///
/// 수요는 하위 질의, 질문의 측면, 덮어야 할 주제 같은 것이다. [`Coverage`] 가 "덮었다, 못
/// 덮었다" 둘로 세는 것과 달리 얼마나 잘 받치는지를 연속값으로 센다. 이미 잘 받쳐진 수요를
/// 조금 더 잘 받치는 후보는 그 차이만큼만 이득을 얻는다.
///
/// 수요 하나에 대한 `max` 는 단조 서브모듈러이고, 음이 아닌 무게로 더한 것도 그렇다
/// (Zhang, Jia, Zhu, Covering the Unseen, arXiv:2606.29328, Lemma 1 과 Proposition 2).
/// 그래서 [`is_submodular`](SetObjective::is_submodular) 가 참이고 탐욕의 보장 계수와 인증
/// 상한이 그대로 걸린다. 무게가 음수거나 유한하지 않으면, 또는 유사도가 유한하지 않으면
/// 그 실행의 보장을 내린다. 음수 유사도는 0 으로 본다.
///
/// 그 논문은 관련성을 수요의 무게 안에 넣고 이 식만 최대화한다. 이 엔진은 다르게 합친다.
/// 총 이득이 융합 점수에 이 함수의 한계 이득을 **더한** 값이므로, 무게의 크기가 관련성과
/// 포괄성 사이의 균형을 정한다. 무게의 합을 융합 점수의 크기에 맞춰 준다.
///
/// 한계 이득 한 번에 유사도 함수를 `(선택 수 + 1) × m` 번 부른다. 유사도가 비싸면 후보에
/// 미리 계산해 담아 두고 꺼내 쓴다.
pub struct FacilityLocation<C, F> {
    weights: Vec<f32>,
    similarity: F,
    /// 전제에 어긋난 무게나 유사도를 만났는가. 한 번 서면 내려가지 않는다.
    flagged: AtomicBool,
    _marker: std::marker::PhantomData<fn(&C)>,
}

impl<C, F> FacilityLocation<C, F>
where
    F: Fn(&C, usize) -> f32 + Sync,
{
    /// 수요별 무게와, 후보가 수요 `j` 를 받치는 정도를 돌려주는 함수로 만든다.
    pub fn new(weights: Vec<f32>, similarity: F) -> Self {
        let bad = weights.iter().any(|w| !(w.is_finite() && *w >= 0.0));
        FacilityLocation {
            weights,
            similarity,
            flagged: AtomicBool::new(bad),
            _marker: std::marker::PhantomData,
        }
    }

    fn support(&self, c: &C, demand: usize) -> f32 {
        let v = (self.similarity)(c, demand);
        if !v.is_finite() {
            self.flagged.store(true, Ordering::Relaxed);
            return 0.0;
        }
        v.max(0.0)
    }
}

impl<C, F> SetObjective<C> for FacilityLocation<C, F>
where
    C: Sync,
    F: Fn(&C, usize) -> f32 + Sync,
{
    fn marginal_gain(&self, selected: &[&C], candidate: &C) -> f32 {
        let mut gain = 0.0f32;
        for (j, w) in self.weights.iter().enumerate() {
            let held = selected
                .iter()
                .map(|s| self.support(s, j))
                .fold(0.0f32, f32::max);
            let offered = self.support(candidate, j);
            if offered > held {
                gain += w * (offered - held);
            }
        }
        gain
    }

    fn is_submodular(&self) -> bool {
        true
    }

    fn assumptions_hold(&self) -> bool {
        !self.flagged.load(Ordering::Relaxed)
    }
}

/// 후보 둘의 유사도를 내는 함수. [`DiversityGate`] 가 받는다.
type PairFn<C> = Box<dyn Fn(&C, &C) -> f32 + Sync>;

/// 다양화가 필요한 풀에서만 목적함수를 켜는 문.
///
/// 중복이 없는 풀에서 다양화는 관련성 높은 후보를 밀어내 결과를 나쁘게 만들 수 있다. 다양화의
/// 효과가 풀의 중복 정도에 달려 있다는 분석이 있고, 거기서 나온 규칙이 이것이다(Brouillette 외,
/// Finding the Right Balance, arXiv:2610.09412). 융합 점수 상위 `k` 개가 사실상 몇 개의 서로
/// 다른 문서인지를 재서, 그 수가 질의에 필요한 증거의 수 `h` 보다 작을 때만 다양화한다.
///
/// ```text
/// T = Vendi(상위 k 개의 유사도 행렬)        1 이상 k 이하
/// T < min(h, k) 이면 목적함수를 쓰고, 아니면 융합 점수만으로 고른다
/// ```
///
/// Vendi 점수는 유사도 행렬을 크기로 나눈 것의 고윳값 엔트로피에 지수를 씌운 값이다
/// (Friedman, Dieng, The Vendi Score, arXiv:2210.02410). 모두 같은 문서면 1, 서로 전혀
/// 닮지 않았으면 `k` 다. 유사도는 같은 후보끼리 1 이 되는 대칭 함수여야 하고, 코사인
/// 유사도가 그 예다.
///
/// 문이 닫히면 그 실행은 목적함수가 없는 것과 같다. 융합 점수의 합만 최대화하므로 선택이
/// 모듈러가 되고, 결과의 보장도 그 구조를 따른다. 문이 어떻게 판정했는지는
/// [`Selection::diversity`](crate::Selection::diversity) 에 남는다.
///
/// **`h` 는 엔진이 알 수 없다.** 그 논문의 실험은 정답 표기에서 `h` 를 가져왔고, 표기 없이
/// 추정하는 방법은 시험하지 않았다고 밝힌다. 질의가 한 가지 사실만 묻는다면 1 을 준다. 그때는
/// 문이 열리지 않는다. 판정 식은 논문 본문 일부를 요약으로만 확인했다.
///
/// 판정에 `k × k` 고윳값 분해가 한 번 든다. `k` 가 수십 개일 때를 상정한다.
pub struct DiversityGate<C> {
    evidence: usize,
    top: Option<usize>,
    similarity: PairFn<C>,
}

/// 문턱과 같은 값을 반올림 오차 때문에 "모자라다"로 읽지 않으려는 여유.
const GATE_TOLERANCE: f32 = 1e-3;

impl<C> DiversityGate<C> {
    /// 질의에 필요한 증거의 수와 후보 둘의 유사도 함수로 만든다.
    pub fn new(evidence: usize, similarity: impl Fn(&C, &C) -> f32 + Sync + 'static) -> Self {
        DiversityGate {
            evidence,
            top: None,
            similarity: Box::new(similarity),
        }
    }

    /// 융합 점수 상위 몇 개를 볼 것인가. 주지 않으면 개수 예산의 `K` 를 쓴다. 배낭형
    /// 예산에는 `K` 가 없으므로 반드시 줘야 한다.
    pub fn top(mut self, n: usize) -> Self {
        self.top = Some(n);
        self
    }

    pub(crate) fn evidence(&self) -> usize {
        self.evidence
    }

    pub(crate) fn examined(&self) -> Option<usize> {
        self.top
    }

    /// 이 후보들이 사실상 몇 개의 서로 다른 것인가와, 그래서 다양화할 것인가.
    pub(crate) fn judge(&self, items: &[&C]) -> (f32, f32, bool) {
        let n = items.len();
        let mut kernel = vec![0.0f64; n * n];
        for i in 0..n {
            kernel[i * n + i] = 1.0;
            for j in (i + 1)..n {
                let a = (self.similarity)(items[i], items[j]);
                let b = (self.similarity)(items[j], items[i]);
                let s = f64::from(a + b) / 2.0;
                let s = if s.is_finite() { s } else { 0.0 };
                kernel[i * n + j] = s;
                kernel[j * n + i] = s;
            }
        }
        let distinct = vendi(&mut kernel, n) as f32;
        let required = self.evidence.min(n) as f32;
        (distinct, required, distinct < required - GATE_TOLERANCE)
    }
}

/// Vendi 점수. `kernel` 은 대각이 1 인 `n × n` 대칭 행렬이고 계산하면서 망가진다.
fn vendi(kernel: &mut [f64], n: usize) -> f64 {
    if n == 0 {
        return 0.0;
    }
    let eigen = symmetric_eigenvalues(kernel, n);
    // 음수 고윳값은 유사도 행렬이 양의 준정부호가 아니라는 뜻이다. 0 으로 보고 나머지를
    // 다시 합이 1 이 되게 맞춘다.
    let total: f64 = eigen.iter().map(|v| v.max(0.0)).sum();
    if total <= 0.0 {
        return 1.0;
    }
    let entropy: f64 = eigen
        .iter()
        .map(|v| v.max(0.0) / total)
        .filter(|p| *p > 0.0)
        .map(|p| -p * p.ln())
        .sum();
    entropy.exp()
}

/// 대칭 행렬의 고윳값. 순환 야코비 회전으로 대각화한다. 의존성 없이 작은 행렬을 다루려는 것이다.
fn symmetric_eigenvalues(a: &mut [f64], n: usize) -> Vec<f64> {
    for _sweep in 0..64 {
        let mut off = 0.0f64;
        for p in 0..n {
            for q in (p + 1)..n {
                off += a[p * n + q] * a[p * n + q];
            }
        }
        if off < 1e-22 {
            break;
        }
        for p in 0..n {
            for q in (p + 1)..n {
                let apq = a[p * n + q];
                if apq.abs() < 1e-300 {
                    continue;
                }
                let theta = (a[q * n + q] - a[p * n + p]) / (2.0 * apq);
                let t = theta.signum() / (theta.abs() + (theta * theta + 1.0).sqrt());
                let t = if theta == 0.0 { 1.0 } else { t };
                let c = 1.0 / (t * t + 1.0).sqrt();
                let s = t * c;
                for k in 0..n {
                    let akp = a[k * n + p];
                    let akq = a[k * n + q];
                    a[k * n + p] = c * akp - s * akq;
                    a[k * n + q] = s * akp + c * akq;
                }
                for k in 0..n {
                    let apk = a[p * n + k];
                    let aqk = a[q * n + k];
                    a[p * n + k] = c * apk - s * aqk;
                    a[q * n + k] = s * apk + c * aqk;
                }
            }
        }
    }
    (0..n).map(|i| a[i * n + i]).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn vendi_of(rows: &[&[f64]]) -> f64 {
        let n = rows.len();
        let mut k: Vec<f64> = rows.iter().flat_map(|r| r.iter().copied()).collect();
        vendi(&mut k, n)
    }

    #[test]
    fn the_vendi_score_counts_distinct_items() {
        // 서로 전혀 닮지 않은 넷은 넷이다.
        let eye = vendi_of(&[
            &[1.0, 0.0, 0.0, 0.0],
            &[0.0, 1.0, 0.0, 0.0],
            &[0.0, 0.0, 1.0, 0.0],
            &[0.0, 0.0, 0.0, 1.0],
        ]);
        assert!((eye - 4.0).abs() < 1e-9);
        // 모두 같은 셋은 하나다.
        let ones = vendi_of(&[&[1.0, 1.0, 1.0], &[1.0, 1.0, 1.0], &[1.0, 1.0, 1.0]]);
        assert!((ones - 1.0).abs() < 1e-9);
        // 똑같은 것 두 쌍은 둘이다.
        let pairs = vendi_of(&[
            &[1.0, 1.0, 0.0, 0.0],
            &[1.0, 1.0, 0.0, 0.0],
            &[0.0, 0.0, 1.0, 1.0],
            &[0.0, 0.0, 1.0, 1.0],
        ]);
        assert!((pairs - 2.0).abs() < 1e-9);
        // 일반 행렬: 고윳값이 1.5 와 0.5 인 2x2. exp(H(0.75, 0.25)).
        let mixed = vendi_of(&[&[1.0, 0.5], &[0.5, 1.0]]);
        let expected = (-(0.75f64 * 0.75f64.ln() + 0.25 * 0.25f64.ln())).exp();
        assert!((mixed - expected).abs() < 1e-9);
    }

    #[test]
    fn jacobi_recovers_known_eigenvalues() {
        // 고윳값이 1, 2, 4 인 대칭 행렬([[2,1,0],[1,3,1],[0,1,2]]).
        let mut a = vec![2.0, 1.0, 0.0, 1.0, 3.0, 1.0, 0.0, 1.0, 2.0];
        let mut e = symmetric_eigenvalues(&mut a, 3);
        e.sort_by(f64::total_cmp);
        for (got, want) in e.iter().zip([1.0, 2.0, 4.0]) {
            assert!((got - want).abs() < 1e-9, "{got} != {want}");
        }
    }

    #[test]
    fn facility_location_pays_only_for_the_improvement() {
        struct Item([f32; 2]);
        let obj = FacilityLocation::new(vec![2.0, 1.0], |c: &Item, j: usize| c.0[j]);
        let a = Item([0.8, 0.1]);
        let b = Item([0.9, -0.5]);
        let c = Item([0.2, 0.7]);
        assert!((obj.marginal_gain(&[], &a) - (2.0 * 0.8 + 0.1)).abs() < 1e-6);
        // 첫 수요는 0.8 에서 0.9 로만 나아지고, 음수 유사도는 0 이다.
        assert!((obj.marginal_gain(&[&a], &b) - 2.0 * 0.1).abs() < 1e-6);
        assert!((obj.marginal_gain(&[&a, &b], &c) - 0.6).abs() < 1e-6);
        // 집합이 커지면 같은 후보의 이득은 줄어든다.
        assert!(obj.marginal_gain(&[&a], &c) >= obj.marginal_gain(&[&a, &b], &c));
        assert!(obj.assumptions_hold());

        let bad = FacilityLocation::new(vec![-1.0], |c: &Item, j: usize| c.0[j]);
        assert!(!bad.assumptions_hold());
        let nan = FacilityLocation::new(vec![1.0], |_: &Item, _| f32::NAN);
        assert_eq!(nan.marginal_gain(&[], &a), 0.0);
        assert!(!nan.assumptions_hold());
    }

    struct Doc(Vec<u32>);

    fn objective() -> Coverage<Doc, u32, impl Fn(&Doc) -> Vec<u32> + Sync> {
        Coverage::new(|d: &Doc| d.0.clone())
    }

    #[test]
    fn coverage_gain_shrinks_as_the_set_grows() {
        let obj = objective();
        let a = Doc(vec![1, 2, 3]);
        let b = Doc(vec![3, 4]);

        assert_eq!(obj.marginal_gain(&[], &a), 3.0);
        assert_eq!(obj.marginal_gain(&[&a], &b), 1.0);
        assert_eq!(obj.marginal_gain(&[&a, &b], &Doc(vec![1, 4])), 0.0);
    }

    #[test]
    fn duplicate_elements_inside_one_candidate_count_once() {
        let obj = objective();
        assert_eq!(obj.marginal_gain(&[], &Doc(vec![7, 7, 7])), 1.0);
    }

    #[test]
    fn weights_scale_the_gain() {
        let obj = Coverage::new(|d: &Doc| d.0.clone()).weighted(|k: &u32| *k as f32);
        assert_eq!(obj.marginal_gain(&[], &Doc(vec![2, 5])), 7.0);
    }

    #[test]
    fn a_negative_weight_is_kept_but_withdraws_the_assumption() {
        let obj = Coverage::new(|d: &Doc| d.0.clone()).weighted(
            |k: &u32| {
                if *k == 1 {
                    -5.0
                } else {
                    1.0
                }
            },
        );
        assert!(obj.assumptions_hold());
        assert_eq!(obj.marginal_gain(&[], &Doc(vec![1, 2])), -4.0);
        assert!(!obj.assumptions_hold());
    }

    #[test]
    fn gain_does_not_depend_on_the_order_of_the_selected_set() {
        let obj = objective();
        let a = Doc(vec![1, 2]);
        let b = Doc(vec![2, 3]);
        let c = Doc(vec![3, 4]);
        assert_eq!(
            obj.marginal_gain(&[&a, &b], &c),
            obj.marginal_gain(&[&b, &a], &c)
        );
    }
}
