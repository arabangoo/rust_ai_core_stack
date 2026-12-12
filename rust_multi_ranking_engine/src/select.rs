//! 스트리밍 유계 힙과 제약 아래 선택.
//!
//! 두 단계로 나뉘는 이유는 스트리밍과 집합 제약이 근본적으로 충돌하기 때문이다.
//! 집합 제약을 보려면 후보 풀이 있어야 하는데 스트리밍은 풀을 만들지 않는 것이 목적이다.
//!
//! ```text
//! 1단계 (스트리밍)   후보 N개 -> 단항 제약 -> 싼 채점기 -> 유계 힙 상위 M개
//!                    메모리 O(M), 시간 O(N log M)
//! 2단계 (풀 위에서)  상위 M개 -> 비싼 채점기 -> 집합 제약 아래 선택 -> 최종 K개
//! ```

use std::cell::Cell;
use std::cmp::{Ordering, Reverse};
use std::collections::BinaryHeap;

use crate::candidate::CandidateId;
use crate::constraint::{ConstraintId, GroupQuota, Requirement, SetConstraint};
use crate::error::{Error, Result};
use crate::evidence::{AssumptionChecks, CutMargin, GuaranteeBasis, KnapsackBranch};
use crate::fuse::FusionTrace;
use crate::objective::SetObjective;

/// 서브모듈러 목적함수에 개수 제한만 걸렸을 때의 탐욕 보장 계수. `1 - 1/e`.
///
/// Nemhauser, Wolsey, Fisher (1978) 의 고전 결과다. **개수 제한에서만 성립한다.**
pub const GUARANTEE_CARDINALITY: f32 = 0.632_120_56;
/// 서브모듈러 목적함수에 매트로이드 하나가 걸렸을 때의 탐욕 보장 계수. `1/2`.
///
/// Fisher, Nemhauser, Wolsey (1978, 두 번째 논문) 의 결과다. 개수 제한의 `1 - 1/e` 를
/// 일반 매트로이드로 그대로 옮길 수 없다는 것이 이 값의 뜻이다.
pub const GUARANTEE_MATROID: f32 = 0.5;
/// 모듈러 목적함수에 배낭형 하나가 걸렸을 때의 탐욕 보장 계수. `1/2`.
///
/// 비율 탐욕과 단일 최고 항목 중 나은 쪽(ModifiedGreedy)의 고전적 결과이고, 이 엔진이
/// 돌리는 Greedy+Max 는 그 두 갈래를 모두 포함하므로 같은 값이 성립한다.
pub const GUARANTEE_KNAPSACK_MODULAR: f32 = 0.5;
/// 서브모듈러 목적함수에 배낭형 하나가 걸렸을 때의 탐욕 보장 계수. `1/2`.
///
/// Greedy+Max 의 보장이다. Avdiukhin, Yaroslavtsev, Zhou, AISTATS 2020 (arXiv:1910.05646), Theorem 1.1.
/// 비용 대비 이득 탐욕의 **모든 중간 해**마다 예산에 들어가는 것 중 이득이 가장 큰 하나를
/// 붙여 보고 가장 좋은 것을 쓴다. 같은 논문의 예 2.1 이 선형 함수에서도 `1/2` 가 빠듯함을 보인다.
///
/// 0.1 은 `(1 - 1/e)/2`(약 0.316)를 실었다. 비율 탐욕과 단위비용 탐욕 중 나은 쪽의
/// 보장이었고(Leskovec et al. 2007), 0.2 가 Greedy+Max 갈래를 더하면서 올라갔다.
///
/// 더 높은 값의 결과가 있다. 단일 항목을 붙이는 변형의 정확한 비율이 약 0.429 라는
/// 2026 년 프리프린트(arXiv 2611.13575)가 있지만 검증 전이라 싣지 않는다. `1 - 1/e` 는
/// 크기 3 부분집합을 전부 열거하는 훨씬 비싼 알고리즘(Sviridenko 2004)의 것이라 쓰지 않는다.
pub const GUARANTEE_KNAPSACK_SUBMODULAR: f32 = 0.5;

/// 배낭형 예산에서 원소 하나를 미리 정하고 Greedy+ 를 돌린 것 중 가장 좋은 것의 보장 계수.
///
/// Feldman, Nutov, Shoham, Practical Budgeted Submodular Maximization(arXiv:2007.04937),
/// Theorem 2. 음이 아닌 단조 서브모듈러 함수와 배낭 제약 하나에서 `(3 - ln 4) / (4 - ln 4)`
/// 이고 약 0.61740 이다. 여기에는 그보다 작지 않게 내림한 값을 둔다. 풀의 모든 후보를 한 번씩
/// 시작 원소로 삼으므로 평가 횟수가 풀 크기의 제곱에 비례한다.
/// [`Engine::knapsack_one_guess`](crate::Engine::knapsack_one_guess) 로 켠다.
pub const GUARANTEE_KNAPSACK_ONE_GUESS: f32 = 0.6174;

/// 1단계 유계 힙에 들어가는 자리 하나.
///
/// 순서는 "좋음"의 순서다. 키가 클수록 좋고, 키가 같으면 식별자가 작을수록 좋다.
/// 동점에 임의 순서를 남기지 않으려는 것이고, 이것이 결정성 불변식의 바닥이다.
#[derive(Debug)]
struct Slot {
    key: f32,
    id: CandidateId,
    index: usize,
}

impl PartialEq for Slot {
    fn eq(&self, other: &Self) -> bool {
        self.cmp(other) == Ordering::Equal
    }
}
impl Eq for Slot {}

impl PartialOrd for Slot {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for Slot {
    fn cmp(&self, other: &Self) -> Ordering {
        // total_cmp 는 NaN 까지 포함하는 전순서를 준다. 엔진은 NaN 점수를 결측으로
        // 바꿔 넣으므로 여기까지 NaN 이 오지는 않지만, 순서 자체를 전순서로 두는 편이
        // 결정성을 코드로 못박는 방법이다.
        self.key
            .total_cmp(&other.key)
            .then_with(|| other.id.cmp(&self.id))
    }
}

/// 상위 M 개만 남기는 유계 힙.
///
/// 전체 정렬 `O(N log N)` 대신 `O(N log M)` 이고, 더 중요한 것은 후보를 전부 메모리에
/// 올리지 않는다는 점이다.
pub(crate) struct BoundedHeap {
    capacity: usize,
    heap: BinaryHeap<Reverse<Slot>>,
}

/// 상위 M 개를 남기는 버퍼. 1단계의 주 절단에 쓴다.
///
/// 힙은 들어오는 후보마다 `O(log M)` 을 낸다. 이 버퍼는 `2M` 칸이 찰 때까지 그냥 쌓았다가
/// 선택 알고리즘으로 나쁜 절반을 한 번에 버린다. 버릴 때의 일이 `O(M)` 이고 `M` 번에 한 번
/// 일어나므로 들어온 후보당 상수 시간이다. 점수가 오르는 순서로 오는 입력처럼 거의 모든
/// 후보가 들어왔다 나가는 경우에 차이가 난다(Tantivy 의 상위 N 수집기와 같은 구조).
///
/// 남는 집합은 힙과 같다. `(키, 식별자)` 전순서의 상위 `M` 개다. 다른 것은 밀려난 후보를
/// 알리는 때뿐이다. 힙은 밀려나는 즉시, 버퍼는 비울 때 한꺼번에 알린다.
pub(crate) struct BoundedBuffer {
    capacity: usize,
    slots: Vec<Slot>,
    /// 마지막으로 비웠을 때 남긴 것 중 가장 나쁜 자리. 이보다 좋지 않은 후보는 최종 상위
    /// `M` 에 들 수 없다. 한 번도 비우지 않았으면 `None` 이고 그때는 무엇이든 받는다.
    floor: Option<(f32, CandidateId)>,
    /// 밀려난 것을 좋은 순서로 알릴 것인가. 탈락 기록을 남길 때만 켠다. 꺼 두면 순서는
    /// 선택 알고리즘의 내부 사정을 따르고 정렬 비용이 들지 않는다.
    ordered: bool,
}

impl BoundedBuffer {
    pub(crate) fn new(capacity: usize, ordered: bool) -> Self {
        BoundedBuffer {
            capacity,
            slots: Vec::with_capacity(capacity.min(1024) * 2),
            floor: None,
            ordered,
        }
    }

    /// 키만 보고 가릴 수 있으면 답을 준다. 문턱이 없거나 키가 문턱보다 크면 들어가고,
    /// 작으면 못 들어간다. 문턱과 같으면 식별자가 있어야 하므로 `None` 이다.
    pub(crate) fn clears(&self, key: f32) -> Option<bool> {
        if self.capacity == 0 {
            return Some(false);
        }
        match &self.floor {
            None => Some(true),
            Some((floor, _)) => match key.total_cmp(floor) {
                Ordering::Greater => Some(true),
                Ordering::Less => Some(false),
                Ordering::Equal => None,
            },
        }
    }

    /// 이 키와 식별자가 지금 들어갈 수 있는가. [`push`](Self::push) 와 같은 판정이다.
    pub(crate) fn would_accept(&self, key: f32, id: &CandidateId) -> bool {
        if self.capacity == 0 {
            return false;
        }
        match &self.floor {
            None => true,
            Some((floor, floor_id)) => key.total_cmp(floor).then_with(|| floor_id.cmp(id)).is_gt(),
        }
    }

    /// 후보를 넣는다. 받았으면 `true`. 이번에 버퍼를 비웠다면 밀려난 색인이 `evicted` 에
    /// 붙는다. 방금 넣은 후보가 그 안에 들어 있을 수 있다.
    pub(crate) fn push(
        &mut self,
        key: f32,
        id: CandidateId,
        index: usize,
        evicted: &mut Vec<usize>,
    ) -> bool {
        if !self.would_accept(key, &id) {
            return false;
        }
        self.slots.push(Slot { key, id, index });
        if self.slots.len() >= self.capacity * 2 {
            self.compact(evicted);
        }
        true
    }

    /// 입력이 끝났을 때 부른다. 상위 `M` 개만 남기고 나머지를 `evicted` 에 붙인다.
    pub(crate) fn finish(&mut self, evicted: &mut Vec<usize>) {
        self.compact(evicted);
    }

    fn compact(&mut self, evicted: &mut Vec<usize>) {
        if self.slots.len() <= self.capacity {
            return;
        }
        // 좋은 것이 앞에 오도록 뒤집어 비교한다. capacity 번째까지가 남는다.
        self.slots
            .select_nth_unstable_by(self.capacity - 1, |a, b| b.cmp(a));
        if self.ordered {
            self.slots[self.capacity..].sort_unstable_by(|a, b| b.cmp(a));
        }
        evicted.extend(self.slots.drain(self.capacity..).map(|s| s.index));
        let worst = &self.slots[self.capacity - 1];
        self.floor = Some((worst.key, worst.id.clone()));
    }

    /// 남은 색인. 순서는 정해져 있지 않다. 시험에서만 쓴다.
    #[cfg(test)]
    pub(crate) fn kept(&self) -> Vec<usize> {
        self.slots.iter().map(|s| s.index).collect()
    }
}

/// 후보 하나를 넣은 결과.
pub(crate) enum HeapPush {
    /// 힙에 들어갔다. 밀려난 것이 있으면 그 색인.
    Accepted(Option<usize>),
    /// 힙에 못 들어갔다.
    Rejected,
}

impl BoundedHeap {
    pub(crate) fn new(capacity: usize) -> Self {
        BoundedHeap {
            capacity,
            heap: BinaryHeap::with_capacity(capacity.min(1024)),
        }
    }

    pub(crate) fn push(&mut self, key: f32, id: CandidateId, index: usize) -> HeapPush {
        let slot = Slot { key, id, index };
        if self.heap.len() < self.capacity {
            self.heap.push(Reverse(slot));
            return HeapPush::Accepted(None);
        }
        // capacity 가 0 이면 무엇도 들어가지 않는다.
        let Some(Reverse(worst)) = self.heap.peek() else {
            return HeapPush::Rejected;
        };
        if slot > *worst {
            let evicted = self
                .heap
                .pop()
                .expect("peek 이 값을 줬으므로 pop 도 준다")
                .0;
            self.heap.push(Reverse(slot));
            HeapPush::Accepted(Some(evicted.index))
        } else {
            HeapPush::Rejected
        }
    }

    /// 좋은 순서대로 색인을 낸다. 힙의 순서 규칙을 시험에서 확인하는 데만 쓴다.
    #[cfg(test)]
    pub(crate) fn into_sorted_indices(self) -> Vec<usize> {
        let mut slots: Vec<Slot> = self.heap.into_iter().map(|Reverse(s)| s).collect();
        slots.sort_by(|a, b| b.cmp(a));
        slots.into_iter().map(|s| s.index).collect()
    }
}

/// 2단계 풀에 올라온 후보 하나.
pub(crate) struct PoolEntry<C> {
    pub candidate: C,
    pub id: CandidateId,
    pub scores: Vec<Option<f32>>,
    pub fused: f32,
    pub trace: FusionTrace,
}

/// 선택기에 넘기는 재료. 엔진이 조립해서 준다.
pub(crate) struct Selector<'a, C> {
    pub set_constraints: &'a [Box<dyn SetConstraint<C>>],
    pub objective: Option<&'a dyn SetObjective<C>>,
    /// 술어 하한. 확장 가능 탐욕을 못 쓰는 조합이면 할당량에서 바꾼 것도 여기 들어 있다.
    pub requirements: Vec<&'a Requirement<C>>,
    /// 확장 가능 탐욕으로 지킬 할당량. 쓸 수 있는 조합일 때만 있다.
    pub fair: Option<&'a GroupQuota<C>>,
    /// 확장 가능 탐욕이 끝내 하한을 못 채웠을 때 교체로 넘길 술어 하한.
    pub fair_fallback: Vec<&'a Requirement<C>>,
    /// 하한 합 검사에 쓰는 할당량 전부.
    pub quotas: &'a [GroupQuota<C>],
    /// 개수 상한. 배낭형 예산이면 `None`.
    pub k: Option<usize>,
    /// 비용 상한. 개수 예산이면 `None`.
    pub token_budget: Option<u32>,
    /// 후보별 비용. 배낭형 예산일 때만 있다.
    pub cost: Option<&'a (dyn Fn(&C) -> u32 + Sync)>,
    /// 최적값 상한을 계산할 것인가. 목적함수가 모듈러이거나 서브모듈러로 선언됐을 때만 참이다.
    pub certify: bool,
    /// 배낭형 예산에서 시작 원소를 하나씩 바꿔 가며 Greedy+ 를 돌릴 것인가.
    pub one_guess: bool,
    /// 계산하면서 본 전제 위반. 선택기가 채운다.
    pub checks: Cell<AssumptionChecks>,
}

/// 선택 결과.
pub(crate) struct Chosen {
    /// 고른 후보의 풀 색인. 고른 순서다.
    pub selected: Vec<usize>,
    /// 각 미선택 후보를 막은 집합 제약. 막힌 것이 없으면 `None`(= 밀려난 것).
    pub blocked_by: Vec<Option<ConstraintId>>,
    /// 풀을 다 쓰고도 K 를 못 채웠는가.
    pub pool_exhausted: bool,
    /// 술어 하한 교체가 일어났는가. 일어났으면 최적성 선언을 내린다.
    pub repaired: bool,
    /// 마지막 자리를 다툰 두 값의 차.
    pub cut_margin: CutMargin,
    /// 배낭형 예산에서 이긴 갈래.
    pub branch: Option<KnapsackBranch>,
    /// 최종 집합의 목적함수 값 `f(S)`.
    pub value: f64,
    /// 최적값의 상한. 계산하지 않았으면 `None`.
    pub upper_bound: Option<f64>,
}

/// 한 갈래를 채운 결과.
struct Pack {
    selected: Vec<usize>,
    value: f64,
    exhausted: bool,
    /// 중간 해에 하나를 붙인 것 중 가장 좋은 것. (중간 해 길이, 붙인 색인, 값)
    augment: Option<(usize, usize, f64)>,
    /// 중간 해들에서 계산한 상한 중 가장 작은 것.
    bound: Option<f64>,
}

/// 상한을 계산할 중간 해 크기인가. 0, 1, 2, 4, 8, ... 에서만 잰다.
///
/// 상한은 어떤 중간 해에서 재도 성립하므로 몇 군데만 재도 틀리지 않는다. 매번 재면 선택 밖
/// 후보 전부의 한계 이득을 다시 계산해야 해서 비용이 두 배가 된다. 거듭제곱 자리만 재면
/// 추가 비용이 `log K` 번으로 줄고, 마지막 해에서는 따로 한 번 더 잰다.
fn is_checkpoint(n: usize) -> bool {
    n == 0 || n.is_power_of_two()
}

impl<'a, C> Selector<'a, C> {
    /// 제약과 예산 아래에서 고른다.
    pub(crate) fn run(&self, pool: &[PoolEntry<C>]) -> Result<Chosen> {
        self.prove_feasibility(pool)?;

        let mut chosen = if self.token_budget.is_some() {
            self.knapsack(pool)
        } else {
            self.cardinality(pool)
        };

        let mut repaired =
            self.repair_requirements(pool, &mut chosen.selected, &self.requirements)?;
        if let Some(quota) = self.fair {
            if !self.quota_met(pool, quota, &chosen.selected) {
                // 다른 집합 제약이 그룹 하한을 막았다. 확장 가능 탐욕만으로는 못 채운다.
                repaired |=
                    self.repair_requirements(pool, &mut chosen.selected, &self.fair_fallback)?;
            }
        }
        chosen.repaired = repaired;
        chosen.blocked_by = self.blocking_reasons(pool, &chosen.selected);
        if chosen.branch.map_or(true, |b| b == KnapsackBranch::Ratio) {
            chosen.cut_margin = self.cut_margin(pool, &chosen.selected);
        }
        chosen.value = self.value_of(pool, &chosen.selected);
        Ok(chosen)
    }

    /// 고르기 전에 **증명할 수 있는** 불가능을 먼저 걸러 낸다.
    fn prove_feasibility(&self, pool: &[PoolEntry<C>]) -> Result<()> {
        let reqs = self.requirements.iter().chain(&self.fair_fallback);
        for req in reqs {
            let available = pool
                .iter()
                .filter(|e| req.satisfied_by(&e.candidate))
                .count();
            if available < req.needed() {
                return Err(Error::InfeasibleRequirement {
                    id: req.id().to_string(),
                    needed: req.needed(),
                    available,
                });
            }
        }
        if let Some(k) = self.k {
            // 할당량의 그룹은 서로 겹치지 않으므로 하한 합이 K 를 넘으면 어떤 집합도 못 채운다.
            for q in self.quotas {
                if q.total_minimum() > k {
                    return Err(Error::InfeasibleRequirement {
                        id: q.id().to_string(),
                        needed: q.total_minimum(),
                        available: k,
                    });
                }
            }
        }
        Ok(())
    }

    /// 개수 제한 아래의 탐욕.
    fn cardinality(&self, pool: &[PoolEntry<C>]) -> Chosen {
        // 요청한 K 와 풀에서 실제로 채울 수 있는 상한을 따로 둔다. 요청값을 풀 크기로
        // 미리 잘라 버리면 "풀을 다 쓰고도 K 를 못 채웠다"는 비교가 사라진다.
        let requested = self.k.unwrap_or(pool.len());
        let k = requested.min(pool.len());
        let mut selected: Vec<usize> = Vec::with_capacity(k);
        let mut taken = vec![false; pool.len()];
        let mut exhausted = false;
        let mut value = 0.0f64;
        let mut bound: Option<f64> = None;
        let mut fair = self.fair.map(|q| FairState::new(q, pool, k));
        let mut gains: Vec<f64> = Vec::new();

        loop {
            let refs = self.refs(pool, &selected);
            let checkpoint = self.certify && is_checkpoint(selected.len());
            let mut best: Option<(usize, f32)> = None;
            gains.clear();

            if selected.len() < k || checkpoint {
                for (i, entry) in pool.iter().enumerate() {
                    if taken[i] {
                        continue;
                    }
                    let eligible = selected.len() < k
                        && self.admits_all(&refs, &entry.candidate)
                        && fair.as_ref().map_or(true, |f| f.extendable(i));
                    if !eligible && !checkpoint {
                        continue;
                    }
                    let gain = self.gain(&refs, entry);
                    if checkpoint {
                        gains.push(gain as f64);
                    }
                    if eligible {
                        match best {
                            // 동점은 풀 순서(= 융합 점수 내림차순, 식별자 오름차순)가 가른다.
                            Some((_, b)) if gain <= b => {}
                            _ => best = Some((i, gain)),
                        }
                    }
                }
            }
            if checkpoint {
                let b = value + top_sum(&mut gains, k);
                bound = Some(bound.map_or(b, |x: f64| x.min(b)));
            }

            if selected.len() >= k {
                break;
            }
            match best {
                Some((i, gain)) => {
                    taken[i] = true;
                    selected.push(i);
                    value += gain as f64;
                    if let Some(f) = fair.as_mut() {
                        f.take(i);
                    }
                }
                None => {
                    exhausted = true;
                    break;
                }
            }
        }

        if self.certify && !is_checkpoint(selected.len()) {
            // 마지막 해에서 한 번 더 잰다.
            let refs = self.refs(pool, &selected);
            gains.clear();
            for (i, entry) in pool.iter().enumerate() {
                if !taken[i] {
                    gains.push(self.gain(&refs, entry) as f64);
                }
            }
            let b = value + top_sum(&mut gains, k);
            bound = Some(bound.map_or(b, |x: f64| x.min(b)));
        }

        if selected.len() < requested {
            exhausted = true;
        }

        Chosen {
            selected,
            blocked_by: Vec::new(),
            pool_exhausted: exhausted,
            repaired: false,
            cut_margin: CutMargin::NothingSelected,
            branch: None,
            value,
            upper_bound: bound,
        }
    }

    /// 배낭형 예산 아래의 탐욕.
    ///
    /// 네 갈래를 만들어 값이 가장 큰 것을 쓴다.
    ///
    /// 1. **비용 대비 이득 탐욕.** 이득을 비용으로 나눈 값이 큰 것부터 담는다
    /// 2. **단위비용 탐욕.** 비용을 무시하고 이득만 보고 담는다
    /// 3. **단일 최고 항목.** 혼자 예산에 들어가는 것 중 이득이 가장 큰 하나
    /// 4. **Greedy+Max.** 1번의 중간 해마다 남은 예산에 들어가는 것 중 이득이 가장 큰
    ///    하나를 붙인 것. 3번은 빈 중간 해에 붙인 경우라 4번에 포함된다
    ///
    /// # 왜 넷인가
    ///
    /// 보장 계수가 인용 가능해지려면 알고리즘이 정리의 모양과 같아야 한다.
    ///
    /// - **모듈러**일 때는 1번과 3번의 최댓값이 `1/2` 를 보장한다(ModifiedGreedy).
    /// - **서브모듈러**일 때는 4번이 `1/2` 를 보장한다(Avdiukhin 외 2020). 4번에 필요한
    ///   값은 1번을 채우는 동안 이미 계산하는 한계 이득이라 추가 비용이 거의 없다.
    /// - 2번은 보장에 기여하지 않지만 0.1 이 내던 값보다 나빠지지 않게 남겨 둔다.
    ///
    /// 넷의 최댓값은 어느 하나보다도 크거나 같으므로 모든 보장이 함께 성립한다.
    fn knapsack(&self, pool: &[PoolEntry<C>]) -> Chosen {
        let limit = self.token_budget.unwrap_or(u32::MAX) as u64;

        let ratio = self.greedy_pack(pool, limit, true, None);
        let by_gain = self.greedy_pack(pool, limit, false, None);

        let mut selected = ratio.selected.clone();
        let mut value = ratio.value;
        let mut branch = KnapsackBranch::Ratio;

        if by_gain.value > value {
            selected = by_gain.selected;
            value = by_gain.value;
            branch = KnapsackBranch::Gain;
        }
        if let Some((prefix, extra, v)) = ratio.augment {
            if v > value {
                selected = ratio.selected[..prefix].to_vec();
                selected.push(extra);
                value = v;
                branch = if prefix == 0 {
                    KnapsackBranch::Single
                } else {
                    KnapsackBranch::GreedyPlusMax
                };
            }
        }

        // 1-Guess Greedy+: 후보 하나를 먼저 넣은 채로 Greedy+ 를 돌리고, 모든 시작 후보에
        // 대해 반복해 가장 좋은 것을 쓴다. 최적해에서 값이 가장 큰 원소로 시작한 회차가
        // 정리의 보장을 준다. 앞의 갈래보다 엄격히 좋을 때만 바꾸므로 동점이면 싼 갈래가 남는다.
        if self.one_guess {
            for (seed, entry) in pool.iter().enumerate() {
                if self.cost_of(&entry.candidate) > limit || !self.admits_all(&[], &entry.candidate)
                {
                    continue;
                }
                let pack = self.greedy_pack(pool, limit, true, Some(seed));
                if pack.value > value {
                    value = pack.value;
                    selected = pack.selected.clone();
                    branch = KnapsackBranch::OneGuess;
                }
                if let Some((prefix, extra, v)) = pack.augment {
                    if v > value {
                        value = v;
                        selected = pack.selected[..prefix].to_vec();
                        selected.push(extra);
                        branch = KnapsackBranch::OneGuess;
                    }
                }
            }
        }

        Chosen {
            selected,
            blocked_by: Vec::new(),
            pool_exhausted: ratio.exhausted,
            repaired: false,
            // 비율 탐욕이 아닌 갈래가 이겼으면 한 줄로 그은 절단선이 없다.
            cut_margin: CutMargin::NoCutLine,
            branch: Some(branch),
            value,
            upper_bound: ratio.bound,
        }
    }

    /// 예산 안에서 한 갈래를 채운다.
    ///
    /// `by_ratio` 가 참이면 비용 대비 이득으로, 거짓이면 이득만으로 다음 후보를 고른다.
    /// 비용 대비 이득 갈래는 Greedy+Max 후보와 최적값 상한도 함께 계산한다.
    ///
    /// `seed` 를 주면 그 후보를 먼저 넣고 시작한다. 호출하는 쪽이 그 후보가 혼자 예산과
    /// 제약에 들어감을 확인한 뒤에 넘긴다. 이때는 상한을 계산하지 않는다.
    fn greedy_pack(
        &self,
        pool: &[PoolEntry<C>],
        limit: u64,
        by_ratio: bool,
        seed: Option<usize>,
    ) -> Pack {
        let mut selected: Vec<usize> = Vec::new();
        let mut taken = vec![false; pool.len()];
        let mut spent: u64 = 0;
        let mut value = 0.0f64;
        let mut augment: Option<(usize, usize, f64)> = None;
        let mut bound: Option<f64> = None;
        let certify = by_ratio && self.certify && seed.is_none();
        if let Some(i) = seed {
            taken[i] = true;
            selected.push(i);
            spent = self.cost_of(&pool[i].candidate);
            value = f64::from(self.gain(&[], &pool[i]));
        }
        let mut items: Vec<(f64, u64)> = Vec::new();

        loop {
            let refs = self.refs(pool, &selected);
            let checkpoint = certify && is_checkpoint(selected.len());
            let mut best: Option<(usize, f32, f32, u64)> = None;
            // Greedy+Max: 지금 중간 해에 붙일 수 있는 것 중 이득이 가장 큰 하나.
            let mut best_gain: Option<(usize, f32)> = None;
            items.clear();

            for (i, entry) in pool.iter().enumerate() {
                if taken[i] {
                    continue;
                }
                let cost = self.cost_of(&entry.candidate);
                let eligible = spent + cost <= limit && self.admits_all(&refs, &entry.candidate);
                // 최적해의 원소는 각자 예산 안에 들어가야 하므로 그보다 비싼 후보는 상한에서도 뺀다.
                let counted = checkpoint && cost <= limit;
                if !eligible && !counted {
                    continue;
                }
                let gain = self.gain(&refs, entry);
                if counted {
                    items.push((gain as f64, cost));
                }
                if !eligible {
                    continue;
                }
                let key = if !by_ratio {
                    gain
                } else if cost == 0 {
                    // 비용 0 인 후보는 공짜이므로 언제나 먼저 담는다.
                    f32::INFINITY
                } else {
                    gain / cost as f32
                };
                match best {
                    Some((_, b, _, _)) if key <= b => {}
                    _ => best = Some((i, key, gain, cost)),
                }
                match best_gain {
                    Some((_, b)) if gain <= b => {}
                    _ => best_gain = Some((i, gain)),
                }
            }

            if checkpoint {
                let b = value + fractional_knapsack(&mut items, limit);
                bound = Some(bound.map_or(b, |x: f64| x.min(b)));
            }
            if by_ratio {
                if let Some((i, g)) = best_gain {
                    let v = value + g as f64;
                    if augment.map_or(true, |(_, _, a)| v > a) {
                        augment = Some((selected.len(), i, v));
                    }
                }
            }

            match best {
                Some((i, _, gain, cost)) => {
                    taken[i] = true;
                    selected.push(i);
                    spent += cost;
                    value += gain as f64;
                }
                None => {
                    if certify && !is_checkpoint(selected.len()) {
                        let refs = self.refs(pool, &selected);
                        items.clear();
                        for (i, entry) in pool.iter().enumerate() {
                            let cost = self.cost_of(&entry.candidate);
                            if !taken[i] && cost <= limit {
                                items.push((self.gain(&refs, entry) as f64, cost));
                            }
                        }
                        let b = value + fractional_knapsack(&mut items, limit);
                        bound = Some(bound.map_or(b, |x: f64| x.min(b)));
                    }
                    // 배낭형에는 채워야 할 K 가 없다. 예산이 남았는데 더 담을 것이
                    // 없을 때만 풀이 모자랐다고 본다.
                    let exhausted = selected.len() == pool.len();
                    return Pack {
                        selected,
                        value,
                        exhausted,
                        augment,
                        bound,
                    };
                }
            }
        }
    }

    /// 후보 하나의 비용. 비용 함수가 없으면 0 이다.
    fn cost_of(&self, c: &C) -> u64 {
        match self.cost {
            Some(f) => f(c) as u64,
            None => 0,
        }
    }

    /// 할당량의 그룹별 하한이 모두 채워졌는가.
    fn quota_met(&self, pool: &[PoolEntry<C>], quota: &GroupQuota<C>, set: &[usize]) -> bool {
        let mut counts = vec![0usize; quota.len()];
        for i in set {
            if let Some(g) = quota.group_of(&pool[*i].candidate) {
                counts[g] += 1;
            }
        }
        counts
            .iter()
            .enumerate()
            .all(|(g, c)| *c >= quota.minimum(g))
    }

    /// 술어 하한을 교체로 채운다. 채우려고 무엇이든 바꿨으면 참을 돌려준다.
    ///
    /// 고르기 전에 증명 가능한 불가능은 이미 걸렀으므로 여기서 실패하면 탐색의 한계다.
    /// 그래서 오류는 [`Error::RequirementRepairFailed`] 다.
    fn repair_requirements(
        &self,
        pool: &[PoolEntry<C>],
        selected: &mut Vec<usize>,
        requirements: &[&Requirement<C>],
    ) -> Result<bool> {
        let mut repaired = false;

        for (req_index, req) in requirements.iter().enumerate() {
            loop {
                let have = selected
                    .iter()
                    .filter(|&&i| req.satisfied_by(&pool[i].candidate))
                    .count();
                if have >= req.needed() {
                    break;
                }

                // 조건을 만족하는 미선택 후보를 점수 순으로 본다.
                let mut donors: Vec<usize> = (0..pool.len())
                    .filter(|i| !selected.contains(i) && req.satisfied_by(&pool[*i].candidate))
                    .collect();
                donors.sort_by(|a, b| {
                    pool[*b]
                        .fused
                        .total_cmp(&pool[*a].fused)
                        .then_with(|| pool[*a].id.cmp(&pool[*b].id))
                });

                // 조건을 만족하지 않는 선택분을 점수가 낮은 쪽부터 내보낸다.
                let mut victims: Vec<usize> = selected
                    .iter()
                    .copied()
                    .filter(|i| !req.satisfied_by(&pool[*i].candidate))
                    .collect();
                victims.sort_by(|a, b| {
                    pool[*a]
                        .fused
                        .total_cmp(&pool[*b].fused)
                        .then_with(|| pool[*b].id.cmp(&pool[*a].id))
                });

                let mut done = false;
                'outer: for donor in &donors {
                    // 자리가 남아 있으면 내보낼 것 없이 그냥 넣는다.
                    let room = match self.k {
                        Some(k) => selected.len() < k,
                        None => false,
                    };
                    if room {
                        let mut trial = selected.clone();
                        trial.push(*donor);
                        if self.set_is_feasible(pool, &trial)
                            && requirements_met(pool, &trial, &requirements[..req_index])
                        {
                            *selected = trial;
                            repaired = true;
                            done = true;
                            break 'outer;
                        }
                    }
                    for victim in &victims {
                        let mut trial: Vec<usize> =
                            selected.iter().copied().filter(|i| i != victim).collect();
                        trial.push(*donor);
                        if self.set_is_feasible(pool, &trial)
                            && requirements_met(pool, &trial, &requirements[..req_index])
                        {
                            *selected = trial;
                            repaired = true;
                            done = true;
                            break 'outer;
                        }
                    }
                }

                if !done {
                    return Err(repair_failed(pool, req));
                }
            }
        }

        // 교체가 끝난 집합을 다시 확인한다. 성공은 모든 하한의 충족을 뜻한다.
        for req in requirements {
            let have = selected
                .iter()
                .filter(|&&i| req.satisfied_by(&pool[i].candidate))
                .count();
            if have < req.needed() {
                return Err(repair_failed(pool, req));
            }
        }
        Ok(repaired)
    }

    /// 집합 전체가 제약을 지키는가. 원소 하나씩 빼고 나머지에 대해 물어본다.
    fn set_is_feasible(&self, pool: &[PoolEntry<C>], set: &[usize]) -> bool {
        if let Some(k) = self.k {
            if set.len() > k {
                return false;
            }
        }
        if let (Some(limit), Some(cost)) = (self.token_budget, self.cost) {
            let spent: u64 = set.iter().map(|i| cost(&pool[*i].candidate) as u64).sum();
            if spent > limit as u64 {
                return false;
            }
        }
        for (pos, i) in set.iter().enumerate() {
            let others: Vec<&C> = set
                .iter()
                .enumerate()
                .filter(|(p, _)| *p != pos)
                .map(|(_, j)| &pool[*j].candidate)
                .collect();
            if !self.admits_all(&others, &pool[*i].candidate) {
                return false;
            }
        }
        true
    }

    /// 마지막 자리를 다툰 두 값의 차.
    ///
    /// **잣대는 선택기가 실제로 쓴 기준이다.** 개수 예산이면 총 이득, 배낭형이면 비용
    /// 대비 이득이다. 융합 점수로 재면 목적함수가 걸렸을 때 음수가 나오는데, 그 숫자는
    /// 순서가 뒤집혔다는 뜻이 아니라 잣대를 잘못 골랐다는 뜻이다.
    ///
    /// 비교 대상은 마지막 하나를 뺀 집합을 기준으로 다시 판정한다. 그 시점에 실제로
    /// 자리를 다툰 후보가 그것들이기 때문이다. 할당량을 확장 가능 탐욕으로 지켰으면
    /// 그 시점에 확장 가능하지 않았던 후보도 다툰 적이 없으므로 뺀다.
    fn cut_margin(&self, pool: &[PoolEntry<C>], selected: &[usize]) -> CutMargin {
        let Some(&last) = selected.last() else {
            return CutMargin::NothingSelected;
        };
        let prefix = &selected[..selected.len() - 1];
        let refs = self.refs(pool, prefix);
        let fair = self.fair.map(|q| {
            let k = self.k.unwrap_or(pool.len()).min(pool.len());
            let mut f = FairState::new(q, pool, k);
            for i in prefix {
                f.take(*i);
            }
            f
        });

        let cost_of = |c: &C| -> u64 {
            match self.cost {
                Some(f) => f(c) as u64,
                None => 0,
            }
        };
        let remaining = self.token_budget.map(|limit| {
            (limit as u64).saturating_sub(prefix.iter().map(|i| cost_of(&pool[*i].candidate)).sum())
        });

        let score = |entry: &PoolEntry<C>| -> f32 {
            let gain = self.gain(&refs, entry);
            match remaining {
                None => gain,
                Some(_) => {
                    let cost = cost_of(&entry.candidate);
                    if cost == 0 {
                        f32::INFINITY
                    } else {
                        gain / cost as f32
                    }
                }
            }
        };

        // Option::is_none_or 는 1.82 부터라 선언한 최소 버전(1.71)에서 못 쓴다.
        let fits = |entry: &PoolEntry<C>| -> bool {
            match remaining {
                None => true,
                Some(r) => cost_of(&entry.candidate) <= r,
            }
        };

        let own = score(&pool[last]);
        let best_left = pool
            .iter()
            .enumerate()
            .filter(|(i, e)| {
                !selected.contains(i)
                    && fits(e)
                    && self.admits_all(&refs, &e.candidate)
                    && fair.as_ref().map_or(true, |f| f.extendable(*i))
            })
            .map(|(_, e)| score(e))
            .fold(None::<f32>, |acc, v| Some(acc.map_or(v, |a| a.max(v))));

        match best_left {
            Some(b) if (own - b).is_finite() => CutMargin::Margin(own - b),
            // 비용 0 인 후보끼리 다투면 둘 다 무한대라 차가 정의되지 않는다.
            Some(_) => CutMargin::NoCutLine,
            None => CutMargin::NoRunnerUp,
        }
    }

    /// 미선택 후보마다 무엇이 막았는지 기록한다.
    ///
    /// 최종 집합을 기준으로 다시 물어본다. 어떤 집합 제약이 거부하면 그 제약이 사유이고,
    /// 할당량의 확장 조건에 걸리면 할당량이 사유이며, 전부 통과하는데도 못 들어갔으면
    /// 더 높은 후보에게 밀린 것이다.
    fn blocking_reasons(
        &self,
        pool: &[PoolEntry<C>],
        selected: &[usize],
    ) -> Vec<Option<ConstraintId>> {
        let refs = self.refs(pool, selected);
        let fair = self.fair.map(|q| {
            // 개수가 이미 찼으면 확장 조건은 누구에게나 거짓이다. 그것은 할당량이 막은 것이
            // 아니라 자리가 없는 것이다. 그래서 K 를 지금 고른 수보다 하나 크게 두고
            // "자리가 하나 더 있었다면 할당량이 허락했는가"를 묻는다.
            let k = self.k.unwrap_or(pool.len()).min(pool.len());
            let mut f = FairState::new(q, pool, k.max(selected.len() + 1));
            for i in selected {
                f.take(*i);
            }
            (q.id(), f)
        });
        let mut out = vec![None; pool.len()];
        for (i, entry) in pool.iter().enumerate() {
            if selected.contains(&i) {
                continue;
            }
            for c in self.set_constraints {
                if !c.admits(&refs, &entry.candidate) {
                    out[i] = Some(c.id());
                    break;
                }
            }
            if out[i].is_none() {
                if let Some((id, f)) = &fair {
                    if !f.extendable(i) {
                        out[i] = Some(id.clone());
                    }
                }
            }
        }
        out
    }

    fn refs<'p>(&self, pool: &'p [PoolEntry<C>], selected: &[usize]) -> Vec<&'p C> {
        selected.iter().map(|i| &pool[*i].candidate).collect()
    }

    fn admits_all(&self, selected: &[&C], candidate: &C) -> bool {
        self.set_constraints
            .iter()
            .all(|c| c.admits(selected, candidate))
    }

    /// 총 이득 = 융합 점수 + 목적함수의 한계 이득. 계산하면서 전제 위반을 센다.
    fn gain(&self, selected: &[&C], entry: &PoolEntry<C>) -> f32 {
        let g = match self.objective {
            Some(o) => entry.fused + o.marginal_gain(selected, &entry.candidate),
            None => entry.fused,
        };
        if !g.is_finite() {
            let mut c = self.checks.get();
            c.non_finite_gain += 1;
            self.checks.set(c);
        } else if g < 0.0 {
            let mut c = self.checks.get();
            c.negative_gain += 1;
            self.checks.set(c);
        }
        g
    }

    /// 집합의 목적함수 값. 원소를 하나씩 더하며 한계 이득을 합한다.
    fn value_of(&self, pool: &[PoolEntry<C>], set: &[usize]) -> f64 {
        let mut value = 0.0f64;
        for pos in 0..set.len() {
            let refs = self.refs(pool, &set[..pos]);
            value += self.gain(&refs, &pool[set[pos]]) as f64;
        }
        value
    }
}

/// 앞서 충족한 하한을 이후 교체가 깨뜨리지 않도록 보호한다.
fn requirements_met<C>(pool: &[PoolEntry<C>], set: &[usize], earlier: &[&Requirement<C>]) -> bool {
    earlier.iter().all(|req| {
        set.iter()
            .filter(|&&i| req.satisfied_by(&pool[i].candidate))
            .count()
            >= req.needed()
    })
}

fn repair_failed<C>(pool: &[PoolEntry<C>], req: &Requirement<C>) -> Error {
    Error::RequirementRepairFailed {
        id: req.id().to_string(),
        needed: req.needed(),
        available: pool
            .iter()
            .filter(|e| req.satisfied_by(&e.candidate))
            .count(),
    }
}

/// 확장 가능 탐욕의 상태. El Halabi 외 2020 의 조건 `Σ_c max(|S ∩ V_c|, l_c) <= k`.
struct FairState {
    /// 풀 색인마다 속한 할당량 그룹.
    group: Vec<Option<usize>>,
    minimum: Vec<usize>,
    count: Vec<usize>,
    /// 지금 집합의 `Σ max(count, minimum) + 하한 없는 그룹에서 고른 수`.
    load: usize,
    k: usize,
}

impl FairState {
    fn new<C>(quota: &GroupQuota<C>, pool: &[PoolEntry<C>], k: usize) -> Self {
        let minimum: Vec<usize> = (0..quota.len()).map(|g| quota.minimum(g)).collect();
        FairState {
            group: pool.iter().map(|e| quota.group_of(&e.candidate)).collect(),
            load: minimum.iter().sum(),
            count: vec![0; minimum.len()],
            minimum,
            k,
        }
    }

    /// 이 후보를 더해도 하한을 채우는 크기 `k` 집합으로 넓힐 수 있는가.
    fn extendable(&self, i: usize) -> bool {
        let next = match self.group[i] {
            Some(g) if self.count[g] < self.minimum[g] => self.load,
            _ => self.load + 1,
        };
        next <= self.k
    }

    fn take(&mut self, i: usize) {
        match self.group[i] {
            Some(g) => {
                if self.count[g] >= self.minimum[g] {
                    self.load += 1;
                }
                self.count[g] += 1;
            }
            None => self.load += 1,
        }
    }
}

/// 값이 큰 `k` 개의 합. 음수는 0 으로 센다(최적해가 그 원소를 고를 이유가 없다).
fn top_sum(values: &mut [f64], k: usize) -> f64 {
    if k == 0 || values.is_empty() {
        return 0.0;
    }
    if values.len() > k {
        values.select_nth_unstable_by(k - 1, |a, b| b.total_cmp(a));
        values[..k].iter().map(|v| v.max(0.0)).sum()
    } else {
        values.iter().map(|v| v.max(0.0)).sum()
    }
}

/// 분수 배낭의 최댓값. 이득은 음수를 0 으로 세고 비용 0 인 것은 통째로 더한다.
fn fractional_knapsack(items: &mut [(f64, u64)], capacity: u64) -> f64 {
    items.sort_by(|a, b| {
        let da = if a.1 == 0 {
            f64::INFINITY
        } else {
            a.0 / a.1 as f64
        };
        let db = if b.1 == 0 {
            f64::INFINITY
        } else {
            b.0 / b.1 as f64
        };
        db.total_cmp(&da)
    });
    let mut left = capacity as f64;
    let mut total = 0.0f64;
    for (gain, cost) in items.iter() {
        let gain = gain.max(0.0);
        if gain == 0.0 {
            continue;
        }
        let cost = *cost as f64;
        if cost <= left {
            total += gain;
            left -= cost;
        } else {
            total += gain * (left / cost);
            break;
        }
    }
    total
}

/// 목적함수의 구조.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Structure {
    /// 목적함수가 없다. 융합 점수의 합이므로 모듈러다.
    Modular,
    /// 서브모듈러라고 선언됐다.
    Submodular,
    /// 목적함수는 있는데 서브모듈러가 아니라고 선언됐다. 아무 보장도 없다.
    Unknown,
}

/// 이 조합에서 탐욕이 무엇을 보장하는가.
///
/// 표는 [`Selection::guarantee`](crate::Selection::guarantee) 문서에 있다. 표에 없는
/// 조합에는 계수를 주지 않는다 -- 근거 없는 숫자를 결과에 싣지 않기 위해서다.
///
/// `matroids` 는 매트로이드로 선언된 집합 제약의 수다. `fair` 가 참이면 할당량의 확장 가능
/// 집합족이 매트로이드 하나로 더해진다(개수 제한은 그 안에 들어 있다).
pub(crate) fn guarantee_of(
    structure: Structure,
    matroids: usize,
    non_matroids: usize,
    knapsack_budget: bool,
    repaired: bool,
    fair: bool,
    one_guess: bool,
) -> (bool, Option<f32>, GuaranteeBasis) {
    const NONE: (bool, Option<f32>, GuaranteeBasis) = (false, None, GuaranteeBasis::None);
    // 요구 조건 교체는 탐욕이 만든 순서를 사후에 뒤집으므로 최적성도 보장 계수도 남지 않는다.
    if repaired {
        return NONE;
    }
    // 임의의 비매트로이드 제약은 배낭형이라는 뜻이 아니다. CostBudget도
    // 일반 제약으로 등록되면 배낭 전용 알고리즘을 타지 않으므로 보장하지 않는다.
    if structure == Structure::Unknown || non_matroids > 0 {
        return NONE;
    }
    if knapsack_budget {
        return if matroids == 0 && !fair && one_guess {
            // 모듈러도 서브모듈러이므로 같은 정리가 걸린다.
            (
                false,
                Some(GUARANTEE_KNAPSACK_ONE_GUESS),
                GuaranteeBasis::KnapsackOneGuess,
            )
        } else if matroids == 0 && !fair {
            let g = match structure {
                Structure::Modular => GUARANTEE_KNAPSACK_MODULAR,
                _ => GUARANTEE_KNAPSACK_SUBMODULAR,
            };
            (false, Some(g), GuaranteeBasis::KnapsackGreedyPlusMax)
        } else {
            NONE
        };
    }

    let p = matroids + usize::from(fair);
    let single = if fair {
        GuaranteeBasis::FairMatroid
    } else {
        GuaranteeBasis::ModularMatroid
    };
    match (structure, p) {
        (Structure::Modular, 0 | 1) => (true, None, single),
        (Structure::Modular, p) => (
            false,
            Some(1.0 / p as f32),
            GuaranteeBasis::MatroidIntersection,
        ),
        (Structure::Submodular, 0) => (
            false,
            Some(GUARANTEE_CARDINALITY),
            GuaranteeBasis::Cardinality,
        ),
        (Structure::Submodular, 1) => (
            false,
            Some(GUARANTEE_MATROID),
            if fair {
                GuaranteeBasis::FairMatroid
            } else {
                GuaranteeBasis::MatroidIntersection
            },
        ),
        (Structure::Submodular, p) => (
            false,
            Some(1.0 / (p + 1) as f32),
            GuaranteeBasis::MatroidIntersection,
        ),
        _ => NONE,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn key_order(pairs: &[(f32, u64)], capacity: usize) -> Vec<usize> {
        let mut heap = BoundedHeap::new(capacity);
        for (i, (k, id)) in pairs.iter().enumerate() {
            heap.push(*k, CandidateId::num(*id), i);
        }
        heap.into_sorted_indices()
    }

    /// 버퍼가 남기는 집합은 힙이 남기는 집합과 같아야 한다. 입력 순서 셋(무작위, 오름차순,
    /// 내림차순)과 동점이 많은 키로 본다.
    #[test]
    fn the_buffer_keeps_exactly_what_the_heap_keeps() {
        let mut state = 0x9E37_79B9_7F4A_7C15u64;
        let mut next = move || {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            (state >> 33) as u32
        };
        for capacity in [0usize, 1, 2, 7, 50] {
            for shape in 0..4 {
                let n = 600usize;
                let keys: Vec<f32> = (0..n)
                    .map(|i| match shape {
                        0 => (next() % 1000) as f32 / 1000.0,
                        1 => i as f32,
                        2 => (n - i) as f32,
                        _ => (next() % 5) as f32,
                    })
                    .collect();
                for ordered in [false, true] {
                    let mut heap = BoundedHeap::new(capacity);
                    let mut buffer = BoundedBuffer::new(capacity, ordered);
                    let mut evicted = Vec::new();
                    let mut accepted = 0usize;
                    for (i, k) in keys.iter().enumerate() {
                        let id = CandidateId::num(i as u64);
                        heap.push(*k, id.clone(), i);
                        let predicted = buffer.would_accept(*k, &id);
                        if let Some(by_key) = buffer.clears(*k) {
                            assert_eq!(by_key, predicted);
                        }
                        let took = buffer.push(*k, id, i, &mut evicted);
                        assert_eq!(took, predicted);
                        accepted += usize::from(took);
                    }
                    buffer.finish(&mut evicted);
                    let mut kept = buffer.kept();
                    kept.sort_unstable();
                    let mut expected = heap.into_sorted_indices();
                    expected.sort_unstable();
                    assert_eq!(kept, expected, "capacity {capacity} shape {shape}");
                    assert_eq!(accepted, kept.len() + evicted.len());
                    let mut seen = evicted.clone();
                    seen.sort_unstable();
                    seen.dedup();
                    assert_eq!(seen.len(), evicted.len(), "한 후보가 두 번 밀려났다");
                }
            }
        }
    }

    #[test]
    fn the_heap_keeps_the_best_m_and_orders_them() {
        let out = key_order(&[(0.1, 1), (0.9, 2), (0.5, 3), (0.7, 4)], 2);
        assert_eq!(out, vec![1, 3]); // 0.9 다음 0.7
    }

    #[test]
    fn ties_break_on_the_smaller_identifier() {
        // 같은 점수 셋 중 둘만 남으면 식별자가 작은 둘이 남아야 한다.
        let out = key_order(&[(0.5, 30), (0.5, 10), (0.5, 20)], 2);
        assert_eq!(out, vec![1, 2]); // id 10, id 20
    }

    #[test]
    fn arrival_order_does_not_change_the_result() {
        let a = key_order(&[(0.3, 1), (0.8, 2), (0.5, 3)], 2);
        let b = key_order(&[(0.5, 3), (0.3, 1), (0.8, 2)], 2);
        // 색인이 아니라 남은 식별자로 비교한다.
        assert_eq!(a, vec![1, 2]);
        assert_eq!(b, vec![2, 0]);
    }

    #[test]
    fn a_zero_capacity_heap_admits_nothing() {
        let out = key_order(&[(0.5, 1)], 0);
        assert!(out.is_empty());
    }

    fn g(
        s: Structure,
        m: usize,
        n: usize,
        knap: bool,
        repaired: bool,
        fair: bool,
    ) -> (bool, Option<f32>) {
        let (exact, guarantee, _) = guarantee_of(s, m, n, knap, repaired, fair, false);
        (exact, guarantee)
    }

    #[test]
    fn guarantees_follow_the_documented_table() {
        use Structure::*;
        assert_eq!(g(Modular, 0, 0, false, false, false), (true, None));
        assert_eq!(g(Modular, 1, 0, false, false, false), (true, None));
        assert_eq!(
            g(Modular, 3, 0, false, false, false),
            (false, Some(1.0 / 3.0))
        );
        assert_eq!(
            g(Submodular, 0, 0, false, false, false),
            (false, Some(GUARANTEE_CARDINALITY))
        );
        assert_eq!(
            g(Submodular, 1, 0, false, false, false),
            (false, Some(GUARANTEE_MATROID))
        );
        assert_eq!(
            g(Submodular, 0, 0, true, false, false),
            (false, Some(GUARANTEE_KNAPSACK_SUBMODULAR))
        );
        // 할당량은 매트로이드 하나로 센다.
        assert_eq!(g(Modular, 0, 0, false, false, true), (true, None));
        assert_eq!(
            g(Submodular, 0, 0, false, false, true),
            (false, Some(GUARANTEE_MATROID))
        );
        assert_eq!(g(Modular, 1, 0, false, false, true), (false, Some(0.5)));
        assert_eq!(
            guarantee_of(Modular, 0, 0, false, false, true, false).2,
            GuaranteeBasis::FairMatroid
        );
        // 표에 없는 조합에는 계수를 주지 않는다.
        assert_eq!(g(Submodular, 2, 1, false, false, false), (false, None));
        assert_eq!(g(Unknown, 0, 0, false, false, false), (false, None));
        assert_eq!(g(Modular, 1, 0, true, false, false), (false, None));
        // 교체가 일어나면 아무것도 남지 않는다.
        assert_eq!(g(Modular, 0, 0, false, true, false), (false, None));
    }

    #[test]
    fn top_sum_takes_the_largest_k_and_ignores_negatives() {
        let mut v = vec![0.1, 0.9, -3.0, 0.5];
        assert!((top_sum(&mut v, 2) - 1.4).abs() < 1e-12);
        let mut v = vec![-1.0, -2.0];
        assert_eq!(top_sum(&mut v, 5), 0.0);
    }

    #[test]
    fn fractional_knapsack_fills_by_density_and_splits_the_last_item() {
        // 밀도 3, 1, 1. 용량 4 에 첫째(비용 2) 전부와 둘째의 절반(비용 4 중 2)이 들어간다.
        let mut items = vec![(4.0, 4), (6.0, 2), (1.0, 1)];
        assert!((fractional_knapsack(&mut items, 4) - 8.0).abs() < 1e-12);
        // 비용 0 은 통째로 들어간다.
        let mut items = vec![(5.0, 0), (1.0, 10)];
        assert!((fractional_knapsack(&mut items, 1) - 5.1).abs() < 1e-12);
    }

    #[test]
    fn the_fair_state_follows_the_extendability_condition() {
        // 그룹 0 의 하한 2, K = 3. 그룹 밖(None)은 하나만 들어갈 수 있다.
        let mut f = FairState {
            group: vec![None, None, Some(0), Some(0)],
            minimum: vec![2],
            count: vec![0],
            load: 2,
            k: 3,
        };
        assert!(f.extendable(0));
        f.take(0);
        assert!(
            !f.extendable(1),
            "그룹 밖을 하나 더 넣으면 하한 둘을 채울 자리가 없다"
        );
        assert!(f.extendable(2));
        f.take(2);
        assert!(f.extendable(3));
    }
}
