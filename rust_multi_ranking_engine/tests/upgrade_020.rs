//! 0.2 판에서 들어온 동작을 검사한다.
//!
//! | 항목 | 확인하는 것 |
//! | --- | --- |
//! | 가중 RRF | 가중치가 없으면 0.1 판 값과 같고, 있으면 축마다 곱해진다 |
//! | 동점 구간 | 같은 값의 후보는 식별자와 무관하게 같은 점수를 받는다 |
//! | 축별 입장 | 한 축에서만 뛰어난 후보도 풀에 남고, 입력 순서가 결과를 못 바꾼다 |
//! | 예약 자리 | 주 절단에서 밀린 후보라도 요구 조건을 채우면 풀에 남는다 |
//! | Greedy+Max | 배낭형에서 두 갈래 비교보다 나은 해를 찾는다 |
//! | 인증 상한 | 전수 조사한 최적값 이상이다 |
//! | 할당량 | 교체 없이 하한을 채우고 정확성 선언이 남는다 |
//! | 검증과 오류 | 뜻 없는 설정과 증명된 불가능을 각각 따로 알린다 |
//! | 축별 k 와 풀 정규화 | 축마다 다른 k 가 기여값에 들어가고, 범위 없는 축이 풀 분포로 고쳐져 가중합에 들어간다 |
//! | 상한으로 미리 떨어뜨리기 | 채점기가 낸 상한이 절단선에 못 미치면 채점하지 않고, 결과는 그대로다 |
//! | 시설 입지와 다양성 문 | 수요를 고르게 받치는 집합을 고르고, 풀이 이미 다양하면 목적함수를 끈다 |
//! | 묶음 채점 | 1단계가 후보를 묶어 채점해도 탈락 순서와 호출 수가 하나씩 할 때와 같다 |

mod common;

use common::{authority, corpus, relevance, Doc, Lcg, Unbounded, Unit};
use rust_multi_ranking_engine::*;

// ── 가중 RRF 와 동점 ───────────────────────────────────────────────

/// 값이 모두 다른 입력이면 축마다 `1 / (k + r)` 이 그대로 들어간다. 0.1 판과 같은 값이다.
#[test]
fn unweighted_rrf_matches_the_plain_formula() {
    let docs: Vec<Doc> = (0..20)
        .map(|id| Doc {
            id,
            relevance: Some(0.01 + id as f32 * 0.03),
            authority: 0.9 - id as f32 * 0.04,
            ..Doc::default()
        })
        .collect();
    let out = Engine::new()
        .scorer(Unit("relevance", relevance))
        .scorer(Unit("authority", authority))
        .fuse(Fusion::rrf())
        .budget(Budget::TopK(5))
        .run(docs)
        .unwrap();

    for r in &out.ranked {
        for t in &r.fusion.terms {
            let FusionInput::Rank(rank) = t.input else {
                panic!("동점이 없는 입력에 순위 구간이 나왔다: {:?}", t.input);
            };
            assert_eq!(t.weight, 1.0);
            assert_eq!(t.contribution, 1.0 / (DEFAULT_RRF_K + rank as f32));
        }
    }
}

/// 가중치는 축의 기여값에 곱해지고 기록에 남는다.
#[test]
fn rrf_weights_scale_each_axis() {
    let out = Engine::new()
        .scorer(Unit("relevance", relevance))
        .scorer(Unit("authority", authority))
        .fuse(Fusion::rrf_weighted(
            60.0,
            vec![
                (ScorerId::new("relevance"), 2.0),
                (ScorerId::new("authority"), 0.5),
            ],
        ))
        .budget(Budget::TopK(5))
        .pool_multiplier(64)
        .run(corpus(3, 120))
        .unwrap();

    for r in &out.ranked {
        for t in &r.fusion.terms {
            let w = if t.scorer.as_str() == "relevance" {
                2.0
            } else {
                0.5
            };
            match t.input {
                FusionInput::Rank(rank) => {
                    assert_eq!(t.weight, w);
                    assert!((t.contribution - w / (60.0 + rank as f32)).abs() < 1e-7);
                }
                FusionInput::TiedRank { .. } => assert_eq!(t.weight, w),
                FusionInput::Skipped => {}
                other => panic!("순위 융합에 값 입력이 나왔다: {other:?}"),
            }
        }
        assert!((r.fusion.recompute() - r.fused).abs() < 1e-6);
    }
}

/// 같은 값의 후보는 순위 구간을 함께 차지하고 같은 기여값을 받는다. 식별자를 바꿔
/// 달아도 점수의 모음은 그대로다.
#[test]
fn tied_candidates_get_the_same_score_whatever_their_ids() {
    let make = |offset: u64| -> Vec<Doc> {
        let values = [0.9, 0.7, 0.7, 0.7, 0.5, 0.3];
        values
            .iter()
            .enumerate()
            .map(|(i, v)| Doc {
                // 동점 셋의 식별자 순서를 뒤집어 단다.
                id: if (1..=3).contains(&i) {
                    offset + 10 - i as u64
                } else {
                    i as u64
                },
                relevance: Some(*v),
                ..Doc::default()
            })
            .collect()
    };
    let run = |docs: Vec<Doc>| {
        Engine::new()
            .scorer(Unit("relevance", relevance))
            .fuse(Fusion::rrf())
            .budget(Budget::TopK(6))
            .run(docs)
            .unwrap()
    };

    let a = run(make(0));
    let b = run(make(100));

    let tied: Vec<&Ranked<Doc>> = a
        .ranked
        .iter()
        .filter(|r| r.candidate.relevance == Some(0.7))
        .collect();
    assert_eq!(tied.len(), 3);
    let mean = (2..=4).map(|r| 1.0f64 / (60.0 + r as f64)).sum::<f64>() / 3.0;
    for r in &tied {
        assert_eq!(
            r.fusion.terms[0].input,
            FusionInput::TiedRank { first: 2, last: 4 }
        );
        assert!((r.fused as f64 - mean).abs() < 1e-7);
    }

    let mut fa: Vec<u32> = a.ranked.iter().map(|r| r.fused.to_bits()).collect();
    let mut fb: Vec<u32> = b.ranked.iter().map(|r| r.fused.to_bits()).collect();
    fa.sort_unstable();
    fb.sort_unstable();
    assert_eq!(fa, fb, "식별자를 바꿔 달아도 점수 모음이 같아야 한다");
}

// ── 1단계 입장 ────────────────────────────────────────────────────

/// 후보 10,000 개, K = 10, 풀 배수 5. 첫 축으로만 자르면 첫 축 중간에 있는 후보는
/// 두 번째 축에서 1 위여도 풀에 못 든다. 축별 입장은 그 후보를 남긴다.
#[test]
fn per_axis_keeps_a_candidate_that_only_one_axis_likes() {
    const STAR: u64 = 4_242;
    let docs = || -> Vec<Doc> {
        let mut rng = Lcg::new(17);
        (0..10_000u64)
            .map(|id| Doc {
                id,
                relevance: Some(if id == STAR { 0.5 } else { rng.unit() }),
                authority: if id == STAR { 1.0 } else { rng.unit() * 0.99 },
                ..Doc::default()
            })
            .collect()
    };
    let engine = |policy: AdmissionPolicy| {
        Engine::new()
            .scorer(Unit("relevance", relevance))
            .scorer(Unit("authority", authority))
            .fuse(Fusion::rrf())
            .admission_policy(policy)
            .budget(Budget::TopK(10))
            .pool_multiplier(5)
            .rejections(Rejections::Keep)
    };
    let reason_of = |out: &Outcome<Doc>| -> Option<RejectReason> {
        out.rejected
            .iter()
            .find(|r| r.candidate.id == STAR)
            .map(|r| r.reason.clone())
    };

    let first = engine(AdmissionPolicy::FirstCheap).run(docs()).unwrap();
    assert_eq!(reason_of(&first), Some(RejectReason::OutOfPool));

    let per_axis = engine(AdmissionPolicy::PerAxis).run(docs()).unwrap();
    assert_ne!(reason_of(&per_axis), Some(RejectReason::OutOfPool));
    assert_eq!(per_axis.trace.admission_policy, AdmissionPolicy::PerAxis);
    // 축마다 ceil(50 / 2) = 25 자리라 풀 상한은 50 이다.
    assert_eq!(per_axis.trace.pool_capacity, 50);
    assert!(per_axis.selection.pool_size <= per_axis.trace.pool_capacity);
    assert!(per_axis.is_complete());
    assert_eq!(per_axis.selection.scope, GuaranteeScope::Pool);
}

/// 1단계 절단이 실제로 걸리는 크기에서도 도착 순서가 결과를 못 바꾼다. 힙마다 동점을
/// 식별자로 가르고 풀을 식별자 순으로 모으기 때문이다.
#[test]
fn arrival_order_does_not_change_a_cut_per_axis_run() {
    let docs = corpus(29, 600);
    let engine = || {
        Engine::new()
            .scorer(Unit("relevance", relevance))
            .scorer(Unit("authority", authority))
            .fuse(Fusion::rrf())
            .budget(Budget::TopK(8))
            .pool_multiplier(3)
    };
    let forward = engine().run(docs.clone()).unwrap();
    assert!(
        forward.rejected_counts.out_of_pool > 0,
        "절단이 걸려야 한다"
    );

    let mut shuffled = docs;
    let mut rng = Lcg::new(5);
    for i in (1..shuffled.len()).rev() {
        shuffled.swap(i, rng.below(i as u32 + 1) as usize);
    }
    let scrambled = engine().run(shuffled).unwrap();

    let key = |o: &Outcome<Doc>| -> Vec<(u64, u32)> {
        o.ranked
            .iter()
            .map(|r| (r.candidate.id, r.fused.to_bits()))
            .collect()
    };
    assert_eq!(key(&forward), key(&scrambled));
}

/// 자르지 않는 정책은 입력 전부를 풀로 쓴다.
#[test]
fn the_all_policy_never_cuts() {
    let out = Engine::new()
        .scorer(Unit("relevance", relevance))
        .scorer(Unit("authority", authority))
        .fuse(Fusion::rrf())
        .admission_policy(AdmissionPolicy::All)
        .budget(Budget::TopK(3))
        .pool_multiplier(1)
        .run(corpus(1, 300))
        .unwrap();
    assert_eq!(out.rejected_counts.out_of_pool, 0);
    assert_eq!(out.selection.pool_size, 300);
    assert_eq!(out.selection.scope, GuaranteeScope::FullInput);
}

/// 주 절단이 요구 조건을 채울 유일한 후보를 잘라도 예약 자리가 그 후보를 남긴다.
/// 0.1 판은 이 입력에서 풀 안의 해가 없다며 실패했다.
#[test]
fn a_reserved_seat_keeps_the_only_candidate_that_meets_a_requirement() {
    let docs: Vec<Doc> = (0..1_000u64)
        .map(|id| Doc {
            id,
            source: if id == 777 { "rare" } else { "common" },
            relevance: Some(if id == 777 {
                0.001
            } else {
                0.5 + (id % 97) as f32 / 200.0
            }),
            ..Doc::default()
        })
        .collect();
    let out = Engine::new()
        .scorer(Unit("relevance", relevance))
        .fuse(Fusion::weighted_sum())
        .require(Requirement::at_least("rare", 1, |d: &Doc| {
            d.source == "rare"
        }))
        .budget(Budget::TopK(5))
        .pool_multiplier(2)
        .run(docs)
        .unwrap();

    assert!(out.ranked.iter().any(|r| r.candidate.id == 777));
    assert_eq!(out.trace.reserve_admitted, 1);
    assert!(out.is_complete());
}

// ── 배낭형 Greedy+Max ─────────────────────────────────────────────

fn knapsack_docs() -> Vec<Doc> {
    // (비용, 값). 비율 탐욕 25, 이득 탐욕 18, 단일 최고 18, 최적 32 = 4 번 + 1 번.
    [(6, 0.04), (6, 0.17), (3, 0.10), (8, 0.18), (3, 0.15)]
        .into_iter()
        .enumerate()
        .map(|(id, (tokens, v))| Doc {
            id: id as u64,
            tokens,
            relevance: Some(v),
            ..Doc::default()
        })
        .collect()
}

/// 두 갈래(비율, 이득)와 단일 최고 항목이 모두 놓치는 해를 Greedy+Max 가 찾는다.
#[test]
fn greedy_plus_max_finds_what_both_old_branches_miss() {
    let out = Engine::new()
        .scorer(Unit("relevance", relevance))
        .fuse(Fusion::weighted_sum())
        .cost(|d: &Doc| d.tokens)
        .budget(Budget::Tokens { max: 10 })
        .run(knapsack_docs())
        .unwrap();

    let mut ids: Vec<u64> = out.ranked.iter().map(|r| r.candidate.id).collect();
    ids.sort_unstable();
    assert_eq!(ids, vec![1, 4]);
    let total: f32 = out.ranked.iter().map(|r| r.fused).sum();
    assert!((total - 0.32).abs() < 1e-6);

    let s = out.selection;
    assert_eq!(s.branch, Some(KnapsackBranch::GreedyPlusMax));
    assert_eq!(s.cut_margin, CutMargin::NoCutLine);
    assert_eq!(s.guarantee, Some(GUARANTEE_KNAPSACK_MODULAR));
    assert_eq!(s.basis, GuaranteeBasis::KnapsackGreedyPlusMax);
    let ratio = s
        .certified_ratio
        .expect("모듈러 목적함수는 상한을 계산한다");
    assert!((0.5..=1.0).contains(&ratio), "인증 비율 {ratio}");
}

// ── 인증 상한과 보장 (전수 조사) ──────────────────────────────────

fn small_random(rng: &mut Lcg, n: u64) -> Vec<Doc> {
    (0..n)
        .map(|id| Doc {
            id,
            relevance: Some(rng.unit()),
            tokens: 1 + rng.below(5),
            topics: (0..1 + rng.below(3)).map(|_| rng.below(6)).collect(),
            ..Doc::default()
        })
        .collect()
}

/// `f(S) = 융합 점수 합 + 덮은 주제 수`.
fn value(docs: &[&Doc]) -> f64 {
    let mut topics: Vec<u32> = docs.iter().flat_map(|d| d.topics.clone()).collect();
    topics.sort_unstable();
    topics.dedup();
    docs.iter()
        .map(|d| f64::from(d.relevance.unwrap()))
        .sum::<f64>()
        + topics.len() as f64
}

fn optimum(docs: &[Doc], feasible: impl Fn(&[&Doc]) -> bool) -> f64 {
    let n = docs.len();
    let mut best = 0.0f64;
    for mask in 0u32..(1 << n) {
        let set: Vec<&Doc> = (0..n)
            .filter(|i| mask & (1 << i) != 0)
            .map(|i| &docs[i])
            .collect();
        if feasible(&set) {
            best = best.max(value(&set));
        }
    }
    best
}

/// 무작위 소규모 입력 300 개를 전수 조사해, 인증 상한이 최적값 아래로 내려간 적이
/// 없고 결과가 약속한 계수를 지키는지 본다. 개수 예산과 배낭형 예산을 함께 본다.
#[test]
fn the_certified_bound_never_undercuts_the_true_optimum() {
    let mut rng = Lcg::new(2_020);
    let mut violations = 0;
    for round in 0..300 {
        let docs = small_random(&mut rng, 9);
        let knapsack = round % 2 == 1;
        let mut engine = Engine::new()
            .scorer(Unit("relevance", relevance))
            .fuse(Fusion::weighted_sum())
            .objective(Coverage::new(|d: &Doc| d.topics.clone()));
        engine = if knapsack {
            engine
                .cost(|d: &Doc| d.tokens)
                .budget(Budget::Tokens { max: 7 })
        } else {
            engine.budget(Budget::TopK(3))
        };
        let out = engine.run(docs.clone()).unwrap();

        let chosen: Vec<&Doc> = out.ranked.iter().map(|r| &r.candidate).collect();
        let got = value(&chosen);
        let opt = if knapsack {
            optimum(&docs, |s| s.iter().map(|d| d.tokens).sum::<u32>() <= 7)
        } else {
            optimum(&docs, |s| s.len() <= 3)
        };

        let promised = f64::from(out.selection.guarantee.expect("표에 있는 조합이다"));
        assert!(
            got >= promised * opt - 1e-4,
            "round {round}: {got} < {promised} x {opt}"
        );

        let ratio = f64::from(
            out.selection
                .certified_ratio
                .expect("서브모듈러는 상한이 있다"),
        );
        assert!(
            ratio > 0.0 && ratio <= 1.0,
            "round {round}: 인증 비율 {ratio}"
        );
        // 인증 비율이 참이면 got / ratio 는 최적값 이상이어야 한다.
        if got / ratio < opt * (1.0 - 1e-5) - 1e-5 {
            violations += 1;
        }
        // 인증 비율은 실제 비율의 하한이다.
        assert!(
            ratio <= got / opt + 1e-5,
            "round {round}: {ratio} > {got} / {opt}"
        );
    }
    assert_eq!(violations, 0);
}

/// 시작 후보를 바꿔 가며 Greedy+ 를 돌리는 모드는 기본 설정보다 나빠지지 않고, 전수 조사한
/// 최적값의 0.6174 배 이상을 낸다. 실제로 더 좋은 해를 찾는 입력도 있어야 한다.
#[test]
fn one_guess_knapsack_never_loses_to_the_default_and_keeps_its_factor() {
    let mut rng = Lcg::new(4_937);
    let mut improved = 0;
    for round in 0..300 {
        let docs = small_random(&mut rng, 9);
        let engine = |one_guess: bool| {
            Engine::new()
                .scorer(Unit("relevance", relevance))
                .fuse(Fusion::weighted_sum())
                .objective(Coverage::new(|d: &Doc| d.topics.clone()))
                .cost(|d: &Doc| d.tokens)
                .budget(Budget::Tokens { max: 7 })
                .knapsack_one_guess(one_guess)
        };
        let plain = engine(false).run(docs.clone()).unwrap();
        let guess = engine(true).run(docs.clone()).unwrap();
        let of = |o: &Outcome<Doc>| -> f64 {
            value(&o.ranked.iter().map(|r| &r.candidate).collect::<Vec<_>>())
        };
        let (base, got) = (of(&plain), of(&guess));
        let opt = optimum(&docs, |s| s.iter().map(|d| d.tokens).sum::<u32>() <= 7);

        assert!(got >= base - 1e-5, "round {round}: {got} < {base}");
        assert!(
            got >= f64::from(GUARANTEE_KNAPSACK_ONE_GUESS) * opt - 1e-4,
            "round {round}: {got} < 0.6174 x {opt}"
        );
        assert!(guess.ranked.iter().map(|r| r.candidate.tokens).sum::<u32>() <= 7);
        assert_eq!(
            guess.selection.guarantee,
            Some(GUARANTEE_KNAPSACK_ONE_GUESS)
        );
        assert_eq!(guess.selection.basis, GuaranteeBasis::KnapsackOneGuess);
        let ratio = f64::from(guess.selection.certified_ratio.expect("상한이 있다"));
        assert!(
            ratio <= got / opt + 1e-5,
            "round {round}: 인증 비율이 실제 비율을 넘었다"
        );
        if got > base + 1e-5 {
            improved += 1;
            assert_eq!(guess.selection.branch, Some(KnapsackBranch::OneGuess));
        }
    }
    assert!(
        improved > 0,
        "300 회 중 더 좋은 해를 찾은 입력이 하나도 없었다"
    );

    let misplaced = Engine::<Doc>::new()
        .scorer(Unit("relevance", relevance))
        .budget(Budget::TopK(3))
        .knapsack_one_guess(true);
    assert_eq!(
        misplaced.validate().unwrap_err(),
        Error::InvalidSetting("knapsack_one_guess 는 Budget::Tokens 에서만 쓸 수 있다")
    );
}

// ── 할당량 ────────────────────────────────────────────────────────

fn quota_docs() -> Vec<Doc> {
    [
        (0, "A", 0.95),
        (1, "A", 0.90),
        (2, "A", 0.85),
        (3, "A", 0.80),
        (4, "B", 0.30),
        (5, "B", 0.20),
        (6, "B", 0.10),
        (7, "C", 0.75),
    ]
    .into_iter()
    .map(|(id, source, v)| Doc {
        id,
        source,
        relevance: Some(v),
        ..Doc::default()
    })
    .collect()
}

/// 할당량 하나는 확장 가능 탐욕으로 채워진다. 교체가 없으니 모듈러 목적함수에서
/// 결과는 전수 조사 최적값과 같고 정확성 선언이 남는다.
#[test]
fn a_single_quota_is_filled_without_swaps_and_stays_exact() {
    let out = Engine::new()
        .scorer(Unit("relevance", relevance))
        .fuse(Fusion::weighted_sum())
        .quota(GroupQuota::new("source", |d: &Doc| d.source, [("B", 2)]))
        .budget(Budget::TopK(4))
        .run(quota_docs())
        .unwrap();

    let mut ids: Vec<u64> = out.ranked.iter().map(|r| r.candidate.id).collect();
    ids.sort_unstable();
    assert_eq!(ids, vec![0, 1, 4, 5]);
    assert!(out.selection.exact);
    assert_eq!(out.selection.basis, GuaranteeBasis::FairMatroid);
    assert_eq!(out.selection.certified_ratio, Some(1.0));
}

/// 같은 하한을 술어 요구 조건으로 걸면 교체로 채워지고 선언이 내려간다.
#[test]
fn the_same_floor_as_a_predicate_is_repaired_and_loses_the_claim() {
    let out = Engine::new()
        .scorer(Unit("relevance", relevance))
        .fuse(Fusion::weighted_sum())
        .require(Requirement::at_least("B", 2, |d: &Doc| d.source == "B"))
        .budget(Budget::TopK(4))
        .run(quota_docs())
        .unwrap();

    let b = out
        .ranked
        .iter()
        .filter(|r| r.candidate.source == "B")
        .count();
    assert_eq!(b, 2);
    assert!(!out.selection.exact);
    assert_eq!(out.selection.basis, GuaranteeBasis::None);
}

// ── 전제 위반 ─────────────────────────────────────────────────────

/// 음수 가중치는 서브모듈러 전제를 깬다. 엔진은 값을 바꾸지 않고 그대로 쓰되 어떤
/// 보장도 선언하지 않는다.
#[test]
fn a_negative_coverage_weight_withdraws_every_claim() {
    let docs: Vec<Doc> = (0..6)
        .map(|id| Doc {
            id,
            relevance: Some(0.5 + id as f32 * 0.05),
            topics: vec![id as u32 % 3],
            ..Doc::default()
        })
        .collect();
    let out = Engine::new()
        .scorer(Unit("relevance", relevance))
        .fuse(Fusion::weighted_sum())
        .objective(
            Coverage::new(|d: &Doc| d.topics.clone())
                .weighted(|t: &u32| if *t == 0 { -5.0 } else { 1.0 }),
        )
        .budget(Budget::TopK(3))
        .run(docs)
        .unwrap();

    let s = out.selection;
    assert!(!s.assumptions.hold());
    assert!(!s.exact);
    assert_eq!(s.guarantee, None);
    assert_eq!(s.basis, GuaranteeBasis::None);
    assert_eq!(s.certified_ratio, None);
    assert!(s.to_json().contains("\"hold\":false"));
}

// ── 검증과 오류 ───────────────────────────────────────────────────

fn base() -> Engine<Doc> {
    Engine::new()
        .scorer(Unit("relevance", relevance))
        .scorer(Unit("authority", authority))
}

#[test]
fn meaningless_settings_are_rejected_before_any_candidate_is_read() {
    let w = |pairs: &[(&str, f32)]| -> Vec<(ScorerId, f32)> {
        pairs.iter().map(|(k, v)| (ScorerId::new(*k), *v)).collect()
    };
    let cases: Vec<(Engine<Doc>, Error)> = vec![
        (
            base().fuse(Fusion::rrf_with_k(-1.0)),
            Error::InvalidFusion("RRF 의 k 는 유한한 0 이상의 값이어야 한다"),
        ),
        (
            base().fuse(Fusion::rrf_with_k(f32::NAN)),
            Error::InvalidFusion("RRF 의 k 는 유한한 0 이상의 값이어야 한다"),
        ),
        (
            base().fuse(Fusion::rrf_weighted(60.0, w(&[("nope", 1.0)]))),
            Error::UnknownWeight(ScorerId::new("nope")),
        ),
        (
            base().fuse(Fusion::rrf_weighted(60.0, w(&[("relevance", -1.0)]))),
            Error::InvalidWeight(ScorerId::new("relevance")),
        ),
        (
            base().fuse(Fusion::rrf_weighted(
                60.0,
                w(&[("relevance", 1.0), ("relevance", 2.0)]),
            )),
            Error::DuplicateWeight(ScorerId::new("relevance")),
        ),
        (
            base().fuse(Fusion::rrf_weighted(
                60.0,
                w(&[("relevance", 0.0), ("authority", 0.0)]),
            )),
            Error::InvalidFusion("가중치가 모두 0 이다"),
        ),
        (
            base()
                .fuse(Fusion::rrf())
                .admission_policy(AdmissionPolicy::StreamingFusion),
            Error::InvalidSetting("StreamingFusion 절단은 값 기반 융합에서만 쓸 수 있다"),
        ),
        (
            base().threshold(f32::NAN),
            Error::InvalidSetting("threshold 는 NaN 일 수 없다"),
        ),
        (
            base().min_fit(1.5),
            Error::InvalidSetting("min_fit 은 0 이상 1 이하여야 한다"),
        ),
        (
            base().missing(MissingPolicy::Impute(f32::INFINITY)),
            Error::InvalidSetting("Impute 대체값은 유한해야 한다"),
        ),
        (
            base().budget(Budget::TailMass {
                epsilon: 0.1,
                fallback_k: 0,
            }),
            Error::InvalidBudget("fallback_k 는 1 이상이어야 한다"),
        ),
        (
            base()
                .set_constraint(constraint::max_total("cap", 3))
                .set_constraint(constraint::max_total("cap", 4)),
            Error::DuplicateConstraint("cap".to_string()),
        ),
        (
            base().quota(GroupQuota::new(
                "source",
                |d: &Doc| d.source,
                [("A", 1), ("A", 2)],
            )),
            Error::DuplicateConstraint("source=A".to_string()),
        ),
    ];
    for (i, (engine, expected)) in cases.into_iter().enumerate() {
        assert_eq!(engine.validate().unwrap_err(), expected, "case {i}");
    }
}

/// 풀 안에 같은 식별자가 둘이면 어느 쪽을 골랐는지 기록이 가리지 못하므로 멈춘다.
#[test]
fn duplicate_identifiers_in_the_pool_are_an_error() {
    let docs = vec![
        Doc {
            id: 1,
            ..Doc::default()
        },
        Doc {
            id: 2,
            ..Doc::default()
        },
        Doc {
            id: 1,
            ..Doc::default()
        },
    ];
    let err = base()
        .fuse(Fusion::rrf())
        .budget(Budget::TopK(2))
        .run(docs)
        .unwrap_err();
    assert_eq!(err, Error::DuplicateCandidate(CandidateId::num(1)));
}

/// 감사 JSON 은 스키마 판을 싣고, 숫자 식별자와 문자열 식별자를 가른다.
#[test]
fn audit_json_carries_the_schema_and_typed_identifiers() {
    let out = base()
        .fuse(Fusion::rrf())
        .budget(Budget::TopK(2))
        .run(corpus(4, 30))
        .unwrap();
    let r = &out.ranked[0];
    let json = r.to_json(&CandidateId::num(r.candidate.id));
    assert!(json.starts_with(&format!("{{\"schema_version\":{AUDIT_SCHEMA_VERSION}")));
    assert!(json.contains("\"type\":\"num\""));
    let sel = out.selection.to_json();
    assert!(sel.contains("\"basis\":"));
    assert!(sel.contains("\"cut_margin\":{\"state\":"));
}

// ── 묶음 채점 ─────────────────────────────────────────────────────

/// 1단계는 후보를 묶음으로 읽어 축마다 이어서 채점한다. 묶음 경계를 여러 번 넘는 입력에서도
/// 단항 제약과 결측 탈락은 도착 순서대로 기록되고, 앞 축에서 떨어진 후보는 뒤 축에 넘어가지
/// 않는다. 풀 밖 탈락은 절단 버퍼를 비울 때 기록되므로 도착 순서가 아니지만, 무엇이 떨어지는지와
/// 기록 순서는 실행마다 같다.
#[test]
fn batched_scoring_keeps_call_counts_and_a_stable_rejection_record() {
    const N: u64 = 200;
    let run = || {
        let docs: Vec<Doc> = (0..N)
            .map(|id| Doc {
                id,
                // 뒤로 갈수록 낮다. 풀에 남는 것은 채점된 후보 중 앞의 여섯이다.
                relevance: (id % 5 != 0).then_some(0.99 - id as f32 * 0.004),
                authority: 0.5,
                ..Doc::default()
            })
            .collect();
        Engine::new()
            .scorer(Unit("relevance", relevance))
            .scorer(Unit("authority", authority))
            .fuse(Fusion::weighted_sum())
            .missing(MissingPolicy::Reject)
            .unary(constraint::predicate("not_seventh", |d: &Doc| {
                d.id % 7 != 0
            }))
            .budget(Budget::TopK(3))
            .pool_multiplier(2)
            .rejections(Rejections::Keep)
            .run(docs)
            .unwrap()
    };
    let out = run();

    assert!(out.is_complete());
    let barred = (0..N).filter(|id| id % 7 == 0).count() as u64;
    let unscored = (0..N).filter(|id| id % 7 != 0 && id % 5 == 0).count() as u64;
    assert_eq!(out.rejected_counts.unary_constraint, barred);
    assert_eq!(out.rejected_counts.not_scored, unscored);
    assert_eq!(out.trace.scorers[0].calls, N - barred);
    assert_eq!(out.trace.scorers[0].missing, unscored);
    assert_eq!(out.trace.scorers[1].calls, N - barred - unscored);
    assert_eq!(out.selection.pool_size, 6);

    let ids_with = |keep: fn(&RejectReason) -> bool| -> Vec<u64> {
        out.rejected
            .iter()
            .filter(|r| keep(&r.reason))
            .map(|r| r.candidate.id)
            .collect()
    };
    let on_arrival = ids_with(|r| {
        matches!(
            r,
            RejectReason::UnaryConstraint(_) | RejectReason::NotScored(_)
        )
    });
    assert_eq!(on_arrival.len() as u64, barred + unscored);
    assert!(
        on_arrival.windows(2).all(|w| w[0] < w[1]),
        "단항 제약과 결측 탈락이 도착 순서로 기록되지 않았다"
    );

    // 풀에 남는 것은 채점된 후보 중 점수가 높은 여섯, 곧 식별자가 가장 작은 여섯이다.
    let scored: Vec<u64> = (0..N).filter(|id| id % 7 != 0 && id % 5 != 0).collect();
    let mut cut = ids_with(|r| matches!(r, RejectReason::OutOfPool));
    cut.sort_unstable();
    assert_eq!(cut, scored[6..].to_vec());

    let again = run();
    let order =
        |o: &Outcome<Doc>| -> Vec<u64> { o.rejected.iter().map(|r| r.candidate.id).collect() };
    assert_eq!(
        order(&out),
        order(&again),
        "탈락 기록 순서가 실행마다 달랐다"
    );
}

// ── 축별 k 와 풀 정규화 ───────────────────────────────────────────

/// 축마다 준 `k` 가 그 축의 기여값에 들어가고, 주지 않은 축은 기본값을 쓴다. 감사 출력에는
/// 기본값과 다른 축에만 `k` 가 실린다.
#[test]
fn each_axis_can_have_its_own_rrf_k() {
    let docs: Vec<Doc> = (0..20)
        .map(|id| Doc {
            id,
            relevance: Some(0.01 + id as f32 * 0.03),
            authority: 0.9 - id as f32 * 0.04,
            ..Doc::default()
        })
        .collect();
    let out = Engine::new()
        .scorer(Unit("relevance", relevance))
        .scorer(Unit("authority", authority))
        .fuse(Fusion::rrf_per_axis(
            60.0,
            Vec::new(),
            vec![(ScorerId::new("authority"), 10.0)],
        ))
        .budget(Budget::TopK(5))
        .run(docs)
        .unwrap();

    for r in &out.ranked {
        assert_eq!(r.fusion.k, Some(60.0));
        for t in &r.fusion.terms {
            let FusionInput::Rank(rank) = t.input else {
                panic!("동점이 없는 입력이다: {:?}", t.input);
            };
            let k = if t.scorer.as_str() == "authority" {
                10.0
            } else {
                60.0
            };
            assert_eq!(t.k, Some(k));
            assert_eq!(t.contribution, 1.0 / (k + rank as f32));
        }
        assert_eq!(r.fused, r.fusion.recompute());
        let json = r.to_json(&r.candidate.id());
        assert_eq!(json.matches("\"k\":10").count(), 1, "{json}");
    }
}

/// 범위 없는 축은 그대로는 가중합에 못 들어가고, 풀 분포로 고치면 들어간다. 고친 값은 풀의
/// 최솟값과 최댓값으로 정해지고 원래 값과 함께 기록된다.
#[test]
fn an_unbounded_axis_joins_a_weighted_sum_once_normalized_in_the_pool() {
    let docs = || -> Vec<Doc> {
        (0..40)
            .map(|id| Doc {
                id,
                relevance: Some(((id * 7) % 40) as f32 / 40.0),
                logit: -5.0 + id as f32 * 0.5,
                ..Doc::default()
            })
            .collect()
    };
    let engine = || {
        Engine::new()
            .scorer(Unit("relevance", relevance))
            .scorer(Unbounded("logit"))
            .fuse(Fusion::weighted_sum())
            .budget(Budget::TopK(5))
            .pool_multiplier(4)
    };

    assert!(matches!(
        engine().run(docs()),
        Err(Error::IncompatibleScale { .. })
    ));

    let out = engine()
        .normalize_in_pool("logit", PoolNorm::MinMax)
        .run(docs())
        .unwrap();
    // 고친 값은 풀이 정해진 뒤에야 나오므로 1단계는 축별로 자른다.
    assert_eq!(out.trace.admission_policy, AdmissionPolicy::PerAxis);
    assert!(out.is_complete());

    // 풀은 축마다 상위 10 개의 합집합이다. logit 축의 풀 최댓값은 14.5(id 39)이고, 최솟값은
    // relevance 상위 10 개에 든 것 중 가장 작은 logit 이다.
    let pool_min = (0..40u64)
        .filter(|id| (id * 7) % 40 >= 30 || *id >= 30)
        .map(|id| -5.0 + id as f32 * 0.5)
        .fold(f32::INFINITY, f32::min);
    let pool_max = 14.5f32;
    for r in &out.ranked {
        let t = &r.fusion.terms[1];
        let FusionInput::Normalized {
            raw,
            value,
            method,
            imputed,
        } = t.input
        else {
            panic!("풀 정규화를 건 축인데 입력이 {:?}", t.input);
        };
        assert_eq!(raw, r.candidate.logit);
        assert_eq!(method, PoolNorm::MinMax);
        assert!(!imputed);
        let expected = (f64::from(raw) - f64::from(pool_min)) / f64::from(pool_max - pool_min);
        assert!((f64::from(value) - expected).abs() < 1e-6);
        assert_eq!(t.contribution, t.weight * value);
        assert!(matches!(r.fusion.terms[0].input, FusionInput::Value(_)));
        assert!((r.fused - r.fusion.recompute()).abs() < 1e-6);
        assert!(r
            .to_json(&r.candidate.id())
            .contains("\"kind\":\"normalized\""));
    }

    // 입력 순서를 뒤집어도 풀이 같으므로 고친 값과 순위가 같다.
    let mut reversed = docs();
    reversed.reverse();
    let again = engine()
        .normalize_in_pool("logit", PoolNorm::MinMax)
        .run(reversed)
        .unwrap();
    let key = |o: &Outcome<Doc>| -> Vec<(u64, f32)> {
        o.ranked.iter().map(|r| (r.candidate.id, r.fused)).collect()
    };
    assert_eq!(key(&out), key(&again));
}

/// 뜻이 없는 축별 설정은 후보를 읽기 전에 걸린다.
#[test]
fn axis_settings_that_cannot_hold_are_rejected() {
    let two = || {
        Engine::<Doc>::new()
            .scorer(Unit("relevance", relevance))
            .scorer(Unbounded("logit"))
            .budget(Budget::TopK(3))
    };
    let k = |pairs: &[(&str, f32)]| -> Vec<(ScorerId, f32)> {
        pairs.iter().map(|(n, v)| (ScorerId::new(*n), *v)).collect()
    };
    let cases: Vec<(Engine<Doc>, Error)> = vec![
        (
            two().fuse(Fusion::rrf_per_axis(60.0, Vec::new(), k(&[("nope", 10.0)]))),
            Error::UnknownScorer(ScorerId::new("nope")),
        ),
        (
            two().fuse(Fusion::rrf_per_axis(
                60.0,
                Vec::new(),
                k(&[("logit", -1.0)]),
            )),
            Error::InvalidFusion("RRF 의 축별 k 는 유한한 0 이상의 값이어야 한다"),
        ),
        (
            two().fuse(Fusion::rrf_per_axis(
                60.0,
                Vec::new(),
                k(&[("logit", 1.0), ("logit", 2.0)]),
            )),
            Error::InvalidFusion("RRF 의 축별 k 가 같은 축에 두 번 걸렸다"),
        ),
        (
            two().normalize_in_pool("logit", PoolNorm::ZScore),
            Error::InvalidSetting(
                "풀 정규화는 값 기반 융합에서만 쓸 수 있다. 순위 융합은 값의 크기를 보지 않는다",
            ),
        ),
        (
            two()
                .fuse(Fusion::weighted_sum())
                .normalize_in_pool("logit", PoolNorm::MinMax)
                .normalize_in_pool("nope", PoolNorm::MinMax),
            Error::UnknownScorer(ScorerId::new("nope")),
        ),
        (
            two()
                .fuse(Fusion::weighted_sum())
                .normalize_in_pool("logit", PoolNorm::MinMax)
                .normalize_in_pool("logit", PoolNorm::ZScore),
            Error::InvalidSetting("풀 정규화가 같은 축에 두 번 걸렸다"),
        ),
        (
            two()
                .fuse(Fusion::weighted_sum())
                .normalize_in_pool("logit", PoolNorm::FloorMax { floor: f32::NAN }),
            Error::InvalidSetting("FloorMax 의 floor 는 유한해야 한다"),
        ),
        (
            two()
                .fuse(Fusion::weighted_sum())
                .normalize_in_pool("logit", PoolNorm::MinMax)
                .admission_policy(AdmissionPolicy::StreamingFusion),
            Error::InvalidSetting(
                "풀 정규화를 건 싼 축이 있으면 StreamingFusion 절단을 쓸 수 없다",
            ),
        ),
    ];
    for (engine, expected) in cases {
        assert_eq!(engine.validate().unwrap_err(), expected);
    }
}

// ── 상한으로 미리 떨어뜨리기 ───────────────────────────────────────

/// 점수의 상한을 싸게 낼 줄 아는 축. `slack` 만큼 느슨한 상한을 준다.
struct Bounded {
    name: &'static str,
    value: fn(&Doc) -> Option<f32>,
    slack: f32,
    bounded: bool,
}

impl Scorer<Doc> for Bounded {
    fn id(&self) -> ScorerId {
        ScorerId::new(self.name)
    }
    fn scale(&self) -> ScoreScale {
        ScoreScale::Unit
    }
    fn cost(&self) -> ScorerCost {
        ScorerCost::Cheap
    }
    fn score(&self, d: &Doc) -> Option<f32> {
        (self.value)(d)
    }
    fn has_upper_bound(&self) -> bool {
        self.bounded
    }
    fn upper_bound(&self, d: &Doc) -> Option<f32> {
        // 값을 못 내는 후보의 상한은 모른다고 답한다.
        (self.value)(d).map(|v| v + self.slack)
    }
}

/// 상한을 쓰든 안 쓰든 고른 것과 점수가 같아야 한다. 달라지는 것은 채점기 호출 수뿐이다.
/// 융합 방식, 결측 정책, 입장 정책, 상한의 느슨함을 바꿔 가며 본다.
#[test]
fn an_upper_bound_skips_scoring_without_changing_the_result() {
    let mut rng = Lcg::new(77);
    let mut docs: Vec<Doc> = (0..4_000)
        .map(|id| Doc {
            id,
            relevance: (rng.next_u32() % 11 != 0)
                .then_some((rng.next_u32() % 10_000) as f32 / 10_000.0),
            authority: (rng.next_u32() % 10_000) as f32 / 10_000.0,
            source: if id % 97 == 0 { "rare" } else { "arxiv" },
            ..Doc::default()
        })
        .collect();
    // 좋은 후보가 앞에 오면 절단선이 일찍 높아져 뒤의 후보가 많이 걸러진다.
    docs.sort_by(|a, b| b.authority.total_cmp(&a.authority));

    let build = |bounded: bool, slack: f32, variant: usize| -> Engine<Doc> {
        let axis = |name: &'static str, value: fn(&Doc) -> Option<f32>| Bounded {
            name,
            value,
            slack,
            bounded,
        };
        let engine = Engine::new()
            .scorer(axis("relevance", relevance))
            .scorer(axis("authority", authority))
            .budget(Budget::TopK(8))
            .pool_multiplier(4);
        match variant {
            0 => engine.fuse(Fusion::weighted_sum()),
            1 => engine
                .fuse(Fusion::weighted_sum())
                .missing(MissingPolicy::Impute(0.3)),
            2 => engine
                .fuse(Fusion::weighted_sum())
                .missing(MissingPolicy::Reject),
            3 => engine.fuse(Fusion::Max),
            4 => engine.fuse(Fusion::rrf()),
            5 => engine
                .fuse(Fusion::rrf())
                .admission_policy(AdmissionPolicy::Scorer(ScorerId::new("authority"))),
            _ => engine
                .fuse(Fusion::weighted_sum())
                .require(Requirement::at_least("rare", 2, |d: &Doc| {
                    d.source == "rare"
                })),
        }
    };
    let picked = |o: &Outcome<Doc>| -> Vec<(u64, f32)> {
        o.ranked.iter().map(|r| (r.candidate.id, r.fused)).collect()
    };

    for variant in 0..7 {
        let plain = build(false, 0.0, variant).run(docs.clone()).unwrap();
        assert_eq!(plain.trace.bound_skipped, 0);
        for slack in [0.0, 0.05] {
            let fast = build(true, slack, variant).run(docs.clone()).unwrap();
            assert_eq!(
                picked(&plain),
                picked(&fast),
                "variant {variant} slack {slack}"
            );
            assert_eq!(plain.selection.pool_size, fast.selection.pool_size);
            assert!(fast.is_complete());
            assert!(
                fast.trace.bound_skipped > 0,
                "variant {variant} slack {slack}: 걸러진 후보가 없다"
            );
            assert_eq!(
                fast.trace.scorers[0].calls + fast.trace.bound_skipped,
                plain.trace.scorers[0].calls,
                "variant {variant}: 걸러진 만큼만 덜 불려야 한다"
            );
        }
    }

    // 한 축만 상한을 알면 값 융합의 키에는 상한이 없으므로 아무것도 거르지 않는다.
    let half = Engine::new()
        .scorer(Bounded {
            name: "relevance",
            value: relevance,
            slack: 0.0,
            bounded: true,
        })
        .scorer(Unit("authority", authority))
        .fuse(Fusion::weighted_sum())
        .budget(Budget::TopK(8))
        .pool_multiplier(4)
        .run(docs)
        .unwrap();
    assert_eq!(half.trace.bound_skipped, 0);
}

// ── 시설 입지와 다양성 문 ─────────────────────────────────────────

/// 주제 `t` 를 다루는 문서. 관련성은 주는 대로.
fn on_topic(id: u64, topic: u32, rel: f32) -> Doc {
    Doc {
        id,
        relevance: Some(rel),
        topics: vec![topic],
        ..Doc::default()
    }
}

fn supports(d: &Doc, demand: usize) -> f32 {
    if d.topics.contains(&(demand as u32)) {
        1.0
    } else {
        0.0
    }
}

fn same_topic(a: &Doc, b: &Doc) -> f32 {
    if a.topics == b.topics {
        1.0
    } else {
        0.0
    }
}

fn ids(o: &Outcome<Doc>) -> Vec<u64> {
    o.ranked.iter().map(|r| r.candidate.id).collect()
}

/// 관련성만 보면 같은 주제의 문서 셋이 뽑힌다. 시설 입지 목적함수를 얹으면 수요마다 하나씩
/// 받치는 집합이 뽑히고, 서브모듈러 보장과 인증 상한이 함께 나온다.
#[test]
fn facility_location_spreads_the_selection_over_the_demands() {
    let docs = || {
        vec![
            on_topic(0, 0, 0.95),
            on_topic(1, 0, 0.94),
            on_topic(2, 0, 0.93),
            on_topic(3, 1, 0.60),
            on_topic(4, 2, 0.55),
            on_topic(5, 1, 0.50),
        ]
    };
    let engine = || {
        Engine::new()
            .scorer(Unit("relevance", relevance))
            .fuse(Fusion::weighted_sum())
            .budget(Budget::TopK(3))
    };

    let plain = engine().run(docs()).unwrap();
    assert_eq!(ids(&plain), vec![0, 1, 2]);

    let spread = engine()
        .objective(FacilityLocation::new(vec![1.0, 1.0, 1.0], supports))
        .run(docs())
        .unwrap();
    assert_eq!(ids(&spread), vec![0, 3, 4]);
    assert_eq!(spread.selection.guarantee, Some(GUARANTEE_CARDINALITY));
    assert_eq!(spread.selection.basis, GuaranteeBasis::Cardinality);
    assert!(spread.selection.assumptions.hold());
    // 인증 비율은 실제 비율의 하한이다. 이 입력에서는 사전 보장보다 높게 나온다.
    let ratio = spread
        .selection
        .certified_ratio
        .expect("서브모듈러는 상한이 있다");
    assert!(
        ratio > GUARANTEE_CARDINALITY && ratio <= 1.0,
        "인증 비율 {ratio}"
    );
    assert!(spread.selection.diversity.is_none());
}

/// 다양성 문은 융합 점수 상위 후보들이 이미 서로 다르면 목적함수를 끈다. 그때 선택은 융합
/// 점수만의 것이고 모듈러의 정확성 선언이 돌아온다. 상위가 중복이면 목적함수가 켜진다.
#[test]
fn the_diversity_gate_turns_the_objective_on_only_for_a_redundant_pool() {
    let engine = |evidence: usize| {
        Engine::new()
            .scorer(Unit("relevance", relevance))
            .fuse(Fusion::weighted_sum())
            .budget(Budget::TopK(3))
            .objective(FacilityLocation::new(vec![1.0, 1.0, 1.0], supports))
            .diversity_gate(DiversityGate::new(evidence, same_topic))
    };

    // 상위 셋이 모두 주제 0 이다. 사실상 하나뿐이라 증거 셋에 모자란다.
    let redundant = vec![
        on_topic(0, 0, 0.95),
        on_topic(1, 0, 0.94),
        on_topic(2, 0, 0.93),
        on_topic(3, 1, 0.60),
        on_topic(4, 2, 0.55),
    ];
    let out = engine(3).run(redundant.clone()).unwrap();
    let d = out.selection.diversity.expect("문을 달았다");
    assert_eq!(d.examined, 3);
    assert!((d.effective_distinct - 1.0).abs() < 1e-4);
    assert_eq!(d.required, 3.0);
    assert!(d.applied);
    assert_eq!(ids(&out), vec![0, 3, 4]);
    assert_eq!(out.selection.basis, GuaranteeBasis::Cardinality);
    assert!(out
        .selection
        .to_json()
        .contains("\"diversity\":{\"examined\":3"));

    // 증거가 하나만 필요한 질의에서는 같은 풀이어도 문이 열리지 않는다.
    let single = engine(1).run(redundant).unwrap();
    assert!(!single.selection.diversity.expect("문을 달았다").applied);
    assert_eq!(ids(&single), vec![0, 1, 2]);

    // 상위 셋이 서로 다른 주제다. 목적함수를 끄고 융합 점수로만 고른다. 목적함수가 켜졌다면
    // 주제 2 를 새로 받치는 4 번이 2 번보다 이득이 커서 뽑혔을 것이다.
    let varied = vec![
        on_topic(0, 0, 0.95),
        on_topic(1, 1, 0.94),
        on_topic(2, 3, 0.93),
        on_topic(3, 1, 0.60),
        on_topic(4, 2, 0.55),
    ];
    let out = engine(3).run(varied.clone()).unwrap();
    let d = out.selection.diversity.expect("문을 달았다");
    assert!((d.effective_distinct - 3.0).abs() < 1e-4);
    assert!(!d.applied);
    assert_eq!(ids(&out), vec![0, 1, 2]);
    assert!(
        out.selection.exact,
        "목적함수가 꺼지면 모듈러의 정확성 선언이 돌아온다"
    );
    assert_eq!(out.selection.basis, GuaranteeBasis::ModularMatroid);

    let ungated = Engine::new()
        .scorer(Unit("relevance", relevance))
        .fuse(Fusion::weighted_sum())
        .budget(Budget::TopK(3))
        .objective(FacilityLocation::new(vec![1.0, 1.0, 1.0], supports))
        .run(varied)
        .unwrap();
    assert_eq!(ids(&ungated), vec![0, 1, 4]);
}

/// 다양성 문의 뜻 없는 설정은 후보를 읽기 전에 걸린다.
#[test]
fn a_diversity_gate_that_cannot_work_is_rejected() {
    let base = || {
        Engine::<Doc>::new()
            .scorer(Unit("relevance", relevance))
            .fuse(Fusion::weighted_sum())
    };
    let cases: Vec<(Engine<Doc>, &str)> = vec![
        (
            base().diversity_gate(DiversityGate::new(2, same_topic)),
            "diversity_gate 는 objective 와 함께 써야 한다",
        ),
        (
            base()
                .objective(FacilityLocation::new(vec![1.0], supports))
                .diversity_gate(DiversityGate::new(0, same_topic)),
            "diversity_gate 의 증거 수와 top 은 1 이상이어야 한다",
        ),
        (
            base()
                .objective(FacilityLocation::new(vec![1.0], supports))
                .cost(|d: &Doc| d.tokens)
                .budget(Budget::Tokens { max: 10 })
                .diversity_gate(DiversityGate::new(2, same_topic)),
            "배낭형 예산에서는 diversity_gate 에 top 을 줘야 한다",
        ),
    ];
    for (engine, message) in cases {
        assert_eq!(
            engine.validate().unwrap_err(),
            Error::InvalidSetting(message)
        );
    }
}
