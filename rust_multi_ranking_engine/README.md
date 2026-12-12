# rust_multi_ranking_engine

A Rust library for combining scores from multiple sources and selecting a constrained subset of candidates, with evidence for every selection and rejection.

Use it between retrieval or scoring and the component that consumes the selected items. Candidates can be documents, events, products, or any application type with a stable identifier. The engine supplies fusion, bounded candidate admission, set selection, and result accounting. Your application supplies the data and scorers.

| Property | Current source tree |
| --- | --- |
| Package version | `0.2.0`, alpha; see [CHANGELOG.md](CHANGELOG.md) for changes from 0.1 |
| Rust | Edition 2021; manifest declares Rust 1.71 for the core |
| Python | Python 3.9 or later; the `python` feature uses PyO3 0.29 and requires Rust 1.83 or later |
| Default dependencies | `thiserror`; no model, inference runtime, network client, or foreign function interface |
| Optional features | `serde`, `parallel`, `python` |
| License | Apache-2.0 |

This guide describes the current checkout. A published package or an older tag may not contain the same result-contract fixes. Minimum Rust versions are declared requirements, not a claim that every optional dependency resolution has been tested on those versions.

## Research foundations

These references explain algorithms and assumptions behind the implementation. They do not certify every combination of callbacks and constraints accepted by the API.

| Reference | Connection to this library |
| --- | --- |
| Nemhauser, Wolsey, and Fisher, [An analysis of approximations for maximizing submodular set functions I](https://link.springer.com/article/10.1007/BF01588971), 1978 | Cardinality-constrained monotone submodular maximization; `GUARANTEE_CARDINALITY = 1 - 1/e` |
| Fisher, Nemhauser, and Wolsey, [An analysis of approximations for maximizing submodular set functions II](https://link.springer.com/chapter/10.1007/BFb0121195), 1978 | Matroid-constrained greedy approximation; `GUARANTEE_MATROID = 1/2` |
| Avdiukhin, Yaroslavtsev, and Zhou, ["Bring Your Own Greedy"+Max: Near-Optimal 1/2-Approximations for Submodular Knapsack](https://arxiv.org/abs/1910.05646), AISTATS 2020 | Greedy+Max for a knapsack budget, Theorem 1.1; `GUARANTEE_KNAPSACK_SUBMODULAR = 1/2` |
| El Halabi, Mitrovic, Norouzi-Fard, Tardos, and Tarnawski, [Fairness in Streaming Submodular Maximization: Algorithms and Hardness](https://arxiv.org/abs/2010.07431), NeurIPS 2020 | Lemma 4.1: sets that can still be extended to meet per-group minimums within `K` form a matroid; used by `Engine::quota` |
| Cormack, Clarke, and Buettcher, [Reciprocal Rank Fusion outperforms Condorcet and individual Rank Learning Methods](https://plg.uwaterloo.ca/~gvcormac/cormacksigir09-rrf.pdf), 2009 | Reciprocal-rank fusion and conventional `k = 60` |
| Feldman, Nutov, and Shoham, [Practical Budgeted Submodular Maximization](https://arxiv.org/abs/2007.04937), 2020 | 1-Guess Greedy+, Theorem 2; `GUARANTEE_KNAPSACK_ONE_GUESS`, about `0.6174`, behind `.knapsack_one_guess(true)` |
| Zhang, Jia, and Zhu, [Covering the Unseen: Information Demand Coverage Optimization for Retrieval-Augmented Generation](https://arxiv.org/abs/2606.29328), 2026 preprint | Demand-weighted facility location is monotone submodular (Lemma 1, Proposition 2); `FacilityLocation` |
| Brouillette, Kagabo, Faghihi, and Ghazzali, [Finding the Right Balance: Relevance and Diversity in LLM Retrieval](https://arxiv.org/abs/2610.09412), 2026 preprint | Diversify only when the top results are redundant relative to the evidence a query needs; `DiversityGate` |
| Friedman and Dieng, [The Vendi Score](https://arxiv.org/abs/2210.02410), 2022 | The effective number of distinct items used by `DiversityGate` |
| Bruch, Gai, and Ingber, [An Analysis of Fusion Functions for Hybrid Retrieval](https://arxiv.org/abs/2210.11934), ACM TOIS 2023 | RRF is sensitive to its parameters and a convex combination of normalized scores is a strong alternative; motivates per-axis `k` and `PoolNorm` |
| Clauset, Shalizi, and Newman, [Power-law distributions in empirical data](https://arxiv.org/abs/0706.1062), 2009 | Motivation for likelihood-based fitting and distribution-distance checks; the engine uses a simpler finite Zipf procedure |

`GUARANTEE_KNAPSACK_MODULAR = 1/2` corresponds to standard modified-greedy comparison with the best singleton. Version 0.1 reported `(1 - 1/e) / 2` for the submodular knapsack case after Leskovec et al. (KDD 2007); 0.2 runs Greedy+Max and reports `1/2`. Every factor remains conditional on the assumptions in [Constraints, objectives, and guarantees](#8-constraints-objectives-and-guarantees).

## Contents

1. [Capabilities and scope](#1-capabilities-and-scope)
2. [Quick start](#2-quick-start)
3. [Installation and features](#3-installation-and-features)
4. [Execution model](#4-execution-model)
5. [Core types and callback contracts](#5-core-types-and-callback-contracts)
6. [Rust API reference](#6-rust-api-reference)
7. [Fusion, scales, and missing scores](#7-fusion-scales-and-missing-scores)
8. [Constraints, objectives, and guarantees](#8-constraints-objectives-and-guarantees)
9. [Selection budgets](#9-selection-budgets)
10. [Results and audit evidence](#10-results-and-audit-evidence)
11. [Python binding reference](#11-python-binding-reference)
12. [Pipeline integration](#12-pipeline-integration)
13. [Extension points](#13-extension-points)
14. [Build and test](#14-build-and-test)
15. [Performance, limits, and troubleshooting](#15-performance-limits-and-troubleshooting)
16. [Repository layout](#16-repository-layout)
17. [License](#17-license)

## 1. Capabilities and scope

- Combine heterogeneous scores with weighted Reciprocal Rank Fusion (RRF), with a separate `k` per axis if needed, or normalize scores, by a fixed map or by the pool's distribution, for weighted value fusion.
- Evaluate cheap scorers across the input and expensive scorers only on a bounded pool. A cheap scorer that can bound its own score lets stage one skip candidates that cannot reach the cut line.
- Apply candidate filters, group caps, total-count caps, and cost constraints.
- Add a coverage or facility-location objective whose marginal gain depends on the items already selected, and turn it on only when the top results are redundant.
- Choose a fixed count, derive a count from a fitted score distribution, or select within an integer cost budget, optionally with a costlier search that raises the knapsack factor to about 0.6174.
- Require a minimum number of matching candidates, or per-group minimums through a group quota, and return a typed error that separates a proven impossibility from a failed repair.
- Return axis scores, fusion terms, rejection reasons, selection metadata with a per-run certified ratio, and execution counters.
- Use Rust traits or the Python dictionary interface without linking a model into the core.

A single score with an unconstrained top-K requirement usually needs only sorting or a heap. This library is useful when several scoring sources, set constraints, or auditable decisions must work together. It does not retrieve candidates, deduplicate identities, train models, tokenize text, or solve arbitrary constrained optimization exactly.

## 2. Quick start

### Rust

After adding the dependency described in [Installation and features](#3-installation-and-features), place this in `src/main.rs`. It selects two documents while allowing at most one per source.

```rust
use rust_multi_ranking_engine::{
    constraint, Budget, Candidate, CandidateId, Engine, Fusion,
    ScoreScale, Scorer, ScorerCost, ScorerId,
};

struct Doc {
    id: u64,
    source: &'static str,
    relevance: f32,
}

impl Candidate for Doc {
    fn id(&self) -> CandidateId { CandidateId::Num(self.id) }
}

struct Relevance;
impl Scorer<Doc> for Relevance {
    fn id(&self) -> ScorerId { ScorerId::new("relevance") }
    fn scale(&self) -> ScoreScale { ScoreScale::Unit }
    fn cost(&self) -> ScorerCost { ScorerCost::Cheap }
    fn score(&self, doc: &Doc) -> Option<f32> { Some(doc.relevance) }
}

fn main() -> rust_multi_ranking_engine::Result<()> {
    let engine = Engine::new()
        .scorer(Relevance)
        .fuse(Fusion::weighted_sum())
        .set_constraint(constraint::max_per_group(
            "one_per_source", 1, |doc: &Doc| doc.source,
        ))
        .budget(Budget::TopK(2));
    engine.validate()?;

    let out = engine.run([
        Doc { id: 1, source: "manual", relevance: 0.9 },
        Doc { id: 2, source: "manual", relevance: 0.8 },
        Doc { id: 3, source: "wiki", relevance: 0.7 },
    ])?;

    let ids: Vec<_> = out.ranked.iter().map(|r| r.candidate.id).collect();
    assert_eq!(ids, vec![1, 3]);
    assert!(out.is_complete());
    assert_eq!(out.rejected_counts.set_constraint, 1);
    for row in &out.ranked {
        assert_eq!(row.fusion.recompute(), row.fused);
        println!("{}", row.to_json(&row.candidate.id()));
    }
    Ok(())
}
```

### Python

Install from source first. Python setters mutate the engine and return `None`; do not chain them.

```python
from rust_multi_ranking_engine import Engine

engine = Engine()
engine.scorer("relevance", scale="unit")
engine.scorer("authority", scale="unit")
engine.fuse("weighted_sum", weights={"relevance": 0.8, "authority": 0.2})
engine.max_per_group("source", 1, id="one_per_source")
engine.budget_top_k(2)

out = engine.run([
    {"id": "a", "scores": {"relevance": 0.9, "authority": 0.8},
     "groups": {"source": "manual"}, "text": "Install the client."},
    {"id": "b", "scores": {"relevance": 0.8, "authority": 0.9},
     "groups": {"source": "manual"}, "text": "Configure the client."},
    {"id": "c", "scores": {"relevance": 0.7, "authority": 0.7},
     "groups": {"source": "wiki"}, "text": "Troubleshooting notes."},
])

assert [row.id for row in out.ranked] == ["a", "c"]
assert out.is_complete()
assert out.rejected_counts["set_constraint"] == 1
print(out.selection)
for row in out.ranked:
    print(row.rank, row.candidate["text"], row.to_json())
```

The result contains the selected set in selection order. A higher fused score can lose to a group cap or to a candidate with greater coverage gain.

## 3. Installation and features

### Rust dependency

For development against this checkout, use a path dependency. This example assumes your application and the engine are sibling directories; adjust the relative path to your layout.

```toml
[dependencies]
rust_multi_ranking_engine = { path = "../rust_multi_ranking_engine" }
```

Enable optional features in the same declaration when needed:

```toml
[dependencies]
rust_multi_ranking_engine = { path = "../rust_multi_ranking_engine", features = ["parallel", "serde"] }
```

| Feature | Effect | Boundary |
| --- | --- | --- |
| Default, no features | Ranking, fusion, constraints, objectives, budgets, and audit JSON | Pure Rust; no model downloads |
| `serde` | Serialization and deserialization for supported value types | Does not make `Engine`, `Outcome<C>`, or every generic result serializable |
| `parallel` | Rayon execution of expensive scoring batches | Callbacks must tolerate concurrent calls and different batch partitions |
| `python` | PyO3 extension using the stable Python application binary interface, `abi3-py39` | Source builds need a compatible Rust toolchain and Python |

Audit JavaScript Object Notation (JSON) output is available without `serde`. The standard Python build enables `python` only. Keep `parallel` out of Python callback builds: worker callbacks must acquire Python's interpreter lock, and that combination is not the supported binding configuration.

### Python source installation

From the repository root, with Rust and a native linker installed:

```shell
python -m venv .venv
```

Activate it on Windows:

```powershell
.venv\Scripts\Activate.ps1
```

Or on Linux and macOS:

```bash
source .venv/bin/activate
```

Build and install through the backend declared in `pyproject.toml`:

```shell
python -m pip install .
python -c "import rust_multi_ranking_engine as r; print(r.__version__, r.__status__)"
```

For binding development or wheel creation:

```shell
python -m pip install "maturin>=1.5,<2.0"
maturin develop --release
maturin build --release
```

Build dependencies may need network access on first use. The `abi3` setting permits a compatible wheel to serve multiple supported CPython versions on the same platform and architecture; wheels remain platform-specific. Registry installation depends on a compatible release being available there. Source installation is the route for the current behavior documented here.

## 4. Execution model

Let `N` be the input count, `M` the pool capacity, and `K` the requested or derived count.

| Stage | Work | Candidates involved |
| --- | --- | --- |
| Validate | Check scorers, scales, fusion parameters and weights, admission, budget, numeric settings, and constraint identifiers | Before consuming input |
| Filter and admit | Apply unary filters, compute cheap scores, retain the best admission keys in bounded buffers, and keep reserved seats for lower bounds | Input stream |
| Refine | Run expensive scorers, handle missing scores, fuse axes, apply the fused-score threshold | Retained pool |
| Select | Derive the budget when needed and perform constrained greedy selection | Eligible pool |
| Repair | Satisfy predicate lower bounds with feasible replacements; a single quota is satisfied during selection instead | Selected set and eligible alternatives |
| Report | Return selected rows, rejection counts and retained details, and traces | Every input item is accounted for on success |

### Pool sizing and admission

The default pool multiplier is `32`. Capacity uses saturating arithmetic and is at least one.

| Budget | Pool capacity before saturation |
| --- | --- |
| `TopK(k)` | `k * pool_multiplier` |
| `TailMass { fallback_k, .. }` | `max(fallback_k, 1) * pool_multiplier` |
| `Tokens { max }` | `max * pool_multiplier` |

Each admission channel collects up to twice its seats and then drops the worse half in one selection pass, so stage one holds at most twice the pool capacity, plus one batch of 64 candidates, at any moment. The retained set is the same as a heap would keep.

Ranks cannot be computed over a stream before the pool exists, so stage one needs a separate rule for what to keep. `AdmissionPolicy` chooses it:

| Policy | Stage-one rule | Default for |
| --- | --- | --- |
| `PerAxis` | One buffer per cheap axis with `ceil(M / A)` seats each, where `A` is the number of cheap axes; the pool is their union | RRF |
| `Scorer(id)` | One buffer keyed by a named cheap axis; `.admission(id)` sets this | |
| `FirstCheap` | One buffer keyed by the first registered cheap axis; the 0.1 RRF behavior | |
| `StreamingFusion` | One buffer keyed by fusion over the cheap axes; rejected for RRF | Weighted and maximum fusion |
| `All` | No cut; every admitted input reaches stage two | |

`PerAxis` keeps a candidate that only one source ranks highly. Under `FirstCheap`, a document ranked 5,000th by the first retriever and 1st by the second is discarded before fusion; under `PerAxis` it reaches the pool. `PerAxis` and `FirstCheap` need at least one cheap scorer. With no cheap axes under `StreamingFusion`, admission keys are all negative infinity and identifiers decide pool membership. Register a useful cheap scorer even when an expensive scorer supplies the final signal.

Each lower bound also gets reserved seats: for every predicate requirement and every quota group with a positive minimum, each admission channel keeps up to that minimum of the best matching candidates in a small heap of its own. Candidates that only a reserved seat kept are counted in `trace.reserve_admitted`. Reserved seats add at most the sum of minimums times the number of channels to the pool.

Pool pruning still precedes expensive scoring and coverage optimization. Apart from reserved seats, a discarded candidate cannot later improve the selected set. Increase the multiplier when admission is a weak proxy for the final objective, and measure quality against a larger pool. `selection.scope` reports `Pool` whenever stage one discarded anything.

### Determinism

Admission ties and greedy ties use `CandidateId`: numeric identifiers sort before text identifiers, then each variant sorts ascending. The stage-two pool is assembled in identifier order, so arrival order cannot change the pool or the result even when stage one cuts. RRF ties do not use identifiers: equal values share their rank interval and receive the same contribution (see [Reciprocal Rank Fusion](#reciprocal-rank-fusion)). Supply unique, stable identifiers and callbacks that return the same values for the same inputs.

Floating-point fusion follows scorer registration order. Keep that order fixed. Parallel equivalence additionally requires scores to be independent of batch size and partitioning. Timing, arrival order of rejection details, and a first-N rejection sample are not deterministic ranking guarantees. The engine does not merge duplicates. If two pool members share an identifier, `run` returns `DuplicateCandidate`; duplicates discarded in stage one are not detected.

## 5. Core types and callback contracts

| Type or trait | Purpose |
| --- | --- |
| `Candidate` | Implements `id(&self) -> CandidateId` for an application type |
| `CandidateId` | `Num(u64)` or `Text(Box<str>)`; `CandidateId::text(...)` constructs text IDs |
| `ScorerId`, `ConstraintId` | Named identifiers with `new(...)` and `as_str()` |
| `Scorer<C>` | Declares identity, scale, cost, and candidate or batch scoring |
| `ScoreScale` | `Unit`, `Unbounded`, or `Rank` |
| `ScorerCost` | `Cheap` for stage one; `Expensive` for stage two |
| `ScoreSet` | Registered axis values, including missing values |
| `UnaryConstraint<C>` | Tests one candidate through `allows` |
| `SetConstraint<C>` | Tests addition to a selected set through `admits` |
| `SetObjective<C>` | Supplies an additional set-dependent marginal gain |
| `Requirement<C>` | Minimum matching count enforced after initial selection |
| `GroupQuota<C>` | Per-group minimums over disjoint groups, enforced during selection when possible |
| `AdmissionPolicy` | Stage-one cut rule; see [Pool sizing and admission](#pool-sizing-and-admission) |
| `Outcome<C>` | Selected rows, rejection information, selection metadata, and trace |

`Engine<C>` requires `C: Candidate + Sync`. Registered scorers, constraints, and objectives are stored through trait objects and must satisfy their `Sync` and registration-time `'static` bounds. `run` borrows the engine and consumes an `IntoIterator<Item = C>`, so an engine can be reused with fresh inputs.

### Scorer contract

- `id`, `scale`, and `cost` must be stable. The engine caches them at registration.
- `score(&C)` returns `Option<f32>`. `None` means unavailable, distinct from a measured zero.
- `score_batch(&[&C])` must return exactly one value per input, in the same order. Its default implementation calls `score` for each candidate.
- Expensive scorers use `score_batch`. Cheap scorers use `score` during admission. Stage one reads candidates in batches of 64 and scores a batch one axis at a time, so the engine reads up to 64 candidates ahead and calls axis A for the whole batch before axis B. Results and call counts are the same as scoring one candidate at a time, and filter and missing-score rejections are recorded in arrival order.
- A cheap scorer may implement `has_upper_bound()` and `upper_bound(&C)`, a cheaper upper bound on its own score. Once a cut line exists, stage one drops a candidate without scoring it when the admission key built from the bounds cannot reach the cut line. **If a bound is ever below the real score, candidates that belong in the pool disappear silently**; the engine cannot check this. Return `None` for a candidate whose bound is unknown. Candidates dropped this way are `OutOfPool`, are not counted in `calls`, and are counted in `trace.bound_skipped`. With value fusion, every cheap axis with positive weight must provide a bound or nothing is dropped. `Normalized` scorers pass the bound through the normalizer.
- `Candidate::id` is called for candidates that enter the pool and for candidates whose key ties the cut line, not for every input.
- A length mismatch returns `Error::BatchLengthMismatch`. Each parallel chunk is checked independently, so an extra result in one chunk cannot cancel a missing result in another.
- The engine cannot detect reordered batch values. Preserve the positional mapping.
- `Normalized<S>` forwards the underlying batch call and normalizes returned values, preserving `None` entries and allowing malformed lengths to be detected.

The engine treats a returned `NaN` as missing after scoring. It does not generally reject infinities or validate that a declared `Unit` score lies in `[0, 1]`. Normalizers transform values before the engine observes them. Validate raw model outputs in the adapter when strict numerical validity matters.

`ScoreSet::get(&id)` distinguishes an absent axis (`None`) from a registered axis with no value (`Some(None)`). `iter()` returns axes in registration order. Result scores include any explicit normalization; they need not be the original model logits.

## 6. Rust API reference

The application programming interface (API) uses builder methods that consume and return `Self`. `validate` and `run` borrow `&self`.

| Method | Meaning or default |
| --- | --- |
| `Engine::new()` | Empty configuration; register at least one scorer |
| `.scorer(scorer)` | Append a scorer with a unique identifier |
| `.fuse(fusion)` | Default: `Fusion::rrf()` with `k = 60` |
| `.missing(policy)` | Default: `MissingPolicy::Skip` |
| `.unary(constraint)` | Append a filter evaluated before scoring |
| `.set_constraint(constraint)` | Append an upper-bound or other set constraint |
| `.objective(objective)` | Set the additional objective; default: none |
| `.require(requirement)` | Append a predicate lower bound, repaired by replacement |
| `.quota(quota)` | Append per-group minimums; see [Lower bounds and quotas](#lower-bounds-and-quotas) |
| `.normalize_in_pool(scorer_id, PoolNorm)` | Rescale one axis by the stage-two pool distribution; see [Pool normalization](#pool-normalization) |
| `.diversity_gate(DiversityGate)` | Use the objective only when the top results are redundant; see [Facility location and the diversity gate](#facility-location-and-the-diversity-gate) |
| `.knapsack_one_guess(bool)` | Costlier, better search for `Budget::Tokens`; see [Integer cost budget](#integer-cost-budget) |
| `.budget(budget)` | Default: `Budget::TopK(10)` |
| `.cost(fn(&C) -> u32)` | Required with `Budget::Tokens`; closure must be `Sync + 'static` |
| `.pool_multiplier(u32)` | Default: `32`; zero is invalid |
| `.admission(scorer_id)` | Same as `.admission_policy(AdmissionPolicy::Scorer(id))` |
| `.admission_policy(policy)` | Default: `PerAxis` for RRF, `StreamingFusion` for value fusion |
| `.threshold(f32)` | Drop candidates below this fused score; default: no threshold |
| `.rejections(policy)` | Default: `Rejections::Keep` |
| `.min_fit(f32)` | Default: `0.9` for tail-mass fitting |
| `.validate()` | Check configuration without consuming candidates |
| `.run(candidates)` | Validate, execute, and return `Result<Outcome<C>>` |

### Errors

Match variants instead of parsing display strings. Current core display messages are in Korean.

| Error | Cause and action |
| --- | --- |
| `NoScorers` | Register at least one scorer |
| `DuplicateScorer` | Give each axis a unique name |
| `IncompatibleScale` | Normalize non-unit axes, call `normalize_in_pool` for an unbounded axis, or use RRF |
| `UnknownScorer` | Correct a per-axis `k` or pool normalization naming an unregistered axis |
| `UnknownWeight` | Correct a weight naming an unregistered axis |
| `InvalidWeight`, `DuplicateWeight` | Use one finite nonnegative weight per axis |
| `InvalidFusion` | Use a finite nonnegative RRF `k` and at least one positive weight |
| `UnknownAdmissionScorer` | Register or correct the admission axis |
| `ExpensiveAdmissionScorer` | Choose a cheap admission axis |
| `NoAdmissionScorer` | Add a cheap axis for RRF |
| `InvalidBudget` | Use positive `TopK`, valid tail epsilon, positive `fallback_k`, or provide a token cost function |
| `InvalidSetting` | Fix a `NaN` threshold, a `min_fit` outside `[0, 1]`, a nonfinite imputation value, or `StreamingFusion` under RRF |
| `DuplicateConstraint` | Give filters, set constraints, requirements, quotas, and quota groups unique identifiers within each kind |
| `InvalidPoolMultiplier` | Set the multiplier to at least one |
| `BatchLengthMismatch { scorer, expected, got }` | Fix the scorer's positional batch output |
| `InfeasibleRequirement { id, needed, available }` | Proven impossible in the pool: fewer matching candidates than needed, or quota minimums summing above `K` |
| `RequirementRepairFailed { id, needed, available }` | Replacement search failed; a feasible set may still exist. Consider a quota |
| `DuplicateCandidate(id)` | Deduplicate identifiers upstream |

Validation checks declared configuration, not arbitrary callback semantics. It covers the floating-point settings the engine owns, but it does not prove mathematical declarations, validate scorer outputs, or catch Rust callback panics. A failed run returns an error rather than a partial `Outcome`; an iterator may already have been consumed when a runtime error occurs.

## 7. Fusion, scales, and missing scores

### Scale compatibility

| Fusion | `Unit` | `Unbounded` | `Rank` |
| --- | --- | --- | --- |
| `Fusion::weighted_sum()` or `Fusion::WeightedSum` | Accepted | Rejected | Rejected |
| `Fusion::Max` | Accepted | Rejected | Rejected |
| `Fusion::rrf()` or `Fusion::Rrf` | Accepted | Accepted | Accepted |

An `Unbounded` axis with `.normalize_in_pool(...)` is accepted by weighted and maximum fusion. A `Rank` axis is not.

**Every axis is ordered higher-first, including `Rank`.** If a retriever returns rank 1 as best, convert it to a decreasing utility such as `1 / (rank + 1)`. Negate a distance when smaller distances should rank higher. A scale declaration does not reverse ordering.

### Reciprocal Rank Fusion

For each participating axis, the engine ranks surviving candidates by score and adds `w / (k + rank)`, with one-based rank. `Fusion::rrf()` uses `k = 60` and `w = 1`; `Fusion::rrf_with_k(k)` supplies another constant; `Fusion::rrf_weighted(k, weights)` supplies per-axis weights with the same rules as weighted fusion (empty list means one for every axis; omitted axes get zero).

Equal values share a rank interval. If `t` candidates tie at ranks `r` through `r + t - 1`, each receives the mean of `1 / (k + i)` over that interval, times `w`, and the trace records `TiedRank { first, last }`. Without ties the value is bit-for-bit the 0.1 formula. Version 0.1 split ties by identifier instead, so a smaller identifier received a better rank.

`Fusion::rrf_per_axis(k, weights, axis_k)` gives named axes their own `k`; other axes use the default. RRF is sensitive to `k`, and retrievers of different depth or quality can call for different values (Bruch et al. 2023). Each fusion term records the `k` it used, and audit JSON writes it on a term only when it differs from the default.

RRF uses ordering rather than magnitude. It reranks the retained pool, so upstream rank gaps and ranks of discarded candidates are not preserved. Validation rejects a negative or nonfinite `k`, default or per-axis, and a per-axis `k` that names an unregistered axis or the same axis twice.

### Weighted and maximum fusion

Despite its name, `WeightedSum` computes a **weighted mean** over participating axes:

`fused = sum(weight_i * value_i) / sum(weight_i)`.

An empty weight list assigns each axis weight one. With an explicit nonempty list, omitted axes have weight zero. Under `Skip`, missing axes do not contribute to the denominator. Validation rejects unknown, duplicate, negative, and nonfinite weights, and a list whose weights are all zero.

`Fusion::Max` takes the largest participating value. With no participating values, fusion yields zero. A `Unit` declaration makes axes structurally compatible; it does not establish probability calibration or comparable business meaning.

### Explicit normalization

Import `ScorerExt` and wrap a Rust scorer with `.normalized(normalizer)`.

| Normalizer | Transformation |
| --- | --- |
| `Normalizer::Sigmoid` | `1 / (1 + exp(-x))` |
| `Normalizer::Clamp01` | Clamp to `[0, 1]` |
| `Normalizer::MinMax { min, max }` | Map a fixed interval to `[0, 1]`, then clamp; return zero when `max <= min` |

Min-max bounds are supplied externally. Estimating them from an incoming stream would make earlier and later candidates incomparable. Sigmoid maps a logit into a unit interval but does not itself calibrate a model.

### Pool normalization

When no fixed transformation is known, `.normalize_in_pool(scorer_id, norm)` rescales one axis using the values observed in the stage-two pool. It applies to weighted and maximum fusion; under RRF it is a configuration error because RRF ignores magnitude.

| `PoolNorm` | Transformation | When the pool has no spread |
| --- | --- | --- |
| `MinMax` | `(v - min) / (max - min)` | 0.5 |
| `FloorMax { floor }` | `(v - floor) / (max - floor)`, with `floor` the axis's theoretical minimum | 0 |
| `ZScore` | `(v - mean) / std`; not confined to `[0, 1]` | 0 |
| `ThreeSigma` | `(v - (mean - 3 std)) / (6 std)`, clamped to `[0, 1]` | 0.5 |

Statistics use population standard deviation and only values a scorer actually returned. An imputed value is transformed by the same map but does not enter the statistics, so under `MinMax` it can fall outside `[0, 1]`. The trace records `FusionInput::Normalized { raw, value, method, imputed }`.

**The normalized value depends on the pool.** A different multiplier, admission policy, or input changes the statistics and therefore the fused scores. The pool itself does not depend on arrival order, so results stay deterministic. A normalized value is not known until the pool is fixed, which has two consequences: when a cheap axis is pool-normalized the default admission policy becomes `PerAxis`, and choosing `StreamingFusion` explicitly is rejected. Bruch et al. (2023) report that a convex combination of normalized scores can outperform RRF and is not very sensitive to the choice of normalization; that is their finding on their benchmarks, not a property this library verifies for your data.

### Missing scores

| Policy | Behavior |
| --- | --- |
| `MissingPolicy::Skip` | Omit the axis; weighted fusion renormalizes remaining weights |
| `MissingPolicy::Impute(value)` | Use a fallback value and record an imputed term |
| `MissingPolicy::Reject` | Reject with `NotScored(scorer_id)` |

A missing cheap score under `Reject` removes a candidate before admission. A missing expensive score removes it during refinement, without refilling the pool from candidates already discarded in stage one.

## 8. Constraints, objectives, and guarantees

### Built-in constraints

| Constructor | Behavior | Mathematical declaration |
| --- | --- | --- |
| `constraint::predicate(id, fn(&C) -> bool)` | Candidate filter | Unary filter |
| `constraint::max_per_group(id, max, key)` | At most `max` candidates per equal key | Partition matroid |
| `constraint::max_total(id, max)` | At most `max` selected candidates | Uniform matroid |
| `constraint::cost_budget(id, limit, fn(&C) -> f64)` | Total floating-point cost at most `limit` | General non-matroid constraint |
| `Requirement::at_least(id, n, predicate)` | At least `n` matching selected candidates | Separate lower-bound repair |
| `GroupQuota::new(id, key, [(value, min), ...])` | At least `min` selected candidates per listed key value | Extendable sets form a matroid when it is the only lower bound |

`constraint::group_counts(items, key)` helps inspect a selected set. Upper bounds compose by intersection. A generic `cost_budget` enforces an additional ceiling but does not activate the dedicated knapsack algorithm used by `Budget::Tokens`.

### Coverage and custom objectives

Without a set objective, the objective is the sum of fused scores. With one, each selection step uses:

`gain(S, candidate) = fused(candidate) + objective.marginal_gain(S, candidate)`.

`Coverage::new(|candidate| candidate_topics)` rewards newly covered keys. Duplicate topics within a candidate or across selected candidates count once. `.weighted(|key| weight)` assigns each unique key a value. Use finite nonnegative weights when relying on monotone submodular guarantees. Choose the weight scale deliberately: one coverage unit can dominate a small RRF score.

### Facility location and the diversity gate

`FacilityLocation::new(weights, |candidate, demand| similarity)` scores a set by how well it supports each of `m` information demands, such as sub-queries or aspects of a question:

`F(S) = sum over demands j of weight_j * max over s in S of max(similarity(s, j), 0)`.

Unlike `Coverage`, support is continuous: a candidate that supports an already well-supported demand slightly better earns only the difference. The function is monotone submodular for nonnegative weights (Zhang et al. 2026, Lemma 1 and Proposition 2), so the greedy factors and the certified bound apply. Negative or nonfinite weights and nonfinite similarities withdraw the run's claims. That paper folds relevance into the demand weights and maximizes this function alone; this engine adds the marginal gain to the fused score, so the weight scale sets the balance between relevance and coverage. One gain evaluation calls the similarity function `(selected + 1) * m` times; precompute it on the candidate when it is expensive.

Diversifying a pool that is already varied can push out relevant candidates. `DiversityGate::new(evidence, |a, b| similarity)` turns the objective on only when it is needed (Brouillette et al. 2026): it computes the Vendi score `T` of the top `k` candidates by fused score, the effective number of distinct items between 1 and `k` (Friedman and Dieng 2022), and uses the objective only when `T < min(evidence, k)`. Otherwise the run selects by fused score alone, the selection is modular, and its metadata follows that structure. `selection.diversity` records `examined`, `effective_distinct`, `required`, and `applied`. `k` defaults to the count budget; call `.top(n)` to set it, which is required with a token budget.

`evidence` is the number of distinct pieces of evidence the query needs, and the engine cannot know it. The paper takes it from gold annotations and states that label-free estimation was not tested. With `evidence = 1` the gate never opens. The similarity must be symmetric with 1 for identical candidates, such as cosine similarity. The decision costs one `k x k` eigendecomposition, intended for `k` in the tens. The gate formula was confirmed from a summary of the paper's body, not its full text.

### Lower bounds and quotas

Predicate requirements (`.require`) run after greedy selection. Repair searches for feasible replacements, preserves requirements satisfied earlier, and checks every requirement before returning success. For deterministic predicates and valid constraint implementations, a successful result satisfies all registered lower bounds and the enforced upper bounds.

Repair is a single-replacement heuristic, and requirement order can affect success. Failures are split. `InfeasibleRequirement` is returned before selection when the pool provably cannot meet a bound: fewer matching candidates than needed, or quota minimums whose sum exceeds `K`. `RequirementRepairFailed` means the replacement search failed; a feasible set may still exist and need several coordinated swaps. In both, `available` counts candidates matching the predicate before accounting for other constraints, not feasible replacements.

If repair changes the selection, the result reports `exact = false` and `guarantee = None`. Requirements already satisfied do not by themselves downgrade the metadata.

A `GroupQuota` assigns each candidate to at most one listed group and sets a minimum per group. When it is the only lower bound and the budget is a count, the greedy step only accepts candidates after which every minimum can still be met within `K` (El Halabi et al. 2020, Lemma 4.1). Those sets form a matroid, so a modular objective stays exact (`basis = FairMatroid`) and no replacement happens. With predicate requirements, several quotas, or a token budget, quotas are converted into predicate requirements and use repair. Quota groups appear in errors as `quota_id=value`.

### Approximation metadata

A matroid is a family of feasible sets with hereditary and exchange properties. Submodularity means diminishing marginal gains. Custom implementations declare these properties through `is_matroid()` and `is_submodular()`; the engine trusts those declarations.

The following table describes metadata dispatch for the **eligible pool**, subject to mathematical assumptions. Bounds require a normalized, nonnegative, monotone objective, valid constraint declarations, and appropriate nonnegative costs. The engine does not prove these conditions. Submodularity alone does not establish monotonicity, and negative scores or marginal gains can invalidate a bound.

Here `p` counts registered matroid set constraints; the cardinality budget is handled separately.

Here a single quota on the quota path counts as one more matroid.

| Objective | Constraints | `exact` | `guarantee` | `basis` |
| --- | --- | --- | --- | --- |
| Modular, no additional objective | Cardinality with zero or one matroid | `true` | `None` | `ModularMatroid`, or `FairMatroid` for a quota |
| Modular | Cardinality with `p > 1` matroids | `false` | `1 / p` | `MatroidIntersection` |
| Monotone submodular | Cardinality only | `false` | `1 - 1/e`, about `0.632` | `Cardinality` |
| Monotone submodular | Cardinality with one matroid | `false` | `0.5` | `MatroidIntersection`, or `FairMatroid` for a quota |
| Monotone submodular | Cardinality with `p > 1` matroids | `false` | `1 / (p + 1)` | `MatroidIntersection` |
| Modular | `Budget::Tokens`, no additional set constraints | `false` | `0.5` | `KnapsackGreedyPlusMax` |
| Monotone submodular | `Budget::Tokens`, no additional set constraints | `false` | `0.5` | `KnapsackGreedyPlusMax` |
| Modular or monotone submodular | `Budget::Tokens` with `.knapsack_one_guess(true)`, no additional set constraints | `false` | about `0.6174` | `KnapsackOneGuess` |
| Any | Generic non-matroid constraint, including `CostBudget` | `false` | `None` | `None` |
| Any | Token budget combined with matroid constraints | `false` | `None` | `None` |
| Undeclared objective, or selection changed by repair | Any | `false` | `None` | `None` |

`None` means no factor is reported for that configuration; it does not measure quality. `exact = true` is conditional metadata, not proof that admission preserved the globally optimal set from the original input; `selection.scope` says whether stage one discarded anything (`Pool`) or not (`FullInput`).

The engine also checks the assumptions it can observe. `selection.assumptions` counts negative and nonfinite marginal gains seen during selection, and `objective_flagged` reports an objective that withdrew its own assumption (built-in `Coverage` does so when a weight is negative or nonfinite; it still uses the weight as given). If any check fails, `exact`, `guarantee`, `basis`, and `certified_ratio` are all withdrawn.

`selection.certified_ratio` is a per-run bound: `f(S) / U`, where `U` is an upper bound on the optimum within the pool. For count budgets, `U` is the smallest of `f(S_i) + (sum of the K largest marginal gains outside S_i)` over greedy prefixes `S_i` of size 0, 1, 2, 4, 8, and the final set. For token budgets, `U` uses a fractional knapsack over marginal gains. These bounds hold for monotone submodular objectives under any additional matroid constraints, so the ratio is often far above the worst-case factor. It is `1.0` when `exact` is true and `None` when the objective does not declare submodularity or an assumption failed.

## 9. Selection budgets

### Fixed count

`Budget::TopK(k)` selects up to `k` candidates; `k` must be positive. Filters, constraints, or a small pool can leave fewer than `k`. Inspect the selected count and rejection evidence.

### Tail-mass count

`Budget::tail_mass(epsilon, fallback_k)` fits a finite Zipf distribution to descending fused scores after refinement and thresholding, then derives a count intended to leave at most `epsilon` of fitted mass outside the prefix.

The validator accepts `0 <= epsilon < 1`. Use positive `fallback_k` for a useful fallback. The implementation fits an exponent in `[0.01, 6]` through bounded numerical search. Fit quality is `1 - D`, where `D` is the Kolmogorov-Smirnov distance; the default acceptance threshold is `0.9`.

This quality score is not a statistical p-value, and the procedure is not the full bootstrapped power-law test described in the cited literature. It operates on the pool, not the entire input. Constraints and coverage can also change the selected items, so epsilon does not guarantee whole-corpus relevance recall or the actual selected set's omitted mass.

| Fallback reason | Trigger |
| --- | --- |
| `TooFewSamples` | Fewer than ten eligible score samples |
| `NotAMassDistribution` | Invalid mass values, including negative, nonfinite, or all-zero scores |
| `PoorFit` | Fit quality misses the configured threshold |

`BudgetTrace` records `s`, `fit_quality`, `fallback`, `reason`, and `derived_k`. Inspect it when adaptive selection is enabled. `tail_mass(s, k, v)` separately computes finite Zipf mass beyond the first `k` ranks among `v` ranks.

### Integer cost budget

`Budget::Tokens { max }` requires `.cost(|candidate| candidate_cost)` in Rust. Costs are `u32` and accumulated with a wider integer. Tokens are a common use case, but any consistently measured nonnegative integer cost can be used.

The selector runs gain-per-cost greedy selection, raw-gain greedy selection, the best feasible singleton, and Greedy+Max (each prefix of the gain-per-cost run plus the best single item that still fits), then keeps the highest objective value. `selection.branch` names the winner. This is the dedicated path associated with the knapsack factors above.

`.knapsack_one_guess(true)` adds 1-Guess Greedy+ (Feldman et al. 2020, Theorem 2): for every pool member that fits alone, start from that member, run gain-per-cost greedy with the same single-item augmentation, and keep the best. The factor rises from `1/2` to `(3 - ln 4) / (4 - ln 4)`, about `0.6174`, and the default branches still run, so the result is never worse. **The cost grows with the square of the pool size times the selection length.** On one laptop with the built-in coverage objective, a pool of 120 took 0.76 s instead of 11 ms, and a pool of 480 took 31 s instead of 83 ms, with almost no gain in value on that input. Use it with a small pool multiplier and a cheap objective, and measure.

Zero-cost candidates are allowed, so a token budget does not necessarily bound item count. It also sizes the pool from the numeric budget: a large token limit can create a large pool. A generic floating-point `CostBudget` remains an additional feasibility check with no claimed knapsack factor.

## 10. Results and audit evidence

### Outcome contract

| Field or method | Meaning |
| --- | --- |
| `ranked: Vec<Ranked<C>>` | Selected candidates in one-based selection order |
| `rejected: Vec<Rejected<C>>` | Rejection details retained by policy |
| `rejected_counts: RejectCounts` | Exact counts for all rejection categories |
| `selection: Selection` | Conditional optimality metadata and diagnostics |
| `trace: RunTrace` | Input count, pool capacity, admission policy and axis, reserved-seat count, scoring counters, and optional budget fit |
| `is_complete()` | Checks `ranked.len() + rejected_counts.total() == trace.input_count` |

`is_complete()` verifies accounting. It does not certify that K was filled, IDs were unique, callbacks were correct, or selection was globally optimal.

`Ranked<C>` contains `candidate`, `rank`, `fused`, `scores`, `fusion`, and passed set-constraint identifiers. Rank is selection order, including positions affected by repair, and need not follow descending fused score. `fused` excludes additional set-objective gain.

`FusionTrace` contains the method, missing policy, optional RRF constant, and per-axis terms. Each term records the scorer, input kind (`Value`, `Rank`, `TiedRank`, `Imputed`, or `Skipped`), effective weight, and contribution. `recompute()` reconstructs the fused score from contributions; `used_axes()` counts participating terms. This reconstructs fusion, not the history of objective gains and replacement decisions.

### Rejections and retention

| Reason | Meaning |
| --- | --- |
| `NotScored(scorer)` | A score was missing under `Reject` |
| `UnaryConstraint(id)` | A candidate filter failed |
| `SetConstraint(id)` | A registered set constraint blocks addition to the final selected set |
| `BelowThreshold` | Fused score was below the threshold |
| `Outranked` | Unselected without an identified blocking generic set constraint |
| `OutOfPool` | Admission discarded the candidate, on arrival or when a full buffer was trimmed |

A rejection row contains the candidate, reason, and optional fused score. Stage-one rejections have no fused score. If multiple generic constraints block a remaining candidate, the first matching constraint supplies the reason. The dedicated token budget has no separate variant, so budget-limited candidates can appear as `Outranked`.

| Retention policy | Stored details | Counts |
| --- | --- | --- |
| `Rejections::Keep`, default | All rejected candidates | All candidates |
| `Rejections::Count` | None | All candidates |
| `Rejections::Sample(n)` | First `n` encountered rejections, not a random sample | All candidates |

For large streams, use `Count` or a bounded `Sample`. Default `Keep` retains rejected payloads and can use memory proportional to the entire input.

### Diagnostics

| Field | Interpretation |
| --- | --- |
| `selection.exact`, `selection.guarantee`, `selection.basis` | Conditional pool-level metadata described above |
| `selection.scope` | `FullInput` when stage one discarded nothing, otherwise `Pool` |
| `selection.assumptions` | Observed assumption violations; `hold()` is false if any were seen |
| `selection.certified_ratio` | Per-run lower bound on `f(S) / optimum` within the pool |
| `selection.branch` | Winning knapsack branch for token budgets: `Ratio`, `Gain`, `Single`, `GreedyPlusMax`, or `OneGuess` |
| `selection.diversity` | The diversity gate's decision, or `None` without a gate |
| `selection.pool_size` | Stage-one pool size, before expensive-score rejection and thresholding |
| `selection.pool_exhausted` | For cardinality selection, the requested count could not be filled; inspect filters and constraints before assuming a larger pool will help |
| `selection.cut_margin` | `CutMargin::Margin(value)` at the final boundary, using marginal gain for cardinality and gain per cost for tokens; otherwise `NoRunnerUp`, `NoCutLine`, or `NothingSelected` |
| `trace.input_count`, `trace.pool_capacity` | Consumed input size and admission capacity |
| `trace.admission_policy` | The stage-one policy actually used |
| `trace.admission_scorer` | The single admission axis when one axis decided the cut, otherwise `None` |
| `trace.reserve_admitted` | Pool members kept only by a reserved seat |
| `trace.bound_skipped` | Candidates dropped without scoring because a scorer's upper bound could not reach the cut line |
| `trace.scorers` | Registration-ordered records: `scorer`, `calls`, `missing`, `elapsed_nanos` |
| `trace.budget` | Tail-mass fit information when that budget is used |

`ScorerTrace.calls` counts candidate evaluations, not batch callback invocations. Timing varies between runs.

Treat `cut_margin` as a local diagnostic. It is `NoRunnerUp` when no other candidate competed for the last seat, and `NoCutLine` when a token-budget branch other than gain-per-cost won. After repair it is not an optimality certificate. The token path's `pool_exhausted` follows internal greedy bookkeeping; do not use it as proof of feasibility, recall, or remaining budget.

### JSON output

Rust selected and rejected rows expose `to_json(&candidate_id)`, and `Selection` exposes `to_json()`. Python selected rows expose `to_json()`; Python rejected rows expose structured attributes instead. This selected-row example combines equally weighted values `1.0` and `0.5` into `0.75`:

```json
{
  "schema_version": 2,
  "candidate": {"type": "text", "value": "doc-a"},
  "rank": 1,
  "fused": 0.75,
  "scores": {"relevance": 1.0, "authority": 0.5},
  "missing_policy": "skip",
  "fusion": {
    "method": "weighted_sum",
    "terms": [
      {"scorer": "relevance", "input": {"kind": "value", "value": 1.0}, "weight": 0.5, "contribution": 0.5},
      {"scorer": "authority", "input": {"kind": "value", "value": 0.5}, "weight": 0.5, "contribution": 0.25}
    ]
  },
  "constraints": {}
}
```

Nonfinite numbers become JSON `null`. Every row starts with `schema_version` (`AUDIT_SCHEMA_VERSION`, currently `2`). Identifiers carry their type, `{"type": "num", "value": "7"}` or `{"type": "text", "value": "7"}`, so numeric and text identifiers no longer collapse; version 0.1 wrote a bare string. Tied RRF inputs render as `{"kind": "tied_rank", "first": ..., "last": ...}`. Pool-normalized inputs render as `{"kind": "normalized", "value": ..., "raw": ..., "method": ..., "imputed": ...}`. A fusion term carries `"k"` only when its axis used a `k` different from the run default. Rows do not serialize the candidate payload or provide a complete run-level schema. Store configuration, row evidence, and run metadata in an application-owned envelope when durable replay is required.

## 11. Python binding reference

The module exports `Engine`, result classes, `EngineError`, `tail_mass`, `__version__`, and `__status__`. Setters mutate the engine. Validation occurs in `run`; the binding does not expose Rust's `validate()`.

### Candidate dictionaries

| Key | Accepted data | Default or behavior |
| --- | --- | --- |
| `id` | Prefer a nonnegative integer fitting `u64`, or a string | Required; `bool` is rejected; other values fall back to string conversion |
| `scores` | Dictionary keyed by scorer name, or sequence in registration order | Omitted scores are missing; extra sequence entries are ignored |
| `groups` | Dictionary of group keys and values | Values convert to strings; absent or `None` values are missing |
| `cost` | Nonnegative integer fitting `u32` | Used for tokens; missing or `None` becomes zero |
| `cover` | Sequence of topic keys | Keys convert to strings; absent or `None` means no coverage |
| Other keys | Application payload | Preserved through the original candidate object |

Use `None` for a missing score entry, not `scores=None`. For a positive group cap, candidates with no value for that group are exempt; a cap of zero rejects all candidates through that constraint. Validate group fields upstream if missing groups must not bypass a limit.

### Configuration methods

| Method | Accepted settings |
| --- | --- |
| `scorer(name, *, scale="unit", cost="cheap", normalize=None, normalize_range=None, fn=None)` | Scales: `unit`, `unbounded`, `rank`; costs: `cheap`, `expensive` |
| `fuse(method, *, k=None, weights=None, axis_k=None)` | `rrf`, `weighted_sum`, `max`; weights as dictionary or sequence of name/weight pairs, for RRF too; `axis_k` gives named axes their own RRF `k` |
| `normalize_in_pool(axis, method, *, floor=None)` | `min_max`, `floor_max` (needs `floor`), `z_score`, `three_sigma`; value fusion only |
| `missing(policy, *, value=None)` | `skip`, `impute`, `reject`; supply `value` for imputation |
| `max_per_group(key, max, *, id=None)` | Cap each nonmissing group value |
| `max_total(max, *, id=None)` | Configure a total-count cap |
| `require_at_least(key, value, n, *, id=None)` | Require `n` matches of the group's string value, repaired by replacement |
| `quota(key, minimums, *, id=None)` | Per-group minimums as `{value: n}` or `[(value, n)]`; kept during selection when it is the only lower bound |
| `unary_min(axis, min, *, id=None)` | Filter by precomputed raw score before normalization |
| `coverage_objective()` | Enable coverage from candidate `cover` sequences |
| `budget_top_k(k)` | Fixed positive count |
| `budget_tail_mass(epsilon, fallback_k)` | Adaptive count with fallback |
| `budget_tokens(max)` | Integer budget using candidate `cost` |
| `admission(axis)` | Choose a registered cheap axis |
| `admission_policy(policy)` | `per_axis`, `first_cheap`, `streaming_fusion`, `all` |
| `knapsack_one_guess(on=True)` | Costlier, better search with `budget_tokens`; factor about `0.6174` |
| `pool_multiplier(multiplier)` | Positive multiplier; default `32` |
| `threshold(value)` | Minimum fused score after refinement |
| `min_fit(value)` | Tail-mass acceptance threshold; default `0.9` |
| `rejections(policy, *, n=None)` | `keep`, `count`, `sample`; supply `n` for sampling |
| `run(candidates)` | Consume an iterable of dictionaries and return an `Outcome` |

Normalizer names are `sigmoid`, `clamp01`, and `minmax`; the last requires `normalize_range=(min, max)`. An expensive scorer without `fn` still reads precomputed scores. Declaring cost does not invoke a model.

A callback supplied through `fn` must belong to an expensive scorer. It receives a list of original candidate objects and returns an equal-length sequence of numbers or `None` in the same order. In the standard serial Python build, each expensive scorer receives the pool as a batch. Support empty batches too. Input conversion still processes every candidate; batching does not eliminate all interpreter work.

Configuration errors generally surface as `ValueError`; execution failures such as malformed batch length, an infeasible or failed requirement, or a duplicate identifier in the pool use `EngineError`. Callback exceptions can propagate from the adapter. Match exception types rather than parsing localized strings.

### Result objects

| Object | Attributes and methods |
| --- | --- |
| `Outcome` | `ranked`, `rejected`, `rejected_counts`, `selection`, `trace`, `is_complete()` |
| `Ranked` | String `id`, `rank`, `fused`, score dictionary, fusion dictionary, constraint names, original `candidate`, `to_json()` |
| `Rejected` | String `id`, reason name, optional scorer or constraint `detail`, optional `fused`, original `candidate` |

`selection`, `trace`, and `rejected_counts` are dictionaries. `selection` holds `exact`, `guarantee`, `basis`, `scope`, `assumptions`, `certified_ratio`, `branch`, `pool_size`, `pool_exhausted`, `cut_margin` (a number or `None`), and `cut_margin_state`; `trace` adds `admission_policy`, `reserve_admitted`, and `bound_skipped`. Fusion terms report `"tied_rank"` with `value` as the first rank and `rank_last` as the last, `"normalized"` with `value`, `raw`, `method`, and `imputed`, and `k` for RRF terms. Candidate objects remain references to originals, while selected-row JSON is a snapshot from result construction. Avoid mutating returned dictionaries or candidates used as audit evidence. Scores use Rust `f32`; compare with a tolerance such as `math.isclose` rather than exact decimal equality.

## 12. Pipeline integration

### Retrieval-augmented generation

In retrieval-augmented generation (RAG), retrieve broadly, attach cheap retrieval scores, rerank the admitted pool, select under source and context limits, and pass `row.candidate` to the context builder. Token counts must come from the tokenizer used by the consuming model.

This runnable example demonstrates the callback boundary with fixed illustrative logits. It performs no model inference.

```python
from rust_multi_ranking_engine import Engine

seen_batches = []

def rerank_batch(candidates):
    seen_batches.append(len(candidates))
    # Replace this lookup with a model's batch inference adapter.
    return [candidate["rerank_logit"] for candidate in candidates]

engine = Engine()
engine.scorer("retrieval", scale="unit")
engine.scorer("rerank", scale="unbounded", cost="expensive",
              normalize="sigmoid", fn=rerank_batch)
engine.fuse("weighted_sum", weights={"retrieval": 0.3, "rerank": 0.7})
engine.admission("retrieval")
engine.max_per_group("source", 1)
engine.coverage_objective()
engine.budget_tokens(300)
engine.rejections("sample", n=20)

out = engine.run([
    {"id": "setup", "scores": {"retrieval": 0.9}, "rerank_logit": 2.0,
     "groups": {"source": "manual"}, "cover": ["setup"], "cost": 120,
     "text": "Installation procedure."},
    {"id": "config", "scores": {"retrieval": 0.8}, "rerank_logit": 1.0,
     "groups": {"source": "manual"}, "cover": ["setup"], "cost": 100,
     "text": "Configuration procedure."},
    {"id": "repair", "scores": {"retrieval": 0.7}, "rerank_logit": 1.5,
     "groups": {"source": "wiki"}, "cover": ["repair"], "cost": 140,
     "text": "Recovery procedure."},
])

assert seen_batches == [3]
assert out.is_complete()
assert sum(row.candidate["cost"] for row in out.ranked) <= 300
assert {row.id for row in out.ranked} == {"setup", "repair"}
# Tokens combined with a group cap have no reported approximation factor.
assert out.selection["guarantee"] is None
context = "\n\n".join(row.candidate["text"] for row in out.ranked)
print(context)
```

The Rust counterpart in [examples/rag_selection.rs](examples/rag_selection.rs) combines normalized logits, source caps, coverage, and a token budget. Its logits are also supplied data, not a bundled cross-encoder.

### Multiple retrieval sources

Merge retrieval outputs by an application-owned canonical ID before running the engine. Preserve one score axis per source, mark absent scores as missing, and use RRF when magnitudes are incomparable. Convert lower-is-better ranks or distances first. Register each source as a cheap axis: the default `PerAxis` admission keeps each source's best candidates, so a document only one retriever found can still reach the pool. Use `rrf_weighted` when sources deserve different trust and `rrf_per_axis` when they need different `k`. When raw magnitudes carry signal, a weighted sum with `normalize_in_pool` on each source is the value-based alternative.

The engine does not merge duplicate IDs, and a duplicate in the pool is an error.

### Cached or unavailable model scores

A scorer adapter can read cached values and return `None` when unavailable. Choose `Skip`, `Impute`, or `Reject` according to application semantics. Include content version, query, model version, and preprocessing settings in cache keys; the core has no knowledge of them.

### Audit storage

For full per-candidate records, use `Keep` and export after the run. For large inputs, use `Count` or `Sample` and store aggregate counts with selected evidence. The core has no streaming audit sink callback. If full audit retention and bounded process memory are both required, design external storage or input partitioning with its effect on global selection made explicit.

## 13. Extension points

Implement existing traits in an adapter crate or application module. The core need not depend on your model runtime, service client, or domain types.

| Extension | Methods | Contract |
| --- | --- | --- |
| Candidate | `Candidate::id` | Stable, unique identity |
| Scorer | `id`, `scale`, `cost`, `score`; optionally `score_batch` | Stable metadata; deterministic positional scores |
| Candidate filter | `UnaryConstraint::id`, `allows` | Pure predicate on one candidate |
| Set constraint | `SetConstraint::id`, `admits`, `is_matroid` | Pure feasibility test; claim a matroid only when justified |
| Set objective | `SetObjective::marginal_gain`, `is_submodular` | Consistent increments, independent of selected-slice ordering |

This complete Rust example wraps a batch scorer without losing its batch implementation, then adds a lower-bound requirement:

```rust
use rust_multi_ranking_engine::{
    Budget, Candidate, CandidateId, Engine, Fusion, Normalizer, Requirement,
    ScoreScale, Scorer, ScorerCost, ScorerExt, ScorerId,
};

struct Item { id: u64, cheap: f32, logit: f32, required: bool }
impl Candidate for Item {
    fn id(&self) -> CandidateId { CandidateId::Num(self.id) }
}

struct Cheap;
impl Scorer<Item> for Cheap {
    fn id(&self) -> ScorerId { "cheap".into() }
    fn scale(&self) -> ScoreScale { ScoreScale::Unit }
    fn cost(&self) -> ScorerCost { ScorerCost::Cheap }
    fn score(&self, c: &Item) -> Option<f32> { Some(c.cheap) }
}

struct BatchLogits;
impl Scorer<Item> for BatchLogits {
    fn id(&self) -> ScorerId { "logit".into() }
    fn scale(&self) -> ScoreScale { ScoreScale::Unbounded }
    fn cost(&self) -> ScorerCost { ScorerCost::Expensive }
    fn score(&self, c: &Item) -> Option<f32> { Some(c.logit) }
    fn score_batch(&self, candidates: &[&Item]) -> Vec<Option<f32>> {
        // Replace with batch inference, preserving length and order.
        candidates.iter().map(|c| Some(c.logit)).collect()
    }
}

fn main() -> rust_multi_ranking_engine::Result<()> {
    let out = Engine::new()
        .scorer(Cheap)
        .scorer(BatchLogits.normalized(Normalizer::Sigmoid))
        .fuse(Fusion::weighted_sum())
        .require(Requirement::at_least("required_kind", 1, |c: &Item| c.required))
        .budget(Budget::TopK(1))
        .run([
            Item { id: 1, cheap: 0.9, logit: 3.0, required: false },
            Item { id: 2, cheap: 0.5, logit: 0.0, required: true },
        ])?;
    assert_eq!(out.ranked[0].candidate.id, 2);
    assert!(!out.selection.exact);
    assert_eq!(out.selection.guarantee, None);
    assert!(out.is_complete());
    Ok(())
}
```

Return `false` for a mathematical declaration unless the property is established. The engine can still run and will withhold the corresponding claim. `admits` must describe feasibility of adding the candidate to the current set; hidden mutable state can invalidate selection and repair checks.

## 14. Build and test

Run from the repository root:

```shell
cargo fmt --all -- --check
cargo test
cargo test --features parallel,serde
cargo doc --no-deps
cargo run --example rag_selection
cargo run --release --example throughput
```

Rust tests use no separate testing dependency. They include deterministic generated cases, exhaustive comparisons on small instances, configuration checks, audit invariants, and result-contract regressions.

| Test file | Coverage |
| --- | --- |
| [tests/configuration.rs](tests/configuration.rs) | Invalid configuration, admission, and expensive batching |
| [tests/invariants.rs](tests/invariants.rs) | Determinism, accounting, constraints, and fusion evidence |
| [tests/optimality.rs](tests/optimality.rs) | Small-instance comparisons and selection guarantees |
| [tests/budget_policy.rs](tests/budget_policy.rs) | Adaptive fitting and fallback behavior |
| [tests/scholar_fusion.rs](tests/scholar_fusion.rs) | Multiple-source fusion |
| [tests/result_contracts.rs](tests/result_contracts.rs) | Requirements, generic-cost metadata, normalized batches, and per-chunk length checks |
| [tests/upgrade_020.rs](tests/upgrade_020.rs) | 0.2 behavior: weighted and tied RRF, per-axis admission, reserved seats, Greedy+Max, certified bounds against brute force, quotas, validation, typed JSON identifiers, batched scoring, per-axis RRF `k`, pool normalization, one-guess knapsack against brute force, scorer upper bounds, facility location, and the diversity gate |
| [tests/test_python_binding.py](tests/test_python_binding.py) | Python inputs, callbacks, errors, results, and binding behavior |

For Python, build the supported configuration in an activated virtual environment, then run the binding suite:

```shell
python -m pip install pytest "maturin>=1.5,<2.0"
maturin develop --release
python -m pytest tests/test_python_binding.py
```

Test Rust parallel behavior separately from the standard Python build. `--all-features` combines Python and Rayon and is not a substitute for those configurations. Unit tests do not establish model accuracy, production throughput, or minimum-toolchain compatibility.

## 15. Performance, limits, and troubleshooting

### Cost model

Stage-one admission compares each candidate's key with the current cut line and stores only candidates that clear it. A full buffer of `2M` entries is trimmed to `M` with `select_nth_unstable_by`, which is linear on average, so admission costs amortized constant time per stored candidate instead of the `O(log M)` of a heap (the structure used by Tantivy's top-N collector). Add unary predicates and cheap scoring. This is not the complexity of the entire run.

`OutOfPool` rejections caused by trimming are recorded when the trim happens, best key first, not when the candidate arrived. Which candidates are rejected does not change. With `Rejections::Count` that ordering work is skipped.

Expensive scoring processes at most the pool per axis. Cardinality greedy selection scans the pool repeatedly, roughly `O(KM)` before callback costs. Token selection can perform roughly `O(M²)` scanning. Set constraints may scan the selected set, and built-in coverage rebuilds covered-key sets during gain evaluation. Requirement repair adds its own search cost.

Pool score storage grows with `M` times the number of axes, plus payloads, selection state, and rejection details. `Keep` can add `O(N)` retained payloads. `Count` and bounded `Sample` bound rejection retention, but cannot remove memory already allocated by a caller passing a materialized list. Python conversion adds overhead too.

[examples/throughput.rs](examples/throughput.rs) is a reproducible synthetic workload. Its expensive scorer simulates work; it does not measure neural inference. Record the command, processor, compiler, profile, features, input size, pool capacity, scorer workload, and retention policy when reporting timings. Historical figures without those conditions are not portable performance promises.

### Known limits

- Admission can discard candidates needed for the best constrained set; reserved seats protect lower bounds only, and there is no automatic full-input retry. Use `AdmissionPolicy::All` when the input is small enough.
- Predicate repair can fail even when a feasible set exists (`RequirementRepairFailed`). A single quota avoids repair.
- Scorer outputs and mathematical declarations are not validated; the engine only observes violations it encounters during selection.
- Duplicate IDs are detected only among pool members.
- Buffer trimming relies on the standard library's selection routine. Its worst-case running time on the declared minimum toolchain (1.71) was not verified.
- Pool-normalized scores are relative to one run's pool and are not comparable across runs.
- Fusion evidence does not record the full objective or repair trajectory.
- Token diagnostics have the limitations described in [Results and audit evidence](#10-results-and-audit-evidence).
- Python exposes built-in constraints and coverage, not arbitrary Python implementations of Rust constraint and objective traits. `FacilityLocation`, `DiversityGate`, and scorer upper bounds are Rust-only.
- A scorer's upper bound is trusted. A bound below the real score removes candidates without any signal.
- `knapsack_one_guess` is quadratic in the pool size and can take seconds to minutes on pools in the hundreds.
- `DiversityGate` needs the number of evidence pieces a query requires, which the caller must supply.
- The library is alpha. Durable output schemas and cross-version compatibility remain application integration responsibilities.

### Troubleshooting

| Symptom | Check |
| --- | --- |
| `IncompatibleScale` | Use RRF or normalize each non-unit scorer |
| Rank 1 appears worse than rank 10 | Convert lower-is-better upstream values before scoring |
| Fewer than K results | Inspect filters, missing scores, threshold and set constraints, then pool capacity |
| A requirement fails despite matching input items | `InfeasibleRequirement` is a proof within the pool; for `RequirementRepairFailed`, inspect conflicts and upper bounds, or express the bound as a quota |
| Memory grows with input size | Change rejection retention and avoid materializing input upstream |
| Expensive scores attach to the wrong items | Verify batch order as well as length |
| `exact` is true but the full-input optimum differs | Metadata applies only to the eligible pool |
| No guarantee after adding a cost constraint | Generic `CostBudget` and token-plus-matroid combinations have no reported factor |
| Results change with parallel scoring | Check callback state, batch-dependent normalization, unique IDs, and scorer order |
| Python source installation fails | Check Rust version, native linker, Python environment, and dependency access |

## 16. Repository layout

| Path | Responsibility |
| --- | --- |
| [Cargo.toml](Cargo.toml) | Package, dependencies, and features |
| [pyproject.toml](pyproject.toml) | Python metadata and Maturin build configuration |
| [src/lib.rs](src/lib.rs) | Public modules, exports, and crate examples |
| [src/candidate.rs](src/candidate.rs) | Candidate trait and identifiers |
| [src/score.rs](src/score.rs) | Scorers, normalization, and score sets |
| [src/fuse.rs](src/fuse.rs) | Fusion policies and evidence types |
| [src/constraint.rs](src/constraint.rs) | Constraints and requirements |
| [src/objective.rs](src/objective.rs) | Objectives and coverage |
| [src/budget.rs](src/budget.rs) | Budgets, Zipf fitting, and fallback traces |
| [src/select.rs](src/select.rs) | Internal selection, repair, and guarantee dispatch |
| [src/engine.rs](src/engine.rs) | Validation and execution pipeline |
| [src/evidence.rs](src/evidence.rs) | Outcomes, accounting, diagnostics, and JSON |
| [src/error.rs](src/error.rs) | Typed errors |
| [src/python.rs](src/python.rs) | Python adapters and results |
| [examples/rag_selection.rs](examples/rag_selection.rs) | Constrained document selection |
| [examples/throughput.rs](examples/throughput.rs) | Synthetic throughput workload |
| [tests](tests) | Integration and Python tests |

## 17. License

Licensed under [Apache-2.0](LICENSE). See [Cargo.toml](Cargo.toml) for package metadata and the [repository](https://github.com/arabangoo/rust_multi_ranking_engine) for source.
