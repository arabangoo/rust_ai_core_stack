# Changelog

## 0.2.0 (2026-12-12)

This release changes selection results and the audit format. Read "Breaking changes" before upgrading.

### Breaking changes

| Area | 0.1 | 0.2 | What to do |
| --- | --- | --- | --- |
| RRF ties | Equal values split by identifier; the smaller identifier got the better rank | Equal values share their rank interval and receive the mean contribution, recorded as `FusionInput::TiedRank { first, last }` | Expect different scores and order when an axis has ties. Without ties the value is unchanged bit for bit |
| RRF default admission | First registered cheap scorer | `AdmissionPolicy::PerAxis`: one heap of `ceil(M / A)` seats per cheap axis | Call `.admission_policy(AdmissionPolicy::FirstCheap)` to keep the old pool |
| `Fusion::Rrf` | `Rrf { k }` | `Rrf { k, weights, axis_k }` | Construct with `Fusion::rrf()`, `Fusion::rrf_with_k(k)`, `Fusion::rrf_weighted(k, weights)`, or `Fusion::rrf_per_axis(k, weights, axis_k)` |
| `FusionTerm` | 4 fields | `k: Option<f32>` added | Update struct literals and exhaustive patterns |
| Order of rejection details | Every rejection in arrival order | Filter and missing-score rejections in arrival order; `OutOfPool` rejections caused by trimming are recorded at the trim, best key first | Do not rely on the position of `OutOfPool` rows or on which rows a first-N sample holds. Counts and the rejected set are unchanged |
| Stage-one memory | At most the pool capacity | At most twice the pool capacity plus one batch of 64 | Halve the multiplier if the old bound was a hard limit |
| Submodular knapsack factor | `(1 - 1/e) / 2`, about 0.316 | `1/2`, from Greedy+Max | Update stored expectations of `GUARANTEE_KNAPSACK_SUBMODULAR` |
| Requirement errors | `InfeasibleRequirement` for every failure | `InfeasibleRequirement` only for proven impossibility; `RequirementRepairFailed` when the replacement search fails | Match both variants |
| `Selection` | 5 fields, `cut_margin: Option<f32>` | More fields, `cut_margin: CutMargin`, `#[non_exhaustive]` | Use `cut_margin.value()`; construct nothing by struct literal |
| `RunTrace` | No policy fields | `admission_policy`, `reserve_admitted`, `bound_skipped` added | Update exhaustive struct patterns |
| `Outcome` | Exhaustive | `#[non_exhaustive]` | Use field access |
| Audit JSON | Bare string identifiers; no version | `schema_version: 2` first; identifiers as `{"type": "num" or "text", "value": ...}`; `tied_rank` inputs | Update parsers. Numeric `7` and text `"7"` no longer collapse |
| Validation | Several settings passed silently | Errors for nonfinite or negative RRF `k`, unknown, duplicate, negative, nonfinite, or all-zero weights (RRF and weighted sum), `NaN` threshold, `min_fit` outside `[0, 1]`, nonfinite imputation, `fallback_k = 0`, `StreamingFusion` under RRF, duplicate constraint identifiers within a kind | Fix the configuration the error names |
| Duplicate identifiers | Not detected | `DuplicateCandidate` when two pool members share an identifier | Deduplicate upstream |
| Python candidate `id` | `True` read as `1` | `bool` is rejected | Use an integer or string |
| Python `selection["cut_margin"]` | Number or `None` | Still a number or `None`; the state moved to `cut_margin_state` | No change unless you relied on why it was `None` |

### Added

- `GroupQuota` and `Engine::quota`: per-group minimums over disjoint groups. With one quota and no other lower bound under a count budget, selection only accepts candidates after which every minimum can still be met, so no replacement happens and a modular objective stays exact (El Halabi et al., NeurIPS 2020, Lemma 4.1).
- Reserved seats in stage one: every predicate requirement and quota group keeps its best matching candidates up to its minimum in each admission heap, counted in `RunTrace::reserve_admitted`.
- `AdmissionPolicy` with `PerAxis`, `Scorer`, `FirstCheap`, `StreamingFusion`, and `All`, and `Engine::admission_policy`.
- Weighted RRF: `w / (k + rank)` per axis.
- Per-axis RRF `k`: `Fusion::rrf_per_axis`, `Fusion::k_of`, and `FusionTerm::k` (Bruch, Gai, and Ingber, ACM TOIS 2023, on the sensitivity of RRF to its parameters).
- Pool normalization: `Engine::normalize_in_pool` with `PoolNorm::{MinMax, FloorMax, ZScore, ThreeSigma}` and `FusionInput::Normalized`. An unbounded axis can join weighted and maximum fusion once normalized this way.
- `Error::UnknownScorer` for a per-axis setting that names an unregistered axis.
- `Engine::knapsack_one_guess`: 1-Guess Greedy+ for `Budget::Tokens` (Feldman, Nutov, and Shoham, arXiv:2007.04937, Theorem 2), `GUARANTEE_KNAPSACK_ONE_GUESS` (about 0.6174), `GuaranteeBasis::KnapsackOneGuess`, and `KnapsackBranch::OneGuess`. Off by default. Cost is quadratic in the pool size: measured 0.76 s against 11 ms at pool 120 and 31 s against 83 ms at pool 480 with the coverage objective.
- `Scorer::upper_bound` and `Scorer::has_upper_bound`: stage one drops a candidate without scoring it when the bound cannot reach the cut line, counted in `RunTrace::bound_skipped`. With a scorer costing about 450 ns per call and a tight bound, 1,000,000 candidates went from 510 ms to 92 ms (1,000,000 calls to 20,605). Results are unchanged as long as the bound is valid; the engine cannot check that.
- `FacilityLocation`: a demand-weighted facility-location objective, monotone submodular (Zhang, Jia, and Zhu, arXiv:2606.29328, Lemma 1 and Proposition 2).
- `DiversityGate`, `Engine::diversity_gate`, and `Selection::diversity`: use the objective only when the Vendi score of the top results is below the evidence the query needs (Brouillette et al., arXiv:2610.09412; Friedman and Dieng, arXiv:2210.02410). The caller supplies the evidence count.
- Greedy+Max for `Budget::Tokens` (Avdiukhin, Yaroslavtsev, and Zhou, AISTATS 2020, Theorem 1.1) and `Selection::branch` naming the winning branch.
- `Selection::basis`, `scope`, `assumptions`, and `certified_ratio`. The certified ratio is a per-run lower bound on `f(S) / optimum` within the pool, computed from greedy checkpoints.
- `SetObjective::assumptions_hold`, with a default of `true`. `Coverage` reports `false` after seeing a negative or nonfinite weight and keeps using the weight as given.
- `Selection::to_json` and `AUDIT_SCHEMA_VERSION`.
- Python: `fuse("rrf", weights=...)`, `quota(key, minimums)`, `admission_policy(name)`, new `selection` and `trace` keys, `rank_last` on tied fusion terms, `fuse("rrf", axis_k=...)`, `normalize_in_pool(axis, method, floor=None)`, `k` on fusion terms, `knapsack_one_guess(on=True)`, and `trace["bound_skipped"]`.

### Changed

- The stage-two pool is assembled in identifier order, so arrival order cannot change the result even when stage one cuts.
- Selected rows are matched back to the pool in constant time instead of a linear search per row.
- Stage one rejects a candidate that no heap and no reserved seat would take before storing it.
- Stage one reads candidates in batches of 64 and scores a batch one axis at a time. The clock is read once per axis per batch instead of twice per call, scores go to a shared table and only pool entrants get their own vector, and `Candidate::id` is called only for pool entrants and for keys that tie the cut line. Results and call counts are unchanged. A scorer must not rely on the order in which candidates and axes are interleaved.
- Stage-one admission uses a `2M` buffer trimmed with `select_nth_unstable_by` instead of a binary heap (the structure of Tantivy's top-N collector, analyzed in the Quickwit top-K article of 2024). The retained set is identical. Scores of stored candidates live in one array indexed by slot, so a candidate that enters and is later trimmed allocates nothing.
- Performance (release build, default features, one Windows laptop, against 0.1.0): on `examples/throughput.rs`, median of 10 alternating runs, the full run went from 162.3 ms to 45.6 ms at 1,000,000 candidates (3.6 times faster), from 18.5 ms to 8.1 ms at 100,000, and from 3.4 ms to 3.1 ms at 10,000. Best of 7 runs with one cheap axis and pool 960, after the buffer change: 4,000,000 shuffled candidates from about 505 ms to about 130 ms; 1,000,000 candidates in ascending score order, where every candidate enters the pool, from about 172 ms to about 66 ms; the same with pool 9,600 from about 190 ms to about 72 ms. Not measured: other machines, text identifiers, the Python binding.

### Unchanged on purpose

- `require` and Python `require_at_least` keep their replacement semantics. Use quotas for the exact path.
- PyO3 stays at 0.29.

## 0.1.0 (2026-09-06)

First release.
