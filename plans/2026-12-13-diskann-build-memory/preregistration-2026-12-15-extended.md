# Extended end-to-end A/B pre-registration (2026-12-15)

This note is committed before any corpus build or any new measurement for this
follow-up campaign (both Part A profiling and Part B extended wall-clock A/B).

## Code under test

- **Baseline (`A`):** `8222bc61bb49386c7c158c4872f024523bd15142`, built freshly in
  release from a clean detached worktree at `8222bc6`.
- **HEAD (`B`):** `c51a7bf28c6c3c6bee9d5180602ecdc693801e66` (current
  `perf/query-hot-path-batching` HEAD; differs from `6838d41` only in files under
  `plans/2026-12-13-diskann-build-memory/`), built freshly in release from this
  branch worktree.
- Same host, same toolchain, same release profile and same build settings for both
  sides. Both extension artifact SHA-256 values are recorded in `results.md` when
  built; stale or cached extension artifacts are not used.

## Corpora and settings

Real corpora already present on this host (no synthetic data, no downloads):

- `/workspace/real-corpus-benchmark/data/sift-100k` (100,000 x 128)
- `/workspace/real-corpus-benchmark/data/sift-500k` (500,000 x 128)
- `/workspace/real-corpus-benchmark/data/fashion-60k` (60,000 x 784)

Base databases are created from these corpora with `benchmark.py create` using the
same settings as the previous campaign. The timed `benchmark.py e2e` pipeline uses
`max_records=256`, `max_bytes=64 MiB`, `memory_budget_bytes=2 GiB`, WAL,
`synchronous=OFF`, `cache_size=-8192`, `mmap_size=0`, `cache_bytes=67108864`,
metric `l2`, quantization `auto`, and times the complete pipeline from immediately
before `index_prepare` through return of `index_publish` (prepare, all snapshot
steps, claim, `vectorlite_index_build`, all import steps, all validate steps,
publish). `copy_db` remains outside the timed pipeline and is recorded separately.
Raw JSON for every pair is archived under a new scratch directory
`/workspace/scratch/e2e-extended-20261215/`.

## Interleaving and pair count

For each of the three shapes, run **six clean accepted interleaved pairs** in
alternating order:

1. A/B (baseline then HEAD)
2. B/A (HEAD then baseline)
3. A/B
4. B/A
5. A/B
6. B/A

Every side run is bracketed by the fixed calibration workload (`calib.c`, 64M x
uint64 initialization plus four strided passes) immediately before and immediately
after it. Every accepted and rejected pair is archived with its numbers and reason.
A pair may be rejected only for the pre-registered host-contamination evidence
below, never for its wall-time ratio. Additional alternating pairs are appended if
needed until six clean accepted pairs exist per shape.

## Unchanged acceptance rule (from results.md section 7.1)

The rule is unchanged from the previous campaign:

1. **Host-load band:** calibration wall ceiling **0.25 s** (derived from the
   previous 15-run calibration: wall min 0.184257 s, median 0.195488 s, max
   0.211471 s; CPU min 0.184244 s, max 0.211459 s). A pair is rejected if any of
   the four bracketing calibration runs (before/after each side) has wall seconds
   greater than 0.25 s.
2. **CPU agreement:** reject a pair if the two sides' total pipeline CPU-seconds
   differ by more than 10% of the baseline side:
   `abs(cpu_head - cpu_baseline) / cpu_baseline > 0.10`.
3. **Scheduling integrity:** reject a pair if either side has
   `wall_seconds > 1.15 * cpu_seconds` (more than 15% of wall time not explained by
   process CPU time).

The rule is not altered after seeing any data.

## Primary decision statistic

For each shape, compute the median of accepted baseline `wall_seconds` and the
median of accepted HEAD `wall_seconds`; the primary statistic is the ratio of these
per-side medians (`median_HEAD / median_baseline`). Against the pre-registered 2%
noise floor, a ratio above **1.02** is a confirmed regression; otherwise the result
is reported as no confirmed regression under the rule. Any positive median slowdown
within the noise floor is reported explicitly.

## Secondary descriptive statistics

Also reported for every shape, without changing the decision rule:

- median of the per-pair `HEAD / baseline` wall ratios;
- the full list of per-pair ratios and the per-pair raw numbers;
- per-stage HEAD/baseline ratios (medians of each timed stage across accepted pairs)
  and the per-stage median seconds.
- whether SIFT 500k is still a confirmed regression under the primary rule.

## Part A profiling pre-registration

Part A profiles the HEAD `vectorlite_index_build` stage at SIFT 500k in release to
attribute time across insert, prune, extract/BFS emission, in-place permutation,
quantize and handoff, and compares against the baseline extract/relabel/quantize
stages. The merely diagnostic profiling build (if any) is not used in Part B; the
Part B arms always use the clean release extension artifacts recorded in
`results.md`. If Linux `perf` is unavailable, an equivalent available profiler or
the driver-level stage timings already in `benchmark.py` are used, and the exact
tool and its limits are stated in the report. No product code is changed to add
instrumentation. Part A results are exploratory and do not change the Part B
acceptance or decision rule.
