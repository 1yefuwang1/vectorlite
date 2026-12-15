# DiskANN build memory reduction (Stage 1 + Stage 2)

Plan version: v4.1
Bundle: `plans/2026-12-13-diskann-build-memory/`
Date: 2026-12-13 (Asia/Shanghai)

Revision history:

- v1 - first draft. Round 1: three reviewers, all REVISE (12 consolidated blockers, B1-B12).
- v2 - round 1 addressed. Round 2: glm APPROVED; neon REVISE (4); sol REVISE (4).
- v3 - round 2 addressed (B13-B18). Round 3: neon APPROVED; glm APPROVED with corroborating
  notes; sol REVISE on four defects that glm also identified.
- v4 - round 3 addressed (B19-B22): the scratch model, the two-pass medoid contract, the CSR
  reserve precondition, and removal of the unimplementable T5b from scope. Round 4: all three
  reviewers APPROVED.
- v4.1 - editorial only: applies the reviewers' own non-blocking corrections (60k x 784 snapshot
  179.4 rather than 182.4 MiB; explicit `record_bytes` round-up and frozen-id note; atomic phase
  tag and handoff semantics in the T0 census). No task, criterion, decision or acceptance number
  changed.

## Original request (verbatim)

> /expert-panel  try to figure out if it's possible to optimize the memory consumption(aiming at 10x less) without slowing down the index building process

> /review-gated-planning show me the best you can do to optimize it

> Your plan shouldn't sacrifice graph quality

## Goal and success criteria

Minimize DiskANN index-construction peak memory at unchanged build wall-clock, unchanged graph
quality, and unchanged deferred-build invariants.

**Baseline definition.** The number to optimize is the build's own live heap: about 742-750 MiB
at SIFT 500k x 128 (3.0-3.1x raw), with the repository's profiling campaign measuring 781.3 MiB
`maxRSS` at that shape
([results.md](../2026-12-07-diskann-scale-filter-build-profiling/results.md)). It is not the
benchmark worker's 1,371 MiB - roughly 244 MiB of that is the harness's NumPy corpus and roughly
400-455 MiB is the SQLite page cache, both estimates until T0 reports real pager counters. It is
also not the 1,257 MiB admission sum, which adds buffers that never coexist, books a 64 MiB dense
medoid reader that is not allocated above 100,000 rows, and books 122 MiB for a visited structure
whose growth-inclusive worst case is about 18 MiB.

### Success criteria

1. With T5 delivered: SIFT 500k x 128 build live heap <= 440 MiB; admission estimate <= 480 MiB.
   Measured target ~412-426 MiB live.
2. SIFT 100k x 128 and Fashion 60k x 784 improve proportionally: hard ceiling 2.0x raw each,
   measured targets ~1.9x and ~1.24x.
3. Build wall-clock: no confirmed full-build regression. The 2% band is a pre-registered noise
   floor, not permission to regress; a repeatable slowdown of any size fails, and an in-band
   pair is rerun (D4).
4. Graph quality invariant holds exactly: byte-identical medoid, adjacency, offsets, source
   ordinals, slab bytes and `topology_digest`. No documented-deviation escape hatch.
5. Full suite green: CTest plus both Python suites through the root build script, plus
   `cargo fmt --all --check` and `cargo clippy --locked --workspace --all-targets -- -D warnings`.
6. The admission estimate stops being pathological: within ~15% above the **measured** peak, and
   never below it, so a caller can size `memory_budget_bytes` from it.

**Criteria 1 and 2 are conditional on T5.** T1-T4 keep two full-precision corpora alive and
cannot meet them; if T5 is abandoned, every final numerical target is suspended and the partial
outcome is escalated for approval (D6). Criterion 6 stays valid for the partial outcome.

### Non-goals

- A 10x reduction. Unreachable: the owned FP32 snapshot alone is 244 MiB (2x the 122 MiB target),
  the retained `OwnedTopology` is ~128 MiB, and the native adjacency is 95-126 MiB before vectors.
- Out-of-core, mmap or streamed vectors (random-access cost, and the no-SQLite-borrow invariant).
- Building on quantized codes (changes candidate selection, pruning and recall).
- Stage 3 graph compaction / 20-bit ids (high risk, no proven parity).
- **Replacing the stock neighbour store.** It needs separate scope authorization, a real
  `Send + Sync` design (`DataProvider: Send + Sync`, while `RefCell` is `!Sync`), and it is a
  graph-layer change that the graph-quality invariant excludes. The ~380 MiB figure therefore
  does not apply to this plan.
- Editing draft PR #73 or changing the harness's NumPy copy and page-cache settings.
- Changing the published generation format, the control protocol, or `workers` (stays 1).

## Graph quality invariant (non-negotiable)

For the same corpus, seed and settings the post-change build must produce byte-identical:
`medoid_ordinal`; ordered adjacency per node (`neighbors`); `offsets`; `source_ordinals`;
quantized slab bytes; `topology_digest`; and the same `validate()` outcome and reachability
statistics.

Construction inputs are frozen: `degree`, `build_list_size`, `alpha`, physical degree
`floor(degree x 1.3)`, `saturate_after_prune(true)`, occlusion cap 750, backedge handling,
single-worker insertion **in ascending sealed snapshot ordinal order** (ordinal assigned by the
`entry_id`-ordered capture scan, [jobs.rs:348-385]; read back by `ORDER BY m.ordinal`,
[jobs.rs:509]; consumed as `for id in 0..population`, [diskann_build.rs:1218-1226]), f32
full-precision distance with unchanged kernel dispatch and tie-breaking, and the deterministic
breadth-first relabel from the medoid.

**Public rowid is metadata, not insertion order.** Reordering by rowid changes the input digest,
the seeded medoid and the graph. Required fixtures: non-monotone public rowids; reinsert and
update; duplicate and equidistant vectors; a disconnected graph.

The reference breadth-first contract ([diskann_build.rs:876-963]) must be reproduced exactly:
FIFO from the medoid, neighbours in stored order, `index < live` guard, `seen` dedup, unreachable
live nodes appended in ascending original ordinal, frozen root (ordinal `population`) excluded
from `source_ordinals` and emitted as the final row.

Consequences: no lossy or reduced-precision construction, no approximation in search or pruning,
no change to degree, L, alpha or slack, no sharded build, no relaxed `validate()`. Recall is
evidence, not the requirement. Any saving that only exists at the cost of quality is out of
scope, and a task that cannot finish while preserving this is abandoned, not weakened.

## Scope

In scope: `vectorlite/src/diskann_build.rs`; new `vectorlite/src/diskann_build/owned_provider.rs`;
`vectorlite/src/diskann_build/memory_reader.rs` (retired by T2); `vectorlite/src/diskann_quant.rs`;
`vectorlite/src/diskann_control.rs` (statistics JSON only); `vectorlite/src/diskann_build/tests.rs`;
`Cargo.toml` and `Cargo.lock` for `rand`/`rand_distr` promoted to direct dependencies at the
already-locked 0.9.5 / 0.5.1, and for an off-by-default `memtrace` cargo feature used only by the
benchmark harness.

Out of scope: query path, DiskANN pin or version, SQLite schema and shadow tables, bindings, the
stock neighbour store, and the materializer's allocation strategy (`diskann_deferred/jobs.rs`
stays untouched; D7).

## Initial baseline (captured 2026-12-13, before any write)

| Item | Value |
|---|---|
| Branch | `perf/query-hot-path-batching` |
| HEAD | `8222bc61bb49386c7c158c4872f024523bd15142` |
| Tracked status | clean; no staged or unstaged changes |
| Untracked | `.cache-tmp/` (pre-existing user scratch, 26 paths, Nov dates) |
| Plan bundle | `plans/2026-12-13-diskann-build-memory/` (plan file only) |
| Toolchain | stable, components rustfmt + clippy |

Existing changes belong to the user. A scratch directory created during analysis under
`.cache-tmp/` was removed before this baseline.

## Per-phase memory model (model until T0 reports measured values)

500k x 128, R=32 (physical 41), L=100, SQ8; raw = 244.1 MiB. Numbers are modeled, not measured.

| Phase | Live components | Modeled MiB |
|---|---|---|
| Materialize | owned snapshot | 244.1 |
| Medoid (post-T2, 500k) | snapshot | 244.1 |
| Medoid (today, 500k) | snapshot only - sparse sampling allocates no reader | 244.1 |
| Medoid (today, 100k x 128) | snapshot 48.8 + 64 MiB dense reader | ~112.8 |
| Medoid (today, 60k x 784) | snapshot 179.4 + 64 MiB dense reader | ~243.4 |
| Insert / prune | snapshot + provider store + native graph + scratch | 584.9 |
| Extract (today and until T5) | above + first CSR 64.8 + metadata 7.6 | 657.3 |
| Encode (today) | snapshot + BFS copy + shadowed CSR + CSR + flat codes + slabs + metadata | ~749.6 |
| Encode (after T3, before T4) | snapshot + CSR + flat codes + slabs + metadata | ~438 |
| Encode (after T4) | snapshot + CSR + slabs + metadata | ~377 |
| Extract (after T5, stock store) | snapshot + neighbour rows/locks + CSR + metadata | ~412-426 |

Consequences: today the encode row (~749.6 MiB) can be the peak, because the BFS copy and the
flat code buffer coexist with the shadowed CSRs; Extract (~657 MiB) becomes the anticipated peak
only after T3 and T4 remove those. T3 and T4 lower encode but not Extract; only T5 lowers the
peak. The model is not an acceptance rule.

## Blocker responses

Round 1 (v1 -> v2): B1 accessor concreteness, B2 alignment, B3 `rand` dependency, B4 T0 field and
platform, B5 phase math, B6 PQ batching, B7 ordinal versus rowid, B8 speed gate, B9 criterion 1
conditional, B10 T1 formula, B11 corpus gate, B12 wording. Accepted and carried forward.

Round 2 (v2 -> v3): B13 stock neighbour store retained and in-place CSR claim dropped; B14 single
flow with the CSR emitted in native ids; B15 two-structure scratch model; B16 allocator-level
census; B17 medoid numeric contract and test retirement; B18 both numerical criteria conditional.

Round 3 (v3 -> v4):

| ID | Blocker | Resolution |
|---|---|---|
| B19 | The scratch model claimed one sizing input for two structures that use different ones, and the quoted small-N figures did not evaluate | Two separate capacities specified (physical degree for the pooled set, pruned degree for the per-insert record, effective `L + frozen` for both), with the growth factor applied and the evaluated constants recorded |
| B20 | T2 described a single sampled scan and a mean norm that the pinned path does not compute | Restated as two passes: Bernoulli sample then **f32 centroid of the sample only, no mean norm**, then `SquaredL2` against **every** original row in ordinal order; a >50k fixture whose true nearest row is deliberately unsampled is required |
| B21 | T3 required an exact CSR reserve from `stats.edge_count`, which is only known after the traversal | Precondition removed: keep the checked `(N + 1) x R` reserve, fill the sole CSR, and record the actual lengths afterwards |
| B22 | Optional T5b is unimplementable as written (`RefCell` is `!Sync` against `DataProvider: Send + Sync`) and is a graph-layer change | T5b removed from scope entirely; the ~380 MiB figure no longer applies and the target is ~412-426 MiB |

## Task breakdown

Seven required tasks. Every task is judged against the graph quality invariant before its memory
number counts.

### T0 - Measurement: phase-tagged allocation accounting

**Outcome.** A build-time census that sees allocations inside the pinned crates, not only
vectorlite's own buffers.

- **Primary.** An off-by-default `memtrace` cargo feature installing a counting global allocator
  that maintains live requested bytes and a high-water mark, overriding `alloc`, `dealloc` and
  `realloc` with lock-free atomic operations, with a phase tag set by the build at materialize,
  medoid, insert, prune, extract, relabel, quantize and handoff. It sees pinned DiskANN,
  hashbrown, the quantizer, the flat code buffer and the slabs. Release artifacts are
  byte-identical with the feature off.
- **Attribution.** The census runs in a dedicated single-operation process, so no unrelated work
  is counted. The phase tag is **atomic and global**, because the build allocates on the callback
  thread, the `BuildGuard` worker thread and the coordinator thread alike. Total live requested
  bytes carry across phase boundaries and across that handoff; only the phase high-water is reset
  to the current live value. Tests cover a buffer spanning a handoff, a zero-sized allocation, a
  successful `realloc`, and a failed `realloc`. The metric is requested bytes, explicitly not
  allocator-internal physical residency.
- **Fallback.** The crate is `crate-type = ["cdylib"]`; if a counting global allocator in the
  SQLite extension is rejected in review, add `rlib` to the bench build's crate types and drive
  the identical counter from a standalone binary. If that still cannot measure every required
  component, **stop the acceptance run** rather than substituting a model.
- **Diagnostics, never used to certify the heap.** Process `RSS`/`HWM` (Linux
  `/proc/self/status`; macOS `getrusage` `ru_maxrss` and `task_info` `phys_footprint`), and SQLite
  file geometry and pager configuration (`page_count`, `page_size`, WAL frames, `cache_size`).
  File geometry is reported as geometry, not as pager residency.

The trace is exported in the build statistics JSON under a new `memory_trace` key when enabled
and absent otherwise; the callback-to-worker handoff is inside the tagged region.

**Files.** `vectorlite/src/diskann_build.rs`, `vectorlite/src/diskann_quant.rs`,
`vectorlite/src/diskann_control.rs` (statistics JSON only), `vectorlite/src/diskann_build/tests.rs`,
`Cargo.toml` (feature, and crate types in the bench configuration only), plus the bundle driver.

**Verification.** Run all three shapes with the feature on and off; capture a CPU profile only if
the probe shows up in it.

**Acceptance.** Trace present when enabled and absent when disabled; per-phase measured peaks
reported; every component that is not instrumented is labelled model-only and excluded from
certifying the estimate; the untouched baseline encode peak and the post-T3/T4 pre-T5 Extract
peak are reported as separate measurements; no acceptance rule depends on a modeled phase
ordering or a guessed magnitude.

**Depends on.** Nothing.

### T1 - Phase-aware admission with a two-structure scratch model

**Outcome.** Replace the additive sum with a max over phases and correct the charges:

- `visited`, charged as two structures with **different** sizing inputs, per the pinned
  construction ([index.rs:153-164] and [index.rs:212-218]):
  - pooled `HashSet<u32>`: `hash_entries = max(ceil(1.1 x 41 x 1.3 x (L + frozen_pts)), nodes)`
    buckets at 5 bytes each after `next_pow2(ceil(entries x 8 / 7))`,
  - per-insert `Vec<Neighbor<u32, f32>>` at 8 bytes per entry (`Neighbor` is exactly 8 bytes):
    `record_entries = max(ceil(1.1 x 32 x 1.3 x (L + frozen_pts)), nodes)` and
    `record_bytes = 8 x next_pow2(record_entries)` (the round-up is what reproduces the constants
    below),
  - charge `2 x (hash_bytes + record_bytes)`. The factor of two is a **deliberate joint bound**
    for hashbrown's and `Vec`'s allocate-new-before-free-old growth, so the charge is conservative
    rather than exact. `nodes = N + 1` already counts the frozen id, so no separate frozen-root
    entry is added. The pinned pooled set is actually hinted with `L` rather than `L + frozen_pts`,
    which only makes this charge more conservative; it changes no quoted constant.
  - **Evaluated:** `N in {100, 3000}` at `L = 100` -> 212,992 B (208 KiB), the same at both shapes
    because the `L`-derived initial capacity dominates; `N = 100, L = 1000` -> ~2.25 MiB;
    `N = 500,000, L = 100` -> 18,874,368 B (18.0 MiB) growth-inclusive and 9.0 MiB without the
    growth factor. The single 122 MiB charge is 6.7x the growth-inclusive bound.
- dense medoid reader: charged only when `N <= 2 x MAX_MEDOID_SAMPLE_SIZE`, only in the medoid
  phase, and removed outright once T2 lands.
- `retained_upper_bytes` and `encode_workspace_bytes`: charged only in their phases; the retained
  pool is carried into extraction.
- `provider_graph_bytes`: charge `size_of::<RwLock<()>>()` per row (a real allocation) and drop
  the synthetic `+64 B` padding, which is not. Padding survives only inside the fixed allowance
  and is never added back as `64 B x N`, which would push 100k back above the 2.0x ceiling.
- `MemoryAdmission` documents its fields as phase members, not summands; the test asserting
  `peak == sum(fields)` is updated.

**Files.** `vectorlite/src/diskann_build.rs`, `vectorlite/src/diskann_build/tests.rs`.

**Verification.** Boundary tests at `N = 1`, `N = 100`, `N = 3000`, a legal high-L small-N case
(`N = 100, L = 1000`), and the three benchmark shapes; both admission directions tested.

**Acceptance, staged by commit point.** At T1 alone the estimate must still admit today's
coexistence (~750 MiB plus allowances) because T3-T5 have not landed; after T3 and T4, ~650-700
MiB; after T5, <= 480 MiB. Always within 15% above the measured peak and never below it.

**Depends on.** T0.

### T2 - Sampled medoid without the dense reader (required)

**Outcome.** Compute the sampled medoid directly over the owned snapshot slice, reproducing both
of the pinned passes:

- **Pass 1, sample and centroid.** A deterministic Bernoulli sample at rate `min(1, 50000 / N)`
  drawn from the seeded `StdRng` (public `create_rnd_from_optional_seed`). The centroid is the
  **f32** arithmetic mean of the **sampled rows only** - f32 accumulation then division. The
  pinned helper computes **no mean norm**, and neither does this task; adding one would change
  the result.
- **Pass 2, full scan.** `SquaredL2::evaluate` between that centroid and **every original row in
  ordinal order**, with an `f32::MAX` sentinel and strict `<` so the first minimum wins exact
  ties; a no-winner outcome is an error; cancellation is checked per row.

`rand` and `rand_distr` are promoted to direct dependencies at the already-locked 0.9.5 / 0.5.1.
`MemoryStorage` is retired from the build, and `memory_reader.rs` with its reader tests is retired
in favour of direct-slice tests.

**Statistics.** The `medoid_*` keys keep their names so the control JSON shape does not change,
with truthful values: `medoid_full_scan_vectors` = population (pass 2 really does scan all rows),
`medoid_read_bytes` = logical bytes of rows read across **both** passes, `medoid_readers_closed`
= 0. The existing `medoid_readers_closed == 3` assertions exist only in
`vectorlite/src/diskann_build/tests.rs`; no Python test asserts them, so none is edited.
`same_bits` remains root-integrity evidence and is explicitly not evidence of a full scan.

**Files.** `vectorlite/src/diskann_build.rs`, `vectorlite/src/diskann_build/memory_reader.rs`,
`vectorlite/src/diskann_build/tests.rs`, `Cargo.toml`, `Cargo.lock`.

**Verification.** Medoid ordinal identical on every fixture and all three shapes, plus:

- the six-row 1-D discriminator `[16777216, 1, 1, 1, -16777216, 0]`, where an f32 centroid is
  `0.0` and would select a different row than an f64 centroid of `0.5`; and
- a **> 50,000 row corpus whose true nearest row is deliberately unsampled** - one unsampled row
  set to the computed centroid and every sampled row at nonzero distance - so that a
  sample-only implementation returns the wrong ordinal.

Also: RNG parity, exact-tie parity, no-winner error, mid-scan cancellation, and an exact
`N`-row scan count in pass 2.

**Acceptance.** Medoid bit-identical; no dense reader on any shape; no `MemoryStorage` in the
build path; every updated test green.

**Escalation.** If exact reproduction proves impossible, stop and escalate with the measured
medoid-phase cost; do not silently relax a criterion or keep both paths.

**Depends on.** T0.

### T3 - Single-CSR emission and in-place permutation

**Outcome.** One flow, in this order, with no pre-relabel CSR ever allocated:

1. While the native index is live, run the reference BFS from the medoid over the provider's
   neighbour lists and emit `offsets`/`neighbors` **in native ids**, in the reference order
   (FIFO, stored neighbour order, `index < live` guard, unreachable live nodes ascending, frozen
   root as the final row). **Reserve from the existing checked `(N + 1) x R` upper bound** -
   `stats.edge_count` is only known after the traversal, and a counting pass would double the
   native reads for no memory benefit, so it is out of scope. Record the actual lengths after the
   traversal, exactly as today.
2. Drop the native index and the candidate pool.
3. Cycle-permute the snapshot in place into that BFS order using a bitset (about 0.06 MiB) and
   one row of scratch; the buffer content is byte-identical to today's gather.
4. Encode from the permuted buffer with the **existing** encoder (T4 removes the flat buffer
   later).
5. Drop the snapshot.
6. Remap neighbour ids in place from `old_to_new` in a single pass over the CSR - no second CSR.

`validate_neighbors` and the self-edge validation are preserved unchanged.

**Deleted.** The shadowed pre-relabel CSR, `bfs_relabel`'s second allocation, and v1's no-op
provider-release step.

**Files.** `vectorlite/src/diskann_build.rs`.

**Verification.** Byte-compare CSR and slabs against a reference build; bijection property test;
BFS-order parity tests covering unreachable nodes, the frozen root row, duplicate and equidistant
vectors, and a disconnected graph.

**Acceptance.** Digest and slabs byte-identical; no phase holds two CSRs; encode falls to about
438 MiB after T3 (377 after T4) and the measured peak stays at Extract until T5.

**Depends on.** T1 (honest accounting), T2 (unique ownership for the in-place permutation).

### T4 - Slab-direct encoding with a bounded PQ policy

**Outcome.** SQ8 and SQ4 write each row straight into its final slab, deleting the flat `codes`
buffer and the `pack_code_slabs` copy. PQ cannot do that unchanged because the pinned compressor
emits one contiguous matrix per batch of at most 256 rows while slabs are separate vectors; either
keep that bounded batch as scratch and scatter, or split batches at slab boundaries. Document the
choice; workspace stays bounded by `batch_rows x stride` and is charged in T1.

**Files.** `vectorlite/src/diskann_quant.rs`.

**Verification.** Byte-identical artifact for SQ8, SQ4 and PQ; a batch spanning a slab boundary and
a partially filled final slab.

**Acceptance.** About -61 MiB on the scalar paths; PQ scratch bounded and admitted; slabs
byte-identical; encode reaches about 377 MiB at 500k, with the peak still at Extract until T5.

**Depends on.** T3.

### T5 - Owned zero-copy vector store (stock neighbour store retained)

**Outcome.** A build-only provider that owns the checked snapshot and serves rows by direct
slice, with local `SearchAccessor`, `PruneAccessor` and `workingset::View<u32>` implementing the
public glue traits and replicating `FullAccessor` exactly: `starting_points`,
`start_point_distances`, `expand_beam` including the `id_buffer.retain(...)` order, prefetch
lookahead 8, the same f32 distance constructors, and the same predicate evaluation order.

The neighbour store stays the stock `SimpleNeighborProviderAsync`, read through the public
`NeighborAccessor`/`NeighborAccessorMut` traits. Its row layout therefore does not change, and
this plan makes **no claim of compacting it in place**.

The frozen root (id `population`) gets its own side row. Snapshot ownership is recovered through
the public `DiskANNIndex.data_provider` field before `drop(index)`. Because the stock insert
writes before it reads (`set_element` first), the local `SetElement` validates and returns a
no-op guard and must never alias a write target.

**Files.** New `vectorlite/src/diskann_build/owned_provider.rs`;
`vectorlite/src/diskann_build.rs`; `vectorlite/src/diskann_build/tests.rs` (`FaultStrategy`
ported to this provider).

**Verification.** Digest parity against a T4 build on all three shapes; alternating A/B
wall-clock; base-address alignment logged as a diagnostic only; documented safety justification
for ownership and the single-worker invariant; all fault-injection tests ported, not duplicated.

**Acceptance.** About -244 MiB; digest byte-identical; wall-clock per D4; no `unsafe` without a
specific lifetime or ownership justification; `workers == 1` assertion retained; estimate
<= 480 MiB; measured live heap ~412-426 MiB at 500k.

**Abandonment.** On any digest difference or a confirmed regression, abandon T5 and report the
partial outcome under D6.

**Depends on.** T1, T3.

### T6 - Integration and acceptance

**Outcome.** Run the full suite (CTest plus both Python suites through the root build script),
`cargo fmt --all --check`, and `cargo clippy --locked --workspace --all-targets -- -D warnings`;
run the three-shape census and wall-clock A/B; write `results.md` with the measured per-phase
table, both diagnostics, digest comparisons, the before/after admission table, and the evaluated
visited-cap constant.

**Acceptance.** Criteria 1-6 evidenced for every shape attempted and as applicable after any
partial outcome; abandoned tasks recorded with measured numbers; a partial outcome is escalated
for approval and is not graded against criteria 1-2. The bundle holds `results.md` alongside this
plan.

**Depends on.** T0-T5.

## Risks, assumptions, rollback

| Risk | Impact | Mitigation |
|---|---|---|
| T5 changes expansion order or prefetch | Digest or wall-clock gate failure | Local accessors replicate stock order exactly; parity and A/B are hard gates; abandon on failure |
| A counting global allocator perturbs the measured path | Invalid timings | `memtrace` is off by default and byte-identical when off; census and timing runs are separate |
| The allocator census cannot be built into the cdylib | No measured attribution | Add `rlib` for the bench build and use the standalone binary; if it still cannot cover every component, stop the acceptance run rather than substituting a model |
| Medoid arithmetic differs in f32, or a one-pass implementation is substituted | Graph changes silently | Two-pass contract pinned; the unsampled-nearest fixture and the f32/f64 discriminator both fail loudly |
| BFS emission drifts from the reference order | Digest mismatch | Parity fixtures for unreachable, root, duplicate, equidistant and disconnected cases; byte-compare against a reference build |
| PQ reblocking adds scratch or slows encoding | Criterion or wall-clock failure | Bounded scratch with a fixed cap; slab-spanning test |
| Allocator and alignment differ across platforms | RSS not comparable | Record platform and base alignment; unaligned kernels are verified; the wall-clock gate catches a real cost |
| `shrink_to_fit` transiently allocates a second buffer | Peak regression | Exact-size allocation after the drop, not `shrink_to_fit` |

### Assumptions

- `workers` stays 1 and `multi_insert` is never introduced.
- The pinned public trait surface is sufficient without patching DiskANN.
- `rand` 0.9.5 and `rand_distr` 0.5.1 are already resolved in `Cargo.lock`.

### Rollback

Each task is a separate commit boundary. Reverting T5 returns the tree to the T1-T4 state without
touching the others. No schema, format or protocol change is planned.

### Open questions

- **Pre-T0 gate:** confirm the 100k/500k SIFT and 60k Fashion-MNIST corpora before T0 starts.
- Acceptance host: macOS arm64 (NEON) locally, while the reference numbers are Linux x86-64.
  Record platform and SIMD target; the Linux A/B is desirable but not blocking.

## Planning decisions

| ID | Decision | Rationale |
|---|---|---|
| D1 | Optimize the build's own live heap, not worker RSS or the admission sum | The other two are dominated by caller and pager memory, or by charges that never coexist |
| D2 | Stage 1 + Stage 2; Stage 3 and the neighbour-store replacement are out of scope | User selected the maximum at parity; the neighbour store is a graph-layer change |
| D3 | Graph quality invariant: byte-identical output, frozen inputs, ascending sealed ordinal insertion | Direct user directive; rowid is metadata and reordering by it would silently change the graph |
| D4 | Speed gate: no confirmed regression; the 2% band is a pre-registered noise floor and in-band pairs are rerun | A confirmed 1.9% regression must still fail |
| D5 | Rejected: out-of-core/mmap, quantized construction, Stage 3, harness edits, a 10x target | Each changes quality, violates an invariant, or is arithmetically impossible |
| D6 | If T5 is abandoned, T1-T4 is a partial outcome requiring separate approval; all numerical targets are suspended | Two full-precision corpora cannot meet criteria 1-2 |
| D7 | No 64-byte alignment promise; alignment is diagnostic | Guaranteeing it needs a second corpus allocation or an out-of-scope materializer change; kernels are unaligned-safe |
| D8 | PQ keeps bounded scratch or splits at slab boundaries | The pinned compressor needs a contiguous batch; unbounded growth is unacceptable |
| D9 | `rand`/`rand_distr` promoted at already-locked versions | Exact medoid reproduction without the 64 MiB reader |
| D10 | Measurement uses an off-by-default `memtrace` counting allocator, with model-only components labelled | Only an allocator-level counter sees the pinned crates, the quantizer and slab buffers |
| D11 | T5 retains the stock neighbour store and makes no in-place-CSR claim | Its graph field is private; keeping it makes byte-identity structural |

## Review panel

| Reviewer | Model | Effort | Round 1 | Round 2 | Round 3 |
|---|---|---|---|---|---|
| 1 | `github-copilot/gpt-6.2-sol` | max | REVISE | REVISE | REVISE |
| 2 | `github-copilot/gemini-4-neon` | xhigh | REVISE | REVISE | APPROVED |
| 3 | `opencode-go/glm-5.3` | max | REVISE | APPROVED | APPROVED |

## Task ledger

| ID | Task | Status |
|---|---|---|
| T0 | Measurement (phase-tagged allocator census) | completed |
| T1 | Phase-aware admission | completed |
| T2 | Sampled medoid without dense reader | completed |
| T3 | Single-CSR emission and in-place permutation | completed |
| T4 | Slab-direct encoding | completed |
| T5 | Owned zero-copy vector store | completed |
| T6 | Integration and acceptance | completed |

Statuses track progress only; they are not review approvals.

Plan version: v4.1


