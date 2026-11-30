# Phase 1: Format-5 DiskANN query runtime wins (zero schema change)

Canonical path: /Volumes/external/vectorlite/plans/2026-11-25-diskann-search-performance-roadmap/phase1.md

Plan version: v4
Date: 2026-11-27 (Asia/Shanghai)
Owner: lead
Status: SUPERSEDED (2026-11-28) — Replaced by the Format-6 (Phase 2A + 2B + 2C) delivery plan; T1 (MEMUSED sampling) and T3a (MutationGuard stamp reuse / drop clear_bindings) are carried forward into Format 6, while T2 and T3b are dropped. Never implemented; no source file was modified. (Previously: v4 applied only the reviewers' own listed non-blocking corrections and recorded the user's plan-gate waiver in section 12.)

## 1. Original user request (verbatim)

Turn A (2026-11-25):

```text
/review-gated-delivery improve the plan so it's actionable by deepseek-flash
```

Planning-dialogue answers:

```text
scope:              Phase 1 only: Format-5 runtime wins
visit contract:     allow lower owner-visit totals, but no detection may be lost
plan path:          /Volumes/external/vectorlite/plans/2026-11-25-diskann-search-performance-roadmap/phase1.md
reviewer count:     3
reviewer models:    gpt-6.2-sol, gemini-4-carbon, glm-5.3 (default roster)
```

Turn B (2026-11-27), after the v1 gate returned 3x REVISE: user selected "revise to
v2 and re-run the panel", accepting that the campaign decides and that a miss
stops the delivery.

Turn C (2026-11-27), after the round-2 panel showed the sound scope forecasts
1.09-1.25x against a 1.30x gate: user selected option 1, "lower the gate to 1.15x
and ship the sound wins". Section 3 records that decision and its consequence.

Turn D (2026-11-27), after round 3 returned 2 APPROVED and one reviewer failure
with no verdict: user selected option 2, "waive the third reviewer and treat the
three-round gate as passed on Carbon + GLM". Section 12 records the waiver and
its consequence: the Sol-slot reviewer's round-2 blockers are closed only by the
main agent's written responses, not by that reviewer's own verdict.

## 2. Goal

Cut SQLite-backed DiskANN knn_search wall-clock latency on the current Format-5
layout by removing measured per-query runtime overhead, **without** changing the
on-disk format (format_version stays 5), the shadow-table schemas, the SQL API,
the transactional boundaries, the result set, the result order, any distance bit,
any fail-closed behaviour, or any admission outcome.

Written to be executed by an implementer with no prior context (target:
opencode-go/deepseek-v4.1-flash at high/max effort). Every task names exact files
and anchors, states the invariants it must not break, and gives verification that
can pass at that task's own boundary.

## 3. Success criteria

**C1 Equivalence (strict).** For every query where the baseline returns rows and no
same-connection write occurs during the operation, the candidate returns the same
rowids, in the same order, with the same float32 distance bits and the same
projected vector bytes, on every differential cell in T5. **Every fail-closed
behaviour and every admission outcome is preserved**: same corruption class on the
same read, same max_visits outcome for the same traversal, same owner-visit total,
and the same reader/pair-cache/carry admission decision at the same cache_bytes.

**C2 Performance (hard gate).** Frozen protocol: file-backed WAL,
synchronous=FULL, 100 seeded queries, k=10, 5 interleaved AB/BA pairs, median of
per-run p50, both artifacts in the same session.

| Cell | Gate |
|---|---|
| 10000x128 L=10 | baseline_p50 / candidate_p50 >= 1.15 |
| 10000x128 L=100 | baseline_p50 / candidate_p50 >= 1.15 |
| 3000x128 L=10/50/100 | no regression worse than 5% |
| 10000x128 L=50 | no regression worse than 5% |
| 10000x768 L=10/50/100 | no regression worse than 5% |

Recall@10 identical per cell and L.

**C2 forecast (estimate, not measurement).** Section 6.4 derives two bands from two
measurement methods: **1.09-1.29x**. The 1.15 gate therefore sits inside the
forecast band, not below it. The user chose this gate on 2026-11-27 with that
band in front of them (Turn C). A miss stops delivery and returns to the user with
the measured numbers; the implementer never renegotiates, lowers, or works around
the gate, and never adds host PRAGMAs to the candidate side.

**C3 Mechanism evidence (observable, Debug build).** The native host
vectorlite/tests/diskann_query_counts.c must observe, on the 10,000-row fixture:

- sqlite3_prepare_v2 calls at most 11 at L=10 and L=100 (12 today), with the term
  list written next to the constant;
- 1 <= memused_samples <= 16 per query (today: one per completed read, ~2,630 at
  L=100);
- decision reads equal to L, owner_visits equal to
  expansions + 2*scored + decision + 2*k, and setup equal to 9: all unchanged;
- prepares == finalizes after cursor close on success and on the forced-error
  query;
- host-traced executions equal setup + expansions + scored + decision +
  projection.

**C4 Integration.** cargo fmt --all --check, the CI Clippy invocation, cargo test
--locked --workspace, cargo test --locked -p vectorlite-sqlite-sys --features
abi-check, Debug and Release CTest, and both Python suites, with the exact
commands and exit codes recorded in T6.

**C5 Documentation.** doc/diskann.md describes the sampling rule and the prepare
reduction, and its query-accounting and max_visits wording stays correct because
visit accounting does not change.

## 4. Scope and non-goals

In scope (runtime only):

- MEMUSED sampling: one measurement at admission plus a re-measure only when the
  statement's reprepares counter moves.
- Single-CASE payload projection on NodeScore, RootScore and NodeExpand, keeping
  borrowed zero-copy validation on the scoring path.
- Prepare reduction limited to the shadow-stamp statement reused between capture
  and verify; redundant clear_bindings removed; pair cache sorted in place and
  binary-searched.
- The instrumentation, native C gate and docs needed to pin the above.

Withdrawn after review, with the evidence:

- **k-bounded post-processing output.** It drops the decision-time validation of
  ranked-out candidates (a fail-closed check HEAD performs) and turns a max_visits
  SQLITE_TOOBIG into a success. It also saves nothing at L=10, where L == k.
- **Lazy accepted-row projection.** It stops an unprojected graph-route query from
  observing a shadow-deleted current row, breaking the documented D10 row 3
  promise that such a row is never returned.
- **Dropping the eager ExactUnfiltered prepare.** Reviewer probe at
  cache_bytes=924999: with that shape removed from admission the pair cache is
  admitted instead, sixteen identity reads are skipped, and a query that HEAD
  fails closed on a deleted published node returns rows. Reader admission decides
  whether scoring re-reads the target node or trusts the cached slot pair, so
  freeing reader allowance silently changes corruption visibility at budgets no
  test sweeps.

Other non-goals: batched IN (?1..?K) scoring (measured ~3%, large churn);
cross-query retention; any payload or identity cache; any change to the
cache_bytes owner/floor arithmetic or its pinned T0 boundaries; the
Knn/SearchAccessor fast path; HNSW, build, write or cleanup work; any host PRAGMA
change from extension code.

## 5. Baseline (captured 2026-11-26, re-verified 2026-11-27, before any change)

- HEAD 39a9669f9935a5f730021afd096fb0994585d8db on branch main.
- git status --porcelain: ' M plans/README.md', '?? .cache-tmp/',
  '?? plans/2026-11-25-diskann-search-performance-roadmap/'. The plans/README.md
  row and the roadmap bundle come from earlier turns of this engagement;
  .cache-tmp/ is the user's. All three reviewers re-verified no source change.

Files this plan edits:

```text
cf15b6f76dcf698c1c58028e5b68eeb3249127371230238a4c609214c3cba2b6  vectorlite/src/diskann_deferred/query.rs
d4b19a52b6f9613396e42f5b77b098de22edf1779187d151826788cbc21b6235  vectorlite/src/diskann_deferred/codec.rs
912fc4110081b409de958b3c346ed93c2fdd5ec665f50212254b6cb6a4d8d2d9  vectorlite/tests/diskann_query_counts.c
26c546e9220c3972ed875650766cb5524ff9b27e40cda64169154e5f44390c56  doc/diskann.md
```

Possibly edited only if a suite fails for a derived reason, with old and new
recorded: vectorlite/tests/test_diskann_deferred_query.py
(a044978ed7d2f4d33dfd049e0a3e57a535974f5a53693e3d83466ef53d093e81).

Deliberately untouched: vectorlite/src/diskann_core.rs (543db5b0...),
vectorlite/src/diskann_store.rs (4dccb80f...), vectorlite/src/sqlite.rs
(4bf62eba...), vectorlite/src/virtual_table.rs (665e2324...),
vectorlite/src/ffi.rs, vectorlite/src/diskann_core/validated_vector.rs
(0cc5fe62...). Every helper this plan needs already exists on Statement:
column_type, column_is_null, with_column_blob (borrowing), column_blob_owned.

Measured baseline (release artifact, 10,000 x 128D L2, WAL, default SQLite page
cache 2 MiB, k=10, 100 queries, median p50 in ms):

```text
L=10   0.715     L=50   1.990     L=100   3.302
```

Documentation-only controls (not gates): cache_size=-65536 gives 0.583 / 1.571 /
2.515; mmap_size=1073741824 gives 0.564 / 1.474 / 2.421.

## 6. Root cause and evidence

### 6.1 Per-query work (Debug counters, 20-query median, 10k x 128D)

| Counter | L=10 | L=50 | L=100 |
|---|---:|---:|---:|
| NodeExpand executions | 15.5 | 54 | 102 |
| NodeScore executions | 461 | 1437 | 2420 |
| NodeIdentity executions | 13 | 53 | 103 |
| decision reads | 10 | 50 | 100 |
| projection reads | 10 | 10 | 10 |
| setup reads | 9 | 9 | 9 |
| prepare_v2 calls | 12 | 12 | 12 |

### 6.2 CPU profile (macOS sample, Release .dylib, 10k x 128D)

| Component | L=100, 2 MiB | L=100, 32 MiB |
|---|---:|---:|
| entry_score_read (scoring) | 66.7% | 64.8% |
| ... inside it: Readers::note_read -> stmt_status(MEMUSED) | 12.8% | 15.5% |
| ... inside it: pager pread / B-tree seek | 23.0% | 10.1% |
| neighbors (expansion) | 5.4% | 3.6% |
| Accessor::decision | 3.4% | 2.1% |
| prepare/parse | ~4.5% | ~3.0% |

L=10 shares recorded in the same investigation: note_read 10.8%, scoring 61.4%,
expansion 3.8%, prepare/parse ~11.5%.

### 6.3 SQLite microbenchmarks

Native C host, anchored read transaction, 10k x 128D, 512 B rows, random keys,
vendored SQLite 3.51.2. The first four rows are one program run best-of-5 over
32,000 keys each; the IN-32 and floor rows are single long runs from the earlier
campaign. The mixture is why section 6.4 reports a band.

| NodeScore variant | 2 MiB cache (us/row) | 16 MiB cache (us/row) |
|---|---:|---:|
| 1x1 double-CASE + MEMUSED (today) | 0.759 | 0.542 |
| 1x1 single-CASE + MEMUSED | 0.712 | 0.492 |
| 1x1 double-CASE, no MEMUSED | 0.693 | 0.441 |
| 1x1 single-CASE, no MEMUSED (both removed) | 0.640 | 0.392 |
| IN-32 double-CASE, no MEMUSED | 0.743 | 0.451 |
| IN-32 single-CASE, no MEMUSED | 0.623 | 0.369 |
| 1x1 no CASE at all (floor) | 0.601 | 0.350 |

Standalone stmt_status(MEMUSED) costs 0.191 us/call; stmt_status(REPREPARE) costs
0.003 us/call. Inside a stepping loop the measured MEMUSED delta is only
0.066-0.072 us/call, a factor of about three below the standalone figure. That
spread is unresolved, which is exactly why T0 preserves the probe and why C2 uses
a band rather than a point estimate.

Conclusions used by this plan:

1. MEMUSED is sampled per completed read today and is the largest single
   removable overhead (profiler 10.8-15.5% of wall time).
2. Collapsing the double CASE to one saves 0.047-0.053 us/row at 2 MiB.
3. The matched experiment that removes both effects on one row shape measures
   0.759 -> 0.640 = 0.119 us/row. Savings from separately measured variants must
   not be added; 0.119 is the defensible combined figure.
4. IN batching adds ~2.7% over the single-CASE 1x1 path at 2 MiB and ~5.9% at
   16 MiB; not worth its churn.
5. The floor is the random point read (~0.60 us/row at 2 MiB), which caps any
   zero-format-change work near 1.4x.
6. MEMUSED is stable: identical before and after stepping, identical at prepare,
   bind, row, column read, done and reset, and identical for 16 B and 208 KB
   payloads with REPREPARE 0. A schema change raises both MEMUSED and REPREPARE,
   so a reprepare-triggered re-measure covers the growth case. T0 preserves a
   fresh probe artefact because the original probe was not saved.
7. Total MEMUSED across every reader and setup shape is 127.5 KiB, inside the
   256 KiB MAX_READER_BYTES bound, so no admission constant changes.

### 6.4 End-to-end C2 budget (estimate)

Two methods bound the answer. Both use the same cell counts: 461 / 2,420 scored
rows, ~500 / ~2,630 reader executions.

| Method | L=10 saved | L=10 ratio | L=100 saved | L=100 ratio |
|---|---:|---:|---:|---:|
| A: matched microbenchmark delta 0.119 us/row plus stamp reuse and binding savings (~5 us) | ~61 us | 715/654 = **1.09** | ~305 us | 3302/2997 = **1.10** |
| B: profiler frame shares (note_read 10.8%/12.8%) plus the 0.123 us/row CASE upper bound and ~5 us | ~141 us | 715/574 = **1.24** | ~738 us | 3302/2564 = **1.29** |

The terms are disjoint: A counts only the two removed operations on the guarded
rows, B counts the whole note_read frame (which includes the Rust bookkeeping
around the status call) plus the upper-bound CASE saving. Neither claims any
saving for decision reads, projection, or admission.

**Forecast: 1.09-1.29x.** The 1.15x gate sits inside this band.

## 7. Design decisions

**D1 Per-operation reader lifecycle unchanged.** Readers stay owned by
PublishedGraph, admitted through ReaderAllowance, finalized before knn() returns.
**No task may change an admission outcome** (see T3's explicit rule and the
admission differential in T4).

**D2 One sampling policy.** A retained shape is measured once at admission
(admit_readers already calls memory_used for the allowance) and re-measured only
when its reprepares counter differs from the recorded value, mirroring
WriterStatements::settle (vectorlite/src/diskann_store.rs:436-447). If a
re-measure returns None, the shape is finalized and takes the scalar path for the
rest of the operation. That is a deliberate tightening of today's behaviour,
where an unavailable note_read measurement keeps the shape retained with its
previous measurement. The tightening is conservative and practically unreachable
on 3.51.2, because a re-measure runs only after a completed step, where MEMUSED is
non-zero.
Every query-side memory_used() call is counted, so the exported counter means
"statements measured", and the expected value on an unreprepared query equals the
number of admitted shapes (4-5), not zero.

**D3 One borrowed payload helper plus one owned helper.**
- with_bounded_payload(statement: &mut Statement, column, maximum, exact, name,
  action: impl FnOnce(&[u8]) -> Result<T>) -> Result<T>: checks column_type ==
  SQLITE_BLOB first (mapping NULL and non-BLOB to
  corrupt("DiskANN {name} has an invalid byte length/type")), then calls
  statement.with_column_blob and inside it checks the byte length (exact or
  bounded) before invoking action with the borrowed slice. No copy.
- bounded_payload(statement: &Statement, column, maximum, exact, name) ->
  Result<Vec<u8>>: the owned variant, used only for adjacency, which is already
  an owned Vec today.
blob_projection (double CASE) keeps every other consumer.

**D4 One stamp statement, consumed by verify.** capture prepares the statement,
binds the nine shadow base names once, reads the stamp, and drains to Done.
verify calls reset() (bindings survive), steps Row, reads (tables, rootpage_sum),
drains to Done, calls finish(), and only then reads total_changes() - exactly the
HEAD order, where shadow_stamp finalized inside its own helper before the counter
read. abort() also calls finish(). A cleanup error never replaces the primary
error. MutationGuard therefore loses Copy/Clone.

**D5 No correctness, accounting or admission change.** Visit totals, decision
counts, corruption classes, the retired set, the carry, the pair cache, the
two-stamp detector and the projection contract are untouched:
owner_visits == expansions + 2*scored + decision + 2*k (the k final-loop rowid
charges and the k projection charges).

## 8. Tasks

Seven tasks, executed in order. **T1, T2 and T3 all edit query.rs: run them
serially, never in parallel.**

**Build rule.** Any ctest or pytest invocation must be preceded, in the same
command, by cmake --build build/dev (or build/release): ctest runs the CMake
binary, and pytest loads bindings/python/vectorlite_py/vectorlite.dylib, which only
the CMake build deploys. Debug-dependent Python checks must run against a Debug
build, Release checks against a Release build.

## T0 - Freeze artifacts and preserve the probes

**Outcome.** Two immutable artifacts, a laid-out harness, and preserved probe
sources and outputs. No source change.

1. cmake --preset release && cmake --build build/release --parallel 8.
2. mkdir -p build/benchmarks/phase1-20261126/artifacts; cp
   build/release/vectorlite/vectorlite.dylib
   build/benchmarks/phase1-20261126/artifacts/baseline.dylib; shasum -a 256 it
   and record BASELINE_SHA. T5 copies the candidate the same way. The build path
   is never used as a baseline, because the next build overwrites it.
3. Lay out the harness at the paths the merger resolves. merge_interleaved.py
   loads ../harness/t8-perf/run_perf.py relative to itself, so:
   build/benchmarks/phase1-20261126/harness/t8-perf/run_perf.py,
   build/benchmarks/phase1-20261126/harness/aggregate_gate.py,
   build/benchmarks/phase1-20261126/t5/merge_interleaved.py, and
   build/benchmarks/phase1-20261126/harness/strict_differential.py. Copy,
   never edit their logic; plumbing goes in a thin wrapper.
4. Write the MEMUSED probe program (guarded NodeScore SQL; payloads 16 B and
   208 KB; measurements at prepare, bind, row, column, done and reset; plus a
   schema-change case) to build/benchmarks/phase1-20261126/evidence/ and store
   its output beside it. Record which SQLite library it linked.
5. Write the microbenchmark program behind section 6.3 to the same evidence
   directory and store its output. If any row cannot be reproduced, mark that row
   "unreproduced" in EVIDENCE.md rather than silently keeping the number.
6. Record BASELINE_SHA, harness hashes, sqlite3_libversion() for the C path
   (expect 3.51.2) and for .venv Python (expect 3.50.4), and the nine-cell
   baseline p50/p95 in BASELINE.md.
7. Run strict_differential.py baseline-vs-baseline once; it must print
   DIFFERENTIAL: PASS.

**Acceptance.** Evidence files exist; BASELINE.md complete; git status shows no
tracked change.

## T1 - Replace per-row MEMUSED sampling

**Files.** vectorlite/src/diskann_deferred/query.rs only.

**Anchors.** READER_SHAPES (41); Readers struct (786-801); Readers::new (803-812);
retain (827-833); aggregate (847-859); note_read (861-881); finalize (884-890);
demote_all (891-896); finish_all (907-922); admit_readers (1987-2002, memory_used
at 1998); load_retired (2504-2559, memory_used at 2523); query instrumentation
module (59-428); Statement::memory_used and reprepares (sqlite.rs:329, 347).

1. Add reprepares: [i32; READER_SHAPES] to Readers, initialised to i32::MIN.
   retain() stores statement.reprepares() into it; retain is the admission
   measurement site.
2. Add a pure predicate fn should_remeasure(last: i32, current: i32) -> bool
   returning last != current.
3. Add fn apply_read_sample(&mut self, shape: ReaderShape, current_reprepares:
   i32, measure: impl FnOnce() -> Option<usize>): when should_remeasure fires it
   records the measurement (or finalizes the shape when measure() returns None),
   updates reprepares and high_water, then applies force_demote and
   demotion_needed. note_read becomes:
   let Some(statement) = self.statements[index].as_ref() else { return };
   let current = statement.reprepares();
   self.apply_read_sample(shape, current, || measure_statement(statement));
   (copy the values out of the borrow before the &mut self call).
4. Add fn measure_statement(statement: &Statement<'_>) -> Option<usize> that
   increments the Debug-only MEMUSED_SAMPLES counter and returns
   statement.memory_used(). Call it from all three query-side sites: admit_readers
   (1998), load_retired (2523) and note_read. Do not touch sqlite.rs or ffi.rs.
5. Export #[no_mangle] pub extern "C" fn vectorlite_test_memused_samples() -> u64
   from the query instrumentation module.
6. In finalize, demote_all and finish_all reset reprepares[index] to i32::MIN.

**Verification (task-local).** cargo test --locked --workspace with new unit tests
driven by apply_read_sample's closure, no SQLite needed:
- stable statement: zero re-measures and no measurement recorded after admission;
- reprepares moves 0 -> 1: exactly one re-measure, high_water updated;
- measure() returns None: the shape is finalized and takes the scalar path;
- force_demote still demotes on the first completed read even when reprepares is
  stable.
Also cargo clippy --locked --workspace --all-targets -- -D warnings.
Do not run the C gate here; it does not know memused_samples until T4.

**Acceptance.** Expectations above hold; memused_samples counts every query-side
measurement; no other counter changes.

## T2 - Single-CASE payload projection with borrowed validation

**Files.** vectorlite/src/diskann_deferred/codec.rs,
vectorlite/src/diskann_deferred/query.rs.

**Anchors.** codec.rs: blob_projection (53-62), bounded_blob (64-87), tests
(424-432). query.rs: node_score_sql (1190-1196), root_score_sql (1202-1208),
node_expand_sql (1211-1219), node_vector_of (1347-1360), node_expand_of
(1371-1407), root_score_scalar (1598-1619, call at 1616), fallback_vector_scalar
(1839-1860, call at 1857), entry_row_deliver (1689-1708), check_blob (1862-1876),
exact_stream (2343-2384, check_blob at 2366), sqlite.rs with_column_blob (445-480),
column_type (410-414), column_blob_owned (482-492).

1. In codec.rs add, without touching blob_projection or bounded_blob:

```rust
/// Single-CASE payload projection: one typeof+length guard, payload only.
pub(crate) fn blob_payload(column: &str, maximum: usize, exact: bool) -> String {
    let comparison = if exact { "=" } else { "<=" };
    format!(
        "CASE WHEN typeof({column})='blob' AND length({column}){comparison}{maximum} THEN {column} ELSE NULL END"
    )
}
```

2. Add the two helpers of D3, with those exact names:
   with_bounded_payload<T>(statement: &mut Statement<'_>, column: usize,
   maximum: usize, exact: bool, name: &str,
   action: impl FnOnce(&[u8]) -> Result<T>) -> Result<T>   (borrowing, no copy)
   bounded_payload(statement: &Statement<'_>, column: usize, maximum: usize,
   exact: bool, name: &str) -> Result<Vec<u8>>             (owned)
   Both reject SQL NULL and non-BLOB with
   corrupt("DiskANN {name} has an invalid byte length/type") and both reject a
   length that is not exact/bounded with the same message.
3. Switch exactly three builders to blob_payload: node_score_sql (payload column
   4), root_score_sql (column 3), node_expand_sql (adjacency column 3).
4. Update exactly four consumers:
   - entry_row_deliver: replace check_blob(4, 5, ..) + with_column_blob(5, ..)
     with one with_bounded_payload(4, ..) call whose action runs
     with_decoded_vector. Borrowed, no Vec.
   - add fn root_vector_of(table, statement: &mut Statement, decode, action) that
     does the same on column 3, and use it from root_score_scalar. Leave
     node_vector_of (two-column) untouched for fallback_vector_scalar, which still
     reads the double-CASE columns 8 and 9.
   - node_expand_of: replace bounded_blob(3, 4, ..) with bounded_payload(3, ..).
     The adjacency is already an owned Vec today.
   - keep check_blob itself: exact_stream (2366) still uses it.
5. Add unit tests: hot_shape_sql_uses_single_case_payload (exactly one 'CASE WHEN'
   and 'AND length(' per builder, no 'THEN length('), and
   invalidd_payloads_are_corrupt (NULL and wrong-length both yield SQLITE_CORRUPT
   containing 'invalid byte length').

**Verification.** cargo test --locked --workspace; then
cmake --build build/dev && PYTHONPATH=bindings/python .venv/bin/python -m pytest
--import-mode=importlib -q vectorlite/tests/test_diskann_deferred_query.py
-k "corruption or single_fault or entries_side or retired or swap or fallback".

**Acceptance.** Same corruption class on every case; fallback route still reads
columns 8/9; the diff shows with_column_blob (not column_blob_owned) on the
scoring path; the pytest run used the freshly built artifact.

## T3 - Stamp reuse, binding and lookup cost reduction

**Files.** vectorlite/src/diskann_deferred/query.rs.

**Anchors.** MutationGuard (2621-2645); shadow_stamp (2569-2604); knn guard use
(2874 capture; 3018-3021 verify); reset_reader (1288-1292); SlotPairs (1012-1047);
node_expand_of decode call (1388-1406); graph_reader_plan (731-744).

1. **No admission change is permitted.** ExactUnfiltered stays in
   graph_reader_plan, the owner/floor arithmetic is untouched, and the prepare
   ordering before admission is untouched. The only change here is that the stamp
   statement is prepared once instead of twice.
2. MutationGuard owns its stamp statement and loses Copy/Clone. Implement D4's
   sequence exactly:
   - capture: prepare shadow_stamp_sql; bind the nine bases once; step Row; read
     (tables, rootpage_sum); drain to Done; record changes AFTER preparing and
     BEFORE stepping (read total_changes() first, then step) - preserve HEAD's
     capture order at 2627-2632.
   - verify(mut self): reset() (bindings survive); step Row; read the stamp; drain
     to Done; finish() the statement; THEN read total_changes(); compare. This is
     HEAD's verify order at 2634-2643, where shadow_stamp finalized before the
     counter read.
   - abort(mut self): finish() the statement, discard any error.
   - in knn(): match result { Ok(rows) => { guard.verify(table)?; Ok(rows) },
     Err(error) => { guard.abort(); Err(error) } }. Do not claim an ordering
     between guard and anchor: both are finalized by Drop, and the C gate checks
     prepares == finalizes after cursor close.
3. Drop clear_bindings() from reset_reader; keep reset(). Every shape rebinds all
   its parameters on each reuse.
4. Add SlotPairs::seal(&mut self) that sorts pairs in place by native id
   (sort_unstable_by_key, no allocation), call it at the end of node_expand_of's
   decode, and make entry_of use binary_search_by_key. Decode already rejects
   duplicate local ids.
5. Add a regression test pinning that admission decisions are unchanged: the
   existing Debug counters pair_cache_disabled / carry_admissions, measured at
   cache_bytes = 924999 on a 16-row fixture, must match HEAD's values, and the
   deleted-published-node probe of section 4 must still fail closed with
   SQLITE_CORRUPT. Run it before and after the change.

**Verification.** cargo test --locked --workspace;
cmake --build build/dev && ctest --test-dir build/dev -R "diskann_query_counts|
rust_unit_tests" --output-on-failure;
cmake --build build/dev && PYTHONPATH=bindings/python .venv/bin/python -m pytest
--import-mode=importlib -q vectorlite/tests/test_diskann_deferred_query.py
-k "reentrant or detector or reprepare or pre_capture or pair_cache or carry or
small_budget".

**Acceptance.** The C gate passes unmodified; recorded prepare count is 11 with
the term list (12 minus the second stamp prepare); admission counters and the
corruption probe match HEAD; the two-stamp detector still fails closed with
SQLITE_BUSY in all three scenarios; a write during the verification step still
raises SQLITE_BUSY.

## T4 - Reconcile instrumentation and the native C gate

**Files.** vectorlite/tests/diskann_query_counts.c; possibly
vectorlite/tests/test_diskann_deferred_query.py.

1. Resolve vectorlite_test_memused_samples, add memused_samples to
   QueryCounters/read_query_counters/counter_delta, bump TEST_API_SYMBOL_COUNT
   from 32 to 33, and print it in the C3_IDENTITY line.
2. Assert 1 <= q->memused_samples <= 16 on each measured success query (a bare
   upper bound would also pass if the counter were wired to nothing), and record
   the observed value in SUMMARY.
3. Re-pin PREPARE_LIMIT to the observed count with its term list. Today 12 = 7
   scalar (metadata anchor, retired count, root node, generation, root score,
   stamp capture, stamp verify) + 5 retained shapes (NodeExpand, NodeScore,
   NodeIdentity, ExactUnfiltered, ExactPoint). After T3 the stamp is prepared once,
   so 11.
4. Leave PARTIAL_ADMISSION_MAX_ATTEMPTS at 6 and document why: that fixture fails
   during admission, after five header prepares plus one admission-closing reader
   try, and never reaches stamp verification.
5. Leave the owner_visits formula, decision == L and the FALLBACK_L pin unchanged,
   and add the formula's derivation as a comment.
6. Add the admission-differential pin from T3 step 5 to whichever suite already
   owns unsupported-shadow-tamper probes, if it is not already there.
7. Run the Python suites. Expected: no assertion change. If one fails, derive the
   reason, record old and new in the JSON block, and never delete an assertion.

**Verification.** cmake --build build/dev && ctest --test-dir build/dev
--output-on-failure; cmake --build build/release && ctest --test-dir build/release
--output-on-failure; cmake --build build/dev && PYTHONPATH=bindings/python
.venv/bin/python -m pytest --import-mode=importlib -q
bindings/python/vectorlite_py/test vectorlite/tests;
nm -gU build/release/vectorlite/vectorlite.dylib | grep vectorlite_test_ must
print nothing.

**Acceptance.** All suites green; prepares == finalizes; memused_samples bounded
and non-zero; no weakened assertion.

## T5 - Measurement campaign

1. Build the candidate, copy to artifacts/candidate.dylib, hash as
   CANDIDATE_SHA, confirm it differs from BASELINE_SHA.
2. AB/BA: run_perf.py measures one artifact per invocation and defaults to five
   sequential runs, so alternate whole invocations:

```text
for i in 1..5:   # order A,B,B,A,A,B,B,A,A,B
  .venv/bin/python build/benchmarks/phase1-20261126/harness/t8-perf/run_perf.py \
    --artifact artifacts/<A|B>.dylib --expected-sha256 <sha> \
    --output-dir run$i-<A|B> --runs 1 --repo-root . \
    --only 3000x128-wal-full --only 10000x128-wal-full \
    --only 10000x768-wal-full --include-optional
```

   Merge each side with t5/merge_interleaved.py --expected-sha256 <sha> --out
   merged-<A|B>/RESULTS.json --runs run1/... (it requires exactly five single-run
   reports and the original relative layout).
3. Evaluate the gates with the gates.py/compute.py pattern (median of five
   per-side run medians, ratio >= 1.15), NOT harness/aggregate_gate.py, which
   hardcodes the earlier 4.0x/3.0x thresholds.
4. Exclude DELETE-journal configurations (--only selects WAL only).
5. Run strict_differential.py (4 cells x L=10/50/100 x 100 queries).
6. Record the documentation-only cache_size/mmap_size contrast as a separate,
   clearly labelled control with its own recipe; it is not part of C2.

**Acceptance.** C1 zero differences. C2 evaluated against the 1.15x gates; no cell
regressed beyond 5%; recall identical. A miss stops delivery and escalates.

## T6 - Documentation and integrated verification

**Files.** doc/diskann.md.

1. Memory and limits (684-720): state that a retained reader's MEMUSED is sampled
   at admission and re-sampled only after a transparent reprepare, and that this
   changes neither admission, demotion nor the scalar fallback.
2. Query accounting (748-786) and the payload-authority paragraph (626-634): state
   the prepare reduction and keep the max_visits wording correct, since owner
   visits are unchanged. Do not claim lowered visit totals.
3. Add the measured cache_size/mmap_size guidance as a recommendation, noting that
   vectorlite never changes host PRAGMAs and that C2 is measured without them.
4. Run and record: cargo fmt --all --check; cargo clippy --locked --workspace
   --all-targets -- -D warnings -D clippy::undocumented_unsafe_blocks
   -D clippy::missing_safety_doc; cargo test --locked --workspace; cargo test
   --locked -p vectorlite-sqlite-sys --features abi-check; both CTest builds; both
   Python suites.

**Acceptance.** C4 satisfied; documentation matches the code.

## 9. Risks and mitigations

| Risk | Signal | Mitigation |
|---|---|---|
| **C2 misses (forecast 1.09-1.29x)** | campaign ratio below 1.15 | Accepted by the user on 2026-11-27; stop, record, escalate with measured numbers. Never adjust the gate or add candidate-only PRAGMAs. |
| MEMUSED re-measure misses growth | memused_samples equals the shape count while no demotion fires | A schema change raises both MEMUSED and REPREPARE (6.3); T0 preserves the probe; REPREPARE_HEADROOM and the scalar fallback are unchanged |
| Single-CASE changes a corruption message | a corruption test fails on text | 'invalid byte length' phrase kept; SQLITE_CORRUPT class asserted separately |
| Borrowed vs owned regression on scoring | diff shows column_blob_owned in entry_row_deliver or root_vector_of | T2 acceptance rule; fallback keeps its two-column reader |
| Stamp reuse breaks the detector | a detector scenario fails | D4 sequence matches HEAD's order; a write-during-verify test is pinned |
| Any admission drift | pair_cache_disabled or carry_admissions differs from HEAD | T3 step 1 and step 5; ExactUnfiltered removal withdrawn |

## 10. Assumptions

- The C-gate host is vendored SQLite 3.51.2; Python suites use .venv SQLite 3.50.4.
  T0 records both.
- run_perf.py, aggregate_gate.py, merge_interleaved.py and strict_differential.py
  can be copied and parameterised without editing their logic.
- build.sh invokes the bare 'python' binary, absent on this host; Python steps run
  explicitly with .venv/bin/python and the substitution is recorded.

## 11. Rollback

Every task is independently revertable: no persisted format, schema or SQL surface
changes, and no database written by the candidate is unreadable by the baseline.
Campaign artefacts are git-ignored and deletable.

## 12. Review panel

| Reviewer | Provider / model | Effort | Round 1 | Round 2 | Round 3 |
|---|---|---|---|---|---|
| 1 | github-copilot/gpt-6.2-sol | max | REVISE | REVISE | FAILED (no verdict) |
| 2 | github-copilot/gemini-4-carbon | high | REVISE | REVISE | APPROVED |
| 3 | opencode-go/glm-5.3 | max | REVISE | APPROVED | APPROVED |

**Plan-gate outcome: PASSED BY USER WAIVER on 2026-11-27 (Turn D).** Carbon and GLM
approved v3 after independent verification. The Sol-slot reviewer failed during its
round-3 run and returned no verdict, so its six round-2 blockers are closed by the
main agent's written responses in section 15 and by the two approving reviewers'
re-derivation of the same accounting, not by that reviewer's own approval. The user
explicitly waived the third reviewer. A fresh Sol-slot review remains available on
request and is the only outstanding independence gap.

## 13. Task ledger

| Task | Status |
|---|---|
| T0 artifacts and probes | pending |
| T1 MEMUSED sampling | pending |
| T2 single-CASE borrowed payload | pending |
| T3 stamp, binding and lookup reduction | pending |
| T4 instrumentation and C gate | pending |
| T5 measurement campaign | pending |
| T6 documentation and verification | pending |

## 14. Version history

- v1 (2026-11-26): initial plan; 3x REVISE.
- v2 (2026-11-27): withdrew the k-bounded output buffer; fixed the visit identity,
  the zero-copy/fallback reader, MutationGuard ownership, the sqlite.rs
  contradiction, task-local verification, artifact freezing and the evidence
  provenance. Round 2: 1 APPROVED, 2 REVISE.
- v4 (2026-11-27, post-gate nit fold; no substantive change): applies only the
  reviewers' own listed non-blocking corrections - the GLM-identified method-B
  component sum (the band ceiling is 1.29x, not 1.25x, and the error understated
  the optimistic end), the MEMUSED in-loop delta range corrected to 0.066-0.072
  us/call (0.047 was the CASE delta), and D2's unavailable-measurement sentence
  restated as a deliberate tightening rather than an unchanged behaviour. Records
  the user's plan-gate waiver in section 12.
- v3 (2026-11-27): C2 lowered to 1.15x per the user's Turn C decision; withdrew
  the eager ExactUnfiltered removal after the reviewer's admission-seam probe;
  replaced check_payload with the implementable with_bounded_payload/bounded_payload
  pair; made the MEMUSED sampling policy single and testable through a closure and
  counted every query-side measurement; pinned the stamp sequence to HEAD's order
  with reset-before-restep; extended the build rule to pytest and the Debug/Release
  artifact split; pinned the harness layout for the merger and the 1.15x validator
  instead of the stale aggregate_gate thresholds; corrected the 6.4 band to
  1.09-1.25x from two explicit methods and removed the phantom 6.5 reference.

## 15. Blocker responses

Round 1 (v1 -> v2): k-bounded withdrawal; explicit 6.4 budget; visit identity;
zero-copy T2; MutationGuard ownership; sqlite.rs removed from the edit set;
task-local verification; partial admission 6; artifact freezing and AB/BA recipe;
evidence preservation.

Round 2 (v2 -> v3):

| Blocker | Source | Resolution |
|---|---|---|
| ExactUnfiltered removal changes admission and corruption visibility | Sol | Withdrawn from scope (section 4); T3 step 1 forbids any admission change; T3 step 5 pins the counters and the deleted-node probe |
| check_payload cannot read BLOB length | Sol, Carbon | Replaced by with_bounded_payload (borrowing) and bounded_payload (owned), both using existing Statement methods |
| MEMUSED_SAMPLES contradicts note_read and is untestable | Sol, Carbon | One policy (admission + reprepare), counter on every query-side measurement, apply_read_sample closure makes it unit-testable without SQLite |
| pytest would test the pre-change library | Carbon, Sol | Build rule covers pytest; T2/T3 commands build first and state the Debug/Release artifact requirement |
| MutationGuard tail cannot enforce anchor ordering; missing reset | Sol, Carbon | D4 pins reset-before-restep and finish-before-counter, matching HEAD; ordering promise withdrawn, Drop covers both objects |
| 6.3/6.4 optimism, method mixing, phantom 6.5, 3% batching claim | Sol | Bands from two labelled methods; 0.119 matched delta replaces summed deltas; batching recorded per cache size; T0 preserves probe sources and marks unreproduced rows |
| Merger layout and stale 4.0x/3.0x thresholds | Sol, Carbon | T0 pins harness/t8-perf and t5 layout; T5 uses the 1.15x validator and a separate PRAGMA-control recipe |