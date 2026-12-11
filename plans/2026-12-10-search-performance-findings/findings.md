# DiskANN search-path optimization plan (v2, panel-corrected)

- **Status:** analysis and ranked plan only — no extension source changed for these measurements.
- **Base commit:** `faaba32`, pulled from `origin/main` on 2026-12-10.
- **Supersedes:** v1 of this document (same path), after a three-model expert-panel review
  (2026-12-11). Section 7 records what the review changed; every retracted claim is named there
  rather than silently removed.
- **Host / artifacts:** macOS arm64 (10 cores), Release `vectorlite.dylib` built from `faaba32`,
  CPython 3.14.7, SQLite 3.53.4. File WAL `synchronous=FULL`, `temp_store=MEMORY`.
- **Fixtures:** `small20k` (20,000 x 128D, 18.2 MiB database) and `med100k` (100,000 x 128D),
  squared L2, `degree=32 build_list_size=100`, `quantization=auto` -> SQ8, `cache_bytes=64 MiB`,
  format 7. Scripts and raw profiles are in the gitignored `build/bench-now/`.
- **Measurement hygiene:** every latency cell states whether queries rotate or repeat. Unless
  stated otherwise a cell repeats one query vector with the same SQL text, which lets CPython's
  statement cache and one vector's hot pages dominate; those figures are labelled *fixed-vector*
  and must not be read as interactive latency.

The numbers below are this host's. The accepted Linux x86-64 cells in
[2026-12-07](<../2026-12-07-diskann-scale-filter-build-profiling/results.md>) and
[2026-12-08](<../2026-12-08-diskann-p0-churn-and-filtered-knn/results.md>) are used only for
mechanism and ratio cross-checks, never by subtracting one host's micro-seconds from another's.

## 1. Cost model of one warm `knn_search`

### 1.1 Search-list slope (unfiltered, k=10, SQ8, fixed vector)

| `search_list_size` | 10 | 20 | 40 | 64 | 100 | 150 | 200 | 300 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| p50 ms | 0.0644 | 0.0841 | 0.1121 | 0.1485 | 0.1996 | 0.2561 | 0.3168 | 0.4354 |

Least squares over L = 40...300 gives **1.23 us per unit of L**. That slope is the only part worth
quoting: the fitted intercept (69.8 us) **exceeds the measured L=10 total (64.4 us)**, so it is not
a fixed floor, and the curve is concave (segment slopes fall from 1.97 us/L at 10->20 to ~1.2 us/L
above 100) because larger L hits more already-visited neighbours and amortises the fixed root
descent. v1 decomposed that intercept into "rerank + setup + post-processing"; that decomposition
was subtraction across mismatched cells and is **withdrawn**. What survives:

| Component | How it was measured | Value |
|---|---|---|
| per-unit-of-L traversal cost | L sweep slope | 1.23 us |
| rerank marginal cost per extra candidate | k sweep 10->50 at fixed L=100 | **1.53 us** (end-to-end, not pure SQL) |
| per-query setup | see 1.3 | ~21 us (0.19 ms query) |

### 1.2 Rerank scaling (k sweep, L=100, fixed vector)

R = `(2*k).max(20)` for SQ8, capped by the eligible population, so k=10 reranks 20 candidates.

| k | 10 | 20 | 30 | 50 |
|---|---:|---:|---:|---:|
| R | 20 | 40 | 60 | 100 |
| p50 ms | 0.1898 | 0.2264 | 0.2540 | 0.3118 |

(311.8 - 189.8) / 80 = **1.525 us per added candidate**. This is an end-to-end marginal: changing k
also changes the collector size, the FP32 rescore count, the sort and the number of returned rows,
so it is an upper bound on the per-candidate SQL cost, not a measurement of it. Adjacent segment
slopes are 1.83 / 1.38 / 1.45 us, i.e. roughly linear with noise.

### 1.3 The setup cell, corrected

`rowid = -1` costs **20.9 us**. It is *not* "setup + one point read" as v1 claimed: SQLite casts
`-1` to `u64::MAX` ([`virtual_table.rs:1102`](<../../vectorlite/src/virtual_table.rs#L1102>)) and
[`exact_scan` returns before any read](<../../vectorlite/src/diskann_deferred/query.rs#L3881>), so the
cell executes **zero** exact reads, **skips** the graph route's retired-count and version-pragma
reads, and **does** pay an unpooled `read_root` prepare/finalize that the warm graph route never
runs. Read it as "cheap-route query overhead with no search work", which is still a useful floor:
**~21 us of a 0.19 ms L=100 query (~11 %), and a larger share of short queries.**

### 1.4 Filter transfer, measured natively

`rowid IN (all rowids)` is the clean cell the panel asked for: `ids.len() == eligible` disables
`adaptive_filter_l` and rejects no candidate, so the difference against unfiltered is pure filter
machinery. Rotating query vectors, L=100, k=10:

| Fixture | pager | unfiltered | full-corpus `IN` | marginal |
|---|---|---:|---:|---:|
| 20k | `cache_size=-2000`, no mmap | 0.5943 ms | 1.3974 ms | **40.2 ns/id** |
| 20k | `cache_size=-65536` | 0.2672 ms | 1.3881 ms | **56.0 ns/id** |
| 20k | `mmap_size=256 MiB` | 0.2527 ms | 1.3830 ms | **56.5 ns/id** |
| 100k | `cache_size=-2000`, no mmap | 2.2578 ms | 6.2953 ms | **40.4 ns/id** |
| 100k | `cache_size=-65536` | 0.3460 ms | 6.2947 ms | **59.5 ns/id** |

Two things follow. The transfer cost is **~56-60 ns/id on a warm pager, independent of corpus
size** (20k and 100k agree) and ~40 ns/id when the baseline query is already thrashing the pager.
The Linux cells in the 2026-12-08 table imply **~122-145 ns/id** by the same arithmetic
(SIFT-100k u5 -> u50, 45k extra ids: (7.120-1.634)/45 = 122 ns/id; ArXiv: 145 ns/id), i.e. a ~2x
host factor, not a contradiction. Both hosts therefore put filter transfer at **55-95 % of a
high-selectivity filtered query**, not the 20-44 % v1 projected by mixing hosts.

## 2. Where the time goes

`sample(1)`, 8 s of continuous queries, main-thread subtree only. v1 published *inclusive* counts as
if they were disjoint shares (`x_filter` contains `knn`; one `BtreeInsert` branch was quoted of nine),
which double-counted and made the filter look smaller than it is. Shares below are self cost
attributed to the nearest matching ancestor.

### 2.1 Unfiltered, L=100 (6,218 samples) - ranked blocks, nesting, do not sum

Some of these blocks contain others (the visit loop contains its own mutex charges; the crate's beam
search contains the sort and the queue), so this table is a ranking of self-cost blocks, not a
partition. Section 2.2 is the one that partitions.

| Block | Share | Note |
|---|---:|---|
| beam search in the pinned crate | ~30 % | 10.4 % loop body + 8.4 % `Neighbor` sort + 4.6 % priority queue + 5.7 % `NotInMut` predicate |
| rerank subtree | 20.6 % | 34 % of it is `pread` (see 2.3) |
| batched visit loop `for _ in 0..total_visits { visit() }` | 9.8-17.8 % | 609 samples for the `visit` frame alone; 1,104 (17.8 %) once the inlined charge path is included (panel measurement); **includes** the mutex leaves below |
| mutex/thread/TLS apparatus | ~11.6 % | 917 mutex leaves minus ~190 that are inside libsqlite3 |
| per-query node reads (`BtreeTableMoveto`/`VdbeExec`) | ~5.3 % | outside rerank |
| setup (anchor, guard, generation, descriptor) | ~4.5 % | `MutationGuard` 2.9 % + descriptor JSON 0.7 % + anchor/generation ~0.7 % |
| allocator | ~2.9 % | per-batch `hints`/`adj`/`neighbors` vectors |
| client and SQL dispatch (Python, `sqlite3_step`) | ~7 % | outside the extension entirely |

### 2.2 Filtered u50, 10k-id literal list (6,446 samples)

| Block | Share |
|---|---:|
| SQLite ephemeral index build (`OpenEphemeral`+`IdxInsert`, all branches) | 43.1 % |
| our `vtab_in_first/next` iteration + `RowidSet` collect | 12.1 % |
| graph traversal (`search_candidates`) | 25.0 % |
| rerank | 6.4 % |
| other (client, VDBE, pager, alloc) | 12.9 % |

The first two rows are the components of **filter transfer: 55.2 %**; all five rows sum to 100 %.

The transfer share is larger than v1 reported, not smaller. `RowidSet::from_in_rowids` does **not**
sort this input: SQLite's ephemeral index hands rowids over ascending, so the set is built by one
append per id ([`virtual_table.rs:964-1001`](<../../vectorlite/src/virtual_table.rs#L964-L1001>)).
The 12.1 % is therefore vtab-in iteration and collection, not sorting — which caps what a denser set
representation can recover.

### 2.3 Two corrections that matter for the plan

- **`pread` is rerank pager I/O.** All 437 `pread` samples sit under
  `rerank -> Statement::step -> BtreeTableMoveto -> readDbPage -> pread`; that is 34 % of rerank and
  7 % of the query, on a rotating-vector profile with `cache_size=-2000` against an 18.2 MiB file.
  v1 ruled the pager out on the basis of a *fixed-vector* cell whose working set fits the cache.
  Section 3 P4 accounts for this.
- **The subquery form also builds the ephemeral index.** `rowid IN (SELECT ...)` compiles to 28
  opcodes only because the same `OpenEphemeral`+`IdxInsert` sits inside a loop; verified by
  `EXPLAIN` on both forms. v1's "SQLite streams a coroutine" explanation is **withdrawn**; the
  conclusion (temp-tables cannot win, 0.7964 vs 0.7438 ms) stands, now for the right reason.

## 3. Plan

Each item states its measured basis, what it buys, and the invariant it must not break.

### P1 - Batch the visit charge (safe, largest single win)

**Basis.** `expand_neighbors` charges visits one at a time:
`for _ in 0..total_visits { self.context.visit() }`
([`diskann_core.rs:1093`](<../../vectorlite/src/diskann_core.rs#L1093>)), and `visit()` takes two lock
acquisitions per visit (`check()` then the counter lock). That loop is 9.8-17.8 % of unfiltered CPU.
**Change.** Add `visit_n(n)` that validates once and charges `n` under one lock, preserving the exact
fatal/limit ordering: if the batch cannot fit, report the same `SQLITE_TOOBIG` at the same boundary.
`expand_neighbors` already caps the batch by `remaining_visits()/2`, so the accounting stays exact.
**Deliberately excluded:** dropping `thread::current().id()` (it breaks the `wrong_thread` test and
redefines an unsafe-proof obligation for ~0.1 %), and hoisting the `ACTIVE` busy flag (it is the
reentrancy guard the safety comment at `diskann_core.rs:600-604` depends on).
**Risk.** Low. No unsafe changes; visit totals and error codes must be re-asserted by the existing
count tests.

### P2 - Carry the filter set as one packed blob (the filtered-query fix)

**Basis.** 55.2 % of a filtered query is transfer, and it is per *element*, not per query: SQLite
issues one `IdxInsert` per id before `xFilter` runs (`EXPLAIN` shows 30,021 opcodes for a 10k-id
list). Measured natively at **56-60 ns/id warm** and ~122-145 ns/id on the accepted Linux host, so a
50k-id filter costs 3-6 ms before any search. Both backends pay it: `RowidSet` is built in
`xFilter` before HNSW or DiskANN dispatch.
**Change.** Add a second, non-`IN` channel: a packed little-endian rowid blob delivered with the
knn parameters (candidate mechanisms: a hidden `filter BLOB HIDDEN` column accepting an EQ
constraint; or a dedicated scalar returning a blob that the planner passes through). One
`memcpy`-speed decode per query replaces the ephemeral build plus 10k-50k FFI iterations, and the
set then feeds the existing `RowidSet`/`filter_bytes` accounting unchanged.
**Do not** build a connection-scoped integer handle registry as v1 proposed: it adds a lifetime,
leak/invalidation and snapshot-staleness surface for no benefit over a blob, and it would not help
HNSW.
**Risk.** Medium: new SQL surface (design spike first), plus authorizer/defensive-mode review. A
dense bitmap or interval representation is a later refinement and, on its own, only addresses the
12.1 % collection share — do not ship it as the main fix.

### P3 - Remove the three setup costs that are actually there

**Basis.** From the profile: `MutationGuard::capture`+`verify` **2.9 %** (two `sqlite_schema` scans
per query, each opening an ephemeral NOCASE B-tree), `validate_descriptor` **0.7 %**
(`serde_json::from_slice` into a `BTreeMap` on every query), and an **unpooled `read_root`
prepare/finalize on every exact-route query**.
**Change.** (1) Use the fast path already proven by `lazy_mutation_guard`: `total_changes()` plus
`PRAGMA schema_version`, falling back to the 10-table stamp when `schema_version` moves.
(2) Keep the canonical descriptor bytes on `DiskAnnTable` and short-circuit on byte equality,
falling back to the JSON parse on mismatch. (3) Pool the root reader for the exact route.
**Withdrawn from v1:** fusing the anchor with generation/retired reads — that moves those reads
*before* the mutation-stamp capture and violates the D3 rule it claimed to preserve — and skipping
`PRAGMA data_version`/`schema_version`, which is already implemented
([`query.rs:4221`](<../../vectorlite/src/diskann_deferred/query.rs#L4221>)) and on warm queries *is* the
navigation-cache key.
**Risk.** Low-medium: the guard fast path must keep identical fail-closed behaviour under schema
drift; the descriptor shortcut needs a test that a mismatched descriptor still parses and rejects.

### P4 - Batch the per-candidate point reads (revive roadmap Phase 1B)

**Basis.** Rerank is 20.6 % of an unfiltered L=100 query and issues one three-table statement per
candidate; the filtered exact route issues one statement per rowid
([`exact`](<../../vectorlite/src/diskann_deferred/query.rs#L3863>)). Marginal cost is 1.53 us per added
rerank candidate and ~1.35-2.3 us per exact-route id.
**Change.** Replace both loops with a shape-stable fixed-width `IN (?1,...,?K)` chunk (K = 16-20),
reset/bound once per chunk with one step loop, delivered in caller order.
**Do not use `json_each`** (v1's proposal): it is absent under `SQLITE_OMIT_JSON`, an authorizer may
reject the eponymous table, and the rerank shortfall fallback can call `exact()` with 50,000+ ids,
where a single unchunked array would blow the query's byte budget.
**Contracts to preserve.** The rerank must still fail closed on a missing or duplicate candidate and
authenticate *every* runner-up before truncation; the exact route must still return empty for
deleted, absent or unpublished rowids and must still charge one owner visit per probed id; the
bounded BLOB guard, canonical interval/current checks and the lazy-projection entry identity are
unchanged.
**Expected.** The reducible part is VDBE entry, reset, bind and per-row column resolution:
12-18 us of a 0.19 ms query when the pager is warm (6-9 %). Do **not** promise v1's "50-60 % off the
exact route": at `cache_size=-2000` roughly 0.46 ms of the 1.15 ms 512-id cell is `pread`, which
batching cannot remove.
**Risk.** Medium: the retained-statement pool keys by shape (`READER_SHAPES = 5`, thirteen
`QSLOT_*` slots); a fixed-width chunk needs a new bounded shape plus a scalar fallback, and
`prepares + retained_before = finalizes + retained_after` must still hold.

### P5 - Route selection, only after P4, with a recall floor

**Basis.** On this fixture the 512-id exact route costs 1.15 ms while the graph route at 600 ids
costs 0.32 ms — but those cells are not matched: `adaptive_filter_l` doubles L to 200 at 600 ids
because `eligible/ids = 33` falls in the 25-49 bucket, which is why 600 ids (0.32 ms) is *slower*
than 1,000 ids (0.22 ms) at L=100. The 512 constant is also deliberately recall-favouring: the
accepted run measured 512 exact at recall 1.0000 against 513 graph at 0.9505.
**Change.** If this is pursued at all: a static recalibration or explicit user choice, costing the
adaptive L and the `max_visits` headroom as inputs, and refusing to switch to the graph route below
a selectivity floor regardless of measured latency. A last-observed-latency model is rejected —
identical SQL and snapshots must not return different rows warm versus cold.
**Status.** Deferred. It cannot be calibrated until P4 changes the exact route's per-row cost, and
it needs paired same-id cells at equal effective L on the 100k/500k fixtures.

### P6 - Small, additive wins

| Item | Basis | Expected |
|---|---|---:|
| Stack `hints: [Option<u64>; 32]` in `score_vectors_batch` | per-batch `Vec` allocation | ~1 % |
| Skip `sim_cache = self.cache.clone()` when the stamp is `None` | cache is inert on queries | <1 % |
| Skip the O(degree^2) duplicate scan when the adjacency came from `NavCache` (already validated at admission) | re-validation per expansion | 1-2 % |

Not included: removing the `current` join from `rerank_point_sql_for` (it is the D10 current-mapping
check that catches re-inserted rowids; ~1 % and a real correctness loss), or moving `results` onto
`DiskAnnTable` (the buffer is owned by each SQLite cursor; multi-cursor safety).

### P7 - Not addressable in this repository

About 29-34 % of unfiltered CPU is the pinned `diskann` 0.60.0 crate: the `inline_filter_search`
loop body (~10 %), the `Neighbor` sort (~8.4 %), the priority queue (~4.6 %) and the `NotInMut`
predicate (~5.7 %). Vendoring or patching is forbidden, so only `degree` / `search_list_size`
choices can move it. This caps any repo-side speedup at roughly two thirds of current CPU.

### Withdrawn from v1

| v1 item | Why |
|---|---|
| S3.1 fusing anchor + generation + retired reads | reads the generation *before* the mutation-stamp capture; breaks D3 |
| S3.2 skipping version pragmas | already implemented; on warm queries they key the nav cache |
| S4.1 dropping the thread check | breaks a pinned test and an unsafe-proof obligation for ~0.1 % |
| S4.3 hoisting the `ACTIVE` busy flag | removes the reentrancy guard the unsafe block relies on |
| S4.4 enabling `DistanceCache` on queries | a hit would skip miss-side visits and the top-R collector, breaking the pinned owner-visit identity |
| S6 dropping the `current` join | D10 correctness for ~1 % |
| "Pager settings have no effect" | fixed-vector artefact; rotating queries are 3.1x slower at 20k and 6.5x at 100k with a small cache |
| Intercept decomposition / cross-host projection | arithmetic over mismatched cells; see 1.1 and 1.4 |

## 4. Alternatives considered

| Candidate | Verdict |
|---|---|
| Temp table / `rowid IN (SELECT ...)` for the filter | No win, now with the correct reason: both forms build the same ephemeral index; the subquery merely loops instead of unrolling (0.7438 vs 0.7964 ms at 10k ids, and the accepted 2026-12-08 run saw 32.7 vs 38.0 ms at SIFT-500k u50). |
| Dense bitmap for `RowidSet` | Only the 12.1 % collection share and the per-candidate `contains`; does nothing for the 43.1 % ephemeral build. A later refinement, not the fix. |
| HNSW unaffected | Wrong: `RowidSet` is built in `xFilter` before backend dispatch, so filtered HNSW pays the same toll. Its search itself is one native `vl_hnsw_search` call with no per-query SQL. |
| Documenting pager/mmap settings | Reclassified from "no effect" to **first-class guidance**: 3.1x at 20k and 6.5x at 100k with a small pager against a rotating workload. Worth a doc note independent of any code change. |
| Patching the `diskann` crate | Forbidden by project policy; see P7. |

## 5. Open questions and the experiments that would settle them

1. **The per-id filter constant on the accepted host.** The Linux 122-145 ns/id figure is derived
   from stored cells, not measured. One `rowid IN (all rowids)` cell at k=10 on SIFT-100k with
   rotating queries would pin it natively, and it is the same cell that settles whether transfer is
   55 % or 95 % of a u50 query there.
2. **Whether the 17.8 % visit-loop share converts to wall time.** The share is CPU samples inside
   one loop; a `visit_n` prototype measured on the same harness is the only way to know.
3. **P2's SQL surface.** Hidden column versus a dedicated scalar, and how the set interacts with
   `filter_bytes`, `diskann_in_limit`, signed/negative rowids and the exact route's iteration order.
   This needs a design spike before implementation.
4. **Rotating-vector baselines on 500k.** Every number here is 20k/100k; the slab-miss regime where
   the navigation cache overflows is untouched by this document.

## 6. Reproduction

Scripts and raw artefacts are in the gitignored `build/bench-now/`:
`make_db.py`, `exp2.py` (pager x rotation x full-corpus IN), `partition.py` (disjoint profile
partition), `bench.py`, `profile.py`, `lsweep.py`, `subquery_ops.py`, plus
`sample-unfiltered.txt` / `sample-filtered.txt` and the build and test logs.

```bash
cd build/bench-now
./venv/bin/python make_db.py "$PWD/med100k.db" 100000 128
./venv/bin/python exp2.py med100k.db 100000        # pager x rotation x full-corpus IN
./venv/bin/python partition.py sample-unfiltered.txt sample-filtered.txt
(python3 profile.py med100k.db 14 unfiltered 100000 > prof.log 2>&1 &)
sleep 3; sample "$(head -1 prof.log)" 8 -file sample-unfiltered.txt
```

## 7. What the panel review changed

Three independent reviewers (`gpt-6.2-sol` xhigh, `gemini-4-neon` xhigh, `glm-5.3` max) reviewed
v1 read-only; verdicts were 2:1 "not sound" versus "sound with fixes". Their converged defects, all
confirmed here before this rewrite:

1. §2.2 published inclusive counts as disjoint shares and double-counted the filter (fixed in §2).
2. §2.1/§2.2 divided an 8 s sampling window by a 14 s query count, so the per-query microsecond
   headers were invalid (headers removed; shares kept).
3. §1.1's intercept exceeded the measured L=10 total, so the three-way decomposition was
   unsupportable (withdrawn; slope kept).
4. §1.2's `rowid = -1` cell executes no SQL reads and skips the graph route's setup (corrected in 1.3).
5. `RowidSet` does not sort ascending input, and the subquery form does build the ephemeral index
   (both verified here and corrected in 1.4 and 2.3).
6. S3.1 violated D3 and S3.2 was already implemented (withdrawn; replaced by P3).
7. S4's large win is the visit loop alone; the other three parts weaken the unsafe boundary or break
   visit accounting (P1 keeps only the safe part).
8. S2's handle registry is worse than carrying a blob, and a bitmap cannot deliver the filtered win
   (rewritten as P2).
9. S5's residency story conflated the 2026-12-08 SIFT-500k slab misses with the 2026-12-07
   SIFT-100k cell, and `adaptive_filter_l` explains the 600-id dip (rewritten and deferred as P5).
10. S7 understated the unaddressable upstream share (13 % in v1, 29-34 % here).

One point the reviewers left open is now measured: the native full-corpus `IN` cell (§1.4) puts the
per-id constant at 56-60 ns warm on this host, independent of corpus size.

### Limitations

- One host, one Release build, two fixtures; no 500k or overflow regime, no churn, no SQ4/PQ.
- Profile shares come from an 8 s window on a rotating workload; they are proportions, not wall time.
- P2 and P5 are proposals with design questions still open (see §5); none of P1-P7 has been
  implemented, so every "expected" figure is an estimate derived from the measured components.
