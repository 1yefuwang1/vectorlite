# Further DiskANN Search Performance Improvements (Post-Format 5)

Date: 2026-11-25 (Asia/Shanghai)
Status: Investigation complete; phased roadmap ready for scope selection and review before implementation.
Baseline commit: `39a9669f9935a5f730021afd096fb0994585d8db` (`main`, Format 5 lean layout).

## 1. Context and Objective

Format 5 ([2026-11-18 — DiskANN knn query latency (Format 5)](<../2026-11-18-knn-search-performance/plan.md>)) eliminated per-neighbor 3-table identity joins and delivered a **2.51×–2.95×** speedup on `10,000 × 128D` and **2.08×–2.44×** on `10,000 × 768D`, bringing `10k × 128D` WAL/FULL p50 latency to **~0.77 ms (L=10)**, **~2.17 ms (L=50)**, and **~3.49–3.64 ms (L=100)** (and **~1.00 / 3.05 / 5.11 ms** at `10k × 768D`).

This investigation profiles the current Format-5 release build, quantifies where the remaining latency goes, and lays out concrete optimization phases—from zero-schema-change quick wins through Format-6 storage/quantization changes and bounded navigation caching.

## 2. Measured Baseline and Bottleneck Breakdown

### 2.1 Environment and Probe Inputs

- Host: Apple M4 (`arm64`, macOS), local release artifact `build/release/vectorlite/vectorlite.dylib` and debug artifact `build/dev/vectorlite/vectorlite.dylib`.
- Existing Format-5 database: `10,000 × 128D` L2, WAL mode, `page_size=4096`, default `cache_size=-2000` (~2 MiB / ~500 pages), `mmap_size=0`, `degree=32` (32 neighbors per node, 512 B adjacency blobs).
  - `dbstat`: `v_diskann_graph_nodes` = **1,433 pages** (1,251 leaf, **181 internal**, 1 overflow = 5.87 MB); `v_diskann_entries` = **1,433 pages** (1,429 leaf, **4 internal**, 0 overflow = 5.87 MB). Combined hot working set = **11.74 MB (~2,866 pages)**.
- End-to-end latency on `10k × 128D` (`k=10`, 100 queries, Python host):
  - Default (`cache_size=-2000`, `mmap=0`): **L=10 0.762 ms**, **L=50 2.175 ms**, **L=100 3.486 ms** (native C host: **0.971 ms** L=10, **3.86–4.36 ms** L=100).
  - `PRAGMA cache_size=-16384` (16 MiB, `mmap=0`): **L=10 0.603 ms**, **L=50 1.566 ms**, **L=100 2.923 ms**.
  - `PRAGMA mmap_size=268435456` (default 2 MiB cache): **L=10 0.636 ms**, **L=50 1.652 ms**, **L=100 2.490 ms**.
- Synthetic `10k × 768D` (3,072 B vectors) and alternative-layout databases were created in `/tmp` for isolated native C SQLite microbenchmarks.

### 2.2 Per-Query Operation Counts (Debug Counters, 20-Query Median, `10k × 128D`)

| Operation | L=10 | L=50 | L=100 | Source |
|---|---:|---:|---:|---|
| `NodeExpand` (`graph_nodes` point read) | 15.5 | 54.0 | 102.0 | [query.rs:2737-2773](<../../vectorlite/src/diskann_deferred/query.rs#L2737-L2773>) |
| `NodeScore` (`entries` point read, 1-by-1) | **461.0** | **1,437.0** | **2,420.0** | [query.rs:2239-2284](<../../vectorlite/src/diskann_deferred/query.rs#L2239-L2284>) |
| `NodeIdentity` (`post_process` decision reads) | 13.0 | 53.0 | 103.0 | [diskann_core.rs:1499-1511](<../../vectorlite/src/diskann_core.rs#L1499-L1511>) |
| `ExactPoint` projection reads (even for `SELECT rowid`) | 10.0 | 10.0 | 10.0 | [virtual_table.rs:753-755](<../../vectorlite/src/virtual_table.rs#L753-L755>) |
| `Setup` reads (meta, gen, root, retired count, 2× shadow stamp, etc.) | 9.0 | 9.0 | 9.0 | [query.rs:2861-2886](<../../vectorlite/src/diskann_deferred/query.rs#L2861-L2886>) |
| `prepare_v2` calls per query | 12.0 | 12.0 | 12.0 | [query.rs:1987-2002](<../../vectorlite/src/diskann_deferred/query.rs#L1987-L2002>) |
| Unvisited neighbors per expansion (batch size median / mean) | 30.0 / 29.7 | 27.0 / 26.5 | 24.0 / 23.5 | Traversal trace on `bf.sqlite` |
| Distinct `entries` leaf pages touched per query (out of 1,429) | 356 | 936 | 1,222 | Traversal trace on `bf.sqlite` |

### 2.3 CPU Profile (`sample` on Release Build, `10k × 128D`, Native C Host)

| Component | L=100 (2 MiB cache) | L=100 (32 MiB cache) | L=10 (2 MiB cache) | Root Cause |
|---|---:|---:|---:|---|
| **`NodeScore` (`with_vectors_batch` → `entry_score_read`)** | **66.7%** | **64.8%** | **61.4%** | 2,420 / 461 individual SQL executions |
| ↳ Pager `pread` / B-tree lookup (`sqlite3BtreeTableMoveto`) | **23.0%** | **10.1%** | **21.0%** | 11.74 MB working set thrashes 2 MiB cache |
| ↳ **`Readers::note_read` → `sqlite3_stmt_status(MEMUSED)`** | **12.8%** | **15.5%** | **10.8%** | Walks VDBE opcode/malloc allocations after **every row** |
| ↳ SQLite VDBE step/halt/CASE/`sqlite3VdbeMemGrow`/`column_*` | **~25%** | **~33%** | **~24%** | 1-by-1 reset/step/drain + double-`CASE` projection |
| ↳ Rust decode/finite check (`with_decoded_vector`) + Highway L2 | **~2.5%** | **~4.2%** | **~2.8%** | Highway L2 alone is **~0.4%** (~8 ns × 2,420 ≈ 20 µs) |
| **`NodeExpand` (`neighbors`)** | **5.4%** | **3.6%** | **3.8%** | `WITHOUT ROWID` 512 B adjacency seeks |
| **`post_process` `NodeIdentity` reads** | **3.4%** | **2.1%** | **~1%** | Evaluates `decision()` for all `L` candidates, not `k` |
| **Per-query `prepare_v2` + setup + 2× `ShadowStamp`** | **~4.5%** | **~3.0%** | **~11.5%** | 12 prepares + 2 catalog scans every query |
| **Mandatory `ExactPoint` projection (3-table join × `k`)** | **~1.5%** | **~1.2%** | **~3.6%** | `colUsed & 1` always set by `knn_search(embedding, ...)` |

**Core diagnosis:** SIMD distance evaluation is **<1%** of query latency. Roughly **95%** of runtime is split across three layers:
1. Per-row `MEMUSED` introspection (**11%–16%**).
2. One-row-at-a-time SQL VDBE execution, double-`CASE` guards, eager statement preparation, over-eager `L`-sized post-processing, and unused vector projection (**~35%–45%**).
3. SQLite 2 MiB page-cache thrashing across 11.74 MB (128D) to 46 MB (768D) of randomly accessed full-precision `entries` and `WITHOUT ROWID` `graph_nodes` pages (**~23%–35%+**, dominating even further on 768D and larger datasets).

### 2.4 Isolated Native C Microbenchmarks (Anchored Read Transaction)

| Primitive (random IDs on 10k rows) | 2 MiB cache | 16 MiB cache | Notes |
|---|---:|---:|---|
| `stmt_status(MEMUSED)` vs `stmt_status(REPREPARE)` | 0.191 µs vs **0.003 µs** | — | 60× cheaper |
| 128D `NodeScore` 1×1 (+ `MEMUSED`, double-`CASE`, current) | 1.125 µs/row | 0.561 µs/row | Current path |
| 128D `NodeScore` 1×1 (`REPREPARE`-only, double-`CASE`) | 0.768 µs/row | 0.450 µs/row | −20% to −32% |
| 128D `NodeScore` **IN-32** (double-`CASE`) | 0.743 µs/row | 0.451 µs/row | Batched sorted seeks |
| 128D `NodeScore` **IN-32** (single-`CASE`) | **0.623 µs/row** | **0.369 µs/row** | −34% to −45% vs current |
| 128D `NodeScore` **IN-32** (bare SQL) | 0.593 µs/row | 0.327 µs/row | Reference lower bound for SQL |
| 128D `sqlite3_blob_reopen` + `blob_read` (512 B, block-32 sorted) | **0.432–0.578 µs/row** | **0.165–0.181 µs/row** | Bypasses VDBE completely |
| 768D `NodeScore` 1×1 (+ `MEMUSED`, current) | 1.237 µs/row | — | 3,072 B vectors |
| 768D `NodeScore` **IN-32** (single-`CASE`) | 0.898 µs/row | — | −27% |
| 768D `sqlite3_blob_reopen` + `blob_read` (3,072 B) | **0.664 µs/row** | — | −46% |
| Graph expand: `WITHOUT ROWID` 16 B slots (512 B, 1,433 pg, current) | 0.873 µs/row | — | 181 internal pages |
| Graph expand: `WITHOUT ROWID` 8 B slots (256 B) | 0.642 µs/row | — | −26% |
| Graph expand: `INTEGER PRIMARY KEY` 8 B slots (256 B) | 0.498 µs/row | — | −43% |
| Graph expand: `INTEGER PRIMARY KEY` **4 B `u32` slots** (128 B, ~360 pg) | **0.346 µs/row** | — | **2.52× faster**, fits in 2 MiB cache |
| Quantized slab `blob_reopen`: 128D SQ8 (128 B, 334 pg) | **0.108 µs/cand** | — | Fits in 2 MiB cache |
| Quantized slab `blob_reopen`: 128D PQ32 (32 B, 84 pg) | **0.085 µs/cand** | — | 10k full load = **0.016 ms** |
| Quantized slab `blob_reopen`: 768D PQ96 (96 B, 250 pg) | **0.096 µs/cand** | — | 10k full load = **0.041 ms** |
| Quantized slab `blob_reopen`: 768D SQ4 (384 B, 1,000 pg) | 0.392 µs/cand | — | 10k full load = 0.604 ms |
| `ShadowStamp` prep+step+fin vs reused statement | 7.785 µs vs 4.302 µs | — | Called 2× per query |
| Per-query prepare+finalize of 8 query shapes | ~40.4 µs | — | `ExactPoint` 10.8 µs, `ExactUnfiltered` 9.7 µs |

---

## 3. Phased Optimization Plan

### Phase 1: Format-5 Runtime Quick Wins (Zero Schema Change, Bit-Exact Results)

**Goal:** Cut Format-5 query latency by an additional **~1.8×–2.3×** (targeting **~0.35–0.45 ms at L=10** and **~1.5–1.8 ms at L=100** on `10k × 128D`) without changing `FORMAT_VERSION`, shadow schemas, or search recall/order.

#### 1A. Guard `MEMUSED` Re-Measurement with `Statement::reprepares()`
- **Site:** [query.rs:863-881](<../../vectorlite/src/diskann_deferred/query.rs#L863-L881>) (`Readers::note_read`).
- **Change:** Mirror the write path in [diskann_store.rs:436-447](<../../vectorlite/src/diskann_store.rs#L436-L447>). Track `reprepares: [c_int; READER_SHAPES]` and a `sampled_after_first_step: [bool; READER_SHAPES]` flag on `Readers`. Call `Statement::memory_used()` only on the first completed execution (to capture steady-state VDBE register growth for fixed-size vector/adjacency payloads) and whenever `statement.reprepares()` increments (or when `force_demote` is armed in Debug builds).
- **Expected gain:** **~12%–16%** immediate wall-time reduction.
- **Risk / Tests:** Verify that fixed-size `NodeScore` / `NodeExpand` / `NodeIdentity` readers cannot grow `MEMUSED` silently past first execution without a reprepare; keep forced-demote and tight-budget tests passing.

#### 1B. Multi-Row Batched `NodeScore` (`IN (?1..?K)`) + Single-`CASE` Blob Projection
- **Sites:** [query.rs:2239-2284](<../../vectorlite/src/diskann_deferred/query.rs#L2239-L2284>), [query.rs:2725-2736](<../../vectorlite/src/diskann_deferred/query.rs#L2725-L2736>), [codec.rs:53-62](<../../vectorlite/src/diskann_deferred/codec.rs#L53-L62>).
- **Change:**
  - Replace the two-`CASE` `blob_projection` on hot scoring/expansion shapes with single-`CASE` (`CASE WHEN typeof(c)='blob' AND length(c)=N THEN c ELSE NULL END`), cutting 7 VDBE opcodes and eliminating redundant `typeof`/`length` calls per row (as previously validated in [2026-11-11 results.md](<../2026-11-11-sqlite-native-diskann-optimizations/results.md#L33-L35>)).
  - In `PublishedGraph::with_vectors_batch`, resolve the batch's `entry_id`s via `SlotPairs` (falling back to scalar for the frozen root or pair-cache misses) and execute bucketed prepared `WHERE entry_id IN (?1, ..., ?K)` statements (e.g., arities `4, 8, 16, 32`, admitted through the same `ReaderAllowance` cursor with `MEMUSED` metering, falling back cleanly to 1×1 `NodeScore` at tight budgets).
  - Map each returned `entry_id` back to its original `ids` index so `deliver_batch_vector` preserves exact neighbor order and exact visit charges. Validate that every requested `entry_id` returned exactly one row (no missing/duplicate rows) before completing the batch.
- **Expected gain:** **~1.5×–1.7×** speedup on scoring at 128D (~1.3×–1.4× at 768D).
- **Risk / Tests:** Preserve relaxed C1 failure-path contract (fail closed on missing, duplicate, corrupt interval, retired disagreement, or invalid blob; never deliver partial/corrupt results); add unit/C-host tests for batch arities, duplicate-target edge cases, and tight-budget scalar fallback.

#### 1C. Eliminate Unnecessary Vector Projection & Eager Unused Readers
- **Sites:** [virtual_table.rs:623-641](<../../vectorlite/src/virtual_table.rs#L623-L641>), [virtual_table.rs:753-755](<../../vectorlite/src/virtual_table.rs#L753-L755>), [query.rs:731-744](<../../vectorlite/src/diskann_deferred/query.rs#L731-L744>), [query.rs:2998-3007](<../../vectorlite/src/diskann_deferred/query.rs#L2998-L3007>).
- **Change:**
  - Because `WHERE knn_search(embedding, ...)` references column 0, SQLite always sets `info.colUsed & 1`, forcing `x_filter` to prepare `ExactPoint` (~10.8 µs) and execute `k` 3-table joins (~42 µs) even for `SELECT rowid, distance`.
  - Switch `COL_VECTOR` materialization for DiskANN to **lazy projection inside `x_column(COL_VECTOR)`** while `cursor.snapshot_anchor` is open (re-checking `MutationGuard` before returning bytes, and carrying `entry_id` on accepted results so projection reads `entries` directly if `x_column` is actually invoked). Keep budget admission for projected rows when `colUsed & 1 != 0` or document the exact boundary if `ExactPoint` is only prepared on first `x_column(COL_VECTOR)`.
  - Stop eagerly preparing `ExactUnfiltered` (~9.7 µs) in `graph_reader_plan`; prepare it lazily only in the rare `found.len() < count` fallback branch ([query.rs:2986-2988](<../../vectorlite/src/diskann_deferred/query.rs#L2986-L2988>)).
- **Expected gain:** **~60 µs/query** (**~8%–12% at L=10**), plus 2 fewer prepares per query.

#### 1D. `k`-Bounded `SearchOutputBuffer` & Unchurned Unfiltered `Knn` Fast Path
- **Sites:** [diskann_core.rs:1476-1521](<../../vectorlite/src/diskann_core.rs#L1476-L1521>), [diskann_core.rs:1573-1606](<../../vectorlite/src/diskann_core.rs#L1573-L1606>).
- **Change:**
  - Replace the unbounded `Vec<Neighbor<u64>>` passed to `index.search_with` with a fixed-capacity `k`-bounded `SearchOutputBuffer` wrapper whose `size_hint()` returns `Some(k - len)` and whose `push()` returns `BufferState::Full` when `len == k`. This cuts `post_process` `NodeIdentity` decision reads from `L` (100) to `k` (10), eliminating 90 SQL executions at L=100.
  - When `retired == Retired::Empty` and `filter == SearchFilter::None`, evaluate routing to standard `Knn` (`SearchAccessor::expand_beam`) instead of `InlineFilterSearch`, avoiding `matched_results` allocation/sorting and `need_rowid = true` bookkeeping during expansion.
- **Note:** This deliberately reduces owner visit counts (90 fewer decision reads at L=100), so C3 visit-count assertions and `max_visits` boundary tests must be explicitly reconciled if adopted.
- **Expected gain:** **~3%–5% at L=100** (~75–100 µs).

#### 1E. Connection-Scoped Retained Query Readers + Hot-Path Micro-Cleanups
- **Sites:** [diskann_store.rs:289-456](<../../vectorlite/src/diskann_store.rs#L289-L456>), [query.rs:1036-1041](<../../vectorlite/src/diskann_deferred/query.rs#L1036-L1041>), [query.rs:1289-1292](<../../vectorlite/src/diskann_deferred/query.rs#L1289-L1292>), [query.rs:2569-2645](<../../vectorlite/src/diskann_deferred/query.rs#L2569-L2645>), [validated_vector.rs:19-27](<../../vectorlite/src/diskann_core/validated_vector.rs#L19-L27>).
- **Change:**
  - Retain drained read statements (`NodeExpand`, `NodeScore`/`IN-K`, `NodeIdentity`, `ShadowStamp`, `RetiredCount`, `ReadGeneration`) on `DiskAnnTable` alongside `WriterStatements` (mutually exclusive via existing budget release, finalized in `Drop`, guarded by `reprepares()`). Eliminates ~10–11 `prepare_v2` calls per query (~50–70 µs, ~8% at L=10) and reuses `ShadowStamp` across `capture()` and `verify()`.
  - Skip `clear_bindings()` on readers whose integer parameters are unconditionally rebound on every step.
  - Replace `SlotPairs::entry_of` O(degree) linear scan with indexed/direct parallel access during batch expansion.
  - Vectorize or fuse the `!v.is_finite()` pre-scan in `ValidatedVector::new` (~2%–3% warm-cache CPU) with a bitwise SIMD check (or verify IEEE-754 propagation through Highway L2/IP kernels so non-finite values always yield non-finite distance).

---

### Phase 2: Format-6 Compact Storage & Quantized Navigation (Step-Change **8×–20×** Speedup)

**Goal:** Eliminate the 2 MiB SQLite page-cache thrashing wall so `10k × 128D` and `10k × 768D` L=100 queries drop from **3.5–5.1 ms** to **~0.15–0.45 ms** while remaining 100% SQLite-stored, transactional, and returning exact FP32 distances at equal-or-better recall.

#### 2A. Compact `INTEGER PRIMARY KEY` Graph Table (4-Byte `u32` Neighbor IDs)
- **Root cause:** `diskann_graph_nodes` is currently a `WITHOUT ROWID` index B-tree with 16-byte neighbor slots (512 B/row → 1,433 pages, including **181 internal pages**). Meanwhile, `native_local_id` is already bounded to `u32` (`0..=4294967294`, [schema.rs:27](<../../vectorlite/src/diskann_deferred/schema.rs#L27>)).
- **Change:**
  - Store published graph nodes in an `INTEGER PRIMARY KEY` rowid B-tree (keyed by dense monotonic `node_key` or `(generation_id << 32) | native_local_id` / per-generation base offset). Internal page count drops from ~181 to ~4, and `sqlite3_blob_reopen` becomes usable on the table.
  - When paired with quantized navigation indexed by `native_local_id` (2B below), adjacency blobs need only **4-byte `u32` `native_local_id`s** (128 B/row at degree 32 → **~360 pages = 1.4 MB**, 4× smaller, fitting in default 2 MiB cache; **0.346 µs/expand** vs 0.873 µs = **2.52× faster**).
  - Order `native_local_id` in **BFS/cluster order from the medoid** during `index_import_step` so graph neighbors co-locate on the same 4 KiB pages (critical when scaling to 100k–1M+ vectors).

#### 2B. Quantized Navigation Slabs (`diskann-quantization 0.60.0`) + Exact FP32 Top-`R` Rerank
- **Root cause:** Full-precision FP32 traversal reads 2,420 scattered 512 B (128D) or 3,072 B (768D) rows from `diskann_entries` (5.9 MB / 40 MB), causing 60%–95% page-cache misses under default 2 MiB SQLite cache.
- **Change:**
  - Depend directly on the already-pinned `diskann-quantization = "=0.60.0"` crate ([Cargo.lock:265](<../../Cargo.lock#L265>)) during the owned-RAM `vectorlite_index_build` phase to build compact navigation codes for each generation (e.g. **SQ8** for ≤256D, **PQ** or **SQ4 / Spherical(RaBitQ)** for ≥384D, plus a tiny metadata header with quantizer codebook/scales).
  - Persist codes in page-local **~3.8 KiB packed slabs** inside a new `INTEGER PRIMARY KEY` shadow table `<table>_diskann_generation_codes(slab_key INTEGER PRIMARY KEY, generation_id INTEGER NOT NULL, slab_id INTEGER NOT NULL, codes BLOB NOT NULL)` (0 overflow pages: SQLite table B-tree local payload cap is ~4,061 B on 4 KiB pages).
  - At query time:
    1. Navigate the DiskANN graph using quantized codes—either via a single sequential slab load into the operation's `cache_bytes` workspace when `population × code_bytes` fits the budget (**16 µs** to load all 10k PQ32 codes; **41 µs** for 10k 768D PQ96; **65 µs** for 10k 128D SQ8), or via random `sqlite3_blob_reopen` / `sqlite3_blob_read` (**0.085–0.108 µs/candidate**) when the dataset exceeds `cache_bytes`.
    2. Take the top `R` live candidates (e.g., `R = max(2*k, L)` or user-tunable rerank factor) and **rerank them with exact FP32 vectors** read from canonical `diskann_entries` (batched via `IN-32` or `sqlite3_blob_reopen`), preserving exact FP32 distances and canonical corruption detection on every returned row.
- **Measured simulation on `bf.sqlite` (`10k × 128D`, 50 queries):**
  - Exact FP32 recall@10 (L=10 / 50 / 100): `0.320 / 0.708 / 0.866`.
  - **SQ8 + exact FP32 rerank (top 20):** `0.320 / 0.714 / 0.866` — identical recall while cutting FP32 `entries` reads at L=100 from **2,420 → 20 (121× fewer)**!
  - **SQ4 + exact FP32 rerank (top L):** `0.322 / 0.728 / 0.860`.
- **Projected end-to-end latency (`10k × 128D` & `10k × 768D`, L=100, default 2 MiB cache):** **~0.15–0.45 ms** (**8×–20× speedup** vs current Format 5).
- **Contract note:** Quantized navigation changes candidate tie/borderline traversal paths relative to unquantized FP32 traversal (returned distances remain exact FP32). Should be gated on equal-or-better recall@10 rather than bit-identical traversal order (or exposed as a table option, e.g. `quantization=none|sq8|pq`, keeping exact FP32 available).

#### 2C. `sqlite3_blob_reopen` Fast Path for Exact FP32 Scoring / Reranking
- **Fact:** `blob_open`, `blob_reopen`, `blob_read`, `blob_bytes`, and `blob_close` are already generated in [bindings.rs:1900-2175](<../../vectorlite/vectorlite-sqlite-sys/src/bindings.rs#L1900-L2175>) and available in SQLite ≥3.7.4 (far below DiskANN's 3.38 minimum).
- **Change:** Expose safe wrappers in [ffi.rs](<../../vectorlite/src/ffi.rs>) and [sqlite.rs](<../../vectorlite/src/sqlite.rs>) (enforcing lifetime scoping and explicit `blob_close` before `knn()` returns). For exact rerank / unquantized scoring when `entry_id` and retirement status are already known from the generation metadata + `Retired` set, use `sqlite3_blob_reopen(blob, entry_id)` → `sqlite3_blob_bytes(blob) == vector_bytes` → `sqlite3_blob_read(blob, aligned_buf, vector_bytes, 0)`.
- **Measured:** **0.165–0.181 µs/row** warm cache (**3.1×–3.4× faster** than current `NodeScore`), **0.432–0.578 µs/row** at 2 MiB cache (128D), **0.664 µs/row** at 768D.
- **Safety consideration:** `blob_reopen` reads only the `vector` column, not `entries.retired_revision`. Either restrict `blob_reopen` to the quantized-navigation/code-slab tables (keeping SQL `IN-K` validation on the small `R`-sized FP32 rerank set so all D10 row-4 interval checks remain identical!), or explicitly document the authority boundary. Using `blob_reopen` on code slabs + SQL `IN-K` on the tiny top-`R` rerank set gets **both** maximum speed and zero weakening of canonical `entries` validation!

---

### Phase 3: Bounded Non-Authoritative Navigation Cache (Optional — **15×–30×** Warm Speedup)

**Goal:** Utilize the table's existing `cache_bytes` budget (default 64 MiB, currently retaining 0 bytes across queries) to eliminate repeated SQLite reads of immutable generation navigation structures on warm connections, targeting **~0.1–0.2 ms** at L=100.

- **Design:**
  - Retain an optional, connection-local, non-authoritative, `cache_bytes`-bounded cache on `DiskAnnTable` keyed by `(instance_id, published_generation)`, holding **only immutable navigation hints** (quantized code slabs and/or compact adjacency lists).
  - Never cache authoritative return values: on every query, still run `read_metadata` + `MutationGuard` + retired-set check, navigate using the cached hints, and **always read final top-`k` (or top-`R`) exact FP32 vectors, rowids, and interval columns from SQLite** before returning results.
  - Invalidate/evict immediately when `published_generation` or `instance_id` changes, when `MutationGuard` / `total_changes64` / schema stamp moves, or on `release_writer` / `Drop`.
- **Security / D10 trade-off (explicitly flagged):** Direct unsupported `sqlite3_blob_write` tampering on cached navigation slabs does not bump `total_changes64` ([2026-11-11 results.md](<../2026-11-11-sqlite-native-diskann-optimizations/results.md#L41-L43>)). Because final top-`k` rowids, eligibility, and exact FP32 distances are still read and validated fresh from SQLite, stale/tampered navigation hints can degrade recall on unsupported shadow writes but can **never** fabricate invalid rowids, retired rows, or corrupt distances. Decide explicitly before implementing whether to make this opt-in or default.

---

## 4. User-Facing Guidance (Zero Code Change)

Even before any code change, documenting two SQLite PRAGMAs in [doc/diskann.md](<../../doc/diskann.md>) yields an immediate **25%–30% speedup** on datasets exceeding 2 MiB:
- `PRAGMA mmap_size = 268435456;` (drops `10k × 128D` L=100 from 3.49 ms → **2.49 ms** even with default 2 MiB `cache_size`).
- `PRAGMA cache_size = -16384;` (16 MiB+ pager cache, drops L=10 from 0.76 ms → **0.60 ms** and L=50 from 2.18 ms → **1.57 ms**).

---

## 5. Summary Matrix and Recommended Execution Order

| Phase / Item | Format Change | Bit-Exact Traversal? | Est. Speedup (10k×128D L=100) | Est. Speedup (10k×768D L=100) | Effort |
|---|---|---|---|---|---|
| **1A** `reprepares()`-guarded `MEMUSED` | None | Yes | 1.15× | 1.10× | Trivial |
| **1B** `IN-32` batched `NodeScore` + single-`CASE` | None | Yes (relaxed C1) | 1.5×–1.7× | 1.3×–1.4× | Low–Med |
| **1C** Lazy `x_column` projection + lazy `ExactUnfiltered` | None | Yes | 1.05× (1.15× L=10) | 1.05× (1.15× L=10) | Low |
| **1D** `k`-bounded `SearchOutputBuffer` + unchurned `Knn` | None | Yes (fewer visits) | 1.05× | 1.04× | Low |
| **1E** Retained query readers + micro-cleanups | None | Yes | 1.05× (1.12× L=10) | 1.04× | Low–Med |
| **Phase 1 Combined** | **None (Format 5)** | **Yes** | **~1.8×–2.3× (~1.5–1.8 ms)** | **~1.5×–1.8× (~2.8–3.3 ms)** | **Medium** |
| **2A** Compact `INTEGER PRIMARY KEY` 4B-ID graph + BFS order | Format 6 | Yes (w/o quant) | 1.2×–1.4× (on top of P1) | 1.1×–1.2× | Medium |
| **2B+2C** Quantized slabs (`diskann-quantization`) + `blob_reopen` + exact FP32 rerank | Format 6 | Equal recall, exact FP32 dists | **8×–15× (~0.2–0.4 ms)** | **10×–20× (~0.3–0.5 ms)** | High |
| **Phase 3** Bounded non-authoritative navigation cache | None / Format 6 | Equal recall, exact SQLite top-`k` | **15×–30× (~0.1–0.2 ms)** | **15×–25× (~0.2–0.3 ms)** | Med–High |

### Recommended Next Actions

1. **Deliver Phase 1 first** under a `/review-gated-delivery` plan: zero on-disk format break, strict bit-exact result parity on all Format-5 workloads, expected **~2×** additional latency reduction across L=10/50/100.
2. **Design & prototype Phase 2 (Format 6)** next: leverage the already-pinned `diskann-quantization = 0.60.0` crate with page-local ~3.8 KiB code slabs, `INTEGER PRIMARY KEY` 4-byte-ID graph storage, `sqlite3_blob_reopen` slab reads, and SQL `IN-K` exact FP32 top-`R` reranking (with an opt-in or default quantization setting and recall-parity + exact-distance-bit gates across 128D and 768D, plus 100k+ beyond-2 MiB-cache workloads).
3. **Evaluate Phase 3** only if sub-0.2 ms warm-connection latency is needed after Phase 2, keeping exact SQLite top-`k` verification non-negotiable.
