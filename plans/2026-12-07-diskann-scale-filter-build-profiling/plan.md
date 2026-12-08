# DiskANN Scale, Filtered KNN, Churn & Build Profiling Plan

- **Canonical path:** `plans/2026-12-07-diskann-scale-filter-build-profiling/plan.md`
- **Date:** 2026-12-07 (Asia/Shanghai)
- **Status:** Completed — Areas 1–3 measured on Linux (Release timings/RSS/CPU profiles, Debug counters); see [results.md](results.md). No extension source or build manifest was modified.
- **Baseline commit:** `8c9ff7f0d5170179beaf0fc08dd14f18b50d4f1d` (`main`, Format 7 + Phase 4)

---

## 1. Context and Objective

The [2026-11-25 DiskANN search performance roadmap](<../2026-11-25-diskann-search-performance-roadmap/plan.md>) brought warm 10k-vector `quantization=auto` queries down to **0.093–0.242 ms** (`10k × 128D`) and **0.140–0.324 ms** (`10k × 768D`) — already 2×–21× faster than pure in-RAM NumPy brute-force ([doc/diskann.md:1672-1676](<../../doc/diskann.md#L1672-L1676>)). Only two small Phase-1 slices (1B and 1D) remain from that roadmap, offering ~4%–13% marginal gain on default `quantization=auto`.

Before investing in further optimizations, we need empirical evidence on the **real production regimes that 10k synthetic uniform benchmarks never stressed**:

1. **Large-scale search & `cache_bytes` overflow (100k–500k real vectors):** What happens when compact adjacency + quantized slabs exceed the default 64 MiB `cache_bytes` and SQLite's default 2 MiB pager cache, forcing `NavCache` admit-until-full saturation and `LazyMissReader` / `BlobStreaming` disk I/O?
2. **Filtered KNN across selectivities (50% → 0.1%):** How do latency, recall, shortfall fallback, and SQL `NodeIdentity` volume behave under `rowid IN (...)` filters?
3. **Post-churn retired tombstones (1% → 30% churn without rebuild):** How severely do per-query `load_retired` joins and the `MAX_READER_BYTES` fallback cliff hurt serving latency before consolidation?
4. **Build & maintenance pipeline:** Where do wall-clock time and peak RSS go across canonical ingest, `snapshot`, `claim`, owned-RAM `vectorlite_index_build` (medoid, graph insert, prune, BFS relabel, quantizer train/encode), `import`, `validate`, and `publish` at 100k–500k scale?

This is a **measurement-only investigation** producing empirical numbers, CPU `sample` profiles, Debug counter traces, and a prioritized follow-up optimization roadmap in `results.md`. No extension source files are modified by this plan.

---

## 2. Code-Level Hypotheses to Quantify

Static inspection of Format 7 (`main`) surfaces four concrete bottlenecks that should show up sharply once scale, filtering, or churn increases:

### H1. `NavCache` Saturation & Streaming Tail at Beyond-`cache_bytes` Scale
- **Code anchors:** [nav_cache.rs:15-46](<../../vectorlite/src/diskann_deferred/nav_cache.rs#L15-L46>), [query.rs:81-86](<../../vectorlite/src/diskann_deferred/query.rs#L81-L86>), [query.rs:4059-4165](<../../vectorlite/src/diskann_deferred/query.rs#L4059-L4165>), [query.rs:4593-4631](<../../vectorlite/src/diskann_deferred/query.rs#L4593-L4631>).
- **Mechanism:**
  - `NavCache` uses **admit-until-full** with no LRU/LFU replacement and stores both code slabs (`3,840 B + 68 B` overhead) and compact 4-byte adjacency lists (`4 × physical_degree + 68 B` overhead) in one `nav_cap` pool.
  - At `500k × 128D` (`degree=32`, `physical_degree=41`, SQ8): code slabs ≈ **65 MB** and compact adjacency ≈ **114 MB** (**~179 MB total** — ~2.8× the default 64 MiB `cache_bytes`). Early queries can fill `nav_cap` with query-specific leaf nodes/slabs rather than upper-graph hubs, leaving later queries to hit `LazyMissReader` (`sqlite3_blob_reopen` for slabs + SQL `NodeExpand` for adjacency) on every tail hop.
  - Above `MEMOIZED_BULK_THRESHOLD = 1_500_000` (1.5 MB — exceeded by all 100k+ datasets), cold query #1 reads slabs on demand via `blob_reopen`, and `NavRoute::Local` (e.g., inside `SQLITE_TXN_WRITE`) drops to uncached `BlobStreaming` when `total_code_bytes > code_surplus`.
- **What to measure:** Hit/miss ratio of slabs vs adjacency over 200 queries, latency degradation from query #1 → #50 → #200 as `NavCache` saturates, sensitivity to `cache_bytes` (16 MiB / 64 MiB / 256 MiB) and SQLite pager PRAGMAs (`cache_size`, `mmap_size`), and `sample` CPU split between SQLite pager I/O, `blob_reopen`, `NodeExpand`, and `RerankPoint`.

### H2. Filtered KNN Per-Candidate SQL `NodeIdentity` Storm & Crossover Mismatch
- **Code anchors:** [query.rs:3264-3269](<../../vectorlite/src/diskann_deferred/query.rs#L3264-L3269>), [query.rs:4764-4767](<../../vectorlite/src/diskann_deferred/query.rs#L4764-L4767>), [query.rs:6621-6627](<../../vectorlite/src/diskann_deferred/query.rs#L6621-L6627>), [query.rs:6711-6722](<../../vectorlite/src/diskann_deferred/query.rs#L6711-L6722>), [query.rs:7667-7672](<../../vectorlite/src/diskann_deferred/query.rs#L7667-L7672>).
- **Mechanism:**
  - Unfiltered quantized traversal decides liveness purely in RAM via `live_hint` (0 SQL `NodeIdentity` reads).
  - As soon as a `rowid IN (...)` filter has `ids.len() > L` (`filtered_small == false`, [query.rs:7669](<../../vectorlite/src/diskann_deferred/query.rs#L7669>)), **every candidate scored in `score_vectors_batch` ([query.rs:6718](<../../vectorlite/src/diskann_deferred/query.rs#L6718>)) AND checked in `rowid()` ([query.rs:6626](<../../vectorlite/src/diskann_deferred/query.rs#L6626>)) executes a SQL `NodeIdentity` point lookup** just to translate `native_local_id -> public_rowid`.
  - At low selectivity (e.g., `0.5%–2%`, where `ids.len() = 500..2,000 > L`), `InlineFilterSearch` expands deep into the graph issuing thousands of SQL `NodeIdentity` lookups, and may either hit `max_visits = 65,536` (`SQLITE_TOOBIG`) or return `< k` candidates and trigger full `self.exact(query, count, filter)` shortfall fallback ([query.rs:4764-4767](<../../vectorlite/src/diskann_deferred/query.rs#L4764-L4767>)) — paying **both** graph traversal and exact scan.
- **What to measure:** Latency, recall@10, `node_identity` SQL executions, owner visits, `max_visits` failures, and exact-fallback rate across selectivities `100%, 50%, 10%, 5%, 1%, 0.5%, 0.1%` (plus where exact `ExactPoint` scan actually crosses over graph search).

### H3. Post-Churn `load_retired` Join Tax & the `MAX_READER_BYTES` (~20.5k Retired) Cliff
- **Code anchors:** [query.rs:66](<../../vectorlite/src/diskann_deferred/query.rs#L66>), [query.rs:6192](<../../vectorlite/src/diskann_deferred/query.rs#L6192>), [query.rs:6239-6324](<../../vectorlite/src/diskann_deferred/query.rs#L6239-L6324>), [query.rs:7743-7757](<../../vectorlite/src/diskann_deferred/query.rs#L7743-L7757>).
- **Mechanism:**
  - Every query with `retired_count > 0` executes an uncached `LEFT JOIN` over all retired rows (`generation_retired × graph_nodes`) and sorts `native_ids` in RAM ([query.rs:6251-6315](<../../vectorlite/src/diskann_deferred/query.rs#L6251-L6315>)).
  - Worse, `load_retired` is admitted inside `ReaderAllowance`, which is hard-capped at `MAX_READER_BYTES = 256 KiB` ([query.rs:66](<../../vectorlite/src/diskann_deferred/query.rs#L66>)) regardless of `cache_bytes`. At `RETIRED_ROW_BYTES = 12` ([query.rs:6192](<../../vectorlite/src/diskann_deferred/query.rs#L6192>)) plus ~16 KiB statement `MEMUSED`, exceeding **~20,500 retired rows** (just **4.1% churn on 500k**, or **20.5% on 100k**) causes `load_retired` to return `Retired::Unavailable`, setting `graph.fallback = true` ([query.rs:7750-7756](<../../vectorlite/src/diskann_deferred/query.rs#L7750-L7756>)) — **evicting `NavCache` and `QueryStatements`, disabling quantization, and dropping onto unquantized 3-table scalar SQL**.
- **What to measure:** Warm query latency and Debug counters at `0%, 1%, 5%, 10%, 20%, 25%` churn on 100k and `0%, 1%, 3%, 5%` churn on 500k, directly pinning both the linear `load_retired` scan tax and the exact `Retired::Unavailable` cliff.

### H4. Single-Threaded Build, 2× Relabel RAM Spike & Maintenance Staging Overhead
- **Code anchors:** [diskann_build.rs:202](<../../vectorlite/src/diskann_build.rs#L202>), [diskann_build.rs:1185-1329](<../../vectorlite/src/diskann_build.rs#L1185-L1329>), [diskann_deferred/import.rs](<../../vectorlite/src/diskann_deferred/import.rs>).
- **Mechanism:**
  - `workers` is hard-locked to `1` ([diskann_build.rs:202](<../../vectorlite/src/diskann_build.rs#L202>)): medoid selection, sequential `index.insert`, `prune_range`, neighbor extraction/verification, `bfs_relabel`, and `train_and_encode` (`Parallelism::Sequential`) all run on 1 core of a 10-core M4.
  - During relabeling ([diskann_build.rs:1295-1299](<../../vectorlite/src/diskann_build.rs#L1295-L1299>)), a full second `population × dim` `Vec<f32>` (`ordered`) is allocated alongside `input`, doubling raw-vector RAM peak (512 MB at 500k×128D; 614 MB at 100k×768D).
  - Bounded maintenance steps (`snapshot`, `import`, `validate`) pay per-step schema validation (37 catalog scans) + B-tree page splits + SHA-256 hashing; step size (`max_records`) sensitivity is unmeasured at 100k–500k scale.
- **What to measure:** Sub-stage wall times (`medoid`, `insert`, `prune`, `extract`, `bfs_relabel`, `train_and_encode`, `topology_digest/validate`) via `sample` + `vectorlite_index_build` JSON stats, peak `ru_maxrss`, `dbstat` per shadow table, and `import`/`validate` throughput across step sizes (`max_records ∈ {256, 2048, 8192}`).

---

## 3. Real Datasets & Footprint Math

All downloads and derived `.npy` / `.sqlite` fixtures live strictly inside gitignored `build/benchmarks/datasets/` and `build/benchmarks/profile-20261207/`. **No datasets are downloaded during planning.**

| Dataset | Source (public HTTPS, verified HTTP 200) | Download Size | Sliced Corpus | Metric & Auto Quantizer | Raw FP32 Vectors | Est. Nav Set (Codes + 4B Adj @ `deg=32`) |
|---|---|---:|---|---|---:|---:|
| **SIFT-100k** | `https://ann-benchmarks.com/sift-128-euclidean.hdf5` (first 100k train + 200 test) | 500.8 MB (shared) | `100,000 × 128D` | L2, **SQ8** | 51.2 MB | **~36 MB** (13 MB codes + 23 MB adj; fits 64 MiB, overflows 16 MiB) |
| **SIFT-500k** | Same HDF5 (first 500k train + 200 test) | (shared) | `500,000 × 128D` | L2, **SQ8** | 256.0 MB | **~179 MB** (65 MB codes + 114 MB adj; **overflows default 64 MiB by 2.8×**) |
| **ArXiv-100k** | `Qdrant/arxiv-titles-instructorxl-embeddings` (`part-00` + `part-01` parquet) | 303.4 MB (2 × 151.7 MB) | `100,000 × 768D` | Cosine, **SQ4** | 307.2 MB | **~62 MB** (39 MB codes + 23 MB adj; edge of 64 MiB, overflows 16/32 MiB) |

### Ground-Truth & Filter Preparation
- Convert HDF5 / Parquet once via `uv run --with h5py --with pyarrow --with numpy` into compact `.npy` arrays (leaving `.venv` untouched).
- Compute exact float32 brute-force top-10 ground truth for all 200 held-out queries on each corpus (SIFT-100k, SIFT-500k, ArXiv-100k) — note SIFT's bundled HDF5 ground truth is over the full 1M set, so sliced 100k/500k ground truth must be recomputed via NumPy/hnswlib `BFIndex` on the exact slice.
- Pre-generate deterministic seeded filter sets (`seed = 20261207`) for both:
  - **Uniform random rowid filters** at selectivities `50%, 10%, 5%, 1%, 0.5%, 0.1%`, and
  - **Clustered / contiguous-range filters** (or real arXiv metadata categories if present in the parquet columns) at `10%` and `1%`, since correlated predicates behave differently from uniform random predicates on proximity graphs.
- Compute exact filtered top-10 ground truth for each filter set so filtered recall@10 is measured accurately.

---

## 4. Experimental Matrix and Measurement Protocol

### Environment & Artifact Hygiene
- **Host:** Apple M4 (10 cores, 16 GiB RAM, macOS `arm64`).
- **Artifacts:** Fresh Release (`build/release/vectorlite/vectorlite.dylib`) for all timing/RSS/`sample` runs, and Debug (`build/dev/vectorlite/vectorlite.dylib`) strictly for `vectorlite_test_*` counter attribution (never timing). Verify Release exports zero `vectorlite_test_` symbols (`nm -gU`).
- **SQLite defaults:** File-backed WAL, `page_size = 4096`, `synchronous = FULL` (for query parity with Phase 4; ingest also measures `synchronous = NORMAL` batched commits to isolate SQL/Rust CPU from `F_FULLFSYNC`), host-default `cache_size = -2000` (2 MiB) and `mmap_size = 0` unless a cell explicitly varies pager PRAGMAs.
- **Query protocol:** `k = 10`, 200 seeded queries, `SELECT rowid, distance` (plus projected `SELECT rowid, embedding, distance` spot-checks). Report **p50, p95, p99**, **Recall@10**, and **Debug counter medians**.

### Area 1 — Build & Maintenance Pipeline
Run on **SIFT-100k**, **SIFT-500k**, and **ArXiv-100k** (`degree = 32, build_list_size = 100, alpha = 1.2, quantization = auto`; plus SIFT-100k with `quantization = sq4|pq|none` and `degree = 64` via Format 7 overrides):

| Measurement | How Collected | Key Questions Answered |
|---|---|---|
| Canonical `INSERT` ingest | Batched 128-row commits under `FULL` and single-tx `NORMAL` | SQL/schema-validation CPU vs `F_FULLFSYNC` share at 100k–500k |
| `prepare`, `snapshot`, `claim` | Wall time + step counts (`max_records ∈ {256, 2048, 8192}`) | Per-step catalog validation & snapshot-map copy cost |
| `vectorlite_index_build` | Returned JSON `stats` (`medoid_time`, `insert_time`, `prune_time`, extract/relabel/quantize) + macOS `sample` (1 ms, Release) | Exact % split across DiskANN `insert`, `prune_range`, `bfs_relabel`, `train_and_encode`, and `topology_digest` |
| Peak RSS & memory budget | Fresh child process per build, `resource.getrusage(RUSAGE_SELF).ru_maxrss` + `memory_budget_bytes` admission floor | Whether the 2× `ordered` copy in `diskann_build.rs:1295` is the peak-RSS bottleneck |
| `import`, `validate`, `publish` | Wall time across `max_records ∈ {256, 2048, 8192}` + `sample` on SIFT-500k | B-tree write amplification vs SHA-256 validation vs step-count overhead |
| Storage footprint | `SELECT name, count(*), sum(pgsize) FROM dbstat GROUP BY name` | Exact MB & page counts per shadow table (`entries`, `graph_nodes`, `generation_codes`, internal vs leaf vs overflow pages) |

### Area 2 — Large-Scale Search & `cache_bytes` Overflow
Run on **SIFT-100k**, **SIFT-500k**, and **ArXiv-100k** at `L ∈ {10, 50, 100, 200}`:

1. **`cache_bytes` sweep (default 2 MiB SQLite cache, `mmap = 0`):**
   - **SIFT-100k (nav set ~36 MB):** `cache_bytes ∈ {16 MiB (overflow), 64 MiB (fits)}`.
   - **SIFT-500k (nav set ~179 MB):** `cache_bytes ∈ {16 MiB (heavy overflow), 64 MiB (default overflow), 256 MiB (fits)}`.
   - **ArXiv-100k (nav set ~62 MB):** `cache_bytes ∈ {16 MiB (overflow), 32 MiB (partial), 64 MiB (edge), 128 MiB (fits)}`.
2. **Cold vs. Warm vs. Saturated trajectory:** Record per-query latency and Debug `nav_cache_bytes`, `slab_hits/misses`, `adj_hits/misses`, `code_slab_blob_reads`, `node_expand`, `rerank_reads` across queries #1, #2..#50 (warming), and #51..#200 (post-saturation) to test H1 (whether admit-until-full traps cold leaves).
3. **SQLite pager sensitivity under overflow (SIFT-500k @ `cache_bytes = 64 MiB` & ArXiv-100k @ `16 MiB`):** Compare default (`cache_size=-2000, mmap=0`) vs `mmap_size=536870912` vs `cache_size=-65536` (64 MiB) to separate OS page-cache / `pread` overhead from SQLite B-tree/VDBE overhead.
4. **Quantizer & recall-latency Pareto (SIFT-100k & ArXiv-100k):** Compare `sq8`, `sq4`, `pq`, and `none` (rebuilt in-place via Format 7 overrides) on real embeddings to verify whether `auto`'s SQ8/SQ4 defaults hold recall at 100k–500k scale.
5. **CPU profiling (`sample`):** Capture 1 ms macOS `sample` traces on:
   - SIFT-500k warm `L=100` at `cache_bytes = 64 MiB` (overflowing `NavCache`) vs `256 MiB` (resident), and
   - ArXiv-100k warm `L=100` at `cache_bytes = 16 MiB` (streaming) vs `128 MiB` (resident).

### Area 3 — Filtered KNN & Post-Churn Tombstones

1. **Filtered KNN selectivity sweep** (on **SIFT-100k**, **ArXiv-100k**, and **SIFT-500k** at `L = 50, 100`, `cache_bytes = 64 MiB`):
   - Selectivities: **100% (unfiltered), 50%, 10%, 5%, 1%, 0.5%, 0.1%** (uniform random `rowid IN (...)`) + **10% and 1% clustered/range** filters (and real metadata category filters if available in ArXiv parquet).
   - For each cell, measure **p50/p95**, **Recall@10** (vs exact filtered ground truth), **shortfall / exact-fallback count**, **`max_visits` error count**, and Debug counters (`node_identity`, `expansions`, `rerank_reads`, `exact_unfiltered`, `owner_visit_total`).
   - Also measure a **direct `ExactPoint` scan reference** at each selectivity (forcing exact scan via `L = N` or SQLite point-lookup baseline) to find the **true empirical graph-vs-exact crossover point** vs today's hardcoded `ids.len() <= L`.
   - Capture macOS `sample` on **SIFT-100k 1% selectivity (`L=100`)** to quantify the exact share of `NodeIdentity` SQL lookups vs graph traversal vs `ExactPoint` fallback.
2. **Post-churn retired tombstone sweep** (delete/replace rows without rebuilding):
   - **SIFT-100k:** `0%, 1%, 5%, 10%, 15%, 20%, 22%` churn (bracketing the predicted **~20.5k / 20.5%** `MAX_READER_BYTES` cliff).
   - **SIFT-500k:** `0%, 1%, 3%, 4.5%` churn (bracketing the predicted **~20.5k / 4.1%** `MAX_READER_BYTES` cliff).
   - Measure warm p50/p95, Recall@10 (vs live-only exact ground truth), and Debug counters (`retired_admissions`, `retired_fallbacks`, `fallback_3table`, `nav_cache_hits`, `setup`) to quantify both the per-query `load_retired` scan tax below the cliff and the latency jump across the cliff.

---

## 5. Execution Plan and Artifact Layout

All scripts, datasets, databases, JSON results, and `sample` traces stay in gitignored `build/benchmarks/`:

```text
build/benchmarks/
├── datasets/                          # Downloaded raw files + extracted .npy & ground truth
└── profile-20261207/
    ├── prepare_datasets.py            # Download + convert HDF5/Parquet -> .npy + exact GT
    ├── run_area1_build.py             # Ingest, build, import/validate/publish, RSS, dbstat
    ├── run_area2_scale.py             # Scale, cache_bytes overflow, pager PRAGMAs, quantizers
    ├── run_area3_filter_churn.py      # Filtered KNN selectivity sweep + post-churn cliff
    ├── profile_sample.py              # Automated macOS sample wrapper for hot scenarios
    ├── results/                       # Raw JSON measurements & Debug counter dumps
    └── samples/                       # Raw macOS sample text reports
```

### Execution Sequence (when approved to run)
1. **Step 0 — Artifact & submodule check:** Confirm Release and Debug dylibs match current `HEAD` (if rebuilding after `#67`, ensure `vcpkg` submodule is synced first; otherwise record exact artifact SHA-256 and commit hash).
2. **Step 1 — Dataset download & ground truth:** Fetch SIFT-1M HDF5 + ArXiv shards 0–1 (note: check HuggingFace mirrors if `ann-benchmarks.com` is throttled; allow resumable `curl -C -`), extract `.npy`, and compute exact unfiltered + filtered ground truth.
3. **Step 2 — Area 1 (Build & Maintenance):** Build SIFT-100k, SIFT-500k, and ArXiv-100k SQLite DBs once (reused read-only by Areas 2 & 3), capturing stage timings, `dbstat`, peak RSS, and build/import `sample` traces.
4. **Step 3 — Area 2 (Large-Scale & Overflow):** Run the `cache_bytes`, cold/warm/saturated, pager PRAGMA, and quantizer sweeps + streaming `sample` traces on the built DBs.
5. **Step 4 — Area 3 (Filtered KNN & Churn):** Run selectivity sweeps on read-only DBs, then copy SIFT-100k/500k DBs to scratch files for destructive churn sweeps + `sample` traces.
6. **Step 5 — Synthesis:** Write `plans/2026-12-07-diskann-scale-filter-build-profiling/results.md` with all tables, `sample` breakdowns, and a ranked optimization roadmap for user selection.

---

## 6. Decision Criteria for Follow-Up Optimization Work

Measured results will directly rank which (if any) next DiskANN engineering plans are worth opening under `/review-gated-delivery`:

| Signal in `results.md` | Candidate Follow-Up Optimization |
|---|---|
| **H1 confirmed:** `NavCache` overflow on 500k degrades warm p50 by >3× vs resident and `slab_misses`/`adj_misses` stay high after saturation | **Priority / tiered `NavCache`** (e.g., BFS-tier pinning of upper-graph hubs + LRU/CLOCK replacement for tails, and/or favoring compact code slabs over adjacency or vice versa based on miss cost) |
| **H2 confirmed:** Filtered KNN at 1%–10% selectivity is >5× slower than unfiltered due to `NodeIdentity` SQL reads, or low selectivity hits double-work fallback | **Filtered KNN acceleration:** cached/compact `native_local_id -> public_rowid` lookup (or bitmap pre-projection of filter set onto `native_local_id`s once per query), plus an empirically calibrated `exact_route` crossover threshold |
| **H3 confirmed:** Per-query `load_retired` dominates at 1%–10% churn and/or the `~20.5k` `MAX_READER_BYTES` cliff triggers a >10× fallback regression | **Decoupled / cached retired bitmap:** move retired-set admission out of the 256 KiB `MAX_READER_BYTES` reader cap into a compact `BitVec` (`N / 8` bytes = 62.5 KB for 500k rows regardless of churn %!) cached per `(generation_id, retired_count, total_changes/data_version)` |
| **H4 confirmed:** Single-threaded `insert` + `prune_range` accounts for >75% of 500k/768D build time, or 2× `ordered` vector copy caps buildable corpus size | **Multi-threaded owned-RAM build** (evaluate `workers > 1` in `diskann_build.rs` with deterministic/acceptable-variance guarantees + parallel `train_and_encode`) and/or **in-place permutation** eliminating the 2× `ordered` copy |

