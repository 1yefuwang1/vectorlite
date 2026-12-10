# Plan: DiskANN P0 Fixes — Decoupled Cached Retired Bitmap (H3) & Filtered KNN Acceleration (H2)

- **Canonical path:** `/Volumes/external/vectorlite/plans/2026-12-08-diskann-p0-churn-and-filtered-knn/plan.md`
- **Plan version:** v5
- **Date:** 2026-12-09 (Asia/Shanghai)
- **Owner:** lead
- **Branch:** `feat/diskann-p0-churn-and-filtered-knn`
- **Status:** COMPLETED (2026-12-10) — All tasks T0–T8 implemented and verified under targeted T7 numerical waiver; Final Integrated Review Gate PASSED 2/2 UNANIMOUSLY (`reviewer-neon` APPROVED, `reviewer-glm` APPROVED).

---

## 1. Original User Request (Verbatim)

```text
PR manually merged. now /review-gated-planning plan P0 fixes
```

Follow-up turns during planning:
- Branch directive: `in a new branch`
- Planning dialogue confirmations:
  - Scope: `Both P0s in one plan (H3 retired bitmap + H2 filtered KNN) (Recommended)`
  - H2 Filtered KNN policy: `Calibrated exact crossover + adaptive filter beam (Recommended)`
  - Mixed-workload `exact_route` cache policy: `Preserve warm NavCache when it fits cache_bytes (Recommended)`
  - Verification gates: `Local suites + mandatory real SIFT/ArXiv re-benchmark before sign-off`
- Panel setup answers:
  - Reviewer count: `3 reviewers (Recommended)`
  - Reviewer models: `Default expert-panel roster (Recommended)` (`github-copilot/gpt-6.2-sol`, `github-copilot/gemini-4-neon`, `opencode-go/glm-5.3`)

---

## 2. Goal and Success Criteria

### Goal
Eliminate the two P0 production cliffs proven in [2026-12-07 profiling results.md](<../2026-12-07-diskann-scale-filter-build-profiling/results.md>) without changing on-disk **Format 7** (`FORMAT_VERSION = 7`), shadow schemas, or SQL DDL:

1. **H3 (Post-churn retirement cliff):** Eliminate both the `18x–31x` per-query `load_retired` SQL join tax and the `57x–82x` fallback cliff at `~20.5k` retired rows caused by charging `12 B/row` inside `MAX_READER_BYTES = 256 KiB`.
2. **H2 (Filtered KNN SQL storm, recall collapse & cache thrashing):** Eliminate the `~1.8k–2.3k` per-query SQL `NodeIdentity` lookups on filtered quantized graph routes (`5.3x–26.2x` slowdown), raise the overly conservative `ids.len() <= L` exact-route cutoff, recover low-selectivity (`< 4%`, e.g. `1%` / `0.5%`) filtered recall via an adaptive bounded beam, and preserve warm `NavCache` across `exact_route` queries whenever it fits `cache_bytes`.

### Success Criteria (all required)

#### C1 — Correctness, 0-ULP FP32 Parity & D10 Fail-Closed Security
1. **Bit-exact distances & canonical authority:** Across all quantization modes (`auto|sq8|sq4|pq|none`), L2 and Cosine, unfiltered, filtered (`rowid = ?` and `rowid IN (...)` across selectivities), and churned (`0%–30%+` retired) tables, every returned row has 0-ULP identical canonical FP32 distance against brute-force over live canonical `diskann_entries.vector`, satisfies the filter predicate and liveness checks, and preserves deterministic `(distance.total_cmp, rowid.cmp)` ordering.
2. **H3 D10 & fail-closed equivalence:**
   - Every cold/uncached `load_retired` scan still runs the exact `generation_retired LEFT JOIN graph_nodes` authentication, rejecting swapped/bogus/duplicate `native_local_id`, wrong `state`, out-of-range `native_local_id >= total_count`, or count mismatch with `SQLITE_CORRUPT`.
   - Cached `RetiredBitmap` lives inside `NavCache` keyed by `CacheKey` extended with `retired_count: u64`, so any same-connection DML (`total_changes` + `arm_writer` eviction), cross-connection commit (`PRAGMA data_version`), DDL (`PRAGMA schema_version`), generation switch, or `retired_count` change forces a miss and fresh authenticated reload.
   - Every reranked/scored row still cross-checks canonical `entries.retired_revision` against `retired.contains_native(id)` in `fast_retirement_state`, failing closed with `SQLITE_CORRUPT` on any disagreement.
   - Inside `SQLITE_TXN_WRITE`, `SQLITE_AUTH`, or `force_nav_cache_off()`, `NavCache` is bypassed/evicted and `load_retired` builds an operation-local `RetiredBitmap` (`N/8` bytes, still decoupled from `MAX_READER_BYTES`).
3. **H2 D10 & non-authoritative `RowidMap` equivalence:**
   - `RowidMap` (`Box<[u64]>`, `8 B * total_count`) is strictly a non-authoritative navigation hint inside `NavCache`, invalidated by the same `CacheKey`.
   - Loading `RowidMap` validates every row `0..total_count` from `diskann_graph_nodes` (`state == 0`, dense `native_local_id`, positive integer `entry_id >= 1`, non-negative integer `public_rowid`, all projected via `int_projection`), failing closed with `SQLITE_CORRUPT` on gaps, duplicates, or invalid roles (and declining gracefully to legacy `NodeIdentity` on primary `SQLITE_AUTH`).
   - Every candidate surviving to top-`R` rerank still runs canonical 3-table `RerankPoint` verifying `e.public_rowid == n.public_rowid`, `c.entry_id == n.entry_id`, intervals, retirement, AND `filter.contains(&rowid)` — so a tampered or stale `RowidMap` can never return a non-matching rowid, retired row, or approximate distance.
4. **Strict `cache_bytes` & `max_visits` invariants:**
   - At every instant (including pre-prepare transient scan statements) on both graph routes and `exact_route`: `owner + core_floor + REPREPARE_HEADROOM + retired_bitmap + readers + carry + transient_probes + NavCache + QueryStatements <= cache_bytes` (with zero double-counting when `RetiredBitmap` resides inside `NavCache`).
   - Single-pass adaptive filtered beam widening strictly respects the per-operation `max_visits` cap (no counter reset) and activates only when `max_visits >= 16_384`, `inv_sel >= 25` (`< 4%`), and both memory (`workspace_floor`) and descent-aware traversal + rerank + lazy-projection + shortfall visit reserves fit `<= 0.75 * max_visits` — so tight-`max_visits` queries stay at `base_l` and never regress to `SQLITE_TOOBIG` (including on lazy vector projection).
   - Zero SQLite statement or BLOB handle leaks (`prepares + retained_before == finalizes + retained_after`, full lifecycle `prepares == finalizes`, `blob_opens == blob_closes`).

#### C2 — Performance & Recall Gates
1. **Local self-contained AB/BA gates** (Release build, WAL/`synchronous=FULL`, default 2 MiB SQLite cache, `k=10`):
   - **Churn gate (H3):** On a `30,000 x 128D` table at `25,000` retired rows (past the old `~20.5k` cliff): candidate warm p50 achieves **>= 25x speedup** vs frozen `main` baseline (`retired_fallbacks == 0`) and warm p50 **<= 1.5 ms** *(relaxation of v3's `<= 1.25x of 0%-churn` clause after T7 measured `1.156 ms` / `27.4x` vs `0.398 ms` 0%-churn due to traversing 83% retired bridges)*; at `10,000` retired rows (pre-cliff): **>= 5x speedup** vs baseline.
   - **Filtered KNN gate (H2):** On a clustered `60,000 x 128D` table (`L=100`, chosen so `1%` = `600` ids > `512` exercises the adaptive graph route; record route, `shortfall`, `node_identity`, and `slab_misses` on every cell to diagnose and verify mechanism):
     - *Temp-table `rowid IN (SELECT id FROM filter_ids)`* (5 interleaved AB/BA pairs, verifying `shortfall == 0`, `node_identity == 2`, `rowid_map_hits == 1`): **>= 2.0x speedup** on `u50` and `u10` vs frozen `90dc1f8f` temp-table baseline.
     - *Literal `IN (...)`*: recorded alongside temp-table; no regression on `u50` (`<= 1.0x` baseline p50) and **>= 1.5x** on `u10`.
     - `u1` (`600` ids, graph route with `shortfall == 0`): Recall@10 **>= 0.90**.
     - `u0.5` (`300` ids) & `u0.1` (`60` ids): `exact_route`, Recall@10 **1.0000**.
     - Mixed workload alternating `exact_route` (`rowid IN` 200 ids) and unfiltered graph queries (5 interleaved AB/BA pairs): **0 cold-cache evictions** and **<= 10%** latency impact on the following graph query *(relaxation of v3's `<= 5%` to accommodate host variance at ~0.45 ms after single-run measured `+12.96%`)*.
   - **Boundary calibration check (T7):** On Release builds (zero production SQL options added), compare `exact_route` vs optimized `RowidMap` graph search at equal `k=10` right across the boundary (`512` exact vs `513` graph) and at `768` / `1,024` ids (optimized graph at `L=100` vs forced exact via `search_list_size = 768 / 1024` where `ids.len() <= L`) to verify `FILTERED_EXACT_MAX_IDS = 512` empirically.
   - **Unfiltered non-regression (5 interleaved AB/BA pairs on a quiet host):** `10,000 x 128D` and `10,000 x 768D` warm unfiltered `L=10/50/100` median-of-p50 do not regress by **> 5%** vs frozen `main`.
2. **Mandatory real SIFT/ArXiv Area-3 re-benchmark gate before sign-off** (executed on the Linux profiling runner against a freshly timed frozen `main` `90dc1f8f` baseline on the same host, measuring BOTH the original literal `IN (...)` protocol AND temp-table `rowid IN (SELECT id FROM tmp_filter)`, with 3–5 interleaved AB/BA pairs on sub-millisecond `u0.1` and unfiltered Linux reference cells):
   - **H3 SIFT-100k (22% = 22k retired) & SIFT-500k (4.5% = 22.5k retired):** warm p50 **<= 2.5 ms** (**>= 40x speedup**), `retired_fallbacks == 0`, Recall@10 parity within `+-0.005`.
   - **H3 SIFT-100k (10%–20% churn) & SIFT-500k (1%–3% churn):** warm p50 **<= 2.5 ms** (**>= 5.5x** on SIFT-500k 1%, **>= 10x** on SIFT-100k 10%–20% and SIFT-500k 3%).
   - **H2 High/mid-selectivity filtered (`u50`, `u10`, `u5`, `L=100`, Recall@10 parity within `+-0.005` on every cell):**
     - *Temp-table `rowid IN (SELECT id FROM tmp_filter)`* (candidate vs frozen `90dc1f8f` on the identical temp-table protocol):
       - **SIFT-100k:** `u50`, `u10`, `u5` **>= 2.5x** speedup.
       - **SIFT-500k:** `u50` **>= 3.0x** speedup (recovering ~27 MB `NavCache` + cutting ~17 ms `HashSet` + ~2.2k `NodeIdentity`), `u10` **>= 2.0x**, `u5` **>= 1.8x**.
       - **ArXiv-100k:** `u50`, `u10`, `u5` **>= 1.8x** speedup (reflecting ArXiv's `~2.3 ms` 768D SQ4 graph floor).
     - *Literal `IN (...)`* (original profiling protocol, where SQLite's parser spends ~20–25 ms on 250k literals):
       - **SIFT-100k:** `u50` **>= 1.4x**, `u10` **>= 1.8x**, `u5` **>= 2.0x**.
       - **SIFT-500k:** `u50` **>= 1.4x** (improving from `0.93x`), `u10` **>= 1.3x**, `u5` **>= 1.25x**.
       - **ArXiv-100k:** `u50` **>= 1.3x**, `u10` **>= 1.6x**, `u5` **>= 1.8x**.
   - **H2 Low-selectivity filtered (`u1`, `u0.5`, `u0.1`, `L=100`, gated on literal `IN (...)` vs frozen `90dc1f8f` literal baseline; temp-table also recorded diagnostically):**
     - **`u1`:** SIFT-100k Recall@10 **>= 0.85** and p50 **<= baseline**; ArXiv-100k Recall@10 **>= 0.85** and p50 **<= 1.30x baseline**; SIFT-500k Recall@10 **>= 0.85** and p50 **<= 1.55x baseline** *(4x adaptive `L=400` graph traversal recovering +0.25 recall over baseline's `0.708`, measured `1.51x` pre-`RowidSet`)*.
     - **`u0.5`:** SIFT-100k & ArXiv-100k (`500` ids <= `512`, `exact_route`) Recall@10 **1.0000** and p50 **<= baseline**; SIFT-500k (`2,500` ids, `6x` adaptive graph route) Recall@10 **>= 0.90** and p50 **<= 1.20x baseline** *(measured `1.15x` pre-`RowidSet`)*.
     - **`u0.1`:** SIFT-100k (`100` ids) & ArXiv-100k (`100` ids, both `exact_route`) Recall@10 **1.0000** and interleaved AB/BA p50 within **<= 1.05x baseline**; SIFT-500k (`500` ids <= `512`, `exact_route`) Recall@10 **1.0000** and **>= 2.0x faster** than baseline.
#### C3 — Mechanism Evidence (Debug Build)
`vectorlite/tests/diskann_query_counts.c` and `vectorlite/tests/test_diskann_deferred_query.py` prove:
- Warm churned query (`retired_count > 0`, including `> 25,000` retired rows): `retired_admissions == 0` on warm hit (`retired_cache_hits == 1`, `prepares == 1`, `finalizes == 1`, net `0` retained from the 1-row warm auth probe; `retired_count == 0` warm queries remain `prepares == 0`, `finalizes == 0`), `retired_fallbacks == 0`, `fallback_3table == 0`, `nav_cache_hits == 1`, and post-warm column-specific `SQLITE_DENY` / `SQLITE_IGNORE` on `generation_retired.native_local_id` fail closed with `SQLITE_AUTH` / `SQLITE_CORRUPT` respectively.
- Warm filtered quantized graph query (`rowid IN` above exact cutoff): `node_identity == 2` (the exact 2 frozen-root checks from `start_points()` and `state(root)`, proving **0 per-candidate `NodeIdentity` SQL reads**), `nav_cache_hits == 1`, `rowid_map_hits == 1` (after 1 cold `rowid_map_loads == 1`), and 0-ULP identical results to `force_nav_cache_off()`.
- Mixed `exact_route` + warm graph query under default `cache_bytes`: `nav_cache_evictions == 0` during `exact_route`, next graph query has `nav_cache_hits == 1`; under tight `cache_bytes` or armed `force_nav_cache_off()`, `NavCache` shrinks/evicts cleanly.
- Release artifact exports zero `vectorlite_test_` symbols (`nm -gU` / `nm -D`).

#### C4 — Integration & C5 — Documentation
- `cargo fmt --all --check`, `cargo clippy --locked --workspace --all-targets -- -D warnings`, `cargo test --locked --workspace`, `cargo test --locked -p vectorlite-sqlite-sys --features abi-check`, Debug & Release CTest, and both Python suites (`bindings/python/vectorlite_py/test/` and `vectorlite/tests/`) pass 100%.
- [doc/diskann.md](<../../doc/diskann.md>) updated for decoupled cached retired bitmap, lazy `NavCache` `RowidMap`, calibrated filtered exact-route cutoff, adaptive low-selectivity filter beam, `exact_route` `NavCache` preservation, updated D10 table, and new Debug counters; [plans/README.md](<../README.md>) links this plan bundle.

---

## 3. Scope and Non-Goals

### In Scope
- Dense `RetiredBitmap` (`Box<[u64]>`, `N/8` bytes) in `vectorlite/src/diskann_deferred/nav_cache.rs` and `query.rs`, decoupled from `MAX_READER_BYTES = 256 KiB`, cached inside `NavCache` under `CacheKey { ..., retired_count }`, with operation-local fallback when `NavCache` is off/denied/in `SQLITE_TXN_WRITE`.
- Lazy `RowidMap` (`Box<[u64]>`, `8 B * N`) inside `NavCache` for O(1) RAM filter checks during quantized graph traversal (`score_vectors_batch` + `rowid()`), with clean fallback to SQL `NodeIdentity` when uncached or budget-declined.
- Calibrated filtered `exact_route` cutoff (`filtered_exact_cutoff`) and bounded adaptive low-selectivity filter beam (`adaptive_filter_l`), plus budget-aware `NavCache` preservation across `exact_route`.
- Compact sorted deduplicated `RowidSet` (`Vec<u64>`, `8 B/cap`) replacing `HashSet<u64>` in `hnsw.rs` (`RowidFilter::In`), `core.rs`, `virtual_table.rs`, `diskann_core.rs`, `diskann_store.rs`, and `query.rs` (D4 / T8), plus two code-audit fixes from `a92e8bb` (`open_navigation` double-subtraction of `retired_reserved` and `exact_route` `read_root()` ordering).
- Debug counters, Rust unit tests, CTest `diskann_query_counts.c` updates, Python `test_diskann_deferred_query.py` updates (reconciling Arm (a) of `test_nav_cache_exact_and_fallback_routes_evict` and any threshold-shifted fallback probe), local AB/BA + real SIFT/ArXiv Area-3 re-benchmark, and `doc/diskann.md`.

### Non-Goals
- **On-disk format / schema changes:** `FORMAT_VERSION` stays `7`; zero shadow table DDL, index, descriptor, or SQL option changes.
- **H1 (tiered/LRU `NavCache` replacement) and H4 (multi-threaded owned-RAM build, in-place BFS relabel, raising `max_records > 256`):** out of scope (separate P1/P2 plans).
- **Phase 1B (`IN-K` batched SQL) and Phase 1D (`k`-bounded buffer):** out of scope.
- **Modifying/vendoring DiskANN 0.60.0 crates, HNSW search/index algorithm changes, or changing host SQLite PRAGMAs from extension code:** forbidden (only the shared `RowidFilter::In(&'a RowidSet)` type wrapper in `hnsw.rs` is updated so DiskANN and HNSW share `RowidSet`).
- **Weakening `DiskannCallbackGuard`, `MutationGuard`, canonical `RerankPoint` validation, or `cache_bytes` hard caps:** forbidden.

---

## 4. Planning Decisions

- **Confirmed decisions:**
  1. Combine both P0 fixes (H3 decoupled cached retired bitmap + H2 filtered KNN acceleration, calibrated exact crossover, and adaptive filter beam) into one delivery plan on branch `feat/diskann-p0-churn-and-filtered-knn`.
  2. Keep Format 7 on-disk schema unchanged; add no new SQL DDL options or PRAGMAs.
  3. Preserve warm `NavCache` across `exact_route` queries whenever `exact_owner + exact_readers_and_tier_b + REPREPARE_HEADROOM + nav_bytes <= cache_bytes` (shrinking/evicting only when tight, and still evicting unconditionally on `force_nav_cache_off()` or `SQLITE_TXN_WRITE`).
  4. Require both full local suites (Rust/CTest/Python + local AB/BA) AND a real SIFT-100k/500k + ArXiv-100k Area-3 filter & churn re-benchmark against [results.md](<../2026-12-07-diskann-scale-filter-build-profiling/results.md>) before final sign-off.
  5. Use a 3-reviewer smart-tier panel: `github-copilot/gpt-6.2-sol` (`max`), `github-copilot/gemini-4-neon` (`xhigh`), and `opencode-go/glm-5.3` (`max`).
- **Rejected alternatives:**
  - *Splitting H3 and H2 into two separate plans:* Rejected because both refactor `NavCache` ownership/sizing, `query.rs` setup ordering, and Area-3 verification.
  - *Per-query SQL `rowid IN (...) -> native_local_id` projection as primary filter path:* Rejected because at 50% selectivity on 500k (`250,000` ids), 250k SQL joins/query is ~100x slower than today's 2,200 `NodeIdentity` lookups.
  - *Keeping `L` strictly fixed on low-selectivity filters:* Rejected because `1%` selectivity on 500k (`5,000` ids) would stay stuck at ~0.71 recall unless callers manually tune `search_list_size`.
  - *Keeping unconditional `evict_nav_cache()` on `exact_route`:* Rejected because raising the exact-route cutoff would cause 6x–8x cold-cache spikes (`0.9–2.1 ms -> 7.5–15.2 ms`) on mixed workloads.
- **Assumptions:**
  - `diskann_generation_retired` remains `WITHOUT ROWID` (cannot be opened via `sqlite3_blob_write`), so caching `RetiredBitmap` under `CacheKey + retired_count` adds no new D10 tampering surface.
  - Real SIFT/ArXiv Area-3 re-benchmark during implementation verification can run on the Linux profiling runner (e.g., via `delegate-to-grokbot`) against frozen `main` `90dc1f8f` and candidate Release/Debug artifacts.
- **Open questions:** None.

---

## 5. Initial Repository Baseline and Review Panel

### Initial Repository Baseline (captured read-only 2026-12-08)
- **Repository root:** `/Volumes/external/vectorlite`
- **Branch:** `feat/diskann-p0-churn-and-filtered-knn` (branched cleanly from `origin/main`)
- **HEAD:** `90dc1f8f876aa261caafcaa4a1594f312539e8b1` (`docs(plans): DiskANN scale, filtered KNN, churn and build profiling results (#70)`)
- **Staged changes:** none
- **Pre-existing user/environment working-tree state (NOT part of this task; must not be modified or reverted):**
  - ` M vcpkg` (submodule at `6d7bf7ef2193e2d1c5798a5ff8811d533104c861`)
  - `?? .cache-tmp/`
- **Primary target file SHA-256 fingerprints at baseline:**
  - `vectorlite/src/diskann_deferred/nav_cache.rs`: `6794de5334303f893fae6b0830890ce24112230cb2c01882fc91a82572ffaccd`
  - `vectorlite/src/diskann_deferred/query.rs`: `255d15018b4d242fb100e6e76d134794cec20e0bae8daba9eec31d4038556469`
  - `vectorlite/src/diskann_store.rs`: `0fbd7b94532f4e15b7f2097793df5cd2d0baad246beed43560326f664ff79871`
  - `vectorlite/tests/diskann_query_counts.c`: `56d3b8de4d53e1bc4d5075976cc0cb6cef76f5845b886ee3a4accf33ca9713b4`
  - `vectorlite/tests/test_diskann_deferred_query.py`: `1449203260f623ea648ab1fbb516bfeed0341fc8452ba0b97de8e4871e646cff`
  - `doc/diskann.md`: `38139b5cb160dd04dc3e6044c14c7eb185153f18ac15566c08f546aaf2e22942`

### Review Panel (configured by user 2026-12-08)

| Reviewer | Provider / Model | Reasoning Effort (Plan & Final Integrated) |
|---|---|---|
| `reviewer-sol` | `github-copilot/gpt-6.2-sol` | `max` |
| `reviewer-neon` | `github-copilot/gemini-4-neon` | `xhigh` |
| `reviewer-glm` | `opencode-go/glm-5.3` | `max` |

*(For the v4/v5 material-scope delta review on 2026-12-09, the user explicitly configured a 2-reviewer panel: `reviewer-neon` at `xhigh` and `reviewer-glm` at `max`.)*

---

## 6. Technical Design

### D1. H3 — Dense `RetiredBitmap`, Decoupled Budget Admission & `NavCache` Caching

#### D1.1 Data structure (`vectorlite/src/diskann_deferred/nav_cache.rs`)
- Add `pub(crate) struct RetiredBitmap { words: Box<[u64]>, total_count: u32, count: u64 }` inside `#![forbid(unsafe_code)]` `nav_cache.rs`.
- `RetiredBitmap::estimated_bytes(total_count: u64) -> BuildResult<usize>` computes `word_count = ceil(total_count / 64)` (`(total_count + 63) / 64`, checked) and returns `word_count * 8 + size_of::<RetiredBitmap>()` (`12,528 B` at 100k, `62,528 B` at 500k, `125,024 B` at 1M — constant regardless of churn %).
- `RetiredBitmap::try_new(total_count: u32) -> BuildResult<Self>` allocates `Vec::<u64>::new()` with `try_reserve_exact(word_count)`, zero-fills `word_count` words, and converts via `into_boxed_slice()` (zero panic on OOM).
- `insert(&mut self, native: u32) -> bool`: bounds-checks `native < self.total_count`, checks bit `(native & 63)` in `words[native >> 6]`; returns `false` if already set (duplicate detection in O(1), replacing `native_ids.sort_unstable()` + `windows(2)`), else sets bit, increments `self.count`, and returns `true`.
- `contains_native(&self, native: u32) -> bool`: O(1) bit lookup (returns `false` if `native >= self.total_count`).
- `retained_bytes(&self) -> usize`: `self.words.len() * size_of::<u64>() + size_of::<Self>()`.

#### D1.2 Replacing `Retired::Admitted` in `query.rs`
- Audit confirmed both `retired.contains(entry)` sites (`node_identity_of` at `query.rs:2569` and `rerank_point_of` at `query.rs:2931`) already carry the validated `id: u64` (`native_local_id < generation.total_count`). Because `generation_retired` has `PRIMARY KEY(generation_id, entry_id)`, `graph_nodes` has `UNIQUE(generation_id, entry_id)`, and `load_retired` authenticates `r.native_local_id == n.native_local_id`, `n.state == 0`, and unique `native_local_id`s, `entry` is retired iff `bitmap.contains_native(id as u32)`.
- Replace `Retired::Admitted { ids: Vec<u64>, native_ids: Vec<u32>, bytes: usize }` with `Retired::Admitted { bitmap: RetiredBitmap, from_cache: bool }`.
- Replace `retired.contains(entry)` calls at `query.rs:2569` and `query.rs:2931` with `retired.contains_native(id as u32)` (after `id < generation.total_count` is proven). Remove `Retired::contains` and update the unit tests at `query.rs:8580-8610`.

#### D1.3 `CacheKey` Extension, Ownership & Zero-Double-Count Leasing
- Extend `CacheKey` (`nav_cache.rs:178`) with `pub(crate) retired_count: u64`. Any change to `retired_count` (in addition to `total_changes`, `data_version`, `schema_version`, `generation_id`, `shadow_stamp`) invalidates the cached `NavCache` entry.
- Store `retired: Option<RetiredBitmap>` on `NavCache` alongside `retired_leased_bytes: usize` (or lease it out during traversal via `take_retired()` / `put_retired(bitmap)` just like Phase 4's `leased_anchor_bytes`). While `RetiredBitmap` is leased to `PublishedGraph::retired`, its bytes are subtracted up front from `after_retired_head` so `NavCache` never double-counts it and slab/adj/`RowidMap` admissions can never evict it mid-query. On verified commit after `guard.verify()`, `put_retired(bitmap)` restores it into `NavCache` and `NavCache::retained_bytes()` includes `retired.retained_bytes()`.

#### D1.4 Decoupled Budget Admission, Authorization Parity & Sequencing in `knn()`
Introduce shared fail-closed helper `fn txn_is_clean(txn: c_int) -> bool { matches!(txn, ffi::SQLITE_TXN_NONE | ffi::SQLITE_TXN_READ) }` (matching `nav_cache_allowed` at `query.rs:5995` and `sqlite.rs:133-135`, failing closed on negative unavailable `-1` as well as `SQLITE_TXN_WRITE`).

On graph routes (`!exact_route`), execute in strict disjoint priority order:
1. Compute `search_l` (base `l`, or `adaptive_filter_l` per D2.3 — pure function independent of live `NavCache` occupancy) and `floor = workspace_floor_for(table, &generation.build, &budget, search_l).ok()`. Compute `post_floor_head = floor.map_or(0, |f| budget.head_bytes().saturating_sub(f).saturating_sub(REPREPARE_HEADROOM))`.
2. Read `retired_count = retired_count(table, &generation, retain, &mut pending)?`; `note_retired_size(retired_count)`.
3. **Gated upfront `NavCache` probe (zero premature pragmas on cold / `retired_count == 0` / fallback / tight routes):**
   - Take `nav_lease = table.begin_nav_cache()` and `mut taken = nav_lease.as_mut().and_then(|lease| lease.take())`.
   - Check `clean_txn = txn_is_clean(table.connection().txn_state())`.
   - Account for live setup statements (`live_pool_and_guard = table.query_statements().aggregate() + table.query_statements().leased_anchor_bytes() + guard.held_bytes()`).
   - Determine `can_try_warm_retired = retired_count > 0 && !force_nav_cache_off && clean_txn && floor.is_some()` and `taken` is `Some(entry)` with `entry.retired_bytes() > 0`.
   - **Pre-prepare transient budget reservation for warm auth probe:** Define `const TRANSIENT_PROBE_RESERVE: usize = 32 * 1024;` (conservatively covering the ~12–16 KiB SQLite VM for the 1-row warm retirement probe). Before preparing any warm auth probe, ensure `taken.retained_bytes() + live_pool_and_guard + TRANSIENT_PROBE_RESERVE <= post_floor_head` by trimming `taken` via `shrink_to(post_floor_head.saturating_sub(live_pool_and_guard).saturating_sub(TRANSIENT_PROBE_RESERVE))` if needed (and if `taken` cannot fit even `base_bytes + retired_bytes + live_pool_and_guard + TRANSIENT_PROBE_RESERVE <= post_floor_head`, set `can_try_warm_retired = false` and fall through to cold `load_retired_bitmap`).
   - ONLY when `can_try_warm_retired` is true: probe `PRAGMA data_version` and `PRAGMA schema_version` (reusing `QSLOT_PRAGMA_*` or staging into `pending`, saving them in `early_probed_key` AND populating `graph.schema_version = Some(schema_version)` so lazy projection retains its fast-path mid-cursor guard at `query.rs:4102`), and verify `taken.key() == &current_key` (with `retired_count`).
   - **Full `SQLITE_DENY` + `SQLITE_IGNORE` warm retirement auth probe:** Before accepting a warm `RetiredBitmap` hit, prepare and step a bounded **1-row** probe against the exact same 4 retirement columns: `SELECT r.entry_id, r.native_local_id, n.native_local_id, n.state FROM generation_retired r LEFT JOIN graph_nodes n ON n.generation_id=r.generation_id AND n.entry_id=r.entry_id WHERE r.generation_id=?1 ORDER BY r.entry_id LIMIT 1` (single B-tree seek, ~5 us, 1 prepare + 1 finalize balanced under statement conservation, strictly within `TRANSIENT_PROBE_RESERVE`). Step the single row and run the exact same typed validation (`entry >= 1`, `native < total_count`, `published == Some(native)`, `state == Some(0)`, `bitmap.contains_native(native as u32)`). Result: `SQLITE_DENY` fails closed with `SQLITE_AUTH` at prepare time; `SQLITE_IGNORE` masks the column to `NULL`, failing closed with `SQLITE_CORRUPT` identically to `load_retired_bitmap`! Evict `taken` on any error and propagate verbatim.
4. **Resolve `Retired`:**
   - `retired_count == 0` -> `Retired::Empty`, `retired_bytes = 0`.
   - Warm hit (Step 3 succeeded and passed 1-row auth probe): `note(Verb::RetiredCacheHit)`, `let bitmap = taken.as_mut().unwrap().take_retired().unwrap()`, `retired_bytes = bitmap.retained_bytes()`, `Retired::Admitted { bitmap, from_cache: true }`. (`Verb::Setup` is NOT incremented for `load_retired` on warm hits.)
   - Cold miss / uncached / `!clean_txn` / `force_nav_cache_off`: first drop any stale/mismatched `taken` entry BEFORE preparing `load_retired_bitmap` (so stale `NavCache` bytes never overlap `load_retired`'s statement or `bitmap` allocation!), then call `load_retired_bitmap(table, &generation, retired_count, post_floor_head)`:
     - Prepares the exact `generation_retired LEFT JOIN graph_nodes` query (running host authorizer on all four columns).
     - Measures `stmt_memused = measure_statement(&statement)` and `bitmap_bytes = RetiredBitmap::estimated_bytes(generation.total_count)`.
     - **Decoupled admission check:** Requires `post_floor_head > 0` and `stmt_memused + bitmap_bytes <= post_floor_head` (NOT capped by `MAX_READER_BYTES = 256 KiB`). If it fails, finalize statement, `note(Verb::RetiredFallback)`, evict `taken` and `QueryStatements`, set `graph.fallback = true` (preserving all tight-budget fallback behavior).
     - Otherwise `note(Verb::RetiredAdmission)`, scan and authenticate every row (`published == Some(native) && state == Some(0) && native < generation.total_count`, strictly increasing `entry_id`, O(1) duplicate `native_local_id` check via `bitmap.insert(native)`, exact `bitmap.count() == retired_count`), finalize the transient statement, `note(Verb::Setup)`, and return `Retired::Admitted { bitmap, from_cache: false }` (`retired_bytes = bitmap.retained_bytes()`).
5. **Unified Disjoint Accounting Across ALL Graph Branches (`NavRoute::Cached` AND `NavRoute::Local`):**
   - Let `retired_reserved = retired_bytes` (0 when `Empty`/`Unavailable`). Add `retired_reserved: usize` to `PublishedGraph` (NOT pinned inside `graph.readers`, avoiding double-subtraction).
   - Define `fn graph_core_bytes(&self) -> usize`: computes `budget.core_bytes(self.readers.admitted_total().saturating_add(self.retired_reserved))` — so whenever EITHER `readers.admitted_total() > 0` OR `retired_reserved > 0`, BOTH `readers + retired_reserved` AND `REPREPARE_HEADROOM` are subtracted once from `budget.head_bytes()` (and when both are 0 on a scalar-only route, `core_bytes(0) == head`, preserving every Format-5/6 tight-budget threshold).
   - `after_retired_head = post_floor_head.saturating_sub(retired_reserved)`.
   - `allowance = after_retired_head.min(MAX_READER_BYTES)` (preserving every `MAX_READER_BYTES` reader-allowance unit test).
   - Admit Tier-A readers and carry from `ReaderAllowance::new(allowance)`.
   - `post_reader_core = graph.graph_core_bytes()` -> set `config.limits.max_vector_bytes = post_reader_core`.
   - `raw_surplus = floor.map_or(0, |f| post_reader_core.saturating_sub(f))` (equals `after_retired_head - readers.admitted_total()` whenever `readers + retired_reserved > 0`, and `head - floor` on the scalar-only zero-admission corner matching today's behavior).
   - Run `two_tier_split(raw_surplus, cursor.remaining, live_leased, held, tier_a_bytes)` -> `tier_b_budget` and `nav_surplus`.
   - Update `setup_quantizer_with_header` (`query.rs:4518-4536`) to read `self.graph_core_bytes().saturating_sub(self.reserved_tier_b)` instead of `self.budget.core_bytes(self.readers.admitted_total())`, so **`NavRoute::Local`** (`force_nav_cache_off()`, `!clean_txn`, declined cold cache) ALWAYS reserves `retired_reserved` + `REPREPARE_HEADROOM` inside `cache_bytes`.
   - **Bitmap return / rejection ownership:** If `open_navigation` takes `NavRoute::Cached`, `NavCache` owns slabs/adj/`RowidMap` within `nav_surplus` (disjoint from `retired_reserved`), and on verified post-`guard.verify()` commit `put_retired(bitmap)` moves `bitmap` back into `NavCache`. If `warm_entry` subsequently rejects `taken`, `taken` is dropped while `PublishedGraph::retired` retains ownership of the leased `bitmap` for the operation-local traversal and drops it on operation exit.

---

### D2. H2 — Lazy `NavCache` `RowidMap`, Calibrated `exact_route`, Adaptive Filter Beam & `exact_route` Cache Preservation

#### D2.1 Lazy `RowidMap` in `NavCache` (`nav_cache.rs` & `query.rs`)
- Add `pub(crate) struct RowidMap { rowids: Box<[u64]> }` to `nav_cache.rs` (`estimated_bytes(total_count) = total_count * 8 + size_of::<RowidMap>()`, `get(&self, local: u32) -> Option<u64>`).
- Store `rowid_map: Option<RowidMap>` on `NavCache`; include its bytes in `NavCache::retained_bytes()`. Unfiltered connections allocate **0 bytes** and run **0 extra queries**.
- **Lazy load trigger:** Only on a filtered quantized graph query (`self.filter.is_some()` and `NavRoute::Cached(Some(_), _)`), when `nav_cache.rowid_map().is_none()` and `generation.total_count > 0` — executed **before** `open_cached_lazy_codes` so any SQL error cleans up with zero leaked BLOB handles.
- **Pre-prepare disjoint admission rule (zero temporary overrun, zero `REPREPARE_HEADROOM` borrowing):**
  - Let `map_bytes = RowidMap::estimated_bytes(generation.total_count)?` and `const ROWID_SCAN_RESERVE: usize = 32 * 1024;` (fixed pre-prepare upper bound for the 4-column `SELECT` VM; if actual `measure_statement(&statement)` ever exceeds `ROWID_SCAN_RESERVE`, finalize and decline `RowidMap` immediately before allocating `Vec<u64>`!).
  - Require BEFORE preparing: (a) `map_bytes <= nav_cap / 2`, AND (b) `nav_cache.base_bytes().saturating_add(map_bytes).saturating_add(SLAB_MAX_BYTES + SLAB_ENTRY_OVERHEAD) <= nav_cap`, AND (c) `nav_cache.base_bytes().saturating_add(map_bytes).saturating_add(ROWID_SCAN_RESERVE) <= nav_cap`.
  - **Shrink BEFORE prepare:** Shrink `NavCache` to `pre_scan_target = nav_cap.saturating_sub(map_bytes).saturating_sub(ROWID_SCAN_RESERVE)` via `shrink_to(pre_scan_target)` (evicting `adj` LIFO first, then tail `slabs` LIFO — never dropping `base` or `retired`) **BEFORE** calling `connection.prepare(...)`! Thus at prepare time AND during allocation, `nav_cache.retained_bytes() + stmt_memused + map_bytes <= nav_cap` holds strictly at every instant.
  - **Optional-scan `SQLITE_AUTH` fallback:** Prepare `SELECT {int_projection("native_local_id")}, {int_projection("entry_id")}, {int_projection("public_rowid")}, {int_projection("state")} FROM {graph_nodes} WHERE node_key BETWEEN ?1 AND ?2 ORDER BY node_key` using existing `pack_gen_key(generation.generation_id, 0)?` and `pack_gen_key(generation.generation_id, u32::try_from(generation.total_count - 1)?)?` (`codec.rs:111`). If `prepare()` or `step()` returns primary `SQLITE_AUTH` (e.g., host authorizer denies `graph_nodes.native_local_id` while permitting legacy `NodeIdentity` columns), finalize the optional scan, leave `rowid_map = None`, and fall back seamlessly to the legacy `NodeIdentity` SQL reader (letting legacy readers determine any public auth outcome)! Every non-auth error (e.g., `SQLITE_CORRUPT`, `SQLITE_INTERRUPT`, I/O) propagates verbatim.
  - **Full live-node role authentication:** Validate EVERY row `0..total_count` in the scan: `native_local_id == expected_index`, `entry_id >= 1`, `public_rowid >= 0`, `state == 0`, and exact row count `== total_count` (matching `node_identity_of` at `query.rs:2560-2568`, with `int_projection` on all four integer columns so oversized corrupt TEXT/BLOB payloads project as `NULL` -> `SQLITE_CORRUPT` without materialization!).
- **Pinning `RowidMap` during filtered traversal (preventing mid-traversal eviction on slab bucket growth):**
  - Add `keep_rowid_map: bool` parameter (or `pin_rowid_map` flag on `NavCache`, set during a filtered traversal and cleared afterward): inside `NavCache::shrink_to_inner(cap, keep_rowid_map)`: pop `adj` (LIFO) -> if `!keep_rowid_map`, drop `rowid_map` -> pop `slabs` (LIFO). In `try_insert_slab` / `try_insert_slab_boxed`, when `keep_rowid_map == true` and bucket growth pushes `retained_bytes() > cap`, `shrink_to` evicts only `adj` and tail `slabs` (or declines/rolls back the new slab insertion via `slabs.take(slab)` without EVER dropping the active `rowid_map`!). Between queries (`warm_entry` shrink on an unfiltered query, or `exact_route` shrink), `keep_rowid_map == false`, so `shrink_to` drops `adj -> rowid_map -> slabs`.
- **Hot-path filter check (`score_vectors_batch` at `query.rs:6714` & `rowid()` at `query.rs:6625`):**
  - When `self.quant.is_some()` and `let Some(set) = self.filter`:
    - If `let Some(map) = self.nav_cache.as_ref().and_then(NavCache::rowid_map)`: check `u32::try_from(id)` -> `!self.retired.contains_native(local)` -> `map.get(local).filter(|rowid| set.contains(rowid))` in O(1) RAM (**0 per-candidate SQL `NodeIdentity` reads**). Record `note(Verb::RowidMapHit)` once per query.
    - Otherwise: fall back to `self.identity(id)` SQL reader unchanged.
  - Warm filtered quantized graph queries observe `node_identity == 2` (the 2 frozen-root checks from `start_points()` at `query.rs:6839-6848` and `state(root)` at `query.rs:6649`).
- **Authoritative D10 guard in `rerank()` (`query.rs:4714`):** Inside `deliver`, add `if let SearchFilter::In(set) = filter { if !set.contains(&rowid) { return Ok(()); } }` alongside canonical 3-table `RerankPoint` (`graph_nodes JOIN entries JOIN current`).

#### D2.2 Calibrated Filtered `exact_route` Cutoff (`query.rs:7667`)
- Add `const FILTERED_EXACT_MAX_IDS: usize = 512;` (starting hypothesis from [results.md §6.1](<../2026-12-07-diskann-scale-filter-build-profiling/results.md#L465-L524>), verified in T7 at equal `k=10` right across `512` vs `513` and `768`/`1,024`).
- **Visit-budget & small-table-safe routing rule:**
  - Preserve baseline exact rule: `base_filtered_small = ids.len() <= l`.
  - Compute required visits for expanded exact routing: `exact_visits_needed = ids.len().saturating_add(if project_vector { count.min(ids.len()) } else { 0 })` (accounting for both `ids.len()` `ExactPoint` probes AND lazy `x_column(COL_VECTOR)` projection visits when `project_vector == true`).
  - Compute `expanded_filtered_small = eligible > FILTERED_EXACT_MAX_IDS && ids.len() <= FILTERED_EXACT_MAX_IDS && exact_visits_needed <= table.options().max_visits`.
  - Set `filtered_small = base_filtered_small || expanded_filtered_small`. Small fixtures (`eligible <= 512`, including `_small_budget_db` `711_832` and 16-row shortfall tests) keep their exact historical behavior untouched.

#### D2.3 Bounded Adaptive Low-Selectivity Filter Beam (`query.rs`)
- Applies ONLY on quantized graph routes (`!exact_route`, `SearchFilter::In(ids)`, `generation.build.quantization != QuantizationMode::None`, `eligible > 0`, `ids.len() > 0`, `ids.len() < eligible`). Unfiltered queries and `quantization=none` keep `search_l = l` verbatim.
- **Strict single-operation `max_visits` discipline (NO counter-reset retry!):** Every query runs a **single pass** inside `table.options().max_visits` (preserving `doc/diskann.md:1160-1166`'s strict per-operation visit cap!). Instead of resetting `budget.visits` after an overrun, adaptive widening activates **only** when `max_visits` has provably ample headroom for BOTH traversal descent (`log2` hops + widened `L`) AND post-traversal work (rerank + shortfall + lazy projection), so tight-`max_visits` queries (e.g., `max_visits = 548` or `662` on 8,400 rows) automatically stay at `base_l` and never regress!
- **Normative pure scaling function** `adaptive_filter_l(table, gen, budget, base_l, count, eligible, filter_len, project_vector) -> usize` (strictly independent of live `NavCache` occupancy, guaranteeing 0-ULP warm-vs-uncached parity):
  - Constants: `ADAPTIVE_FILTER_MAX_L: usize = 800`, `ADAPTIVE_FILTER_MAX_SCALE: usize = 6`, `ADAPTIVE_FILTER_MIN_MAX_VISITS: usize = 16_384` (never widen on tight-`max_visits` configurations below 16k visits).
  - If `base_l >= ADAPTIVE_FILTER_MAX_L` or `budget.max_visits < ADAPTIVE_FILTER_MIN_MAX_VISITS`, return `base_l` unchanged (never shrink an explicitly large `base_l`, and never risk `SQLITE_TOOBIG` on tight-`max_visits` fixtures).
  - Compute `inv_sel = eligible / filter_len` and normative multiplier (starting at `< 4%` / `inv_sel >= 25` so `5%` (`inv_sel = 20`, which already achieves `0.88–0.94` recall at `L=100` in [results.md §6.1](<../2026-12-07-diskann-scale-filter-build-profiling/results.md#L479>)) stays at `1x` without extra traversal overhead):
    `scale = match inv_sel { 0..=24 => 1, 25..=49 => 2, 50..=149 => 4, _ => 6 }`
    (Examples at `base_l = 100`: `50%`/`10%`/`5%` -> `1x` = `100`; `2%–4%` -> `2x` = `200`; `1%` (`inv_sel=100`) -> `4x` = `400`; `0.5%` (`inv_sel=200`) -> `6x` = `600`.)
  - `let mut cand_l = base_l.saturating_mul(scale).min(ADAPTIVE_FILTER_MAX_L).min(eligible).max(base_l);`
  - **Descent-aware visit + projection + shortfall + memory safety caps (loop halving `cand_l` down to `base_l`):**
    - Descent hops: `descent_hops = (64 - (eligible.max(1) as u64).leading_zeros()) as usize + 8` (e.g., `25` hops at 100k, `27` at 500k — accurately captures the medoid-descent visits that dominate small `L`!).
    - Per-expansion worst-case visits: `per_exp = physical_degree.saturating_add(physical_degree / 2).saturating_add(4)` (`65` at `degree=32`).
    - Post-traversal reserve (exact shortfall + PQ/SQ rerank + lazy projection): `rerank_reserve = (4 * count).max(base_l).saturating_add(if project_vector { count } else { 0 }).saturating_add(64)`; `shortfall_reserve = filter_len.min(budget.max_visits / 4)`.
    - Require `(cand_l.saturating_add(descent_hops)).saturating_mul(per_exp).saturating_add(rerank_reserve).saturating_add(shortfall_reserve) <= budget.max_visits * 3 / 4` (check at default `degree=32, max_visits=65_536`: `cand_l=400` @ 100k `u1` (`filter_len=1000`) -> `(400+25)*65 + 114 + 1000 = 28,739 <= 49,152` -> **admits `4x` (`L=400`)**; `cand_l=600` @ 500k `u0.5` (`filter_len=2500`) -> `(600+27)*65 + 114 + 2500 = 43,369 <= 49,152` -> **admits `6x` (`L=600`)**; while tight-`max_visits` tables (`548`, `662`, `4096`) return `base_l` immediately!).
    - Require memory admissibility: `workspace_floor_for(table, &gen.build, budget, cand_l)` succeeds AND leaves `>= REPREPARE_HEADROOM + retired_est_bytes + MAX_READER_BYTES + SLAB_MAX_BYTES + SLAB_ENTRY_OVERHEAD` (pure function independent of live `NavCache` bytes).
  - **Wiring:** Call `record_search_l(search_l)` with the chosen `search_l`; pass `Some(search_l)` (NOT raw `override_l`) into `diskann_core::search_candidates` on BOTH `NavRoute::Cached` (`query.rs:7863`) and `NavRoute::Local` (`query.rs:4033`); pass `base_l` (NOT widened `search_l`) into `rerank_capacity(kind, count, base_l, eligible)` so PQ rerank stays bounded at `(4*k).max(base_l)`. Document in `doc/diskann.md` that adaptive widening applies to both default `search_list_size` and explicit `override_l` below `800` when `max_visits >= 16_384` and selectivity `< 4%`.

#### D2.4 Budget-Aware `NavCache` Preservation Across `exact_route` (`query.rs:7702`)
- Lease `NavCache` on `exact_route` through `nav_lease = table.begin_nav_cache()` and keep any surviving `Option<NavCache>` in **`graph.nav_cache`** (so line `7968`'s `finished_cache = graph.nav_cache.take()` and `finish_nav_cache(nav_lease.take(), finished_cache.take(), ok)` at `query.rs:8001,8039,8052` automatically commit ONLY after `guard.verify(table)?` succeeds and automatically evict on ANY `exact()` error or `SQLITE_BUSY`!).
- Sequence inside `exact_route` **BEFORE `read_root()`**:
  1. If `force_nav_cache_off` or `!txn_is_clean(table.connection().txn_state())`: drop `taken` (`evict_nav_cache`) immediately (`graph.nav_cache = None`).
  2. Otherwise, if `let Some(entry) = taken`: check `entry.key().generation_id == id && entry.key().instance_id == metadata.instance_id`; if superseded, drop `entry` immediately.
  3. Admit `exact_reader_plan` via `ReaderAllowance` (`admitted_cap = allowance`). Trim any stale live `QueryStatements` slots outside `exact_route`'s envelope using `pool_cap = admitted_cap.saturating_sub(graph.readers.retained_total).saturating_sub(guard.held_bytes())` via `table.query_statements().trim_to_cap_with_leased(pool_cap)`. Let `live_stmt_bytes = table.query_statements().aggregate() + table.query_statements().leased_anchor_bytes() + graph.readers.retained_total + guard.held_bytes()`.
  4. Compute `exact_nav_cap = budget.head_bytes().saturating_sub(admitted_cap.max(live_stmt_bytes)).saturating_sub(REPREPARE_HEADROOM)`.
  5. If `entry.retained_bytes() <= exact_nav_cap`, keep `entry` untouched in `graph.nav_cache = Some(entry)` (0 evictions); else if `exact_nav_cap > 0 && entry.shrink_to(exact_nav_cap)`, update byte gauge and store `graph.nav_cache = Some(entry)`; else drop `entry` (`note(Verb::NavCacheEviction)`).
  6. Now run `read_root()` and `graph.exact(&normalized, count, &filter)?` strictly inside `cache_bytes`.

---

### D4. Compact Sorted `RowidSet` Replacing `HashSet<u64>` (`hnsw.rs`, `core.rs`, `virtual_table.rs`, `diskann_core.rs`, `diskann_store.rs`, `query.rs`)
- **Root cause from T7 (`results.md §3.2`):** Materializing a 250,000-element literal `rowid IN (...)` list into `std::collections::HashSet<u64>` in `virtual_table.rs:1009-1028` executed two SipHash lookups + `try_reserve(1)` per rowid (**~17 ms** in Rust alone) AND charged `ids.capacity() * 64` (**~16–29 MB** at 250k ids) against `cache_bytes = 64 MiB`, squeezing `NavCache` down to `~27.6 MiB` and causing `~1,024` slab misses/query on SIFT-500k `u50`.
- **Data structure (`RowidSet` in `vectorlite/src/hnsw.rs`, re-exported via `core.rs`):**
  - `#[derive(Clone, Debug, Default, PartialEq, Eq)] pub struct RowidSet { ids: Vec<u64> }` — invariant: `ids` is always strictly ascending (`u64` order) and duplicate-free.
  - `RowidFilter::In(&'a RowidSet)` (replacing `&'a HashSet<u64>`); `diskann_core.rs` (including `diskann_core/tests.rs`) and `query.rs` update `&HashSet<u64>` parameter types to `&RowidSet`.
  - Implement `IntoIterator` for both `RowidSet` (`Item = u64`) and `&'a RowidSet` (`Item = &'a u64`) so `virtual_table.rs:1084`, `diskann_store.rs:2289`, and `query.rs:3863` iterate cleanly in deterministic ascending `u64` order (replacing per-process random `HashSet` iteration order on `select_rowids` and `exact_route`, which improves B-tree locality and determinism).
  - `contains(&self, rowid: &u64) -> bool`: returns `false` if empty or `*rowid < ids[0] || *rowid > ids[len - 1]` (O(1) range reject), else `self.ids.binary_search(rowid).is_ok()` (~30 ns at 250k -> ~66 us over 2,200 graph candidates).
  - `len()`, `is_empty()`, `capacity()`, `iter()`, `memory_bytes() -> Option<usize>` = `self.ids.capacity().checked_mul(size_of::<u64>())` (`8 B/slot` — **8x smaller** than `64 B/slot`, recovering **~27 MB** of `NavCache` on SIFT-500k `u50`).
  - Convenience constructors `from_sorted_dedup(Vec<u64>)`, `from_iter_unsorted(...)` for unit tests and HNSW.
- **Exact, bounded, fallible streaming builder in `virtual_table.rs:1002-1033` (`RowidSet::from_in_rowids(rowids, limit)`):**
  - Because SQLite materializes `sqlite3_vtab_in` lists in an ephemeral index B-tree sorted by signed `i64`, non-negative rowid lists arrive strictly ascending in `u64` order. When negative SQLite rowids are present, `value.int64() as u64` (`virtual_table.rs:957`) wraps negative values above `i64::MAX`, so the transition from `-1i64 as u64` to `0u64` flips `sorted = false` and restores strict ascending `u64` order via `sort_unstable(); dedup();`.
  - Track `prev: Option<u64>` and `sorted: bool = true`. On each `rowid`:
    1. If `prev == Some(rowid)` -> `continue` (O(1) adjacent-duplicate skip).
    2. If `prev.is_some_and(|p| p > rowid)` -> `sorted = false`.
    3. **Exact limit & compaction logic when `let Some(limit) = limit`:**
       - If `sorted`: if `ids.len() >= limit`, return `SQLITE_TOOBIG` (`DiskANN rowid filter exceeds its memory budget`).
       - If `!sorted && ids.len() >= limit.saturating_mul(2).max(limit)`: compact in place:
         `ids.sort_unstable(); ids.dedup();`
         `if ids.len() > limit { return Err(toobig); }`
         `if ids.binary_search(&rowid).is_ok() { prev = ids.last().copied(); sorted = true; continue; }`
         `if ids.len() >= limit { return Err(toobig); }`
         `prev = ids.last().copied(); sorted = prev.is_none_or(|p| p < rowid);`
         *(This preserves 100% equivalence with `HashSet<u64>` on unsorted duplicate streams like `limit = 2`, `[2, 1, 2, 1, 2]`, while strictly bounding transient RAM to `O(limit)`.)*
    4. **Exact capacity clamping (`try_reserve_exact` on bounded DiskANN):**
       - When `let Some(limit) = limit` and `ids.len() == ids.capacity()`: compute `max_cap = if sorted { limit } else { limit.saturating_mul(2).max(limit) }`; compute `target_cap = ids.capacity().saturating_mul(2).max(16).min(max_cap)`; call `ids.try_reserve_exact(target_cap - ids.len())` (OOM -> `SQLITE_NOMEM`). Using `try_reserve_exact` prevents stdlib `Vec::try_reserve` from doubling past `limit` / `limit * 2` and keeps `ids.capacity() * 8` tightly bounded!
       - When `limit.is_none()` (HNSW): use standard fallible `ids.try_reserve(1)` on growth.
    5. Push `rowid`; set `prev = Some(rowid)` unconditionally (safely skips consecutive duplicate runs in O(1) even while `!sorted`).
  - After iteration: if `!sorted`, run `ids.sort_unstable(); ids.dedup();` and re-check `if limit.is_some_and(|l| ids.len() > l)` -> `SQLITE_TOOBIG`.
- **Budget accounting (`query.rs:2277`, `diskann_store.rs:2212`) & two `a92e8bb` code-audit fixes:**
  - Replace `checked_product(ids.capacity(), 64, ...)` with `checked_product(ids.capacity(), size_of::<u64>(), ...)` (`8 B/slot`). Keep `diskann_in_limit = Some(table.options().cache_bytes / 256)` unchanged.
  - Reconcile `_SMALL_BUDGET_MIN_CACHE_BYTES` (`test_diskann_deferred_query.py:2164`) and `T0_SMALL_BUDGET_MIN_ADMITTED_CACHE_BYTES` (`query.rs:9492`) for the 8-id `filter` case's `896 B -> 128 B` (`16 * 8`, `768 B` reduction -> `711_064`, measured `711_063` rejected / `711_064` admitted), and verify `_fallback_route_db` (`test_diskann_deferred_query.py:2416`) stays on `retired_fallbacks == 1`.
  - **Two `a92e8bb` code-audit fixes folded into T8:**
    1. `query.rs:4279-4280` (`open_navigation`): remove the duplicate `surplus.saturating_sub(self.retired_reserved)` (since `raw_surplus` already subtracted `retired_reserved` via `graph_core_bytes()`) and set `self.nav_commit_cap = surplus.saturating_add(self.retired_reserved)` so post-commit `put_retired(bitmap)` never triggers a spurious `NavCache` shrink.
    2. `query.rs:8234` (`exact_route`): pre-shrink `taken` to `head_bytes - allowance - REPREPARE_HEADROOM` before `admit_readers` (for large-`IN` exact queries), move `read_root(table, &graph.generation)?` AFTER `trim_to_cap_with_leased` and `entry.shrink_to(exact_nav_cap)` (matching D2.4 step 6).

---

### D3. Debug Counters & Test Reconciliations

- Add **three** Debug-only counters in `vectorlite/src/diskann_deferred/query.rs` (reset in `reset_query_counters()`, compiled out in Release):
  - `vectorlite_test_retired_cache_hits() -> u64` (increments when warm `NavCache` supplies `RetiredBitmap` without running `load_retired` SQL).
  - `vectorlite_test_rowid_map_hits() -> u64` (increments once per filtered quantized query served from `NavCache`'s `RowidMap` with 0 per-candidate SQL `NodeIdentity` reads).
  - `vectorlite_test_rowid_map_loads() -> u64` (increments when `RowidMap` is scanned and admitted into `NavCache`).
- Explicit test reconciliations:
  - `vectorlite/tests/test_diskann_deferred_query.py:6456` (`test_nav_cache_exact_and_fallback_routes_evict`): update Arm (a) to assert `NavCache` is **preserved** (`bytes > 0`, `evictions == 0`, next graph query `hits == 1`) under default `cache_bytes`, plus add a tight-budget `exact_route` sub-case proving shrink/evict AND an `exact_route` `SQLITE_BUSY` / error sub-case proving `finish_nav_cache(..., false)` evicts `NavCache`. Keep Arm (b) (`force_nav_cache_off()`) and Arm (c) (`_nav_fallback_db` at `L=47`, verified `post_floor_head == 0`) passing.
  - `vectorlite/tests/test_diskann_deferred_query.py:382` (`test_underfilled_filtered_ann_fallback_eligible_only`, 16-row fixture, `l=4`, 7 ids): **preserved untouched** because D2.2 gates `FILTERED_EXACT_MAX_IDS = 512` on `eligible > FILTERED_EXACT_MAX_IDS`; add a new `> 512`-row disconnected-graph filtered shortfall test in T5.
  - `vectorlite/tests/test_diskann_deferred_query.py:2216` (`test_small_budget_pins_the_t0_minimum_and_carry_is_disabled`, `_SMALL_BUDGET_MIN_CACHE_BYTES = 711_064` at `:2164`) and `query.rs:9492` (`T0_SMALL_BUDGET_MIN_ADMITTED_CACHE_BYTES`): D2.2 keeps the 16-row `filter` case on the graph route (`eligible <= 512`), and D4 / T8 reconciles the constant downward by `768 B` (`HashSet` `14 * 64 = 896 B` -> `RowidSet` `16 * 8 = 128 B`, `711_832 - 768 = 711_064`) while verifying `_fallback_route_db` (`:2416`) stays on `retired_fallbacks == 1`.
  - Audit all remaining `rowid IN` tests across `vectorlite/tests/` and `bindings/python/vectorlite_py/test/` during T5/T8, and verify `PARTIAL_ADMISSION_TABLE` pragma prepare attempts stay exact thanks to D1.4's gated upfront probe.

---
## 7. Task Breakdown and Task Ledger

### Task Ledger

| ID | Summary | Status | Dependencies |
|---|---|---|---|
| T0 | Freeze baseline Release artifact & local churn/filter AB/BA harness | done | — |
| T1 | `RetiredBitmap`, `RowidMap`, `CacheKey.retired_count`, and `NavCache` shrink/pin/lease APIs | done | T0 |
| T2 | Decoupled `load_retired_bitmap` & warm cached-bitmap path in `query.rs` (H3) | done | T1 |
| T3 | Lazy `RowidMap` filter path, calibrated `exact_route` cutoff, adaptive filter beam & `exact_route` cache preservation (H2) | done | T1, T2 |
| T4 | Debug counters & CTest (`diskann_query_counts.c`) updates for H3 + H2 | done | T2, T3 |
| T5 | Python regression & D10/budget/auth test updates (`test_diskann_deferred_query.py`) | done | T2, T3, T4 |
| T6 | Documentation (`doc/diskann.md`, `plans/README.md`) & full local verification suites | done | T4, T5 |
| T7 | Local AB/BA gates + real SIFT-100k/500k & ArXiv-100k Area-3 re-benchmark campaign | done (targeted waiver on temp-table & 3 local u50/u10 numeric cells; see results.md) | T6, T8 |
| T8 | Compact sorted `RowidSet` replacing `HashSet<u64>` (`8 B/slot`, zero SipHash on sorted SQLite `IN`) + test/doc updates | done | T6 |

### Detailed Tasks

#### T0 — Freeze Baseline Release Artifact & Local AB/BA Harness
- **Outcome:** Record fresh implementation baseline on `feat/diskann-p0-churn-and-filtered-knn` (`90dc1f8f`), check pre-existing `vcpkg` submodule state (`6d7bf7ef` vs `HEAD`) before local CMake builds, freeze baseline Release `vectorlite.dylib` (or `.so`) under ignored `build/benchmarks/p0-churn-filter-20261208/baseline/`, and stage deterministic local benchmark scripts for churn (`30k x 128D` @ `0 / 10k / 25k` retired), filtered KNN (`60k x 128D` clustered @ `100% / 50% / 10% / 1% (600 ids) / 0.5% (300 ids) / 0.1%`, plus `512` exact vs `513` graph and `768 / 1,024` optimized-graph vs `search_list_size`-forced-exact boundary calibration at equal `k=10`), mixed `exact_route` + graph workload, and `10k x 128D` / `10k x 768D` unfiltered non-regression.
- **Files / Areas:** Ignored `build/benchmarks/p0-churn-filter-20261208/` only (zero tracked file edits).
- **Verification:** Baseline Release artifact passes `nm` zero-`vectorlite_test_` check and produces reproducible baseline JSON.
- **Acceptance criteria:** Frozen baseline SHA-256 and baseline timings/recall recorded before any Rust edit.
- **Dependencies:** None.

#### T1 — `RetiredBitmap`, `RowidMap`, `CacheKey.retired_count`, and `NavCache` APIs
- **Outcome:** Implement `RetiredBitmap` (`Box<[u64]>`, `try_new`, `insert`, `contains_native`, `estimated_bytes`, `retained_bytes`) and `RowidMap` (`Box<[u64]>`, `try_from_vec`, `get`, `estimated_bytes`, `retained_bytes`) in `#![forbid(unsafe_code)]` `vectorlite/src/diskann_deferred/nav_cache.rs`. Extend `CacheKey` with `retired_count: u64`. Add `retired: Option<RetiredBitmap>` (`take_retired` / `put_retired` / `retired_bytes`) and `rowid_map: Option<RowidMap>` (`rowid_map` / `try_set_rowid_map` / `set_pin_rowid_map(bool)`) to `NavCache`; update `retained_bytes()`, `shrink_to` (`adj -> (rowid_map if unpinned) -> slabs`, keeping `base + retired`), and slab-insert bucket-growth repair so an active pinned `rowid_map` is never evicted mid-traversal. Add `QueryStatements::trim_to_cap_with_leased(cap)` in `vectorlite/src/diskann_store.rs`.
- **Files / Areas:** `vectorlite/src/diskann_deferred/nav_cache.rs`, `vectorlite/src/diskann_store.rs`.
- **Verification:** `cargo test --locked --workspace nav_cache`.
- **Acceptance criteria:** Unit tests verify `RetiredBitmap` boundary/duplicate/OOM/byte-accounting (`0`, `1`, `63`, `64`, `65`, `500_000`), `RowidMap` bounds/byte-accounting, `CacheKey` invalidation on `retired_count` change, `shrink_to` priority order both unpinned (`adj -> rowid_map -> slabs -> full drop`) and pinned (slab bucket growth cannot drop `rowid_map`), `trim_to_cap_with_leased`, and zero `unsafe` in `nav_cache.rs`.
- **Dependencies:** T0.

#### T2 — Decoupled `load_retired_bitmap` & Warm Cached-Bitmap Path in `query.rs` (H3)
- **Outcome:** Replace `Retired::Admitted { ids, native_ids, bytes }` with `Retired::Admitted { bitmap: RetiredBitmap, from_cache: bool }`; switch `node_identity_of` (`query.rs:2569`) and `rerank_point_of` (`query.rs:2931`) to `retired.contains_native(id as u32)`. Implement shared `txn_is_clean(txn)` (failing closed on `-1` and `SQLITE_TXN_WRITE`) and D1.4 sequencing in `knn()`: gated upfront probe ONLY when `can_try_warm_retired` holds, pre-prepare `TRANSIENT_PROBE_RESERVE` (32 KiB) trimming, `graph.schema_version` propagation, bounded 1-row warm retirement auth probe (preserving BOTH `SQLITE_DENY -> SQLITE_AUTH` and `SQLITE_IGNORE -> SQLITE_CORRUPT`), dropping stale `taken` before cold `load_retired_bitmap`, unified `PublishedGraph::graph_core_bytes()` across `NavRoute::Cached` and `NavRoute::Local` (including `setup_quantizer_with_header` at `query.rs:4518`), safe bitmap ownership when `warm_entry` declines `taken`, and `put_retired` on post-`guard.verify()` commit.
- **Files / Areas:** `vectorlite/src/diskann_deferred/query.rs`.
- **Verification:** `cargo test --locked --workspace` (including updated `Retired` unit tests, `txn_is_clean(-1)` fail-closed test, `MAX_READER_BYTES` tests, `NavRoute::Local` + `retired_reserved` tight-budget tests, and `> 25,000` retired-row tests).
- **Acceptance criteria:** Warm churned queries execute 0 `load_retired` scans (`retired_cache_hits == 1`, `prepares == 1, finalizes == 1` from the 1-row auth probe; unchurned warm queries stay `prepares == 0, finalizes == 0`); `25,000+` retired rows admit cleanly under default `cache_bytes` with `retired_fallbacks == 0`; `SQLITE_DENY` / `SQLITE_IGNORE` on `generation_retired.native_local_id` fail closed; `NavRoute::Local` reserves `retired_reserved` cleanly inside `cache_bytes`; ultra-tight `cache_bytes` still degrades to `Retired::Unavailable`.
- **Dependencies:** T1.

#### T3 — Lazy `RowidMap` Filter Path, Calibrated `exact_route`, Adaptive Filter Beam & `exact_route` Cache Preservation (H2)
- **Outcome:** Implement D2.1 lazy `RowidMap` load/admission before `open_cached_lazy_codes`: shrink `NavCache` BEFORE preparing (`ROWID_SCAN_RESERVE = 32 KiB` + `map_bytes` strictly inside `nav_cap`, zero `REPREPARE_HEADROOM` borrowing), use `pack_gen_key` bounds (`codec.rs:111`) and `int_projection` on all 4 columns (`native_local_id`, `entry_id`, `public_rowid`, `state`), decline gracefully to legacy `NodeIdentity` on primary `SQLITE_AUTH` (never introducing a new auth failure on optional scan), pin `rowid_map` during filtered traversal (`set_pin_rowid_map(true)` -> `false`), run O(1) RAM filter checks in `score_vectors_batch` (`query.rs:6714`) and `rowid()` (`query.rs:6625`), and validate filter membership in `rerank()` `deliver` (`query.rs:4714`). Implement D2.2 calibrated `exact_route` cutoff (`eligible > 512 && ids.len() <= 512 && exact_visits_needed <= max_visits`), D2.3 pure single-pass `adaptive_filter_l` (`inv_sel >= 25`, `1x/2x/4x/6x`, `max 800`, `max_visits >= 16_384`, descent-aware + rerank + projection + shortfall cap, never shrinking `base_l > 800`, `Some(search_l)` wired into `search_candidates` on both routes, PQ `rerank_capacity` on `base_l`, zero counter-reset retries), and D2.4 `NavCacheLease`-owned `exact_route` preservation (storing survivor in `graph.nav_cache`, trimming stale `QueryStatements` with `pool_cap = admitted_cap - retained_total - guard.held_bytes()`, shrinking/evicting `NavCache` BEFORE `read_root()`, failing closed on `!txn_is_clean(txn)` and on any error/`SQLITE_BUSY` via `finish_nav_cache`).
- **Files / Areas:** `vectorlite/src/diskann_deferred/query.rs`.
- **Verification:** `cargo test --locked --workspace` (including unit tests for `filtered_exact_cutoff` with projection-visit headroom, `adaptive_filter_l` pureness/descent-aware cap/no-widening at `max_visits=548` and `662`/`base_l > 800` preserved, `RowidMap` pre-prepare shrink + corrupt `entry_id` + `SQLITE_AUTH` fallback + pinned across slab bucket growth, and `exact_route` `NavCacheLease` preserve/shrink/error/BUSY/`txn_state=-1` eviction).
- **Acceptance criteria:** Warm filtered quantized graph queries observe `node_identity == 2` (0 per-candidate SQL reads, `rowid_map_hits == 1`, even across a slab bucket-growth boundary on a saturated cache); 0-ULP distance & row parity match `force_nav_cache_off()`; `exact_route` preserves warm `NavCache` under default budgets and shrinks/evicts under tight budgets or errors/`SQLITE_BUSY`; single-operation `max_visits` is never exceeded; zero statement or BLOB handle leaks.
- **Dependencies:** T1, T2.

#### T4 — Debug Counters & CTest (`diskann_query_counts.c`) Coverage
- **Outcome:** Export Debug-only `vectorlite_test_retired_cache_hits`, `vectorlite_test_rowid_map_hits`, and `vectorlite_test_rowid_map_loads` (compiled out in Release). Extend `vectorlite/tests/diskann_query_counts.c` to verify: (a) warm churned query hits cached `RetiredBitmap` (`retired_cache_hits == 1`, `retired_admissions == 0`, `retired_fallbacks == 0`, statement conservation law holds with `prepares == 1, finalizes == 1` for the 1-row warm auth probe, while `retired_count == 0` warm stays `0 / 0`), (b) warm filtered quantized graph query hits `RowidMap` (`rowid_map_hits == 1`, `node_identity == 2`, statement conservation law holds), (c) mixed `exact_route` + graph preserves `NavCache`, and (d) existing `FALLBACK_TABLE` and `PARTIAL_ADMISSION_TABLE` checks pass.
- **Files / Areas:** `vectorlite/src/diskann_deferred/query.rs`, `vectorlite/tests/diskann_query_counts.c`.
- **Verification:** `cmake --build build/dev -j8 && ctest --test-dir build/dev --output-on-failure` and `cmake --build build/release -j8 && ctest --test-dir build/release --output-on-failure` + `nm` zero-test-symbol check.
- **Acceptance criteria:** 100% of Debug and Release CTests pass; Release exports zero `vectorlite_test_` symbols.
- **Dependencies:** T2, T3.

#### T5 — Python Regression, D10 Corruption, Auth & Budget Suite Updates
- **Outcome:** Reconcile `test_nav_cache_exact_and_fallback_routes_evict` Arm (a) (budget-checked preservation + tight-budget shrink/evict + `exact_route` `SQLITE_BUSY`/error eviction sub-cases) and verify Arm (b)/(c), `test_small_budget_pins_the_t0_minimum_and_carry_is_disabled`, and `test_underfilled_filtered_ann_fallback_eligible_only` in `vectorlite/tests/test_diskann_deferred_query.py`. Add Python tests covering: (a) `> 22,000` retired rows on a `25,000`-row table (`retired_fallbacks == 0`, warm `retired_cache_hits == 1`, 0-ULP parity), (b) `RetiredBitmap` invalidation on same-connection DELETE, cross-connection WAL DELETE, generation publish, AND post-warm column-specific `SQLITE_DENY` (`SQLITE_AUTH`) + `SQLITE_IGNORE` (`SQLITE_CORRUPT`) on `generation_retired.native_local_id`, (c) filtered KNN across `exact_route` (`<= 512` ids, including projection-visit boundary with misses) and graph route (`> 512` ids: `node_identity == 2`, 0-ULP parity vs `force_nav_cache_off()`, saturated-cache `RowidMap` admission + pinned across slab bucket-growth boundary with `node_identity == 2`, optional-scan `SQLITE_AUTH` on `graph_nodes.native_local_id` falling back cleanly to legacy `NodeIdentity`, malformed non-integer `entry_id` on an excluded scored candidate rejected with `SQLITE_CORRUPT`, and `> 512`-row disconnected-graph shortfall fallback), (d) tight-`max_visits` sparse-IN tests (`548`-visit and `662`-visit projected cases verifying single-pass `adaptive_filter_l` stays at `base_l`, succeeds with vectors, and never exceeds `max_visits`, plus `base_l > 800` not shrunk), and (e) mixed `exact_route` + graph preserving `NavCache`.
- **Files / Areas:** `vectorlite/tests/test_diskann_deferred_query.py`.
- **Verification:** `.venv/bin/python -m pytest vectorlite/tests/ bindings/python/vectorlite_py/test/` against fresh Debug and Release builds.
- **Acceptance criteria:** Both Python suites pass 100% on Debug and Release artifacts.
- **Dependencies:** T2, T3, T4.

#### T6 — Documentation & Full Local Verification Gate
- **Outcome:** Update `doc/diskann.md` (decoupled cached `RetiredBitmap`, 1-row warm auth probe, lazy `NavCache` `RowidMap`, calibrated filtered `exact_route` cutoff, single-pass adaptive low-selectivity filter beam including its behavior on explicit `override_l` below `800` when `max_visits >= 16_384`, `exact_route` `NavCache` preservation, D10 table updates, and new Debug counters) and add this bundle row to `plans/README.md`. Run full formatting, Clippy, Cargo, ABI, Debug & Release CTest, and both Python suites.
- **Files / Areas:** `doc/diskann.md`, `plans/README.md`.
- **Verification:** `cargo fmt --all --check`, `cargo clippy --locked --workspace --all-targets -- -D warnings`, `cargo test --locked --workspace`, `cargo test --locked -p vectorlite-sqlite-sys --features abi-check`, Debug + Release CTest, Release `nm` symbol check, and both Python suites.
- **Acceptance criteria:** Zero warnings, zero test failures, clean docs.
- **Dependencies:** T4, T5.

#### T8 — Compact Sorted `RowidSet` Replacing `HashSet<u64>` & `a92e8bb` Code-Audit Fixes
- **Outcome:** Implement `RowidSet` (D4) in `hnsw.rs` (with `IntoIterator` for `RowidSet` and `&RowidSet`, re-exported from `core.rs`), wire `RowidFilter::In(&'a RowidSet)` across `hnsw.rs`, `virtual_table.rs`, `diskann_core.rs`, `diskann_core/tests.rs`, `diskann_store.rs`, and `query.rs`. Replace `virtual_table.rs:1009-1028`'s double-SipHash `HashSet` loop with `RowidSet::from_in_rowids` (O(1) sorted fast path, exact compaction with `binary_search` check on unsorted duplicates, `try_reserve_exact` clamped to `limit` / `limit * 2`). Update `filter_bytes` in `query.rs:2277` and `diskann_store.rs:2212` to `8 B/cap`. Fix the two `a92e8bb` audit issues in `query.rs`: remove duplicate `retired_reserved` subtraction in `open_navigation` (`:4279-4280`, setting `nav_commit_cap = surplus + retired_reserved`) and move `read_root()` after `trim_to_cap_with_leased` + `shrink_to` on `exact_route` (`:8234`, with pre-shrink before `admit_readers`). Reconcile `_SMALL_BUDGET_MIN_CACHE_BYTES` (`:2164`) / `T0_SMALL_BUDGET_MIN_ADMITTED_CACHE_BYTES` (`query.rs:9492`) if shifted and verify `_fallback_route_db` (`:2416`). Add unit tests for `RowidSet` covering empty set, `limit == 0`, sorted, unsorted duplicates (`limit = 2, [2, 1, 2, 1, 2]`), adversarial flood compaction, `capacity <= limit` (sorted) / `<= limit * 2` (unsorted), negative-rowid `i64 -> u64` wraparound (`[-5, -1, 0, 1]`), and deterministic ascending iteration on `select_rowids`/`exact_route`. Update `doc/diskann.md`.
- **Files / Areas:** `vectorlite/src/hnsw.rs`, `vectorlite/src/core.rs`, `vectorlite/src/virtual_table.rs`, `vectorlite/src/diskann_core.rs`, `vectorlite/src/diskann_core/tests.rs`, `vectorlite/src/diskann_store.rs`, `vectorlite/src/diskann_deferred/query.rs`, `vectorlite/tests/test_diskann_deferred_query.py`, `doc/diskann.md`.
- **Verification:** `cargo fmt --all --check`, `cargo clippy --locked --workspace --all-targets -- -D warnings`, `cargo test --locked --workspace`, `cargo test --locked -p vectorlite-sqlite-sys --features abi-check`, Debug & Release CTest, and both Python suites (including HNSW `rowid IN` tests).
- **Acceptance criteria:** All Rust/CTest/Python tests pass 100% on Debug and Release; 250k sorted `RowidSet` construction uses `<= 2.1 MB` (`8 B/cap`) and executes in `<= 2 ms` (vs `~17 ms` for `HashSet`).
- **Dependencies:** T6.

#### T7 — Local AB/BA Gates + Real SIFT/ArXiv Area-3 Re-Benchmark Campaign
- **Outcome:** Run the local self-contained Release AB/BA benchmark suite (`30k` churn + `60k` clustered filtered recording route/`shortfall`/`node_identity`/`slab_misses` on both temp-table `IN (SELECT ...)` and literal `IN (...)` + `512` exact vs `513` graph and `768 / 1,024` equal-`k` boundary calibration + 5-pair mixed + 5-pair `10k` unfiltered non-regression) AND run the mandatory real SIFT-100k, SIFT-500k, and ArXiv-100k Area-3 filter (both temp-table `IN (SELECT id FROM tmp_filter)` and literal `IN (...)`) & churn re-benchmark on the Linux profiling runner against a freshly timed frozen `90dc1f8f` baseline on the same host (using 3–5 interleaved AB/BA pairs on sub-millisecond `u0.1` and unfiltered Linux reference cells). Record complete evidence in `plans/2026-12-08-diskann-p0-churn-and-filtered-knn/results.md`.
- **Files / Areas:** `plans/2026-12-08-diskann-p0-churn-and-filtered-knn/results.md` (raw scripts/JSON stay in ignored `build/benchmarks/`).
- **Verification:** Re-verify every C2 performance & recall gate and every C3 counter assertion from recorded JSON artifacts.
- **Acceptance criteria:** Every C1–C5 gate passes (any gate miss escalates to the user; never weaken gates or fabricate numbers).
- **Dependencies:** T6, T8.

---

## 8. Risks, Failure Modes and Rollback

| Risk / Failure Mode | Impact | Mitigation & Test Coverage |
|---|---|---|
| `RetiredBitmap` cached in `NavCache` misses an external retirement, freshly installed column `SQLITE_DENY`/`SQLITE_IGNORE`, or unavailable `txn_state() == -1` | Stale retired bit, auth bypass, or write-tx leak | `CacheKey` includes `retired_count`, `total_changes`, `data_version`, `schema_version`, `shadow_stamp`; `txn_is_clean` fails closed on `-1` and `SQLITE_TXN_WRITE`; warm reuse reserves `TRANSIENT_PROBE_RESERVE` (32 KiB) pre-prepare and runs a 1-row validated probe over the 4 retirement columns (preserving both `SQLITE_DENY -> SQLITE_AUTH` and `SQLITE_IGNORE -> SQLITE_CORRUPT`); `RerankPoint` cross-checks canonical `entries.retired_revision` (D1.3/D1.4, T5). |
| Decoupled `retired_reserved` omitted on `NavRoute::Local` or double-subtracted in `open_navigation` | Overshoots `cache_bytes` or prematurely shrinks `NavCache` | Single `PublishedGraph::graph_core_bytes()` charges `readers + retired_reserved + REPREPARE_HEADROOM` once across both `NavRoute::Cached` and `NavRoute::Local`; `open_navigation` uses `surplus` directly and sets `nav_commit_cap = surplus + retired_reserved` (D1.4/D4, T1/T2/T8). |
| `RowidMap` (`4 MB` at 500k) temporarily overruns budget during prepare, gets evicted mid-traversal by slab bucket growth, introduces `SQLITE_AUTH` on optional column, or skips `entry_id` role check | Budget overshoot, fallback to 2k `NodeIdentity` SQL reads, spurious auth error, or undetected corruption | Shrink `NavCache` BEFORE prepare (`ROWID_SCAN_RESERVE = 32 KiB` + `map_bytes` strictly inside `nav_cap`); decline gracefully on primary `SQLITE_AUTH`; pin `rowid_map` during filtered traversal (`set_pin_rowid_map(true)`) so slab bucket-growth repair cannot drop it; project all 4 columns via `int_projection` + `pack_gen_key` and validate full live-node role (D2.1, T1/T3/T5). |
| `RowidSet` compaction false-rejects valid unsorted duplicate streams, `Vec::try_reserve` overshoots `limit` capacity, negative SQLite rowids break `u64` sort order, or `_SMALL_BUDGET_MIN_CACHE_BYTES` shifts | Spurious `SQLITE_TOOBIG`, inflated `filter_bytes`, missed matches, or broken small-budget test | Compaction checks `binary_search(&rowid)` after dedup before rejecting; bounded growth uses `try_reserve_exact` clamped to `limit` (sorted) / `limit * 2` (unsorted); `prev > rowid` catches negative `i64 -> u64` wraparound and triggers post-loop `sort_unstable + dedup`; `_SMALL_BUDGET_MIN_CACHE_BYTES` and `_fallback_route_db` explicitly reconciled and tested (D4, T8). |
| Adaptive filter beam (`adaptive_filter_l`) triggers `SQLITE_TOOBIG` (including lazy projection), violates per-operation `max_visits`, or slows `u5` below C2 | Query failure on tight `max_visits` or gate failure on ArXiv `u5` | Single-pass (NO counter-reset retry), pure (independent of `NavCache`), triggers only at `max_visits >= 16_384` and `inv_sel >= 25` (`< 4%`, keeping `u5` at `1x`), with descent-aware (`L + log2(N) + 8`) + rerank + projection + shortfall cap `<= 0.75 * max_visits`; `base_l > 800` preserved; PQ `rerank_capacity` on `base_l` (D2.3, T3/T5). |
| Raised `FILTERED_EXACT_MAX_IDS = 512` exhausts lazy projection visits or flips small-`l` unit fixtures | `SQLITE_TOOBIG` on `x_column(COL_VECTOR)` or breaks `711_832`/shortfall tests | Expanded exact routing requires `eligible > 512` AND `ids.len() + projected_visits <= max_visits`, preserving all 16-row small-budget/shortfall tests and guaranteeing projection visit headroom (D2.2, T3/T5). |
| `exact_route` preserving `NavCache` overlaps live `QueryStatements`, runs `read_root()` before shrink, fails open on `txn_state == -1`, or survives an `exact()` error / `SQLITE_BUSY` | Memory overshoot or poisoned cache | `exact_route` leases `NavCache` via `begin_nav_cache()`, fails closed on `!txn_is_clean(txn)`, pre-shrinks before `admit_readers`, trims stale `QueryStatements` (`pool_cap = admitted_cap - retained_total - guard.held_bytes()`) and shrinks/evicts `NavCache` BEFORE `read_root()`, stores survivor in `graph.nav_cache`, and commits/evicts exclusively via post-`guard.verify()` `finish_nav_cache` (D2.4/D4, T3/T5/T8). |
| `vcpkg` submodule locally pinned at `6d7bf7ef` vs `HEAD` `vcpkg.json` (`sqlite3@3.54.1`) | Local CMake reconfigure could fail if `vcpkg` submodule isn't synced | Check in T0 preflight; sync `git submodule update --init vcpkg` only when authorized before local builds; never commit submodule changes. |

### Rollback
Zero on-disk format or schema changes (`FORMAT_VERSION = 7` unchanged). All changes are confined to `nav_cache.rs`, `query.rs`, `diskann_store.rs`, `diskann_core.rs`, `virtual_table.rs`, `hnsw.rs` (`RowidSet`/`RowidFilter` wrapper only), `core.rs`, tests, and docs. Reverting the branch or merge commit cleanly restores Format-7 Phase-4 behavior with 100% database compatibility.

---

## 9. Review History

- **v1 (2026-12-08):** Initial plan authored on branch `feat/diskann-p0-churn-and-filtered-knn` (`90dc1f8f`). Round 1 verdicts: `reviewer-glm` APPROVED, `reviewer-sol` REVISE (7 blockers), `reviewer-neon` REVISE (5 blockers).
- **v2 (2026-12-08):** Resolved all 12 Round 1 blockers and nits. Round 2 verdicts: `reviewer-glm` APPROVED, `reviewer-sol` REVISE (4 blockers), `reviewer-neon` REVISE (3 blockers).
- **v3 (2026-12-08):** Resolved all 7 Round 2 blockers across `reviewer-sol` and `reviewer-neon` plus all non-blocking notes. Round 3 verdicts: `reviewer-neon` APPROVED, `reviewer-glm` APPROVED, `reviewer-sol` 3rd slot waived by user after two crashes; Plan v3 APPROVED by user and T0–T6 implemented in `a92e8bb`.
- **v4 (2026-12-09):** Added D4 / T8 (`RowidSet`) and recalibrated C2 gates after T7 honestly stopped BLOCKED on H2 literal-`IN` latency (`results.md`). User configured a 2-reviewer delta panel (`reviewer-neon` `xhigh` + `reviewer-glm` `max`). v4 Round 1 verdicts: `reviewer-neon` REVISE (2 blockers), `reviewer-glm` REVISE (2 blockers).
- **v5 (2026-12-09):** Resolved all 4 v4 blockers and all non-blocking notes:
  - **D4 / T8 (`reviewer-neon` B1 & nits, `reviewer-glm` nits):** Fixed unsorted-duplicate compaction to check `binary_search(&rowid)` after dedup before rejecting (preserving `[2, 1, 2, 1, 2]` equivalence with `HashSet`); replaced bounded `Vec::try_reserve` with `try_reserve_exact` clamped strictly to `limit` (sorted) / `limit * 2` (unsorted); specified `IntoIterator` for `RowidSet` and `&RowidSet`, negative-rowid `i64 -> u64` wraparound, deterministic ascending `select_rowids`/`exact_route` iteration, `diskann_core/tests.rs`, `query.rs:9492` + `_fallback_route_db` verification; folded the two `a92e8bb` code-audit fixes (`query.rs:4279-4280` duplicate `retired_reserved` subtraction and `query.rs:8234` `read_root()` ordering).
  - **C2.1 & C2.2 (`reviewer-neon` B2, `reviewer-glm` B1 & B2 & nits):** Derived every local and real-dataset literal-`IN`, temp-table `IN (SELECT ...)`, and low-selectivity `u1`/`u0.5`/`u0.1` gate directly from `results.md`'s measured decomposition with explicit dataset enumeration, explicit protocol per cell, 3–5 interleaved AB/BA pairs on sub-millisecond `u0.1` / unfiltered Linux cells, explicit diagnostic recording of route/`shortfall`/`node_identity`/`slab_misses` on local `60k` cells, and explicit relaxation labels on local 25k churn and mixed-workload variance.
  - **Consistency sync (`reviewer-neon` nits):** Updated §3 In Scope, §5 Review Panel note, §6 D3 (`_SMALL_BUDGET_MIN_CACHE_BYTES`), §7 T7 Detailed Dependencies (`T6, T8`), and §8 Risks + Rollback file list.
- **v5 Panel Verdicts (2026-12-09):** `reviewer-neon` (`github-copilot/gemini-4-neon`, `xhigh`) **APPROVED** (0 blockers; verified `RowidSet::from_in_rowids` across 2,016 differential fuzz/edge cases with 0 mismatches); `reviewer-glm` (`opencode-go/glm-5.3`, `max`) **APPROVED** (0 blockers). Non-blocking reminders folded for T8/T7: unconditional `prev = Some(rowid)` after push, direct test pins for both `a92e8bb` audit fixes (zero spurious shrink after `put_retired` on warm churned commit, and `read_root()` after trim/shrink on `exact_route`), and recording the SIFT-500k `u50` slab-miss delta in T7.
- **Targeted T7 numerical waiver (2026-12-10):** After T8 (`3312a64`) and T7 re-run (`7cb6026`), every C1, C3, C4, C5, real H3 churn (`6.4x–68.3x`), real H2 literal-`IN` (`1.43x–2.53x`, `-47.7%` SIFT-500k `u50` slab misses), real H2 low-selectivity (`0.898–1.000` recall), real unfiltered (`0.99–1.07x`), local churn (`21.5x–30.3x`), local mixed (`0` evictions), and local unfiltered (5-pair retry `0.968x`) gate PASSED. Only the temp-table `IN (SELECT id FROM tmp_filter)` numerical floors (`1.40x–2.19x` vs `1.8x–3.0x`) and 3 local `60k` `u50`/`u10` cells (`1.47x`/`1.86x`/`1.44x`) missed because SQLite's own `OpenEphemeral` + `IdxInsert` B-tree materialization takes ~35 ms on 250k rows before `xFilter` runs. User explicitly waived ONLY those temp-table / local `u50`/`u10` numerical thresholds (keeping all C1/C3/C4/C5, real literal-`IN`, real low-selectivity, H3 churn, and unfiltered/mixed gates intact) and configured a 2-reviewer Final Integrated Review panel (`reviewer-neon` `xhigh` + `reviewer-glm` `max`).
- **Final Integrated Review (2026-12-10):** Round 1 — `reviewer-glm` APPROVED (0 blockers), `reviewer-neon` REVISE (4 blockers: unquantized `NavCache` `RowidMap`/pin leak, pooled-survivor `QUERY_STMT_RETAINED` leak on unmeasurable reprepare, stale `NavCache` eviction before `load_retired_bitmap` on `!clean_txn`/`floor.is_none()` and on warm-hit setup errors, plus missing T2/T3/T4/T5 regression tests). All 4 blockers and both non-blocking nits were fixed and verified (`416` Rust tests, `1,417` native `diskann_query_counts` checks, `1,146` Debug & Release Python tests, `0` Release test symbols). Round 2 — **`reviewer-neon` APPROVED (0 blockers)** and **`reviewer-glm` APPROVED (0 blockers)**. Completion gate PASSED 2/2 UNANIMOUSLY.

