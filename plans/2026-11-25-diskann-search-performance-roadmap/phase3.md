# Phase 3: Bounded Non-Authoritative Cross-Query Navigation Cache

Canonical path: /Volumes/external/vectorlite/plans/2026-11-25-diskann-search-performance-roadmap/phase3.md

Plan version: v3
Date: 2026-12-02 (Asia/Shanghai)
Owner: lead
Status: COMPLETED — all tasks T0–T7 implemented and verified; Final Integrated Review PASSED 2/2 APPROVED on Round 2 (2026-12-03)

## 1. Original user request (verbatim)

`/review-gated-delivery do phase 3 first. Use deepseek flash for implementation`

Planning dialogue decisions confirmed by user on 2026-12-02:
- **Scope:** Pure Phase 3 bounded non-authoritative navigation cache (quantized header/params/root, packed code slabs, and compact 4-byte adjacency lists per `(instance_id, published_generation)` inside `cache_bytes`). Phase 1B/1C/1D/1E are explicitly deferred to a follow-up.
- **Activation & format:** Enabled by default with zero new SQL/DDL options and zero on-disk format change (`FORMAT_VERSION = 6` unchanged). Automatically fits within existing `cache_bytes` and declines/evicts cleanly on tight budgets.
- **Population & beyond-budget policy:** Lazy-memoized on demand with a hard `cache_bytes` cap (no multi-MB upfront zero-fill; once the cache reaches its admitted byte cap, stop admitting and serve misses through Format 6's operation-local read path).
- **Workspace base:** Latest `main` (`ac411595e218b0de6807c8f77019acf0438eb562`) in `/Volumes/external/vectorlite`.
- **Implementer model:** `opencode-go/deepseek-v4.1-flash` (workhorse tier).
- **Review panel update (user decision, 2026-12-02):** User removed `github-copilot/gpt-6.2-sol` after two stops and selected a 2-reviewer panel: `reviewer-neon` (`github-copilot/gemini-4-neon`, `xhigh`) and `reviewer-glm` (`opencode-go/glm-5.3`, `max`).

## 2. Goal

Cut warm-connection DiskANN `knn_search` latency on Format 6 by retaining a bounded, connection-local, strictly non-authoritative navigation cache on `DiskAnnTable` within the existing `cache_bytes` budget — eliminating repeated per-query code-slab reads, header/parameter reloads, multi-MB zero-fill allocations, and `NodeExpand` SQLite adjacency seeks — while keeping SQLite 100% authoritative for metadata, snapshot anchoring, `MutationGuard`, retirement eligibility, and exact canonical FP32 top-`R` reranking and projection.

## 3. Success criteria (all required)

### C1 — Correctness, 0-ULP FP32 parity, and fail-closed invalidation
- **Supported-state equivalence (strict):** For every query reachable through the supported SQL API across `auto`, `sq8`, `sq4`, `pq`, and `none` in both L2 and Cosine metrics, warm-cached queries return the **exact same rowids, in the exact same order, with 0-ULP identical canonical FP32 distance bits** as cold/uncached Format 6 (verified against `vectorlite_test_force_nav_cache_off()` and against exact canonical FP32 distance bits).
- **Exact canonical authority:** Every returned row's rowid, liveness (`current` + `entries` intervals + `generation_retired` agreement), and FP32 distance still come from fresh canonical SQLite reads (`RerankPoint` + `ExactPoint` projection on quantized routes; `NodeScore` + `ExactPoint` on `quantization=none`). A cached navigation hint can never fabricate a rowid, serve a retired/pending row, or emit an approximate/NaN distance.
- **Fail-closed invalidation & uncommitted-write exclusion:** Cache invalidates or bypasses immediately on:
  1. `instance_id`, `published_generation`, `source_revision`, `source_hash`, `config_hash`, `total_count`, or `root_local_id` change;
  2. active uncommitted write transaction (`sqlite3_txn_state(db, NULL) != SQLITE_TXN_NONE && != SQLITE_TXN_READ`, i.e., `SQLITE_TXN_WRITE` or `< 0`): bypasses and evicts `NavCache`, and never commits a cache populated during a write transaction — preventing `BEGIN`/`SAVEPOINT` -> DML -> `knn_search` -> `ROLLBACK`/`ROLLBACK TO` cache poisoning;
  3. same-connection committed SQL DML (`sqlite3_total_changes64` movement, including direct shadow `UPDATE`/`DELETE`);
  4. same-connection schema/DDL changes (`PRAGMA <quoted_schema>.schema_version` AND `ShadowStamp` movement — catching rename, drop, CTAS, rootpage-reusing `DROP+CREATE`, compact `VACUUM`, and rootpage-sum-preserving swaps);
  5. cross-connection committed writes (`PRAGMA <quoted_schema>.data_version` movement, including cross-connection `sqlite3_blob_write` and `publish`);
  6. write/maintenance/lifecycle hooks on `DiskAnnTable` (`arm_writer`, `suppress_writer_retention`, `select_rowids`, `destroy`, `rename`, `Drop`);
  7. any query error or `MutationGuard::verify()` `SQLITE_BUSY` failure (cache is committed back to `DiskAnnTable` only after `guard.verify()` succeeds).
- **Budget & visit invariants:** Existing tight-budget boundaries (`27,000`, `71,000`, `711,832`, `8,623,280`) and `max_visits` behavior remain preserved. A warm cache populated at small `L` never causes a subsequent larger-`L` or `IN`-filter query to fail `SQLITE_TOOBIG`.
- **Reentrancy, multi-cursor, & authorizer resilience:** `DiskannCallbackGuard` remains unchanged (recursive SQL callbacks still fail closed with `SQLITE_LOCKED`). Multi-cursor SQL self-joins (sequential `x_filter` calls holding concurrent `snapshot_anchor` cursors on one `DiskAnnTable`) coexist safely, and `NavCacheLease` / `nav_cache_in_use: Cell<bool>` provides defense-in-depth non-panicking uncached fallback (pinned by Rust unit tests). If a host authorizer denies `PRAGMA <schema>.data_version` or `PRAGMA <schema>.schema_version` (`SQLITE_AUTH`), the query disables cross-query caching and succeeds via uncached Format 6.

### C2 — Performance (hard gate, 5-pair interleaved AB/BA vs frozen `main` `ac41159`)
Frozen protocol (identical to Format 6 T7b): file-backed WAL, `synchronous=FULL`, host-default `cache_size = -2000` (2 MiB), `page_size = 4096`, `mmap_size = 0`, `k = 10`, 100 seeded queries (seed 43) on one warm connection, L2 metric, `degree = 32`, `build_list_size = 100`, `cache_bytes = 64 MiB`, `quantization = auto`, 5 interleaved AB/BA pairs (`A1 B1 B2 A2 ...`), median of per-run p50. No host PRAGMAs added on either side.

*(Note: these conservative warm gates supersede the pre-Format-6 roadmap's 15x–30x projection, which was relative to Format 5; relative to Format 5, meeting these gates yields ~8x–15x while Phase 1C/1E remain deferred.)*

| Cell (WAL/FULL, 2 MiB cache) | L | Frozen Format-6 baseline p50 (reference) | Required warm speedup (`A_p50 / B_p50`) |
|---|---:|---:|---:|
| `3000x128` | 10 | ~0.265 ms | **>= 1.15x** |
| `3000x128` | 50 | ~0.361 ms | **>= 1.30x** |
| `3000x128` | 100 | ~0.470 ms | **>= 1.40x** |
| `10000x128` | 10 | ~0.417 ms | **>= 1.50x** |
| `10000x128` | 50 | ~0.546 ms | **>= 1.70x** |
| `10000x128` | 100 | ~0.711 ms | **>= 1.80x** |
| `10000x768` | 10 | ~0.461 ms | **>= 1.50x** |
| `10000x768` | 50 | ~0.874 ms | **>= 2.20x** |
| `10000x768` | 100 | ~1.154 ms | **>= 2.50x** |

Additional non-regression gates:
- **Cold query #1:** Measured separately on fresh connections for `10000x128` and `10000x768` (L=10 and L=100); must not regress by more than 5% vs frozen Format-6 baseline.
- **`quantization=none`:** Warm latency across `3000x128`, `10000x128`, `10000x768` must not regress by more than 5% vs frozen Format-6 baseline.

### C3 — Mechanism evidence (observable, Debug build)
- Native CTest host (`vectorlite/tests/diskann_query_counts.c`, registered in Debug builds) proves:
  1. `prepares == finalizes` and `blob_opens == blob_closes` after cursor close on cold, warm, forced-error, fallback, and invalidated queries (zero SQLite handle retention across queries).
  2. Cold query #1 records `nav_cache_misses == 1`, populates slabs/adjacency lazily (`nav_cache_slab_misses > 0`, `nav_cache_adj_misses > 0`, `nav_cache_bytes > 0`), increments `code_slab_blob_reads` / `code_slab_sql_reads` on cold slab misses, and keeps `blob_opens == blob_closes <= 1`.
  3. Warm query #2 (same query on same connection) records `nav_cache_hits == 1`, `nav_cache_slab_hits > 0`, `nav_cache_adj_hits > 0`, `nav_cache_slab_misses == 0`, `nav_cache_adj_misses == 0`, `node_expand == 0`, `blob_opens == 0`, `code_slab_blob_reads == 0`, `code_slab_sql_reads == 0`, `code_bulk_loads == 0`, and returns bit-identical rows to cold query #1 and to `force_nav_cache_off()`.
  4. Owner-visit identity (`expansions + 2*scored + decision + rerank_reads + k` on quantized; `expansions + 2*scored + decision + 2*k` on `quantization=none`) holds identically on cold, warm, and uncached queries. Exact per-route SQL execution identities (accounting for `trace_callback` counting the two cache-key pragmas in `executions` while D2.2 excludes them from `setup`):
     - `counts_none` (`quantization=none`): uncached (`force_nav_cache_off`) `executions == terms` (`setup == 9`); cold `executions == terms + 2` (`setup == 9`); warm `executions + nav_cache_adj_hits == terms + 2` (`setup == 8`, `node_expand == 0`, `nav_cache_adj_hits == expansions`).
     - Quantized (`counts_ok`, `cq`): `executions <= terms` and `executions + nav_cache_adj_hits >= setup + expansions` (with `setup == 9` cold/uncached; `setup == 8`, `node_expand == 0`, `nav_cache_adj_hits == expansions` warm).
  5. `PARTIAL_ADMISSION_TABLE` (`cache_bytes=71000`) preserves `PARTIAL_ADMISSION_MAX_ATTEMPTS == 8` (pragma probes are gated on `post_reader_core > floor`, i.e., `quant_surplus > 0`).
  6. Same-connection write, cross-connection write, and `force_nav_cache_off()` each evict/bypass the cache cleanly and balance all SQLite handles, while Format-6 uncached `InMemory` / `MemoizedBlob` / `BlobStreaming` / `SqlStreaming` paths stay covered.
  7. Release artifact exports zero `vectorlite_test_` symbols (verified via `nm -gU`).

### C4 — Integration & C5 — Documentation
- `cargo fmt --all --check`, `cargo clippy --locked --workspace --all-targets -- -D warnings`, `cargo test --locked --workspace`, `cargo test --locked -p vectorlite-sqlite-sys --features abi-check`, Debug and Release CTest (plus Release `nm -gU` symbol check), and both Python suites (`bindings/python/vectorlite_py/test/` and `vectorlite/tests/`) pass cleanly against freshly built artifacts.
- `doc/diskann.md` updated with Phase-3 navigation-cache lifecycle, invalidation triggers (including `sqlite3_txn_state`, `PRAGMA data_version`, `PRAGMA schema_version`, and `select_rowids` eviction), `cache_bytes` budgeting, updated D10 table (same-connection `sqlite3_blob_write` and same-connection `sqlite3_backup`), Debug counters, and T7 measured warm/cold results.

## 4. Scope and non-goals

### In scope
- New safe-Rust module `vectorlite/src/diskann_deferred/nav_cache.rs` (`#![forbid(unsafe_code)]`, mounted via `#[path = "diskann_deferred/nav_cache.rs"] pub(crate) mod nav_cache;` in `vectorlite/src/diskann_store.rs`) implementing `NavCache`, `CacheKey`, `SlabCache`, `AdjCache`, conservative byte accounting, and `shrink_to(cap)`.
- `CachedQuantParams` in `vectorlite/src/diskann_quant.rs` storing parsed SQ8/SQ4/PQ parameters plus pre-encoded `root_codes` so warm queries build a per-query `QuantScorer` in RAM without reading `generation_codes` or re-encoding the frozen root.
- `Connection::txn_state(&self) -> c_int` wrapper in `vectorlite/src/sqlite.rs` calling `ffi::build_state_api().map(|api| unsafe { api.txn_state(self.db.as_ptr()) }).unwrap_or(-1)` (fail-closed, zero edits to `vectorlite/src/ffi.rs`, preserving `set_api`'s `require!` list and the `338-missing-build-txn-state` test).
- `DiskAnnTable::nav_cache: RefCell<Option<NavCache>>`, `nav_cache_in_use: Cell<bool>`, `NavCacheLease`, and eviction hooks in `vectorlite/src/diskann_store.rs` (`arm_writer`, `suppress_writer_retention`, `select_rowids`, `destroy`, `rename`, `Drop`).
- `CodeStore::CachedLazy`, deferred `read_graph_node(root)`, deferred `PRAGMA data_version` / `PRAGMA schema_version` / `txn_state` probing, fast-path `score_batch` skipping `(slab, index)` sort when all batch slabs hit cache, lazy cached `neighbors()`, and Debug-only D7 counters + `reset_query_counters()` + `vectorlite_test_force_nav_cache_off()` in `vectorlite/src/diskann_deferred/query.rs`.
- Updating `vectorlite/tests/diskann_query_counts.c`, `vectorlite/tests/test_diskann_deferred_query.py`, `doc/diskann.md`, and `plans/README.md`.
- 5-pair interleaved AB/BA benchmark + 0-ULP parity + cold-query campaign under ignored `build/benchmarks/phase3-nav-cache-20261202/`.

### Non-goals (explicitly deferred)
- **Phase 1B/1C/1D/1E** (batched `IN-K` rerank, single-`CASE` guards, lazy `x_column` projection, `k`-bounded output buffer, connection-scoped retained query SQL statements): deferred to a separate follow-up.
- **On-disk format changes:** `FORMAT_VERSION` stays `6`; zero schema, import, build, or descriptor changes.
- **New SQL options or PRAGMAs:** No `nav_cache` DDL option; no host PRAGMA changes from extension code.
- **Weakening `DiskannCallbackGuard`, cross-connection shared caches, background threads, caching authoritative `entries`/`current`/`retired` rows, or retaining SQLite `Statement`/`BlobHandle` handles across queries:** forbidden.
- **HNSW changes or modifying/vendoring `diskann` / `diskann-quantization` 0.60.0:** forbidden.

## 5. Planning decisions

- **Confirmed decisions:**
  1. Pure Phase 3 bounded non-authoritative navigation cache (codes + compact 4B adjacency + parsed quantizer params/root per `(instance_id, published_generation)`); keep 1C/1E out of this delivery.
  2. Enabled by default with zero new SQL/DDL options; automatically bounded inside existing `cache_bytes`; D10 updated for unsupported direct shadow edits.
  3. Lazy-memoized on demand with hard `cache_bytes` cap (admit-until-full; no upfront multi-MB zero-fill; misses fall back cleanly to Format 6 operation-local reads).
  4. Conservative warm-connection AB/BA gates (1.15x–2.50x vs Format 6) + cold query #1 non-regression + `quantization=none` non-regression + 0-ULP FP32 parity.
  5. Base directly on latest `main` (`ac41159`) in `/Volumes/external/vectorlite`; implement with `opencode-go/deepseek-v4.1-flash`; 2-reviewer panel (`reviewer-neon` + `reviewer-glm`).
- **Rejected alternatives:**
  - Bundling Phase 1C + 1E now — deferred to keep review surface and blast radius focused.
  - Code-slabs-only cache — leaves 15–102 SQLite `NodeExpand` seeks per query.
  - All-or-nothing eager bulk load on query #1 — causes cold-query warmup stall and gives 0 benefit when dataset > `cache_bytes`.
  - Opt-in `nav_cache=on|off` DDL option — unnecessary SQL/descriptor surface.
  - LRU/FIFO eviction on full cache — DiskANN traversal always starts at the medoid, so admit-until-full naturally retains hot upper-graph hubs without leaf-node thrashing.
- **Assumptions:**
  - `PRAGMA <quoted_schema>.data_version` and `PRAGMA <quoted_schema>.schema_version` work on `main`, `temp`, `:memory:`, and attached databases in SQLite >= 3.38 (empirically verified on host SQLite 3.50.4), and `SQLITE_AUTH` degrades cleanly to uncached Format 6.
  - `sqlite3_txn_state(db, NULL)` is present in DiskANN's required SQLite 3.38 API prefix (`ffi.rs:590–627`).
  - All existing visit accounting and tight-budget floors remain unchanged.
- **Open questions:** None.

## 6. Baseline (captured 2026-12-02 before any source or plan edit)

- **HEAD:** `ac411595e218b0de6807c8f77019acf0438eb562` on branch `main` (in sync with `origin/main`).
- **`git status --porcelain`:** `?? .cache-tmp/` (pre-existing user directory; tracked working tree clean).
- **SHA-256 fingerprints of files this work may touch:**

```text
b44560ece66b9187aa8a8f2f99a4b4259f1f0ab1b4ca9a06b6000ef01daa4b01  vectorlite/src/diskann_store.rs
f90593c37b1f4783e12384bdac9634a1ef2a5166ae040525b1062f4eeaba596f  vectorlite/src/diskann_deferred/query.rs
643dbe78a26b64e0559af6fc4a2014ab58a6b7b54dc88d9846a28d12ed03dfbf  vectorlite/src/diskann_deferred/codec.rs
4504c44a639b553ba1619ecb0c5069008aab74300e6709b43025e780a20ea29c  vectorlite/src/diskann_quant.rs
e639f11c6dffe09ef1191b612fd35aa5a0a7806fe60c6b3cc52965818a7fbe69  vectorlite/src/diskann_core.rs
ac0bbb1e87536987c1dbd9664da4348a722ec4c8b3fb14e2eab5027b3f0f4b72  vectorlite/src/sqlite.rs
7423b8c088398f430eee01f93623a16d497fd8b60058ff116c7807707ef328b2  vectorlite/src/ffi.rs
50890d60c8616bc55c8136e91bc7300a92b8f1c48e6904290e6f457641abd953  vectorlite/src/virtual_table.rs
1d51154c5f843c6f28f64c06eb0af9bb499f3c9162a122865eb43b9744d60606  vectorlite/tests/diskann_query_counts.c
abbb0b1e4333b8f88d21f36c9400181062ff1cd7e23b8166e9bf34fc5536a1fd  vectorlite/tests/test_diskann_deferred_query.py
00d1d7d0f1ca2efd503b78c91272ebb68853c57c9e95ef3959d68c56c18ee37a  vectorlite/tests/test_diskann_deferred_storage.py
abaf960d027429bd65d6338b405797d964540b4d120feb6966a5a694b4c47fe2  doc/diskann.md
49eaa4e0463b114a7146b4d3dfaf4c23ff581b486adee07d2732fc264973a6d2  plans/README.md
```

- **Reference Format-6 baseline p50** (from `doc/diskann.md`, WAL/FULL, default 2 MiB cache, `k=10`, 100 queries, `quantization=auto`; T0 will freeze fresh local `main` `ac41159` binary and measure same-session AB/BA):
  - `3000x128`: L=10 **0.265 ms**, L=50 **0.361 ms**, L=100 **0.470 ms**.
  - `10000x128`: L=10 **0.417 ms**, L=50 **0.546 ms**, L=100 **0.711 ms**.
  - `10000x768`: L=10 **0.461 ms**, L=50 **0.874 ms**, L=100 **1.154 ms**.

## 7. Architecture and design decisions

### D1. Connection-local `NavCache` ownership, RAII lease, and reentrancy safety

- `DiskAnnTable` (`vectorlite/src/diskann_store.rs`) gains two private, connection-local (`!Send`/`!Sync`) fields:
  - `nav_cache: RefCell<Option<NavCache>>`
  - `nav_cache_in_use: Cell<bool>`
- `nav_cache.rs` lives at `vectorlite/src/diskann_deferred/nav_cache.rs` (`#![forbid(unsafe_code)]`) and is mounted in `vectorlite/src/diskann_store.rs` via `#[path = "diskann_deferred/nav_cache.rs"] pub(crate) mod nav_cache;` (matching `codec`, `import`, `jobs`, `lifecycle`, and `schema`).
- `DiskannCallbackGuard` (`virtual_table.rs:63–97, 1056`) and `diskann_core::ACTIVE` (`diskann_core.rs:543–546`) remain completely unchanged: recursive SQL DiskANN callbacks still fail closed with `SQLITE_LOCKED`.
- At `knn()` start (after `release_writer()`), `DiskAnnTable::begin_nav_cache()` checks `nav_cache_in_use`:
  - If `true` (defense-in-depth against any nested Rust call), it returns `None`, so the nested call runs uncached Format 6 without panicking on `RefCell` borrow and without double-spending `cache_bytes`.
  - Otherwise it sets `nav_cache_in_use = true`, takes the `Option<NavCache>` out of `RefCell`, and returns an RAII `NavCacheLease<'a>` whose `Drop` unconditionally resets `nav_cache_in_use = false`.
- **Commit-only-on-verified-success:** `NavCacheLease::commit(cache)` stores `cache` back into `DiskAnnTable::nav_cache` **only after `MutationGuard::verify(table)?` returns `Ok(())`** and only when `txn_state` was non-write (`SQLITE_TXN_NONE` or `SQLITE_TXN_READ`). Any error, `SQLITE_BUSY`, `SQLITE_TOOBIG`, or early exit drops the taken `NavCache` instead of restoring partial or unverified state.
- **Zero SQLite handles retained:** `NavCache` holds **only** pure Rust owned buffers (no `Statement`, no `BlobHandle`, no `Connection`). Every SQLite statement and incremental BLOB handle stays strictly operation-scoped and is finalized/closed before `knn()` returns.

### D2. Exact `CacheKey`, transaction-state guard, and invalidation contract

Every cached generation is tagged with an immutable `CacheKey`:

```rust
pub(crate) struct CacheKey {
    pub(crate) instance_id: [u8; 16],
    pub(crate) generation_id: u64,
    pub(crate) source_revision: u64,
    pub(crate) source_hash: [u8; 32],
    pub(crate) config_hash: [u8; 32],
    pub(crate) total_count: u64,
    pub(crate) root_local_id: u64,
    pub(crate) total_changes: i64,         // MutationGuard::capture() BEFORE stepping ShadowStamp
    pub(crate) shadow_stamp: ShadowStamp,  // 10-table (tables, rootpage_sum) from MutationGuard
    pub(crate) data_version: i64,          // PRAGMA <quoted_schema>.data_version inside snapshot_anchor
    pub(crate) schema_version: i64,        // PRAGMA <quoted_schema>.schema_version inside snapshot_anchor
}
```

Validation, ordering, and invalidation rules:
1. **Uncommitted write-transaction exclusion (closes `BEGIN`/`SAVEPOINT` + `ROLLBACK` poisoning):**
   - Add `Connection::txn_state(&self) -> c_int` in `vectorlite/src/sqlite.rs`, implemented as `ffi::build_state_api().map(|api| unsafe { api.txn_state(self.db.as_ptr()) }).unwrap_or(-1)` (calling the existing all-schemas `BuildStateApi::txn_state` at `ffi.rs:624–627`; zero edits to `ffi.rs` and never touching `set_api`'s `require!` list).
   - Before reusing OR creating/committing `NavCache`, check `let txn = table.connection().txn_state();`:
     - If `txn != ffi::SQLITE_TXN_NONE as c_int && txn != ffi::SQLITE_TXN_READ as c_int` (i.e., `SQLITE_TXN_WRITE` = 2 or any unknown/negative code): **evict any existing `NavCache`**, bypass cross-query caching for this query (run Format 6's operation-local path), and **never commit** a cache back.
   - Because any query running inside an uncommitted `BEGIN` / `SAVEPOINT` write transaction sees `SQLITE_TXN_WRITE`, dirty/rolled-back navigation state can never enter `NavCache`.
2. **Deferred `PRAGMA <quoted_schema>.data_version` and `PRAGMA <quoted_schema>.schema_version` probes:**
   - **Deferred past admission AND surplus check:** Both pragmas run **only** on the non-fallback graph route AFTER `Budget::admit`, `count > 0`, `!exact_route`, `load_retired`, `!graph.fallback`, `admit_readers`, `admit_carry`, `floor == Some(core_floor)`, **`post_reader_core > core_floor` (i.e., `quant_surplus > 0`)**, `!force_nav_cache_off`, and `txn_state` non-write check pass (while `snapshot_anchor` is open). When `post_reader_core <= core_floor` (`quant_surplus == 0`), drop any taken `NavCache` and execute **0** pragma prepares. Consequently:
     - `PARTIAL_ADMISSION_TABLE` (`cache_bytes=71000`, where `workspace_floor` returns `Some(~8.5 MB) > post_reader_core`, so `quant_surplus == 0`) and zero-surplus budgets (`711,832`, etc.) execute **0** pragma prepares -> `PARTIAL_ADMISSION_MAX_ATTEMPTS == 8` is preserved identically.
     - `exact_route`, `count == 0`, and `graph.fallback` execute **0** pragma prepares -> all exact/fallback C3 counters stay byte-identical.
   - **Authorizer resilience:** Each pragma helper returns `Result<Option<i64>>`: if `prepare` or `step` fails with primary code `SQLITE_AUTH` (`error.code & 0xff == SQLITE_AUTH as i32`), return `Ok(None)` -> evict any cached `NavCache` and run uncached Format 6. All other errors (`SQLITE_INTERRUPT`, `SQLITE_NOMEM`, `SQLITE_IOERR`, `SQLITE_CORRUPT`) propagate verbatim.
   - Both pragmas were empirically verified on SQLite 3.50.4 and 3.53.4 across `main`, `temp`, `:memory:`, attached databases, quoted schema names, open WAL read cursors, `DROP+CREATE` rootpage reuse, and compact `VACUUM`.
   - **Counter accounting:** The two cache-key pragma probes are NOT counted as `Verb::Setup` (they are cache-key metadata probes), so `q->setup` stays `9` on cold/uncached queries and `8` on warm hits where `read_graph_node(root)` is skipped.
3. **Cache match check:** A taken `NavCache` is reused **iff** `cache.key == current_key` (and `nav_cap >= cache.base_bytes()`, D5). On any mismatch, `note(Verb::NavCacheEviction)`, drop the stale cache immediately, and proceed to cold `NavCache` construction (if admitted).
4. **Write & lifecycle eviction on `DiskAnnTable`:** `arm_writer()`, `suppress_writer_retention()`, `select_rowids()`, `destroy()`, `rename()`, and `Drop` all call `self.evict_nav_cache()` (dropping any stored `NavCache` when `!nav_cache_in_use` and recording `note(Verb::NavCacheEviction)` when an entry was evicted). `release_writer()` does **not** evict `nav_cache` because `knn()` calls `release_writer()` at entry.
5. **D10 shadow-edit contract (documented explicitly in `doc/diskann.md`):**
   - Same-connection SQL DML on shadow tables moves `total_changes64` (and active uncommitted writes see `SQLITE_TXN_WRITE`) -> immediate invalidation/bypass.
   - Same-connection shadow DDL (rename, drop, CTAS, rootpage-reusing `DROP+CREATE`, compact `VACUUM`, swaps) moves `PRAGMA schema_version` and/or `ShadowStamp` -> immediate invalidation.
   - Cross-connection committed writes (including cross-connection `sqlite3_blob_write` and `publish`) move `PRAGMA data_version` -> immediate invalidation.
   - **Residual unsupported class (explicitly enumerated in D10):** Same-connection `sqlite3_blob_write` and same-connection `sqlite3_backup` into an already-open destination connection overwrite pages without moving `total_changes64`, `data_version`, or `schema_version`. On an already-cached `generation_codes` slab or `graph_nodes.neighbors` row, those unsupported operations can serve pre-edit navigation hints until invalidated; because Format 6 already classifies same-length code/adjacency rewrites as recall-only and every returned row is still freshly reranked and projected from canonical SQLite `entries` + `current`, they can never fabricate a rowid, serve a retired row, or emit a non-canonical/NaN distance.

### D3. Cached structures and `CachedQuantParams` (`diskann_quant.rs` & `nav_cache.rs`)

`NavCache` (`vectorlite/src/diskann_deferred/nav_cache.rs`) stores:
1. `key: CacheKey`
2. `quant: CachedQuantState` — one of:
   - `Unquantized` (for `quantization=none` or a validated 1-row `effective_kind = 0` overflow fallback header — still caches 4-byte adjacency lists).
   - `Quantized { header: CodeHeader, first_code_slab: u32, layout: CodeSlabs, params: CachedQuantParams, slabs: SlabCache }`.
3. `adj: AdjCache` — lazy per-node 4-byte adjacency cache storing validated `Box<[u32]>` neighbor lists (including the frozen root's adjacency at `root_local_id as u32`).

Exact `CachedQuantParams` (`vectorlite/src/diskann_quant.rs`):
- `Sq { header: CodeHeader, metric: BuildMetric, nbits: u8, code_bytes: usize, scale_squared: f32, shift_square_norm: f32, l2_scale: f32, quantizer: ScalarQuantizer, root_codes: Vec<u8> }`
- `Pq { header: CodeHeader, metric: BuildMetric, offsets: Vec<usize>, pivots: Vec<f32>, root_code: Vec<u8> }`
- `CachedQuantParams::from_params(header, param_bytes, metric, root_vec) -> QuantResult<Self>`: performs the exact validation, per-bit-width reciprocal guard (`bit_max / scale`), and root encoding (`compress_scalar` for SQ; nearest squared-L2 centroid for PQ) once per generation.
- `QuantScorer::from_cached(cached: &CachedQuantParams, query: &[f32]) -> QuantResult<(Self, f32)>`:
  - Validates `query.len() == dim` and finiteness.
  - For SQ: encodes **only `query`** using `&cached.quantizer` (zero `shift` copy, zero `root_vec` re-encoding) and evaluates `root_distance = scorer.score_code(&cached.root_codes)?`.
  - For PQ: computes **only the `M * K` query LUT** from `&cached.pivots` (skipping the `root_chunk` centroid search) and evaluates `root_distance = scorer.score_code(&cached.root_code)?`.
- `CachedQuantParams::retained_bytes(&self) -> usize`: conservative retained byte footprint (`size_of::<Self>() + shift/pivots capacity bytes + offsets capacity bytes + root_codes capacity bytes + 64`).
- `CachedQuantParams::estimated_base_bytes(header: &CodeHeader) -> BuildResult<usize>`: computes the exact retained byte footprint of `CachedQuantParams` from `header` alone (before reading `param_bytes`), so a declined cold cache does not repeat `read_code_header` / `check_trailing_slabs` when falling through to `setup_quantizer` (which receives the already-validated `CodeHeader`).
- `CachedQuantParams::build_peak_bytes(header: &CodeHeader, r_cap: usize) -> BuildResult<usize>`: matches `setup_peak_bytes(header, r_cap)` plus `retained_bytes` slack for `root_codes` so cold build peak is bounded by `quant_surplus`.

### D4. Pinned lazy data structures, conservative byte accounting, and `shrink_to(cap)`

One pinned implementation — no open alternatives:
- **`SlabCache`:**
  - Fields: `entries: HashMap<u32, Box<[u8]>>`, `order: Vec<u32>`, `bytes: usize`.
  - Allocates **0 bytes upfront** for untouched slabs (regardless of generation size).
  - Conservative per-slab byte charge: `SLAB_ENTRY_OVERHEAD = size_of::<(u32, Box<[u8]>)>() * 2 + size_of::<u32>() + 32`; inserting a slab of length `len` charges `len + SLAB_ENTRY_OVERHEAD`.
- **`AdjCache`:**
  - Fields: `entries: HashMap<u32, Box<[u32]>>`, `order: Vec<u32>`, `bytes: usize`.
  - Allocates **0 bytes upfront** for untouched nodes.
  - Conservative per-node byte charge: `ADJ_ENTRY_OVERHEAD = size_of::<(u32, Box<[u32]>)>() * 2 + size_of::<u32>() + 32`; inserting `deg` neighbors charges `deg * size_of::<u32>() + ADJ_ENTRY_OVERHEAD`.
- **Conservative byte totals on `NavCache`:**
  - `base_bytes() = size_of::<NavCache>() + quant_params_retained_bytes` (0 for `Unquantized`).
  - `retained_bytes() = base_bytes() + slabs.bytes + adj.bytes`.
- **Admit-until-full during traversal:**
  - On a miss, always read and validate from SQLite using Format 6's exact guards.
  - If `self.retained_bytes().saturating_add(entry_bytes) <= cap`, attempt fallible reservation (`entries.try_reserve(1)` and `order.try_reserve(1)` and `Vec::try_reserve_exact` for the boxed slice); on allocation failure, skip caching cleanly without failing the query.
  - If over `cap`, serve the read from the operation-local buffer without inserting into `NavCache`.
- **Deterministic, non-panicking `shrink_to(cap) -> bool`:**
  - If `self.base_bytes() > cap`, return `false` (caller drops the entire `NavCache` and records `NavCacheEviction`).
  - Otherwise, while `self.retained_bytes() > cap`, pop the most-recently-inserted entry (preferring `adj.order.pop()` then `slabs.order.pop()`, preserving early medoid-adjacent upper-graph hubs and slabs!), remove it from the corresponding `HashMap`, and subtract its charged bytes.
  - **No panicking `shrink_to_fit()`:** Do NOT call `HashMap::shrink_to_fit()` or `Vec::shrink_to_fit()` (which abort on OOM). If a map's bucket capacity exceeds `2 * entries.len().max(16)` after shrinking, drop and replace with a fresh empty map only if `entries.is_empty()`, or simply keep existing bucket capacity accounted conservatively (evicting until `retained_bytes + map_slack <= cap`, or dropping the cache cleanly if `cap` dropped sharply). Specifically, charge `map_slack = (entries.capacity() - entries.len()) * size_of::<(u32, Box<[u8]>)>()` (or rebuild into a fallibly `try_reserve`'d new map, falling back to dropping the cache on OOM) so actual retained heap never silently exceeds `cap`.

### D5. Exact `cache_bytes` budget composition (no tight-budget regressions)

Existing Format 6 budget arithmetic (`Budget::admit`, `workspace_floor`, `reader_allowance`, `Readers`, `load_retired`, `CarryRing`) is untouched. After `readers` / `retired` / `carry` admission:

1. `post_reader_core = graph.budget.core_bytes(graph.readers.admitted_total())`
2. `quant_surplus = post_reader_core.saturating_sub(core_floor)`
3. **For quantized tables (`quantization != None`):**
   - Per-query fixed quantizer scratch during traversal:
     `query_fixed = lut_bytes + top_r_bytes + STREAMING_RETAINED_BYTES`
     (covers the per-query `QuantScorer` LUT/query code, `top_r`, and at most one lazy operation-local miss-reader `BlobHandle` / SQL statement + 1-slab buffer).
   - Available cache ceiling:
     `nav_cap = quant_surplus.saturating_sub(query_fixed)`
   - **Cold `NavCache` admission gate:** Admit a new quantized `NavCache` **only if ALL three hold** (evaluated from `header` via `estimated_base_bytes(&header)` before `read_param_bytes`):
     - `setup_peak_bytes(&header, r_cap) <= quant_surplus` AND `CachedQuantParams::build_peak_bytes(&header, r_cap) <= quant_surplus`;
     - `estimated_nav_base_bytes.saturating_add(SLAB_MAX_BYTES + SLAB_ENTRY_OVERHEAD) <= nav_cap` (fits header/params + at least 1 code slab);
     - `!force_nav_cache_off` and `txn_state` is non-write and both pragmas succeeded.
   - If any gate fails (e.g., tight `cache_bytes` budgets like `71,000`, `711,832`, or wide-dim PQ where pivots exceed `nav_cap`), skip `NavCache` completely and hand the already-validated `CodeHeader` (avoiding duplicate `read_code_header` / `check_trailing_slabs` SQL prepares) to Format 6's exact operation-local `setup_quantizer` path (`InMemory` / `MemoizedBlob` / `BlobStreaming` / `SqlStreaming` / exact FP32 fallback).
   - **Core `max_vector_bytes` handed to `GraphConfig`:**
     `config.limits.max_vector_bytes = post_reader_core.saturating_sub(query_fixed.saturating_add(nav_cap))` (which equals `core_floor`, guaranteeing `owner + readers + core_floor + query_fixed + nav_cache <= cache_bytes` at every point during lazy growth, because `nav_cache.retained_bytes() <= nav_cap` is strictly enforced!).
4. **For `quantization=none` (or kind-0 fallback):**
   - `nav_cap = quant_surplus` (there is no quantizer LUT/top-R/blob reader).
   - Cold admission requires `nav_cache.base_bytes().saturating_add(table.options().physical_degree() * 4 + ADJ_ENTRY_OVERHEAD) <= nav_cap`.
   - `config.limits.max_vector_bytes = post_reader_core.saturating_sub(nav_cap)` (`= core_floor`; note `diskann_core::search` reserves at most 1 vector at a time, already inside `core_floor`'s `2 * vector_bytes` reservation).

### D6. Deferred `read_graph_node(root)`, `CodeStore::CachedLazy`, hot-path scoring, and test reconciliation

1. **Deferred `read_graph_node(root)` (closes Blocker 3):**
   - Remove the eager `table.read_graph_node(&generation, root)` call at `query.rs:4560–4564`.
   - On `count == 0`, `exact_route`, or `graph.fallback`, call `table.read_graph_node(&generation, root)?` exactly as Format 6 does (preserving root corruption checks on those routes).
   - On the non-fallback graph route:
     - Resolve `txn_state` + deferred `PRAGMA data_version` / `PRAGMA schema_version` + `CacheKey` match + `nav_cache.shrink_to(nav_cap)` FIRST.
     - **Warm hit (`cache.key == current_key` and `shrink_to(nav_cap) == true`):** Skip `table.read_graph_node(&generation, root)`, `read_code_header`, `check_trailing_slabs`, and `read_param_bytes`. Build `QuantScorer::from_cached(&params, &normalized)` directly in RAM!
     - **Cold miss or warm cache dropped/bypassed:** Call `table.read_graph_node(&generation, root)?` so `root_payload` is ALWAYS populated before cold `NavCache` init or Format 6's operation-local `setup_quantizer` runs. `root_payload` can never be `None` when `setup_quantizer` executes.
2. **`CodeStore::CachedLazy` & fast-path `score_batch`:**
   - During traversal with an active quantized `NavCache`, `CodeStore::CachedLazy` borrows `&mut NavCache.slabs` (via `PublishedGraph`) plus an operation-local `miss_reader: LazyMissReader` (`Unopened | Blob(BlobHandle) | Sql(Statement)`, opened only on the first slab miss and closed in `release_code_store()` before rerank and on every error path!).
   - On a slab hit: returns `&[u8]` directly from `SlabCache`, incrementing `nav_cache_slab_hits` (0 SQL / 0 BLOB reads).
   - On a slab miss: reads via `miss_reader` (opening `BlobHandle` lazily if `has_incrblob() && !force_blob_open_fail`, otherwise bounded SQL point statement), validates exact expected length (and `typeof='blob'` on SQL), increments **BOTH** `nav_cache_slab_misses` AND `code_slab_blob_reads` (or `code_slab_sql_reads` on SQL), admits into `SlabCache` if within `nav_cap`, and returns the validated bytes.
   - **Fast-path `score_batch`:** When all batch IDs hit `SlabCache` (the steady-state warm path), score each ID directly from `SlabCache.get(slab)` without building/sorting the `order` `(slab, index)` permutation array. Only sort by `(slab, index)` when at least one ID in the batch misses `SlabCache` so batched misses still coalesce per-slab I/O.
   - **Bonus zero-copy cleanup on Format-6 `load_bulk_codes`:** On the uncached `CodeStore::InMemory` path, replace `codes.resize(total, 0)` + `bounded_blob()` with `statement.with_column_blob` + `codes.extend_from_slice` into a `try_reserve_exact(total)` buffer.
3. **Lazy cached `neighbors(id)`:**
   - Unconditionally charges `self.budget.visit()?` and `note(Verb::Expansion)` so `max_visits` and owner-visit identities never drift.
   - On `AdjCache` hit: copies cached `&[u32]` into `Vec<u64>` and calls `note(Verb::NavCacheAdjHit)` (0 `NodeExpand` SQL executions).
   - On `AdjCache` miss: executes Format 6's `NodeExpand` reader (validating identity/state/role/slots), calls `note(Verb::NavCacheAdjMiss)`, and admits `Box<[u32]>` into `AdjCache` if within `nav_cap`.
4. **Complete Format-6 test reconciliation (explicitly enumerated for T4 & T5):**
   - Because `NavCache` is default-on and lazy-memoized on cold query #1, Format 6's uncached `InMemory` bulk load and uncached `BlobStreaming`/`MemoizedBlob` paths run when `NavCache` is disabled (`force_nav_cache_off()`) or declined by tight budgets. T4 and T5 reconcile every affected Format-6 test without dropping any coverage:
     - `diskann_query_counts.c`:
       - `counts_ok` (SQ8) & `cq` (SQ4): verify cold query #1 (`nav_cache_misses == 1`, `nav_cache_slab_misses > 0`, `code_slab_blob_reads > 0`, `nav_cache_adj_misses > 0`, `setup == 9`, `executions <= terms`, `executions + nav_cache_adj_hits >= setup + expansions`) AND warm query #2 (`nav_cache_hits == 1`, `node_expand == 0`, `nav_cache_adj_hits == expansions`, `code_slab_blob_reads == 0`, `blob_opens == 0`, `setup == 8`, `executions <= terms`, `executions + nav_cache_adj_hits >= setup + expansions`), PLUS run `force_nav_cache_off()` to keep verifying `code_bulk_loads == 1` (SQ8) and `MemoizedBlob` (SQ4).
       - `counts_none`: verify uncached `force_nav_cache_off()` (`setup == 9`, `executions == terms`), cold query #1 (`setup == 9`, `executions == terms + 2`), and warm query #2 (`nav_cache_hits == 1`, `node_expand == 0`, `nav_cache_adj_hits == expansions`, `setup == 8`, `executions + nav_cache_adj_hits == terms + 2`).
       - `STREAM_TABLE` ladder: arm `force_nav_cache_off()` to preserve exact Format-6 `InMemory` -> `BlobStreaming` -> `SqlStreaming` transition verification, plus verify cached-lazy parity.
       - `PARTIAL_ADMISSION_TABLE`: unchanged (`PARTIAL_ADMISSION_MAX_ATTEMPTS == 8` preserved by deferred pragma probes).
     - `test_diskann_deferred_query.py`:
       - `test_code_store_bulk_blob_sql_paths_cover_and_agree` (`L3822–3890`): arm `force_nav_cache_off()` for the `InMemory` bulk-load arm so it continues proving `code_bulk_loads > 0`, and add a 4th arm for default `CachedLazy` cold+warm parity.
       - `test_synthesized_sq8_artifact_matches_the_rust_layout_and_authenticates` (def at `L5587`): verify both default cached-lazy authentication and uncached bulk (`force_nav_cache_off()`).
       - `test_generation_codes_missing_mid_slab_is_corrupt_when_bulk_loading` (`L4240`): arm `force_nav_cache_off()` to pin bulk-load mid-slab detection, plus add a sibling cached-lazy missing-touched-slab corruption test.
       - `test_generation_codes_same_byte_text_cast_fails_closed_or_streams_identical` (`L4413`): handle `CachedLazy` `BlobHandle` read path under the same documented D3/D9 boundary as `BlobStreaming`.
       - `test_memoized_code_reader_falls_through_to_streaming_when_it_does_not_fit` (`L4538–4624`): arm `force_nav_cache_off()` to keep pinning Format 6's `MemoizedBlob -> BlobStreaming` fallthrough in the `800k..1M` SQ4 band, plus verify default `CachedLazy` admits cleanly and returns identical bits in the same band.
       - `test_blob_streaming_reopen_interrupt_propagates_not_corrupt` (`L4626–4697`) & `test_reduced_k_pq_wide_dim_geometry_and_admission_bracketing` (`L5142–5305`): since `CachedLazy` miss reads increment `code_slab_blob_reads` / `code_slab_sql_reads` (and wide-dim PQ checks `setup_peak_bytes <= quant_surplus`), verify both pass cleanly (and arm `force_nav_cache_off()` where Format-6 uncached bracketing is specifically targeted).
       - `test_reprepare_*` (defs at `L1509, L1698`): verify warm queries still execute `node_key=?1` readers (`NodeIdentity`/`RerankPoint`/`NodeScore`) so `reader_executions_before_ddl >= 1` and `after_ddl >= 1` hold unchanged.

### D7. Debug-only C3 instrumentation (`#[cfg(debug_assertions)]` only)

Add Debug-only monotonic counters and one test hook (compiled out completely in Release builds — verified via `nm -gU`):
- `vectorlite_test_nav_cache_hits() -> u64`
- `vectorlite_test_nav_cache_misses() -> u64`
- `vectorlite_test_nav_cache_evictions() -> u64`
- `vectorlite_test_nav_cache_slab_hits() -> u64` / `vectorlite_test_nav_cache_slab_misses() -> u64`
- `vectorlite_test_nav_cache_adj_hits() -> u64` / `vectorlite_test_nav_cache_adj_misses() -> u64`
- `vectorlite_test_nav_cache_bytes() -> u64`
- `vectorlite_test_force_nav_cache_off()` (one-shot hook consumed at `knn()` start that bypasses/evicts `NavCache` for that operation).
- **Reset integration:** All eight D7 counters are zeroed inside `reset_query_counters()` (`query.rs:664–667`, invoked by `ffi.rs:498–508`) so per-query native C measurements start cleanly.

## 8. Task breakdown

All implementation tasks (T1–T6) are delegated to `opencode-go/deepseek-v4.1-flash` (workhorse tier; `high` for routine tasks, `max` for complex cache/query integration in T2/T3). The main agent coordinates file ownership, integrates, runs T0/T7 verification & benchmarks, and orchestrates the final integrated review.

**Build rule:** Every `ctest` or `pytest` invocation must be preceded by `cmake --build build/dev -j8` (Debug) or `cmake --build build/release -j8` (Release) so Python loads the freshly deployed extension library. Use `.venv/bin/python`.

### T0 — Freeze Format-6 baseline artifact and benchmark harness (Main agent)
- **Dependencies:** User approval of this plan.
- **Files:** Ignored local campaign directory `build/benchmarks/phase3-nav-cache-20261202/` only (zero tracked edits).
- **Outcome:** Frozen Release baseline binary of `main` (`ac41159`) at `build/benchmarks/phase3-nav-cache-20261202/artifacts/baseline-f6.dylib` (`chmod a-w`), recorded `BASELINE_SHA`, copied `run_perf.py` and `merge_interleaved.py` from `build/benchmarks/phase2-format6-v5-20261129/` (verifying CLI compatibility on `main`), and verified pre-implementation fingerprints.
- **Verification:** `shasum -a 256` matches fresh `cmake --build build/release -j8` output; `nm -gU` confirms zero `vectorlite_test_` symbols in the frozen baseline.
- **Acceptance:** Frozen artifact and scripts ready for T7 AB/BA comparison.

### T1 — `CachedQuantParams` and `QuantScorer::from_cached` (`diskann_quant.rs`)
- **Dependencies:** T0.
- **Implementer:** `opencode-go/deepseek-v4.1-flash` (`high`).
- **Files:** `vectorlite/src/diskann_quant.rs`.
- **Outcome:** Add `CachedQuantParams` (`Sq` holding `ScalarQuantizer` + pre-encoded `root_codes`; `Pq` holding `offsets`, `pivots`, and pre-encoded `root_code`), `CachedQuantParams::from_params`, `CachedQuantParams::retained_bytes`, `CachedQuantParams::build_peak_bytes`, and `QuantScorer::from_cached`. Keep `QuantScorer::from_params` intact (sharing the exact same validation/reciprocal/encoding helpers so zero drift is possible).
- **Verification:** `cargo fmt --all --check && cargo clippy --locked --workspace --all-targets -- -D warnings && cargo test --locked --workspace diskann_quant`.
- **Acceptance:** Unit tests verify bit-identical `root_distance` and `score_code` outputs between `from_params` and `from_cached` across SQ8, SQ4, and PQ in both L2 and Cosine, plus non-finite/overflow/corrupt-parameter rejection and `retained_bytes()` / `build_peak_bytes()` checks.

### T2 — Safe-Rust `NavCache`, `Connection::txn_state`, and `DiskAnnTable` ownership/eviction hooks
- **Dependencies:** T1.
- **Implementer:** `opencode-go/deepseek-v4.1-flash` (`max`).
- **Files:** `vectorlite/src/diskann_deferred/nav_cache.rs` (new, `#![forbid(unsafe_code)]`), `vectorlite/src/diskann_store.rs`, `vectorlite/src/sqlite.rs` (zero edits to `vectorlite/src/ffi.rs`).
- **Outcome:**
  - Implement `Connection::txn_state(&self) -> c_int` in `sqlite.rs` using `ffi::build_state_api().map(|api| unsafe { api.txn_state(self.db.as_ptr()) }).unwrap_or(-1)` (fail-closed; never touch `set_api`'s `require!` list in `ffi.rs`).
  - Mount `nav_cache.rs` in `diskann_store.rs` (`#[path = "diskann_deferred/nav_cache.rs"] pub(crate) mod nav_cache;`).
  - Implement `CacheKey` (including `total_changes`, `shadow_stamp`, `data_version`, `schema_version`), `NavCache`, `SlabCache` (`HashMap<u32, Box<[u8]>>` + `order: Vec<u32>`), `AdjCache` (`HashMap<u32, Box<[u32]>>` + `order: Vec<u32>`), `CachedQuantState`, conservative byte accounting (`base_bytes()`, `retained_bytes()`), fallible `try_reserve` insertion under `cap`, deterministic non-panicking `shrink_to(cap)`, and `NavCacheLease<'a>` with `in_use: Cell<bool>`.
  - Wire `nav_cache: RefCell<Option<NavCache>>` and `nav_cache_in_use: Cell<bool>` onto `DiskAnnTable`, plus `evict_nav_cache()` calls in `arm_writer`, `suppress_writer_retention`, `select_rowids`, `destroy`, `rename`, and `Drop`.
- **Verification:** `cargo fmt --all --check && cargo clippy --locked --workspace --all-targets -- -D warnings && cargo test --locked --workspace nav_cache`.
- **Acceptance:** Unit tests cover `CacheKey` equality/mismatch across every field, admit-until-full cap enforcement, `shrink_to(cap)` reducing `retained_bytes() <= cap` without `shrink_to_fit`, OOM/capacity decline without error, and RAII `NavCacheLease` / `nav_cache_in_use` non-panicking uncached fallback on nested calls.

### T3 — Integrate `NavCache` into `diskann_deferred/query.rs` (deferred root/pragmas, `CachedLazy`, `AdjCache`, D7 counters)
- **Dependencies:** T2.
- **Implementer:** `opencode-go/deepseek-v4.1-flash` (`max`).
- **Files:** `vectorlite/src/diskann_deferred/query.rs`.
- **Outcome:**
  - Add `read_data_version(table)` and `read_schema_version(table)` executing `PRAGMA <quoted_schema>.data_version` and `PRAGMA <quoted_schema>.schema_version` (mapping primary `SQLITE_AUTH` -> `Ok(None)`, propagating all other errors verbatim), deferred past `Budget::admit` / `count > 0` / `!exact_route` / `load_retired` / `!graph.fallback` / `admit_readers` / `admit_carry` / `floor == Some(core_floor)` / `post_reader_core > core_floor` (`quant_surplus > 0`) / `!force_nav_cache_off` / `txn_state` non-write check.
  - Defer `table.read_graph_node(&generation, root)` per D6.1 so it is skipped only after a warm `NavCache` passes key match and `shrink_to(nav_cap)`, and is always read on cold miss, cache drop, `exact_route`, `count == 0`, or `graph.fallback`.
  - Enforce D5 cold-admission gates (`setup_peak_bytes <= quant_surplus`, `CachedQuantParams::build_peak_bytes <= quant_surplus`, `estimated_base_bytes(&header) + one_slab <= nav_cap`) before `read_param_bytes`, passing the already-validated `CodeHeader` to `setup_quantizer` on cold decline so header/trailing-slab reads never repeat; set `max_vector_bytes = core_floor`.
  - Add `CodeStore::CachedLazy` backed by `NavCache.slabs` + lazy operation-local `BlobHandle`/SQL miss-reader (closed in `release_code_store()` before rerank and on errors), incrementing both `nav_cache_slab_misses` and `code_slab_blob_reads`/`code_slab_sql_reads` on cold misses, plus fast-path `score_batch` skipping `(slab, index)` sort when all batch slabs hit `SlabCache`.
  - Serve `neighbors(id)` from `AdjCache` with unchanged `budget.visit()` and `Verb::Expansion` charges.
  - Commit `NavCache` back via `NavCacheLease::commit` **only after `guard.verify(table)?` returns `Ok(())`**.
  - Apply zero-copy `with_column_blob` cleanup in uncached `load_bulk_codes`.
  - Export all D7 Debug counters + `vectorlite_test_force_nav_cache_off()` and reset them inside `reset_query_counters()`.
- **Verification:** `cargo fmt --all --check && cargo clippy --locked --workspace --all-targets -- -D warnings && cargo test --locked --workspace`.
- **Acceptance:** All existing Rust unit tests pass plus new unit tests covering warm hit, cold miss, `shrink_to`, `force_nav_cache_off`, `SQLITE_AUTH` degradation, `SQLITE_TXN_WRITE` exclusion, and failed-query cache drop.

### T4 — Reconcile native C gate (`diskann_query_counts.c`) and add Phase-3 C3 assertions
- **Dependencies:** T3.
- **Implementer:** `opencode-go/deepseek-v4.1-flash` (`high`).
- **Files:** `vectorlite/tests/diskann_query_counts.c`.
- **Outcome:**
  - Resolve all D7 Debug symbols.
  - Add explicit Phase-3 cold-vs-warm checks on `counts_ok` (SQ8), `cq` (SQ4), and `counts_none`:
    - Cold query #1: `nav_cache_misses == 1`, `nav_cache_slab_misses > 0` & `code_slab_blob_reads > 0` (quantized), `nav_cache_adj_misses > 0`, `setup == 9`, `prepares == finalizes`, `blob_opens == blob_closes`; `counts_none` checks `executions == terms + 2`; quantized checks `executions <= terms` and `executions + nav_cache_adj_hits >= setup + expansions`.
    - Warm query #2: `nav_cache_hits == 1`, `nav_cache_slab_hits > 0` (quantized), `nav_cache_adj_hits == expansions`, `nav_cache_slab_misses == 0`, `nav_cache_adj_misses == 0`, `node_expand == 0`, `code_slab_blob_reads == 0`, `code_slab_sql_reads == 0`, `code_bulk_loads == 0`, `blob_opens == 0`, `setup == 8`, bit-identical rows to cold query and `force_nav_cache_off()`, unchanged owner-visit identity; `counts_none` checks `executions + nav_cache_adj_hits == terms + 2` (and uncached `force_nav_cache_off()` `executions == terms`); quantized checks `executions <= terms` and `executions + nav_cache_adj_hits >= setup + expansions`.
  - Keep `PARTIAL_ADMISSION_TABLE` (`PARTIAL_ADMISSION_MAX_ATTEMPTS == 8`) unchanged.
  - Keep full Format-6 coverage of uncached `InMemory` (`code_bulk_loads == 1`), `MemoizedBlob`, `BlobStreaming`, and `SqlStreaming` (`STREAM_TABLE` ladder) via `force_nav_cache_off()`.
- **Verification:** `cmake --build build/dev -j8 && ctest --test-dir build/dev --output-on-failure`.
- **Acceptance:** All Debug CTest tests (including `diskann_query_counts`) pass; Release CTest passes and `nm -gU` confirms zero `vectorlite_test_` symbols in Release.

### T5 — Python integration, invalidation, transaction, DDL, authorizer, and D10 tests
- **Dependencies:** T4.
- **Implementer:** `opencode-go/deepseek-v4.1-flash` (`high`).
- **Files:** `vectorlite/tests/test_diskann_deferred_query.py`.
- **Outcome:**
  - Reconcile all Format-6 tests listed in D6.4 (`test_code_store_bulk_blob_sql_paths_cover_and_agree`, `test_synthesized_sq8_artifact_matches_the_rust_layout_and_authenticates`, `test_generation_codes_missing_mid_slab_is_corrupt_when_bulk_loading`, `test_generation_codes_same_byte_text_cast_fails_closed_or_streams_identical`, `test_memoized_code_reader_falls_through_to_streaming_when_it_does_not_fit`, `test_blob_streaming_reopen_interrupt_propagates_not_corrupt`, `test_reduced_k_pq_wide_dim_geometry_and_admission_bracketing`, `test_reprepare_*`) while keeping full uncached coverage via `force_nav_cache_off()`.
  - Add Phase-3 end-to-end tests:
    1. Warm vs uncached (`force_nav_cache_off`) bit-identical results & 0-ULP FP32 distances across `auto`, `sq8`, `sq4`, `pq`, `none` in L2 and Cosine.
    2. Uncommitted transaction & `SAVEPOINT` rollback non-poisoning: `BEGIN`/`SAVEPOINT` -> shadow DML -> `knn_search` -> `ROLLBACK`/`ROLLBACK TO` -> `knn_search` (proves `SQLITE_TXN_WRITE` never caches rolled-back state and post-rollback query sees clean data).
    3. Same-connection committed write invalidation (`INSERT`/`UPDATE`/`DELETE`, direct shadow `UPDATE`/`DELETE` on `generation_codes` and `graph_nodes`).
    4. Same-connection DDL invalidation: rename, CTAS, **rootpage-reusing `DROP TABLE` + empty `CREATE TABLE` on `generation_codes`**, and **compact `VACUUM`** (proves `PRAGMA schema_version` catches all of them and fails closed with `SQLITE_CORRUPT` when `generation_codes` was dropped/emptied).
    5. Cross-connection committed write invalidation (second connection publishes a new generation OR edits shadow table -> first connection observes `PRAGMA data_version` change and refreshes/fails closed).
    6. Budget pressure & `shrink_to`: warm small-`L` query followed by larger-`L` or `IN`-filter query on tight `cache_bytes` (including warm cache drop triggering deferred `read_graph_node(root)` -> fallback `setup_quantizer` without false `SQLITE_CORRUPT`), plus partial-cache dataset > `nav_cap`.
    7. Multi-cursor SQL self-join on the same `DiskAnnTable` (two live `snapshot_anchor` cursors coexisting cleanly with bit-identical rows; `DiskannCallbackGuard` recursive-callback `SQLITE_LOCKED` tests stay green).
    8. Host authorizer denying `PRAGMA data_version` / `PRAGMA schema_version` (`SQLITE_DENY`) gracefully falls back to uncached Format 6 and succeeds.
    9. Attached database (`ATTACH ... AS att`) and `TEMP` table warm caching and invalidation.
- **Verification:** `cmake --build build/dev -j8 && .venv/bin/python -m pytest vectorlite/tests/ bindings/python/vectorlite_py/test/`.
- **Acceptance:** Both Python suites pass 100% on Debug and Release builds.

### T6 — Documentation update (`doc/diskann.md`, `plans/README.md`)
- **Dependencies:** T5 and T7 measurements.
- **Implementer:** `opencode-go/deepseek-v4.1-flash` (`high`).
- **Files:** `doc/diskann.md`, `plans/README.md`.
- **Outcome:** Document the Phase-3 bounded non-authoritative cross-query navigation cache (what is cached, canonical SQLite authority, `cache_bytes` sharing and `shrink_to`/decline, all invalidation triggers including `sqlite3_txn_state`, `PRAGMA data_version`, `PRAGMA schema_version`, and `select_rowids` eviction, updated D10 table covering same-connection `sqlite3_blob_write` and same-connection `sqlite3_backup`, Debug counters, and T7 measured warm/cold latency). Link `phase3.md` in `plans/README.md`.
- **Verification:** Links valid; documentation matches implemented code and T7 numbers verbatim.
- **Acceptance:** `doc/diskann.md` accurately reflects Phase 3 with zero overclaims.

### T7 — Interleaved AB/BA benchmark, cold-query probe, 0-ULP parity, and full C4 verification (Main agent)
- **Dependencies:** T5 (feeds T6 before final C4 + integrated review).
- **Files:** Ignored outputs under `build/benchmarks/phase3-nav-cache-20261202/` only.
- **Outcome:**
  - Build Release candidate (`cmake --build build/release -j8`), freeze `candidate-p3.dylib` (`CANDIDATE_SHA != BASELINE_SHA`), verify zero `vectorlite_test_` symbols via `nm -gU`.
  - Run 5 interleaved AB/BA pairs (`A1 B1 B2 A2 A3 B3 B4 A4 A5 B5`) across `3000x128-wal-full`, `10000x128-wal-full`, `10000x768-wal-full` at L=10/50/100 (warm connection, host-default 2 MiB cache, no host PRAGMAs).
  - Run standalone 0-ULP + recall parity + cached-vs-uncached bit-identity check across L2 and Cosine for `auto`, `sq8`, `sq4`, `pq`, `none`, plus cold query #1 fresh-connection timing probe and `quantization=none` warm non-regression check.
  - Run full C4 verification matrix: `cargo fmt --all --check`, strict `cargo clippy`, `cargo test --locked --workspace`, `abi-check`, Debug & Release CTest, and Debug & Release Python suites.
- **Verification:** Automated C1/C2 gate validator exits 0; all C4 commands exit 0 with exact commands and exit codes recorded.
- **Acceptance:** Every C1, C2, C3, C4, and C5 criterion passes. Any C2 gate miss stops delivery and escalates to the user — never lower gates or add host PRAGMAs.

## 9. Risks and mitigations

| Risk | Failure mode / signal | Mitigation |
|---|---|---|
| Uncommitted write transaction (`BEGIN`/`SAVEPOINT` + `ROLLBACK`) poisons cache | Query 1 inside write txn caches uncommitted state; `ROLLBACK` leaves counters unchanged | Check `Connection::txn_state()` before reuse or commit: `SQLITE_TXN_WRITE` (or `< 0`) evicts/bypasses `NavCache` and never commits. Pinned in T5.2. |
| Rootpage-reusing `DROP+CREATE` or compact `VACUUM` misses `ShadowStamp` | Warm hit serves stale codes after table recreation | Include `PRAGMA <quoted_schema>.schema_version` in `CacheKey`. Pinned in T5.4. |
| Warm cache dropped on tighter `nav_cap` after skipping `read_graph_node(root)` | False `SQLITE_CORRUPT("DiskANN frozen root has no inline vector")` in `setup_quantizer` | Defer `read_graph_node(root)` until after warm-hit + `shrink_to(nav_cap)` check; always read root whenever falling through to cold init or `setup_quantizer`. Pinned in T5.6. |
| Restrictive host `sqlite3_set_authorizer` blocks `PRAGMA data_version` / `schema_version` | Query fails with `SQLITE_AUTH` where Format 6 succeeded | Catch primary code `SQLITE_AUTH` -> evict cache and degrade silently to uncached Format 6. Pinned in T5.8. |
| Cache populated at small `L` causes later large-`L` or `IN` query to fail `SQLITE_TOOBIG` | `retained_bytes` exceeds smaller `nav_cap` | Non-panicking `shrink_to(nav_cap)` trims most-recently-added leaf entries (or drops cache cleanly if base > `nav_cap`) before per-query allocation. Pinned in T2/T5.6. |
| Two pragma probes add ~3–5 us/query on L=10 | Margin shrinks on `10k x 128D` L=10 (1.50x gate) | Skip `read_graph_node(root)` on warm hits (~10–15 us saved) and skip `(slab, index)` sort in `score_batch` when all batch slabs hit `SlabCache`. |
| Cold query #1 non-regression (<= 5%) at `10k x 768D` L=100 | Lazy `HashMap` slab inserts vs contiguous `MemoizedBlob` | Eliminating the 3.84 MB upfront `resize(0)` saves ~150–250 us; T7 measures cold query #1 explicitly and escalates on any miss. |
| Breaking Format-6 existing tests (`PARTIAL_ADMISSION`, `code_bulk_loads`, SQ4 streaming) | Counter assertions or prepare limits drift | Pragmas deferred past admission (`PARTIAL_ADMISSION_MAX_ATTEMPTS == 8` preserved); D6.4 enumerates every test reconciled in T4/T5 with zero coverage loss. |
| SQLite handle leak on error or partial warm query | `blob_opens != blob_closes` or `prepares != finalizes` | `NavCache` holds zero SQLite handles; lazy miss-reader stays operation-local and closes in `release_code_store()` on every path. |

## 10. Rollback

Phase 3 makes zero on-disk format changes (`FORMAT_VERSION = 6` unchanged) and zero SQL/DDL surface changes. Reverting the commits cleanly restores Format 6 with full database compatibility. Campaign artifacts live under gitignored `build/benchmarks/phase3-nav-cache-20261202/` and can be deleted cleanly.

## 11. Review panel

Updated per user decision on 2026-12-02 (2 independent smart-tier reviewers at highest available effort; `github-copilot/gpt-6.2-sol` removed by user after two stops):

| Reviewer | Provider / model | Effort | Round 1 (v1) | Round 2 (v2) | Round 3 (v3) | Integrated Review |
|---|---|---|---|---|---|---|
| 1 (`reviewer-neon`) | `github-copilot/gemini-4-neon` | `xhigh` | REVISE (5 blockers) | REVISE (2 blockers) | APPROVED (2 nits) | R1 REVISE (2) / R2 **APPROVED** |
| 2 (`reviewer-glm`) | `opencode-go/glm-5.3` | `max` | APPROVED (7 nits) | APPROVED (5 nits) | APPROVED (4 nits) | R1 APPROVED / R2 **APPROVED** |

Implementer (separate from reviewers): `opencode-go/deepseek-v4.1-flash` (workhorse tier: `high`, raised to `max` for T2/T3).

## 12. Task ledger

| Task | Status |
|---|---|
| T0 Freeze Format-6 baseline & harness | implemented |
| T1 `CachedQuantParams` & `QuantScorer::from_cached` | implemented |
| T2 `NavCache` module, `Connection::txn_state`, & `DiskAnnTable` hooks | implemented |
| T3 `query.rs` integration (deferred root/pragmas, `CachedLazy`, `AdjCache`, D7) | implemented |
| T4 Native C gate (`diskann_query_counts.c`) | implemented |
| T5 Python integration, invalidation, txn/DDL/authorizer & D10 tests | implemented |
| T6 Documentation (`doc/diskann.md`, `plans/README.md`) | implemented |
| T7 Interleaved AB/BA campaign, cold probe, 0-ULP parity & C4 verification | implemented |

## 13. Version history

- v1 (2026-12-02): initial Phase-3 plan authored from user-confirmed planning dialogue on `main` (`ac41159`). Round 1: `reviewer-glm` APPROVED (7 nits), `reviewer-neon` REVISE (5 blockers); user dropped `gpt-6.2-sol` and confirmed 2-reviewer panel.
- v2 (2026-12-02): resolved all 5 Round-1 blockers from `reviewer-neon` and folded all non-blocking nits from `reviewer-glm` and `reviewer-neon`; updated §11 to 2-reviewer panel. Round 2: `reviewer-glm` APPROVED, `reviewer-neon` REVISE (2 surgical blockers on v2 clauses).
- v3 (2026-12-02): resolved both Round-2 blockers from `reviewer-neon` (gated pragma probes on `post_reader_core > core_floor` / `quant_surplus > 0`; fixed exact per-route C3 `executions` vs `terms` identities) and folded all Round-2 nits (`build_state_api().txn_state` with zero `ffi.rs` edits, `estimated_base_bytes` + `CodeHeader` reuse on cold decline, test def line citations).

## 14. Round-1 consolidated blocker and nit responses

| # | Source | Issue | Resolution in v2 |
|---|---|---|---|
| B1 | `reviewer-neon` | Uncommitted `BEGIN`/`SAVEPOINT` DML -> Query 1 -> `ROLLBACK`/`ROLLBACK TO` -> Query 2 poisons `NavCache` with identical `total_changes64`/`data_version`/`ShadowStamp` | D2.1/T2/T3 check `Connection::txn_state()` (`sqlite3_txn_state(db, NULL)`, already in SQLite 3.38 prefix at `ffi.rs:590–627`): whenever `SQLITE_TXN_WRITE` (or `< 0`), bypass/evict `NavCache` and never commit. Pinned in T5.2. |
| B2 | `reviewer-neon` | Rootpage-reusing `DROP+CREATE` on `generation_codes`, compact `VACUUM`, and rootpage-sum-preserving swaps evade `ShadowStamp` + `data_version` + `total_changes64` | D2.2 adds `PRAGMA <quoted_schema>.schema_version` to `CacheKey` (handling `SQLITE_AUTH` -> `None` identically to `data_version`; verified across `main`, `temp`, `:memory:`, attached DBs). Pinned in T5.4. |
| B3 | `reviewer-neon` | Skipping `read_graph_node(root)` early on warm key match causes false `SQLITE_CORRUPT` in `setup_quantizer` if `nav_cache.base_bytes() > nav_cap` drops the cache | D6.1 defers `read_graph_node(root)` until after `exact_route`/`fallback`/`CacheKey`/`shrink_to(nav_cap)` decide whether the warm cache actually serves the query; every fallback/cold/exact/count-0 path reads `root` so `root_payload` is always present. Pinned in T5.6. |
| B4 | `reviewer-neon` | Incomplete `CachedLazy` counter semantics, missing `setup_peak_bytes` gate on cold init, early pragma breaking `PARTIAL_ADMISSION_MAX_ATTEMPTS == 8`, missing `reset_query_counters()`, and incomplete Format-6 test reconciliation list | D6.2/C3 pin that `CachedLazy` miss reads increment both `nav_cache_slab_misses` and `code_slab_blob_reads`/`code_slab_sql_reads`; D7 includes all 8 new counters in `reset_query_counters()`; D5 enforces `setup_peak_bytes <= quant_surplus` and `build_peak_bytes <= quant_surplus` before cold init; D2.2 defers pragma probes past admission (`PARTIAL_ADMISSION_MAX_ATTEMPTS == 8` preserved, `setup == 8` warm / `9` cold); D6.4/T4/T5 enumerate every Format-6 test reconciled. |
| B5 | `reviewer-neon` | Reentrant SQL `knn_search` requirement contradicts `DiskannCallbackGuard` (`SQLITE_LOCKED`) and conflates self-joins with reentrancy | C1/D1/T5.7 preserve `DiskannCallbackGuard` unchanged (recursive SQL callbacks still fail closed with `SQLITE_LOCKED`), test multi-cursor SQL self-joins in T5.7, and test `NavCacheLease` / `nav_cache_in_use: Cell<bool>` defense-in-depth fallback in T2/T3 Rust unit tests. |
| Nits | `reviewer-glm` & `reviewer-neon` | D4/D5 draft hedging and self-correction prose; `nav_cache.rs` mounting in `diskann_store.rs` + `sqlite.rs`/`ffi.rs` in T2 file list; non-panicking `shrink_to` (no `shrink_to_fit`); same-connection `sqlite3_backup` in D10; `select_rowids` eviction in T6; C2 supersession note vs Format-5 roadmap; fast-path `score_batch` skipping sort on cached hits; Release CTest vs `nm -gU` clarity; `test_reprepare_*` verification | All folded directly into C2, C3, §4, D1–D7, T2–T6, and §11. |

## 15. Round-2 consolidated blocker and nit responses

| # | Source | Issue | Resolution in v3 |
|---|---|---|---|
| B1 | `reviewer-neon` | `GraphConfig::workspace_floor` returns `Some(~8.5 MB)` on `PARTIAL_ADMISSION_TABLE` (`cache_bytes=71000`) without comparing `floor <= post_reader_core`, so gating pragmas on `floor.is_some()` alone would run both pragmas and raise `partial.prepare_attempts` from 8 to 10 | C3.5, D2.2, and T3 now require `post_reader_core > core_floor` (i.e. `quant_surplus > 0`, evaluated after `admit_readers` and `admit_carry`) before running `PRAGMA data_version` / `PRAGMA schema_version` or `NavCache` lookup/init; when `quant_surplus == 0`, drop any taken `NavCache` and run 0 pragma prepares, keeping `PARTIAL_ADMISSION_MAX_ATTEMPTS == 8` exact. |
| B2 | `reviewer-neon` | C3.4/D6.4/T4 claimed `executions + nav_cache_adj_hits == terms` on warm `counts_ok`/`cq`/`counts_none` and `executions == terms` on cold `counts_none`, ignoring the 2 pragma statements counted by `trace_callback` in `executions` and in-RAM `scored`/`decision` counts in quantized `terms` | C3.4, D6.4, and T4 now specify exact verifiable identities per route: `counts_none` checks `executions == terms` (uncached), `executions == terms + 2` (cold), `executions + nav_cache_adj_hits == terms + 2` (warm, `setup == 8`); quantized (`counts_ok`, `cq`) retains Format 6's `executions <= terms` and `executions + nav_cache_adj_hits >= setup + expansions` (`node_expand == 0`, `nav_cache_adj_hits == expansions`, `setup == 8` warm / `9` cold). |
| Nits | `reviewer-neon` & `reviewer-glm` | Implement `Connection::txn_state()` via `ffi::build_state_api()` with zero `ffi.rs` edits (preserving `338-missing-build-txn-state`); avoid repeating `read_code_header`/`check_trailing_slabs` on cold decline via `estimated_base_bytes(&header)` + passing `CodeHeader` into `setup_quantizer`; fix `test_synthesized_sq8_artifact...` (`L5587`) and `test_reprepare_*` (`L1509, L1698`) def line citations | All folded directly into §4, D2.1, D3, D5, D6.4, T2, and T3. |
