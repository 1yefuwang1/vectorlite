# Phase 4: Lazy Vector Projection, Lazy ExactUnfiltered & Retained Query Statements (1C + 1E)

Canonical path: /Volumes/external/vectorlite/plans/2026-11-25-diskann-search-performance-roadmap/phase4.md

Plan version: v4
Date: 2026-12-04 (Asia/Shanghai)
Owner: lead
Status: COMPLETED — all tasks T0–T7 implemented and verified; Final Integrated Review PASSED 2/2 APPROVED on Round 2 (2026-12-06)

## 1. Original user request (verbatim)

Turn 1 (2026-12-04):

```text
Continue with the diskann roadmap. How many optimizations are left and what's the estimated speed up
```

Turn 2 (2026-12-04):

```text
/review-gated-delivery  go with highest ROI first
```

Confirmed scope & panel answers (2026-12-04 via `ask_user_question`):

```text
scope:           1C + 1E (Recommended)
                 -> Lazy x_column(COL_VECTOR) projection + lazy ExactUnfiltered (1C),
                    connection-scoped retained query statements on DiskAnnTable +
                    fast branchless/chunked ValidatedVector::new is_finite check (1E).
plan_path:       plans/2026-11-25-diskann-search-performance-roadmap/phase4.md
reviewer_count:  2 reviewers
reviewer_models: Phase 3 roster — reviewer-neon (github-copilot/gemini-4-neon, xhigh)
                 and reviewer-glm (opencode-go/glm-5.3, max)
```

## 2. Goal

Eliminate the remaining fixed per-query SQLite overhead on DiskANN Format-6 + Phase-3 queries — specifically (a) forced eager `ExactPoint` vector projection on `SELECT rowid, distance` queries, (b) eager preparation of unused `ExactUnfiltered` / `ExactPoint` / `NodeExpand` statements, (c) per-query `sqlite3_prepare_v2` compilation of all 11 warm query/setup/pragma statements, and (d) the per-element branching `is_finite()` loop in `ValidatedVector::new` — while:

1. Making **zero on-disk format changes** (`FORMAT_VERSION = 6` unchanged, zero schema/descriptor/DDL changes).
2. Preserving **100% SQLite authority**, **0-ULP exact FP32 distance parity**, and **exact D10 fail-closed corruption and mid-cursor mutation detection** across all modes (`auto`, `sq8`, `sq4`, `pq`, `none`) and both `SELECT rowid, distance` and `SELECT rowid, embedding, distance`.
3. Preserving every existing `cache_bytes` ceiling and Format-5/6 pinned tight-budget threshold (`27,000`, `71,000`, `711,832`, `8,623,280`, `131,072`; reconciling Phase-3's Arm-A `600,000` and Arm-B `640,000` budget-pressure probes downward in D6.2 because removing ~32 KiB of eager `ExactUnfiltered`/`ExactPoint` frees surplus), `max_visits` no-partial-row semantics, `DiskannCallbackGuard` reentrancy protection, multi-cursor self-joins, and zero SQLite statement/BLOB handle leaks.

## 3. Success criteria (all required)

### C1 — Correctness, 0-ULP FP32 parity, and D10 / lifecycle equivalence

- **Bit-exact result & projection parity:** Across `auto`, `sq8`, `sq4`, `pq`, and `none` in both L2 and Cosine metrics, both `SELECT rowid, distance` and `SELECT rowid, embedding, distance` return the **exact same rowids, in the exact same order, with 0-ULP identical canonical FP32 distance bits and byte-identical projected vectors** as frozen Phase 3 (`457b5d1`) and as `vectorlite_test_force_query_readers_off()`.
- **Lazy `x_column(COL_VECTOR)` snapshot & mutation safety:**
  - When `embedding` is NOT selected (`SELECT rowid, distance`), `x_column(COL_VECTOR)` is never invoked, `ExactPoint` vector projection does not execute, and zero `Vec<Vec<u8>>` projection buffers are allocated.
  - When `embedding` IS selected (`SELECT rowid, embedding, distance`), `x_column(COL_VECTOR)` runs inside the cursor's live `snapshot_anchor` read transaction, acquires `DiskannCallbackGuard`, verifies the snapshot's mid-cursor mutation guard (`total_changes64` + fast-path `PRAGMA schema_version`, falling back to 10-table `QSLOT_SHADOW_STAMP` only when `schema_version` moved or `PRAGMA schema_version` is unavailable/denied) failing closed with `SQLITE_BUSY` if the same connection mutated shadow state between `x_filter` and `x_column`, validates `expected_entry_id` (on quantized routes) + canonical `entries`/`current` identity + finite vector bytes, and returns the exact committed blob from the cursor's snapshot (preserving `test_old_cursor_new_generation_and_readonly_snapshot`).
  - Repeated `x_column(COL_VECTOR)` calls on the same row (e.g., `SELECT rowid, embedding, length(embedding)`) serve from a single-row cursor buffer without re-querying SQLite or double-charging visits.
  - On the first `x_column(COL_VECTOR)` call (before SQLite emits that row) on routes where projection visits are charged lazily (quantized, `exact_route`, `fallback`), atomic visit admission checks `remaining_visits >= cursor.result.len().saturating_sub(cursor.current)` (which equals `results.len()` at row 0), so `max_visits` exhaustion fails `SQLITE_TOOBIG` with **zero rows emitted** (for standard un-post-filtered queries where row 0 is read first; post-filtered queries that skip row 0 fail before the first projected row).
- **Zero D10 regression & exact visit parity on `quantization=none`:**
  - On unquantized non-fallback `search_exact` (where 2-table `NodeScore` does not join `diskann_current`), `x_filter` verifies current-table membership for the `results.len()` (`<= k`) winners via vector-less `QSLOT_CURRENT_VERIFY` (`exact_sql(table, true, false)`), charging **1 owner visit per winner** inside `x_filter` and setting `LazyProjection.current_verified_in_filter = true`.
  - Consequently, `quantization=none` preserves D10 row-3 (`test_current_shadow_edit_divergence_is_graph_route_only`) and D10 row-6 even on `SELECT rowid, distance`, preserves `last_query_visits == expansions + 2*scored + decision + 2*k` on **both** `SELECT rowid, distance` and `SELECT rowid, embedding, distance` (no double-charging to `3*k` when `embedding` is selected), and still avoids copying `k` vectors when `embedding` is not selected.
  - Quantized (`RerankPoint` with `require_current = true`), `exact_route`, and 3-table `graph.fallback` routes already validate `diskann_current` inside `x_filter`, so they run 0 `QSLOT_CURRENT_VERIFY` reads.
- **Statement retention lifecycle, disjoint budgeting & mutual exclusion:**
  - Every retained statement in `QueryStatements` is read-only (`SELECT` or read-only `PRAGMA`), holds zero borrowed pointers, is taken out of its slot while stepping, and is returned ONLY after draining to `DONE` (or `Statement::reset_read_anchor()` for `QSLOT_META_ANCHOR` on `x_close` / `x_filter` cursor reset). Any error finalizes the statement instead of returning it.
  - `QueryStatements` is evicted (all slots finalized, monotonic `epoch` incremented) on `arm_writer`, `suppress_writer_retention`, `select_rowids`, `destroy`, `rename`, `Drop`, `force_demote`, `force_query_readers_off`, early/non-graph routes (`published_generation == None`, `count == 0`, `graph.fallback`), tight `allowance == 0`, and any query error in `knn()` or `x_column()`.
  - `WriterStatements` and `QueryStatements` never coexist.
  - **Two-tier strictly disjoint `cache_bytes` budgeting:** Priority order is `load_retired` (1) -> Tier-A route readers (2) -> `admit_carry` (3) -> pre-`open_navigation` disjoint split between `tier_b_budget` and `nav_surplus` (4: on normal budgets where `raw_surplus >= 2 * cursor.remaining()`, reserve `tier_b_budget = cursor.remaining()` up front, trim existing Tier-B slots to `tier_b_budget` before `open_navigation()`, hand `NavCache` `nav_surplus = raw_surplus - tier_b_budget`, and set `admitted_cap = tier_a_bytes + tier_b_budget`; on tight budgets where `raw_surplus < 2 * cursor.remaining()`, set `tier_b_budget = 0`, evict Tier-B before `open_navigation()`, hand `NavCache` 100% of `raw_surplus`, and set `admitted_cap = tier_a_bytes`). Lazy `QSLOT_EXACT_POINT` in `x_column` is admitted ONLY within `admitted_cap`. At every instant, `owner + core_floor + REPREPARE_HEADROOM + pinned_retired + carry + NavCache + QueryStatements <= cache_bytes`.
  - Transparent SQLite reprepares (benign mid-query DDL) re-measure `MEMUSED` via `reprepares()` (including on `QSLOT_META_ANCHOR`!) and demote largest-first if the envelope grows; terminal DDL fails closed and finalizes all handles; `SQLITE_AUTH` on retained `PRAGMA data_version`/`schema_version` finalizes/drops the slot and degrades cleanly to uncached Format 6.
  - Open cursors hold `META_ANCHOR` on `Step::Row` (`txn_state == READ`, `stmt_busy == 1`); `x_close` resets it via `reset_read_anchor()` (`txn_state == NONE`, `stmt_busy == 0`), preserving `vectorlite_index_build`'s transaction-free guard.
  - Multi-cursor SQL self-joins and `SQLITE_TXN_WRITE` queries coexist cleanly (second cursor allocates transient anchor when `QSLOT_META_ANCHOR` is leased; `reset_read_anchor` only resets the statement cursor and never commits/aborts an outer transaction).
- **Tight-budget preservation:** `Budget::admit` is unchanged; Format-5/6 pinned thresholds (`27,000`, `71,000`, `711,832`, `8,623,280`, `131,072`) behave identically; Phase-3's Arm A (`600,000` drop probe) and Arm B (`640,000` partial-cache probe) are both reconciled downward per D6.2 to reflect the ~32 KiB freed by dropping eager `ExactUnfiltered`/`ExactPoint`.

### C2 — Performance (hard gate, 5-pair interleaved AB/BA vs frozen Phase 3 `457b5d1`)

Frozen protocol (identical to Phase 3 T7): file-backed WAL, `synchronous=FULL`, host-default `cache_size = -2000` (2 MiB), `page_size = 4096`, `mmap_size = 0`, `k = 10`, 100 seeded queries (seed 43) on one warm connection, `SELECT rowid, distance`, L2 metric, `degree = 32`, `build_list_size = 100`, `cache_bytes = 64 MiB`, `quantization = auto`, 5 interleaved AB/BA pairs (`A1 B1 B2 A2 ...`), median of per-run p50. Zero host PRAGMAs added on either side.

| Cell (WAL/FULL, 2 MiB cache) | L | Frozen Phase-3 baseline p50 (ref) | Required warm speedup (`A_p50 / B_p50`) |
|---|---:|---:|---:|
| `3000x128` | 10 | ~0.167 ms | **>= 1.50x** |
| `3000x128` | 50 | ~0.228 ms | **>= 1.35x** |
| `3000x128` | 100 | ~0.285 ms | **>= 1.25x** |
| `10000x128` | 10 | ~0.186 ms | **>= 1.50x** |
| `10000x128` | 50 | ~0.261 ms | **>= 1.35x** |
| `10000x128` | 100 | ~0.339 ms | **>= 1.25x** |
| `10000x768` | 10 | ~0.243 ms | **>= 1.50x** |
| `10000x768` | 50 | ~0.332 ms | **>= 1.35x** |
| `10000x768` | 100 | ~0.427 ms | **>= 1.25x** |

Additional non-regression gates (must not regress by more than 5% vs frozen Phase-3 baseline):
- **Projected query (`SELECT rowid, embedding, distance`):** warm p50 at `10000x128` and `10000x768` (L=10 and L=100).
- **Cold query #1 (fresh connection):** `10000x128` and `10000x768` (L=10 and L=100).
- **`quantization=none` warm:** `3000x128`, `10000x128`, `10000x768` at L=10/50/100.

### C3 — Mechanism evidence (observable, Debug build)

Native CTest host (`vectorlite/tests/diskann_query_counts.c`, Debug build) proves:
1. **Exact statement conservation law across every per-query window:**
   `prepares + retained_before == finalizes + retained_after` (where `retained_before` and `retained_after` are read from the live gauge `vectorlite_test_query_stmt_retained()` before and after the measured query window), AND across a full un-reset connection lifecycle ending at `sqlite3_close()` (or after evicting every open table): `total_prepares == total_finalizes` with `query_stmt_retained == 0`. `blob_opens == blob_closes` after every query.
2. **Warm query #2 (`SELECT rowid, distance`, quantized):** `prepares == 0`, `finalizes == 0`, `retained_after == retained_before > 0`, `projection_reads == 0`, `query_stmt_hits > 0`, `query_stmt_misses == 0`, `nav_cache_hits == 1`, `node_expand == 0`, `blob_opens == 0`, `setup == 8`, `last_query_visits == expansions + 2*scored + decision + rerank_reads`, and bit-identical rows to cold and uncached runs.
3. **Projected query (`SELECT rowid, embedding, distance`):** `projection_reads == k`, `last_query_visits == expansions + 2*scored + decision + rerank_reads + k` (quantized) or `expansions + 2*scored + decision + 2*k` (`quantization=none`), byte-identical vectors to uncached run, and warm repeat runs `ExactPoint` from retained `QueryStatements` with `prepares == 0`, `finalizes == 0`.
4. **Lazy `ExactUnfiltered`:** never prepared on normal graph queries (cold or warm); prepared only on `exact_route` or shortfall fallback.
5. **`PARTIAL_ADMISSION_TABLE` (`cache_bytes=71000`):** `retained_after == retained_before` (zero statements retained by `cap`), `prepares == finalizes`, `prepare_attempts <= PARTIAL_ADMISSION_MAX_ATTEMPTS` (and exact value re-pinned in T4 once measured).
6. **Release symbol hygiene:** Release artifact exports zero `vectorlite_test_` symbols (`nm -gU`).

### C4 — Integration & C5 — Documentation

- `cargo fmt --all --check`, `cargo clippy --locked --workspace --all-targets -- -D warnings`, `cargo test --locked --workspace`, `cargo test --locked -p vectorlite-sqlite-sys --features abi-check`, Debug & Release CTest, Release `nm -gU` check, and both Python suites (`bindings/python/vectorlite_py/test/` and `vectorlite/tests/`) pass 100% against freshly built artifacts.
- `doc/diskann.md` updated with Phase-4 lazy projection, lazy `ExactUnfiltered`, connection-scoped retained query statements (two-tier disjoint `cache_bytes` budgeting, lifecycle, eviction triggers, fast-path mid-cursor mutation guard), Debug counters, and T7 measured results; `plans/README.md` links `phase4.md`.

## 4. Scope and non-goals

### In scope
- **1C — Lazy `x_column(COL_VECTOR)` & lazy `ExactUnfiltered`:** `QueryProjection` / `LazyProjection` on `QueryRows` and `Cursor`, fast-path mid-cursor `MutationGuard` (`total_changes` + `PRAGMA schema_version` -> `QSLOT_SHADOW_STAMP` fallback) + atomic visit check + 1-row repeat cache in `x_column(COL_VECTOR)`, vector-less `QSLOT_CURRENT_VERIFY` (1 visit/row in `x_filter`, `current_verified_in_filter = true`) for unquantized non-fallback `search_exact`, removal of eager `ExactUnfiltered` and unfiltered `ExactPoint` from `graph_reader_plan`.
- **1E — Connection-scoped retained query statements (`QueryStatements`):** Narrow `Statement::reset_read_anchor(&mut self)` in `vectorlite/src/sqlite.rs`, safe-Rust 12-slot `QueryStatements` pool on `DiskAnnTable`, `epoch`-tagged anchor return on `x_close` / `x_filter`, two-tier strictly disjoint `cache_bytes` budgeting with `MEMUSED`/`reprepares()` enforcement, eviction hooks alongside `WriterStatements`/`NavCache`, and Debug-only C3 counters + `vectorlite_test_force_query_readers_off()`.
- **1E — Fast branchless/chunked `is_finite()`:** Safe-Rust 8-wide bitwise IEEE-754 exponent check in `vectorlite/src/diskann_core/validated_vector.rs`.
- **Tests, docs & benchmarks:** Update `diskann_query_counts.c`, `test_diskann_deferred_query.py`, `doc/diskann.md`, `plans/README.md`; run T7 AB/BA + parity + cold/projected/none campaign under ignored `build/benchmarks/phase4-query-overhead-20261204/`.

### Non-goals (explicitly excluded)
- **Phase 1B** (single-`CASE` `blob_projection`, batched `IN-K` rerank/`NodeScore`) and **Phase 1D** (`k`-bounded `SearchOutputBuffer`, `Knn` fast path): deferred to a separate follow-up.
- **On-disk format / DDL / SQL API changes:** `FORMAT_VERSION` stays `6`; zero new options or PRAGMAs.
- **Retaining DML statements, BLOB handles across queries, or cross-connection statement sharing:** forbidden.
- **Changing `select_rowids()` projection mode or `Budget::admit()` math:** `select_rowids()` keeps `QueryProjection::Eager`; `Budget::admit()` stays unchanged.
- **Modifying/vendoring `diskann` / `diskann-quantization` 0.60.0 or HNSW:** forbidden.

## 5. Planning decisions

- **Confirmed decisions:**
  1. Deliver **1C + 1E** together as Phase 4 (highest ROI slice: ~85–95% of remaining warm-query latency win with focused review surface).
  2. Keep `phase4.md` inside `plans/2026-11-25-diskann-search-performance-roadmap/` alongside `phase1.md`–`phase3.md`.
  3. 2-reviewer smart-tier panel: `reviewer-neon` (`github-copilot/gemini-4-neon`, `xhigh`) and `reviewer-glm` (`opencode-go/glm-5.3`, `max`).
  4. Workhorse implementer: `opencode-go/deepseek-v4.1-flash` (`high` for routine tasks, `max` for complex stateful integration).
- **Rejected alternatives:**
  - Bundling 1B now — larger review surface for smaller marginal warm gain (~8–25 us on auto).
  - Skipping `QueryStatements` (1C only) — leaves 11 `sqlite3_prepare_v2` calls (~35–50 us) on every warm query.
  - Running 10-table `QSLOT_SHADOW_STAMP` unconditionally on every `x_column(COL_VECTOR)` row — measured 4.90 us/call (~49 us for k=10), threatening the C2 projected-query `<= 5%` non-regression gate; gating on `total_changes()` + `PRAGMA schema_version` (~0.46 us/call) cuts overhead by 10x with identical D10 guarantees.
  - Admitting setup/pragma statements before `load_retired` / hot readers / `NavCache` — would cause priority inversion and starve tight budgets (`600,000` / `640,000`); two-tier disjoint admission avoids both.
- **Assumptions (empirically verified on host SQLite 3.50.4 / 3.54.0, 2026-12-04):**
  1. `EXPLAIN SELECT rowid, distance FROM v WHERE knn_search(...)` emits zero `VColumn(0, 0)` opcodes; `SELECT rowid, embedding, distance` emits `VColumn(0, 0)`.
  2. `PRAGMA <schema>.data_version` and `PRAGMA <schema>.schema_version` compile to live `ReadCookie` VDBE opcodes and return updated values after `sqlite3_reset() + sqlite3_step()` on cross-connection DML/DDL and same-connection DDL; newly installed `sqlite3_set_authorizer` expires prepared statements and returns `SQLITE_AUTH` (23) on next step.
  3. `sqlite3_reset()` on a stepped `SELECT` statement drops `sqlite3_txn_state(db, NULL)` from `1` (READ) to `0` (NONE) and allows `DROP TABLE`, `VACUUM`, and `DETACH` to succeed without finalizing.
  4. Measured `MEMUSED` on host SQLite for the 6 Tier-B setup/pragma statements is 66,704 B total (`META_ANCHOR` 27,792 B, `GENERATION` 15,888 B, `SHADOW_STAMP` 11,072 B, `RETIRED_COUNT` 4,496 B, `PRAGMA_DV` 3,728 B, `PRAGMA_SV` 3,728 B), while removing eager `EXACT_UNFILTERED` (16,016 B) and `EXACT_POINT` (16,016 B) frees 32,032 B; all 12 slots fit well inside `MAX_READER_BYTES = 262,144 B`.
- **Open questions:** None.

## 6. Baseline (captured 2026-12-04 before any plan or source edit)

- **HEAD:** `457b5d1af705ed906f2e15996befd92b0b05ab7f` on branch `feat/diskann-phase3-nav-cache` (Phase 3 commit). Note: local `main` is at `ac411595e218b0de6807c8f77019acf0438eb562` (pre-Phase-3 ancestor) — do **not** check out `main`; freeze the Phase-3 baseline directly from current `HEAD` (`457b5d1`) on `feat/diskann-phase3-nav-cache`.
- **`git status --porcelain`:** `?? .cache-tmp/` (pre-existing untracked user directory; tracked working tree clean, zero staged or unstaged modifications).

## 7. Detailed technical design (D1–D6)

### D1. Lazy `x_column(COL_VECTOR)` projection & `QueryProjection` (1C)

1. **Cursor & `QueryRows` representation (`diskann_store.rs`, `virtual_table.rs`):**
   - Replace `QueryRows::vectors: Option<Vec<Vec<u8>>>` with:
     ```rust
     pub(crate) enum QueryProjection {
         /// No vector projection requested or needed (e.g. empty results or select_rowids without COL_VECTOR).
         None,
         /// Eagerly materialized vectors (retained for select_rowids() unchanged).
         Eager(Vec<Vec<u8>>),
         /// Lazy per-row projection resolved inside x_column(COL_VECTOR) under the cursor's live snapshot_anchor.
         Lazy(LazyProjection),
     }
     ```
   - `LazyProjection` holds only pure Rust data (zero SQLite handles):
     - `generation_id: u64`, `source_revision: u64`, `total_count: u64`, `eligible_count: u64`, `root_local_id: Option<u64>` (needed by `exact_identity`),
     - `changes_stamp: i64`, `shadow_stamp: ShadowStamp`, `schema_version_stamp: Option<i64>` (captured at `x_filter`; `schema_version_stamp` is `Some(v)` whenever `PRAGMA <schema>.schema_version` succeeded at `x_filter`, `None` when unavailable/denied by authorizer),
     - `scored_entries: Vec<Option<u64>>` (index-aligned with `results`; carries the exact `entry_id` scored by quantized `rerank()`, `None` on other routes),
     - `current_verified_in_filter: bool` (`true` on unquantized non-fallback `search_exact` where `x_filter` already charged 1 visit/winner for `QSLOT_CURRENT_VERIFY`; `false` on quantized, `exact_route`, and 3-table `fallback` routes),
     - `remaining_visits: usize`, `total_visits_so_far: usize`, `projection_admitted: bool`,
     - `cached_row: Option<(usize, Vec<u8>)` (single-row repeat cache so `SELECT rowid, embedding, length(embedding)` executes SQL once per row and charges at most 1 visit per row).
   - `QueryRows` also carries `anchor_lease: Option<AnchorLease>` (`AnchorLease { tier_b_epoch: u64, bytes: usize }`) so `x_close` and `x_filter` can safely return a reset `snapshot_anchor` to `QueryStatements` only if `tier_b_epoch` has not advanced, and maintain exact `query_stmt_retained` gauge and `leased_anchor_bytes` accounting on every path.
2. **Inside `knn()` (`diskann_deferred/query.rs`):**
   - Remove the eager `for result in &results { graph.project(...) }` loop when returning from `knn()`.
   - **D10 preservation & exact visit accounting for unquantized non-fallback `search_exact`:** When the route is non-fallback, non-exact-route, non-quantized `search_exact` (`quantization=none`, kind-0 fallback, or declined quantizer where 2-table `NodeScore` does NOT join `diskann_current`), `x_filter` verifies current-table membership for each of the `results.len()` (`<= k`) accepted rows via vector-less `QSLOT_CURRENT_VERIFY` (`exact_sql(table, true, false)`), checking `exact_identity` and returning `corrupt("DiskANN accepted immutable projection missing")` on missing/repointed rows. Each verification call **charges 1 owner visit** (`graph.budget.visit()?`) and sets `current_verified_in_filter = true` on `LazyProjection`. This guarantees:
     - D10 row-3 (`test_current_shadow_edit_divergence_is_graph_route_only`) and D10 row-6 fail closed identically even on `SELECT rowid, distance`;
     - `SELECT rowid, distance` on `quantization=none` preserves `last_query_visits == expansions + 2*scored + decision + 2*k` and respects `max_visits` with zero vector blob copies;
     - `SELECT rowid, embedding, distance` on `quantization=none` does NOT double-charge visits in `x_column(COL_VECTOR)` (still `2*k`, not `3*k`!).
   - Quantized (`RerankPoint` with `require_current = true`), `exact_route`, and 3-table `graph.fallback` routes already validate `diskann_current` inside `x_filter`, so they run **0** `QSLOT_CURRENT_VERIFY` reads (`current_verified_in_filter = false`).
   - Return `QueryProjection::Lazy(...)` whenever `project_vector && !results.is_empty()` (else `QueryProjection::None`).
   - Keep `Budget::admit(table, count, &filter, project_vector)` **completely unchanged** so all Format-5/6 pinned tight-budget thresholds (`27,000`, `71,000`, `711,832`, `8,623,280`, `131,072`) stay bit-for-bit identical.
3. **Inside `x_column(COL_VECTOR)` (`virtual_table.rs` -> `diskann_query::project_lazy_row`):**
   - For `QueryProjection::Eager`: serve `vectors[cursor.current]` directly (unchanged for `select_rowids()`).
   - For `QueryProjection::Lazy`:
     1. If `lazy.cached_row` matches `cursor.current`, return the cached bytes via `ffi::result_blob(ctx, bytes)` immediately (zero SQL, zero extra visit).
     2. Acquire `DiskannCallbackGuard::for_backend(&vtab.backend)` (reentrancy fails closed with `SQLITE_LOCKED`).
     3. Verify `cursor.snapshot_anchor.is_some()` (fail closed `SQLITE_MISUSE` otherwise).
     4. **Atomic visit admission (zero partial rows):** If `!lazy.current_verified_in_filter && !lazy.projection_admitted`, check `lazy.remaining_visits >= cursor.result.len().saturating_sub(cursor.current)` (which equals `results.len()` at row 0). If insufficient, return `SQLITE_TOOBIG` **before SQLite yields the row** (zero rows returned on standard queries; post-filtered queries that skip row 0 fail before the first projected row). Mark `lazy.projection_admitted = true`.
     5. **Fast-path mid-cursor `MutationGuard` (closes ~49 us 10-table scan regression):**
        - First check `table.connection().total_changes() != lazy.changes_stamp` (zero SQL, pure memory read) -> if moved, evict `QueryStatements` & `NavCache` and return `SQLITE_BUSY`.
        - Next, if `lazy.schema_version_stamp` is `Some(expected_sv)`, step retained `QSLOT_PRAGMA_SCHEMA_VERSION` (~0.46 us/call; transient fallback if absent). If it returns `Some(sv)` and `sv == expected_sv`, **no DDL occurred** and the fast path succeeds (~4.6 us for `k=10` vs ~49 us for `ShadowStamp`!).
        - Only if `lazy.schema_version_stamp` is `None` OR `PRAGMA schema_version` moved / returned `SQLITE_AUTH` / unavailable: execute the full 10-table `QSLOT_SHADOW_STAMP` check and fail closed with `SQLITE_BUSY` (evicting `QueryStatements` & `NavCache`) if `detector_moved(...)` is true.
        - **Security proof:** Every same-connection DML bumps `total_changes`; every same-connection DDL bumps `schema_version`; cross-connection WAL commits do not bump either on this connection and are isolated by the open `snapshot_anchor`.
     6. Execute `ExactPoint` (`exact_sql(table, true, true)`): reuse `QSLOT_EXACT_POINT` from `QueryStatements` if retained; otherwise prepare transiently and admit into `QSLOT_EXACT_POINT` ONLY if `QueryStatements::try_admit_within_cap(QSLOT_EXACT_POINT, stmt)` succeeds (i.e. `aggregate + leased_anchor_bytes + stmt_bytes <= admitted_cap` — strictly respecting the disjoint budget captured after `NavCache`!). Verify `exact_identity`, `expected_entry` (if `Some`), `bounded_blob`, and `with_decoded_vector`.
     7. Record `note(Verb::Projection)`; if `!lazy.current_verified_in_filter`, decrement `lazy.remaining_visits`, increment `lazy.total_visits_so_far`, and update `record_owner_visits(lazy.total_visits_so_far)`. Store `lazy.cached_row = Some((cursor.current, bytes))` and return via `ffi::result_blob(ctx, &bytes)`.
     8. Note: `x_column` borrows `&mut *p_cur.cast::<Cursor>()` (SQLite serializes callbacks on a cursor).

### D2. Lazy `ExactUnfiltered` & minimal `graph_reader_plan` (1C)

1. Remove `ReaderShape::ExactUnfiltered` from `graph_reader_plan()` (`query.rs:1047-1060`). `ExactUnfiltered` is prepared ONLY in:
   - `exact_reader_plan(SearchFilter::None, ...)` (when `exact_route == true`), or
   - lazily on demand inside the rare `found.len() < count` shortfall fallback branch (`query.rs:2954-2956` and quantized shortfall in `rerank()`), using `QSLOT_EXACT_UNFILTERED` if retained or a transient prepare.
2. Remove `ReaderShape::ExactPoint` from `graph_reader_plan()` when `filter == SearchFilter::None` (even though `project_vector == true`). `ExactPoint` is prepared eagerly ONLY for `SearchFilter::Equals(_)` / `SearchFilter::In(_)`, or lazily on the first `x_column(COL_VECTOR)` call.
3. On quantized routes with a warm `NavCache` hit (`nav_cache_hits == 1`), defer preparing `QSLOT_NODE_EXPAND` until a cold/uncached traversal or adjacency miss actually requests `neighbors()`.
4. `QSLOT_CURRENT_VERIFY` (`exact_sql(table, true, false)`) is prepared lazily only when unquantized non-fallback `search_exact` verifies its `k` winners.
5. Update existing unit test `graph_reader_plan_...` at `query.rs:6490-6534` (and verify `exact_reader_plan` at `query.rs:6537-6555`) to match the minimal graph plan.

### D3. Connection-scoped retained `QueryStatements` & `Statement::reset_read_anchor` (1E)

#### D3.1 Narrow read-anchor reset in `vectorlite/src/sqlite.rs`
- `Statement::reset()` (`sqlite.rs:499-515`) intentionally rejects `State::Row` with `SQLITE_MISUSE` so DML / ordinary drained readers can never reset half-consumed statements (pinned by `reset_and_clear_reject_unfinished_or_failed_states_before_host_access` at `sqlite.rs:849-871`).
- Add a dedicated, narrow method `pub(crate) fn reset_read_anchor(&mut self) -> Result<()>` in `sqlite.rs`:
  - Accepts `State::Ready | State::Row | State::Done`; still rejects `State::Failed` with `SQLITE_MISUSE` (preserving fail-closed semantics on failed statements).
  - Calls `ffi::reset(self.raw)`, transitions `self.state` to `State::Ready` on `SQLITE_OK` (or `State::Failed` on error), and returns `Result<()>`.
  - Leaves `Statement::reset()` and all existing `sqlite.rs` unit tests completely untouched, plus adds a dedicated mock-FFI unit test in `sqlite.rs` verifying state transitions (`Ready | Row | Done -> Ready`, `Failed -> SQLITE_MISUSE`, `reset()` still rejecting `State::Row`), while real SQLite `txn_state == 0` and `vectorlite_index_build` behavior is pinned in T5.5.

#### D3.2 12 read-only slots & `epoch` / `admitted_cap` accounting (`diskann_store.rs`)
`DiskAnnTable::query_stmts: RefCell<QueryStatements>` holds 12 read-only slots (all `SELECT` or read-only `PRAGMA`; zero DML, zero borrowed pointers):
- **Tier-A (route readers, highest retention priority — inside `ReaderAllowance`):**
  - `QSLOT_NODE_EXPAND = 0`: `node_expand_sql(table)`
  - `QSLOT_RERANK_POINT = 1`: `point_sql(table)` (`RerankPoint` or 2-table `NodeScore`)
  - `QSLOT_NODE_IDENTITY = 2`: `node_identity_sql(table)`
  - `QSLOT_EXACT_UNFILTERED = 3`: `exact_sql(table, false, true)`
  - `QSLOT_EXACT_POINT = 4`: `exact_sql(table, true, true)`
  - `QSLOT_CURRENT_VERIFY = 5`: `exact_sql(table, true, false)`
- **Tier-B (setup & pragma statements — strictly budgeted via D3.3's pre-`open_navigation` disjoint `tier_b_budget` split and committed via `offer_non_closing`):**
  - `QSLOT_META_ANCHOR = 6`: `metadata_sql(table)` (held on `Step::Row` inside `Cursor.snapshot_anchor`; returned via `reset_read_anchor()` on `x_close` / `x_filter` cursor reset ONLY if `tier_b_epoch` matches and `reset_read_anchor()` returns `Ok`, checking `reprepares()` and refreshing `MEMUSED` on reuse!)
  - `QSLOT_SHADOW_STAMP = 7`: `shadow_stamp_sql(names)` (10 shadow names bound once on prepare; reused via `reset() + step()`)
  - `QSLOT_GENERATION = 8`: `generation_sql(table)`
  - `QSLOT_RETIRED_COUNT = 9`: `SELECT count(*) FROM <generation_retired> WHERE generation_id=?1`
  - `QSLOT_PRAGMA_DATA_VERSION = 10`: `PRAGMA <quoted_schema>.data_version` (`SQLITE_AUTH` drops slot -> `Ok(None)`)
  - `QSLOT_PRAGMA_SCHEMA_VERSION = 11`: `PRAGMA <quoted_schema>.schema_version` (`SQLITE_AUTH` drops slot -> `Ok(None)`)

`QueryStatements` tracks:
- `slots: [Option<RetainedStmt>; 12]` where `RetainedStmt { statement: Statement<'static>, bytes: usize, reprepares: i32 }`,
- `tier_b_epoch: u64` (incremented on every `evict()` and every `evict_tier_b()`),
- `admitted_cap: usize` (the exact ceiling within `cache_bytes` strictly disjoint from `owner + core_floor + REPREPARE_HEADROOM + pinned_retired + carry + NavCache`, capped by `MAX_READER_BYTES`),
- `leased_anchor_bytes: usize` (accounts for `QSLOT_META_ANCHOR` while checked out to a live `Cursor`, cleared on return or `evict()`/`evict_tier_b()`).
- **Exact `query_stmt_retained` gauge invariant:** `evict()` / `evict_tier_b()` decrements `query_stmt_retained` ONLY for statements actually finalized from `slots` (never for a leased anchor held by an open `Cursor`). When `x_close` / `x_filter` calls `return_query_anchor(anchor, anchor_lease)`:
  - if `anchor_lease` is `None` (transient anchor): finalize with zero gauge change;
  - if `anchor_lease` is `Some(lease)`: if `lease.tier_b_epoch == self.tier_b_epoch && self.slots[QSLOT_META_ANCHOR].is_none() && anchor.reset_read_anchor().is_ok()`, subtract `lease.bytes` from `leased_anchor_bytes` and store back into `slots[QSLOT_META_ANCHOR]` (gauge unchanged); otherwise finalize `anchor`, subtract `lease.bytes` if epochs matched, and decrement `query_stmt_retained -= 1`.

#### D3.3 Two-tier strictly disjoint `cache_bytes` admission & route disposition (`query.rs`)
Exact admission order inside `knn()` (preserving Format-6/Phase-3 priority order and guaranteeing strict disjointness at every instant during `open_navigation()`, traversal, rerank, and `x_column`):
1. **Setup reads (before `floor`/`allowance`):** `read_metadata`, `MutationGuard::capture`, `read_generation`, `retired_count` check `QueryStatements` first. On a warm hit, they reuse the retained statement (checking `reprepares()` on step/return — including on `QSLOT_META_ANCHOR`!). On a cold miss, they prepare transiently and place drained statements into operation-local `PendingSetupStmts` (`META_ANCHOR` stays in `anchor` with `anchor_lease: None`).
2. **Early / non-graph routes (`published_generation == None`, `count == 0`, `graph.fallback == true`):** Evict `QueryStatements` (bumping `tier_b_epoch` so any leased `anchor` finalizes on `x_close`) and finalize all `PendingSetupStmts`. On `exact_route == true`: admit Tier-A exact readers (`ExactUnfiltered` / `ExactPoint`) against `reader_allowance(None)`, then admit Tier-B `PendingSetupStmts` via `offer_non_closing` into remaining `reader_allowance(None)` (no `NavCache` on `exact_route`).
3. **Graph route admission (strict priority order with pre-`open_navigation` disjoint split):**
   - Compute `floor = workspace_floor(...).ok()` and `allowance = floor.map_or(0, |f| budget.reader_allowance(Some(f)))`.
   - **If `allowance == 0`** (tight budgets like `71,000` or `711,832`): immediately finalize `PendingSetupStmts` and call `table.evict_query_statements()` (`tier_b_epoch += 1`), leaving `admitted_total == 0` and `core_bytes == head` byte-exact.
   - **If `allowance > 0`:**
     a. **Priority 1 — `load_retired`:** Unchanged D6 priority; offered FIRST on `cursor: ReaderAllowance::new(allowance)`. If `Retired::Unavailable`, set `graph.fallback = true`, evict `QueryStatements`, finalize `PendingSetupStmts`.
     b. **Priority 2 — Tier-A route readers:** Admit needed route readers (`RerankPoint`, `NodeIdentity`, plus `NodeExpand` when cold/uncached/needed; `ExactPoint` only when filtered) by reusing already-retained Tier-A slots (checking `reprepares()`, and calling `note_point_slot(point_columns(table).current.is_some())` on retained `QSLOT_RERANK_POINT` reuse!) or preparing lazily through `cursor.offer`. Let `tier_a_bytes` be the summed admitted Tier-A bytes.
     c. **Priority 3 — `admit_carry`:** Unchanged (`cursor.offer_non_closing`).
     d. **Priority 4 — Pre-`open_navigation` disjoint split (`tier_b_budget` vs `nav_surplus`):**
        Compute `post_reader_core = budget.core_bytes(readers.admitted_total())` (from Tier-A + pinned + carry) and `raw_surplus = floor.map_or(0, |f| post_reader_core.saturating_sub(f))`.
        - **Normal-budget branch (`raw_surplus >= 2 * cursor.remaining()` — e.g. 64 MiB, where `2 * cursor.remaining() <= 512 KiB`):**
          - Reserve `tier_b_budget = cursor.remaining()` up front.
          - Before `open_navigation()`, trim any existing live Tier-B slots (largest-first) so `live_tier_b + leased_anchor_bytes <= tier_b_budget` (if a concurrent cursor's `leased_anchor_bytes` alone exceeds `tier_b_budget`, deduct `reserved = tier_b_budget.max(leased_anchor_bytes)` from `raw_surplus`) — guaranteeing live Tier-B and `NavCache` can NEVER overlap during traversal!
          - Hand `open_navigation()` `nav_surplus = raw_surplus.saturating_sub(tier_b_budget.max(leased_anchor_bytes))` (and deduct the same `tier_b_budget.max(leased_anchor_bytes)` from `post_reader_core` / `config.limits.max_vector_bytes` if `open_navigation()` falls through to `NavRoute::Local`, e.g. under `SQLITE_TXN_WRITE` or `SQLITE_AUTH`).
          - Set `admitted_cap = tier_a_bytes + tier_b_budget` (strictly `<= allowance <= MAX_READER_BYTES`, zero double-counting!).
        - **Tight-budget branch (`raw_surplus < 2 * cursor.remaining()` — e.g. Arm A/B budget-pressure probes, `STREAM_LADDER`):**
          - Set `tier_b_budget = 0`.
          - Before `open_navigation()`, call `table.evict_tier_b()` (finalizing in-slot Tier-B statements and bumping `tier_b_epoch` while keeping Tier-A intact!) and finalize `PendingSetupStmts`.
          - Hand `open_navigation()` `nav_surplus = raw_surplus.saturating_sub(leased_anchor_bytes)` (100% of `raw_surplus` when no concurrent cursor holds a leased anchor).
          - Set `admitted_cap = tier_a_bytes` (so lazy `QSLOT_EXACT_POINT` in `x_column` uses a transient prepare instead of encroaching on `NavCache`).
        Run `PRAGMA data_version` / `PRAGMA schema_version` inside `open_navigation()` (reusing `QSLOT_PRAGMA_*` if retained, else staging into `PendingSetupStmts`).
     e. **Priority 5 — Commit Tier-B strictly within `tier_b_budget`:** After `guard.verify(table)?` returns `Ok(())`, offer existing + pending Tier-B slots (`META_ANCHOR`, `SHADOW_STAMP`, `GENERATION`, `RETIRED_COUNT`, `PRAGMA_DV`, `PRAGMA_SV`) via `offer_non_closing` strictly within `tier_b_budget`, committing admitted slots into `QueryStatements` (marking `anchor_lease = Some(AnchorLease { tier_b_epoch, bytes })` and incrementing `query_stmt_retained` when a newly prepared `anchor` is admitted) and finalizing any that do not fit. Notice that on 64 MiB tables, `tier_b_budget` is ~220 KiB, all 6 Tier-B slots use ~65 KiB, and the remaining ~155 KiB inside `admitted_cap` stays reserved and disjoint for lazy `QSLOT_EXACT_POINT` if `x_column(COL_VECTOR)` is called later.
4. **Commit, error cleanup, `SQLITE_TXN_WRITE`, and mutual exclusion:**
   - Commit surviving Tier-A + Tier-B slots into `QueryStatements` ONLY after `guard.verify(table)?` returns `Ok(())`. On ANY error, `SQLITE_BUSY`, `force_demote`, or `force_query_readers_off`, finalize all pending/taken statements, call `table.evict_query_statements()`, and route any warm-leased `(anchor, anchor_lease)` through `table.return_query_anchor(anchor, anchor_lease)` so `query_stmt_retained` decrements symmetrically with `x_close`.
   - Inside `SQLITE_TXN_WRITE`: `NavCache` is bypassed/evicted as in Phase 3, while read-only `QueryStatements` may still be reused (SQLite steps compiled VMs against live transactional pages, and `reset_read_anchor` only resets the statement cursor without affecting the outer transaction).
   - Call `self.evict_query_statements()` in `arm_writer`, `suppress_writer_retention`, `select_rowids`, `destroy`, `rename`, and `Drop` (before `self.writer.get_mut().evict()`).
   - Multi-cursor self-join: when Cursor A holds `QSLOT_META_ANCHOR` (`leased_anchor_bytes > 0`), Cursor B gets a transient anchor (`anchor_lease: None`, finalized on Cursor B's `x_close`); Cursor A resets and returns its anchor on Cursor A's `x_close`.
   - Reprepare metering: every reused slot (Tier-A and Tier-B, including `QSLOT_META_ANCHOR` after `step()`) checks `statement.reprepares()`; if incremented, re-measures `MEMUSED` and demotes largest-first (Tier-B before Tier-A) if `aggregate + leased_anchor_bytes > admitted_cap`.

### D4. Fast safe-Rust `is_finite()` check in `ValidatedVector::new` (1E)

- **Site:** `vectorlite/src/diskann_core/validated_vector.rs:19-27`.
- **Change:** Replace `values.iter().any(|value| !value.is_finite())` with an 8-wide chunked bitwise IEEE-754 exponent check (`const EXP_MASK: u32 = 0x7f80_0000; (v.to_bits() & EXP_MASK) == EXP_MASK`) in pure safe Rust (zero `unsafe`, zero FFI). Exact IEEE-754 equivalence across all bit patterns (`±0.0`, subnormals, normals, `±INFINITY`, quiet/signaling `±NaN`), pinned by exhaustive unit tests across lengths `0..=19`.

### D5. Debug-only C3 instrumentation (`#[cfg(debug_assertions)]` only)

Add Debug-only counters and one test hook (compiled out completely in Release builds — verified via `nm -gU`):
- `vectorlite_test_query_stmt_hits() -> u64` (reused retained slot executions/takes)
- `vectorlite_test_query_stmt_misses() -> u64` (cold prepares staged/admitted into `QueryStatements`)
- `vectorlite_test_query_stmt_evictions() -> u64` (`evict_query_statements()` calls that finalized >= 1 slot)
- `vectorlite_test_query_stmt_retained() -> u64` (live process-wide gauge of currently retained slots across open `DiskAnnTable`s, incremented on admit and decremented on finalize/drop/evict, including leased `QSLOT_META_ANCHOR` until finalized)
- `vectorlite_test_force_query_readers_off()` (one-shot hook consumed at `knn()` start that evicts `QueryStatements` and disables cross-query statement retention for that operation).
- Reset integration: `hits`, `misses`, `evictions` reset inside `reset_query_counters()` (`query.rs:830-836`); `retained` is a live gauge (like `nav_cache_bytes`).

### D6. Complete existing-test reconciliation (zero coverage loss)

1. **`vectorlite/tests/diskann_query_counts.c`:**
   - Capture `retained_before = test_api.query_stmt_retained()` before and `retained_after = test_api.query_stmt_retained()` after every measured window, asserting the exact conservation law `prepares + retained_before == finalizes + retained_after` on EVERY window (cold, warm, uncached, error, fallback, invalidation).
   - Add an explicit full-lifecycle balance check (un-reset from connection open through `sqlite3_close()`, plus post-INSERT / `force_query_readers_off()` checks) proving `total_prepares == total_finalizes` and `query_stmt_retained == 0`.
   - On `counts_ok` (SQ8) & `cq` (SQ4) with `SELECT rowid, distance`:
     - Warm query #2 verifies `prepares == 0`, `finalizes == 0`, `retained_after == retained_before > 0`, `projection == 0`, `memused == 0` (zero new admissions and zero reprepares; relax `CHECK(q->memused >= MEMUSED_MIN_PER_QUERY)` to `q->memused == 0` on `ROUTE_WARM` at `diskann_query_counts.c:1317,1402`), `point_rerank_point == 1` (emitted by `note_point_slot` on retained `QSLOT_RERANK_POINT` reuse), `query_stmt_hits > 0`, `query_stmt_misses == 0`, `nav_hits == 1`, `node_expand == 0`, `blob_opens == 0`, `setup == 8`, and `last_query_visits == expansions + 2*scored + decision + rerank_reads`.
     - Add explicit projected query window (`SELECT rowid, embedding, distance`) verifying `projection == k`, `last_query_visits == expansions + 2*scored + decision + rerank_reads + k`, exact vector bytes, and warm repeat `prepares == 0`, `finalizes == 0`.
   - On `counts_none` (`quantization=none`):
     - `SELECT rowid, distance`: `QSLOT_CURRENT_VERIFY` runs for `k` winners (1 visit each) -> `projection == 0`, `last_query_visits == expansions + 2*scored + decision + 2*k`, warm `prepares == 0`, `finalizes == 0`, `executions + nav_adj_hits == setup + expansions + scored + decision + k + 2`.
     - `SELECT rowid, embedding, distance`: `projection == k`, `last_query_visits == expansions + 2*scored + decision + 2*k` (unchanged, zero double-charging), warm repeat `prepares == 0`, `finalizes == 0`.
   - On `PARTIAL_ADMISSION_TABLE` (`cache_bytes=71000`): verify `retained_after == retained_before` (zero statements retained by `cap`), `prepares == finalizes`, and re-pin the exact observed `prepare_attempts` (`<= PARTIAL_ADMISSION_MAX_ATTEMPTS`).
   - On `FORCED_DEMOTE`, `FORCED_ERROR`, and `STREAM_TABLE`: verify conservation law `prepares + retained_before == finalizes + retained_after`, confirm forced demotion/error evicts the target table's slots (`retained_after <= retained_before`), and use `force_query_readers_off()` + `force_nav_cache_off()` to keep full Format-6 coverage.
2. **`vectorlite/tests/test_diskann_deferred_query.py`:**
   - Reconcile `test_reprepare_mid_query_schema_change_is_transparent_or_fail_closed` (`L1610`) and `test_terminal_reprepare_failure_after_reader_use_is_fail_closed` (`L1799`):
     - Probe Debug counter liveness via `_debug_statement_counters() is not None` (or arming `force_query_readers_off()` on the control probe) so warm `control` (`prepares == 0`) never silently disables `live_counters`.
     - Record `retained_before` / `retained_after` via `_debug_counter("vectorlite_test_query_stmt_retained")` and assert `prepares + retained_before == finalizes + retained_after`; on the warm transparent-reprepare run assert `reader_executions_before_ddl >= 1` and `after_ddl >= 1` (instead of `measured_counters[0] >= 1`, since transparent reprepare runs inside `sqlite3_step`), and verify `query_stmt_retained == 0` after terminal failure and after `db.close()`.
   - `test_current_shadow_edit_divergence_is_graph_route_only` (`L2329`) passes unchanged.
   - Reconcile **both** arms of `test_nav_cache_budget_pressure_drop_shrink_and_partial_admission` (`L6779-6826`): removing 32,032 B of eager `ExactUnfiltered`/`ExactPoint` (plus deferred `NodeExpand`) from Tier-A raises `raw_surplus` by >= 32 KiB at fixed `cache_bytes`, shifting both Phase-3 budget-pressure probes past their Phase-3 flip points (empirically confirmed on Debug `vectorlite.dylib`: Arm A `dim=16` flips from Q2 drop to hit between `616,000` and `620,000`; Arm B `dim=64` flips from `slab_misses=17` at `640,000` to `slab_misses=0` at `656,000`–`682,000`, breaking `L6824`). Lower both probes downward in T5 to sit cleanly inside their Phase-4 target bands (e.g., Arm A ~`560,000` so Q1 admits and Q2 drops `base_bytes > nav_cap` with `hits == 0, misses == 1, bytes == 0`; Arm B ~`600,000` so Q2 remains a partial warm hit with `hits == 1, 0 < bytes < code_bytes, slab_misses > 0`, verified live in T5), preserving both tests' exact cap-binding intent while keeping all Format-5/6 pinned thresholds (`27,000`, `71,000`, `711,832`, `8,623,280`, `131,072`) unchanged.
   - Add 6 Phase-4 test groups:
     1. `SELECT rowid, distance` vs `SELECT rowid, embedding, distance` 0-ULP + vector-byte parity across `auto|sq8|sq4|pq|none` in L2 & Cosine (cold, warm, and `force_query_readers_off()`).
     2. Mid-cursor same-connection mutation between `x_filter` and `x_column(COL_VECTOR)` (fetch 1 row -> DML or DDL on same connection -> fetch row 2) fails closed with `SQLITE_BUSY` (testing both DML via `total_changes`, DDL via `PRAGMA schema_version` -> `ShadowStamp`, and `SQLITE_AUTH` forcing `ShadowStamp` fallback), while cross-connection WAL commit on open read-only cursor succeeds cleanly.
     3. Repeated `COL_VECTOR` reference on one row (`SELECT rowid, embedding, length(embedding)`) returns identical bytes and charges `projection_reads == k` (not `2*k`).
     4. Tight `max_visits` with `SELECT rowid, embedding, distance` fails `SQLITE_TOOBIG` with **0 rows returned** (atomic admission before row 0), plus post-filtered `WHERE distance > ...` case.
     5. `QueryStatements` lifecycle & mutual exclusion: warm query -> `INSERT` (`arm_writer` evicts) -> warm query; control action (`suppress_writer_retention` evicts); `DROP` / `RENAME` / `VACUUM` / `DETACH`; `select_rowids`; `vectorlite_index_build` after cursor close succeeds (`txn_state == NONE`, `stmt_busy == 0`); multi-cursor self-join; `SQLITE_TXN_WRITE` query; `SQLITE_AUTH` installed *after* warm query denying retained `PRAGMA data_version`/`schema_version` degrades cleanly.
     6. Lazy `ExactUnfiltered` shortfall fallback returns complete exact rows when graph traversal yields `< k` live rows.

## 8. Task breakdown

All implementation tasks (T1–T6) are delegated to `opencode-go/deepseek-v4.1-flash` (workhorse tier; `high` for routine tasks, `max` for complex stateful integration in T2/T3). The main agent owns T0 and T7 (baseline freeze, AB/BA benchmark campaign, final C4 verification), coordinates file ownership, and runs the expert-panel reviews.

**Build rule:** Every `ctest` or `pytest` run must follow `cmake --build build/dev -j8` (Debug) or `cmake --build build/release -j8` (Release) so Python loads the freshly deployed library. Use `.venv/bin/python`.

### T0 — Freeze Phase-3 baseline artifact & benchmark harness (Main agent)
- **Dependencies:** User approval of this plan.
- **Files:** Ignored local campaign directory `build/benchmarks/phase4-query-overhead-20261204/` only (zero tracked edits).
- **Outcome:**
  - Verify `git rev-parse HEAD == 457b5d1af705ed906f2e15996befd92b0b05ab7f` on branch `feat/diskann-phase3-nav-cache` with clean tracked tree (do **not** check out local `main`, which is pre-Phase-3 `ac41159`).
  - Build Release baseline (`cmake --build build/release -j8`), freeze `artifacts/baseline-p3.dylib` (`chmod a-w`), and record `BASELINE_SHA`.
  - Copy `build/benchmarks/phase3-nav-cache-20261202/harness/t8-perf/run_perf.py`, `build/benchmarks/phase3-nav-cache-20261202/t5/merge_interleaved.py`, and `build/benchmarks/phase3-nav-cache-20261202/verify_c1_cold_none.py` into the campaign directory, and add a projected-query probe script (`SELECT rowid, embedding, distance`).
- **Verification:** `git rev-parse HEAD` equals `457b5d1af705ed906f2e15996befd92b0b05ab7f`; `shasum -a 256` matches Release output; `nm -gU` confirms zero `vectorlite_test_` symbols.
- **Acceptance:** Frozen Phase-3 artifact and scripts ready for T7 AB/BA comparison.

### T1 — Fast branchless/chunked `is_finite()` in `ValidatedVector::new` (1E)
- **Dependencies:** T0.
- **Implementer:** `opencode-go/deepseek-v4.1-flash` (`high`).
- **Files:** `vectorlite/src/diskann_core/validated_vector.rs`.
- **Outcome:** Replace scalar `!value.is_finite()` loop with 8-wide bitwise `EXP_MASK = 0x7f80_0000` check per D4 (pure safe Rust, zero `unsafe`). Add unit tests covering `±0.0`, subnormals, `f32::MIN_POSITIVE`, `f32::MAX`, `±INFINITY`, quiet/signaling `±NaN`, and lengths `0..=19`.
- **Verification:** `cargo fmt --all --check && cargo clippy --locked --workspace --all-targets -- -D warnings && cargo test --locked --workspace validated_vector`.
- **Acceptance:** All unit tests pass; exact IEEE-754 equivalence verified across every edge case.

### T2 — `Statement::reset_read_anchor`, `QueryStatements`, `QueryProjection`, and `DiskAnnTable`/`virtual_table` hooks
- **Dependencies:** T1.
- **Implementer:** `opencode-go/deepseek-v4.1-flash` (`max`).
- **Files:** `vectorlite/src/sqlite.rs`, `vectorlite/src/diskann_store.rs`, `vectorlite/src/virtual_table.rs`.
- **Outcome:**
  - In `sqlite.rs`: add narrow `pub(crate) fn reset_read_anchor(&mut self) -> Result<()>` per D3.1 (allowing `State::Ready | State::Row | State::Done -> State::Ready`, rejecting `State::Failed`, leaving `Statement::reset()` and its `State::Row` guard/test untouched) plus mock-FFI unit tests verifying state transitions (`Ready | Row | Done -> Ready`, `Failed -> SQLITE_MISUSE`, `reset()` still rejecting `Row`; real SQLite `txn_state == 0` pinned in T5.5).
  - In `diskann_store.rs`: add safe-Rust 12-slot `QueryStatements` (Tier-A slots 0–5, Tier-B slots 6–11, `tier_b_epoch: u64`, `admitted_cap: usize`, `leased_anchor_bytes: usize`, `MEMUSED` + `reprepares()` tracking, largest-first demotion preferring Tier-B before Tier-A, `evict()`, `evict_tier_b()`, `return_query_anchor(stmt, anchor_lease)`, `try_admit_within_cap`, and exact D3.2 `query_stmt_retained` gauge accounting for leased vs transient anchors) owned by `DiskAnnTable::query_stmts: RefCell<QueryStatements>`. Wire `self.evict_query_statements()` into `arm_writer`, `suppress_writer_retention`, `select_rowids`, `destroy`, `rename`, and `Drop`.
  - Add `QueryProjection` (`None | Eager(Vec<Vec<u8>>) | Lazy(LazyProjection)`) and `anchor_lease: Option<AnchorLease>` to `QueryRows` (keeping `select_rowids()` on `QueryProjection::Eager`).
  - In `virtual_table.rs`: update `Cursor`, `x_open`, `x_filter`, `x_column(COL_VECTOR)`, and `x_close`:
    - `x_close` and `x_filter` (cursor reset) return `snapshot_anchor` via `table.return_query_anchor(anchor, anchor_lease)` per D3.2 (calling `reset_read_anchor()`, keeping only if `tier_b_epoch` matches and `reset_read_anchor()` succeeds, else finalizing and decrementing `query_stmt_retained` iff `anchor_lease.is_some()`).
    - `x_column(COL_VECTOR)` serves `Eager` directly, and dispatches `Lazy` to `diskann_query::project_lazy_row(...)` under `DiskannCallbackGuard`.
- **Verification:** `cargo fmt --all --check && cargo clippy --locked --workspace --all-targets -- -D warnings && cargo test --locked --workspace sqlite diskann_store`.
- **Acceptance:** Unit tests verify `reset_read_anchor`, slot reuse, `epoch` invalidation of leased anchor, mutual exclusion with `WriterStatements`, `Drop` finalization, and `reprepares()` demotion.

### T3 — Lazy projection, lazy `ExactUnfiltered`, two-tier `QueryStatements` integration, and D5 counters (`query.rs`)
- **Dependencies:** T2.
- **Implementer:** `opencode-go/deepseek-v4.1-flash` (`max`).
- **Files:** `vectorlite/src/diskann_deferred/query.rs`.
- **Outcome:**
  - Integrate `QueryStatements` per D3.3 pre-`open_navigation` two-tier split: `load_retired` (1) -> Tier-A route readers (2, calling `note_point_slot` on retained `QSLOT_RERANK_POINT` reuse) -> `admit_carry` (3) -> pre-`open_navigation` disjoint split (`raw_surplus >= 2 * cursor.remaining()` reserves `tier_b_budget = cursor.remaining()`, trims live Tier-B to `tier_b_budget`, hands `nav_surplus = raw_surplus - tier_b_budget` to `NavCache`, sets `admitted_cap = tier_a_bytes + tier_b_budget`; otherwise `tier_b_budget = 0`, calls `evict_tier_b()`, hands 100% of `raw_surplus` to `NavCache`, sets `admitted_cap = tier_a_bytes`) (4) -> after `guard.verify(table)?`, commit Tier-B via `offer_non_closing` strictly within `tier_b_budget` (5). Handle `published_generation == None`, `count == 0`, `exact_route`, `graph.fallback`, `allowance == 0`, `SQLITE_TXN_WRITE`, `reprepares()` on all slots (including `QSLOT_META_ANCHOR`), and full eviction on error / `SQLITE_BUSY` / `force_demote` / `force_query_readers_off`.
  - Remove eager `ExactUnfiltered` and unfiltered `ExactPoint` from `graph_reader_plan()` (updating unit tests at `query.rs:6490-6534` and verifying `query.rs:6537-6555`); prepare `ExactUnfiltered` lazily only in shortfall fallback; defer `NodeExpand` on warm `NavCache` hits; prepare `QSLOT_CURRENT_VERIFY` lazily only for unquantized non-fallback `search_exact`.
  - Replace eager `graph.project()` loop with `QueryProjection::Lazy` (running vector-less `QSLOT_CURRENT_VERIFY` with 1 visit/winner and `current_verified_in_filter = true` on unquantized non-fallback `search_exact` per D1.2).
  - Implement `project_lazy_row()` per D1.3 (1-row repeat cache, atomic `remaining_visits >= cursor.result.len().saturating_sub(cursor.current)` check before first row when `!current_verified_in_filter`, fast-path `total_changes` + `QSLOT_PRAGMA_SCHEMA_VERSION` -> `QSLOT_SHADOW_STAMP` fallback mid-cursor `MutationGuard`, `QSLOT_EXACT_POINT` reuse or cap-checked admission, canonical/entry/finite validation).
  - Export D5 Debug counters + `vectorlite_test_force_query_readers_off()` and wire reset into `reset_query_counters()` (`query.rs:830-836`).
- **Verification:** `cargo fmt --all --check && cargo clippy --locked --workspace --all-targets -- -D warnings && cargo test --locked --workspace`.
- **Acceptance:** All Rust unit tests pass plus new unit tests covering two-tier disjoint admission, `allowance == 0` decline, `LazyProjection` repeat-row caching, atomic visit rejection, fast-path + fallback mid-cursor `SQLITE_BUSY`, `quantization=none` visit parity, and `force_query_readers_off`.

### T4 — Update native C gate (`diskann_query_counts.c`) for Phase-4 C3 assertions
- **Dependencies:** T3.
- **Implementer:** `opencode-go/deepseek-v4.1-flash` (`high`).
- **Files:** `vectorlite/tests/diskann_query_counts.c`.
- **Outcome:**
  - Resolve all D5 Debug symbols.
  - Reconcile statement-balance checks per D6.1: exact conservation law `prepares + retained_before == finalizes + retained_after` on EVERY measured window, plus full un-reset lifecycle check ending at `sqlite3_close()` proving `total_prepares == total_finalizes` and `query_stmt_retained == 0`.
  - Verify warm `SELECT rowid, distance` achieves `prepares == 0`, `finalizes == 0`, `retained_after == retained_before > 0`, `projection == 0`, `memused == 0` (relaxing `MEMUSED_MIN_PER_QUERY` to `0` on `ROUTE_WARM`), `point_rerank_point == 1` / `point_node_score == 1`, `query_stmt_hits > 0`, `query_stmt_misses == 0`, `node_expand == 0`, `blob_opens == 0`, and exact `last_query_visits` per route.
  - Add projected query window (`SELECT rowid, embedding, distance`) on both quantized and `quantization=none` verifying `projection == k`, exact vector bytes, exact visit identities (`+k` quantized, unchanged `2*k` on `none`), and warm repeat `prepares == 0`, `finalizes == 0`.
  - Verify `PARTIAL_ADMISSION_TABLE` (`retained_after == retained_before`, `prepares == finalizes`, re-pinning exact observed `prepare_attempts <= PARTIAL_ADMISSION_MAX_ATTEMPTS`) and `STREAM_TABLE` ladder.
- **Verification:** `cmake --build build/dev -j8 && ctest --test-dir build/dev --output-on-failure`.
- **Acceptance:** All Debug CTest tests pass; Release build exports zero `vectorlite_test_` symbols.

### T5 — Python integration, lazy-projection, mid-cursor mutation, and lifecycle tests
- **Dependencies:** T4.
- **Implementer:** `opencode-go/deepseek-v4.1-flash` (`high`).
- **Files:** `vectorlite/tests/test_diskann_deferred_query.py`.
- **Outcome:**
  - Reconcile `test_reprepare_mid_query_schema_change_is_transparent_or_fail_closed` (`L1610`) and `test_terminal_reprepare_failure_after_reader_use_is_fail_closed` (`L1799`) per D6.2 (liveness probe unaffected by warm `prepares == 0`, conservation law `prepares + retained_before == finalizes + retained_after`, `reader_executions_before_ddl >= 1` / `after_ddl >= 1`, `query_stmt_retained == 0` after terminal failure / `db.close()`).
  - Reconcile both Arm A (`L6784`) and Arm B (`L6811`) of `test_nav_cache_budget_pressure_drop_shrink_and_partial_admission` per D6.2 (lowering both probes below their Phase-4 flip thresholds, e.g. ~`560,000` for Arm A and ~`600,000` for Arm B, verified live in T5 so Arm A still drops Q2 and Arm B still exercises partial-cache `slab_misses > 0`), and verify `test_current_shadow_edit_divergence_is_graph_route_only` (`L2329`) passes unchanged.
  - Add all 6 Phase-4 test groups enumerated in D6.2.
- **Verification:** `cmake --build build/dev -j8 && .venv/bin/python -m pytest vectorlite/tests/ bindings/python/vectorlite_py/test/`.
- **Acceptance:** Both Python suites pass 100% on Debug and Release builds.

### T6 — Documentation update (`doc/diskann.md`, `plans/README.md`)
- **Dependencies:** T5 and T7a benchmark measurements (lands before T7b final C4 verification).
- **Implementer:** `opencode-go/deepseek-v4.1-flash` (`high`).
- **Files:** `doc/diskann.md`, `plans/README.md`.
- **Outcome:** Document Phase-4 lazy vector projection (including the `quantization=none` vector-less current-check trade-off, post-filtered zero-projected-row `max_visits` behavior, and `PRAGMA schema_version` mid-cursor mutation-guard threat model), lazy `ExactUnfiltered`, connection-scoped retained query statements (pre-`open_navigation` two-tier disjoint `cache_bytes` split, lifecycle, eviction triggers), Debug counters, and T7a measured warm/projected/cold results; link `phase4.md` in `plans/README.md`.
- **Verification:** All links valid; documentation matches implemented behavior and T7a numbers verbatim.
- **Acceptance:** Accurate docs with zero overclaims.

### T7 — Interleaved AB/BA benchmark (T7a), parity/cold/projected/none probes, and final C4 verification (T7b) (Main agent)
- **Dependencies:** T5 -> T7a measurements -> T6 docs -> T7b final C4 verification matrix.
- **Files:** Ignored outputs under `build/benchmarks/phase4-query-overhead-20261204/` only.
- **Outcome:**
  - **T7a:** Build Release candidate (`cmake --build build/release -j8`), freeze `candidate-p4.dylib` (`CANDIDATE_SHA != BASELINE_SHA`), verify zero `vectorlite_test_` symbols via `nm -gU`. Run 5 interleaved AB/BA pairs (`A1 B1 B2 A2 A3 B3 B4 A4 A5 B5`) across `3000x128`, `10000x128`, `10000x768` at L=10/50/100 (warm `SELECT rowid, distance`, default 2 MiB SQLite cache, zero host PRAGMAs), plus projected-query (`SELECT rowid, embedding, distance`), cold query #1, `quantization=none` warm, and 0-ULP + vector-byte parity checks across `auto|sq8|sq4|pq|none` in L2 & Cosine.
  - **T7b (after T6 docs land):** Run full C4 verification matrix (`cargo fmt --all --check`, strict `cargo clippy`, `cargo test --locked --workspace`, `abi-check`, Debug & Release CTest, Release `nm -gU`, Debug & Release Python suites).
- **Verification:** Automated C1/C2 gate validator exits 0; all C4 commands exit 0 with exact commands and exit codes recorded.
- **Acceptance:** Every C1–C5 criterion passes; any C2 gate miss escalates to the user (never lower gates or add host PRAGMAs).

## 9. Risks and mitigations

| Risk | Failure mode / signal | Mitigation |
|---|---|---|
| `Statement::reset()` rejects `State::Row` on `QSLOT_META_ANCHOR` | Anchor finalizes every `x_close`, breaking `prepares == 0` | Add narrow `Statement::reset_read_anchor()` in `sqlite.rs` (D3.1) allowing `Row -> Ready`, keeping `Statement::reset()` strict for DML. Pinned in T2 unit test. |
| Retained `META_ANCHOR` leaks read txn after cursor close | `vectorlite_index_build` rejects `SQLITE_MISUSE` or `DROP TABLE` hits `SQLITE_LOCKED` | `x_close` and `x_filter` call `reset_read_anchor()` (empirically verified: `txn_state -> 0`, `DROP/VACUUM/DETACH -> OK`); on error or `epoch` mismatch, finalize immediately. Pinned in T5.5. |
| Per-row `ShadowStamp` scan in `x_column` regresses projected queries | ~49 us overhead at `k=10` violates C2 `<= 5%` projected non-regression gate | Fast-path check `total_changes()` + retained `PRAGMA schema_version` (~0.46 us/call = ~4.6 us for `k=10`), falling back to `ShadowStamp` only on mismatch or `SQLITE_AUTH` (D1.3). |
| Setup/pragma `MEMUSED` (~65 KiB) overlaps `NavCache` or starves tight budgets | Tight budgets (`640k` / `71k` / `711,832`) regress or live Tier-B + `NavCache` exceeds `cache_bytes` | Pre-`open_navigation` disjoint split (D3.3): when `raw_surplus >= 2 * cursor.remaining()`, reserve `tier_b_budget = cursor.remaining()`, trim live Tier-B before `open_navigation()`, hand `NavCache` `raw_surplus - tier_b_budget`, set `admitted_cap = tier_a + tier_b_budget`; otherwise `tier_b_budget = 0`, `evict_tier_b()` before `open_navigation()`, hand `NavCache` 100% of `raw_surplus`. Pinned in T4/T5. |
| `QSLOT_CURRENT_VERIFY` double-charges visits on projected `quantization=none` | `3*k` visits instead of `2*k`, breaking `max_visits` and C3 identities | Charge 1 visit/winner in `x_filter` and set `current_verified_in_filter = true` so `x_column` skips a second visit charge (D1.2/D1.3). Pinned in T4/T5. |
| Tight `max_visits` exhausted mid-stream during `x_column(COL_VECTOR)` | Rows 0..i emitted before `SQLITE_TOOBIG` fires | First `x_column` call checks `remaining_visits >= results.len() - current` atomically before yielding row 0 (D1.3). Pinned in T5.4. |
| Multi-table / incremental-window statement counter mismatch | `prepares == finalizes + retained` fails on warm or eviction windows | Use exact conservation law `prepares + retained_before == finalizes + retained_after` across every window plus full-lifecycle balance at `sqlite3_close()` (C3/D6). |
| Warm query #2 disables `live_counters` in `test_reprepare_*` | `control_counters[0] == 0` silently skips counter assertions | Reconcile `L1610` and `L1799` per D6.2 to probe liveness directly and check `reader_executions` + conservation law. |

## 10. Rollback

Phase 4 makes zero on-disk format changes (`FORMAT_VERSION = 6` unchanged) and zero SQL/DDL surface changes. Reverting the commits cleanly restores Phase 3 with full database compatibility. Campaign artifacts live under gitignored `build/benchmarks/phase4-query-overhead-20261204/`.

## 11. Review panel

Configured by user on 2026-12-04 (2 independent smart-tier reviewers at highest available effort):

| Reviewer | Provider / model | Effort | Round 1 (v1) | Round 2 (v2) | Round 3 (v3) | Round 4 (v4) | Integrated Review |
|---|---|---|---|---|---|---|---|
| 1 (`reviewer-neon`) | `github-copilot/gemini-4-neon` | `xhigh` | REVISE (6) | REVISE (2) | APPROVED | **APPROVED** | R1 REVISE (4) / R2 **APPROVED** |
| 2 (`reviewer-glm`) | `opencode-go/glm-5.3` | `max` | REVISE (1) | APPROVED | REVISE (1) | **APPROVED** | R1 APPROVED / R2 **APPROVED** |

Implementer (separate from reviewers): `opencode-go/deepseek-v4.1-flash` (workhorse tier: `high`, raised to `max` for T2/T3).

## 12. Task ledger

| Task | Status |
|---|---|
| T0 Freeze Phase-3 baseline & harness | implemented |
| T1 Fast branchless/chunked `is_finite()` in `ValidatedVector::new` | implemented |
| T2 `reset_read_anchor`, `QueryStatements`, `QueryProjection`, & `DiskAnnTable`/`virtual_table` hooks | implemented |
| T3 `query.rs` lazy projection, lazy `ExactUnfiltered`, two-tier `QueryStatements`, & D5 counters | implemented |
| T4 Native C gate (`diskann_query_counts.c`) | implemented |
| T5 Python integration, lazy-projection, mid-cursor mutation, & lifecycle tests | implemented |
| T6 Documentation (`doc/diskann.md`, `plans/README.md`) | implemented |
| T7 Interleaved AB/BA campaign (T7a), parity/cold/projected/none probes, & final C4 verification (T7b) | implemented |

## 13. Version history

- v1 (2026-12-04): initial Phase-4 plan authored from user-confirmed scope (1C + 1E) and 2-reviewer panel on `457b5d1`. Round 1: `reviewer-glm` REVISE (1 blocker), `reviewer-neon` REVISE (6 blockers).
- v2 (2026-12-04): resolved all 7 Round-1 blockers and folded all non-blocking nits from `reviewer-glm` and `reviewer-neon`. Round 2: `reviewer-glm` APPROVED, `reviewer-neon` REVISE (2 surgical blockers on v2 clauses).
- v3 (2026-12-04): resolved both Round-2 blockers and all nits from `reviewer-neon`. Round 3: `reviewer-neon` APPROVED, `reviewer-glm` REVISE (1 blocker on Arm-B `640,000` "passes unchanged" claim; user chose Option 1 — patch to v4 and run Round 4).
- v4 (2026-12-04): resolved `reviewer-glm`'s Round-3 Arm-B blocker (empirically verified: Arm B `dim=64` drops to `slab_misses=0` at `656,000`–`682,000`, reconciled downward alongside Arm A in §2/C1/D6.2/T5) and folded all Round-3 non-blocking notes (deducting `tier_b_budget.max(leased_anchor_bytes)` on both `open_navigation()` and `NavRoute::Local`, routing warm-leased `anchor` error cleanup in `knn()` through `return_query_anchor()`, and fixing two minor v3 wording leftovers).
- Implementation notes (2026-12-06, post-v4 delivery): (a) added 13th lazy Tier-B slot `QSLOT_ROOT_SCORE = 12` (`QUERY_SLOTS = 13`) so warm `quantization=none` achieves C3.3/D6.1 `prepares == 0, finalizes == 0` without affecting quantized routes; (b) reconciled pre-Phase-4 `test_diskann_projected_cursor_keeps_vector_and_distance_together` (`vectorlite/tests/test_diskann.py:858`) to v4's D1.3 `SQLITE_BUSY` mid-cursor contract; (c) addressed all 4 Round-1 Integrated Review blockers from `reviewer-neon` (pooled `note_read` demotion gauge + `demote_to_admitted` flag, unconditional `evict_query_statements` on every `project_lazy_row` `Err`, operation-local staged lazy readers committed only after `guard.verify`, `QueryStatements::put` `trim_to_cap` + unmeasurable setup scalar fallback).

## 14. Round-1 consolidated blocker and nit responses

| # | Source | Issue | Resolution in v2 |
|---|---|---|---|
| B1 | `reviewer-glm` | §6 & T0 named branch `main` while `HEAD` `457b5d1` is on `feat/diskann-phase3-nav-cache` and local `main` is pre-Phase-3 `ac41159` | Fixed §6 and T0 to name `feat/diskann-phase3-nav-cache` explicitly (warning not to check out `main`) and added T0 acceptance check `git rev-parse HEAD == 457b5d1af705ed906f2e15996befd92b0b05ab7f`. |
| B2 | `reviewer-neon` | `Statement::reset()` (`sqlite.rs:499-515`) rejects `State::Row` with `SQLITE_MISUSE`, so `QSLOT_META_ANCHOR` would finalize on every `x_close` | Added `vectorlite/src/sqlite.rs` to D3.1 and T2 with narrow `Statement::reset_read_anchor(&mut self)` (`Ready/Row/Done -> Ready`, still rejecting `Failed`, leaving `Statement::reset()` untouched) + unit test + `reprepares()` check on reuse. |
| B3 | `reviewer-neon` | `prepares == finalizes + query_stmt_retained` is false across per-query `reset_counters()` windows and multi-table connections | Replaced everywhere (C3, D6, T4, T5) with the exact conservation law `prepares + retained_before == finalizes + retained_after`, plus `retained_after == retained_before` on `PARTIAL_ADMISSION_TABLE` and full un-reset lifecycle balance ending at `sqlite3_close()`. |
| B4 | `reviewer-neon` | Warm `QueryStatements` sets `control_counters[0] == 0` (silently disabling `live_counters`) and transparent reprepare yields `measured_counters[0] == 0` in `test_reprepare_*` (`L1610`, `L1799`) | Reconciled both tests explicitly in D6.2/T5: probe liveness via `_debug_statement_counters() is not None` (or `force_query_readers_off()`), check conservation law + `reader_executions_before_ddl/after_ddl >= 1`, and assert `query_stmt_retained == 0` after terminal failure / `db.close()`. |
| B5 | `reviewer-neon` | D3.3 admitted setup statements before `load_retired` / hot readers / `NavCache`, left cold `PRAGMA` & lazy `ExactPoint` outside `admitted_total`, and left early/non-graph routes unspecified | Redesigned D3.3 with strict 5-stage two-tier disjoint admission (`load_retired` -> Tier-A -> `carry` -> `NavCache` -> Tier-B via `offer_non_closing` from remaining headroom, capped by `admitted_cap` for lazy `ExactPoint`), recorded measured 66,704 B setup `MEMUSED` on host SQLite, and specified all non-graph routes and `SQLITE_TXN_WRITE`. |
| B6 | `reviewer-neon` | Unspecified visit charge on `quantization=none` `QSLOT_CURRENT_VERIFY` vs `x_column(COL_VECTOR)` risked `3*k` double-charging or uncharged SQL | Pinned in C1/D1.2/D1.3/D6.1: charge 1 visit/winner in `x_filter` during `QSLOT_CURRENT_VERIFY` and set `current_verified_in_filter = true` so `x_column` skips a second visit charge, preserving `2*k` on both projected and non-projected `quantization=none` queries. |
| B7 | `reviewer-neon` | Per-row 10-table `QSLOT_SHADOW_STAMP` in `x_column` costs ~49 us at `k=10`, threatening C2 `<= 5%` projected non-regression gate | Replaced unconditional `ShadowStamp` in D1.3 with fast-path `total_changes()` + retained `QSLOT_PRAGMA_SCHEMA_VERSION` (~0.46 us/call), falling back to `QSLOT_SHADOW_STAMP` only when `schema_version` moves or `PRAGMA schema_version` is unavailable/`SQLITE_AUTH`; also tightened atomic visit check to `results.len() - cursor.current`. |
| Nits | Both reviewers | Exact T0 script paths (`harness/t8-perf/run_perf.py`, `t5/merge_interleaved.py`), `reset_query_counters()` line (`query.rs:830-836`), `test_terminal_reprepare_failure_after_reader_use_is_fail_closed` (`L1799`), `query.rs:6490-6534` unit test update, explicit T7a -> T6 -> T7b ordering, exact warm prepare count (11), re-pinning `PARTIAL_ADMISSION` attempts | All folded directly into §2, §5, D2.5, D5, D6, T0, T3, T4, T5, T6, and T7. |


## 15. Round-2 consolidated blocker and nit responses

| # | Source | Issue | Resolution in v3 |
|---|---|---|---|
| B1 | `reviewer-neon` | D3.3's `free_for_tier_b = cursor.remaining().min(surplus.saturating_sub(nav_cap_or_quant_bytes))` yielded `0` on 64 MiB tables, `admitted_cap = Tier-A + Tier-B + free_for_tier_b` double-counted `Tier-B`, and live Tier-B during Query #2's `open_navigation()` overlapped `NavCache` by +66,704 B | Replaced Priority 4–5 in C1/D3.3/T3 with the concrete pre-`open_navigation` disjoint split: when `raw_surplus >= 2 * cursor.remaining()`, reserve `tier_b_budget = cursor.remaining()` up front, trim live Tier-B to `tier_b_budget` before `open_navigation()`, hand `NavCache` `nav_surplus = raw_surplus - tier_b_budget`, and set `admitted_cap = tier_a_bytes + tier_b_budget`; otherwise set `tier_b_budget = 0`, call `evict_tier_b()` before `open_navigation()`, hand `NavCache` 100% of `raw_surplus`, and set `admitted_cap = tier_a_bytes`. Commit Tier-B strictly inside `tier_b_budget` after `guard.verify(table)?`. |
| B2 | `reviewer-neon` | Removing 32,032 B of eager `ExactUnfiltered`/`ExactPoint` shifts `dim=16, cache_bytes=600,000` past the empirically verified `620,000` flip threshold on Arm A of `test_nav_cache_budget_pressure_drop_shrink_and_partial_admission` | Updated §2, C1, D1.2, D6.2, and T5 to remove `600,000` from the unchanged list and explicitly reconcile Arm A (`L6784`) below the Phase-4 drop threshold (e.g., `cache_bytes=560,000`, verified live in T5), keeping Format-5/6 pinned thresholds (`27,000`, `71,000`, `711,832`, `8,623,280`, `131,072`) and `640,000` Arm B unchanged. |
| Nits | `reviewer-neon` & `reviewer-glm` | `ROUTE_WARM` `memused == 0` & `note_point_slot` on retained `QSLOT_RERANK_POINT` reuse; `sqlite.rs` mock-FFI unit-test scope; `AnchorLease` / `tier_b_epoch` exact `query_stmt_retained` gauge invariant; T6 doc notes (projected `quantization=none`, post-filtered `max_visits`, `PRAGMA schema_version` threat model) | All folded directly into D1.1, D3.1, D3.2, D3.3, D6.1, T2, T3, T4, and T6. |


## 16. Round-3 consolidated blocker and nit responses

| # | Source | Issue | Resolution in v4 |
|---|---|---|---|
| B1 | `reviewer-glm` | §2, C1, D6.2, and T5 claimed Arm B (`cache_bytes=640,000`) of `test_nav_cache_budget_pressure_drop_shrink_and_partial_admission` passes unchanged despite removing >= 32 KiB of eager readers on the same warm route | Empirically verified on Debug `vectorlite.dylib` (`cb=640,000 -> slab_misses=17`; `cb=656,000..682,000 -> slab_misses=0`, breaking `L6824`). Updated §2, C1, D1.2, D6.2, and T5 to reconcile Arm B downward alongside Arm A (e.g., ~`600,000`, verified live in T5 so Q2 stays a partial warm hit with `0 < bytes < code_bytes` and `slab_misses > 0`), keeping all Format-5/6 thresholds (`27,000`, `71,000`, `711,832`, `8,623,280`, `131,072`) unchanged. |
| Nits | `reviewer-neon` & `reviewer-glm` | Deduct `tier_b_budget.max(leased_anchor_bytes)` on `open_navigation()` and `NavRoute::Local`; route warm-leased `anchor` error exit in `knn()` through `return_query_anchor()`; fix v3 wording leftovers at `L222` and `L268` | All folded directly into D3.2 and D3.3. |
