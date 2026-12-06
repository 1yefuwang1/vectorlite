# Plan: Per-Maintenance Tunable DiskANN Build Parameters

- **Plan version:** v2
- **Canonical plan file:** `/Volumes/external/vectorlite/plans/2026-12-06-diskann-tunable-maintenance-build-params/plan.md`
- **Date:** 2026-12-06 (Asia/Shanghai)
- **Status:** Completed — all verification suites passed and Final Integrated Review Gate unanimously APPROVED

## Original User Request (Verbatim)

> Here is a self-contained proposal you can paste directly into a new thread:
>
> ---
>
> ### Proposal: Per-Maintenance Tunable DiskANN Build Parameters
>
> **Motivation**
> Currently, DiskANN graph-construction parameters (`degree`, `build_list_size`, `alpha`, `quantization`) are frozen at `CREATE VIRTUAL TABLE` time (`<table>_diskann_meta.descriptor` and `BuildConfig::digest()` in `vectorlite/src/diskann_deferred/jobs.rs:147-161`). If a user ingests data with defaults (`degree=32, build_list_size=100, quantization=auto`) and later needs higher recall (e.g., `degree=64, build_list_size=150`, or `quantization=sq8|none`), they must drop the table and re-ingest all canonical vectors—even though canonical vectors already live in `<table>_diskann_entries` and every maintenance cycle already builds a fresh immutable generation in RAM and atomically swaps it on `publish`.
>
> **Goal**
> Allow overriding `degree`, `build_list_size`, `alpha`, and `quantization` per maintenance job (`index_prepare`), while keeping `CREATE VIRTUAL TABLE` options as defaults for 100% backward compatibility. This enables zero-downtime, zero-re-ingestion recall tuning on live tables.
>
> **Proposed SQL API**
> Keep `CREATE VIRTUAL TABLE ... diskann(...)` unchanged as table defaults. Extend `index_prepare`'s optional JSON payload to accept any subset of:
> ```sql
> INSERT INTO v(operation, path)
> VALUES ('index_prepare', '{"degree": 64, "build_list_size": 150, "alpha": 1.2, "quantization": "sq8"}');
> ```
> Omitted fields inherit from the virtual table's declaration. Apply the same validation rules as `DiskAnnOptions` (`degree` in `2..=10_000`, `0 < build_list_size <= max_visits`, finite `alpha >= 1.0`, `quantization` dimension caps for `sq8`/`sq4`).
>
> **Storage & Design Outline**
> 1. **Per-generation config persistence (Format 7 while pre-release):**
>    - Store the resolved `(degree, build_list_size, alpha, quantization)` on `<table>_diskann_jobs` and `<table>_diskann_generations` (fail-closed on mismatched/invalid values).
>    - Hash the job's resolved config into `config_hash` instead of always reading `table.options()`, keeping `claim` / `build` / `import` / `validate` / `publish` strictly fenced to the exact config chosen at `index_prepare`.
> 2. **Query-path & statement-pool updates:**
>    - Read `degree` (and derived `physical_degree`) and `quantization` from the active `Generation` rather than `table.options()` in `Budget::admit`, `GraphConfig::workspace_floor`, `NodeExpand` adjacency bounds (`physical_degree * 4`), `point_sql` (`RerankPoint` vs 2-table `NodeScore`), `QuantizerPlan`, and `lifecycle::cleanup_record_bytes` (use each retired generation's own `degree`).
>    - Track `generation_id` on `QueryStatements` and evict retained statements whenever `published_generation` changes (matching `NavCache` invalidation), so `QSLOT_NODE_EXPAND`, `QSLOT_RERANK_POINT`, and `QSLOT_CURRENT_VERIFY` re-prepare with the new generation's bounds and SQL shape.
> 3. **Status / observability:**
>    - Surface the job's and published generation's effective `(degree, build_list_size, alpha, quantization)` in `index_status`.
>
> **Key Invariants to Preserve**
> - No change to canonical ingestion (`INSERT`/`UPDATE`/`DELETE`) or deferred-indexing fences.
> - Existing `CREATE VIRTUAL TABLE` + empty/omitted `index_prepare` JSON remains bit-identical in behavior.
> - Open cursors remain pinned to their `snapshot_anchor` generation (even if a new generation with different `degree`/`quantization` is published concurrently).
> - Tight `cache_bytes` / `max_visits` / D10 fail-closed corruption checks and `QueryStatements` conservation laws hold across generation switches (e.g., `degree=32, sq4` → `degree=64, none` → `degree=48, sq8`).
> - `FORMAT_VERSION` bump (6 → 7) cleanly rejects unreleased pre-7 DBs fail-closed with `SQLITE_CORRUPT`.
>
> **Recommended Delivery**
> Base on `main` after PR #63 merges, and run via `/review-gated-delivery` with full Rust/CTest/Python coverage of cross-generation parameter transitions (degree up/down, quantized ↔ `none`, concurrent open cursor during publish, invalid override rejection, and cleanup of mixed-degree retired generations).

## Goal and Success Criteria

**Goal:** Enable per-maintenance-job tuning of DiskANN graph-construction parameters (`degree`, `build_list_size`, `alpha`, `quantization`) without dropping or re-ingesting canonical vectors, while preserving 100% backward compatibility with `CREATE VIRTUAL TABLE` defaults, all deferred-indexing fences, memory/visit budgets, D10 corruption checks, and retained-statement conservation laws.

**Success Criteria:**
1. `index_prepare`, `consolidate`, and `index_restart` accept any subset of `{"degree", "build_list_size", "alpha", "quantization"}` in their JSON payload; omitted fields inherit from the virtual table's `CREATE VIRTUAL TABLE` declaration; empty `"{}"` (and `NULL` on `consolidate`) produces bit-identical behavior to before.
2. Invalid overrides (wrong JSON types, booleans, fractional numbers for integer fields, `NaN`/`Inf`/`< 1.0` for `alpha`, unknown/duplicate keys including on `index_cancel`, `degree` outside `2..=10_000`, `build_list_size == 0` or `> max_visits` or `> u32::MAX`, invalid `quantization` strings, or `sq8`/`sq4` exceeding metric dimension caps) fail closed before any SQL mutation; JSON `alpha` parses its raw number lexeme directly to `f32` with exact midpoint parity against `DiskAnnOptions::parse`.
3. Raising `degree` or `build_list_size` above table defaults verifies minimal query-budget admissibility under the table's unchanged `cache_bytes` at both `prepare` and `publish`, failing closed with `SQLITE_TOOBIG` and preserving any prior serving publication rather than swapping in an unservable graph, while keeping legacy default-only behavior 100% unchanged.
4. Format 7 persists resolved `(degree, build_list_size, alpha_bits, quantization)` as four `INTEGER NOT NULL` columns on both `<table>_diskann_jobs` and `<table>_diskann_generations`, projects them with pre-copy SQLite type guards (`CASE WHEN typeof(col)='integer' THEN col ELSE NULL END`) so oversized corrupt TEXT/BLOB payloads fail closed with `SQLITE_CORRUPT` without materialization, binds them cryptographically to `config_hash`, cross-checks job vs candidate generation configs on `open`, `verify_writable_guard`, `claim_build`, and `bound`, and rejects Format <= 6 databases fail-closed with `SQLITE_CORRUPT`.
5. `<table>_diskann_graph_nodes` DDL caps `length(neighbors)` at `MAX_ADJACENCY_BYTES` (`physical_degree(10_000) * 4 = 52_000`) so a generation can raise `degree` above the table default, while `import_step`, `validate_step`, `read_graph_node`, and `NodeExpand` enforce each generation's exact `physical_degree * 4` bound fail-closed.
6. Every maintenance step (`claim`, `build`, `import`, `validate`, `publish`), every query-path component (`Budget::admit`, `GraphConfig` / `workspace_floor`, `NodeExpand`, `point_sql`/`point_columns`, `open_navigation`, `cold_unquantized_cache`, `setup_quantizer`, `read_graph_node`), and `lifecycle::cleanup_step` read the effective per-job/per-generation parameters rather than `table.options()`.
7. `QueryStatements` tracks `generation_id` and evicts retained statements whenever `published_generation` changes (including cross-connection WAL publishes), preserving exact retained-statement gauge and `tier_b_epoch` conservation laws; open cursors remain pinned to their `snapshot_anchor` generation across concurrent publishes.
8. `index_status` exposes flat `degree`, `build_list_size`, `alpha`, `quantization` on `current_job` and top-level `published_config` (object or `null`).
9. Full verification passes cleanly: `cargo fmt --all --check`, `cargo clippy --locked --workspace --all-targets -- -D warnings`, `cargo test --locked -p vectorlite-sqlite-sys --features abi-check`, and `sh build.sh` (CMake debug build + CTest + both Python suites including new cross-generation tests).

## Scope and Non-Goals

### In Scope
- Adding `DiskAnnBuildParams` (`degree`, `build_list_size`, `alpha`, `quantization`), `QuantizationMode::tag` / `from_tag`, and shared `physical_degree(degree)` / `MAX_ADJACENCY_BYTES` / validation helpers in `vectorlite/src/index_options.rs`.
- Bumping `FORMAT_VERSION` from `6` to `7` in `vectorlite/src/diskann_store.rs`, `vectorlite/src/diskann_deferred/schema.rs`, and `vectorlite/src/diskann_deferred/codec.rs`; extending `diskann_generations` (13 columns) and `diskann_jobs` (23 columns) with four `INTEGER NOT NULL` columns (`degree`, `build_list_size`, `alpha_bits`, `quantization`) read via pre-copy SQLite type-guarded projections; updating `diskann_graph_nodes` DDL `length(neighbors)` ceiling to `MAX_ADJACENCY_BYTES` (`52000`); enforcing per-generation bounds, `config_hash` cryptographic binding, and job/candidate-generation cross-checks fail-closed across `generation_row`, `job_row`, `read_graph_node`, `validate_generation_identities`, `claim_build`, and `jobs::bound`.
- Extending `index_prepare`, `consolidate`, and `index_restart` JSON parsing in `vectorlite/src/diskann_control.rs` (with exact raw JSON number lexeme parsing for `alpha` -> `f32`, while keeping `index_cancel` restricted to `job_id`/`fence`/`force`); adding a bounded query-budget admissibility gate on degree/build_list_size-raising overrides at `prepare` and `publish`; updating `index_status` JSON to surface effective build parameters on `current_job` and top-level `published_config`.
- Threading per-job / per-generation `DiskAnnBuildParams` through `jobs.rs`, `import.rs`, `lifecycle.rs`, `diskann_control.rs`, `diskann_store.rs`, and `diskann_deferred/query.rs`.
- Tracking `generation_id: Option<u64>` on `QueryStatements` and evicting retained query statements on generation switches (while preserving `AnchorLease` / `tier_b_epoch` gauge conservation).
- Updating existing Format-6 test assertions/fixtures to Format 7 and adding thorough Rust, CTest, and Python tests covering all parameter transitions, concurrent open cursors, budget/corruption/oversized-column invariants, midpoint `alpha` parity, `claim_build` cross-check, and mixed-degree GC cleanup.

### Non-Goals
- No automatic migration from unreleased pre-release Format 6 databases (they fail closed with `SQLITE_CORRUPT`).
- No per-maintenance override of table-level runtime/query/schema parameters (`search_list_size`, `cache_bytes`, `max_visits`, `dimension`, `metric`, `vector_type`). `CREATE VIRTUAL TABLE` declaration defaults stay unchanged (note: `<table>_diskann_meta.descriptor` embeds `"format_version": 7`, so its version field advances with Format 7 while its `options` defaults stay unchanged).
- No changes to SQLite FFI bindings (`ffi.rs`, `sqlite.rs`, `vectorlite-sqlite-sys`), canonical DML (`INSERT` / `UPDATE` / `DELETE` / `insert_batch`), HNSW backend, or deferred-indexing fences (no graph work during DML, no SQLite transaction during `vectorlite_index_build`, no background threads).
- No changes to DiskANN 0.60.0 crates, `Cargo.toml`/`Cargo.lock`, or `BuildConfig::digest()` hash algorithm (same inputs produce the exact same SHA-256 digest).

## Planning Decisions

- **Confirmed decisions:**
  1. **Review panel:** 3 independent smart-tier reviewers at their highest available effort: `github-copilot/gpt-6.2-sol` (`max`), `github-copilot/gemini-4-neon` (`xhigh`), and `opencode-go/glm-5.3` (`max`).
  2. **Control surface:** Optional build parameter overrides (`degree`, `build_list_size`, `alpha`, `quantization`) are accepted on `index_prepare`, `consolidate`, and `index_restart`. Omitted fields always inherit from `CREATE VIRTUAL TABLE` defaults (including on `index_restart`, so restarting a job that failed due to an aggressive override cleanly resets to defaults unless new overrides are supplied). `consolidate` with `path IS NULL` continues to map to `"{}"`; `index_prepare` continues to require TEXT JSON (rejecting `NULL`, matching `test_prepare_strict_json_unknown_keys_and_bytes`).
  3. **`index_status` observability:** `current_job` adds flat fields `degree`, `build_list_size`, `alpha`, `quantization` (matching `current_job`'s existing flat field style). Top-level `index_status` adds `published_config`: `{"degree": ..., "build_list_size": ..., "alpha": ..., "quantization": ...}` when a generation is published, or `null` when `published_generation` is `null`.
  4. **On-disk representation in Format 7 (all four columns `INTEGER NOT NULL` for pre-copy safety):**
     - `degree INTEGER NOT NULL CHECK(degree>=2 AND degree<=10000)`
     - `build_list_size INTEGER NOT NULL CHECK(build_list_size>=1 AND build_list_size<=4294967295)`
     - `alpha_bits INTEGER NOT NULL CHECK(alpha_bits>=1065353216 AND alpha_bits<=2139095039)` (exact IEEE-754 `f32::to_bits()` bijection for every finite `f32 >= 1.0`: `1.0f32.to_bits() == 0x3f800000 == 1_065_353_216`, `f32::MAX.to_bits() == 0x7f7fffff == 2_139_095_039`)
     - `quantization INTEGER NOT NULL CHECK(quantization BETWEEN 0 AND 4)` (`0=auto, 1=none, 2=sq8, 3=sq4, 4=pq`)
     - Every column is projected via `CASE WHEN typeof(col)='integer' THEN col ELSE NULL END`. Empirical SQLite VDBE inspection (`EXPLAIN`) and `SQLITE_LIMIT_LENGTH=8192` testing proved that on `INTEGER` columns this emits `Column P5=128` (`OPFLAG_TYPEOFARG`) and never copies oversized corrupt TEXT or BLOB payloads (returning `NULL` -> `SQLITE_CORRUPT`), whereas `REAL` affinity emits `RealAffinity` (`P5=0`) and `length(TEXT)` materializes oversized strings (`SQLITE_TOOBIG`).
  5. **`diskann_graph_nodes` DDL adjacency ceiling:** Replace the table-default `{adjacency_bytes}` placeholder with fixed `MAX_ADJACENCY_BYTES = 52000` (`physical_degree(10_000) * 4`), so a table created with `degree=32` can later publish a `degree=64` (or higher) generation without failing SQLite's table-level `CHECK`. Per-generation import, validation, `read_graph_node`, and `NodeExpand` continue to enforce that generation's exact `physical_degree * 4` bound.
  6. **`SLOT_GRAPH_NODE` retention:** Parameterize `graph_node_sql` with `?2` as the per-generation max adjacency bytes (`CASE WHEN typeof(neighbors)='blob' AND length(neighbors)<=?2 THEN neighbors ELSE NULL END`) so `SLOT_GRAPH_NODE` remains safely retained across generations with different degrees while still enforcing pre-copy BLOB length bounds in SQLite.
  7. **Exact `alpha` JSON lexeme parsing:** Parse the top-level JSON object strictly from the input `&str` (or extract the raw JSON number lexeme for `"alpha"` while validating strict JSON grammar, duplicate keys, and allowed keys) and call `lexeme.parse::<f32>()`, matching `DiskAnnOptions::parse` bit-for-bit even on `f32` rounding midpoints without adding `serde_json` features.
  8. **Query-budget admission gate for raised overrides:** When a maintenance override raises `degree` or `build_list_size` above the table declaration's defaults, verify query-budget admissibility under the table's unchanged `cache_bytes` before committing `prepare` and before `publish` swaps `published_generation`: (a) the minimal non-empty KNN owner reservation `Budget::admit(table, params.physical_degree(), 1, &SearchFilter::None, false)` must fit `cache_bytes`, and (b) if the table's default build params admitted the graph-route core floor (`owner_min + workspace_floor(table_defaults, search_l) <= cache_bytes`), then the override's `owner_min + workspace_floor(override, search_l)` must also fit `cache_bytes`. Default-only jobs (where `degree <= default.degree && build_list_size <= default.build_list_size`) bypass this check completely so legacy tight-`cache_bytes` tests remain 100% unchanged.
- **Alternatives rejected:**
  - *Keeping `length(neighbors)<={adjacency_bytes}` in `diskann_graph_nodes` DDL:* Rejected because raising `degree` above the table's initial default (e.g., `32 -> 64`, the primary motivating use case) would fail SQLite's `CHECK` constraint on `index_import_step`.
  - *Storing `alpha REAL` and `quantization TEXT` in Format 7 (v1 design):* Rejected after Round-1 panel review + empirical SQLite VDBE verification showed `REAL` affinity clears `OPFLAG_TYPEOFARG` (`P5=0`) and `length(TEXT)` materializes oversized strings under `SQLITE_LIMIT_LENGTH` (`SQLITE_TOOBIG` instead of `SQLITE_CORRUPT`). Four `INTEGER` columns eliminate both materialization hazards and avoid expanding FFI bindings while preserving human-readable `alpha`/`quantization` in `index_status` JSON.
  - *Using `serde_json::Value::Number::to_string().parse::<f32>()` without raw lexeme capture (v1 design):* Rejected because locked `serde_json = "1"` without `arbitrary_precision` parses numbers via `f64` first, causing double-rounding on `f32` midpoints vs `DiskAnnOptions::parse`.
  - *Inheriting the cancelled job's overrides on `index_restart`:* Rejected because if a job fails due to an oversized override (e.g. `degree` exceeding `memory_budget_bytes`), inheriting it silently on `index_restart` would trap recovery; inheriting table defaults unless explicitly overridden is predictable and consistent with `index_prepare`.
- **Assumptions:**
  - Pre-release Format 6 databases do not require forward migration; bumping `FORMAT_VERSION` to `7` is explicitly requested.
  - All supported SQLite hosts (>= 3.38.0 for DiskANN) preserve `OPFLAG_TYPEOFARG` on `INTEGER`-affinity columns for `CASE WHEN typeof(col)='integer' THEN col ELSE NULL END`. Verified empirically on the host SQLite runtime.
- **Open questions:** None.

## Initial Repository Baseline

Captured read-only on 2026-12-06 prior to writing this plan:
- **Repository root:** `/Volumes/external/vectorlite`
- **Branch:** `main`
- **HEAD:** `8bba0ccea399fe4f6546086880ca347a8f613050` (`feat(diskann): lazy vector projection, retained query statements, and fast is_finite (Phase 4) (#63)`)
- **Staged changes:** none (`git diff --cached --stat` empty)
- **Unstaged changes to tracked files:** none (`git diff --stat` empty)
- **Pre-existing untracked paths:** `.cache-tmp/` (belongs to the user/environment; must not be modified, reverted, or attributed to this task)

## Review Panel

*(Fallback from 3 to 2 reviewers per explicit user instruction after `github-copilot/gpt-6.2-sol` exited unexpectedly twice.)*

| Reviewer | Provider / Model | Reasoning Effort (Plan & Final Integrated) |
| --- | --- | --- |
| Reviewer 1 | `github-copilot/gemini-4-neon` | `xhigh` |
| Reviewer 2 | `opencode-go/glm-5.3` | `max` |

## Technical Design

### 1. Build-Parameter Model & Exact JSON Parsing
- Introduce `DiskAnnBuildParams` and quantizer tags in `vectorlite/src/index_options.rs`:
  - `QuantizationMode::tag(self) -> u8` (`Auto=>0, None=>1, Sq8=>2, Sq4=>3, Pq=>4`) and `QuantizationMode::from_tag(tag: u8) -> Option<Self>`.
  - Constants & helpers: `MIN_DEGREE = 2`, `MAX_DEGREE = 10_000`, `MIN_ALPHA_BITS: u32 = 1.0f32.to_bits()` (`1_065_353_216`), `MAX_ALPHA_BITS: u32 = f32::MAX.to_bits()` (`2_139_095_039`), `pub fn physical_degree(degree: usize) -> usize { (degree as f32 * 1.3) as usize }`, `pub const MAX_ADJACENCY_BYTES: usize = 52_000` (verified by unit test: `physical_degree(MAX_DEGREE) * 4 == MAX_ADJACENCY_BYTES`).
  - `DiskAnnBuildParams { pub degree: usize, pub build_list_size: usize, pub alpha: f32, pub quantization: QuantizationMode }` with:
    - `from_options(options: &DiskAnnOptions) -> Self`
    - `validate(&self, max_visits: usize, dim: usize, cosine: bool) -> Result<(), String>` (exact `DiskAnnOptions` + metric-dependent `sq8`/`sq4` dimension cap checks)
    - `physical_degree(&self) -> usize`
    - `same_bits(&self, other: &Self) -> bool` (compares `degree`, `build_list_size`, `alpha.to_bits()`, `quantization`).
- In `vectorlite/src/diskann_control.rs`:
  - Keep strict JSON object parsing (`MAX_JSON_BYTES = 4096`, no duplicate keys, no unknown keys). For `alpha`, preserve the exact raw JSON number lexeme from the input `&str` (via a small bounded top-level JSON object token scanner that locates the unquoted JSON number slice for `"alpha"` after strict `Object::parse` validates full JSON syntax, duplicate keys, allowed keys, and that `obj.0.get("alpha")` is `Json::Number(_)`), then parse `raw_lexeme.parse::<f32>()`. This rejects booleans/strings/null/NaN/Inf/`< 1.0` and matches `DiskAnnOptions::parse` bit-for-bit even on `f32` rounding midpoints (e.g., `1.00000005960464477539062499` vs `1.00000005960464477539062501`) without adding `serde_json` features.
  - `degree`, `build_list_size`: strict unsigned integer (`as_u64()`, rejecting booleans, strings, negatives, floats like `64.0`, and values > `i64::MAX` / `usize::MAX`).
  - `quantization`: strict JSON string (`Json::String(s)`), parsed via `QuantizationMode::parse(s)` (exact lowercase spellings: `auto`, `none`, `sq8`, `sq4`, `pq`).
  - Split `prepare_action`'s `allowed` match arms so `"index_cancel"` stays strictly `&["job_id", "fence", "force"]`, `"index_prepare" | "consolidate"` allows `&["degree", "build_list_size", "alpha", "quantization"]`, and `"index_restart"` allows `&["job_id", "fence", "force", "degree", "build_list_size", "alpha", "quantization"]`.
  - Validate `params.validate(...)` and the query-budget override admission check (see §3) before entering `atomic_write`.

### 2. Format 7 Persistence & Pre-Copy Fail-Closed Validation
- **Schema (`vectorlite/src/diskann_store.rs`, `vectorlite/src/diskann_deferred/schema.rs`, `vectorlite/src/diskann_deferred/codec.rs`):**
  - Bump `FORMAT_VERSION: i64 = 7`.
  - `diskann_meta`: `CHECK(format_version=7)`.
  - `diskann_generations` (13 columns): append `degree INTEGER NOT NULL CHECK(degree>=2 AND degree<=10000)`, `build_list_size INTEGER NOT NULL CHECK(build_list_size>=1 AND build_list_size<=4294967295)`, `alpha_bits INTEGER NOT NULL CHECK(alpha_bits>=1065353216 AND alpha_bits<=2139095039)`, `quantization INTEGER NOT NULL CHECK(quantization BETWEEN 0 AND 4)`.
  - `diskann_jobs` (23 columns): append the exact same 4 `INTEGER NOT NULL` columns and `CHECK` constraints.
  - `diskann_graph_nodes`: replace `length(neighbors)<={adjacency_bytes}` with `length(neighbors)<=52000` (`MAX_ADJACENCY_BYTES`). Remove table-level `adjacency_bytes` from `DiskAnnTable`.
  - Update `schema::tests` column-count ceiling assertion (`<= 23`), `jobs.columns[17..19]` / tail-column assertions, and format-version assertions.
- **Pre-copy bounded projections & fail-closed row readers (`vectorlite/src/diskann_store.rs`):**
  - Add helper `int_projection(column: &str) -> String` returning `format!("CASE WHEN typeof({column})='integer' THEN {column} ELSE NULL END")` (emits SQLite `Column P5=128` `OPFLAG_TYPEOFARG`; never copies oversized corrupt TEXT/BLOB values even under tight `SQLITE_LIMIT_LENGTH`).
  - Use `int_projection` for `degree`, `build_list_size`, `alpha_bits`, and `quantization` in both `generation_sql` and `job_sql`.
  - Add `pub(crate) build: DiskAnnBuildParams` to `Generation`, `Job`, and `LazyProjection`.
  - Add `read_build_params(table, stmt, deg_col, bls_col, alpha_bits_col, quant_col) -> Result<DiskAnnBuildParams>`:
    - Reads each column via `nonnegative` (so a guarded `NULL` from a non-integer corrupt payload immediately returns `SQLITE_CORRUPT`).
    - Converts `alpha_bits` -> `u32` within `MIN_ALPHA_BITS..=MAX_ALPHA_BITS` -> `f32::from_bits`, converts `quantization` -> `u8` -> `QuantizationMode::from_tag`, converts `degree` / `build_list_size` -> `usize`, and runs `DiskAnnBuildParams::validate(table.options().max_visits, table.space().dim, table.space().distance_type == DistanceType::Cosine)`; any failure returns `SQLITE_CORRUPT`.
  - Both `generation_row` and `job_row` verify `jobs::build_config_for(self, &build).digest() == config_hash`; mismatch returns `SQLITE_CORRUPT`.
  - `job_row` bounds `import_cursor` and `validation_cursor` using `import::max_units_for(self, j.build.quantization, j.expected_count)?`.
  - `validate_generation_identities` cross-checks that when both `candidate_generation` (`g`) and `active_job` (`j`) exist, `g.config_hash == j.config_hash && g.build.same_bits(&j.build)` (fail-closed with `SQLITE_CORRUPT` at `open()` and `verify_writable_guard()`).
  - `graph_node_sql` binds `?2` as the per-generation adjacency byte cap: `CASE WHEN typeof(neighbors)='blob' THEN length(neighbors) ELSE -1 END, CASE WHEN typeof(neighbors)='blob' AND length(neighbors)<=?2 THEN neighbors ELSE NULL END`. `read_graph_node` computes `max_adj = checked_product(g.build.physical_degree(), 4, "adjacency")?`, binds `?2 = checked_id(max_adj as u64)?`, and passes `max_adj` + `g.build.physical_degree()` to `bounded_blob` and `decode_u32_ids`.

### 3. Maintenance Pipeline, Claim Fence, Query-Budget Gate & Lifecycle
- **Query-budget admission helper (`vectorlite/src/diskann_deferred/query.rs`, called from `diskann_control.rs`, `jobs.rs`, `import.rs`):**
  - Expose `pub(crate) fn admit_override_query_budget(table: &DiskAnnTable, params: &DiskAnnBuildParams) -> Result<()>`:
    - Let `defaults = DiskAnnBuildParams::from_options(table.options())`.
    - If `params.degree <= defaults.degree && params.build_list_size <= defaults.build_list_size`, return `Ok(())` immediately (legacy default-only and downward-tuning behavior is 100% preserved).
    - Otherwise, require the minimal non-empty KNN owner budget `min_budget = Budget::admit(table, params.physical_degree(), 1, &SearchFilter::None, false)?` (returns `SQLITE_TOOBIG` if `owner > cache_bytes`).
    - Furthermore, if the table's defaults admit the graph-route core floor at `search_list_size` (`Budget::admit(table, defaults.physical_degree(), 1, &SearchFilter::None, false)` succeeds AND `workspace_floor_for(table, &defaults, &default_budget, table.options().search_list_size)` fits `default_budget.head_bytes()`), require `workspace_floor_for(table, params, &min_budget, table.options().search_list_size)? <= min_budget.head_bytes()` (returning `SQLITE_TOOBIG` if not).
  - Call `admit_override_query_budget(table, &params)?` in `diskann_control::prepare_action` (before `atomic_write`), inside `jobs::prepare`, AND inside `import::publish` (defense-in-depth before swapping `published_generation`, preserving any prior serving publication on rejection).
- **`vectorlite/src/diskann_deferred/jobs.rs`:**
  - Replace `build_config(table)` with `build_config_for(table, params: &DiskAnnBuildParams) -> BuildConfig`.
  - `prepare(table, params: DiskAnnBuildParams)`: validates `params` and `admit_override_query_budget`, computes `config = build_config_for(table, &params).digest()`, writes `(degree, build_list_size, alpha.to_bits(), quantization.tag())` to both `diskann_generations` and `diskann_jobs`.
  - `claim_build(table, id, owner_nonce)`: reads `g = table.read_generation(j.generation_id)?` and verifies `g.state == 0 && g.job_id == j.job_id && g.source_hash == j.source_hash && g.config_hash == j.config_hash && g.build.same_bits(&j.build) && g.total_count == j.expected_count && g.source_revision == j.cutoff_revision` (fail-closed with `SQLITE_CORRUPT` before mutating `phase` or `owner_nonce`).
  - `bound(table, b)`: verifies `build_config_for(table, &j.build).digest() == b.config_hash`, `j.build.same_bits(&g.build)`, and `g.config_hash == j.config_hash`.
  - `materialize_snapshot`: returns `config: build_config_for(table, &j.build)`.
- **`vectorlite/src/diskann_deferred/import.rs`:**
  - `quantizer_plan(table, quantization, population)` and `max_units_for(table, quantization, population)` take the job's `QuantizationMode`; deduplicate `candidate_record_bytes` onto `index_options::physical_degree`.
  - `verify`, `adjacency`, `validate_step`, `publish` all read `j.build` (`degree`, `build_list_size`, `alpha`, `quantization`, `physical_degree()`) instead of `table.options()`.
  - `publish` invokes `admit_override_query_budget(table, &j.build)?` before transitioning `generations.state` or `meta.published_generation`.
- **`vectorlite/src/diskann_control.rs`:**
  - `build()` uses `jobs::build_config_for(&table, &j.build)` for `native::admit`, `CheckedSnapshot`, `AttemptIdentity`, and `native::build`.
  - `ActionKind::Prepare(DiskAnnBuildParams)` and `ActionKind::Restart(bool, DiskAnnBuildParams)` carry validated params into `execute_action`.
  - `job_json(j)` includes `degree`, `build_list_size`, `alpha`, `quantization`.
  - `status(table)` includes top-level `"published_config"`: `published.as_ref().map(|g| json!({"degree": g.build.degree, "build_list_size": g.build.build_list_size, "alpha": g.build.alpha, "quantization": g.build.quantization.as_str()}))`.
- **`vectorlite/src/diskann_deferred/lifecycle.rs`:**
  - `restart(table, id, fence, owner, force, params)` cancels the active job and calls `jobs::prepare(table, params)`.
  - `cleanup_step(table, opts)`: probes the next garbage generation (`SELECT generation_id FROM {generations} WHERE state=2 ORDER BY generation_id LIMIT 1`). If present, reads & validates it via `table.read_generation(gen_id)?` and computes `per = cleanup_record_bytes(table.vector_bytes(), g.build.physical_degree())?`; if absent, computes `per = cleanup_record_bytes(table.vector_bytes(), table.options().physical_degree())?`. Checks `opts.max_bytes < per` fail-closed before deleting.

### 4. Query Path, `QueryStatements` Generation Tracking & Open Cursors
- **`vectorlite/src/diskann_store.rs` (`QueryStatements`):**
  - Add `generation_id: Option<u64>` field, accessor `generation_id(&self) -> Option<u64>`, mutator `set_generation_id(&mut self, id: u64)`, and reset `self.generation_id = None` inside `evict()`.
  - Add single-borrow helper `DiskAnnTable::evict_query_statements_if_generation_ne(&self, id: u64) -> bool` to avoid any `RefCell` double-borrow footgun.
  - Carry `pub(crate) build: DiskAnnBuildParams` in `LazyProjection`.
- **`vectorlite/src/diskann_deferred/query.rs`:**
  - Immediately after `read_metadata_anchor` yields `metadata.published_generation == Some(id)` (and BEFORE `MutationGuard::capture`, `read_generation`, `load_retired`, or `admit_readers`):
    `table.evict_query_statements_if_generation_ne(id);`
    This guarantees that even on cross-connection WAL publishes where `suppress_writer_retention()` never ran on the reader connection, every retained statement (including `QSLOT_NODE_EXPAND`, `QSLOT_RERANK_POINT`, `QSLOT_CURRENT_VERIFY`, and Tier-B) is evicted before use so the new generation prepares with its exact adjacency bound and SQL shape.
  - In `commit_query_statements(..., generation_id: u64)`:
    - Call `pool.set_generation_id(generation_id)`.
    - For the `if let Some(lease) = *anchor_lease` branch: only charge `lease.bytes` against `tier_b_budget` when `lease.tier_b_epoch == pool.tier_b_epoch()`. If `lease.tier_b_epoch != pool.tier_b_epoch()` (because the generation-change eviction incremented `tier_b_epoch`), leave `*anchor_lease` intact (do not overwrite it and do not charge `tier_b_budget`), so `x_close` -> `return_anchor` finalizes `anchor` and decrements the retained gauge exactly once.
  - Replace every `table.options().degree` / `physical_degree()` / `build_list_size` / `alpha` / `quantization` read in the query path with `generation.build`:
    - `Budget::admit(table, physical_degree, count, filter, project)` (using `generation.build.physical_degree()` once `generation` is loaded; `table.options().physical_degree()` on the no-published-generation branch).
    - `workspace_floor_for(table, &params, &budget, effective_l)` and `GraphConfig` in `knn()`.
    - `ReaderShape::sql(self, table, &generation)`, `point_columns(generation.build.quantization)`, `point_sql(table, generation.build.quantization)`, `node_expand_sql(table, generation.build.physical_degree())`, `node_expand_of` (`generation.build.physical_degree()`).
    - `open_navigation` (`self.generation.build.quantization == QuantizationMode::None`), `cold_unquantized_cache` (`self.generation.build.physical_degree()`), and `setup_quantizer` (`self.generation.build.quantization == QuantizationMode::None`).
    - `lazy_generation` populates `build: lazy.build`.
  - Keep `search_list_size`, `cache_bytes`, and `max_visits` read from `table.options()`.

## Task Breakdown

| ID | Task | Dependencies | Status |
| --- | --- | --- | --- |
| T1 | Add `DiskAnnBuildParams`, `QuantizationMode::tag`/`from_tag`, `physical_degree`, and `MAX_ADJACENCY_BYTES` | None | implemented |
| T2 | Implement Format-7 persistence, pre-copy projections, `SLOT_GRAPH_NODE`, maintenance pipeline, claim/config fences, query-budget override gate, and control/status API (compiling Rust baseline) | T1 | implemented |
| T3 | Wire query-path per-generation parameters, `QueryStatements` generation tracking/eviction, and epoch-guarded `commit_query_statements` | T2 | implemented |
| T4 | Update existing Format-6 Python/C test fixtures and assertions to Format 7 | T3 | implemented |
| T5 | Add comprehensive Rust, CTest, and Python coverage for cross-generation transitions, invalid overrides, midpoint `alpha`, budget gate, claim fence, oversized-column tampering, WAL concurrent cursor, and mixed-degree GC | T4 | implemented |
| T6 | Integration verification: formatting, Clippy, ABI check, and full `sh build.sh` suite | T5 | implemented |

### Detailed Task Specifications

#### T1: Build-parameter model & validation helpers
- **Outcome:** `DiskAnnBuildParams`, `QuantizationMode::tag` / `from_tag`, `MIN_DEGREE`, `MAX_DEGREE`, `MIN_ALPHA_BITS`, `MAX_ALPHA_BITS`, `physical_degree(usize)`, and `MAX_ADJACENCY_BYTES` in `vectorlite/src/index_options.rs`, plus unit tests.
- **Files:** `vectorlite/src/index_options.rs`.
- **Verification:** `cargo test --locked -p vectorlite --lib index_options`.
- **Acceptance criteria:**
  - `DiskAnnBuildParams::validate` enforces exact `DiskAnnOptions` bounds including metric-dependent `sq8`/`sq4` dimension caps.
  - `physical_degree(MAX_DEGREE) * 4 == MAX_ADJACENCY_BYTES == 52_000`.
  - `QuantizationMode::tag` / `from_tag` round-trips all 5 variants (`0..=4`) and rejects `>= 5`.
  - `MIN_ALPHA_BITS == 1.0f32.to_bits() == 1_065_353_216` and `MAX_ALPHA_BITS == f32::MAX.to_bits() == 2_139_095_039`.

#### T2: Format-7 storage, maintenance pipeline, fences, budget gate, and control/status API
- **Outcome:** Complete compiling Rust transition to Format 7 (`FORMAT_VERSION = 7`):
  - `schema.rs` & `codec.rs`: 13-col `diskann_generations`, 23-col `diskann_jobs` (4 `INTEGER NOT NULL` build-param columns), `diskann_graph_nodes` DDL `length(neighbors)<=52000`, `CHECK(format_version=7)`, updated schema/codec unit tests (including `<= 23` and `jobs.columns[17..19]` tail checks).
  - `diskann_store.rs`: remove `adjacency_bytes`; add `build: DiskAnnBuildParams` on `Generation`, `Job`, `LazyProjection`; add `int_projection` pre-copy guards in `generation_sql`/`job_sql`; validate build params and `config_hash == build_config_for(self, &build).digest()` in `generation_row`/`job_row`; cross-check candidate generation vs active job config in `validate_generation_identities`; parameterize `graph_node_sql` (`SLOT_GRAPH_NODE`) with `?2 = max_adj`; add `generation_id: Option<u64>` + `evict_query_statements_if_generation_ne(id)` on `QueryStatements`/`DiskAnnTable`.
  - `jobs.rs`, `import.rs`, `lifecycle.rs`: `build_config_for`, `quantizer_plan`, `max_units_for`, `candidate_record_bytes` using shared `physical_degree`, `prepare`/`bound`/`claim_build` (cross-checking job vs generation configs before mutating phase/owner), `materialize_snapshot`, `import_step`, `validate_step`, `publish` (invoking `admit_override_query_budget`), `restart` (accepting resolved params), `cleanup_step` (per-retired-generation `physical_degree()`), and updated Rust test fixtures.
  - `diskann_control.rs`: strict JSON override parsing with raw `alpha` number-lexeme -> `f32` parsing on `index_prepare`, `consolidate`, and `index_restart` (keeping `index_cancel` restricted to `job_id`/`fence`/`force`); pre-`atomic_write` `admit_override_query_budget`; `build()` using `jobs::build_config_for(&table, &j.build)`; `index_status` exposing flat `degree`/`build_list_size`/`alpha`/`quantization` on `current_job` and top-level `published_config` (object or `null`).
  - `diskann_deferred/query.rs` (compile-bridge portion): expose `admit_override_query_budget` and update `Generation`/`LazyProjection` struct literals so the whole crate compiles and passes all Rust unit tests cleanly at T2's boundary.
- **Files:** `vectorlite/src/diskann_store.rs`, `vectorlite/src/diskann_deferred/{schema,codec,jobs,import,lifecycle,query}.rs`, `vectorlite/src/diskann_control.rs`.
- **Verification:** `cargo test --locked -p vectorlite --lib`.
- **Acceptance criteria:**
  - Entire Rust library compiles and all unit tests pass.
  - Format <= 6 databases fail closed with `SQLITE_CORRUPT`; oversized corrupt TEXT/BLOB in any of the 4 build-param columns projects as `NULL` via `int_projection` without materializing and fails with `SQLITE_CORRUPT`.
  - `claim_build` rejects a split-tampered job/candidate-generation config pair without mutating `phase` or `owner_nonce`.
  - Raised `degree`/`build_list_size` overrides that break minimal KNN or graph-route query admission fail closed with `SQLITE_TOOBIG` at `prepare` and `publish`, while default-only behavior is unchanged.
  - JSON `alpha` midpoint parsing matches `DiskAnnOptions::parse` bit-for-bit.

#### T3: Query path per-generation parameters & `QueryStatements` generation invalidation
- **Outcome:** Query execution reads `degree`, `physical_degree`, `build_list_size`, `alpha`, and `quantization` from `generation.build`; `QueryStatements` evicts retained statements on `published_generation` switches; `commit_query_statements` preserves exact gauge and `tier_b_epoch` conservation.
- **Files:** `vectorlite/src/diskann_deferred/query.rs`.
- **Verification:** `cargo test --locked -p vectorlite --lib -- diskann_query diskann_store`.
- **Acceptance criteria:**
  - `Budget::admit`, `workspace_floor_for`, `GraphConfig`, `ReaderShape::sql`, `point_columns`, `point_sql`, `node_expand_sql`, `node_expand_of`, `open_navigation`, `cold_unquantized_cache`, and `setup_quantizer` all consume `generation.build`.
  - Immediately after `read_metadata_anchor` yields `Some(id)` (and before `MutationGuard::capture` or any reader reuse), `table.evict_query_statements_if_generation_ne(id)` evicts stale retained statements so `QSLOT_NODE_EXPAND` and `QSLOT_RERANK_POINT` re-prepare for the new generation.
  - `commit_query_statements` sets `pool.set_generation_id(generation_id)` and guards the `anchor_lease` charge with `lease.tier_b_epoch == pool.tier_b_epoch()`, keeping retained-statement debug gauges exact across cross-connection switches, tight budgets, demotions, and concurrent open cursors.

#### T4: Update existing Format-6 Python/C test fixtures & assertions to Format 7
- **Outcome:** All pre-existing Python/C integration tests updated cleanly for Format 7 (`format_version == 7`, 13-col `diskann_generations`, 23-col `diskann_jobs`, Format-6 rejection coverage).
- **Files:** `vectorlite/tests/test_diskann.py`, `vectorlite/tests/test_diskann_deferred_{storage,jobs,query,frontend}.py`, `vectorlite/tests/diskann_query_counts.c` (if needed).
- **Verification:** `cmake --build build/dev -j8 && ctest --test-dir build/dev --output-on-failure && python3 -m pytest vectorlite/tests/ bindings/python/vectorlite_py/test/`.
- **Acceptance criteria:**
  - Legacy format rejection tests explicitly verify Format 6 (in addition to 1..5) is rejected fail-closed with `SQLITE_CORRUPT`.
  - Synthetic shadow-table helpers supply all 4 Format-7 `INTEGER` columns and compute matching `BuildConfig::digest()` `config_hash` values.
  - All existing CTest and Python suites pass cleanly (including tight-`cache_bytes` and `MEMUSED` fixtures).

#### T5: Comprehensive Rust, CTest, and Python tests for per-maintenance tuning
- **Outcome:** Automated regression coverage exercising every invariant and failure mode:
  1. **Cross-generation parameter transitions:** `degree=32, sq4` -> `degree=64, none` -> `degree=48, sq8` (plus degree down `64 -> 16`, `none -> sq8`, `auto -> pq`, `alpha` and `build_list_size` changes) on one live table without dropping or re-ingesting canonical vectors; verify KNN results, `index_status` `current_job` + `published_config`, and table reopen (`xConnect`) + DML after publishing a generation with higher `degree` than table default.
  2. **Invalid overrides & midpoint `alpha` parity:** strict JSON type/key/range/dimension-cap rejection on `index_prepare`, `consolidate`, and `index_restart`, plus rejection of build-override keys on `index_cancel`, verifying zero SQL state mutation; `consolidate` with `NULL` and `index_prepare` with `"{}"` stay bit-identical; `index_restart` resets omitted fields to table defaults and accepts fresh overrides; unit + SQL tests proving exact `f32` midpoint parity (`1.00000005960464477539062499` vs `1.00000005960464477539062501`) against `DiskAnnOptions::parse`.
  3. **Query-budget admission gate on raised overrides:** table with `degree=32, cache_bytes=71500` serves KNN at default `degree=32`, rejects `degree=64` override with `SQLITE_TOOBIG` while preserving the serving `degree=32` generation intact, and keeps legacy default-only tight-`cache_bytes` (`27000`) behavior unchanged.
  4. **Cross-connection WAL publish, concurrent open cursor & CTest gauge conservation:** open lazy-projection cursor on Gen 1 (`degree=8, sq4`) remains pinned and reads projected vectors cleanly while Connection 2 publishes Gen 2 (`degree=32, none`); subsequent queries on Connection 1 observe Gen 2, evict stale Gen-1 `QueryStatements` & `NavCache`, re-prepare Slot 0/1 with Gen 2's bounds/shape, converge to warm hits (noting that Query 2 finalizes the stale epoch-0 anchor and Query 3 re-admits `QSLOT_META_ANCHOR`, achieving 0-prepare warm hits by Query 4), and satisfy exact CTest debug-gauge conservation in `diskann_query_counts.c`.
  5. **Fail-closed corruption, oversized payloads & `claim_build` cross-check:** tampering with `degree`, `build_list_size`, `alpha_bits`, `quantization`, `config_hash`, or neighbor blob exceeding the generation's `physical_degree * 4` fails closed with `SQLITE_CORRUPT`; oversized 2 MiB corrupt TEXT/BLOB written into build-param columns with `PRAGMA ignore_check_constraints=ON` fails with `SQLITE_CORRUPT` (never `SQLITE_TOOBIG`) even under a tight `SQLITE_LIMIT_LENGTH`; `claim_build` rejects two independently valid but mismatched job vs candidate-generation config/hash pairs with zero phase/owner mutation.
  6. **Mixed-degree retired generation cleanup:** retire a low-degree generation (`degree=8`, `per = 3936` slab-floored) and a high-degree generation (`degree=1000`, `per = 5304` node-dominated) on opposite sides of the `SLAB_MAX_BYTES + 96` floor; verify `cleanup_step` rejects `max_bytes=4500` on the high-degree retired generation, reclaims it with `max_bytes=6000`, and reclaims the low-degree retired generation with `max_bytes=4500`.
- **Files:** `vectorlite/src/index_options.rs`, `vectorlite/src/diskann_store.rs`, `vectorlite/src/diskann_control.rs`, `vectorlite/src/diskann_deferred/{schema,jobs,import,lifecycle,query}.rs`, `vectorlite/tests/diskann_query_counts.c`, `vectorlite/tests/test_diskann_deferred_{frontend,jobs,query,storage}.py`.
- **Verification:** `cargo test --locked -p vectorlite --lib`, `ctest --test-dir build/dev --output-on-failure`, `python3 -m pytest vectorlite/tests/ bindings/python/vectorlite_py/test/`.
- **Acceptance criteria:** Every scenario above is exercised by an automated test that fails if the corresponding invariant regresses.

#### T6: Full integration & acceptance verification
- **Outcome:** Formatted, warning-free, ABI-checked build passing all Rust, CTest, and Python suites.
- **Verification commands:**
  - `cargo fmt --all --check`
  - `cargo clippy --locked --workspace --all-targets -- -D warnings`
  - `cargo test --locked -p vectorlite-sqlite-sys --features abi-check`
  - `sh build.sh` (runs debug CMake build, CTest, `bindings/python/vectorlite_py/test/`, and `vectorlite/tests/`)
- **Acceptance criteria:** Zero warnings, exit code 0 on all commands, clean diff scoped strictly to approved files, no modification to pre-existing `.cache-tmp/`.

## Risks, Mitigations, and Rollback

- **Risk 1: `QueryStatements` retained-statement gauge leak on cross-connection generation switch.**
  - *Mechanism:* `read_metadata_anchor` checks out `QSLOT_META_ANCHOR` (with a live `AnchorLease`) before discovering `published_generation` changed; evicting `QueryStatements` advances `tier_b_epoch`. If `commit_query_statements` overwrote or charged the stale lease, `x_close` could leak or double-decrement the gauge.
  - *Mitigation:* Guard the `anchor_lease` check in `commit_query_statements` with `lease.tier_b_epoch == pool.tier_b_epoch()`, leaving a stale lease untouched so `return_anchor` finalizes it and decrements the gauge exactly once. Verify with CTest debug-gauge assertions in `diskann_query_counts.c`.
- **Risk 2: `SLOT_GRAPH_NODE` rejecting valid higher-degree published roots on `open()` / `verify_writable_guard()`.**
  - *Mechanism:* `read_graph_node` previously baked table-default `adjacency_bytes` into SQL.
  - *Mitigation:* Parameterize `graph_node_sql` with `?2 = g.build.physical_degree() * 4` and verify `open()` + DML on a table whose published generation has `degree > table.options().degree`.
- **Risk 3: Publishing a degree/build_list_size-raising override that cannot serve KNN under the table's fixed `cache_bytes`.**
  - *Mechanism:* Build/import admission checks the build job's `memory_budget_bytes`, whereas KNN checks the table's runtime `cache_bytes`; a raised `degree` could atomically replace a serving graph with an unservable one.
  - *Mitigation:* Run `admit_override_query_budget` at both `prepare` and `publish` whenever `degree` or `build_list_size` exceeds table defaults, failing closed with `SQLITE_TOOBIG` while preserving prior publications and legacy default-only behavior.
- **Risk 4: Oversized corrupt TEXT/BLOB payloads in build-param columns or `alpha` JSON double-rounding.**
  - *Mechanism:* `REAL` affinity or raw `TEXT` projections cause SQLite to materialize oversized tampered values before Rust checks them; `serde_json` default `f64` parsing double-rounds `f32` midpoints.
  - *Mitigation:* Store all four build-param columns as `INTEGER NOT NULL` (`degree`, `build_list_size`, `alpha_bits`, `quantization`) read through `int_projection` (`OPFLAG_TYPEOFARG`), and parse `alpha` directly from its raw JSON number lexeme via `str::parse::<f32>()`.
- **Risk 5: `diskann_graph_nodes` DDL `CHECK` rejecting raised `degree` on import, or Format-7 `QSLOT_GENERATION` `MEMUSED` shifting tight-budget fixtures.**
  - *Mechanism:* Format 6 baked `length(neighbors)<={adjacency_bytes}` from table defaults; adding 4 columns to `generation_sql` slightly increases `QSLOT_GENERATION` VM memory.
  - *Mitigation:* Format 7 sets the DDL cap to `MAX_ADJACENCY_BYTES` (`52000`), enforcing per-generation bounds in Rust/SQL; T4/T6 run the full CTest and Python tight-`cache_bytes` suites to confirm all budget fixtures pass.
- **Rollback:** All source changes are confined to this feature branch/working tree and Format 7 is pre-release. Reverting the source commits cleanly restores Format 6 behavior for new databases (note: any pre-release database created with Format 7 cannot be reopened by a Format-6 binary because `format_version=7` fails closed).



