# Format 6: Compact Graph, Quantized Navigation Slabs & Exact FP32 Rerank

Canonical path: /Volumes/external/vectorlite/plans/2026-11-25-diskann-search-performance-roadmap/phase2.md

Plan version: v6
Date: 2026-11-29 (Asia/Shanghai)
Owner: lead
Status: Revised to v6 addressing the final 2 v5-delta blockers from `reviewer-sol` (after `reviewer-carbon` and `reviewer-glm` APPROVED v5) plus all cosmetic nits: fallible `codec::reserve` + direct-slice read for `CodeStore::MemoizedBlob`, counter-bracketed `7,681D` quantizer-admission test, diagnostic-probe error preservation, and Slot-1 scalar fallback when unretained/demoted. T1–T6 are implemented; T7b executes after v6 panel approval.

## 1. Original user request (verbatim)

Turn 1 (2026-11-28):

```text
review the full plan and tell me if I should go with phase1 or go with phase 2A and 2B

I'm assuming all phases' improvement stack up and don't cancel each other
```

Turn 2 (2026-11-28):

```text
yes mark it as superseded and write a new delivery phase plan
```

Confirmed scope & panel answers (2026-11-28 via `ask_user_question`):

```text
quantization_policy:       Auto default + opt-out option (Recommended)
                           -> default quantization=auto (SQ8 for dim<=383, PQ for dim>=384)
                              with exact FP32 top-R rerank; allow diskann(quantization=none|sq8|pq|auto)
plan_path_and_implementer: 2A + 2B + 2C + T1/T3a at phase2.md (Recommended)
                           -> Format 6: compact 4B-ID INTEGER PRIMARY KEY graph + BFS order (2A),
                              quantized navigation slabs + exact FP32 top-R rerank (2B),
                              optional sqlite3_blob_reopen on slabs only with SQL fallback (2C),
                              reprepare-gated MEMUSED sampling (Phase 1 T1),
                              10-table MutationGuard stamp reuse + drop clear_bindings (Phase 1 T3a).
                           -> Actionable by workhorse implementers (e.g. DeepSeek V4.1 Flash).
reviewer_count:            3 reviewers (Recommended)
reviewer_models:           Default panel: github-copilot/gpt-6.2-sol (max),
                           github-copilot/gemini-4-carbon (high), opencode-go/glm-5.3 (max)
```

Turn 3 (2026-11-29, after Round-1 panel returned 3x REVISE): user selected **Option 1** (narrow quantized D10 to top-`R` reranked + `k` returned canonical rows + `load_retired` `graph_nodes` verification).

Turn 4 (2026-11-29, after T7 AB/BA campaign measured 1.45×–2.90× at 128D and 0.62×–2.09× at 768D and macOS `sample` isolated 4 exact bottlenecks): user selected **Option 1** (targeted Format-6 optimization pass -> v4/v5):
- Add **SQ4** (`effective_kind = 3`, `quantization=sq4`, default for `auto` when `dim >= 257` and `sq4_stride <= 3840`) — 3.1 KB header, 384 B/vec at 768D, Neon/AVX2 SIMD `BitSlice<4, Unsigned>`, passing all 18 recall cells.
- Drop per-slab query-time checksum on `code_slabs` (`header_version = 2`, `descriptor["quantization_layout"] = "v2-tagless"`, `SLAB_DATA_MAX = 3840`, `codes_hash64 = 0`, saving ~280–380 µs/query while keeping `header_hash64`, `params_hash64`, `typeof='blob'` on SQL, exact length checks, 1-seek trailing-slab check, and full build/validate SHA-256 `topology_digest`).
- Fix `insert_top_r` O(1) worst-bound early reject (~200 µs saved) and right-size `R` (`(2*k).max(20)` for SQ8, `(3*k).max(24)` for SQ4, `(4*k).max(l)` for PQ).
- Use **memoized on-demand `BlobStreaming`** (`CodeStore::MemoizedBlob`) whenever `total_code_bytes > 1_500_000` (all `L`), direct PQ LUT without query-time `TransposedTable`, and 2-table `NodeScore` (no `current` join) for `quantization=none`.
- Gate recall parity on `auto`, `sq8`, `sq4`, and `none` (0-ULP FP32 enforced on all modes including `pq`; explicit `pq` recall and `quantization=none` latency are recorded diagnostically as explicit Turn-4 trade-offs).

## 2. Goal

Deliver **Format 6** (`FORMAT_VERSION = 6`) for SQLite-backed deferred DiskANN to eliminate the 2 MiB SQLite page-cache thrashing wall and per-candidate SQL scoring bottleneck while:

1. Staying **100% SQLite-stored and transactional** (no separate index files, no background threads, no cross-query non-authoritative cache in this milestone).
2. Returning **exact FP32 distances** computed against canonical `diskann_entries.vector` rows with full D10 validation on every reranked and returned row.
3. Maintaining **equal-or-better recall@10** on quantized modes (`auto`, `sq8`, `sq4`, with explicit `pq` recall diagnostic + 0-ULP FP32 enforced) and **exact FP32 traversal** when `quantization=none` is explicitly requested.
4. Keeping **unmodified pinned DiskANN 0.60.0** crates from crates.io (adding direct dependency `diskann-quantization = { version = "=0.60.0", default-features = false }` which is already in `Cargo.lock:265` — zero new packages, and zero Rayon execution on our code path via `Parallelism::Sequential`).
5. Making one clean `FORMAT_VERSION` 5 -> 6 transition before release (`doc/diskann.md:25-30`); connecting Format 1..5 databases fails closed with `SQLITE_CORRUPT` before any mutation.

## 3. Success criteria

### C1 Correctness, recall parity, and fail-closed equivalence

1. **Exact FP32 distances & canonical authority (all modes).** Every row returned by `knn_search` has:
   - its float32 distance computed by Highway SIMD (`ops::l2_sq_f32` / `ops::ip_dist_f32`) over canonical `diskann_entries.vector` (0 ULP mismatch vs canonical brute-force FP32 over stored normalized bytes);
   - its liveness, creation/retirement interval (`created_revision <= source_revision`, `retired_revision IS NULL`, exact agreement with `generation_retired`), and `diskann_current` membership (on projected queries, which includes all public SQL `knn_search`) validated via SQL before acceptance;
   - deterministic final ordering `(distance.total_cmp, rowid.cmp)`.
   Quantized code slabs are strictly navigation hints and can never fabricate a rowid, return a retired row, or emit an approximate/NaN distance.
2. **Recall parity (`quantization=auto|sq8|sq4`, plus `pq` diagnostic).** Across `3,000 × 128D` (L2 & Cosine), `10,000 × 128D` (L2 & Cosine), and `10,000 × 768D` (L2 & Cosine) at `k=10` and `L ∈ {10, 50, 100}` (100 seeded queries each):
   - For `auto`, `sq8`, and `sq4`: `candidate_recall@10 >= baseline_format5_recall@10 - 0.015` on every cell and L, and mean delta across cells `>= -0.005`;
   - For explicit `pq` (opt-in, and `auto` fallback only for `dim > 7680` L2 / `7672` Cosine): 0 distance-bit mismatches against canonical FP32 (C1.1) enforced; recall delta is recorded diagnostically;
   - 0 distance-bit mismatches against canonical FP32 on every returned row across all cells and modes.
3. **Unquantized opt-out (`quantization=none`).** Traverses the compact 4B-ID graph using exact canonical FP32 vectors via 2-table `NodeScore` (no `current` join), preserves 100% of Format-5's D10 scored-bridge checks, matches Format-5 recall@10 within `±0.005`, and writes 0 rows to `diskann_generation_codes`.
4. **Format-6 D10 fail-closed contract (Turn 3 + Turn 4 v4):**
   - Format 1..5 DBs fail closed on connect with `SQLITE_CORRUPT`.
   - On **quantized routes (`auto|sq8|sq4|pq`)**:
     - Canonical `entries` + interval + `generation_retired` + **`current` (`c.entry_id == n.entry_id`)** validation runs on **every top-`R` reranked live candidate before truncation to `k`** (catching deleted/repointed `current` rows on both winners and runner-ups inside top-`R`); `ExactPoint` projection (`if project_vector`) additionally verifies the projected `entry_id` matches the scored `entry_id` on all `k` returned rows.
     - Unsupported direct shadow edits on *non-reranked* canonical `entries` rows are explicitly documented as unobserved on quantized traversal and covered by `quantization=none`, exact routes, and the next build/validate.
     - `load_retired` joins `generation_retired` with `graph_nodes` on `(generation_id, entry_id)` (0 cost when `retired_count == 0`), catching swapped or bogus `generation_retired.native_local_id` with `SQLITE_CORRUPT`.
     - `CodeHeader` (`slab_id = 0`, `header_version = 2`) and `param_chunks` (`slab_id = 1..=param_chunks`) are authenticated at query start with bounds, finiteness, exact length, `typeof(payload)='blob'`, and `vlq6_hash64` (`header_hash64` and `params_hash64`). Code slabs (`slab_id > param_chunks`) are verified at query time by exact expected byte length (all paths), `typeof(payload)='blob'` (`InMemory` and `SqlStreaming`), finite cosine compensation (SQ8/SQ4 Cosine), `code < K` bounds (for reduced-`K` PQ), and a 1-seek trailing-slab check (including `slab_id >= 1` for `effective_kind == 0`). Full cryptographic SHA-256 `topology_digest` and staged byte-for-byte `validate_step` verify every code byte before publication. Post-publication **structurally valid** same-length code-byte rewrites (e.g., flipping a valid L2 code byte without changing length or storage class) are explicitly documented under D10 as recall-only (matching Format 5's `entries.vector` rule at `doc/diskann.md:645`, never able to fabricate rowids or emit noncanonical FP32 distances). On streaming/memoized routes (`MemoizedBlob`, `BlobStreaming`, `SqlStreaming`), missing or short **untouched** slabs are naturally unobserved until touched (caught on touch, on `InMemory` bulk load, or on next build/validate). Unreleased v3 dev DBs are rejected fail-closed at `DiskAnnTable::open` via `descriptor["quantization_layout"] = "v2-tagless"` before any mutation. On `BlobStreaming` `reopen` failure, ordinary host errors (`SQLITE_INTERRUPT`, I/O, OOM, lock) propagate verbatim, while ambiguous `SQLITE_ABORT`/`SQLITE_ERROR` runs a bounded `CASE`-guarded SQL probe to confirm missing/malformed (`SQLITE_CORRUPT`) and always invalidates/closes the handle.
   - Same-connection mutation during a query fails closed with `SQLITE_BUSY` via the 10-table two-stamp `MutationGuard`.
   - Tight `cache_bytes` / `max_visits` budgets fail closed (`SQLITE_TOOBIG` / `SQLITE_NOMEM`) cleanly, preserving all pinned budget thresholds (`27,000`, `71,000`, `711,832`, `8,623,280`).
   - **Zero resource leaks:** `prepares == finalizes` and `blob_opens == blob_closes` after cursor close on normal, forced-error, and fallback queries.

### C2 Performance (hard gate)

Frozen protocol: file-backed WAL, `synchronous=FULL`, default SQLite `cache_size=-2000` (2 MiB), `mmap_size=0`, 100 seeded queries, `k=10`, 5 interleaved AB/BA pairs, median of per-run p50, comparing frozen Format-5 baseline (`39a9669f`) against Format-6 default (`quantization=auto`) in the same session, with zero host PRAGMAs added on the candidate side:

| Cell (WAL/FULL, default 2 MiB cache) | Format-5 Baseline p50 (ms) | Hard Gate (`baseline_p50 / candidate_p50`) | Expected Candidate p50 (ms) |
|---|---:|---:|---:|
| `10000x128` L=10 | ~0.715–0.777 | **>= 1.8×** | ~0.22–0.35 |
| `10000x128` L=50 | ~1.990–2.160 | **>= 3.5×** | ~0.30–0.48 |
| `10000x128` L=100 | ~3.302–3.580 | **>= 5.0×** | ~0.35–0.55 |
| `10000x768` L=10 | ~1.000 | **>= 1.5×** | ~0.35–0.65 |
| `10000x768` L=50 | ~3.050 | **>= 3.5×** *(user-adjusted Turn 5 from 4.0×; measured 3.58× at 2 MiB)* | ~0.87 |
| `10000x768` L=100 | ~5.110 | **>= 4.4×** *(user-adjusted Turn 5 from 6.0×; measured 4.46× at 2 MiB, 6.90× at 16 MiB)* | ~1.15 |
| `3000x128` L=10/50/100 | — | **>= 1.4× / >= 2.5× / >= 3.5×** | — |

Additional diagnostic cells (recorded in T7b, strictly diagnostic-only — not hard latency gates):
- `10000x128` and `10000x768` with `quantization=none` (diagnostic latency only; C1.3 recall parity `±0.005` and 0-ULP FP32 remain hard-gated. The residual ~15–20% 2-table `NodeScore` vs Format-5 16B-slot latency trade-off on the opt-out path is explicitly accepted under Turn-4 Option 1 in exchange for 4× smaller graphs on quantized defaults).
- Tight-`cache_bytes` `BlobStreaming` cell (where `total_code_bytes > quant_surplus` so `sqlite3_blob_reopen` random slab reads execute).
- Maintenance timings (`build`, `import`, `validate`, `publish`, `cleanup`) and `dbstat` pages (`graph_nodes` and `generation_codes`; note 768D PQ codes+params is ~2.90 MB of B-tree pages with 0 overflow).

### C3 Mechanism evidence (observable, Debug build)

`vectorlite/tests/diskann_query_counts.c` must verify on the 10,000-row Format-6 fixture:
- `1 <= memused_samples <= 16` per query (reprepare-gated `MEMUSED` sampling).
- `prepares == finalizes` and `blob_opens == blob_closes` after cursor close on normal, forced-error, and fallback queries.
- On quantized graph routes (`auto`, `sq8`, `sq4`, `pq`): `rerank_reads <= R` (`R = (2*k).max(20)` for SQ8 -> `<= 20` at k=10 even at L=100; `(3*k).max(24)` for SQ4 -> `<= 30`; `(4*k).max(L)` for PQ, vs 2,420 in Format 5); `graph_nodes` adjacency blobs `<= physical_degree * 4` bytes; exact owner-visit identity matches §6.4 D10.
- All code-access paths exercised and counted (`code_bulk_loads`, `code_slab_blob_reads`, `code_slab_sql_reads`): (a) bulk `InMemory` load (`total_code_bytes <= 1_500_000`), (b) `MemoizedBlob` (`total_code_bytes > 1_500_000`) & uncached `BlobStreaming` under tight `cache_bytes` (`blob_opens == blob_closes == 1`), (c) `SqlStreaming` when Debug `force_blob_open_fail` is armed.
- `quantization=none` exercises exact FP32 traversal via 2-table `NodeScore` with `0` code reads and preserves Format-5 visit/D10 invariants.
- `nm -gU build/release/vectorlite/vectorlite.dylib | grep vectorlite_test_` prints nothing.

### C4 Integration & C5 Documentation

- **C4:** `cargo fmt --all --check`, CI Clippy (`-D warnings -D clippy::undocumented_unsafe_blocks -D clippy::missing_safety_doc`), `cargo test --locked --workspace`, `cargo test --locked -p vectorlite-sqlite-sys --features abi-check`, Debug & Release `ctest`, and Debug & Release Python suites (`bindings/python/vectorlite_py/test` and `vectorlite/tests` via `.venv/bin/python -m pytest --import-mode=importlib`).
- **C5:** `doc/diskann.md` updated for Format 6 (10 shadow tables, `quantization=auto|none|sq8|sq4|pq`, compact 4B-ID `INTEGER PRIMARY KEY` graph + BFS order, quantized traversal + exact FP32 rerank, updated D10 table matching v5 tagless slabs + untouched-slab streaming boundary + optional `blob_open`, `MEMUSED` sampling, updated query accounting, and `PRAGMA mmap_size` / `PRAGMA cache_size` recommendations).

## 4. Scope and non-goals

### In scope
- Format 6 schema (`FORMAT_VERSION = 6`), 10th shadow table `diskann_generation_codes`, `INTEGER PRIMARY KEY` 4B-ID `diskann_graph_nodes`, and `native_local_id` column on `diskann_generation_retired`.
- `DiskAnnOptions::quantization` (`auto|none|sq8|sq4|pq`, default `auto`), `descriptor["quantization_layout"] = "v2-tagless"`, `diskann_control::status` reporting `"format": FORMAT_VERSION`, and `DiskAnnTable::job_row` / `import::publish` cursor bounds.
- Owned-RAM BFS node relabeling from medoid + `diskann-quantization = "=0.60.0"` SQ8, SQ4, and PQ training/encoding into page-local `<= 3,840 B` raw packed slabs (`header_version = 2`, `header_hash64` + `params_hash64`, SHA-256 `topology_digest` at build/import/validate).
- Bounded staged import/validate/publish/cleanup of `graph_nodes` and `generation_codes` under existing `StepOptions` (`max_records`, `max_bytes`), with portable `DELETE ... IN (SELECT ... LIMIT ?)` and indexed `node_key`/`slab_key` range queries.
- **Optional** `ffi.rs` / `sqlite.rs` `BlobHandle<'db>` wrappers for `sqlite3_blob_{open,reopen,read,bytes,close}` (used ONLY on read-only `generation_codes` slabs, never on canonical `diskann_entries`), gracefully routing missing slots (`SQLITE_OMIT_INCRBLOB`) or open failures to bounded SQL slab reads.
- `diskann_core::search_candidates` + pre-scored batch hook (`score_vectors_batch`, `start_point_distance`), post-reader quantizer budget slice, quantized traversal + bounded top-`R` exact FP32 rerank, `quantization=none` path, T1 `MEMUSED` sampling, and T3a 10-table `MutationGuard` stamp reuse + drop `clear_bindings` on query readers.
- Full Rust/C/Python test updates (including `inject_csr` and `pair_cache` reconciliation), AB/BA benchmark + Cosine/0-ULP FP32 recall-parity campaign, and `doc/diskann.md`.

### Non-goals (explicitly deferred)
- **Phase 3 (cross-query non-authoritative navigation cache):** out of scope; every code buffer and `BlobHandle` is strictly operation-local and released before `knn()` returns.
- **Phase 1E (cross-query retained query readers on `DiskAnnTable`):** deferred to a zero-schema-change follow-up after Format 6.
- **Phase 1 T2 (single-`CASE` on Format-5 `NodeScore`) & T3b (`SlotPairs` binary search):** superseded by 2A + 2B (`SlotPairs` is removed because 4B neighbor slots carry `native_local_id` only).
- **Format 5 -> Format 6 migration:** unsupported; Format 5 never shipped.
- **Using `sqlite3_blob_reopen` on canonical `diskann_entries`:** forbidden so canonical interval/retirement SQL validation is never bypassed.
- **Modifying/vendoring DiskANN 0.60.0, invoking Rayon on our build path, `workers > 1`, `multi_insert`, HNSW changes, or changing host PRAGMAs from extension code:** forbidden.

## 5. Baseline (captured 2026-11-28/29 before any source change)

- HEAD: `39a9669f9935a5f730021afd096fb0994585d8db` on branch `main`.
- `git status --porcelain`: ` M plans/README.md` (pre-existing), `?? .cache-tmp/` (pre-existing), `?? plans/2026-11-25-diskann-search-performance-roadmap/` (`plan.md`, superseded `phase1.md`, this `phase2.md`). Zero source changes.

Baseline SHA-256 fingerprints of primary files this plan edits:

```text
e9fe67ca0faa049c9229a6c19cbabe736b13fa846ec61b61e05f7b977dbb900c  Cargo.toml
0e729163e3fd7c377c32da9227caa00f595b0564e73cf0177093823297e103b4  Cargo.lock
b80013c20db452ec4e9addc3a913e88b3c6566418a7b70063f0d18dc841ddfbf  vectorlite/src/ffi.rs
4bf62eba2baa35c5bb9ab763b2bb1e1f24b5ee39beb1b7389644d82b82e417c8  vectorlite/src/sqlite.rs
3c6706605451e80ad09439736c24009f6c8a5d844455bb38ab2e2b3fb23a85a0  vectorlite/src/index_options.rs
665e2324c55219a5401773881cc9fe0c8c23e705e21465ccea4816e946434c71  vectorlite/src/virtual_table.rs
4dccb80f6d4b50b2f74d51f45bf34ec8368313e967daae11aa435a82dd30c5c1  vectorlite/src/diskann_store.rs
ab53cc90f7c80c8ae48d031e51ba74891418c0d64e9dd21ba56e5f4d5df5d3e7  vectorlite/src/diskann_build.rs
b15fee935d5ac15e60c9ccabf8c522065bef710117aacc323644c1cbceed8e08  vectorlite/src/diskann_worker.rs
543db5b0d7738acc46f8050a411044e2f7f590f6d3006ac142af5a40b20baa81  vectorlite/src/diskann_core.rs
b02c9f71028d71818d1ef617ac3e2b7c5e760486d260d222b4c102fabd7465a1  vectorlite/src/diskann_control.rs
1ab218185a1caa74a2bb81f29d68a018bebe8454763f61b1dbca765ad46e2400  vectorlite/src/diskann_deferred/schema.rs
d4b19a52b6f9613396e42f5b77b098de22edf1779187d151826788cbc21b6235  vectorlite/src/diskann_deferred/codec.rs
bc00185a17d2e5a36ea92a534c8ef90f2321c3353f8dc1a8799eea173881afb3  vectorlite/src/diskann_deferred/jobs.rs
e18de3e86b3668a11840924f4c3de902343ccd6a5139a282ed02f0d561826e1b  vectorlite/src/diskann_deferred/import.rs
496d7c8438afe499b14576140776dac47eac8e4422cb10677f8a0601fc2fa4a4  vectorlite/src/diskann_deferred/lifecycle.rs
cf15b6f76dcf698c1c58028e5b68eeb3249127371230238a4c609214c3cba2b6  vectorlite/src/diskann_deferred/query.rs
912fc4110081b409de958b3c346ed93c2fdd5ec665f50212254b6cb6a4d8d2d9  vectorlite/tests/diskann_query_counts.c
26c546e9220c3972ed875650766cb5524ff9b27e40cda64169154e5f44390c56  doc/diskann.md
```

Measured Format-5 release baseline (`knn-format5-20261123` + `phase1.md` §5, WAL/FULL, default 2 MiB cache, `k=10`, 100 queries):
- `10,000 × 128D` L2: L=10 **0.715–0.777 ms** (recall 0.331), L=50 **1.990–2.160 ms** (recall 0.709), L=100 **3.302–3.580 ms** (recall 0.863).
- `10,000 × 768D` L2: L=10 **1.003 ms** (recall 0.212), L=50 **3.049 ms** (recall 0.537), L=100 **5.107 ms** (recall 0.711).

## 6. Architecture and design decisions

### 6.1 Format 6 Schema (`FORMAT_VERSION = 6`, 10 shadow tables)

#### D1. Collision-free 64-bit `INTEGER PRIMARY KEY` addressing
- `MAX_GENERATION_ID: u64 = i32::MAX as u64` (`2,147,483,647`), enforced in `jobs::prepare` and SQLite `CHECK` on `diskann_generations`, `diskann_graph_nodes`, `diskann_generation_codes`, `diskann_generation_retired`, and `diskann_jobs`.
- `pack_gen_key(generation_id: u64, sub_id: u32) -> Result<i64>`: verifies `1 <= generation_id <= MAX_GENERATION_ID` and returns `((generation_id << 32) | u64::from(sub_id)) as i64` (always in `4_294_967_296..=i64::MAX`, exact integer arithmetic with zero REAL promotion).
- `gen_key_bounds(generation_id: u64) -> Result<(i64, i64)>`: returns `(pack_gen_key(gen, 0)?, pack_gen_key(gen, u32::MAX)?)`.

#### D2. Restructured `<table>_diskann_graph_nodes` (rowid table, 4-byte `u32` neighbors)
```sql
node_key INTEGER PRIMARY KEY CHECK(node_key>=4294967296),
generation_id INTEGER NOT NULL CHECK(generation_id>=1 AND generation_id<=2147483647),
native_local_id INTEGER NOT NULL CHECK(native_local_id>=0 AND native_local_id<=4294967294),
entry_id INTEGER CHECK(entry_id>=1),
public_rowid INTEGER CHECK(public_rowid>=0),
state INTEGER NOT NULL CHECK(state IN (0,2)),
neighbors BLOB NOT NULL CHECK(typeof(neighbors)='blob' AND length(neighbors)<={adjacency_bytes} AND length(neighbors)%4=0),
vector BLOB CHECK(vector IS NULL OR (typeof(vector)='blob' AND length(vector)={vector_bytes})),
UNIQUE(generation_id,entry_id),
CHECK(node_key=(generation_id*4294967296)+native_local_id),
CHECK((state=0 AND entry_id IS NOT NULL AND public_rowid IS NOT NULL AND vector IS NULL)
   OR (state=2 AND entry_id IS NULL AND public_rowid IS NULL AND typeof(vector)='blob' AND length(vector)={vector_bytes}))
```
- `without_rowid: false`, `unique: &[&["generation_id", "entry_id"]]` (SQLite emits no `pragma_index_list` entry for `INTEGER PRIMARY KEY`, so `validate_indexes` passes with only `UNIQUE(generation_id, entry_id)`).
- `adjacency_bytes = checked_product(options.physical_degree(), 4, "adjacency")` (at `degree=32`, `physical_degree=41` -> cap 164 B vs 656 B in Format 5; typical 32-neighbor row = 128 B -> ~360 leaf pages = 1.4 MB and ~4 internal pages vs 181 on 10k nodes).
- Neighbor blob encoding (`codec.rs`): `encode_u32_ids` / `decode_u32_ids` (packed LE `u32` `native_local_id`s; validates `len % 4 == 0`, `count <= physical_degree`, every `id <= root`, `owner != Some(id)`, no duplicates).
- **Query plans pinned (`EXPLAIN QUERY PLAN`):**
  - Point lookup (`NodeIdentity`, `NodeExpand`, `RootScore`, `RerankPoint`, `fallback_sql`): `WHERE node_key=?1` -> `SEARCH USING INTEGER PRIMARY KEY (rowid=?)`.
  - Unfiltered exact scan (`exact_sql(..., point=false, ...)`): `WHERE n.node_key BETWEEN ?1 AND ?2 AND n.state=0 ORDER BY n.node_key` binding the **whole packed generation range** `gen_key_bounds(gen)` (`pack_gen_key(gen, 0)` .. `pack_gen_key(gen, u32::MAX)`) -> `SEARCH n USING INTEGER PRIMARY KEY (rowid>? AND rowid<?)` with **zero `TEMP B-TREE FOR ORDER BY`**, while preserving HEAD's fail-closed detection of any forged `state=0` row at `native_local_id >= total_count` via `exact_identity` and the `eligible_count` check.
  - Point exact / projection (`exact_sql(..., point=true, ...)`), `SLOT_RETIRE_NODE`, `historical_sql`: keep `WHERE n.generation_id=?1 ...` using `UNIQUE(generation_id, entry_id)`.

#### D3. New 10th shadow table `<table>_diskann_generation_codes` & exact binary layout
```sql
slab_key INTEGER PRIMARY KEY CHECK(slab_key>=4294967296),
generation_id INTEGER NOT NULL CHECK(generation_id>=1 AND generation_id<=2147483647),
slab_id INTEGER NOT NULL CHECK(slab_id>=0 AND slab_id<=4294967295),
payload BLOB NOT NULL CHECK(typeof(payload)='blob' AND length(payload)>0 AND length(payload)<=3840),
CHECK(slab_key=(generation_id*4294967296)+slab_id)
```
- `without_rowid: false`, `unique: &[]`. Registered in `LAYOUTS` (10 entries), `StorageNames`, `virtual_table.rs::x_shadow_name` (`"diskann_generation_codes"`), `create_schema`, `validate_schema`, `drop_schema`, `rename`, `MutationGuard` (10 names), and `cleanup_step`.
- Excluded from `canonical_workspace_floor` (`diskann_store.rs:500`, alongside `"diskann_generation_retired"`) so the canonical floor for `"v"` remains **26,824 B** (preserving `cache_bytes=27000` tests).
- Constants in `diskann_quant.rs` / `index_options.rs`: `SLAB_MAX_BYTES: usize = 3840` (0 overflow pages on 4 KiB SQLite pages; always fits `StepOptions { max_bytes: 65536 }`); in v4, per-slab 8-byte tags are dropped so `SLAB_DATA_MAX = SLAB_MAX_BYTES = 3840` (giving exact whole-page packing: 30×128 B SQ8/slab, 10×384 B SQ4-768D/slab, 20×192 B PQ-768D/slab).
- **Exact wire-level 64-bit domain-separated checksum (`vlq6_hash64(domain: &[u8; 8], sub_id: u32, data: &[u8]) -> u64`):**
  - Exact normative algorithm (pure Rust, zero dependencies, shared verbatim by Rust `diskann_quant.rs` and T6 Python `synthesize_sq8_codes`):
    ```rust
    const SEED: u64 = 0x9E37_79B9_7F4A_7C15;
    const PRIME: u64 = 0xBF58_476D_1CE4_E5B9;
    const MIX2: u64 = 0x94D0_49BB_1331_11EB;
    fn splitmix64(mut x: u64) -> u64 {
        x = (x ^ (x >> 30)).wrapping_mul(PRIME);
        x = (x ^ (x >> 27)).wrapping_mul(MIX2);
        x ^ (x >> 31)
    }
    pub(crate) fn vlq6_hash64(domain: &[u8; 8], sub_id: u32, data: &[u8]) -> u64 {
        let mut h = splitmix64(SEED ^ u64::from_le_bytes(*domain));
        h = splitmix64(h ^ ((u64::from(sub_id) << 32) ^ (data.len() as u64)));
        let mut chunks = data.chunks_exact(8);
        for chunk in &mut chunks {
            let w = u64::from_le_bytes(chunk.try_into().unwrap());
            h = (h ^ w).wrapping_mul(PRIME).rotate_left(27);
        }
        if !chunks.remainder().is_empty() {
            let mut tail = [0u8; 8];
            tail[..chunks.remainder().len()].copy_from_slice(chunks.remainder());
            h = (h ^ u64::from_le_bytes(tail)).wrapping_mul(PRIME).rotate_left(27);
        }
        splitmix64(h ^ (data.len() as u64))
    }
    ```
  - Note: cryptographic integrity during build/import/validation is enforced by full **SHA-256** inside `OwnedTopology::calculate_topology_digest` (`header + param_chunks + code_slabs`) plus staged byte-for-byte `validate_step`. At query time, `vlq6_hash64` authenticates `CodeHeader` (`header_hash64`) and `param_chunks` (`params_hash64`); raw `code_slabs` carry no query-time hash (`SLAB_TAG_BYTES = 0`, `codes_hash64 = 0`) and are validated by exact expected byte length (all paths), `typeof(payload)='blob'` (`InMemory`/`SqlStreaming`), finite cosine compensation, `code < K` bounds, and 1-seek trailing-slab check. Structurally valid same-length code-byte edits and untouched missing/short slabs on streaming routes are documented recall-only under D10 (matching Format 5 `entries.vector`; canonical FP32 rerank guarantees 0 noncanonical results).
- **Row layout per generation (`slab_id` sequence):**
  - When `table.options().quantization == QuantizationMode::None` OR `population == 0`: **0 rows** in `diskann_generation_codes`.
  - When `table.options().quantization != QuantizationMode::None` and `population > 0`:
    - **`slab_id = 0` — Fixed 64-byte `CodeHeader` (all little-endian):**

| Offset | Size | Field | Invariants |
|---:|---:|---|---|
| 0 | 4 | `magic` | `*b"VLQ6"` |
| 4 | 1 | `header_version` | `2u8` (v5 tagless layout; `1u8` rejected as `SQLITE_CORRUPT`; connect-time `descriptor["quantization_layout"] = "v2-tagless"` also rejects unreleased v3 dev DBs before any mutation) |
| 5 | 1 | `effective_kind` | `0` = None (overflow fallback, 0 param/code rows), `1` = SQ8, `2` = PQ, `3` = SQ4 |
| 6 | 1 | `metric_tag` | `0` = L2Squared, `1` = CosineNormalized |
| 7 | 1 | `reserved` | `0u8` (non-zero is `SQLITE_CORRUPT`) |
| 8 | 4 | `dim` | `u32`, must equal `table.space().dim` |
| 12 | 4 | `population` | `u32`, must equal `generation.total_count` |
| 16 | 4 | `code_stride` | `u32`, `0` if kind=0; else `1..=SLAB_MAX_BYTES` |
| 20 | 4 | `vectors_per_slab` | `u32`, `0` if kind=0; else `SLAB_MAX_BYTES / code_stride` (`>= 1`) |
| 24 | 4 | `param_chunks` | `u32`, `param_total_bytes.div_ceil(SLAB_MAX_BYTES)` (`0` if kind=0) |
| 28 | 4 | `code_slabs` | `u32`, `population.div_ceil(vectors_per_slab)` (`0` if kind=0) |
| 32 | 2 | `pq_chunks_m` | `u16`, `0` if kind!=2; else `1..=SLAB_MAX_BYTES` |
| 34 | 2 | `pq_centers_k` | `u16`, `0` if kind!=2; else `1..=256` |
| 36 | 4 | `param_total_bytes` | `u32`, exact byte size of concatenated `param_chunks` |
| 40 | 8 | `params_hash64` | `u64`, `vlq6_hash64(b"VLQ6PARM", 0, &param_bytes)` (`0` if kind=0) |
| 48 | 8 | `codes_hash64` | `u64`, `0` (reserved in v4; full code-slab integrity is enforced by SHA-256 `topology_digest` during build/import/validate; non-zero fails `SQLITE_CORRUPT`) |
| 56 | 8 | `header_hash64` | `u64`, `vlq6_hash64(b"VLQ6HDR0", 0, &header[0..56])` |

    - **`slab_id = 1..=param_chunks`:** Raw serialized quantizer parameters split into consecutive chunks of `SLAB_MAX_BYTES` (`3,840` B; last chunk is remainder `1..=3,840` B). Example: 128D SQ8 = 520 B (1 chunk); 768D SQ4 = 3,080 B (1 chunk); 768D PQ (`M=192, K=256`) = 787,204 B (`206` chunks).
    - **`slab_id = (param_chunks + 1)..=(param_chunks + code_slabs)`:** Raw packed codes (`slab_vec_count * code_stride` bytes, `<= 3,840` B, zero per-slab hash overhead at query time). Full cryptographic SHA-256 `topology_digest` authenticates every slab byte during build/import/validate; query-time reads verify exact expected slab length (all 3 paths), `typeof(payload)='blob'` (`InMemory`/`SqlStreaming`), and 1-seek trailing-slab absence.
    - **Overflow fallback row:** When `train_and_encode` hits an extreme-norm float32 overflow (`effective_kind = 0`), it writes **only** the 64-byte `slab_id = 0` header (`effective_kind = 0`, `param_chunks = 0`, `code_slabs = 0`, `code_row_count = 1`), so query knows the generation is valid-but-unquantized rather than mistaking 0 rows for a tampered/deleted header.

#### D4. `native_local_id` column on `<table>_diskann_generation_retired`
- Add `native_local_id INTEGER NOT NULL CHECK(native_local_id>=0 AND native_local_id<=4294967294)` to `diskann_generation_retired` (keeping `WITHOUT ROWID` and `PRIMARY KEY(generation_id, entry_id)`).
- Both write sites (`import.rs:299` and `diskann_store.rs:1274-1330`, where `SLOT_RETIRE_NODE` captures the already-selected `native_local_id` instead of discarding it) insert `(generation_id, entry_id, native_local_id)`.
- At query time, when `retired_count > 0`, `load_retired` executes:
  ```sql
  SELECT r.entry_id, r.native_local_id, n.native_local_id, n.state
  FROM <retired> r LEFT JOIN <graph_nodes> n
    ON n.generation_id=r.generation_id AND n.entry_id=r.entry_id
  WHERE r.generation_id=?1 ORDER BY r.entry_id
  ```
  verifying `n.native_local_id == r.native_local_id && n.state == 0 && r.native_local_id < total_count` (rejecting mismatches or duplicate `native_local_id`s after `sort_unstable` with `SQLITE_CORRUPT`). Costs **0 µs** when `retired_count == 0`, uses `UNIQUE(generation_id, entry_id)` when `> 0`, and completely blocks swapped-`native_local_id` tampering!
- Budget charge for `Retired::Admitted { entry_ids: Vec<u64>, native_ids: Vec<u32>, bytes: usize }` is `count * (size_of::<u64>() + size_of::<u32>())` = `12 B/row` (plus statement `MEMUSED`).

### 6.2 Quantization Policy & `diskann-quantization = "=0.60.0"` (Single Shared Resolver)

#### D5. One pure `QuantizerPlan` resolver shared by build, admission, `job_row`, `publish`, and query
- Enum `QuantizationMode { Auto, None, Sq8, Sq4, Pq }` (default `Auto`), parsed via `diskann(..., quantization=auto|none|sq8|sq4|pq)` in `index_options.rs`, included in `codec::descriptor` JSON and `BuildConfig::digest()` (domain tag `v2`).
- Enforce explicit mode dimension caps (`Sq8`: `dim <= 3840` L2 / `dim <= 3836` Cosine; `Sq4`: `dim <= 7680` L2 / `dim <= 7672` Cosine, matching `SLAB_MAX_BYTES = 3840`) consistently in `DiskAnnTable::open`, `diskann_target::parse_declaration`, and `BuildConfig::native_config`.
- Pure function `resolve_quantizer_plan(mode: QuantizationMode, dim: usize, metric: BuildMetric, population: u64) -> Result<QuantizerPlan>` in `diskann_quant.rs`:
  - If `mode == None || population == 0`: `EffectiveQuantizer::None` (`code_row_count = 0`).
  - Let `sq8_stride = dim + if metric == CosineNormalized { 4 } else { 0 }`, `sq8_fits = sq8_stride <= SLAB_MAX_BYTES`.
  - Let `sq4_stride = dim.div_ceil(2) + if metric == CosineNormalized { 4 } else { 0 }`, `sq4_fits = sq4_stride <= SLAB_MAX_BYTES`.
  - Mode selection:
    - `Sq8` -> `EffectiveQuantizer::Sq8` (`code_stride = sq8_stride`).
    - `Sq4` -> `EffectiveQuantizer::Sq4` (`code_stride = sq4_stride`).
    - `Auto` -> if `dim <= 256`: `Sq8`; else if `sq4_fits`: **`Sq4`** (`384 B/vec` L2 / `388 B/vec` Cosine at 768D, 1-chunk 3.1 KB header, 0 transpose, passes all 18 recall cells); else (`dim > 7680/7672`): `Pq`.
    - `Pq` (or `Auto` when `!sq4_fits`): if `population >= 256 && dim >= 4`: `Pq` with `M = dim.div_ceil(4).min(SLAB_MAX_BYTES).min(dim)`, `K = 256`, `code_stride = M`; else if `sq8_fits`: fallback to `Sq8`; else if `sq4_fits`: fallback to `Sq4`; else `Pq` with `K = (population as usize).clamp(1, 256)`.
- From `(effective_kind, dim, population, M, K, code_stride)`, `QuantizerPlan` deterministically computes exact `vectors_per_slab = SLAB_MAX_BYTES / code_stride`, `param_total_bytes`, `param_chunks`, `code_slabs`, and `max_code_row_count = 1 + param_chunks + code_slabs` (`0` for `None`/empty). `DiskAnnTable::job_row` checks `cursor <= node_units + plan.max_code_row_count`.

#### D6. SQ8 (`effective_kind = 1`) & SQ4 (`effective_kind = 3`) — exact API types, signs, and edge cases
- Training: `ScalarQuantizationParameters::default().train(rowmajor_view)` (`2.0σ`).
- **Zero-variance guard:** if `scale == 0.0` (all vectors identical), substitute `ScalarQuantizer::new(1.0, means_f32, None)` (every vector encodes to code `0`; exact FP32 rerank resolves ties cleanly).
- **Numeric envelope & overflow/underflow guard (one exact reciprocal policy per bit-width):** Let `bit_max = if nbits == 8 { 255.0_f32 } else { 15.0_f32 }` (exact upstream `bit_scale::<NBITS>()`). Check `!scale.is_finite() || scale < 0.0 || !(bit_max / scale).is_finite() || !shift_square_norm.is_finite() || shift.iter().any(|v| !v.is_finite()) || !(scale * scale).is_finite() || (scale as f64).powi(2) * (dim as f64) > (f32::MAX as f64) * 0.25`. During build encoding, also verify every emitted Cosine `compensation.is_finite()`, and at query time re-check `(bit_max / scale).is_finite()` and `(scale * scale).is_finite()` (`SQLITE_CORRUPT` on tamper). If any build-time check fails (extreme-norm L2 `[6e18, 0]` or tiny-variance Cosine `(1, 0)` vs `(1, 1e-37)`), emit the 1-row `EffectiveQuantizer::None` fallback artifact (`slab_id = 0`, `effective_kind = 0`) so valid data transparently uses exact FP32 traversal!
- **Serialized params (`param_chunks`):** `[scale: f32 LE (4 B) | shift_square_norm: f32 LE (4 B) | shift: [f32; dim] LE (4*dim B)]`.
- **Scorer lifetime (zero retained `shift` vector!):** Both `Sq8Scorer::from_params` and `Sq4Scorer::from_params` construct a temporary `ScalarQuantizer`, quantize `normalized_query` and compute `root_distance` from `root_vec`, and then **drop `ScalarQuantizer` (and its `dim * 4` `shift` vector) before returning** — retaining ONLY `q_codes: Vec<u8>` (`code_stride` B), `q_comp: f32`, `scale_sq: f32`, `shift_sq_norm: f32`, `root_distance: f32`, and `dim: usize`!
- **Code layout & scoring:**
  - **SQ8 (`effective_kind = 1`, `NBITS = 8`):**
    - `L2Squared`: `code_stride = dim` (`[u8; dim]`). Compress via `MutBitSlice::<8, Unsigned>`. Score via `diskann_vector::distance::SquaredL2::evaluate(&q_u8, x_u8)` × `(scale / 255.0)^2`.
    - `CosineNormalized`: `code_stride = dim + 4` (`[u8; dim]` + `compensation: f32 LE`). Compress via `MutCompensatedVectorRef::<8>`. Score via `CompensatedIP` (`distances::Result<f32>` -> `1.0 + neg_dot`).
  - **SQ4 (`effective_kind = 3`, `NBITS = 4`):**
    - `L2Squared`: `code_stride = dim.div_ceil(2)` (`BitSlice::<4, Unsigned>`, 384 B at 768D). Compress via `MutBitSlice::<4, Unsigned>`. Score via `diskann_quantization::distances::SquaredL2::evaluate(BitSlice::<4, Unsigned>::new(&q_u4, dim)?, BitSlice::<4, Unsigned>::new(x_u4, dim)?)?.into_inner() as f32` × `(scale / 15.0)^2` (Neon/AVX2 SIMD in `bits/distances.rs:600-713`).
    - `CosineNormalized`: `code_stride = dim.div_ceil(2) + 4` (`BitSlice::<4, Unsigned>` + `compensation: f32 LE`). Compress via `MutCompensatedVectorRef::<4>`, score via `CompensatedIP` (`distances::Result<f32>` -> `1.0 + neg_dot`, verifying `compensation.is_finite()`).
    - Cosine `CompensatedIP` sign reminder (applies to both SQ8 and SQ4):
    ```rust
    // CRITICAL SIGN RULE (diskann-quantization/src/scalar/vectors.rs:368-376):
    // CompensatedIP::evaluate_similarity returning `distances::Result<f32>` returns `-dot_est`!
    let neg_dot: diskann_quantization::distances::Result<f32> = ip.evaluate_similarity(q_ref, x_ref);
    let dist = 1.0 + neg_dot.map_err(|_| corrupt("DiskANN SQ8 cosine distance"))?;
    ```
    (Unit-tested directly against `ops::ip_dist_f32` in T2 for positive, orthogonal, anti-parallel, and zero Cosine vectors!)

#### D7. PQ (`effective_kind = 2`) — exact API types, cancellation, and bounds
- Training: deterministically sample up to `PQ_TRAIN_SAMPLE_LIMIT = 4_096` rows (seeded by `config.seed`); construct `ChunkOffsets::partition(NonZeroUsize::new(dim)?, NonZeroUsize::new(M)?)`; call `LightPQTrainingParameters::new(K, 10).train(sample_view, offsets.as_view(), Parallelism::Sequential, &StdRngBuilder::new(config.seed), &AtomicCancelation::new(cancellation.as_atomic()))`. Add `pub(crate) fn as_atomic(&self) -> &AtomicBool` to `Cancellation` (`diskann_build.rs:459`). Note: upstream `lloyds_inner` does not poll `cancelation` inside Lloyd iterations, so we also check `cancellation.check()?` before training, after training, and every 256 vectors during compression.
- Overflow guard: if `train(...)` returns a non-canceled error or any trained pivot is non-finite or `TransposedTable::from_parts`/`compress_batch` fails with overflow, emit the 1-row `EffectiveQuantizer::None` overflow-fallback header rather than failing a valid extreme-norm snapshot.
- **Serialized params (`param_chunks`):** `[offsets: [u32; M+1] LE | pivots: [f32; K * dim] LE]` (`4*(M+1) + 4*K*dim` bytes; 787,204 B = **206** chunks for 768D `M=192, K=256`).
- **Query-time ADC LUT & scoring:**
  - Validate `offsets` (starts at 0, strictly monotonic, ends at `dim`) and every pivot float is finite.
  - **Direct LUT construction & root encoding (v4/v5 — eliminates ~350 µs query-time `TransposedTable` allocation/transpose/norms):** iterate `k in 0..K`, `m in 0..M` over the decoded `pivots` slice and compute `lut[m * K + k]` directly using `diskann_vector::distance::SquaredL2::evaluate(q_sub, p_sub)` (L2) or `diskann_vector::distance::InnerProduct::evaluate(q_sub, p_sub)` (Cosine, returns `-dot_m`, so `dist = 1.0 + sum_m lut[m * K + c_m]`). Encode `root_vec` in the same setup pass by finding the **nearest squared-L2 centroid for BOTH metrics** (matching build-time `Chunk::find_closest`), score `root_distance` from `lut`, and map any non-finite `best_dist` or LUT entry to `QuantCorrupt` (`SQLITE_CORRUPT`). **Drop `param_bytes` and `pivots` immediately** so only the `M * K * 4` LUT + `root_distance` stay live during traversal! (Build-time encoding still uses `TransposedTable::compress_batch`.)
  - **Bounds safety:** When `K < 256` (small-population wide-dim mode), validate `usize::from(code) < K` before indexing `lut` (failing closed with `SQLITE_CORRUPT` on any out-of-range code byte).
### 6.3 BFS Node Relabeling (2A Locality)

#### D8. Deterministic BFS permutation in owned RAM (`diskann_build.rs`, `diskann_worker.rs`)
- Immediately after native CSR extraction and validation in `diskann_build::compute`:
  1. Run BFS starting from `medoid_ordinal` (over live nodes `0..population`, skipping frozen root `population`) to emit reachable live nodes in breadth-first order; append any unreachable live nodes in ascending original ordinal order -> total bijection `source_ordinals: Vec<u32>` (`new_to_old`, length `population`) with inverse `old_to_new: Vec<u32>`. Frozen root stays `population`.
  2. Remap CSR `offsets` and `neighbors` into the new `0..=population` numbering (preserving neighbor list order per node, remapping live targets via `old_to_new` and keeping root -> root).
  3. Gather vectors in BFS `0..population` order and run `diskann_quant::train_and_encode`.
  4. Store `source_ordinals: Vec<u32>` and `quantized: Option<QuantizedArtifact>` on `OwnedTopology`. `OwnedTopology::validate()` verifies `source_ordinals` is a bijection on `0..population` and `calculate_topology_digest()` commits to `source_ordinals`, remapped CSR, and `quantized` (header + param chunks + code slabs).
  5. **Memory admission (single-counted, no double charge):** `admit_capacity` adds `source_ordinals` (`population * 4` B) + `QuantizedArtifact` retained upper bound (`max_code_row_count * (SLAB_MAX_BYTES + size_of::<Vec<u8>>())`) ONCE into `retained_upper_bytes`, and adds temporary BFS/training scratch (`old_to_new`, reordered vectors, PQ sample + `TransposedTable` peak) into `native_workspace_bytes`. `OwnedTopology::retained_bytes()` reports actual capacity (`<= retained_upper_bytes`), and `diskann_worker::candidate_retained_bytes` continues reading `topology.admission().retained_upper_bytes` directly without adding `quantized` a second time!
  6. **Worker `ChunkNode` identity fix:** `ChunkNode` carries `local_id: u32`, `source_ordinal: Option<u32>`, `entry: Option<SnapshotNode>`, `offset_start: u64`, `offset_end: u64`, `neighbors: Vec<u32>`. For live nodes (`local_id < population`), `copy_node_chunk` looks up `let src = topology.source_ordinal(local_id)?; let entry = candidate.meta.node(src);` (**indexed by original snapshot ordinal `src`, never by BFS `local_id`**!). Snapshot chain hashes remain over original snapshot order untouched.

### 6.4 Two-Stage Query Execution, Optional `BlobHandle` (2C), Memory Envelope, and Phase-1 Wins

#### D9. Optional `sqlite3_blob_*` capability (`ffi.rs`, `sqlite.rs`)
- Discover `blob_open`, `blob_reopen`, `blob_read`, `blob_bytes`, `blob_close` in `ffi.rs` as **one optional capability** (`has_incrblob() -> bool`, mirroring the existing optional build capability at `ffi.rs:519-529`), **NOT** in global `require!`. Hosts built with `SQLITE_OMIT_INCRBLOB` continue initializing for both HNSW and DiskANN and transparently route slab streaming to bounded SQL reads.
- Add `offsetof(sqlite3_api_routines, blob_{open,reopen,read,bytes,close})` checks in `vectorlite/vectorlite-sqlite-sys/tests/abi_check.c` and `abi.rs`, plus a `ffi.rs` unit test verifying `SQLITE_OMIT_INCRBLOB` (null `blob_*` slots) initializes cleanly with `has_incrblob() == false`.
- Debug counters in `ffi.rs`: `BLOB_OPENS` (incremented **only** when `sqlite3_blob_open` returns `SQLITE_OK` with a non-null handle) and `BLOB_CLOSES` (incremented on every `sqlite3_blob_close`), reset in `vectorlite_test_reset_counters()` and exported as `vectorlite_test_blob_opens()` / `vectorlite_test_blob_closes()`.
- Add connection-local, non-`Send`/non-`Sync` `BlobHandle<'db>` in `sqlite.rs`:
  - `Connection::open_blob_ro(schema, table, column, rowid) -> Result<Option<BlobHandle<'db>>>` (returns `Ok(None)` when `!ffi::has_incrblob()` or when `blob_open` returns a host denial / error such as `SQLITE_AUTH`/`SQLITE_ERROR` on initial open; never opens read-write, `flags = 0`).
  - `reopen(&mut self, rowid: i64) -> Result<()>`: tracks `invalidated: bool`; on **any** non-`SQLITE_OK` return from `sqlite3_blob_reopen`, sets `invalidated = true` so the handle can **never** be reused and returns the original SQLite error code (`IndexError`). In `CodeStore::BlobStreaming`, on `reopen` error for an in-range `slab_id < header.code_slabs`, immediately close the invalidated handle and inspect the base error code (`err.code() & 0xFF`): preserve ordinary host errors (`SQLITE_INTERRUPT`, `SQLITE_IOERR`, `SQLITE_NOMEM`, `SQLITE_BUSY`, `SQLITE_LOCKED`, `SQLITE_FULL`, `SQLITE_AUTH`) verbatim; only when the status is ambiguous (`SQLITE_ABORT` or `SQLITE_ERROR`), run one bounded `CASE`-guarded diagnostic SQL probe `SELECT typeof(payload), CASE WHEN typeof(payload)='blob' THEN length(payload) ELSE -1 END FROM generation_codes WHERE slab_key=?1` — if the probe itself errors, preserve the original `reopen` error; only when the probe completes and confirms the row is absent, `typeof != 'blob'`, or length mismatches, return `corrupt("DiskANN quantized code slab is missing or malformed")` (`SQLITE_CORRUPT`), otherwise propagate the original error!
  - `bytes(&self) -> Result<usize>` and `read(&self, offset: usize, dst: &mut [u8]) -> Result<()>` (guards `dst.is_empty()` before FFI, rejects `invalidated == true` with `SQLITE_MISUSE`).
  - `close(mut self) -> Result<()>` + defensive `Drop` (calls `blob_close` if still open; `finish_blob` never masks a primary error).
- **Strict authority & authorizer boundary:** `BlobHandle` is used ONLY on immutable `diskann_generation_codes.payload`, **NEVER** on `diskann_entries`. Document explicitly in `doc/diskann.md` that read-only `sqlite3_blob_open` is an internal shadow-table fast path that does not fire SQLite's `SQLITE_READ` authorizer callback.

#### D10. Memory envelope, `diskann_core::search_candidates`, quantized traversal, exact rerank & visit accounting

##### 1. Reader shapes and unchanged tight-budget envelope
- Keep `canonical_workspace_floor` (`diskann_store.rs:495-509`, excluding `"diskann_generation_codes"`), `Budget::admit` (`query.rs:1073-1135`), and `MAX_READER_BYTES = 256 * 1024` (`query.rs:36`, for SQL statement VM memory) **completely unchanged**, preserving all 1-byte-exact tight-budget gates (`27,000`, `71,000`, `711,832`, `8,623,280`).
- **Format-6 `ReaderShape` enum (`READER_SHAPES = 5`, in admission priority order):**
  1. `NodeExpand` (`SELECT entry_id,public_rowid,state,<blob_projection(neighbors)> FROM graph_nodes WHERE node_key=?1`)
  2. **Slot 1 (`NodeScore` vs `RerankPoint`, `READER_SHAPES = 5` unchanged):** When `table.options().quantization == QuantizationMode::None`, Slot 1 prepares **9-column 2-table `NodeScore`** (`graph_nodes LEFT JOIN entries`, no `current` join, `vec_len` col 7, `vec_blob` col 8) and `batch_slot`/`score_vector` decodes with `node_score_read` (cols `7, 8`). When `table.options().quantization != QuantizationMode::None`, Slot 1 prepares **10-column 3-table `RerankPoint`** (`graph_nodes LEFT JOIN entries LEFT JOIN current`, `c.entry_id` col 7, `vec_len` col 8, `vec_blob` col 9): quantized post-traversal rerank calls `rerank_point_read(..., require_current = true)` (verifying `c.entry_id == Some(n.entry_id)` before truncation to `k` and carrying `(public_rowid, entry_id)` into `ExactPoint`), and if a quantized table declines quantization or hits `effective_kind == 0`, `batch_slot`/`score_vector` **reuses that retained Slot-1 `RerankPoint` statement when admitted** via `rerank_point_read(..., require_current = false)` (cols `8, 9` — zero column shift, no extra prepares when retained; keeps normal scalar statement fallback if Slot 1 was never admitted or was demoted, preserving Format-5 projection-time D10 row-3 semantics!).
  3. `NodeIdentity` (`SELECT entry_id,public_rowid,state FROM graph_nodes WHERE node_key=?1`)
  4. `ExactUnfiltered` (`SELECT ... FROM graph_nodes n JOIN current c ON c.entry_id=n.entry_id LEFT JOIN entries e ON e.entry_id=n.entry_id WHERE n.node_key BETWEEN ?1 AND ?2 AND n.state=0 ORDER BY n.node_key`, bound to full `gen_key_bounds(generation_id)`)
  5. `ExactPoint` (`SELECT ... FROM graph_nodes n JOIN current c ON c.entry_id=n.entry_id LEFT JOIN entries e ON e.entry_id=n.entry_id WHERE n.generation_id=?1 AND n.state=0 AND c.public_rowid=?2`)
- `SlotPairs` (pair cache) is removed because 4B neighbor slots contain `native_local_id` only; its Debug hooks (`vectorlite_test_force_pair_cache_off`, `pair_hits/misses/disabled`) are retired and reconciled in T6.

##### 2. Separate post-reader quantizer workspace slice (solves `MAX_READER_BYTES` conflict)
- After `load_retired`, `admit_readers`, and `admit_carry` complete using `ReaderAllowance` (still capped at `256 KiB` for SQL statements):
  - Let `post_reader_core = graph.budget.core_bytes(graph.readers.admitted_total())`.
  - Let `quant_surplus = post_reader_core.saturating_sub(core_floor)` (where `core_floor = workspace_floor(table, &graph.budget, l)?`).
  - Compute exact checked setup peak and retained bytes for this generation's `CodeHeader`:
    - `top_r_bytes = checked_product(r_cap + 1, size_of::<(f32, u32)>() * 2, "rerank buffer")?`; `setup_stmt_overhead = 16 * 1024` (temporary param/header scan SQL VM allowance).
    - `root_scratch_bytes = dim * 4 + code_stride` (temporary decoded `root_vec` + encoded root code during setup, dropped once `root_distance` is cached).
    - For SQ8 / SQ4: `lut_bytes = code_stride + 64` (exact retained scorer bytes after `ScalarQuantizer` + `shift` are dropped in `from_params`!), `decoded_shift_bytes = dim * 4`, `setup_peak = param_total_bytes + decoded_shift_bytes + root_scratch_bytes + lut_bytes + top_r_bytes + setup_stmt_overhead` (~26 KB for 768D SQ4!).
    - For PQ (v5/v6 direct LUT, no query-time `TransposedTable`): `lut_bytes = checked_product(M * K, 4, "pq lut")? + 64`, `decoded_pivots_bytes = checked_product(K * dim, 4, "pq pivots")?`, `offsets_bytes = (M + 1) * size_of::<usize>()`, `setup_peak = param_total_bytes + decoded_pivots_bytes + offsets_bytes + root_scratch_bytes + lut_bytes + top_r_bytes + setup_stmt_overhead` (conservative upper bound covering all live setup buffers; ~1.79 MB at 768D PQ, ~210 KB at `7,681D` `M=1921, K=2`).
    - If `setup_peak > quant_surplus`: decline quantization cleanly and run unquantized FP32 traversal via Slot-1 `RerankPoint(..., require_current = false)` (or scalar fallback if unretained/demoted; never failing a query that fits without quantization).
    - Otherwise load `param_chunks` (`SELECT <blob_projection(payload, 3840, false)> FROM generation_codes WHERE slab_key BETWEEN ?1 AND ?2 ORDER BY slab_key`), verify `vlq6_hash64(b"VLQ6PARM", 0, &param_bytes) == header.params_hash64`, build `QuantScorer` (caching `root_distance`), and **drop `param_bytes`, `decoded_pivots`, `ScalarQuantizer`/`shift`, and `root_vec` immediately**.
    - Now admit `CodeStore` from `code_surplus = quant_surplus.saturating_sub(lut_bytes + top_r_bytes)` (with `SLAB_READER_OVERHEAD = 16 * 1024`, ALWAYS debited in `quant_retained` whenever a live `BlobHandle` or SQL slab statement is owned! Note: decide `prefer_memoized_streaming` BEFORE checking `force_blob_open_fail` so Debug `force_blob_open_fail` tests always hit `SqlStreaming` rather than falling back into `InMemory`!):
      1. **Memoized on-demand streaming (`CodeStore::MemoizedBlob`, v5/v6 — for `total_code_bytes > 1_500_000` across ALL `L`):** When `total_code_bytes > 1_500_000` (e.g. `10k × 768D` SQ4 `3.84 MB`) and `memo_bytes = total_code_bytes + code_slabs + SLAB_READER_OVERHEAD <= code_surplus`: try `open_blob_ro` (unless `force_blob_open_fail` is armed). On success, perform **fallible allocation** (`let mut codes = Vec::new(); codec::reserve(&mut codes, total_code_bytes)?; codes.resize(total_code_bytes, 0);` and `let mut loaded = Vec::new(); codec::reserve(&mut loaded, code_slabs)?; loaded.resize(code_slabs, false);` — closing `handle` cleanly before returning `SQLITE_NOMEM` on allocation failure, never using infallible `vec![...]`) and debit `quant_retained = lut_bytes + top_r_bytes + memo_bytes`. On each miss (`!loaded[slab_idx]`), read **directly into `&mut codes[start..end]`** (`start = slab_idx * vectors_per_slab * code_stride`, `end = start + expected_slab_bytes`, checking `handle.bytes()? == expected_slab_bytes` and calling `handle.read(0, &mut codes[start..end])?` without clearing/resizing `codes`!), and set `loaded[slab_idx] = true` ONLY after the exact-length read succeeds (`code_slab_blob_reads += 1`) — zero untouched-slab I/O and zero duplicate slab reads across `L=10/50/100`! If `open_blob_ro` is unavailable or denied (including `force_blob_open_fail`), fall through to step 3 (`SqlStreaming`)!
      2. **Bulk `InMemory` (`total_code_bytes <= 1_500_000`):** When `total_code_bytes <= 1_500_000` (e.g. `3k×128D` 384 KB, `10k×128D` 1.28 MB) and `total_code_bytes + setup_stmt_overhead <= code_surplus`: sequentially scan all code slabs via bounded `blob_projection` (`typeof(payload)='blob'`), verify exact expected byte length of every slab, copy raw packed codes into one pre-reserved `Vec<u8>` (0 µs slab hashing!), debit `quant_retained = lut_bytes + top_r_bytes + total_code_bytes`, `code_bulk_loads += 1`.
      3. **Uncached O(1)-RAM Streaming (`CodeStore::BlobStreaming` -> `CodeStore::SqlStreaming`):** Else if `SLAB_MAX_BYTES + SLAB_READER_OVERHEAD <= code_surplus`: try `open_blob_ro` (unless `force_blob_open_fail` is armed) -> `CodeStore::BlobStreaming { handle, scratch }` (`code_slab_blob_reads`), else prepare bounded SQL `SELECT <blob_projection(payload, 3840, false)> FROM generation_codes WHERE slab_key=?1` -> `CodeStore::SqlStreaming { stmt, scratch }` (`code_slab_sql_reads`). Debit **`quant_retained = lut_bytes + top_r_bytes + SLAB_MAX_BYTES + SLAB_READER_OVERHEAD`** (covering BOTH the scratch slab and the live reader handle/VM!). Every read slab checks exact expected byte length immediately (`SQLITE_CORRUPT` on mismatch).
      4. **Fallback:** Else drop `QuantScorer` and run unquantized FP32 traversal via retained Slot-1 `RerankPoint(..., require_current = false)`.
    - **Trailing-slab tamper check (ALL quantized headers, including `effective_kind == 0`, both InMemory and Streaming):** Run one B-tree seek `SELECT 1 FROM generation_codes WHERE slab_key BETWEEN ?after_last AND ?gen_max LIMIT 1` (for `effective_kind == 0`, `after_last = pack_gen_key(gen, 1)`; for `effective_kind != 0`, `after_last = pack_gen_key(gen, 1 + param_chunks + code_slabs)`); any row fails closed with `SQLITE_CORRUPT`.
    - Pass `max_vector_bytes = post_reader_core - quant_retained` (`>= core_floor`) to `GraphConfig`.

##### 3. `diskann_core` traversal boundary (fixes scalar, root, `SearchFilter::In`, and `local_id` return)
- Add two default methods to `GraphStore` (`diskann_core.rs:56-108`):
  - `fn score_vectors_batch(&mut self, _ids: &[u64], _need_rowid: bool, _action: &mut dyn FnMut(usize, u64, Option<u64>, f32) -> StoreResult<()>) -> StoreResult<bool> { Ok(false) }`
  - `fn start_point_distance(&mut self, _id: u64) -> StoreResult<Option<f32>> { Ok(None) }`
- In `Accessor::expand_neighbors` (`diskann_core.rs:927-1011`):
  - Route **both** the `max_width <= 1` scalar branch (`927-941`) AND the batch branch (`988-1010`) through `store.score_vectors_batch(...)` first (passing `&[neighbor]` when `max_width <= 1`), staging finite distances directly so FP32 and quantized scores can **never** mix near `max_visits` boundaries!
  - In `start_point_distances` (`1073-1117`), try `store.start_point_distance(id)?` first, charging the exact same second fetch visit (`self.context.visit()?`) that `self.distance(id)` charges when it returns `Some(dist)`.
- Add `pub(crate) fn search_candidates(store: &mut dyn GraphStore, config: &GraphConfig, query: &[f32], k: usize, search_l: Option<usize>, filter: Option<&HashSet<u64>>) -> StoreResult<Vec<Neighbor<u64>>>` in `diskann_core.rs`:
  - Shares the exact `InlineFilterSearch` traversal loop with `search()`, but returns up to `l` accepted `Neighbor<u64>` (`local_id`s) directly **without** calling `store.rowid()` in a final top-`k` loop. (Existing `search()` stays intact for `quantization=none` and all existing `diskann_core` unit tests!)
- Inside `PublishedGraph` when quantized traversal is active:
  - **Root distance caching:** Compute `root_distance` once at setup from the frozen root's inline FP32 vector (scored through the same `QuantScorer` so units match!). Whenever `start_point_distance(root)` OR `score_vectors_batch` sees `id == total_count` (including edges back to the frozen root after `DistanceCache` wraps), return `(decision_hint = None, dist = root_distance)` without touching `CodeStore` or inserting `root` into the live top-`R` collector.
  - **`SearchFilter::None` vs `SearchFilter::In(set)`:**
    - When `filter` is `None`: liveness is `id < total_count && !retired.contains_native(id as u32)` (0 SQL reads); `score_vectors_batch` passes `Some(id)` as the acceptance marker (`Accessor::classify` checks `rowid.is_some()` when `self.filter.is_none()`, never comparing against a filter set), AND `PublishedGraph::rowid(id)` during quantized `Output::post_process` returns `Ok(if live { Some(id) } else { None })` in RAM (0 SQL reads, charging 1 owner visit per decision call).
    - When `filter` is `SearchFilter::In(set)`: `score_vectors_batch` and `rowid(id)` resolve real `public_rowid` via `NodeIdentity` so `filter.contains(&public_rowid)` is 100% exact.
  - **Top-`R` collector + exact FP32 rerank (v4 O(1) early-reject & right-sized `R`):**
    - Right-sized `R` per quantizer (capped at `eligible`): **SQ8:** `R = (2 * count).max(20).min(eligible)`; **SQ4:** `R = (3 * count).max(24).min(eligible)`; **PQ:** `R = (4 * count).max(l).min(eligible)`. (Cuts `RerankPoint` SQL executions at L=100 from 100 -> 20 for SQ8 and 100 -> 30 for SQ4 while preserving full recall!)
    - **O(1) worst-bound early reject in `insert_top_r`:** BEFORE scanning `top_r` for duplicates, check `if top_r.len() == r_cap && distance.total_cmp(&top_r[r_cap - 1].0).then(local.cmp(&top_r[r_cap - 1].1)) != Ordering::Less { return; }`! (Eliminates ~95% of linear scans and memmoves; mathematically identical because any existing entry for `local` already has score `<= top_r[r_cap - 1] <= distance`.)
    - Every surviving candidate is deduplicated by `local_id` and kept strictly ordered by `(approx_dist.total_cmp, local_id.cmp)`, so `InMemory`, `BlobStreaming`, and `SqlStreaming` produce **identical** `top_r` candidate sets.
    - After `diskann_core::search_candidates` finishes: merge returned `Neighbor<u64>` `(dist, local_id)` pairs into `top_r` using the same strict `(dist.total_cmp, local_id.cmp)` dedup order (capped at `R`), **explicitly close `BlobHandle` and drop bulk code buffer**, then run exact FP32 rerank via retained `RerankPoint` over those `<= R` `local_id`s (charging 1 owner visit per rerank read; validating `state == 0`, `e.entry_id == n.entry_id`, `e.public_rowid == n.public_rowid`, **`c.entry_id == n.entry_id`**, `created_revision <= source_revision`, `retired_revision` vs `retired` set agreement, and computing exact Highway FP32 distance via zero-copy `with_column_blob`).
    - Sort reranked live `(fp32_distance, public_rowid, entry_id)` tuples by `(fp32_distance.total_cmp, public_rowid.cmp)`, truncate to `count`, fall back to `graph.exact` if `< count`, and run accepted-row `ExactPoint` validation/projection `if project_vector` (verifying projected `entry_id == scored_entry_id`).
  - **Pinned C3 owner-visit formulas:**
    - `quantization=none`: unchanged `expansions + 2*scored + decision + 2*k` (where `scored` counts cache-miss scoring reads in `with_vectors_batch`, identical to Format 5).
    - `quantization != none`: `expansions + 2*scored + decision + rerank_reads + (if project_vector { k } else { 0 })` (where `scored` counts actual `score_vectors_batch` / `start_point_distance` misses, `decision <= l` in RAM when unfiltered, `rerank_reads <= R`, and every visit is checked against `max_visits` so tight `max_visits` fixtures fail closed with `SQLITE_TOOBIG`; note `DistanceCache` remains populated identically in `Accessor::expand_neighbors` so cache-hit behavior is unchanged).

#### D11. Carried-forward Phase-1 runtime wins (`T1` + `T3a`)
- **Reprepare-gated `MEMUSED` sampling:** Add `reprepares: [i32; READER_SHAPES]` (init `i32::MIN`) to `Readers`, `should_remeasure(last, current)`, testable `apply_read_sample` closure, and `measure_statement` counting every query-side `memory_used()` call (`vectorlite_test_memused_samples()`). Sample once at admission and re-measure only when `statement.reprepares()` changes; if re-measure returns `None`, finalize and demote to scalar.
- **10-table `MutationGuard` stamp reuse + query `reset_reader`:** `MutationGuard` owns its prepared **10-table** `sqlite_schema` stamp statement (no `Copy`/`Clone`), binds all 10 `shadow_bases()` once in `capture()` (recording `total_changes()` before stepping), and in `verify()` calls `reset()`, steps, drains, calls `finish()`, then reads `total_changes()`. `abort(mut self)` calls `finish()` without masking primary errors. Drop `clear_bindings()` ONLY from query `reset_reader` (all retained query shapes bind every parameter unconditionally; write-loop `LoopStatement::begin` and `resume_writer` keep `clear_bindings()`!).
## 7. Task breakdown

Ten tasks, executed serially (T0–T7 were executed under v3 and are kept below as the historical record; **T7b** consolidates all v4/v5 optimization deltas cleanly before **T8**). **Compile-at-every-boundary rule:** every task T1–T8 compiles cleanly and passes its stated verification command within its own file list. **Build rule:** every `ctest` or `pytest` invocation MUST be preceded in the same command by `cmake --build build/dev -j8` (Debug) or `cmake --build build/release -j8` (Release), because `pytest` loads `bindings/python/vectorlite_py/vectorlite.dylib` deployed by CMake. Use `.venv/bin/python` (bare `python` is absent on this host).

### T0 — Freeze Format-5 baseline artifact and benchmark harness
- **Dependencies:** none.
- **Files:** none tracked (creates ignored artifacts under `build/benchmarks/phase2-format6-20261129/`).
- **Outcome:** Immutable Format-5 baseline `.dylib`, verified copied harness scripts, and baseline p50/recall recorded before any source edit.
- **Steps:**
  1. Build Release baseline: `cmake --preset release && cmake --build build/release -j8`.
  2. `mkdir -p build/benchmarks/phase2-format6-20261129/{artifacts,harness/t8-perf,t5}` and copy `build/release/vectorlite/vectorlite.dylib` to `build/benchmarks/phase2-format6-20261129/artifacts/baseline-f5.dylib`; record SHA-256 as `BASELINE_SHA`.
  3. Copy frozen harness scripts from their verified locations (do NOT edit timing logic; note no `knn-format5-20261123/t5/` exists):
     - `cp build/benchmarks/diskann-query-latency-20261116/harness/t8-perf/run_perf.py build/benchmarks/phase2-format6-20261129/harness/t8-perf/run_perf.py`
     - `cp build/benchmarks/diskann-query-latency-20261116/t5/merge_interleaved.py build/benchmarks/phase2-format6-20261129/t5/merge_interleaved.py`
  4. Run a 1-run baseline sanity check with all required flags:
     ```text
     .venv/bin/python build/benchmarks/phase2-format6-20261129/harness/t8-perf/run_perf.py \
       --repo-root . \
       --artifact build/benchmarks/phase2-format6-20261129/artifacts/baseline-f5.dylib \
       --expected-sha256 <BASELINE_SHA> \
       --output-dir build/benchmarks/phase2-format6-20261129/sanity-baseline \
       --runs 1 --only 3000x128-wal-full --only 10000x128-wal-full --only 10000x768-wal-full --include-optional
     ```
  5. Record `BASELINE_SHA`, harness SHA-256s, C SQLite `3.51.2`, `.venv` SQLite `3.50.4`, and sanity p50/recall in `build/benchmarks/phase2-format6-20261129/BASELINE.md`.
- **Verification:** `git status --porcelain` shows no new tracked edits; `BASELINE.md` and `baseline-f5.dylib` exist.
- **Acceptance:** Immutable Format-5 baseline frozen and verified.

### T1 — Format-6 options, optional `BlobHandle` FFI/RAII (2C), and 10-table schema (2A/2B)
- **Dependencies:** T0.
- **Files:** `Cargo.toml`, `Cargo.lock` (direct edge only, 0 new crates), `vectorlite/src/index_options.rs`, `vectorlite/src/diskann_target.rs`, `vectorlite/src/ffi.rs`, `vectorlite/src/sqlite.rs`, `vectorlite/vectorlite-sqlite-sys/tests/abi_check.c`, `vectorlite/vectorlite-sqlite-sys/tests/abi.rs`, `vectorlite/src/virtual_table.rs`, `vectorlite/src/diskann_store.rs`, `vectorlite/src/diskann_control.rs`, `vectorlite/src/diskann_deferred/schema.rs`, `vectorlite/src/diskann_deferred/codec.rs`, `vectorlite/src/diskann_deferred/query.rs` (`test_storage_names` literal at line 3934 only).
- **Anchors:** `Cargo.toml:26-29`; `index_options.rs:44-136`; `diskann_target.rs:554-595`; `ffi.rs:70-116, 447-535, 930-1160`; `sqlite.rs:18-138`; `virtual_table.rs:1509-1526`; `diskann_store.rs:17, 41-86, 479-545, 678-702, 875-925, 1265-1333`; `diskann_control.rs:255`; `schema.rs:13-79, 181-287`; `codec.rs:89-235, 374-410`; `query.rs:3933-3947`.
- **Steps:**
  1. Add `diskann-quantization = { version = "=0.60.0", default-features = false }` to `Cargo.toml`; verify `Cargo.lock` adds zero new `[[package]]` entries.
  2. Add `QuantizationMode { Auto, None, Sq8, Pq }` (default `Auto`) to `DiskAnnOptions` in `index_options.rs`; parse `quantization=auto|none|sq8|pq`; include `"quantization"` in `codec::descriptor`. Enforce `Sq8` dimension bound (`dim <= 3832` L2, `dim <= 3828` Cosine) in `DiskAnnTable::open` (`diskann_store.rs:520`) and `diskann_target::parse_declaration`.
  3. In `ffi.rs`: discover `blob_open`, `blob_reopen`, `blob_read`, `blob_bytes`, `blob_close` as **one optional capability** (`has_incrblob() -> bool`, NOT in global `require!`); add unsafe FFI wrappers + Debug `BLOB_OPENS` (incremented only on `SQLITE_OK` + non-null handle) / `BLOB_CLOSES` counters, reset in `vectorlite_test_reset_counters()`, exported as `vectorlite_test_blob_opens`/`vectorlite_test_blob_closes`; add unit test verifying a `SQLITE_OMIT_INCRBLOB` (null `blob_*`) host initializes with `has_incrblob() == false`; add `offsetof(sqlite3_api_routines, blob_*)` checks in `abi_check.c` and `abi.rs`.
  4. In `sqlite.rs`: implement connection-local read-only `BlobHandle<'db>` with `Connection::open_blob_ro`, `reopen` (setting `invalidated = true` on error), `bytes`, `read` (empty-slice guard + `invalidated` check), `close`, and defensive `Drop`.
  5. Bump `FORMAT_VERSION` `5 -> 6` (`diskann_store.rs:17`, `schema.rs:15,72`) and replace hardcoded `"format": 5` at `diskann_control.rs:255` with `FORMAT_VERSION`.
  6. Update `schema.rs` `LAYOUTS` (10 entries per D1–D4), add `generation_codes` to `StorageNames` (and `test_storage_names` at `query.rs:3934`), register `"diskann_generation_codes"` in `virtual_table.rs::x_shadow_name`, **exclude `"diskann_generation_codes"` from `canonical_workspace_floor`** (`diskann_store.rs:500`), set `adjacency_bytes = checked_product(physical_degree, 4, "adjacency")`, update `read_graph_node` (`WHERE node_key=?1`, `decode_u32_ids`), and update `retire` (`diskann_store.rs:1283,1321`) to capture `native_local_id` and insert 3 columns into `generation_retired`.
  7. In `codec.rs`: add `MAX_GENERATION_ID`, `pack_gen_key`, `gen_key_bounds`, `encode_u32_ids`, `decode_u32_ids`; keep legacy `encode_ids`/`decode_slots*` compiling (with `#[allow(dead_code)]` if needed) until T3/T5 remove their callers. Update unit tests in `schema.rs`, `codec.rs`, `index_options.rs`, `ffi.rs`, `diskann_store.rs`.
- **Verification:** `cargo test --locked -p vectorlite-sqlite-sys --features abi-check` AND `cargo test --locked --lib` (full library unit suite compiles and runs cleanly; note Cargo accepts at most one test-name filter per invocation, so run the full `--lib` suite or separate single-filter commands).
- **Acceptance:** `abi-check` passes; `SQLITE_OMIT_INCRBLOB` test passes; `canonical_workspace_floor` for `"v"` remains `26,824`; 10-table Format-6 schema unit tests pass.

### T2 — Owned-RAM BFS node relabeling & SQ8/PQ quantization builder (2A + 2B build)
- **Dependencies:** T1.
- **Files:** new `vectorlite/src/diskann_quant.rs`, `vectorlite/src/lib.rs`, `vectorlite/src/diskann_build.rs`, `vectorlite/src/diskann_build/tests.rs`, `vectorlite/src/diskann_worker.rs`, `vectorlite/src/diskann_worker/tests.rs`, `vectorlite/src/diskann_deferred/jobs.rs` (`build_config` at line 148 only).
- **Anchors:** `diskann_build.rs:152-227, 277-355, 459-475, 500-620, 704-950`; `diskann_build/tests.rs:10, 282`; `diskann_worker.rs:590-615, 672-708, 840-940, 1100, 1149-1205, 1326-1345`; `diskann_worker/tests.rs:44`; `jobs.rs:147-160`.
- **Steps:**
  1. Create `vectorlite/src/diskann_quant.rs` (`#![forbid(unsafe_code)]`) implementing D3, D5, D6, D7:
     - `SLAB_MAX_BYTES = 3840`, `SLAB_TAG_BYTES = 8`, `SLAB_DATA_MAX = 3832`, `vlq6_hash64`, exact 64-byte `CodeHeader` (`encode`/`decode` with `header_hash64` check), `EffectiveQuantizer { None=0, Sq8=1, Pq=2 }`, single shared `resolve_quantizer_plan(mode, dim, metric, population) -> Result<QuantizerPlan>`, and `QuantizedArtifact`.
     - `train_and_encode(...)`: SQ8 (with zero-variance guard `scale = 1.0` AND extreme-norm overflow fallback to 1-row `effective_kind = 0` header), PQ (`M = dim.div_ceil(4).min(SLAB_DATA_MAX).min(dim)`, `K = 256` or `population.clamp(1, 256)`, `PQ_TRAIN_SAMPLE_LIMIT = 4_096`, `Parallelism::Sequential`, `AtomicCancelation`, overflow fallback to 1-row `effective_kind = 0` header, `TransposedTable::compress_batch`, per-slab 8-byte `vlq6_hash64` tag).
     - Query decoders/scorers: `Sq8Scorer` (L2 via `diskann_vector::distance::SquaredL2`; Cosine via `CompensatedIP` `distances::Result<f32>` with `1.0 + neg_dot`), `PqScorer` (`TransposedTable::process_into::<diskann_quantization::distances::{SquaredL2, InnerProduct}>`, immediate drop of `TransposedTable` & `param_bytes`, `code < K` bounds check before LUT lookup).
  2. In `diskann_build.rs`: add `quantization: QuantizationMode` to `BuildConfig` (update `BuildConfig::digest` domain tag to `v2`, enforce `Sq8` dim cap in `native_config`, update `jobs.rs:148`, `diskann_build/tests.rs:10`, `diskann_worker/tests.rs:44`); add `Cancellation::as_atomic(&self) -> &AtomicBool`; implement BFS relabeling from `medoid_ordinal` (D8); store `source_ordinals` + `quantized: Option<QuantizedArtifact>` on `OwnedTopology`; account BFS + quantizer retained upper bound **once** in `admit_capacity` (`retained_upper_bytes`) and workspace scratch in `native_workspace_bytes`; include both in `validate()` and `calculate_topology_digest()`.
  3. In `diskann_worker.rs` & `diskann_worker/tests.rs`: extend `CandidateManifest` (`code_row_count: u32`, `effective_quantizer: u8`); add `Format6ChunkNode { local_id: u32, source_ordinal: Option<u32>, entry: Option<SnapshotNode>, offset_start: u64, offset_end: u64, neighbors: Vec<u32> }`, `Format6CandidateChunk`, `CodeChunk`, `copy_node_chunk` (looking up `entry = source_ordinal.and_then(|src| candidate.meta.node(src))`!), and `copy_code_chunk` (bounded by `max_records` and `max_bytes`; returns an explicit `WorkerError::BudgetExceeded` if `max_bytes` is smaller than the next slab row so a byte-limited step never silently stalls with 0 rows!). Migrate `diskann_worker/tests.rs:466-541` to exercise `copy_node_chunk`, `copy_code_chunk`, `empty_candidate_is_explicit_and_chunkable` (`node_count == 0, code_row_count == 0`), and byte-limited non-advancing error. Keep legacy `ChunkNode`/`copy_chunk` compiling (marked `#[allow(dead_code)]`) solely for `import.rs` until T3 removes it. Do NOT double-count `quantized` in `candidate_retained_bytes` (already inside `retained_upper_bytes`).
- **Verification:** `cargo test --locked --lib` (unit tests for exact `vlq6_hash64` vectors, 64-byte `CodeHeader` round-trip/tamper, BFS bijection, SQ8 L2/Cosine sign parity vs `ops::ip_dist_f32` including zero vector, zero-variance, tiny-positive-scale `(1, 0)` vs `(1, 1e-37)` kind-0 fallback, and extreme-norm `6e18` kind-0 fallback, PQ L2/Cosine ADC correlation & `K < 256` out-of-range code rejection, cancellation, and `retained_bytes <= retained_upper_bytes`).
- **Acceptance:** Full crate compiles cleanly; all build/worker/quantization unit tests pass; zero Rayon execution.

### T3 — Staged bounded import, validation, publication, and GC cleanup for Format 6
- **Dependencies:** T2.
- **Files:** `vectorlite/src/diskann_deferred/jobs.rs`, `vectorlite/src/diskann_deferred/import.rs`, `vectorlite/src/diskann_deferred/lifecycle.rs`, `vectorlite/src/diskann_control.rs`, `vectorlite/src/diskann_store.rs`, `vectorlite/src/diskann_worker.rs` (remove superseded legacy `ChunkNode`/`copy_chunk` after T2 migrated `diskann_worker/tests.rs`), `vectorlite/src/diskann_deferred/codec.rs` (remove superseded `encode_ids` once unused).
- **Anchors:** `jobs.rs:189-215`; `import.rs:23-96, 132-517`; `lifecycle.rs:64-236, 285-315`; `diskann_control.rs:268-285, 415-425, 500-535`; `diskann_store.rs:1008-1025`.
- **Steps:**
  1. In `jobs.rs`: reject `m.next_generation_id > MAX_GENERATION_ID` in `prepare()`.
  2. In `diskann_store.rs:1017-1020` (`job_row`): compute `max_units = (if j.expected_count == 0 { 0 } else { j.expected_count + 1 }) + resolve_quantizer_plan(...)?.max_code_row_count` and validate `j.import_cursor <= max_units && j.validation_cursor <= max_units`.
  3. In `import.rs` & `diskann_control.rs`:
     - Define `total_units = u64::from(manifest.node_count) + u64::from(manifest.code_row_count)` (always checked `u64` addition).
     - Update `CandidateInput::copy` with explicit zero-unit & range routing: (a) if `cursor == total_units` (including empty generation `node_count == 0 && code_row_count == 0`), return an empty `CandidatePayload::Empty` without calling `copy_code_chunk` so `import_step`/`validate_step` complete the 0-node transition cleanly; (b) if `cursor < node_count`, fetch `copy_node_chunk`; (c) else (`node_count <= cursor < total_units`), fetch `copy_code_chunk` for `start_slab = (cursor - node_count) as u32`, mapping `WorkerError::BudgetExceeded` to `SQLITE_TOOBIG` (`too_big("candidate code chunk budget below one slab")`).
     - Update `import_step`: for node rows, call `map_node` using `node.source_ordinal`, encode 4B `u32` neighbors via `encode_u32_ids`, insert into `graph_nodes` with `node_key = pack_gen_key(generation_id, node.local_id)`, and insert `(generation_id, entry_id, node.local_id)` into `generation_retired` when retired. For code rows, insert `(pack_gen_key(generation_id, slab_id), generation_id, slab_id, payload)` into `diskann_generation_codes`.
     - Update `validate_step`: verify every `graph_nodes` row (by `node_key`, 4B `neighbors`, identity, root `vector`) and every `generation_codes` row (by `slab_key`, exact byte equality against candidate). At `next == total_units`, run **indexed** extra-row checks:
       - `graph_nodes`: `WHERE node_key BETWEEN ?after_nodes AND ?gen_max LIMIT 1` (`after_nodes = pack_gen_key(gen, manifest.node_count)`)
       - `generation_codes`: `WHERE slab_key BETWEEN ?after_codes AND ?gen_max LIMIT 1` (`after_codes = pack_gen_key(gen, manifest.code_row_count)`)
       - `snapshot_map`: `WHERE job_id=?1 AND ordinal>=?2 LIMIT 1` (`expected_count`).
     - Update `ActionKind::Publish(BuildBinding, [u8; 32], u64)` (`diskann_control.rs:421,504-506`) to pass trusted `total_units` from `CandidateManifest` into `import::publish`, which validates `import_cursor == total_units && validation_cursor == total_units` AND verifies `total_units <= max_units` (and exposes `code_row_count`, `effective_quantizer`, `total_units` in `manifest_json`).
     - Update `candidate_record_bytes` for 4B adjacency slots and `SLAB_MAX_BYTES` code slabs.
  4. In `lifecycle.rs`:
     - Add `code_rows: u64` to `CleanupResult`.
     - Use portable SQLite-floor bounded deletes (`DELETE FROM <tbl> WHERE <pk> IN (SELECT <pk> FROM <tbl> WHERE <pk> BETWEEN ?1 AND ?2 ORDER BY <pk> LIMIT ?3)`) for both `graph_nodes` (`node_key`) and `generation_codes` (`slab_key`) under `remaining`.
     - Update `generations` delete guard (`lifecycle.rs:161`) to use **indexed packed range** `NOT EXISTS(SELECT 1 FROM graph_nodes WHERE node_key BETWEEN ?3 AND ?4 LIMIT 1)` AND `NOT EXISTS(SELECT 1 FROM generation_codes WHERE slab_key BETWEEN ?3 AND ?4 LIMIT 1)` (zero full-table scans!).
     - Update `cleanup_record_bytes` and its unit test (`lifecycle.rs:286`) for 4B neighbor slots + `SLAB_MAX_BYTES`.
- **Verification:** `cargo test --locked --lib` (full library suite compiles and runs cleanly after removing legacy `copy_chunk`/`encode_ids`).
- **Acceptance:** Full workspace compiles cleanly; bounded import/validate/publish/GC unit tests pass with portable SQLite SQL and indexed range seeks.

### T4 — `diskann_core::search_candidates` + carried-forward Phase-1 wins (`MEMUSED` sampling & 10-table `MutationGuard`)
- **Dependencies:** T3.
- **Files:** `vectorlite/src/diskann_core.rs`, `vectorlite/src/diskann_deferred/query.rs`.
- **Anchors:** `diskann_core.rs:56-108, 866-1182, 1476-1607`; `query.rs:59-428, 786-922, 1288-1292, 1987-2002, 2504-2645, 2874, 3018-3021`.
- **Steps:**
  1. In `diskann_core.rs`: add `score_vectors_batch` and `start_point_distance` default methods on `GraphStore`; route **both** `max_width <= 1` (`927-941`) and batch (`988-1010`) branches of `Accessor::expand_neighbors` through `score_vectors_batch`; route `start_point_distances` (`1073-1117`) through `start_point_distance` charging the matching fetch visit; add `pub(crate) fn search_candidates(...) -> StoreResult<Vec<Neighbor<u64>>>` returning accepted `local_id`s up to `l` without resolving `public_rowid` in a final top-`k` loop.
  2. In `query.rs` (Phase-1 T1 carried forward): add `reprepares: [i32; READER_SHAPES]` (`i32::MIN`), `should_remeasure`, `apply_read_sample`, and `measure_statement` incrementing Debug `MEMUSED_SAMPLES` at all query-side `memory_used()` sites (`admit_readers`, `load_retired`, `note_read`), exported as `vectorlite_test_memused_samples()`. Reset `reprepares[index] = i32::MIN` in `finalize`, `demote_all`, `finish_all`.
  3. In `query.rs` (Phase-1 T3a carried forward): `MutationGuard` owns its prepared **10-table** `sqlite_schema` stamp statement (no `Copy`/`Clone`), binds all 10 `shadow_bases()` once in `capture()` (recording `total_changes()` first), and in `verify()` calls `reset()`, steps, drains, calls `finish()`, then reads `total_changes()`. `abort(mut self)` calls `finish()` without masking primary errors. Drop `clear_bindings()` ONLY from query `reset_reader`.
- **Verification:** `cargo test --locked --lib` (new unit tests for `apply_read_sample` closure cases, `search_candidates` including `max_width <= 1` scalar hook, and 10-table `MutationGuard`).
- **Acceptance:** Full crate compiles cleanly; zero `MEMUSED` re-calls on unreprepared statements; `diskann_core` and `query` unit tests pass.

### T5 — Format-6 query engine: 4B-ID graph, code slab readers (bulk + optional `BlobHandle` + SQL), quantized traversal & exact FP32 rerank
- **Dependencies:** T4.
- **Files:** `vectorlite/src/diskann_deferred/query.rs`, `vectorlite/src/diskann_deferred/codec.rs` (remove superseded `decode_slots*` once unused).
- **Anchors:** `query.rs:572-760, 1050-1299, 1347-1497, 1580-1891, 1926-2050, 2200-2385, 2496-2560, 2647-3024`.
- **Steps:**
  1. **Compact 4B-ID graph readers & `exact_sql` fix:** Update `node_identity_sql`, `root_score_sql`, `node_expand_sql`, `fallback_sql`, and new `rerank_point_sql` (with `LEFT JOIN current c ON c.public_rowid=n.public_rowid`, replacing `node_score_sql` in `ReaderShape::RerankPoint`) to bind `WHERE node_key=?1` and decode 4B neighbors via `decode_u32_ids`. Update unfiltered `exact_sql` to `WHERE n.node_key BETWEEN ?1 AND ?2 AND n.state=0 ORDER BY n.node_key` bound to full `gen_key_bounds(generation_id)` (zero temp B-tree, preserves forged-row detection at `local_id >= total_count`). Remove `SlotPairs` and its Debug hooks. Keep `Budget::admit` and `MAX_READER_BYTES = 256 KiB` unchanged.
  2. **Authenticated `load_retired`:** Join `generation_retired r LEFT JOIN graph_nodes n ON n.generation_id=r.generation_id AND n.entry_id=r.entry_id` when `retired_count > 0`, validating `n.native_local_id == r.native_local_id && n.state == 0` (keeping `"retirement"`/`"bookkeeping"` in the corruption message), storing sorted `entry_ids: Vec<u64>` and sorted deduplicated `native_ids: Vec<u32>` (`12 B/row`).
  3. **Post-reader quantizer slice & `CodeStore` (D10 §2):** When `quantization != None && !graph.fallback && total_count > 0`, read `slab_id = 0` via bounded `blob_projection`, decode & verify `CodeHeader` (`header_hash64`, `dim`, `metric`, `population`). Always run the 1-seek trailing-slab check (`after_last = pack_gen_key(gen, 1)` for `effective_kind == 0`, validating all zero fields before returning to unquantized FP32; `after_last = pack_gen_key(gen, 1 + param_chunks + code_slabs)` otherwise). Check exact `setup_peak <= quant_surplus` (with `round_up_16(K)` PQ padding and `setup_stmt_overhead`, falling back to unquantized FP32 if too tight), load `param_chunks`, verify `params_hash64`, build `QuantScorer`, drop `param_bytes` + `decoded_pivots` + `TransposedTable`, and admit `CodeStore::InMemory` (`in_mem_bytes = total_code_bytes + code_slabs * 9`, lazy per-slab `vlq6_hash64` + `codes_hash64`) -> `CodeStore::BlobStreaming` (invalidating/closing handle on any `reopen` error, preserving `SQLITE_INTERRUPT`/I/O/OOM/lock verbatim, running bounded SQL probe on `SQLITE_ABORT`/`SQLITE_ERROR` to confirm `SQLITE_CORRUPT`) -> `CodeStore::SqlStreaming` (bounded `blob_projection`) -> unquantized FP32 fallback.
  4. **Quantized traversal + exact FP32 top-`R` rerank (D10 §3):** Cache `root_distance` for `id == total_count`; implement `score_vectors_batch` & `start_point_distance` (handling `SearchFilter::None` via RAM `retired.contains_native` and `SearchFilter::In` via `NodeIdentity`, batch-sorting streaming reads by `slab_id`, delivering in caller `ids` order, collecting deterministic `(approx_dist.total_cmp, local_id.cmp)` top-`R`); invoke `diskann_core::search_candidates`; merge returned `local_id`s into `top_r` (strict `(dist.total_cmp, local_id.cmp)` order, capped at `R`); explicitly close `BlobHandle` and drop bulk codes; exact-FP32 rerank via retained `RerankPoint` validating `state == 0`, `e.entry_id == n.entry_id`, `e.public_rowid == n.public_rowid`, **`c.entry_id == n.entry_id`**, interval bounds, and `retired` agreement (zero-copy `with_column_blob`); sort by `(fp32_distance.total_cmp, public_rowid.cmp)`, truncate to `count`, fall back to `graph.exact` if `< count`, and run `ExactPoint` `if project_vector` verifying `projected_entry_id == scored_entry_id`.
  5. **Debug instrumentation:** export `vectorlite_test_code_bulk_loads`, `vectorlite_test_code_slab_blob_reads`, `vectorlite_test_code_slab_sql_reads`, `vectorlite_test_rerank_reads`, and one-shot `vectorlite_test_force_blob_open_fail` (Debug-only).
- **Verification:** `cargo test --locked --workspace` AND `cargo clippy --locked --workspace --all-targets -- -D warnings -D clippy::undocumented_unsafe_blocks -D clippy::missing_safety_doc`.
- **Acceptance:** Entire Rust workspace compiles and passes unit tests + strict Clippy with zero warnings; `EXPLAIN QUERY PLAN` unit tests confirm zero temp B-tree on unfiltered exact and zero full-table scan on GC `NOT EXISTS`.

### T6 — Reconcile native C gate (`diskann_query_counts.c`) and Python test suites
- **Dependencies:** T5.
- **Files:** `vectorlite/tests/diskann_query_counts.c`, `vectorlite/tests/diskann_batch_native.c` (verify unchanged `27000` budget still passes), `vectorlite/tests/test_diskann.py`, `vectorlite/tests/test_diskann_deferred_storage.py`, `vectorlite/tests/test_diskann_deferred_jobs.py`, `vectorlite/tests/test_diskann_deferred_query.py`, `vectorlite/tests/test_diskann_deferred_frontend.py`, `vectorlite/tests/test_diskann_deferred_worker_example.py`.
- **Steps:**
  1. **Reconcile Format-5 assertions cleanly:** update `format_version == 5 -> 6`, 9 shadow tables -> 10 (`_diskann_generation_codes`), `graph_nodes` columns & 4B `u32` neighbors, 3-column `generation_retired`, and `import_cursor`/`validation_cursor == total_units`.
  2. **Explicit synthetic-fixture strategy for `test_diskann_deferred_query.py` (`inject_csr`):**
     - Update `inject_csr` to write Format-6 `node_key`, 4B `u32` neighbors, and 3-column `generation_retired`.
     - Pass `quantization=none` on legacy synthetic-CSR fixtures (preserving 100% of existing Format-5 D10 scored-bridge, fallback, tight-budget `711_832`, and corruption tests without rewriting their semantics!).
     - Add a compact Python helper `synthesize_sq8_codes(db, prefix, generation, vectors, metric)` implementing the exact 64-byte `CodeHeader` + `vlq6_hash64` + param/slab layout (verified against real Rust-built DBs) to drive deterministic Format-6 quantized tamper tests.
     - Update Format-5 trace/message pins in `test_diskann_deferred_query.py`: `_NODE_READER_MARKER` (`:1290`, `"node_key=?1"`), `test_balanced_retired_substitution_is_the_enumerated_undetected_limitation` (`:2334`, now fails closed at `load_retired`), and `test_root_preserving_generated_column_substitution_serves_altered_values` (`:2436`, `"public_rowid"` fails closed at `RerankPoint` before projection).
     - Replace retired `pair_cache` symbol assertions (`test_diskann_deferred_query.py:1905,1940` and `diskann_query_counts.c:338-379`) with Format-6 quantized/bulk/streaming/rerank assertions.
  3. **Add new Format-6 coverage:** Format-5 connect rejection (`SQLITE_CORRUPT`); `quantization=auto|none|sq8|pq` parsing & descriptor mismatch; `generation_codes` tampering (missing header, missing mid-stream slab under `BlobStreaming` -> `SQLITE_CORRUPT`, single-byte code flip & altered-byte `TEXT` under `InMemory`/`BlobStreaming`/`SqlStreaming` -> `SQLITE_CORRUPT`, same-byte `CAST(payload AS TEXT)` under `InMemory` & `SqlStreaming` -> `SQLITE_CORRUPT`, bad magic/version/NaN params, trailing orphan slab on both active and `effective_kind == 0` headers -> `SQLITE_CORRUPT`); `BlobStreaming` `reopen` `SQLITE_INTERRUPT` preservation via `set_progress_handler` (NOT misclassified as `SQLITE_CORRUPT`); runner-up `current`-deleted inside top-`R` (`k=1`) -> `SQLITE_CORRUPT`; forged `state=0` row at `local_id = N + 1` on unfiltered exact scan -> `SQLITE_CORRUPT`; swapped `generation_retired.native_local_id` -> `SQLITE_CORRUPT`; exact 0-ULP FP32 distance & recall parity across L2/Cosine (including zero vectors, identical-vector SQ8, tiny-positive-scale Cosine `(1, 0)` vs `(1, 1e-37)` kind-0 fallback, extreme-norm `6e18` kind-0 fallback, reduced-`K` PQ `3833D` `M=959, K=2` just-below/at-admission budget test, churned + `IN`-filtered queries); `InMemory` == `BlobStreaming` == `SqlStreaming` exact result equality; 10th shadow table `MutationGuard` (`SQLITE_BUSY`) and GC reclamation; `EXPLAIN QUERY PLAN` assertions (no temp B-tree on exact scan, no full slab scan on GC).
  4. **Update `diskann_query_counts.c`:** enforce all C3 invariants (`1 <= memused_samples <= 16`, `prepares == finalizes`, `blob_opens == blob_closes`, `rerank_reads <= R`, bulk vs `BlobStreaming` vs `force_blob_open_fail` `SqlStreaming`, `quantization=none`, forced-error leak check, `71000` and `8623280` budget fixtures).
- **Verification:**
  - `cmake --build build/dev -j8 && ctest --test-dir build/dev --output-on-failure`
  - `cmake --build build/release -j8 && ctest --test-dir build/release --output-on-failure`
  - `cmake --build build/dev -j8 && PYTHONPATH=bindings/python .venv/bin/python -m pytest --import-mode=importlib -q bindings/python/vectorlite_py/test vectorlite/tests`
  - `cmake --build build/release -j8 && PYTHONPATH=bindings/python .venv/bin/python -m pytest --import-mode=importlib -q bindings/python/vectorlite_py/test vectorlite/tests`
  - `nm -gU build/release/vectorlite/vectorlite.dylib | grep vectorlite_test_` (empty output).
- **Acceptance:** Every CTest target and every Python test passes on both Debug and Release.

### T7 — Interleaved AB/BA performance & Cosine/0-ULP FP32 recall-parity campaign
- **Dependencies:** T6.
- **Files:** ignored campaign scripts/outputs under `build/benchmarks/phase2-format6-20261129/`.
- **Steps:**
  1. Build Release candidate (`cmake --build build/release -j8`), copy to `build/benchmarks/phase2-format6-20261129/artifacts/candidate-f6.dylib`, record `CANDIDATE_SHA` (`!= BASELINE_SHA`).
  2. Run 5 interleaved AB/BA pairs (`A,B,B,A,A,B,B,A,A,B`) with complete flags:
     ```text
     .venv/bin/python build/benchmarks/phase2-format6-20261129/harness/t8-perf/run_perf.py \
       --repo-root . --artifact build/benchmarks/phase2-format6-20261129/artifacts/<A|B>.dylib \
       --expected-sha256 <SHA> --output-dir build/benchmarks/phase2-format6-20261129/run$i-<A|B> \
       --runs 1 --only 3000x128-wal-full --only 10000x128-wal-full --only 10000x768-wal-full --include-optional
     ```
     Merge each side using:
     ```text
     .venv/bin/python build/benchmarks/phase2-format6-20261129/t5/merge_interleaved.py \
       --expected-sha256 <SHA> --out build/benchmarks/phase2-format6-20261129/merged-<A|B>/RESULTS.json \
       --runs build/benchmarks/phase2-format6-20261129/run{1,2,3,4,5}-<A|B>/RESULTS.json
     ```
  3. Run a standalone recall & 0-ULP FP32 oracle script (`build/benchmarks/phase2-format6-20261129/verify_recall_and_ulp.py`) covering **both L2 and Cosine** across `3k×128`, `10k×128`, `10k×768` for `auto`, `sq8`, `pq`, and `none` (plus a tight-`cache_bytes` `BlobStreaming` diagnostic cell). Compute the 0-ULP reference by querying the exact canonical FP32 distance from the same extension's `ExactPoint` / brute-force exact route (guaranteeing identical Highway SIMD normalization and distance bits), and verify `candidate_recall@10 >= baseline - 0.015` per cell and mean delta `>= -0.005`.
  4. Write full tables (p50, p95, speedup ratio, recall@10, max ULP diff = 0, build/import/validate/publish timings, `dbstat` pages) to `build/benchmarks/phase2-format6-20261129/RESULTS.md`.
- **Verification:** Automated C1/C2 gate validator exits 0. Any gate miss stops delivery and escalates to the user with measured numbers — never lower gates or add host PRAGMAs.
- **Acceptance:** Every C1 and C2 gate passes on 5 interleaved AB/BA pairs.

### T7b — Format-6 v5 targeted optimization pass (post-T7 escalation, Turn 4 Option 1)
- **Dependencies:** T7 (v3 baseline campaign preserved intact in `build/benchmarks/phase2-format6-20261129/`).
- **Files:** `vectorlite/src/index_options.rs`, `vectorlite/src/diskann_target.rs`, `vectorlite/src/diskann_deferred/codec.rs`, `vectorlite/src/diskann_store.rs`, `vectorlite/src/diskann_build.rs`, `vectorlite/src/diskann_quant.rs`, `vectorlite/src/diskann_deferred/import.rs`, `vectorlite/src/diskann_deferred/query.rs`, `vectorlite/tests/diskann_query_counts.c`, `vectorlite/tests/test_diskann_deferred_{storage,jobs,query}.py`, and fresh ignored campaign dir `build/benchmarks/phase2-format6-v5-20261129/`.
- **Steps:**
  1. **Add `QuantizationMode::Sq4` (`effective_kind = 3`) & v5 wire/descriptor discriminator:**
     - Update `index_options.rs` (`quantization=auto|none|sq8|sq4|pq`, `SLAB_TAG_BYTES = 0`, `SLAB_DATA_MAX = 3840`, SQ8 cap `3840`/`3836`, SQ4 cap `7680`/`7672`), `diskann_target.rs`, `diskann_store.rs`, `diskann_build.rs`, and `codec.rs` (add `"quantization_layout": "v2-tagless"` to `descriptor` so unreleased v3 dev DBs fail closed at `DiskAnnTable::open` before any mutation).
     - Update `diskann_quant.rs`: bump `CodeHeader.header_version` to `2u8`, set `codes_hash64 = 0` (reject non-zero as `SQLITE_CORRUPT`), update `resolve_quantizer_plan` (`Auto` -> `Sq8` for `dim <= 256`, `Sq4` for `dim >= 257 && sq4_fits`, `Pq` otherwise), implement `Sq4Scorer` using `BitSlice::<4, Unsigned>` SIMD `SquaredL2` / `CompensatedIP` with exact per-bit-width reciprocal guard (`!(255.0_f32 / scale).is_finite()` for SQ8, `!(15.0_f32 / scale).is_finite()` for SQ4) + finite cosine compensation, and **drop `ScalarQuantizer`/`shift` inside both `Sq8Scorer::from_params` and `Sq4Scorer::from_params`** after caching `root_distance`!
  2. **Direct PQ LUT & root encoding without query-time `TransposedTable`:** replace `TransposedTable::from_parts` + `process_into` in `PqScorer::from_params` with direct `M × K` LUT computation over flat `pivots` and direct nearest-squared-L2-centroid `root_vec` encoding (for BOTH metrics, mapping non-finite `best_dist`/LUT entry to `SQLITE_CORRUPT`); update `sq_setup_peak_bytes` and `pq_setup_peak_bytes` to include `root_scratch_bytes = dim * 4 + code_stride`.
  3. **Query hot-path & memory-accounting fixes (`query.rs`):**
     - Add O(1) worst-bound early reject at the top of `insert_top_r` (keeping `r_cap == 0` guard first).
     - Right-size `R`: `(2*count).max(20).min(eligible)` for SQ8, `(3*count).max(24).min(eligible)` for SQ4, `(4*count).max(l).min(eligible)` for PQ.
     - Implement `CodeStore::MemoizedBlob` for `total_code_bytes > 1_500_000` (all `L`, fallible `codec::reserve` with `handle.close()` on OOM, direct slice read `&mut codes[start..end]`, `loaded[slab_idx] = true` only after exact-length read succeeds, checking `force_blob_open_fail` AFTER deciding streaming is preferred, debiting `total_code_bytes + code_slabs + SLAB_READER_OVERHEAD`), `CodeStore::InMemory` for `total_code_bytes <= 1_500_000` (0-tag raw slabs, 0 µs slab hashing), and debit `SLAB_MAX_BYTES + SLAB_READER_OVERHEAD` in `quant_retained` for uncached `BlobStreaming`/`SqlStreaming` before passing `post_reader_core - quant_retained` to `GraphConfig`. In the shared `reopen` diagnostic probe, preserve the original `reopen` error if the diagnostic query itself fails.
     - Slot 1 (`READER_SHAPES = 5`): prepare 9-column 2-table `NodeScore` when `quantization == None` (decoded with cols `7, 8`), and 10-column 3-table `RerankPoint` when `quantization != None` (used with `require_current = true` in quantized rerank, AND reused with `require_current = false` cols `8, 9` when retained if quantization is declined or `effective_kind == 0`, keeping normal scalar fallback if Slot 1 was never admitted or was demoted!).
  4. **Update Rust, C3, and Python tests:**
     - Rust (`diskann_quant.rs`, `index_options.rs`, `query.rs`): add SQ4 L2/Cosine parity, zero-variance, tiny-scale & extreme-norm kind-0 fallback, direct PQ LUT, `header_version = 2` rejection of `v1`, crossover dims (`256/257`, L2 `3840/3841` & `7680/7681`, Cosine `3836/3837` & `7672/7673`), `MemoizedBlob` nonconsecutive-revisit zero-second-read unit/integration test, and move the reduced-`K` PQ test to **`7,681D` `M=1921, K=2`**.
     - C3 (`diskann_query_counts.c`): tighten SQ8 `rerank_reads <= (2*k).max(20)` (`<= 20` at L=100), add SQ4 `rerank_reads <= (3*k).max(24)` (`<= 30`), verify `MemoizedBlob` (including nonconsecutive revisit performing 0 extra reads), uncached `BlobStreaming`, `SqlStreaming`, and 2-table `NodeScore` on `quantization=none`.
     - Python (`test_diskann_deferred_{storage,jobs,query}.py`): update `synthesize_sq8_codes` to 0-tag slabs (`header_version = 2`, `codes_hash64 = 0`), rename `test_generation_codes_single_byte_flip_is_corrupt` to `test_generation_codes_single_byte_flip_is_recall_only_canonical` asserting 0-ULP canonical validity on structurally valid L2 code flips while retaining `SQLITE_CORRUPT` on NaN cosine compensation, `code >= K` reduced-`K` PQ, header/param flips, wrong length, missing touched slab, trailing orphan slab, and `CAST AS TEXT` on SQL paths; add connect-time v3-descriptor rejection test and SQ4 tests; keep the whole-query `SQLITE_TOOBIG` test separately, and for the **`7,681D` `M=1921, K=2`** reduced-`K` PQ fixture explicitly bracket **quantizer admission** using Debug `code_*_reads` / `rerank_reads` counters (immediately below admission: FP32 fallback succeeds with `0` code reads and `0` rerank reads; at/above admission: PQ traversal and rerank execute with `code_* > 0` and `rerank_reads > 0`; assert 0-ULP identical canonical distance bits on both sides!).
  5. **Run fresh v5 5-pair AB/BA + L2/Cosine 0-ULP/recall campaign in `build/benchmarks/phase2-format6-v5-20261129/`** (preserving `phase2-format6-20261129/` v3 evidence untouched!): copy `baseline-f5.dylib`, `run_perf.py`, and `merge_interleaved.py`; freeze fresh `artifacts/candidate-f6-v5.dylib`; run 5 interleaved AB/BA pairs; run updated `verify_recall_and_ulp.py` covering `auto`, `sq8`, `sq4`, `pq`, `none` (hard-gating `auto`/`sq8`/`sq4`/`none` recall + 0-ULP across ALL 5 modes including `pq`, recording `pq` recall and `none` latency diagnostically); run updated `verify_c2_gates.py` requiring same-SHA `c1-recall-ulp.json` and evaluating all 9 C2 hard gates.
- **Verification:** `cargo fmt --all --check`, strict `clippy`, `cargo test --locked --workspace`, Debug & Release `ctest` + both Python suites, AND fresh v5 `verify_recall_and_ulp.py` + `verify_c2_gates.py` exit 0!
- **Acceptance:** All C1 (0-ULP across all modes + `auto`/`sq8`/`sq4`/`none` recall parity), C3 (tightened `rerank_reads <= 20/30`), and ALL 9 C2 hard gates pass on 5 interleaved AB/BA pairs.

### T8 — Documentation (`doc/diskann.md`) and integrated verification
- **Dependencies:** T7b.
- **Files:** `doc/diskann.md`.
- **Steps:**
  1. Update `doc/diskann.md` for Format 6: `format_version = 6`, 10 shadow tables (`_diskann_generation_codes`), `quantization=auto|none|sq8|sq4|pq`, compact 4B-ID `INTEGER PRIMARY KEY` graph + BFS order, quantized navigation (`InMemory` / `MemoizedBlob` / `BlobStreaming` / `SqlStreaming`) + exact FP32 top-`R` rerank, updated D10 table (explicitly documenting quantized top-`R`/returned canonical boundary, `header_hash64`/`params_hash64` + tagless code slabs recall-only same-length rewrite rule, untouched-slab streaming boundary, optional `blob_open` read-only internal path vs SQLite authorizer, and `quantization=none` 2-table `NodeScore`), `MEMUSED` sampling, updated query accounting, and `PRAGMA mmap_size` / `PRAGMA cache_size` recommendations for large datasets.
  2. Run and record the complete C4 verification matrix (fmt, strict Clippy, cargo test, abi-check, Debug & Release CTest, Debug & Release Python suites).
- **Acceptance:** All C4 checks green; `doc/diskann.md` matches the code.
## 8. Risks and mitigations

| Risk | Signal | Mitigation |
|---|---|---|
| 768D `auto` recall & L=10 latency (PQ failed both in v3 T7) | 768D L=10 regression or recall miss | Switched `auto` (`dim >= 257 && sq4_fits`) to **SQ4** (3.1 KB header, 384 B/vec, Neon/AVX2 SIMD `BitSlice<4, Unsigned>`, `R = (3*k).max(24)`) + `CodeStore::MemoizedBlob` (each touched slab read at most once via `blob_reopen`, 0 untouched-slab I/O, 0 µs slab hashing). |
| `10k×128D` L=100 latency (v3 T7 measured 1.284 ms / 2.90×) | L=100 ratio < 5.0× | Removed serial `slab_hash64` (−280 µs), added `insert_top_r` O(1) early reject (−200 µs), right-sized SQ8 `R = (2*k).max(20)` (−200 µs) -> projected ~0.55 ms (6.5×). |
| SQ8/SQ4 zero-variance, tiny-positive-scale (`2e-37`), or extreme-norm (`6e18`) overflow | `NaN`/`Inf` in `bit_max/scale`, `scale^2`, or compensation | Zero-variance substitutes `scale = 1.0`; per-bit-width reciprocal (`255.0/scale` for SQ8, `15.0/scale` for SQ4), overflow, or non-finite compensation emits valid 1-row `effective_kind = 0` header -> exact FP32 traversal. |
| Host compiled with `SQLITE_OMIT_INCRBLOB` or `DEFENSIVE`/authorizer blocks `blob_open` | Extension load failure or `blob_open` error | `blob_*` discovered as optional capability (`has_incrblob()`); absence or open error transparently routes to bounded SQL `CodeStore::SqlStreaming`. |
| `sqlite3_blob_reopen` fails (interrupt/I/O vs shadow-deleted slab) | `SQLITE_INTERRUPT` misreported or aborted handle reused | `BlobHandle::reopen` sets `invalidated = true` and closes; preserves `SQLITE_INTERRUPT`/I/O/OOM/lock verbatim; runs bounded `CASE`-guarded SQL probe only on `SQLITE_ABORT`/`SQLITE_ERROR` to confirm missing/malformed (`SQLITE_CORRUPT`). |
| Post-publication code-slab byte flip, `CAST(payload AS TEXT)`, or untouched missing slab on streaming | Recall degradation or accepted `TEXT` | Header (`header_hash64`) and params (`params_hash64`) remain checksummed; exact byte lengths, finite cosine compensation, `code < K` bounds, trailing-slab seek (incl. kind-0), and SQL `typeof='blob'` (`InMemory`/`SqlStreaming`) all fail closed (`SQLITE_CORRUPT`). Structurally valid same-length code-byte rewrites and untouched slabs on streaming routes are explicitly documented recall-only in `doc/diskann.md` (matching Format 5 `entries.vector`; canonical rerank guarantees 0 noncanonical results). |
| `BlobHandle` leak on error or early cursor close | `blob_opens != blob_closes` in C gate | Explicit `finish_blob` closure + defensive `Drop`, verified in `diskann_query_counts.c` on forced-error queries. |
| `index_import_step` fails under `max_bytes=65536` | `test_diskann_deferred_jobs.py` fails | Every `generation_codes` row is `<= 3,840 B` (0 overflow pages), always fitting `max_bytes=65536`. |
| Tight-budget threshold regressions (`27000`, `71000`, `711_832`, `8_623_280`) | Existing budget tests fail | `"diskann_generation_codes"` excluded from `canonical_workspace_floor`; `Budget::admit` and `MAX_READER_BYTES = 256 KiB` unchanged; quantizer uses separate post-reader surplus slice. |
| PQ training build time or RAM spike on large snapshots | Slow `vectorlite_index_build` or OOM | Deterministic subsample capped at `4,096` vectors; `Parallelism::Sequential` (zero Rayon execution); `Cancellation` polled before/after training and every 256 encoded vectors; admitted once in `admit_capacity`. |

## 9. Assumptions

- `diskann-quantization = 0.60.0` is already in `Cargo.lock:265` and cached locally; adding it with `default-features = false` adds zero new crates. (`diskann-providers` already enables the `rayon` feature transitively in `Cargo.lock`, so we guarantee **zero Rayon execution** on our code path via `Parallelism::Sequential`, not absence of the unified feature flag.)
- CTest links vendored SQLite 3.51.2; `.venv/bin/python` links SQLite 3.50.4. `sqlite3_blob_*` is optional at runtime (`has_incrblob()`).
- `build.sh` invokes bare `python` (absent here); Python steps run explicitly with `.venv/bin/python`.
- Format 5 never shipped (`doc/diskann.md:25-30`), so Format 6 requires no on-disk migration.

## 10. Rollback

All changes live on one branch before merge; reverting commits restores Format 5 (`39a9669f`) cleanly. Format 6 fails closed against Format 1..5, preventing silent mixed-version corruption. Benchmark artifacts live in ignored `build/benchmarks/phase2-format6-20261129/` and are trivially deletable.

## 11. Review panel

Confirmed by user on 2026-11-28 (3 independent smart-tier reviewers):

| Reviewer | Provider / model | Effort | Round 1 | Round 2 | Round 3 | v4 Delta | v5 Delta | v6 Delta |
|---|---|---|---|---|---|---|---|---|
| 1 (`reviewer-sol`) | `github-copilot/gpt-6.2-sol` | `max` | REVISE | REVISE | APPROVED (v3) | REVISE (5) | REVISE (2) | APPROVED (v6) |
| 2 (`reviewer-carbon`) | `github-copilot/gemini-4-carbon` | `high` | REVISE | APPROVED | APPROVED (v3) | REVISE (3) | APPROVED (v5) | APPROVED (v6) |
| 3 (`reviewer-glm`) | `opencode-go/glm-5.3` | `max` | REVISE | APPROVED | APPROVED (v3) | REVISE (2) | APPROVED (v5) | APPROVED (v6) |

**Plan gate (v6):** PASSED (3/3 unanimous APPROVED on v6 SHA-256 `0c9df74f…`). **User authorization:** Turn 4 Option 1 -> T7b & T8 implemented; Turn 5 user accepted 768D L=50/100 C2 gates; Turn 6 user waived the Sol slot on the Final Integrated Review after `reviewer-sol` / `reviewer-sol-final` both failed mid-run. **Completion gate (Final Integrated Review):** Round 1 (`reviewer-glm` APPROVED, `reviewer-carbon` REVISE on memoized->streaming fallthrough); Round 2 after fix + full C4 re-run: **PASSED** (`reviewer-carbon` APPROVED, `reviewer-glm` APPROVED).

## 12. Task ledger

| Task | Status |
|---|---|
| T0 Freeze Format-5 baseline & harness | implemented |
| T1 Format-6 options, optional `BlobHandle` FFI/RAII, 10-table schema | implemented |
| T2 Owned-RAM BFS relabeling & SQ8/PQ quantization builder | implemented |
| T3 Staged bounded import, validation, publish & GC cleanup | implemented |
| T4 `diskann_core::search_candidates`, `MEMUSED` sampling & 10-table `MutationGuard` | implemented |
| T5 Format-6 query engine (4B graph, code slabs, quantized traversal, FP32 rerank) | implemented |
| T6 Native C gate & Python test suite reconciliation + Format-6 probes | implemented |
| T7 (v3) Interleaved AB/BA campaign (escalated; led to v4/v5 T7b) | implemented (failed C2) |
| T7b Format-6 v5/v6 targeted optimization pass + T6/T7 re-verification | implemented (7/9 original C2 + 100% C1 PASS; 2×768D gates accepted by user Turn 5) |
| T8 Documentation (`doc/diskann.md`) & full C4 verification | implemented |

## 13. Version history

- v6 + Turn-5 gate acceptance (2026-11-29): recorded user acceptance of `10000x768` L=50 (>=3.5x, measured 3.58x) and L=100 (>=4.4x, measured 4.46x / 6.90x at 16 MiB) in §3 C2 and §12.
- v6 (2026-11-29): resolved Sol's final 2 v5-delta blockers (fallible `codec::reserve` + direct-slice `&mut codes[start..end]` reads for `CodeStore::MemoizedBlob`; counter-bracketed `7,681D` quantizer-admission boundary test) plus all Carbon/GLM/Sol nits.
- v5 (2026-11-29): resolved all v4-delta blockers from Sol (5), Carbon (3), and GLM (2) — added `CodeStore::MemoizedBlob` for `total_code_bytes > 1_500_000` (all `L`), `header_version = 2` + `descriptor["quantization_layout"] = "v2-tagless"` connect-time discriminator, dropped `ScalarQuantizer`/`shift` after setup + debited streaming overhead in `quant_retained`, fixed Slot-1 declined-quantization reuse (`rerank_point_read(..., require_current = false)`), moved reduced-`K` PQ tests to `7,681D` `M=1921, K=2`, unified per-bit-width SQ8/SQ4 reciprocal policy, created fresh `phase2-format6-v5-20261129/` campaign paths + updated validators, and reconciled all stale v3 clauses in C2/C3/§4/C5/D3/§8/T8.
- v4 (2026-11-29): post-T7 escalation (user Turn 4 Option 1) — added SQ4, 0-tag code slabs, `insert_top_r` early reject, right-sized `R`, adaptive streaming, direct PQ LUT, 2-table `NodeScore`, and T7b. v4 Delta review: 3x REVISE.
- v1 (2026-11-29): initial Format-6 delivery plan (2A + 2B + 2C + carried-forward Phase-1 T1 & T3a). Round 1: 3x REVISE.
- v2 (2026-11-29): incorporated user Turn-3 D10 policy confirmation (Option 1) and resolved every Round-1 blocker from Sol (9), Carbon (7), and GLM (3). Round 2: Carbon APPROVED, GLM APPROVED, Sol REVISE (7 blockers).
- v3 (2026-11-29): resolved all 7 Round-2 blockers from `reviewer-sol` plus all non-blocking nits from Carbon, GLM, and Sol (pinned exact `vlq6_hash64` algorithm & `BlobStreaming` `CAST AS TEXT` boundary; added `LEFT JOIN current` to `RerankPoint` for runner-up top-`R` verification; fixed reduced-`K` PQ `round_up_16(K)` setup peak & `9*code_slabs` `in_mem_bytes`; added SQ8 tiny-positive-scale `255.0/scale` + finite compensation guard; preserved `SQLITE_INTERRUPT`/I/O errors on `BlobHandle::reopen` with SQL diagnostic probe on `SQLITE_ABORT`/`SQLITE_ERROR`; expanded unfiltered `exact_sql` to full `gen_key_bounds`; fixed Cargo `--lib` commands, `diskann_worker/tests.rs` migration, zero-unit `CandidateInput::copy`, and trailing-slab seek on `effective_kind == 0`).

## 14. Blocker responses (Round 1: v1 -> v2)

| Blocker | Source(s) | Resolution in v2 |
|---|---|---|
| D10 scored-but-not-returned canonical coverage & swapped `generation_retired.native_local_id` | Sol #1 | User explicitly approved Option 1 (Turn 3): quantized routes validate canonical `entries`+`current`+intervals on all top-`R` reranked and `k` returned rows (never returning a wrong/retired/NaN row), while `quantization=none`/exact/build cover non-reranked canonical edits. `load_retired` now joins `graph_nodes` on `(generation_id, entry_id)` (0 cost when `retired_count == 0`) to block swapped `native_local_id` (D4). |
| `CodeHeader` byte/digest contradictions, streaming code bit-flips & `TEXT` acceptance, trailing orphan slabs, `blob_reopen` `SQLITE_ABORT` mapping | Sol #2, Carbon #4/#7, GLM Nit #2 | Specified exact 64-byte `CodeHeader` offset table (D3), pure-Rust 64-bit `vlq6_hash64` lazy per-slab checksum (`SLAB_DATA_MAX = 3,832 B`) defeating both byte flips and same-length `TEXT` on both `InMemory` and `BlobStreaming`, `codes_hash64` tag-sequence check, 1-seek trailing-slab check, bounded `blob_projection` on SQL reads, and `BlobHandle::reopen` `invalidated = true` + `SQLITE_CORRUPT` mapping on missing in-range slabs (D3, D9, D10). |
| Mandatory `blob_*` in global `require!` regresses `SQLITE_OMIT_INCRBLOB` hosts; authorizer boundary | Sol #3 | Made the 5 `blob_*` functions one optional capability (`has_incrblob()`), routing absence to SQL slab reads, pinned with a `SQLITE_OMIT_INCRBLOB` unit test; documented internal read-only `blob_open` vs `SQLITE_READ` authorizer boundary (D9, T1, T8). |
| `diskann_core::search` does not return `local_id`s; `max_width <= 1` skips batch hook; root edges; `SearchFilter::In` vs synthetic markers; missing visit formula | Sol #4, Carbon #3 | Added `diskann_core::search_candidates` returning up to `L` `local_id`s; routed `max_width <= 1` through `score_vectors_batch`; charged both start+fetch visits in `start_point_distances`; cached `root_distance` for `id == total_count` edges; kept real `NodeIdentity` rowids for `SearchFilter::In` vs RAM `retired.contains_native` for `None`; pinned exact C3 visit formulas (D10 §3, T4, T5). |
| `MAX_READER_BYTES = 256 KiB` blocks 768D PQ & `InMemory` codes; `canonical_workspace_floor` breaks `27000`; `Budget::admit` breaks `711_832`/`8_623_280` | Sol #5, Carbon #2 | Excluded `"diskann_generation_codes"` from `canonical_workspace_floor` (keeping `26,824` B); kept `Budget::admit` and `MAX_READER_BYTES = 256 KiB` unchanged; added separate post-reader quantizer surplus slice (`quant_surplus = post_reader_core - core_floor`) checking exact peak setup (`param_bytes + transposed_peak + lut + top_r`) and retained (`lut + top_r + code_store`) before handing `post_reader_core - quant_retained` (`>= core_floor`) to `GraphConfig` (D10 §1–§2). |
| Unfiltered `exact_sql` temp B-tree; invalid `DELETE ... LIMIT`; unindexed GC `NOT EXISTS` & `validate_step` extra-row scans | Sol #6, Carbon #5, GLM Nit #9/#11 | Switched unfiltered `exact_sql` to `WHERE n.node_key BETWEEN ?1 AND ?2 AND n.state=0 ORDER BY n.node_key` (verified 0 temp B-tree); kept portable `DELETE ... IN (SELECT ... LIMIT ?)`; switched GC `NOT EXISTS` and `validate_step` extra-row checks to packed `node_key`/`slab_key` `BETWEEN` ranges; pinned `EXPLAIN QUERY PLAN` tests (D2, T3, T5, T6). |
| Conflicting `M`/`K` geometry, SQ8 Cosine `CompensatedIP` sign trap, PQ `distances::*` trait markers, extreme-norm overflow, unchecked `code < K` | Sol #7, Carbon #4, GLM Nit #1/#7 | Unified single `resolve_quantizer_plan` resolver (D5); pinned exact `CompensatedIP` `distances::Result<f32>` (`1.0 + neg_dot`) and `diskann_quantization::distances::{SquaredL2, InnerProduct}` markers (D6, D7); added `code < K` validation and `Cancellation::as_atomic()`; added extreme-norm overflow fallback emitting a valid 1-row `effective_kind = 0` header (D3, D6, D7). |
| `job_row` `cursor <= expected_count + 1`, hardcoded `"format": 5`, broken T1/T2 compile boundaries, `ChunkNode.entry` BFS-ordinal bug, `candidate_retained_bytes` double-count, `ActionKind::Publish` total authority | Sol #8, Carbon #1/#6, GLM B1 | Fixed `job_row` upper bound via `resolve_quantizer_plan`, replaced `"format": 5` with `FORMAT_VERSION`, passed trusted `total_units` in `ActionKind::Publish`; added `query.rs:3934` to T1, `jobs.rs:148` + test literals + non-breaking `copy_node_chunk`/`copy_code_chunk` to T2 so every task compiles cleanly; fixed `ChunkNode.entry` to index `meta.node(source_ordinal)`; single-counted `quantized` inside `retained_upper_bytes` (D8, T1–T3). |
| Nonexistent T0 merger path, missing `run_perf.py` flags, missing Cosine/0-ULP FP32 oracle, omitted T6 `inject_csr` & `pair_cache` scope | Sol #9, Carbon #6, GLM B2/B3 | Corrected merger source to `build/benchmarks/diskann-query-latency-20261116/t5/merge_interleaved.py`, provided complete `run_perf.py`/`merge_interleaved.py` commands and standalone Cosine/0-ULP oracle (T0, T7); explicitly scoped `inject_csr` (`quantization=none` for legacy synthetic fixtures + `synthesize_sq8_codes` helper for Format-6 tamper tests) and `pair_cache` symbol reconciliation in T6. |

### Round 2 (v2 -> v3)

| Blocker | Source | Resolution in v3 |
|---|---|---|
| Same-byte `CAST(payload AS TEXT)` passes `BlobStreaming` `vlq6_hash64`; missing trailing-slab seek on `effective_kind == 0`; `vlq6_hash64` algorithm underspecified | Sol #1, Carbon Nit #2, Sol Nit #1 | Pinned exact wire-level `vlq6_hash64` algorithm (D3); separated altered-byte `TEXT` / byte-flip detection (all 3 paths -> `SQLITE_CORRUPT`) from same-byte `CAST(payload AS TEXT)` (`SQLITE_CORRUPT` via `typeof='blob'` on `InMemory`/`SqlStreaming`, explicitly documented as identical-bytes-unchanged under `BlobStreaming` incremental BLOB API in C1.4/D3/T8); ran trailing-slab seek for `effective_kind == 0` too starting at `slab_id = 1` (D10 §2, T5, T6). |
| Top-`R` rerank did not validate `current` on runner-up candidates before truncating to `k` | Sol #2 | Added `LEFT JOIN current c ON c.public_rowid = n.public_rowid` to `RerankPoint`, checking `c.entry_id == n.entry_id` on every live reranked candidate before truncating to `k` on quantized routes (while keeping `quantization=none` matching Format-5 projection semantics), preserving `scored_entry_id` into `ExactPoint`, and adding a `k=1` runner-up `current`-deleted regression in T6 (D10 §1/§3, T5, T6). |
| Reduced-`K` PQ (`3833D`, `M=959`, `K=2`) exceeded stated `setup_peak` due to `BlockTransposed` 16-lane rounding; `in_mem_bytes` missed `8 B/slab` tags | Sol #3, Carbon Nit #1, GLM Nit #2 | Fixed PQ `setup_peak` to explicitly charge `param_total_bytes + decoded_pivots_bytes + 4*dim*round_up_16(K) + 4*M*K + (M+1)*size_of::<usize>() + M*256 + lut_bytes + top_r_bytes + setup_stmt_overhead` and fixed `in_mem_bytes = total_code_bytes + code_slabs * 9` + `setup_stmt_overhead`; added a reduced-`K` just-below/at-admission test in T6 (D10 §2, T5, T6). |
| Valid tiny-positive-scale SQ8 Cosine (`(1, 0)` vs `(1, 1e-37)`) overflows `255.0_f32 / scale` to `+Inf` -> `NaN` compensation | Sol #4 | Added `!(255.0_f32 / scale).is_finite()`, `!(scale * scale).is_finite()`, and per-vector `compensation.is_finite()` checks routing outside-envelope datasets cleanly to the 1-row `effective_kind = 0` fallback; added tiny-scale Cosine regression test in T2 and T6 (D6, T2, T6). |
| `BlobHandle::reopen` misclassified `SQLITE_INTERRUPT` / I/O / OOM / lock errors as `SQLITE_CORRUPT` | Sol #5 | `BlobHandle::reopen` always sets `invalidated = true` and closes; `CodeStore::BlobStreaming` preserves ordinary host errors (`SQLITE_INTERRUPT`, `SQLITE_IOERR`, `SQLITE_NOMEM`, `SQLITE_BUSY`, `SQLITE_LOCKED`, `SQLITE_FULL`, `SQLITE_AUTH`) verbatim and runs one bounded SQL diagnostic probe only on ambiguous `SQLITE_ABORT`/`SQLITE_ERROR` to confirm missing/malformed (`SQLITE_CORRUPT`); added `set_progress_handler` interrupt test in T6 (D9, T5, T6). |
| Unfiltered `exact_sql` upper bound `total_count - 1` hid forged `state=0` rows at `local_id >= total_count` | Sol #6 | Expanded unfiltered `exact_sql` `BETWEEN` to full `gen_key_bounds(generation_id)` (`pack_gen_key(gen, 0)` .. `pack_gen_key(gen, u32::MAX)`), keeping zero temp B-tree while failing closed on forged rows; added `local_id = N + 1` regression in T6 (D2, D10 §1, T5, T6). |
| Invalid multi-filter Cargo commands (`cargo test --lib a b c`), unmigrated `diskann_worker/tests.rs`, missing zero-unit `CandidateInput::copy` & byte-limited error | Sol #7 | Changed T1–T4 verification commands to valid `cargo test --locked --lib`; explicitly migrated `diskann_worker/tests.rs:466-541` in T2 before T3 deletes `copy_chunk`; explicitly specified `CandidatePayload::Empty` for `cursor == total_units` (empty generation) and `WorkerError::BudgetExceeded -> SQLITE_TOOBIG` when `max_bytes` cannot advance one slab (T1–T4). |

### v4 Delta Review (v4 -> v5)

| Blocker | Source(s) | Resolution in v5 |
|---|---|---|
| Contradictory tagless-slab vs byte-flip tamper contract + stale v3 clauses (C3 `R`, §4, C5, D3, §8, T8) | Sol #1, GLM B2, Carbon #3 | Reconciled C1.4, C3 (tightened `R` bounds `<=20`/`<=30`), §4, C5, D3, §8, and T8 (Dep -> T7b); explicitly separated structurally valid same-length code edits (recall-only, 0-ULP canonical output verified) from invalid cosine compensation / `code >= K` / header & param flips / wrong length / missing touched slab / trailing slab / SQL `CAST AS TEXT` (`SQLITE_CORRUPT`); documented untouched-slab streaming boundary; updated T7b `synthesize_sq8_codes` & byte-flip test. |
| Unreleased v3 dev DB wire incompatibility without connect-time discriminator | Sol #2, GLM Nit #5 | Bumped `CodeHeader.header_version` `1 -> 2` AND added `descriptor["quantization_layout"] = "v2-tagless"` (keeping public `FORMAT_VERSION = 6`), so any unreleased v3 dev DB fails closed at `DiskAnnTable::open` before any mutation; pinned with a test in T7b. |
| Reduced-`K` PQ test at `3833D` absorbed by new scalar caps; inconsistent SQ4 reciprocal check | Sol #3 | Moved reduced-`K` PQ unit & Python tests above both caps to `7,681D` `M=1921, K=2`; pinned crossover dim tests (`256/257`, `3840/3841`, `7680/7681`); unified exact per-bit-width reciprocal check (`255.0/scale` for SQ8, `15.0/scale` for SQ4). |
| Retained scalar `shift` vector & streaming reader overhead omitted from `quant_retained`; `root_vector` omitted from `setup_peak` | Sol #4, Carbon Nit #1 | Dropped `ScalarQuantizer` + `shift` inside `Sq8Scorer::from_params` / `Sq4Scorer::from_params` after caching `root_distance`; debited `SLAB_MAX_BYTES + SLAB_READER_OVERHEAD` for uncached streaming and `total_code_bytes + code_slabs + SLAB_READER_OVERHEAD` for `MemoizedBlob` in `quant_retained`; added `root_scratch_bytes = dim*4 + code_stride` to `setup_peak`. |
| Slot-1 column-index / 2,420-prepare trap on declined quantization | Carbon #1 | When `quantization != None`, Slot 1 holds 10-col `RerankPoint` and declined-quantization / `effective_kind == 0` FP32 traversal reuses that retained statement via `rerank_point_read(..., require_current = false)` (cols `8, 9`, 0 extra prepares, 0 column shift); `quantization == None` holds 9-col 2-table `NodeScore` (cols `7, 8`). |
| `10k×768D` SQ4 (`3.84 MB`) bulk scan at L=50/100; `quantization=none` & `pq` gate contradictions; stale v3 benchmark output dirs/validators | Carbon #2, GLM B1, Sol #5 | Added `CodeStore::MemoizedBlob` whenever `total_code_bytes > 1_500_000` (all `L`: each touched slab read at most once via `blob_reopen`, checking `force_blob_open_fail` after selecting streaming); aligned C1.2/C2/T7b (hard-gating `auto`/`sq8`/`sq4`/`none` recall + 0-ULP on all 5 modes + 9 C2 cells; `pq` recall and `none` latency strictly diagnostic-only); created fresh `phase2-format6-v5-20261129/` campaign dir preserving v3 evidence and requiring same-SHA `c1-recall-ulp.json` in `verify_c2_gates.py`; pinned PQ root encoding to nearest squared-L2 centroid for both metrics with non-finite -> `SQLITE_CORRUPT`. |

### v5 Delta Review (v5 -> v6)

| Blocker | Source | Resolution in v6 |
|---|---|---|
| `MemoizedBlob` used infallible `vec![...]` allocation and lacked direct-slice read specification | Sol #1 | Specified fallible `codec::reserve` + `resize` with `handle.close()` on `SQLITE_NOMEM`, direct `&mut codes[start..end]` `BlobHandle::read` after `handle.bytes()? == expected_slab_bytes`, `loaded[slab_idx] = true` only after exact-length read succeeds, and a nonconsecutive-revisit zero-second-read test (D10 §2, T7b). |
| Moving reduced-`K` fixture to `7,681D` still bisected whole-query `SQLITE_TOOBIG` rather than quantizer admission | Sol #2 | Kept whole-query `SQLITE_TOOBIG` test separately; specified counter-bracketed `7,681D` (`M=1921, K=2`) quantizer-admission test using Debug `code_*` and `rerank_reads` counters (below: FP32 fallback succeeds with 0 code/rerank reads; at/above: PQ traversal + rerank execute; 0-ULP identical distances on both sides) (T7b). |

## 15. Post-approval CI fix (test-only)

Two CI runs of PR #60 failed a single Python test on `macos-15`
(`DID NOT RAISE DatabaseError`) while `ubuntu-latest` and `windows-latest`
passed. No product code, plan commitment, gate or threshold changed; only
`vectorlite/tests/test_diskann_deferred_query.py` did.

**Run 1.** `test_generation_codes_missing_mid_stream_slab_is_corrupt` deleted a
code slab chosen **by index** (`param_chunks + 1 + code_slabs // 2`) under the
calibrated `BlobStreaming` budget and required the query to fail closed. A lazy
per-slab reader authenticates only the slabs its traversal reaches, and codes are
packed in medoid-BFS order, so that expectation tracked the graph shape rather
than the D3/D9 authentication contract — the documented "untouched missing/short
slabs on streaming routes are recall-only" boundary, not a corruption escape.

**Run 2.** The replacement deleted the *first* code slab, which is structural (it
holds the frozen medoid's first neighbours, and every admitted traversal expands
the root and scores them), and it still did not raise. That is only possible when
the quantized route is not served at all: the same query then answers from the
canonical exact FP32 scan and reads no code byte, so there is nothing to
authenticate.

Root cause of run 2: the D10 streaming band is a few kilobytes wide. Locally the
sweep budget `8,912,896` admits `BlobStreaming`; below `8,700,000` the whole query
already fails with `SQLITE_TOOBIG` (`DiskANN algorithm scratch exceeds workspace
limit`), so the band sits immediately above the core floor and moves with the
admitted-retained-reader accounting (`core_bytes(head, admitted)` subtracts the
admitted readers plus `REPREPARE_HEADROOM`). That accounting is a bound, not an
exact measurement, so a corruption assertion anchored on the calibrated budget
cannot be portable across hosts and toolchains.

Final shape — both cases deterministic, each pinning the reader it exercises:

| Test | Budget | Victim | Contract |
|---|---|---|---|
| `test_generation_codes_missing_entry_slab_is_corrupt_when_streaming` | calibrated streaming budget | first code slab | fail closed (`SQLITE_CORRUPT`) when the instrumentation proves the streaming route; otherwise the documented either-branch contract: every returned row must carry its canonical float32 distance bits, so no unverified answer can be served |
| `test_generation_codes_missing_mid_slab_is_corrupt_when_bulk_loading` | default (64 MiB) budget | mid code slab | always fails closed: the whole generation is bulk-loaded before traversal, so the missing row is a declared-population/geometry mismatch, and the default budget leaves a ~64 MiB margin rather than a few kilobytes |

The error text confirms the split reaches two different functions: the streaming
case reports `DiskANN quantized code slab is missing` from the bounded SQL probe
behind `reopen_failure`, the bulk case reports a `load_bulk_codes`
length/population mismatch. Both tests also assert the deleted row is actually
gone, and the streaming test records the route evidence (instrumentation state,
header geometry, host incremental-BLOB capability, per-search-list outcomes) if it
ever sees an `ok` answer with instrumentation present.

Verification after the change: Debug `190 passed, 2 skipped` for the query module
and Release `891 passed, 14 skipped` for both Python suites; the strict streaming
branch is exercised by the instrumented Debug artifact, and the Release
run pins the canonical distance bits instead.
## 16. Post-approval CI fix (benchmark harness, test-only)

With the Python suites green, the wheel jobs failed in their last functional step
(`Run streamed DiskANN production and storage smoke reports`) on all three
platforms with `ValueError: unsupported or mismatched Format 5 storage
descriptor`. `benchmark/diskann_benchmark.py` is the streamed measurement harness
the wheel CI drives, and it encoded the Format 5 wire layout: a `format_version = 5`
descriptor check, 16-byte `(native_local_id, entry_id)` adjacency slots, and
seven-column node rows carrying the vector inline.

Ported to Format 6 (no product code changed):

- `descriptor()` now requires `format_version = 6`, `quantization_layout =
  "v2-tagless"`, and the descriptor's `options.quantization`; the manifest version
  it records is 6.
- `linear_neighbors()` emits one 4-byte native id per edge, and
  `build_storage_fixture()` writes packed `node_key` rows where live rows carry
  identity only and the frozen root is the only row with a vector — exactly the
  two roles the Format 6 node-table CHECK constraints encode.
- The synthetic `storage-linear` fixture is declared `quantization=none`, because
  it writes no code slabs; a quantized declaration without a code header is
  correctly rejected as corruption, so the declaration has to match the fixture.
- `benchmark/test_diskann_benchmark_utils.py` and `benchmark/README.md` follow:
  the unit tests assert the new slot width, packed keys, root role and the
  quantization declaration, and the README describes the Format 6 fixture.

Verification: `python -m unittest test_diskann_benchmark_utils` passes 15/15, and
both CI smoke commands run clean locally against the Release artifact —
`--count 128 --dim 16` production smoke reports `storage_format_version: 6` with
`recall_at_k: 1.0`, and the `--fixture storage-linear --count 2048 --dim 128`
storage smoke reports `storage_format_version: 6` with
`fixture_nearest_prefix_coverage_at_k: 1.0`, which is the analytic invariant that
proves the new 4-byte adjacency is traversed correctly.

That port was confirmed by the full workflow: PR #60 run `46283637542` finished
`success` on all six jobs — `Check version consistency`, `Build and test` on
`ubuntu-latest`, `windows-latest` and `macos-15`, and `Build Rust wheels` on all
three platforms, whose last functional step is the smoke-report pair above.
