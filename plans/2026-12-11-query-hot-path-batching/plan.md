# Query hot-path batching: visit charges, setup reads, small allocations

Plan version: **v5.2** (2026-12-11) — v5.1 plus the T5 envelope correction required by the
integrated review (see the revision log). Scope, criteria and task list are unchanged.
Bundle: `plans/2026-12-11-query-hot-path-batching/`

### Revision log

- **v5.2** — integrated-review round 1 returned REVISE from Sol and Neon (GLM approved). The T5
  envelope arithmetic they blocked was wrong in three ways and is now corrected: `cold_room =
  allowance - live_stmt_bytes` (the reprepare reserve is never room), `reuse_room = allowance -
  (live_stmt_bytes - resident_bytes)` (the resident slot is credited once), a refused reuse serves the
  read and discards the taken statement (`ServeThenDiscard`, no second VM), and the cold root stages
  through ordinary `pending.stage` so Tier-B commit priority stays anchor -> stamp -> setup. The
  verification gaps they flagged are closed: five interleaved pairs on both fixtures, the 512-id exact
  cell, and a behavioural diff over ordered rows with packed f32 distance bits plus error tuples for
  every cell. **Scope, criteria and tasks are unchanged.**
- **v5** — round 2 returned REVISE from all three (Sol 4, Neon 3, GLM 1). GLM's single blocker was the
  `Depends on` field already fixed in v4; Neon's three were addressed by v4; Sol's authorizer finding
  could not be closed without losing a behaviour class. **The user decided to drop T3**
  (2026-12-11): the plan now ships P1 + T4 + T5 + T6. T5's root-reader task gains the explicit
  remaining-byte admission test, the taken/staged/re-prepared charging rule, the `PREPARE_LIMIT = 16`
  contract and the two warm multi-cursor cases that Sol's round-2 blocker required.
- **v4** — round-2 review (Neon: REVISE, 3 blockers). Changes: T3's cache key now matches exactly what
  is read (`data_version` **and** `schema_version`), the cold path is left byte-for-byte untouched so
  every pinned counter (including `PARTIAL_ADMISSION_MAX_ATTEMPTS == 8` and
  `executions == terms + 2 + k`) holds without test edits, the warm path holds both pragma slots via
  `held_bytes` and hands both values to `open_navigation`, the cache is gated on `txn_is_clean` with a
  rollback-poisoning probe, and `diskann_query_counts.c` is listed as asserted evidence. T5's
  pooling mechanics now follow `with_pooled_reader` + post-verify `PendingSetupStmts` admission
  instead of forbidding reuse while an anchor is leased. T6's withdrawn item gets the correct
  rationale and `diskann_core.rs` is restored to its areas.
- **v3** — plan review round 1 returned REVISE from all three reviewers (4 + 5 + 2 blockers). Changes:
  T3 now specifies the full `ShadowStamp` lifecycle, the single-read slot handoff to `open_navigation`
  and the counter contracts it must preserve; T5 names the concrete `QSLOT_ROOT_NODE` slot,
  `QUERY_SLOTS = 14`, the two pinned unit tests and the `1 -> 0` prepare delta; accounting is split
  into invariants versus declared deltas; the riskiest assumption and the 7-9 % disposition are stated.
  See the "Blockers" section.
- **v2** — plan review round 1 (Sol, GLM; Neon pending) returned REVISE. Changes: the mutation-guard
  task is redesigned around a cached *authentic* stamp with a declared divergence and a decisive
  probe; the root-reader task no longer claims a semantic dependency and now specifies peak-byte
  safety; the success criteria are rewritten as one predeclared primary metric with a paired design,
  bitwise behavioural equality and statement *conservation*; the Darwin symbol check is corrected
  (`nm -D` does not work on this host); one P6 item is withdrawn as already-present HEAD behaviour;
  `visit_n` semantics and the T2 mitigation are corrected.
- **v1** — first draft.

## Original user request

> /review-gated-planning

Following the v2 findings in
[2026-12-10 — DiskANN search-path optimization findings](<../2026-12-10-search-performance-findings/findings.md>),
the user selected, in the planning dialogue:

> "P1 + P3 + P6 (Recommended)" — *All safe, contained Rust changes with no new SQL surface and no
> routing change.*

> "Include it, reusing the proven fast path (Recommended)" — *the MutationGuard fast path is 2.9 % of
> query CPU … and it falls back to the 10-table stamp whenever schema_version moves or is denied.*

## Goal

Cut fixed per-query cost in the DiskANN query path without changing any observable result, visit
accounting, error code or SQL surface. Sources, measured in
[findings.md §2-§3](<../2026-12-10-search-performance-findings/findings.md>):

1. the batched visit-charge loop charges one lock pair per visit (`diskann_core.rs:1093`). The
   conservative attribution is **~10-12 %** of unfiltered CPU (the visit frames plus their
   `check`/mutex leaves); the looser 17.8 % figure includes the whole caller frame and is not
   claimed here.
2. per-query setup: the descriptor JSON parse (~0.7 %) and an unpooled root read on every
   exact-route query. The mutation-guard share (~2.9 %) is **out of scope** — see the T3 withdrawal.
3. per-batch allocations: a heap `hints` vector and a `DistanceCache` clone that is copied even when
   the cache is inert (~1-1.5 % together).

Expected total: **~12-14 % of query CPU**, dominated by the visit charge.

### Success criteria

**Primary metric (predeclared, one metric).** Release artifact, rotating query vectors, k=10,
L=100, `cache_size=-65536`, `synchronous=FULL`, on both fixtures: **wall-clock p50**, measured as the
median of per-pair medians over **five interleaved A/B pairs** (baseline artifact vs candidate
artifact, same fixture, same query order, alternating order between pairs). The candidate must reach
**>= 10 % lower p50 on both fixtures at L=100**.

**Secondary cells:** L=64 on both fixtures; exact-route cells (`rowid = 1` and a 512-id `IN`) for T5.
These are exempt from the **10 % target** only; they remain subject to the 7 % regression rule. The
**P1-only checkpoint** (measured after T2, before T4-T6) is a diagnostic that attributes the gain, not
an acceptance gate — integrated acceptance is the final paired run of all six tasks together.

**Regression rule (predeclared).** Any cell that is **>= 7 % slower** in the paired protocol blocks
acceptance, regardless of the primary result.

**Behavioural equality (gating).** Against the frozen baseline artifact, on a scripted query set that
covers unfiltered, small-`IN`, exact-route, empty-publication and churn fixtures: identical ordered
`(rowid, distance)` rows bit-for-bit, and identical error codes and messages for the failure probes
(including `SQLITE_TOOBIG` boundary queries).

**Accounting (gating), split into invariants and declared deltas.**

- *Invariants, exactly equal*: visit totals; owner-visit identities; the conservation identity
  `prepares + retained_before = finalizes + retained_after`; and `after_finalize.prepares == 0` on a
  warm graph query.
- *Declared deltas, matched exactly*: T5's exact-route root prepares **1 -> 0** on admitted warm
  queries, and any `PREPARE_LIMIT`/`setup`/`executions` change in `diskann_query_counts.c` declared
  before re-review (none is expected).

"Identical prepare/finalize accounting" is therefore not the criterion; conservation plus the
declared delta table is.

**Constraint.** No new `unsafe`, no new SQL surface, no change to `max_visits` semantics, and no
change to the retained pool's byte accounting.

**Riskiest assumption (stated, not assumed).** The evidence for P1 is a 10-12 % CPU sample share from
one 20k run at `cache_size=-2000`. At `cache_size=-65536` on 20k and 100k, cache misses and rerank
B-tree probes take a larger wall share, so the visit-charge win may convert to less wall time than its
CPU share. The paired protocol measures exactly that, and the P1-only checkpoint reports it.

**Disposition if the gate is missed.** A 7-9 % result keeps the behaviour-equal changes only with
**explicit user sign-off** at the approval gate: T7 records the primary metric as **not met**, and the
approval message states the measured number. A change that fails behavioural equality or the
regression rule is reverted. `results.md` records the numbers either way; nothing ships on an
unmeasured claim, and no further tuning is attempted inside this plan to chase the number.

## Scope and non-goals

In scope: P1 (batched visit charge), P3b–P3c (descriptor byte check, pooled root reader), P6 (stack
`hints`, skip the inert `sim_cache.clone()`).

Withdrawn after review and by user decision (2026-12-11): **P3a, the mutation-guard fast path.** It
costs ~2 % of query CPU once implemented, but every design that removes the per-query catalog read
also removes detection or authorization the current code performs — a host rewriting
`PRAGMA schema_version` outside defensive mode, and a mid-session authorizer that denies
`sqlite_schema` reads. Both reviewers who examined it blocked it across two rounds, and the user
chose to keep every detector rather than trade them for ~2 %. The design and its probes are recorded
in the [findings](<../2026-12-10-search-performance-findings/findings.md>) and in this plan's history
for a future, separately gated change.

Non-goals: P2 (packed-blob filter channel), P4 (chunked `IN` point reads), P5 (route selection), the
`DistanceCache` activation, removing the `current` join from the rerank query, moving `results` off
the cursor, HNSW changes, and any `unsafe` change to `OperationContext`/`with_store`.

## Task breakdown

Seven tasks, one withdrawn (T3); six active. T5 is serialized after T4 on `diskann_store.rs`, and T6
after T2 where both touch `expand_neighbors` in `diskann_core.rs`. Ordering is about diff overlap and
measurement, not semantic dependency.

### T1 - Baseline artefacts and measurement harness

- **Outcome**: scripts under `build/bench-now/` (gitignored) that (a) build the frozen **baseline**
  Release artifact from HEAD, recording its SHA-256, (b) run the paired A/B protocol of §Success
  criteria, (c) diff ordered rows/errors against the baseline for the behavioural set, and (d) read
  the statement counters. Numbers go to `results.md`; the scripts are reproducible from that file
  alone.
- **Areas**: `build/bench-now/` only; no tracked source.
- **Verification**: the harness reproduces the paired protocol end to end on the unmodified tree and
  reports the baseline cells; the row diff is empty when candidate == baseline.
- **Acceptance**: baseline SHA, cells and counters recorded in `results.md` before any source change.
- **Depends on**: none.

### T2 - Batch the visit charge (P1)

- **Outcome**: `OperationContext::visit_n(n)` charges `n` under **one** lock after a single
  validation, and is **private to the proven-bounded caller** `expand_neighbors` (or bounded at the
  call site by `remaining_visits()/2`). Zero or oversized `n` behave exactly like the equivalent
  sequence of `visit()` calls: the headroom is charged first and a cannot-fit batch fails with the
  same non-charging `SQLITE_TOOBIG` the scalar loop produces. `visit()`, `check()`, the `ACTIVE`
  busy protocol and the thread check are unchanged.
- **Areas**: `vectorlite/src/diskann_core.rs`.
- **Verification**: `cargo test --locked --workspace`, including
  `batched_expand_preserves_sequential_distance_cache_clear_on_full_and_visit_limits` and
  `wrong_thread_stale_tokens_and_reentrancy_fail_closed`; the `diskann_query_counts_test` harness;
  the T1 counter comparison (visits identical).
- **Acceptance**: visit totals and owner-visit identities identical; boundary error queries identical;
  the paired protocol shows the P1-only checkpoint.
- **Depends on**: T1.

### T3 - Withdrawn: mutation-guard cost (P3a)

Dropped by user decision on 2026-12-11 after two review rounds. Recorded so the reasoning is not
re-derived later:

- Every design that removes the per-query ten-table `sqlite_schema` stamp either keeps the read (no
  saving) or changes an observable behaviour class: a host rewriting `PRAGMA schema_version` outside
  defensive mode, and a mid-session authorizer that denies `sqlite_schema` reads (HEAD re-executes the
  catalog statement and fails closed; a warm cache can pass it).
- The most defensible design: cache `(data_version, schema_version, ShadowStamp)` gated on
  `retain && txn_is_clean`, leave the cold path byte-for-byte untouched so `PARTIAL_ADMISSION_MAX_ATTEMPTS == 8`,
  `setup == 8/9` and the `executions` contracts hold without test edits, take both pragma slots on the
  warm path through `held_bytes`, and hand both values to `open_navigation` so it prepares neither.
- Value ~2 % of query CPU; cost two declared divergences plus catalog-statement scrutiny.
- A future attempt needs its own plan, an explicit user risk acceptance, probes that pin both
  divergent outcomes, and `diskann_query_counts.c` in its areas.

### T4 - Descriptor byte-equality check (P3b)

- **Outcome**: canonical descriptor bytes retained on `DiskAnnTable`; the `MAX_DESCRIPTOR_BYTES`
  length check runs **before** the equality short-circuit so the "too large" error class is
  unchanged; byte equality skips parsing; a mismatch goes through the existing validator unchanged
  (accepting any differently-serialized but valid descriptor).
- **Areas**: `vectorlite/src/diskann_store.rs`, `vectorlite/src/diskann_deferred/codec.rs`.
- **Verification**: existing descriptor tests plus three new cases — byte-identical, valid JSON with
  different serialization, invalid JSON.
- **Acceptance**: identical accept/reject outcomes and error messages; no parse on the hot path.
- **Depends on**: T1.

### T5 - Pool the root reader for the exact route (P3c)

- **Outcome**: the exact route's `read_root` reuses a **new Tier-B `QSLOT_ROOT_NODE`** slot
  (`QUERY_SLOTS = 14`) running the existing `graph_node_sql` shape, so `graph_node_row`'s
  `decode_u32_ids` adjacency validation still runs. The vector-only `QSLOT_ROOT_SCORE` shape cannot
  be reused: it would drop those checks.
- **Reuse mechanics** (matching `read_generation`/`read_retired_count`): a warm reuse goes through
  `with_pooled_reader` **after** `trim_to_cap_with_leased` and `exact_nav_cache_cap` have accounted
  for `pool.aggregate() + pool.leased_anchor_bytes() + retained_total + guard.held_bytes()`. That sum
  already counts the resident root slot **once** (it is in `pool.aggregate()`), so the admission test
  credits it back: `live_stmt_bytes - resident_bytes + refreshed <= allowance`, never `live + slot <=
  allowance`. It is not a prohibition on holding an anchor — every warm query checks out its own
  anchor, so a blanket anchor rule would make the task dead code and let the `1 -> 0` assertion pass
  vacuously. A refreshed footprint that no longer fits is served by the taken statement and finalized
  exactly once (`RefusedReuse::ServeThenDiscard`): no second statement is prepared for that read and
  no two root VMs are ever held.
- **Cold room versus the reserve, and Tier-B priority**: a cold prepare may only use
  `allowance - live_stmt_bytes`; `REPREPARE_HEADROOM` is never room (the `head - live - nav_cap`
  remainder is exactly the reserve, because `exact_nav_cache_cap` already subtracted it). The
  statement is staged with `PendingSetupStmts::stage` — **no** pre-step charge to the operation-local
  cursor — so the commit charges it to `tier_b_budget` strictly after the metadata anchor and the
  mutation stamp. A pre-step charge would shrink `tier_b_budget = cursor.remaining` and let the cold
  root displace the anchor (an inversion that can even `evict_tier_b()`); only the pre-step
  `measured bytes <= cold_room` bound remains, as a peak-byte check. The unpooled fallback finalizes
  immediately. Skipped on `count == 0` and on the `fallback` route.
- **Pinned contracts**: `root_score_is_a_distinct_lazy_tier_b_slot`
  (`assert_eq!(QUERY_SLOTS, QSLOT_ROOT_SCORE + 1)`) and
  `exact_route_source_orders_the_root_read_after_the_shrink`, which matches the literal
  `read_root(table, &graph.generation)` source text, both need updating; and
  `PREPARE_LIMIT = 16` in `diskann_query_counts.c` is inspected because converting the transient
  root prepare into a slot moves one prepare from the non-slot extras into the slot set. Any resulting
  delta is declared before re-review, not silently absorbed.
- **Expected accounting delta**: exact-route root prepares go **1 -> 0** on *admitted warm* exact
  queries (one-time prepare instead); total conservation unchanged. This is why the acceptance check
  is conservation-with-declared-deltas, not identity.
- **Areas**: `vectorlite/src/diskann_deferred/query.rs`, `vectorlite/src/diskann_store.rs`.
- **Verification**: a forced transparent reprepare on a taken root VM must be re-measured against the
  **current** exact envelope, not the previous `admitted_cap`, since conservation alone does not
  establish peak-byte safety; that case is a unit test over the fixture host API (real statements,
  scripted MEMUSED/REPREPARE, counted finalizes), because no in-tree unit test can link SQLite and
  drive `knn()` — the exact-route cells of the Python SQL suites cover the end-to-end path.
  A cold admission decline must not prepare the same SQL twice; `cold_room` must equal
  `allowance - live` exactly (the reserve is never room), with
  `owner + nav + live + cold_room + REPREPARE_HEADROOM == cache_bytes`; a reused root must be admitted
  by crediting its own counted bytes (`live + resident <= allowance`, not `live + 2 * resident <=
  allowance`) even while the query holds its own leased anchor. Zero **root** prepares on admitted warm
  exact queries (counter), demonstrated by a **second** ordinary warm exact query — with its own leased
  anchor — hitting the pooled slot rather than the unpooled fallback; a **refused reuse** that is
  finalized exactly once, leaves the slot empty, still returns its row and keeps conservation;
  a **Tier-B priority** source-order check (anchor, stamp, then staged setup readers); conservation
  holds; cold, tight-cap, retention-off, corruption and mixed graph→exact cases; exact-route cells in
  the behavioural set.
- **Acceptance**: conservation with exactly the declared delta; root corruption still fails closed;
  no change on the unfiltered rotating harness (the exact route is not taken there — the plan does not
  expect a win from T5 in the primary metric).
- **Ordering**: T3 is withdrawn, so the only shared-file serialization is with T4 on
  `diskann_store.rs` (T4 first, then T5) — a diff-ordering choice, not a semantic dependency.
- **Depends on**: T1.

### T6 - Small allocation wins (P6)

- **Outcome**: stack `hints: [Option<u64>; 32]` in `score_vectors_batch`, with an explicit fallback
  for `ids.len() > 32` because the hook is a provider-agnostic trait method; skip
  `sim_cache = self.cache.clone()` when the mutation stamp is `None` (the cache is inert).
- **Withdrawn item, corrected rationale**: "skip the O(degree²) duplicate scan for cache-validated
  adjacency" is not already-existing behaviour. The *store* returns a cache hit unvalidated
  ([`query.rs:7231`](<../../vectorlite/src/diskann_deferred/query.rs#L7231>)) and `decode_u32_ids` runs only
  on the SQL path, but `OperationContext::neighbors` re-runs its own duplicate scan on **every** list,
  cached or not ([`diskann_core.rs:468`](<../../vectorlite/src/diskann_core.rs#L468>)). Shipping it would
  need a typed `StoredNeighbors::Validated/Unvalidated` trait return, i.e. trait churn across every
  `GraphStore` implementation, so it is withdrawn for cost, not because it is a no-op. Expected effect
  re-derived from the two surviving items: **~1-1.5 %**.
- **Areas**: `vectorlite/src/diskann_deferred/query.rs`, `vectorlite/src/diskann_core.rs` (`sim_cache`).
- **Verification**: unit tests; cache-on/cache-off equivalence; adjacency corruption tests still fail
  closed on the SQL path; the `Some(stamp)` simulation test unchanged.
- **Acceptance**: identical results; no new `unsafe`.
- **Depends on**: T1. Serialized after T2, which also edits `expand_neighbors` in `diskann_core.rs`.

### T7 - Integration, acceptance and evidence

- **Outcome**: full verification plus the paired A/B table, the behavioural diff, the accounting
  evidence and every deviation in `results.md`; both configurations rebuilt before their own suites,
  with the loaded artifact identified by SHA.
- **Verification**: `cargo fmt --all --check`; `cargo clippy --locked --workspace --all-targets -- -D warnings`;
  `cargo test --locked --workspace`; `cargo test --locked -p vectorlite-sqlite-sys --features abi-check`;
  `ctest --test-dir build/dev` and `build/release`; both Python suites against the freshly built
  library; and a **successful** symbol inspection on Darwin: first assert
  `nm -gU <artifact> > /dev/null` succeeds, then assert `nm -gU <artifact> | grep -c vectorlite_test_`
  prints 0 (note `grep -c` exits 1 when the count is 0, so its exit status is not the assertion).
  `nm -D` is invalid on this host: it exits with "File format has no dynamic symbol table", so feeding
  its failure into a count could pass falsely.
- **Acceptance**: every suite green; primary metric met; regression rule respected; behavioural and
  accounting gates met.
- **Depends on**: T2, T4, T5, T6.

## Round-1 blockers and their disposition

| Reviewer blocker | Disposition in v3 |
|---|---|
| **Sol 1 / GLM 1 / Neon 1** - T3 does not define what `stamp()` returns for `NavIdentity`, `LazyProjection` and `verify`'s fallback | T3 now keeps `capture` as the producer of a **real** `ShadowStamp`, cached by `(schema_version, data_version)` and invalidated on every evict/write boundary, so all three consumers are unchanged |
| **Neon 2** - slot contention on `QSLOT_PRAGMA_SCHEMA_VERSION`, duplicate prepare, `evict_tier_b()` mid-query, and the `PARTIAL_ADMISSION_MAX_ATTEMPTS == 8` / `setup` / `executions` contracts | T3 now specifies a single `schema_version` read handed from capture into `open_navigation`, no guard-owned slot across `knn()`, and a declared counter contract |
| **Sol 2 / Neon 3** - T5 does not specify the slot, the validation shape, or the peak-byte envelope, and breaks two pinned tests | T5 now names `QSLOT_ROOT_NODE` (`QUERY_SLOTS = 14`), the `graph_node_sql` shape that keeps `decode_u32_ids`, staging via `PendingSetupStmts` bounded by `tier_b_budget`/`exact_nav_cache_cap`, skips on `count == 0`/`fallback`, and lists the two tests to update |
| **Sol 3 / Neon 4** - acceptance criteria contradictory ("identical accounting" versus T5/T3 deltas; "CPU or wall"; two-run 10 % band; no exact-route cells) | Accounting is split into invariants versus a declared delta table; one predeclared primary metric (wall p50, five interleaved pairs, 7 % regression rule); exact-route cells and a P1-only checkpoint added |
| **Sol 4 / Neon 4a** - `nm -D` is invalid on Darwin | T7 uses `nm -gU` and requires a successful inspection before asserting zero test symbols (verified on this host: `nm -D` exits 1, `nm -gU` works) |
| **GLM 2** - the P6 adjacency-scan item is already HEAD behaviour | Withdrawn; T6 keeps only the stack `hints` (with an `> 32` fallback) and the inert-`sim_cache` skip, and its expected effect is re-derived at ~1-1.5 % |
| **Sol 3 / Neon 4b** - `exp3.py` called "committed" inside gitignored `build/`; no frozen baseline artifact | T1 keeps scripts gitignored, freezes the baseline Release `vectorlite.dylib` with its SHA, and stores the numbers in `results.md` |
| **Sol 5 / Neon 5** - dependency graph self-contradictory | v2 already corrected it; v3 states it once: no semantic `T5 -> T3` edge, serialized on shared files, T5 listed under T7 |

## Round-2 blockers and their disposition

| Reviewer blocker | Disposition in v5 |
|---|---|
| **Sol r2-1** - a warm stamp cache can skip an authorizer that denies `sqlite_schema`, and the cookie-rewrite loss needs explicit user acceptance | **T3 withdrawn by user decision (2026-12-11)**; the reasoning is preserved in the T3 withdrawal note so it is not re-derived |
| **Sol r2-2** - cache key promises `data_version` but capture reads only `schema_version`; `total_changes` sampling order; HEAD already runs two shadow-stamp steps | Moot with T3 withdrawn |
| **Neon r2-1** - cache key/read mismatch and rollback poisoning | Moot with T3 withdrawn |
| **Neon r2-2** - self-contradictory slot handoff and guaranteed counter breakage | Moot with T3 withdrawn |
| **Sol r2-3 / Neon r2-3** - T5 needs an explicit remaining-byte test, a pre-step reservation versus post-verify admission split, and a non-vacuous warm case | T5 rewritten: explicit remaining-byte comparison, `PendingSetupStmts` charges at commit so bytes are reserved before stepping, a second warm exact query with its own anchor must hit, plus a two-cursor tight-envelope test and the `PREPARE_LIMIT` inspection |
| **Sol r2-4** - what "stay" means at 8 % | Explicit user sign-off at the approval gate; T7 records the primary metric as not met and states the measured number |
| **GLM r2-1** - `Depends on` field contradicted the ordering paragraph | Fixed: T5 depends on T1 and serializes with T4 on `diskann_store.rs` only (T3 is gone) |

## Risks and mitigations

| Risk | Mitigation |
|---|---|
| `visit_n` changes the failure boundary | Private to the one caller whose batch is capped by `remaining_visits()/2`; zero/oversize behave like the scalar loop (charge headroom, then the same non-charging failure); boundary tests must pass unchanged. A batch-boundary failure would be a bug, not a tuning knob — do not narrow the batch as a workaround |
| T5 overlaps live bytes under a tight exact envelope | Explicit remaining-byte admission test (never a blanket anchor prohibition), pre-step reservation plus post-verify admission, unpooled fallback when the cap is tight or retention is off, and a two-cursor tight-envelope test |
| Measurement noise hides or fakes a win | Predeclared primary metric, five interleaved A/B pairs, median of per-pair medians, frozen artifact SHAs, and a predeclared ≥7 % regression rule |
| The 10 % gate is missed | Behaviour-plus-accounting-equal changes stay **only with explicit user sign-off** (7-9 % outcome), the rest are reverted, and `results.md` records the outcome; the plan does not ship on an unmeasured claim |

**Assumptions.** The Debug counters are available for the accounting checks. The rotating harness
represents interactive warm use better than fixed-vector cells. The visit-charge share converts to
elapsed time at roughly the CPU share; T2's checkpoint tests that rather than assuming it.

**Rollback.** Every task is independently revertable. T5 is the only change with a behavioural
surface and is bounded to the exact route; T2 and T6 are internal and T4 is a fast path with a
parse fallback.

## Planning decisions and rejected alternatives

- Scope fixed to P1 + P3 + P6; P2/P4/P5 rejected for this plan (new SQL surface, route policy, recall
  tradeoff).
- **T3 withdrawn by user decision (2026-12-11).** It was kept in scope at the dialogue stage, then
  redesigned twice under review. Every design that removes the per-query catalog read also removes
  detection or authorization the current code performs (cookie rewrite outside defensive mode; a
  mid-session authorizer denying `sqlite_schema`). The user chose to keep every detector rather than
  trade them for ~2 % of query CPU, so the plan ships P1 + T4 + T5 + T6.
- With T3 withdrawn, the only shared-file ordering left is T4 then T5 on `diskann_store.rs`, which is
  a reviewable-diff choice rather than a dependency.
- P6's adjacency-scan item withdrawn for trait-churn cost, **not** because it is absent: the core
  re-validates every list, cached or not (`diskann_core.rs:465`). Skipping it safely needs typed
  `StoredNeighbors` provenance across every `GraphStore` implementation. T6's expected effect
  re-derived at ~1-1.5 %.
- Rejected: `DistanceCache` activation, dropping the rerank `current` join, moving `results` off the
  cursor, and any `unsafe` change to `OperationContext`/`with_store` — each breaks a pinned invariant
  for ≤1 % (see findings §3).

## Initial baseline (2026-12-11)

- HEAD: `faaba326b0f74d71f055f3576acdf1cff62016a2`
- Working tree: `M plans/README.md`, `M vectorlite/ops/CMakeLists.txt`, `?? .cache-tmp/`,
  `?? plans/2026-12-10-search-performance-findings/`, `?? plans/2026-12-11-query-hot-path-batching/`
- Content fingerprints: `plans/README.md` `2d2ce9d3...a2d7`; `vectorlite/ops/CMakeLists.txt`
  `a4e01f23...5bb49`; `findings.md` `dc36ae8f...dcbaf`
- Attribution: `vectorlite/ops/CMakeLists.txt` (GTest/benchmark link-line dedupe) and
  `plans/README.md` (findings row) were written during this engagement at the user's request and are
  **not** in this plan's source scope. `.cache-tmp/` and three `git stash` entries pre-date this
  engagement and must not be touched.
- `build/` is gitignored and holds all fixtures, scripts and profiles.

## Review panel

| Reviewer | Model | Effort | Round 1 verdict |
|---|---|---|---|
| 1 | `github-copilot/gpt-6.2-sol` | xhigh | REVISE r1 (4), REVISE r2 (4: T3 authorizer divergence, T3 key/ordering, T5 bytes, gate wording) |
| 2 | `github-copilot/gemini-4-neon` | xhigh | REVISE r1 (5), REVISE r2 (3: T3 cache key/rollback, T3 slot contract, T5 mechanics) |
| 3 | `opencode-go/glm-5.3` | max | REVISE r1 (2), REVISE r2 (1: `Depends on` field, fixed in v4) |

Same panel for the plan review and the final integrated review.

## Task ledger

Status updates only; the plan content above is v5.1 as approved.

- **User approval:** recorded 2026-12-11 when the user invoked `/review-gated-implementation`
  immediately after the 3/3-APPROVED gate summary.
- **Pre-implementation baseline:** HEAD `faaba32`; fingerprints and file snapshots in
  `build/bench-now/pre-impl/`; frozen baseline artifact
  `build/bench-now/baseline/vectorlite.dylib` (sha256 `3599ddaf…a5d31`).

| Task | Status |
|---|---|
| T1 baseline artefacts and harness | implemented — `ab.py` paired A/B, `probes.py` parity probes, frozen baseline artifact, fingerprints/snapshots |
| T2 visit charge batching | implemented — `visit_n`, one lock per batch, differential boundary tests |
| T4 descriptor byte equality | implemented — canonical bytes retained at open, length check first, parse fallback |
| T6 allocation wins | implemented — stack `hints` with heap fallback, inert `sim_cache` skip |
| T5 pooled root reader | implemented — `QSLOT_ROOT_NODE`, corrected envelope (`cold_room`/`reuse_room`), `ServeThenDiscard` |
| T7 integration and acceptance | implemented — see [results.md](results.md) |

**Completion gate (2026-12-11):** integrated review round 3, **3/3 APPROVED** (Sol, Neon, GLM);
primary metric met at both fixtures (−23.5 % / −15.9 % at L=100), no regression, behavioural parity
across the measured cells and five frozen-baseline parity probes.
| T2 visit charge batching | pending |
| T3 mutation-guard cached stamp | **withdrawn** (user decision, 2026-12-11) |
| T4 descriptor byte equality | pending |
| T5 pooled root reader | pending |
| T6 allocation wins | pending |
| T7 integration and acceptance | pending |

## Open questions

- Verification here is macOS arm64 only; the Linux acceptance cells are not reproducible in this
  environment. The plan therefore gates on behavioural/accounting equality plus a same-host paired
  comparison, and `results.md` must say so.
- T3 remains withdrawn. A future attempt at the mutation-guard cost needs its own plan, an explicit
  user risk acceptance for the two divergences, and the probes recorded in its withdrawal note.
