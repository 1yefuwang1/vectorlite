use super::*;

/// The single query-side SQLite MEMUSED sample.
///
/// Every query sample goes through here so `vectorlite_test_memused_samples`
/// counts exactly the times SQLite is asked for a reader's heap footprint. A
/// retained reader is measured at admission and then only when its REPREPARE
/// counter moved, which is what makes transparent reprepares visible without
/// re-measuring every read.
pub(super) fn measure_statement(statement: &Statement<'_>) -> Option<usize> {
    note_memused_sample();
    statement.memory_used()
}

/// Instrumentation phase of one graph-route operation. It attributes rowid()
/// resolutions to setup, expansion, post-processing or the post-processing tail
/// without changing any charge or result.
#[cfg(debug_assertions)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Phase {
    Setup,
    Traversal,
    PostProcess,
    Final,
}

pub(super) fn unsupported() -> IndexError {
    IndexError::with_code(
        ffi::SQLITE_READONLY as i32,
        "DiskANN published query adapter is read-only",
    )
}

// Explicitly finalize on both success and failure. A primary SQL/read error is
// never replaced by a later cleanup failure. No auxiliary statement escapes.
pub(super) fn finish<T>(statement: Statement<'_>, result: Result<T>) -> Result<T> {
    let cleanup = statement.finish();
    match result {
        Err(error) => Err(error),
        Ok(value) => cleanup.map(|()| value),
    }
}

/// Core's admitted effective search list: override.unwrap_or(search_l).max(k).
pub(super) fn effective_l(
    override_l: Option<usize>,
    search_list_size: usize,
    count: usize,
) -> usize {
    override_l.unwrap_or(search_list_size).max(count)
}

/// Route-aware retained-reader allowance.
///
/// The graph route must leave the whole core floor plus the reprepare headroom
/// for GraphConfig; the exact route has no core admission and only reserves the
/// headroom. The allowance never exceeds MAX_READER_BYTES, and a head budget
/// that cannot cover the reservation yields zero (scalar-only operation).
pub(super) fn reader_allowance(head: usize, floor: Option<usize>) -> usize {
    head.saturating_sub(floor.unwrap_or(0))
        .saturating_sub(REPREPARE_HEADROOM)
        .min(MAX_READER_BYTES)
}

/// The only workspace value handed to GraphConfig.
///
/// Admitted readers and their headroom are subtracted from HEAD's owner head so
/// the copied core allowance and the retained statements stay disjoint. With no
/// admitted reader the operation runs HEAD's scalar path, so HEAD's exact value
/// is passed and no headroom is withheld (preserving every HEAD admission
/// outcome at every cache_bytes).
pub(super) fn core_bytes(head: usize, admitted: usize) -> usize {
    if admitted == 0 {
        head
    } else {
        head.saturating_sub(admitted)
            .saturating_sub(REPREPARE_HEADROOM)
    }
}

/// Shared exact-stream body for the retained reader, the staged lazy reader and
/// HEAD's transient fallback.
#[allow(clippy::too_many_arguments)]
pub(super) fn exact_stream(
    table: &DiskAnnTable,
    generation: &Generation,
    budget: &mut Budget,
    decode: &mut Vec<f32>,
    statement: &mut Statement<'static>,
    query: &[f32],
    k: usize,
    rowid: Option<u64>,
    results: &mut Vec<SearchResult>,
) -> Result<()> {
    reset_reader(statement)?;
    match rowid {
        // Point stream: generation_id plus the exact public rowid probe.
        Some(rowid) => {
            statement.bind_i64(1, checked_id(generation.generation_id)?)?;
            statement.bind_i64(2, checked_id(rowid)?)?;
        }
        // Unfiltered stream: the whole packed generation key range, so the
        // plan is one INTEGER PRIMARY KEY range seek with no ORDER BY sorter
        // and a forged row above `total_count` still reaches `exact_identity`.
        None => {
            let (low, high) = gen_key_bounds(generation.generation_id)?;
            statement.bind_i64(1, low)?;
            statement.bind_i64(2, high)?;
        }
    }
    // Charge point misses too: a huge IN set cannot evade the visit bound.
    if rowid.is_some() {
        budget.visit()?;
    }
    let mut count = 0usize;
    while statement.step()? == Step::Row {
        if rowid.is_none() {
            budget.visit()?;
        }
        count += 1;
        if count
            > usize::try_from(generation.eligible_count)
                .map_err(|_| too_big("DiskANN eligible population overflow"))?
            || (rowid.is_some() && count > 1)
        {
            return Err(corrupt("DiskANN eligible count/rowid uniqueness mismatch"));
        }
        let (_, label) = exact_identity(generation, statement)?;
        check_blob(statement, 6, 7, table.vector_bytes(), "query vector")?;
        let metric = table.space().distance_type;
        let dimension = table.space().dim;
        let mut distance = 0.0;
        statement.with_column_blob(7, |bytes| {
            with_decoded_vector(bytes, dimension, decode, &mut |vector| {
                let vector = vector
                    .validate(dimension)
                    .map_err(|_| corrupt("DiskANN eligible vector invalid"))?;
                distance = score(metric, query, vector)?;
                Ok(())
            })
        })?;
        insert_best(results, SearchResult::new(distance, label), k);
    }
    if rowid.is_none() && count as u64 != generation.eligible_count {
        return Err(corrupt("DiskANN published eligible count mismatch"));
    }
    Ok(())
}

/// How one checked-out read-only query statement leaves the operation (D3.2).
///
/// The `query_stmt_retained` gauge counts a statement from the moment it is
/// admitted until it is actually finalized. A statement taken out of
/// `QueryStatements` therefore still holds exactly one credit: it may only
/// leave through `put()` (`Return`) or through
/// `QueryStatements::discard_taken()` (`Discard`). A statement this operation
/// prepared itself was never admitted and is finalized directly (`Finish`),
/// with no gauge change. Every path that abandons a checked-out reader resolves
/// it through this decision, so a failed read, a declined commit and a rejected
/// slot return can never leak a credit.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum PooledExit {
    /// It goes back into the slot it came from; the gauge credit stays.
    Return,
    /// It is finalized through the pool; exactly one credit leaves the gauge.
    Discard,
    /// It was never admitted; finalizing it never touches the gauge.
    Finish,
}

/// Resolves one checked-out statement's exit path.
///
/// `slot_free` is only consulted for a pooled statement: a rejection that
/// cannot be routed through `discard_taken` (an unexpectedly occupied slot,
/// an abandoned read) must still release the credit.
pub(super) fn pooled_exit(pooled: bool, slot_free: bool) -> PooledExit {
    match (pooled, slot_free) {
        (false, _) => PooledExit::Finish,
        (true, true) => PooledExit::Return,
        (true, false) => PooledExit::Discard,
    }
}

/// Operation-local staging for freshly prepared Tier-B statements (D3.3).
///
/// A statement prepared before the two-tier split cannot be admitted yet: the
/// `tier_b_budget` and `admitted_cap` it must respect are only known after the
/// Tier-A readers, the carry and the navigation cache's slice are decided. It is
/// therefore held here, finalized with zero gauge change on every early exit, and
/// offered into the pool strictly inside `tier_b_budget` after `guard.verify`.
pub(super) struct PendingSetup {
    pub(super) slot: usize,
    pub(super) statement: Option<Statement<'static>>,
    pub(super) bytes: usize,
    pub(super) reprepares: i32,
}

#[derive(Default)]
pub(super) struct PendingSetupStmts {
    pub(super) items: Vec<PendingSetup>,
}

impl PendingSetupStmts {
    pub(super) fn new() -> Self {
        Self { items: Vec::new() }
    }
    /// Stages one freshly prepared statement and its MEMUSED measurement.
    ///
    /// Staging reserves nothing: `commit` is the only place a staged statement is
    /// charged, so the Tier-B budget keeps its strict priority order (metadata
    /// anchor, mutation stamp, then these setup/pragma/root statements) and a
    /// lower-priority reader can never displace a higher-priority one.
    pub(super) fn stage(&mut self, slot: usize, statement: Statement<'static>, bytes: usize) {
        self.items.push(PendingSetup {
            slot,
            reprepares: statement.reprepares(),
            statement: Some(statement),
            bytes,
        });
    }
    /// Finalizes every staged statement. A staged statement was never admitted,
    /// so this never touches the retained gauge.
    pub(super) fn finish_all(&mut self) {
        for item in &mut self.items {
            if let Some(statement) = item.statement.take() {
                let _ = statement.finish();
            }
        }
        self.items.clear();
    }
    /// Offers each staged statement inside `cursor` and admits it within the
    /// pool's `admitted_cap`, finalizing anything that does not fit (D3.3 P5).
    pub(super) fn commit(&mut self, pool: &mut QueryStatements, cursor: &mut ReaderAllowance) {
        for mut item in self.items.drain(..) {
            let Some(statement) = item.statement else {
                continue;
            };
            // A transparent reprepare during the read can move the compiled
            // footprint after the admission sample. Re-measure it here so the
            // retained record carries the counter and bytes it will be reused
            // with; an unmeasurable statement is finalized instead.
            let current = statement.reprepares();
            if current != item.reprepares {
                let Some(bytes) = statement.memory_used() else {
                    let _ = statement.finish();
                    continue;
                };
                item.bytes = bytes;
                item.reprepares = current;
            }
            if cursor.offer_non_closing(Some(item.bytes)).is_none() {
                let _ = statement.finish();
                continue;
            }
            let retained = RetainedQueryStmt {
                statement,
                bytes: item.bytes,
                reprepares: item.reprepares,
            };
            if pool.try_admit_within_cap(item.slot, retained) {
                note_query_stmt_miss();
            }
        }
    }
}

/// The pre-`open_navigation` disjoint split between the Tier-B statement budget
/// and the navigation-cache slice (D3.3 P4).
///
/// The two slices can never overlap: on a normal budget the whole remaining
/// Tier-A allowance is reserved for Tier-B statements first and only the true
/// surplus is handed to `NavCache`; on a tight budget Tier-B is closed entirely
/// and `NavCache` receives all of the surplus.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct TierSplit {
    /// Bytes the six setup/pragma statements may retain.
    pub(super) tier_b_budget: usize,
    /// Bytes handed to the navigation cache.
    pub(super) nav_surplus: usize,
    /// Bytes the split reserved away from the navigation cache for Tier-B
    /// statements, the mutation stamp checked out for this operation and any
    /// anchor a concurrent cursor still holds.
    pub(super) reserved: usize,
    /// The same reservation without the operation-local mutation stamp: on
    /// `NavRoute::Local` only statements that survive the operation occupy the
    /// copied core allowance, and a transient stamp is finalized instead.
    pub(super) core_reserved: usize,
    /// Exact ceiling admitted Tier-A plus Tier-B statements may occupy.
    pub(super) admitted_cap: usize,
    /// Whether the tight branch was taken.
    pub(super) tight: bool,
}

pub(super) fn two_tier_split(
    raw_surplus: usize,
    remaining: usize,
    leased: usize,
    held: usize,
    tier_a_bytes: usize,
) -> TierSplit {
    // The mutation stamp is checked out for the whole operation, so the cache
    // slice must never overlap it; the core allowance only has to answer for the
    // statements that survive, which is exactly `tier_b_budget`.
    let live = leased.saturating_add(held);
    if raw_surplus >= 2 * remaining {
        // Normal budget: reserve the whole remaining Tier-A allowance for the
        // setup/pragma statements before the navigation cache sees anything. A
        // concurrent cursor's leased anchor is part of that reservation, so the
        // cache can never overlap it either.
        let reserved = remaining.max(live);
        TierSplit {
            tier_b_budget: remaining,
            nav_surplus: raw_surplus.saturating_sub(reserved),
            reserved,
            core_reserved: remaining.max(leased),
            admitted_cap: tier_a_bytes.saturating_add(remaining),
            tight: false,
        }
    } else {
        // Tight budget: no statement may be retained at all, so the navigation
        // cache receives every surplus byte the leased anchor does not occupy.
        TierSplit {
            tier_b_budget: 0,
            nav_surplus: raw_surplus.saturating_sub(live),
            reserved: live,
            core_reserved: leased,
            admitted_cap: tier_a_bytes,
            tight: true,
        }
    }
}

/// The one owner-visit window a lazy projection is admitted against (D1.3).
///
/// The check runs before the first projected row leaves SQLite, so an exhausted
/// `max_visits` budget fails with `SQLITE_TOOBIG` and zero rows emitted instead
/// of producing a partial result set.
pub(super) fn lazy_admit_projection(lazy: &mut LazyProjection, outstanding: usize) -> Result<()> {
    if lazy.current_verified_in_filter || lazy.projection_admitted {
        return Ok(());
    }
    if lazy.remaining_visits < outstanding {
        return Err(too_big("DiskANN query exceeded max_visits"));
    }
    lazy.projection_admitted = true;
    Ok(())
}

/// Charges one lazily resolved projection visit and republishes the live total.
pub(super) fn lazy_charge_projection_visit(lazy: &mut LazyProjection) {
    lazy.remaining_visits = lazy.remaining_visits.saturating_sub(1);
    lazy.total_visits_so_far = lazy.total_visits_so_far.saturating_add(1);
    record_owner_visits(lazy.total_visits_so_far);
}

/// The single-row repeat cache answer, so a second `COL_VECTOR` reference on the
/// same row executes no SQL and charges no second visit.
pub(super) fn lazy_cached_row(lazy: &LazyProjection, current: usize) -> Option<&[u8]> {
    match &lazy.cached_row {
        Some((row, bytes)) if *row == current => Some(bytes),
        _ => None,
    }
}

/// Runs one read on the retained slot for `shape`.
///
/// Returns `None` when retention is off or no slot was retained, so the caller
/// takes the operation-local prepare path. A completed read goes straight back
/// into its slot (gauge unchanged); a failed one is finalized exactly once.
pub(super) fn pooled_read<T>(
    table: &DiskAnnTable,
    retain: bool,
    shape: ReaderShape,
    read: impl FnOnce(&mut Statement<'static>) -> Result<T>,
) -> Option<Result<T>> {
    if !retain {
        return None;
    }
    let slot = shape.slot()?;
    let mut retained = take_pooled(table, slot)?;
    match read(&mut retained.statement) {
        Ok(value) => {
            table.query_statements().put(slot, retained);
            Some(Ok(value))
        }
        Err(error) => {
            table.query_statements().discard_taken(retained);
            Some(Err(error))
        }
    }
}

/// Prepares one reader shape, honoring the Debug-only forced-failure hook.
///
/// A forced failure is a real prepare dispatch with invalid SQL, so the attempt
/// counter sees it while the successful-prepare counter does not, and the shape
/// silently falls back to the scalar path exactly like any other admission
/// prepare failure.
pub(super) fn prepare_reader_sql(
    table: &DiskAnnTable,
    shape: ReaderShape,
    sql: &str,
) -> Result<Statement<'static>> {
    if take_failed_reader_prepare(shape) {
        return table
            .connection()
            .prepare(&format!("{sql} forced_reader_prepare_failure"));
    }
    table.connection().prepare(sql)
}

/// The outcome of one reprepare-gated MEMUSED re-measure of a retained reader.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum ReprepareSample {
    /// The REPREPARE counter did not move: keep the admission-time measurement.
    Unchanged,
    /// The program was rebuilt and is still measurable at `bytes`.
    Measured(usize),
    /// The program was rebuilt and SQLite no longer measures it. The slot leaves
    /// the gauge and the read continues - on the operation-local scalar prepare
    /// for a `RefusedReuse::ReturnSlot` caller, or on the taken statement itself
    /// for `RefusedReuse::ServeThenDiscard`: an unmeasurable reader is an
    /// accounting event, never a query error (matching `take_pooled` and
    /// `doc/diskann.md`).
    Unmeasurable,
}

/// Samples one reused retained reader, re-measuring only after a reprepare.
pub(super) fn reprepare_sample(
    last: i32,
    current: i32,
    measure: impl FnOnce() -> Option<usize>,
) -> ReprepareSample {
    if !should_remeasure(last, current) {
        return ReprepareSample::Unchanged;
    }
    match measure() {
        Some(bytes) => ReprepareSample::Measured(bytes),
        None => ReprepareSample::Unmeasurable,
    }
}

/// Takes one retained slot for this operation, re-measuring it only after a
/// transparent reprepare.
///
/// Returns `None` when the slot is empty or the statement became unmeasurable
/// (in which case the slot is finalized and leaves the gauge at once, and the
/// caller serves the read from its transient scalar prepare).
pub(super) fn take_pooled(table: &DiskAnnTable, slot: usize) -> Option<RetainedQueryStmt> {
    let mut retained = table.query_statements().take(slot)?;
    note_query_stmt_hit();
    let current = retained.statement.reprepares();
    match reprepare_sample(retained.reprepares, current, || {
        measure_statement(&retained.statement)
    }) {
        ReprepareSample::Unchanged => {}
        ReprepareSample::Measured(bytes) => {
            retained.bytes = bytes;
            retained.reprepares = current;
        }
        ReprepareSample::Unmeasurable => {
            table.query_statements().discard_taken(retained);
            return None;
        }
    }
    Some(retained)
}

/// One lazy route reader prepared during this operation and not yet offered to
/// `QueryStatements` (D3.3 Priority 5 staging).
///
/// The pool's `admitted_cap` stays closed for the whole traversal, so a cold
/// lazy reader lives here: it is reused operation-locally, and only
/// `commit_query_statements` may admit it, after `guard.verify()` succeeded. It
/// therefore never touches `query_stmt_retained` before the operation proved its
/// snapshot.
pub(super) struct StagedReader {
    pub(super) slot: usize,
    pub(super) statement: Option<Statement<'static>>,
    /// MEMUSED at the cold prepare; the commit admits exactly this measurement.
    pub(super) bytes: usize,
    pub(super) reprepares: i32,
}

/// Runs one lazy route read on the operation-local staged statement for `slot`.
///
/// Returns `None` when retention is off or the cold prepare failed, so the
/// caller serves the read from its transient prepare/finalize path. A reused
/// staged statement costs zero prepares, zero MEMUSED samples and zero gauge
/// changes; a cold one is prepared and measured exactly once.
pub(super) fn staged_read<T>(
    staged: &mut Vec<StagedReader>,
    retain: bool,
    slot: usize,
    prepare: impl FnOnce() -> Option<Statement<'static>>,
    read: impl FnOnce(&mut Statement<'static>) -> Result<T>,
) -> Option<Result<T>> {
    if !retain {
        return None;
    }
    if let Some(entry) = staged.iter_mut().find(|entry| entry.slot == slot) {
        let statement = entry.statement.as_mut()?;
        return Some(read(statement));
    }
    let mut statement = prepare()?;
    let Some(bytes) = measure_statement(&statement) else {
        let _ = statement.finish();
        return None;
    };
    let reprepares = statement.reprepares();
    match read(&mut statement) {
        Ok(value) => {
            staged.push(StagedReader {
                slot,
                statement: Some(statement),
                bytes,
                reprepares,
            });
            Some(Ok(value))
        }
        Err(error) => {
            let _ = statement.finish();
            Some(Err(error))
        }
    }
}

/// Which commit stage one staged reader belongs to (D3.3 Priority 5 order).
///
/// `TierA` precedes `TierB` so a tight statement budget can only ever decline
/// the Tier-B slots: `RerankPoint`/`NodeIdentity` and the lazy Tier-A readers are
/// committed first, inside `admitted_cap`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(super) enum CommitStage {
    TierA,
    TierB,
}

/// Classifies one staged slot by its commit stage.
pub(super) fn commit_stage(slot: usize) -> CommitStage {
    if slot < QUERY_TIER_A_SLOTS {
        CommitStage::TierA
    } else {
        CommitStage::TierB
    }
}

/// Whether `tier_b_budget` can admit anything at all in that stage.
///
/// A zero Tier-B budget (the tight branch) declines every Tier-B slot, including
/// `QSLOT_ROOT_SCORE` and the exact route's `QSLOT_ROOT_NODE`; a Tier-A
/// commitment is never gated on it.
pub(super) fn commit_admits(stage: CommitStage, tier_b_budget: usize) -> bool {
    match stage {
        CommitStage::TierA => true,
        CommitStage::TierB => tier_b_budget > 0,
    }
}

/// Finalizes every staged lazy reader that was not admitted.
///
/// A staged reader was never admitted, so this never touches the retained
/// gauge: it is the operation's own transient cleanup.
pub(super) fn finalize_staged(staged: &mut Vec<StagedReader>) {
    for entry in staged.drain(..) {
        if let Some(statement) = entry.statement {
            let _ = statement.finish();
        }
    }
}

/// One `QSLOT_CURRENT_VERIFY` pass: one charged owner visit and one vector-less
/// point read per accepted row (D1.2).
///
/// The check proves the row still resolves through `current` for this exact
/// generation, so D10's corruption rows fail closed on every route even when the
/// traversal shape never joined `diskann_current` and no vector is projected.
pub(super) fn current_verify_pass(
    generation: &Generation,
    budget: &mut Budget,
    statement: &mut Statement<'static>,
    results: &[SearchResult],
) -> Result<()> {
    for result in results {
        budget.visit()?;
        reset_reader(statement)?;
        statement.bind_i64(1, checked_id(generation.generation_id)?)?;
        statement.bind_i64(2, checked_id(result.rowid)?)?;
        if statement.step()? != Step::Row {
            return Err(corrupt("DiskANN accepted immutable projection missing"));
        }
        exact_identity(generation, statement)?;
        if statement.step()? != Step::Done {
            return Err(corrupt("DiskANN accepted rowid not unique"));
        }
    }
    Ok(())
}

/// Sequential, priority-ordered reader admission.
///
/// A shape whose measurement is unavailable (prepare failure or unavailable
/// MEMUSED) is silently scalar-only and does not end admission. The first shape
/// whose measured size does not fit ends admission: lower-priority shapes are not
/// prepared, keeping "unused shapes are never prepared" true.
#[derive(Debug)]
pub(super) struct ReaderAllowance {
    pub(super) remaining: usize,
    pub(super) closed: bool,
}
impl ReaderAllowance {
    pub(super) fn new(allowance: usize) -> Self {
        Self {
            remaining: allowance,
            closed: false,
        }
    }
    /// Whether admission has ended, so no lower-priority shape may be prepared.
    pub(super) fn closed(&self) -> bool {
        self.closed
    }
    /// Returns the measured bytes when the offered shape is admitted.
    pub(super) fn offer(&mut self, measured: Option<usize>) -> Option<usize> {
        if self.closed {
            return None;
        }
        match measured {
            None => None,
            Some(bytes) if bytes <= self.remaining => {
                self.remaining -= bytes;
                Some(bytes)
            }
            Some(_) => {
                self.closed = true;
                None
            }
        }
    }
    /// Offers the operation's last, lowest-value shape (the carry).
    ///
    /// A non-fitting measurement declines WITHOUT closing admission, so the
    /// carry's size (which grows with the effective search list) can never end
    /// admission for anything prepared after it. A declined or already closed
    /// cursor simply keeps the shape disabled for this operation.
    pub(super) fn offer_non_closing(&mut self, measured: Option<usize>) -> Option<usize> {
        if self.closed {
            return None;
        }
        let bytes = measured?;
        if bytes > self.remaining {
            return None;
        }
        self.remaining -= bytes;
        Some(bytes)
    }
}

/// One reused read statement shape, in admission priority order.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum ReaderShape {
    /// Single-table published node: identity columns plus neighbors, no vector.
    NodeExpand,
    /// One node-key seek plus the canonical entries row and the `current` row it
    /// serves: the published identity, the entries interval columns, the current
    /// entry id and the canonical vector. It serves both the quantized top-R exact
    /// rerank and `quantization=none` exact FP32 scoring. The frozen root's
    /// node-row payload is not one of these shapes: the exact route keeps it in
    /// its own Tier-B `QSLOT_ROOT_NODE` slot, which validates adjacency.
    RerankPoint,
    /// Single-table published node: identity columns only.
    NodeIdentity,
    /// Indexed two-table eligible stream without a point filter.
    ExactUnfiltered,
    /// Indexed two-table point shape shared by point probes, IN probes and
    /// accepted-row projection.
    ExactPoint,
}
impl ReaderShape {
    pub(super) const ALL: [Self; READER_SHAPES] = [
        Self::NodeExpand,
        Self::RerankPoint,
        Self::NodeIdentity,
        Self::ExactUnfiltered,
        Self::ExactPoint,
    ];
    pub(super) fn index(self) -> usize {
        self as usize
    }
    /// The retained query-statement slot this shape occupies (D3.2).
    pub(super) fn slot(self) -> Option<usize> {
        match self {
            Self::NodeExpand => Some(QSLOT_NODE_EXPAND),
            Self::RerankPoint => Some(QSLOT_RERANK_POINT),
            Self::NodeIdentity => Some(QSLOT_NODE_IDENTITY),
            Self::ExactUnfiltered => Some(QSLOT_EXACT_UNFILTERED),
            Self::ExactPoint => Some(QSLOT_EXACT_POINT),
        }
    }
    /// Debug-only hook bit selecting this shape.
    #[cfg(debug_assertions)]
    pub(super) fn mask(self) -> u64 {
        1u64 << self.index()
    }
    /// SQL text for this shape under one published generation. None means the
    /// shape cannot be represented for this generation, which silently keeps it
    /// on the scalar path.
    ///
    /// Both generation-dependent shapes (the adjacency bound and the Slot 1
    /// point form) must be prepared from `generation.build`, never from the
    /// table declaration, so a retained reader always matches the graph it reads.
    pub(super) fn sql(self, table: &DiskAnnTable, generation: &Generation) -> Option<String> {
        match self {
            Self::NodeExpand => node_expand_sql(table, generation.build.physical_degree()),
            // Slot 1 is one shape with two generation-dependent forms:
            // NodeScore for quantization=none, RerankPoint otherwise.
            Self::RerankPoint => Some(point_sql(table, generation.build.quantization)),
            Self::NodeIdentity => Some(node_identity_sql(table)),
            Self::ExactUnfiltered => Some(exact_sql(table, false, true)),
            Self::ExactPoint => Some(exact_sql(table, true, true)),
        }
    }
}

/// Route's reader shapes in admission priority order; shapes never repeat.
#[derive(Clone, Copy, Debug)]
pub(super) struct ReaderPlan {
    pub(super) shapes: [ReaderShape; READER_SHAPES],
    pub(super) len: usize,
}
impl ReaderPlan {
    pub(super) fn new() -> Self {
        Self {
            shapes: [ReaderShape::NodeExpand; READER_SHAPES],
            len: 0,
        }
    }
    pub(super) fn push(&mut self, shape: ReaderShape) {
        if self.len < READER_SHAPES && !self.as_slice().contains(&shape) {
            self.shapes[self.len] = shape;
            self.len += 1;
        }
    }
    pub(super) fn as_slice(&self) -> &[ReaderShape] {
        &self.shapes[..self.len]
    }
}

/// Shapes used by a graph-route search, highest expected value first (D2).
///
/// The plan is deliberately minimal: the exact stream reader (`ExactUnfiltered`)
/// is never prepared for a graph query (it is admitted only on the exact route
/// or lazily inside the shortfall fallback), the point reader is only planned for
/// a rowid filter (projection is lazy and never needs it), and `NodeExpand` is
/// deferred until the first adjacency miss so a warm navigation cache pays zero
/// expansion prepares.
pub(super) fn graph_reader_plan(filter: &SearchFilter<'_>, project: bool) -> ReaderPlan {
    let _ = project;
    let mut plan = ReaderPlan::new();
    plan.push(ReaderShape::RerankPoint);
    plan.push(ReaderShape::NodeIdentity);
    if matches!(filter, SearchFilter::Equals(_) | SearchFilter::In(_)) {
        plan.push(ReaderShape::ExactPoint);
    }
    plan
}

/// Shapes used by an exact route. There is no core call, so exactly one stream
/// shape is always needed; projection reuses the point shape.
pub(super) fn exact_reader_plan(filter: &SearchFilter<'_>, project: bool) -> ReaderPlan {
    let mut plan = ReaderPlan::new();
    match filter {
        SearchFilter::None => {
            plan.push(ReaderShape::ExactUnfiltered);
            if project {
                plan.push(ReaderShape::ExactPoint);
            }
        }
        SearchFilter::Equals(_) | SearchFilter::In(_) => plan.push(ReaderShape::ExactPoint),
    }
    plan
}

/// Deterministic demotion order: largest retained measurement first, ties by
/// shape priority. None entries are not retained and are skipped.
pub(super) fn demotion_order(measured: &[Option<usize>]) -> Vec<usize> {
    let mut order: Vec<usize> = (0..measured.len())
        .filter(|&index| measured[index].is_some())
        .collect();
    order.sort_by(|&a, &b| {
        measured[b]
            .unwrap_or(0)
            .cmp(&measured[a].unwrap_or(0))
            .then(a.cmp(&b))
    });
    order
}

/// Whether retained-reader growth has left the admitted envelope by more than the
/// reprepare headroom, which triggers mark-and-drain demotion.
pub(super) fn demotion_needed(high_water: usize, admitted_total: usize) -> bool {
    high_water > admitted_total.saturating_add(REPREPARE_HEADROOM)
}

/// Whether a retained reader must be re-measured before this read.
///
/// SQLite rebuilds a prepared program transparently after DDL and leaves the
/// admission-time MEMUSED stale. Its REPREPARE counter is the only signal that
/// the compiled program moved, so an unmoved counter never re-samples and a
/// moved one re-measures exactly once per movement.
pub(super) fn should_remeasure(last: i32, current: i32) -> bool {
    last != current
}

/// Per-operation reused readers. Every retained statement is finalized before
/// knn returns; a shape falls back to HEAD's scalar prepare/finalize path once
/// it is not retained (never admitted, or demoted).
pub(super) struct Readers {
    pub(super) statements: [Option<Statement<'static>>; READER_SHAPES],
    /// Latest MEMUSED for each retained shape (None when not retained).
    pub(super) measurements: [Option<usize>; READER_SHAPES],
    /// REPREPARE counter sampled with the retained measurement. `i32::MIN` is
    /// the never-measured sentinel, so even a first read from counter zero
    /// re-measures once and every finalized slot starts over.
    pub(super) reprepares: [i32; READER_SHAPES],
    /// True for a shape whose statement was taken from the retained pool, so the
    /// commit step puts it back instead of trying to admit it again.
    pub(super) pooled: [bool; READER_SHAPES],
    /// Sum of the admission measurements for the retained shapes.
    pub(super) retained_total: usize,
    /// Non-demotable admitted bytes (the retired-set shape). The load statement
    /// itself drains and finalizes, but its measured bytes and the owned id set
    /// stay recorded so demotion and the copied core allowance never forget them.
    pub(super) pinned_total: usize,
    /// Highest retained aggregate observed since the last demotion.
    pub(super) high_water: usize,
    /// One-shot Debug demotion request captured at operation start; always false
    /// in release builds and never read while a reader is on a row.
    pub(super) force_demote: bool,
    /// Whether any reader was demoted (or `force_demote` fired) during this
    /// operation. A demoted operation never commits its readers back (D3.3).
    pub(super) demoted: bool,
    /// Statements that came from the retained pool and were finalized here
    /// (demotion, an unmeasurable reprepare or a failed operation). The pool owns
    /// their gauge credit, so the graph drains this list and discards them
    /// through `QueryStatements::discard_taken` exactly once.
    pub(super) obsolete: Vec<RetainedQueryStmt>,
}
impl Readers {
    pub(super) fn new() -> Self {
        Self {
            statements: std::array::from_fn(|_| None),
            measurements: [None; READER_SHAPES],
            reprepares: [i32::MIN; READER_SHAPES],
            pooled: [false; READER_SHAPES],
            retained_total: 0,
            pinned_total: 0,
            high_water: 0,
            force_demote: false,
            demoted: false,
            obsolete: Vec::new(),
        }
    }
    /// Captures the one-shot Debug demotion request for this operation, so the
    /// next query after the hook deterministically exercises demotion once.
    pub(super) fn arm_force_demote(&mut self, force: bool) {
        self.force_demote = force;
    }
    /// Takes the retained statement for one logical read. The slot stays empty
    /// until the read has drained to Done and the statement is restored, so a
    /// partially consumed reader can never be handed out twice.
    pub(super) fn take(&mut self, shape: ReaderShape) -> Option<Statement<'static>> {
        self.statements[shape.index()].take()
    }
    pub(super) fn restore(&mut self, shape: ReaderShape, statement: Statement<'static>) {
        self.statements[shape.index()] = Some(statement);
    }
    pub(super) fn retain(
        &mut self,
        shape: ReaderShape,
        statement: Statement<'static>,
        bytes: usize,
    ) {
        self.retain_with_origin(shape, statement, bytes, false);
    }
    /// Retains a shape whose statement was taken from the retained pool.
    pub(super) fn retain_retained(
        &mut self,
        shape: ReaderShape,
        statement: Statement<'static>,
        bytes: usize,
    ) {
        self.retain_with_origin(shape, statement, bytes, true);
    }
    pub(super) fn retain_with_origin(
        &mut self,
        shape: ReaderShape,
        statement: Statement<'static>,
        bytes: usize,
        pooled: bool,
    ) {
        let index = shape.index();
        // The REPREPARE counter sampled with the measurement is the only signal
        // that SQLite may have rebuilt this program behind our back.
        self.reprepares[index] = statement.reprepares();
        self.statements[index] = Some(statement);
        self.measurements[index] = Some(bytes);
        self.pooled[index] = pooled;
        self.retained_total = self.retained_total.saturating_add(bytes);
        self.high_water = self.retained_total;
    }
    /// Clears one checked-out shape's bookkeeping and reports what it held.
    ///
    /// A failed read holds the statement outside the slot table: `take()` already
    /// emptied `statements[index]`, so `finish_all` can never see it. This is
    /// therefore the only place its pooled origin and measurement can be
    /// recovered before the gauge release (D3.2).
    pub(super) fn abandon(&mut self, shape: ReaderShape) -> (Option<usize>, bool) {
        let index = shape.index();
        let bytes = self.measurements[index];
        let pooled = self.pooled[index];
        self.measurements[index] = None;
        self.reprepares[index] = i32::MIN;
        self.pooled[index] = false;
        (bytes, pooled)
    }
    /// Moves every still-admitted reader out for the post-verify commit.
    ///
    /// Returns an empty set when this operation demoted a reader: a demoted
    /// operation proved its statement envelope no longer holds, so nothing about
    /// it may be retained. The statements handed out keep their exact
    /// measurement and pooled origin, and the caller either puts them back or
    /// admits them within `admitted_cap`.
    pub(super) fn survivors(&mut self) -> Vec<(ReaderShape, Statement<'static>, usize, i32, bool)> {
        let mut survivors = Vec::new();
        if !self.demoted {
            for shape in ReaderShape::ALL {
                let index = shape.index();
                if let (Some(statement), Some(bytes)) =
                    (self.statements[index].take(), self.measurements[index])
                {
                    survivors.push((
                        shape,
                        statement,
                        bytes,
                        self.reprepares[index],
                        self.pooled[index],
                    ));
                }
            }
        }
        self.demote_all();
        survivors
    }
    /// Whether any retained-pool gauge credit is still waiting to be released.
    pub(super) fn has_obsolete(&self) -> bool {
        !self.obsolete.is_empty()
    }
    /// Records a non-demotable admitted shape (the retired-set load).
    pub(super) fn pin(&mut self, bytes: usize) {
        self.pinned_total = self.pinned_total.saturating_add(bytes);
    }
    /// Every admitted byte: pinned shapes plus the retained reader set.
    pub(super) fn admitted_total(&self) -> usize {
        self.retained_total.saturating_add(self.pinned_total)
    }
    /// Non-demotable bytes only, for admission arithmetic tests.
    #[cfg(test)]
    pub(super) fn pinned_total(&self) -> usize {
        self.pinned_total
    }
    /// Summed retained measurements in shape order.
    ///
    /// A retained shape is exactly one with a recorded measurement: `retain`
    /// records both and `finalize` clears both. `note_read` lifts the statement
    /// out of its slot while it samples, but keeps the measurement, so the shape
    /// stays in the demotion arithmetic until the sample decides its fate.
    pub(super) fn aggregate(&self) -> usize {
        ReaderShape::ALL
            .iter()
            .map(|shape| self.measurements[shape.index()].unwrap_or(0))
            .sum()
    }
    /// Samples the reader that just completed and demotes largest-first once the
    /// retained aggregate outgrows the admission envelope. Called only after the
    /// read drained to Done, so finalization never happens on a live row.
    ///
    /// The statement is lifted out of its slot for the sample so the `measure`
    /// closure can borrow it while the reader bookkeeping is mutated; it goes back
    /// unless the sample (or a demotion it triggers) finalized the shape.
    pub(super) fn note_read(&mut self, shape: ReaderShape) {
        let index = shape.index();
        let Some(statement) = self.statements[index].take() else {
            return;
        };
        // Capture the pooled origin and the admission measurement before the
        // sample: a demotion inside `apply_read_sample` clears both, and this
        // statement is outside the slot table, so nothing else can release its
        // `query_stmt_retained` credit (D3.2).
        let pooled = self.pooled[index];
        let bytes = self.measurements[index].unwrap_or(0);
        let current = statement.reprepares();
        self.apply_read_sample(shape, current, || measure_statement(&statement));
        if self.measurements[index].is_some() {
            self.statements[index] = Some(statement);
        } else if pooled {
            self.obsolete.push(RetainedQueryStmt {
                statement,
                bytes,
                reprepares: i32::MIN,
            });
        } else {
            let _ = statement.finish();
        }
    }
    /// Applies one post-read MEMUSED sample, then today's demotion policy.
    ///
    /// A reader whose REPREPARE counter is unchanged keeps its admission-time
    /// measurement and is never re-sampled. When the counter moved, the sample is
    /// retaken: a fresh measurement replaces the retained one and raises the high
    /// water mark for the demotion gate, while an unavailable measurement
    /// finalizes the shape and returns it to the scalar prepare/finalize path.
    pub(super) fn apply_read_sample(
        &mut self,
        shape: ReaderShape,
        current_reprepares: i32,
        measure: impl FnOnce() -> Option<usize>,
    ) {
        let index = shape.index();
        if should_remeasure(self.reprepares[index], current_reprepares) {
            match measure() {
                Some(bytes) => {
                    self.measurements[index] = Some(bytes);
                    self.reprepares[index] = current_reprepares;
                    self.high_water = self.high_water.max(self.aggregate());
                }
                None => self.finalize(shape),
            }
        }
        if self.force_demote {
            self.force_demote = false;
            self.demote_all();
            return;
        }
        if demotion_needed(self.high_water, self.retained_total) {
            self.demote_to_admitted();
        }
    }
    /// Finalizes one retained reader; demotion is an accounting decision and never
    /// replaces a primary error with a cleanup error.
    pub(super) fn finalize(&mut self, shape: ReaderShape) {
        let index = shape.index();
        // Clearing the measurement first marks the shape unretained even when
        // `note_read` holds its statement: the slot is empty either way, and the
        // sampler finishes that statement itself.
        let bytes = self.measurements[index].unwrap_or(0);
        let pooled = self.pooled[index];
        self.measurements[index] = None;
        self.reprepares[index] = i32::MIN;
        self.pooled[index] = false;
        if let Some(statement) = self.statements[index].take() {
            if pooled {
                // A pooled statement still carries its retained gauge credit:
                // hand it to the pool instead of finalizing it here.
                self.obsolete.push(RetainedQueryStmt {
                    statement,
                    bytes,
                    reprepares: i32::MIN,
                });
            } else {
                let _ = statement.finish();
            }
        }
    }
    pub(super) fn demote_all(&mut self) {
        for shape in ReaderShape::ALL {
            self.finalize(shape);
        }
        self.reprepares.fill(i32::MIN);
        self.pooled.fill(false);
        self.high_water = 0;
        self.demoted = true;
    }
    pub(super) fn demote_to_admitted(&mut self) {
        let mut demoted = false;
        for index in demotion_order(&self.measurements) {
            if self.aggregate() <= self.retained_total {
                break;
            }
            demoted |= self.measurements[index].is_some();
            self.finalize(ReaderShape::ALL[index]);
        }
        self.high_water = self.aggregate();
        if demoted {
            // A growth-driven demotion is still a demotion: the operation may not
            // commit its readers back (D3.3 Priority 5).
            self.demoted = true;
        }
    }
    /// Finalizes every remaining reader, returning the first cleanup error.
    pub(super) fn finish_all(&mut self) -> Result<()> {
        let mut cleanup = Ok(());
        for shape in ReaderShape::ALL {
            let index = shape.index();
            let bytes = self.measurements[index].unwrap_or(0);
            let pooled = self.pooled[index];
            self.measurements[index] = None;
            self.reprepares[index] = i32::MIN;
            self.pooled[index] = false;
            if let Some(statement) = self.statements[index].take() {
                if pooled {
                    self.obsolete.push(RetainedQueryStmt {
                        statement,
                        bytes,
                        reprepares: i32::MIN,
                    });
                    continue;
                }
                if let Err(error) = statement.finish() {
                    if cleanup.is_ok() {
                        cleanup = Err(error);
                    }
                }
            }
        }
        self.high_water = 0;
        cleanup
    }
}

/// Operation-local ring of resolved rowids.
///
/// Only post-processing decision reads populate it; every `rowid()` caller
/// consults it first, so pre-post-processing calls can never wrap the ring.
/// The ring is fixed-capacity `effective L + 1`, overwrites the oldest slot when
/// full, holds INTEGER-only `(native_local_id, Option<rowid>)` entries, and is
/// dropped at operation end: it is not a store-level row-content cache.
pub(super) struct CarryRing {
    pub(super) slots: Vec<(u64, Option<u64>)>,
    /// Fixed logical capacity; the allocated Vec may report more.
    pub(super) capacity: usize,
    /// Next slot to overwrite once the ring is full.
    pub(super) next: usize,
}
impl CarryRing {
    pub(super) fn with_capacity(capacity: usize) -> Result<Self> {
        let mut slots = Vec::new();
        reserve(&mut slots, capacity)?;
        Ok(Self {
            slots,
            capacity,
            next: 0,
        })
    }
    /// `Some(rowid)` on a hit and `None` when the id is not carried. The carried
    /// rowid is itself optional: retired nodes and the frozen root map to None.
    pub(super) fn get(&self, id: u64) -> Option<Option<u64>> {
        self.slots
            .iter()
            .find(|(candidate, _)| *candidate == id)
            .map(|(_, rowid)| *rowid)
    }
    /// Inserts one resolution, overwriting the oldest slot once the ring is full.
    pub(super) fn insert(&mut self, id: u64, rowid: Option<u64>) {
        if self.capacity == 0 {
            return;
        }
        if self.slots.len() < self.capacity {
            self.slots.push((id, rowid));
        } else {
            self.slots[self.next] = (id, rowid);
            self.next = (self.next + 1) % self.capacity;
        }
    }
}

/// Ring capacity: at most `effective L + 1` entries. post_process supplies at
/// most `take(L)` candidates, so its own decision stream never wraps the ring
/// and the accepted top-k are guaranteed hits in the final loop.
pub(super) fn carry_capacity(effective_l: usize) -> Result<usize> {
    effective_l
        .checked_add(1)
        .ok_or_else(|| too_big("DiskANN carry capacity overflow"))
}

/// Charged bytes of the carry shape: one fixed slot per ring entry plus the
/// container slack. Independent of runtime measurements, so it is unit-pinned
/// and the T0 boundary constants apply unchanged.
pub(super) fn carry_bytes(effective_l: usize) -> usize {
    effective_l
        .saturating_add(1)
        .saturating_mul(CARRY_SLOT_BYTES)
        .saturating_add(CARRY_CONTAINER_BYTES)
}

/// Consults the carry. Returning None means a miss and therefore a real read;
/// a disabled carry (tight budget) is a permanent miss for this operation.
pub(super) fn carry_lookup(carry: &Option<CarryRing>, id: u64) -> Option<Option<u64>> {
    carry.as_ref().and_then(|carry| carry.get(id))
}

/// Whether a rowid() call may record its resolution: only the decision reads
/// performed inside Output::post_process populate the carry.
pub(super) fn carry_populates(in_post_process: bool) -> bool {
    in_post_process
}

#[derive(Debug)]
pub(super) struct Budget {
    pub(super) visits: usize,
    pub(super) max_visits: usize,
    /// HEAD's unchanged owner reservation.
    pub(super) owner: usize,
    pub(super) cache_bytes: usize,
}
impl Budget {
    pub(super) fn admit(
        table: &DiskAnnTable,
        count: usize,
        filter: &SearchFilter<'_>,
        project: bool,
    ) -> Result<Self> {
        Self::admit_for_degree(
            table,
            table.options().physical_degree(),
            count,
            filter,
            project,
        )
    }
    /// Owner reservation for an EXPLICIT physical degree.
    ///
    /// The maintenance override gate must size a graph it has not built yet, so
    /// the degree is an argument instead of being read from the declaration.
    /// Every other term - names, result representations, filter storage - is
    /// unchanged from `admit`.
    pub(super) fn admit_for_degree(
        table: &DiskAnnTable,
        physical_degree: usize,
        count: usize,
        filter: &SearchFilter<'_>,
        project: bool,
    ) -> Result<Self> {
        // Reserve SQL names/VMs, metadata, owner decode/payload buffers, both
        // result representations during final materialization and filter storage.
        // Core receives only the remainder, not a second full cache_bytes budget.
        let names = [
            &table.names().meta,
            &table.names().entries,
            &table.names().current,
            &table.names().generations,
            &table.names().graph_nodes,
        ]
        .iter()
        .try_fold(0usize, |sum, name| {
            sum.checked_add(name.len())
                .ok_or_else(|| too_big("DiskANN query identifier overflow"))
        })?;
        let filter_bytes = match filter {
            SearchFilter::In(ids) => {
                checked_product(ids.capacity(), size_of::<u64>(), "query filter")?
            }
            _ => 0,
        };
        let per_result = size_of::<SearchResult>()
            .checked_mul(2)
            .and_then(|n| {
                n.checked_add(if project {
                    table.vector_bytes() + size_of::<Vec<u8>>()
                } else {
                    0
                })
            })
            .ok_or_else(|| too_big("DiskANN query result overflow"))?;
        // The adjacency term is the unchanged Format-5 24 B per physical-degree
        // slot: Format 7 stores a four-byte slot, so the copied slot blob (4 B),
        // the decoded u32 native id (4 B) and the u64 traversal id (8 B) are 16 B,
        // still inside the reservation. Quantizer codes are never charged here:
        // they come from the separate post-reader surplus slice (D10 §2).
        let owner = checked_product(table.vector_bytes(), 5, "query vector buffers")?
            .checked_add(checked_product(physical_degree, 24, "query adjacency")?)
            .and_then(|n| {
                checked_product(names, 32, "query SQL names")
                    .ok()
                    .and_then(|s| n.checked_add(s))
            })
            .and_then(|n| n.checked_add(64 * 1024))
            .and_then(|n| n.checked_add(filter_bytes))
            .and_then(|n| {
                checked_product(count, per_result, "query results")
                    .ok()
                    .and_then(|s| n.checked_add(s))
            })
            .ok_or_else(|| too_big("DiskANN query workspace overflow"))?;
        let cache_bytes = table.options().cache_bytes;
        cache_bytes
            .checked_sub(owner)
            .ok_or_else(|| too_big("DiskANN query workspace exceeds cache_bytes"))?;
        Ok(Self {
            visits: 0,
            max_visits: table.options().max_visits,
            owner,
            cache_bytes,
        })
    }
    /// HEAD's owner remainder before any retained reader is subtracted.
    pub(super) fn head_bytes(&self) -> usize {
        self.cache_bytes - self.owner
    }
    pub(super) fn reader_allowance(&self, floor: Option<usize>) -> usize {
        reader_allowance(self.head_bytes(), floor)
    }
    pub(super) fn core_bytes(&self, admitted: usize) -> usize {
        core_bytes(self.head_bytes(), admitted)
    }
    pub(super) fn visit(&mut self) -> Result<()> {
        if self.visits >= self.max_visits {
            return Err(too_big("DiskANN query exceeded max_visits"));
        }
        self.visits += 1;
        Ok(())
    }
    pub(super) fn remaining(&self) -> usize {
        self.max_visits - self.visits
    }
}
