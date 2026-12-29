use super::*;

// --- operation-start eligibility, fallback, and mutation detector ----------

/// One indexed count of this generation's retired entries. Equality against
/// total_count - eligible_count is the D3 invariant over existing columns.
pub(super) fn retired_count(
    table: &DiskAnnTable,
    generation: &Generation,
    retain: bool,
    pending: &mut PendingSetupStmts,
) -> Result<u64> {
    let count = read_retired_count(table, generation, retain, pending)?;
    let expected = generation
        .total_count
        .checked_sub(generation.eligible_count)
        .ok_or_else(|| corrupt("DiskANN eligible count exceeds total count"))?;
    if count != expected {
        return Err(corrupt("DiskANN generation retired count mismatch"));
    }
    note(Verb::Setup);
    Ok(count)
}

/// Admits, loads and authenticates the published generation's retired-entry set.
///
/// Zero means no membership storage and no further eligibility reads. A set that
/// cannot be admitted makes the whole query take the three-table path, so no
/// eligibility rule weakens at any budget. Admission is decoupled from
/// `MAX_READER_BYTES`: the measured statement plus the dense `N/8`-byte bitmap
/// must fit the post-floor head, which is why a generation with more than
/// ~20.5k retired rows keeps the fast graph route.
///
/// Every row is authenticated against the published graph through
/// `UNIQUE(generation_id, entry_id)`: the retired row's `native_local_id` must be
/// the one and only live node that entry occupies, it must be a real local id
/// inside the frozen population, and the bitmap rejects a duplicate mapping in
/// O(1). A swapped or forged retirement mapping therefore fails closed here
/// instead of silently repointing liveness.
pub(super) fn load_retired_bitmap(
    table: &DiskAnnTable,
    generation: &Generation,
    count: u64,
    head_budget: usize,
) -> Result<Retired> {
    note_retired_size(count);
    if count == 0 {
        return Ok(Retired::Empty);
    }
    let total_count = u32::try_from(generation.total_count)
        .map_err(|_| corrupt("DiskANN generation population exceeds u32"))?;
    let mut statement = table.connection().prepare(&format!(
        "SELECT r.entry_id,r.native_local_id,n.native_local_id,n.state FROM {} r LEFT JOIN {} n ON n.generation_id=r.generation_id AND n.entry_id=r.entry_id WHERE r.generation_id=?1 ORDER BY r.entry_id",
        table.names().generation_retired,
        table.names().graph_nodes
    ))?;
    let bitmap_bytes = RetiredBitmap::estimated_bytes(generation.total_count)
        .map_err(|error| too_big(error.to_string()))?;
    let admitted = measure_statement(&statement)
        .and_then(|held| held.checked_add(bitmap_bytes))
        .filter(|bytes| head_budget > 0 && *bytes <= head_budget);
    let Some(_admitted) = admitted else {
        let _ = statement.finish();
        note(Verb::RetiredFallback);
        return Ok(Retired::Unavailable);
    };
    note(Verb::RetiredAdmission);
    let outcome = (|| {
        statement.bind_i64(1, checked_id(generation.generation_id)?)?;
        let capacity =
            usize::try_from(count).map_err(|_| too_big("DiskANN retired entry count overflow"))?;
        let mut bitmap =
            RetiredBitmap::try_new(total_count).map_err(|error| too_big(error.to_string()))?;
        let mut previous = 0u64;
        let mut loaded = 0usize;
        while statement.step()? == Step::Row {
            let entry = nonnegative(&statement, 0, "retired entry ID")?;
            let native = nonnegative(&statement, 1, "retired native local ID")?;
            let published = optional_id(&statement, 2, "retired graph native local ID")?;
            let state = optional_id(&statement, 3, "retired graph state")?;
            // The published node must exist, carry the identical native local id,
            // be a live state-0 row, and address a real local id of this
            // generation. Anything else is retirement-bookkeeping corruption.
            if published != Some(native) || state != Some(0) || native >= generation.total_count {
                return Err(corrupt(
                    "DiskANN retirement bookkeeping disagrees with the published graph node",
                ));
            }
            if entry == 0 || entry <= previous || loaded >= capacity {
                return Err(corrupt("DiskANN retired entry set is not ordered"));
            }
            previous = entry;
            let native = u32::try_from(native)
                .map_err(|_| corrupt("DiskANN retired native local ID exceeds u32"))?;
            if !bitmap.insert(native) {
                return Err(corrupt(
                    "DiskANN retirement bookkeeping maps two entries onto one node",
                ));
            }
            loaded += 1;
        }
        if loaded != capacity || bitmap.count() != count {
            return Err(corrupt("DiskANN retired entry count changed"));
        }
        Ok(bitmap)
    })();
    let bitmap = finish(statement, outcome)?;
    note(Verb::Setup);
    Ok(Retired::Admitted {
        bitmap,
        from_cache: false,
    })
}

/// The ten-table shadow-schema stamp statement.
///
/// One placeholder per shadow base, bound once when the guard captures its
/// stamp and never cleared, so every later verification is exactly one
/// `reset()` + `step()` on an already compiled program.
pub(super) fn shadow_stamp_sql(names: &StorageNames) -> Result<String> {
    let catalog = qualified_name(&names.schema, "sqlite_schema")?;
    let placeholders = (1..=names.shadow_bases().len())
        .map(|index| format!("?{index}"))
        .collect::<Vec<_>>()
        .join(",");
    Ok(format!(
        "SELECT count(*),sum(rootpage) FROM {catalog} WHERE type='table' AND name COLLATE NOCASE IN ({placeholders})"
    ))
}

/// Reads the one stamp row from a bound, ready stamp statement.
///
/// Charges no visit and notes no verb: the caller owns both the Debug verb and
/// the statement's reuse lifecycle. Exactly one row must be produced and the
/// statement is drained to DONE so it can be reset for the next verification.
pub(super) fn read_shadow_stamp(statement: &mut Statement<'_>) -> Result<ShadowStamp> {
    if statement.step()? != Step::Row {
        return Err(corrupt("DiskANN shadow schema stamp is missing"));
    }
    let tables = nonnegative(statement, 0, "shadow table count")?;
    let rootpage_sum = if statement.column_is_null(1)? {
        0
    } else {
        nonnegative(statement, 1, "shadow rootpage sum")?
    };
    if statement.step()? != Step::Done {
        return Err(corrupt("DiskANN shadow schema stamp is not unique"));
    }
    Ok(ShadowStamp {
        tables,
        rootpage_sum,
    })
}

/// One capture/verify stamp pass: reset the statement cursor, then read the one
/// bound stamp row. The ten shadow bases stay bound across `reset()` and a
/// transparent reprepare, so this never re-binds.
pub(super) fn capture_stamp(statement: &mut Statement<'static>) -> Result<ShadowStamp> {
    statement.reset()?;
    read_shadow_stamp(statement)
}

/// Whether either detector stamp moved between capture and verification.
///
pub(super) fn detector_moved(
    before: ShadowStamp,
    after: ShadowStamp,
    changes_before: i64,
    changes_after: i64,
) -> bool {
    changes_before != changes_after || before != after
}

/// The shadow-stamp statement that survived `MutationGuard::verify`.
///
/// A statement taken from `QSLOT_SHADOW_STAMP` goes straight back into its slot
/// (its bytes were already reserved by this operation); a freshly prepared one is
/// admitted within the Tier-B budget at the same commit point.
pub(super) enum StampedStatement {
    Retained {
        retained: RetainedQueryStmt,
    },
    Fresh {
        statement: Statement<'static>,
        bytes: Option<usize>,
    },
}

/// D3 two-stamp mid-operation mutation detector.
///
/// Both stamps are captured immediately after the metadata anchor opens and
/// before any other operation read, and verified immediately before knn returns
/// Ok. Any move fails closed with SQLITE_BUSY on every route.
///
/// The ten-table `sqlite_schema` stamp statement is taken from
/// `QSLOT_SHADOW_STAMP` when retained and prepared, bound and compiled exactly
/// once otherwise, so verification is one `reset()` + `step()` instead of a
/// fresh prepare/bind/compile on the ten shadow names. Bindings survive
/// `reset()` and a transparent reprepare, and are never cleared. The statement
/// is returned to the pool (or finalized) on every path, so the guard is neither
/// `Copy` nor `Clone`.
pub(super) struct MutationGuard {
    pub(super) changes: i64,
    pub(super) stamp: ShadowStamp,
    pub(super) statement: Option<Statement<'static>>,
    /// True when the statement came from `QSLOT_SHADOW_STAMP`.
    pub(super) retained: bool,
    pub(super) bytes: Option<usize>,
    pub(super) reprepares: i32,
}
impl MutationGuard {
    /// Bytes this guard keeps out of the pool for the whole operation.
    ///
    /// The statement is checked out from capture to verify, so the pre-
    /// `open_navigation` disjoint split must reserve its bytes explicitly.
    pub(super) fn held_bytes(&self) -> usize {
        self.bytes.unwrap_or(0)
    }
    pub(super) fn capture(table: &DiskAnnTable, retain: bool) -> Result<Self> {
        if retain {
            if let Some(mut retained) = table.query_statements().take(QSLOT_SHADOW_STAMP) {
                note_query_stmt_hit();
                let current = retained.statement.reprepares();
                let measurable = match reprepare_sample(retained.reprepares, current, || {
                    measure_statement(&retained.statement)
                }) {
                    ReprepareSample::Unchanged => true,
                    ReprepareSample::Measured(bytes) => {
                        retained.bytes = bytes;
                        retained.reprepares = current;
                        true
                    }
                    ReprepareSample::Unmeasurable => false,
                };
                if measurable {
                    // The counter is a pure in-memory field read taken before the
                    // stamp statement steps, so its window also covers that
                    // statement's own execution, exactly as the per-read stamp
                    // did.
                    let changes = table.connection().total_changes();
                    match capture_stamp(&mut retained.statement) {
                        Ok(stamp) => {
                            note(Verb::Setup);
                            return Ok(Self {
                                changes,
                                stamp,
                                bytes: Some(retained.bytes),
                                reprepares: retained.reprepares,
                                retained: true,
                                statement: Some(retained.statement),
                            });
                        }
                        Err(error) => {
                            table.query_statements().discard_taken(retained);
                            return Err(error);
                        }
                    }
                }
                // A reprepare SQLite no longer measures is never retained against
                // an unknown footprint: the slot leaves the gauge exactly once and
                // the guard falls through to its transient prepare.
                table.query_statements().discard_taken(retained);
            }
        }
        let bases = table.names().shadow_bases();
        let sql = shadow_stamp_sql(table.names())?;
        let mut statement = table.connection().prepare(&sql)?;
        let bound = (|| {
            for (index, base) in bases.iter().enumerate() {
                statement.bind_text(index + 1, base)?;
            }
            Ok(())
        })();
        if let Err(error) = bound {
            let _ = statement.finish();
            return Err(error);
        }
        let changes = table.connection().total_changes();
        let stamp = match capture_stamp(&mut statement) {
            Ok(stamp) => {
                note(Verb::Setup);
                stamp
            }
            Err(error) => {
                let _ = statement.finish();
                return Err(error);
            }
        };
        let reprepares = statement.reprepares();
        Ok(Self {
            changes,
            stamp,
            bytes: measure_statement(&statement),
            reprepares,
            retained: false,
            statement: Some(statement),
        })
    }
    /// The connection change counter captured before the stamp statement stepped.
    pub(super) fn changes(&self) -> i64 {
        self.changes
    }
    /// The ten-table shadow stamp captured with that counter.
    pub(super) fn stamp(&self) -> ShadowStamp {
        self.stamp
    }
    pub(super) fn verify(mut self, table: &DiskAnnTable) -> Result<StampedStatement> {
        let Some(mut statement) = self.statement.take() else {
            return Err(corrupt("DiskANN shadow stamp statement is missing"));
        };
        let outcome = (|| {
            statement.reset()?;
            read_shadow_stamp(&mut statement)
        })();
        let stamp = match outcome {
            Ok(stamp) => {
                note(Verb::Setup);
                stamp
            }
            Err(error) => {
                discard_stamp(table, statement, self.retained, self.bytes, self.reprepares);
                return Err(error);
            }
        };
        // Read AFTER the stamp statement finished, exactly as the per-read
        // stamp did, so the counter window covers it.
        let changes = table.connection().total_changes();
        if detector_moved(self.stamp, stamp, self.changes, changes) {
            discard_stamp(table, statement, self.retained, self.bytes, self.reprepares);
            return Err(IndexError::with_code(
                ffi::SQLITE_BUSY as i32,
                "DiskANN query observed a concurrent mutation",
            ));
        }
        if self.retained {
            return Ok(StampedStatement::Retained {
                retained: RetainedQueryStmt {
                    statement,
                    bytes: self.bytes.unwrap_or(0),
                    reprepares: self.reprepares,
                },
            });
        }
        Ok(StampedStatement::Fresh {
            statement,
            bytes: self.bytes,
        })
    }
    /// Releases the stamp statement without masking the operation's failure.
    pub(super) fn abort(mut self, table: &DiskAnnTable) {
        if let Some(statement) = self.statement.take() {
            discard_stamp(table, statement, self.retained, self.bytes, self.reprepares);
        }
    }
}

/// Finalizes one stamp statement, releasing a retained slot's gauge exactly once.
pub(super) fn discard_stamp(
    table: &DiskAnnTable,
    statement: Statement<'static>,
    retained: bool,
    bytes: Option<usize>,
    reprepares: i32,
) {
    if retained {
        table.query_statements().discard_taken(RetainedQueryStmt {
            statement,
            bytes: bytes.unwrap_or(0),
            reprepares,
        });
        return;
    }
    let _ = statement.finish();
}

impl GraphStore for PublishedGraph<'_, '_> {
    fn allocate(&mut self, _: u64, _: &[f32]) -> Result<u64> {
        Err(unsupported())
    }
    fn internal_id(&mut self, rowid: u64) -> Result<u64> {
        let mut statement = self
            .table
            .connection()
            .prepare(&exact_sql(self.table, true, false))?;
        let outcome = (|| {
            statement.bind_i64(1, checked_id(self.generation.generation_id)?)?;
            statement.bind_i64(2, checked_id(rowid)?)?;
            if statement.step()? != Step::Row {
                return Err(IndexError::new("DiskANN published rowid absent"));
            }
            let (id, _) = exact_identity(&self.generation, &statement)?;
            if statement.step()? != Step::Done {
                return Err(corrupt("DiskANN published rowid not unique"));
            }
            Ok(id)
        })();
        finish(statement, outcome)
    }
    fn rowid(&mut self, id: u64) -> Result<Option<u64>> {
        // InlineFilterSearch requests rowid for every expansion, including
        // distance-cache hits. Together with with_vector fetch charges this
        // conservatively covers core visits in the SAME fallback budget. The
        // charge is unconditional, so a carry hit costs exactly as much as
        // HEAD's charged NodeIdentity read and visit totals stay identical.
        self.budget.visit()?;
        self.note_rowid_phase();
        // A quantized traversal decides the acceptance hint here. Core only asks
        // whether a rowid exists (unfiltered) or whether the real one is in the
        // filter set, and the authoritative rowids come from the exact rerank.
        if self.quant.is_some() {
            if self.filter.is_none() {
                return Ok(live_hint(&self.generation, &self.retired, id));
            }
            // A filter set is compared against the real public rowid. The
            // resident RowidMap answers in O(1) RAM; otherwise the legacy
            // NodeIdentity reader is unchanged.
            if let Some(set) = self.filter {
                if self
                    .nav_cache
                    .as_ref()
                    .and_then(NavCache::rowid_map)
                    .is_some()
                {
                    return Ok(self.rowid_map_hint(id, set));
                }
            }
            return self.identity(id).map(|(_, rowid)| rowid);
        }
        // Every caller consults the carry first; only a post-processing decision
        // read may populate it, so pre-post-processing calls can never wrap the
        // ring. A miss (including every call when the carry is disabled) performs
        // the same charged NodeIdentity read HEAD performs.
        if let Some(rowid) = carry_lookup(&self.carry, id) {
            note(Verb::CarryHit);
            return Ok(rowid);
        }
        note(Verb::CarryMiss);
        let populate = carry_populates(self.in_post_process);
        let rowid = self.identity(id).map(|(_, rowid)| rowid)?;
        if populate {
            if let Some(carry) = &mut self.carry {
                carry.insert(id, rowid);
            }
        }
        Ok(rowid)
    }
    fn state(&mut self, id: u64) -> Result<NodeState> {
        // The query adapter only checks the frozen start point's state.
        note(Verb::Setup);
        self.identity(id).map(|(state, _)| state)
    }
    fn vector(&mut self, id: u64) -> Result<Vec<f32>> {
        let dimension = self.table.space().dim;
        let mut output = Vec::new();
        reserve(&mut output, dimension)?;
        self.with_vector(id, &mut |vector| {
            output.extend_from_slice(
                vector
                    .validate(dimension)
                    .map_err(|_| corrupt("DiskANN query vector invalid"))?,
            );
            Ok(())
        })?;
        Ok(output)
    }
    fn remaining_vector_visits(&self) -> usize {
        self.budget.remaining()
    }
    fn with_vector(
        &mut self,
        id: u64,
        action: &mut dyn FnMut(StoredVector<'_>) -> Result<()>,
    ) -> Result<()> {
        self.score_vector(id, action)
    }
    fn with_vectors_batch(
        &mut self,
        ids: &[u64],
        need_rowid: bool,
        action: &mut VectorBatchAction<'_>,
    ) -> Result<()> {
        note_batch_call();
        for (index, &id) in ids.iter().enumerate() {
            self.batch_slot(index, id, need_rowid, action)?;
        }
        Ok(())
    }
    /// Scores one batch from the admitted navigation codes (D10 §3).
    ///
    /// Every requested slot charges its own owner visits first, then the whole
    /// batch is scored slab by slab (one `reopen`/read per slab) and delivered in
    /// the caller's exact `ids` order, so the three code-access paths can never
    /// produce a different candidate set. Live (and filter-passing) candidates
    /// join the bounded top-R collector here; the frozen root is answered from the
    /// setup-time `root_distance` and never collected.
    fn score_vectors_batch(
        &mut self,
        ids: &[u64],
        need_rowid: bool,
        action: &mut dyn FnMut(usize, u64, Option<u64>, f32) -> Result<()>,
    ) -> Result<bool> {
        if self.quant.is_none() {
            return Ok(false);
        }
        // A filter set compares against the real public rowid, so those reads are
        // resolved before the code slabs are borrowed. An unfiltered traversal
        // decides liveness in RAM and needs no SQL at all. Either way the hint is
        // fixed before the code store is borrowed, so scoring never re-enters SQL.
        //
        // Core caps one expansion batch at `EXPAND_BATCH_MAX` candidates, so the
        // ordinary call fills a stack array and allocates nothing. This hook is
        // provider-agnostic, though, and the crate aborts on panic: a wider slice
        // takes the unchanged heap path instead of indexing past the array.
        let root_id = self.generation.total_count;
        let fits_stack = ids.len() <= EXPAND_BATCH_MAX;
        let mut stack_hints = [None; EXPAND_BATCH_MAX];
        let mut heap_hints: Vec<Option<u64>> = Vec::new();
        if !fits_stack {
            reserve(&mut heap_hints, ids.len())?;
        }
        for (index, &id) in ids.iter().enumerate() {
            let hint = if id == root_id {
                None
            } else if let Some(set) = self.filter {
                // The hint is the real public rowid, and the collector only
                // accepts candidates core would also accept: liveness plus
                // exact filter-set membership. A resident RowidMap answers in
                // O(1) RAM with zero per-candidate NodeIdentity SQL reads.
                if self
                    .nav_cache
                    .as_ref()
                    .and_then(NavCache::rowid_map)
                    .is_some()
                {
                    self.rowid_map_hint(id, set)
                } else {
                    self.identity(id)?.1.filter(|rowid| set.contains(rowid))
                }
            } else {
                live_hint(&self.generation, &self.retired, id)
            };
            if fits_stack {
                stack_hints[index] = hint;
            } else {
                heap_hints.push(hint);
            }
        }
        // D6.2: a warm cached traversal scores resident slabs straight from the
        // navigation cache and reads only the slabs it is missing.
        let cached = self
            .quant
            .as_ref()
            .is_some_and(|quant| quant.store.is_cached());
        if cached && self.nav_cache.is_some() {
            self.score_batch_cached(ids, root_id)?;
        } else {
            let Some(quant) = self.quant.as_mut() else {
                return Ok(false);
            };
            quant.score_batch(ids, root_id)?;
        }
        let Some(quant) = self.quant.as_mut() else {
            return Ok(false);
        };
        let r_cap = quant.r_cap;
        for (index, &id) in ids.iter().enumerate() {
            if need_rowid {
                self.budget.visit()?;
            }
            self.budget.visit()?;
            note(Verb::Scored);
            let distance = quant.distances[index];
            if id == root_id {
                action(index, id, None, distance)?;
                continue;
            }
            let hint = if fits_stack {
                stack_hints[index]
            } else {
                heap_hints[index]
            };
            if hint.is_some() {
                insert_top_r(&mut quant.top_r, r_cap, distance, id as u32);
            }
            action(index, id, hint, distance)?;
        }
        Ok(true)
    }
    /// The frozen root's exact score, computed once from its own code.
    ///
    /// The caller charges the same second fetch visit `distance()` charges for a
    /// cache miss, so a start point costs exactly one owner read either way.
    fn start_point_distance(&mut self, id: u64) -> Result<Option<f32>> {
        let Some(quant) = self.quant.as_ref() else {
            return Ok(None);
        };
        if id != self.generation.total_count {
            return Ok(None);
        }
        let distance = quant.root_distance;
        self.budget.visit()?;
        note(Verb::Scored);
        Ok(Some(distance))
    }
    fn neighbors(&mut self, id: u64) -> Result<Vec<u64>> {
        // The visit, traversal-phase and expansion charges are unconditional, so
        // max_visits and the owner-visit identities never depend on the cache.
        self.budget.visit()?;
        self.enter_traversal();
        note(Verb::Expansion);
        // A cached four-byte adjacency list answers the whole expansion with zero
        // SQL. The list was validated when it was admitted, and the generation it
        // belongs to is immutable for the lifetime of the key.
        if let Ok(local) = u32::try_from(id) {
            if let Some(cached) = self
                .nav_cache
                .as_ref()
                .and_then(|cache| cache.get_adj(local))
            {
                let mut ids = Vec::new();
                reserve(&mut ids, cached.len())?;
                ids.extend(cached.iter().copied().map(u64::from));
                note(Verb::NavCacheAdjHit);
                return Ok(ids);
            }
        }
        note(Verb::NodeExpand);
        // Every valid target is returned unchanged and in slot order: retired
        // bridge nodes and the frozen root are navigation structure and are never
        // filtered out.
        let mut ids = Vec::new();
        self.node_expand_into(id, &mut ids)?;
        // Admits the validated four-byte list while it fits the entry's byte cap.
        // A full cache or a failed reservation declines silently: the expansion is
        // already answered.
        if let Some(cache) = self.nav_cache.as_mut() {
            note(Verb::NavCacheAdjMiss);
            if let Ok(local) = u32::try_from(id) {
                self.adj_scratch.clear();
                // A cache-side allocation failure must never fail an expansion
                // that Format 7 already answered.
                if self.adj_scratch.try_reserve_exact(ids.len()).is_ok() {
                    let mut complete = true;
                    for &neighbor in &ids {
                        match u32::try_from(neighbor) {
                            Ok(value) => self.adj_scratch.push(value),
                            Err(_) => {
                                complete = false;
                                break;
                            }
                        }
                    }
                    if complete {
                        cache.try_insert_adj(local, &self.adj_scratch, self.nav_cap);
                    }
                }
            }
        }
        Ok(ids)
    }
    #[cfg(test)]
    fn set_neighbors(&mut self, _: u64, _: &[u64]) -> Result<()> {
        Err(unsupported())
    }
    fn mark_delete(&mut self, _: u64) -> Result<()> {
        Err(unsupported())
    }
    fn start_points(&mut self) -> Result<Vec<u64>> {
        let root = self
            .generation
            .root_local_id
            .ok_or_else(|| corrupt("DiskANN nonempty generation has no frozen root"))?;
        if self.identity(root)?.0 != NodeState::Frozen {
            return Err(corrupt("DiskANN start point is not frozen"));
        }
        note(Verb::Setup);
        Ok(vec![root])
    }
    fn begin_post_process(&mut self) {
        // Release-active: only decision reads inside this boundary populate the
        // carry. The Debug phase value only drives instrumentation counters.
        self.in_post_process = true;
        #[cfg(debug_assertions)]
        {
            self.phase = Phase::PostProcess;
        }
    }
    fn end_post_process(&mut self) {
        self.in_post_process = false;
        #[cfg(debug_assertions)]
        {
            self.phase = Phase::Final;
        }
    }
}

/// Bounded adaptive low-selectivity filter beam (D2.3).
///
/// Pure function of the operation's canonical inputs: it deliberately ignores
/// live `NavCache` occupancy, so a warm and an uncached run choose the same
/// search list and return 0-ULP identical rows. Widening is a single-pass choice
/// made before the traversal: the per-operation `max_visits` counter is never
/// reset and the descent-, rerank-, projection- and shortfall-aware cap proves
/// the whole widened pass fits inside `0.75 * max_visits`.
#[allow(clippy::too_many_arguments)]
pub(super) fn adaptive_filter_l(
    table: &DiskAnnTable,
    generation: &Generation,
    budget: &Budget,
    base_l: usize,
    count: usize,
    eligible: usize,
    filter_len: usize,
    project_vector: bool,
) -> usize {
    if base_l >= ADAPTIVE_FILTER_MAX_L
        || budget.max_visits < ADAPTIVE_FILTER_MIN_MAX_VISITS
        || filter_len == 0
        || eligible == 0
    {
        return base_l;
    }
    let inv_sel = eligible / filter_len;
    let scale = match inv_sel {
        0..=24 => 1,
        25..=49 => 2,
        50..=149 => 4,
        _ => ADAPTIVE_FILTER_MAX_SCALE,
    };
    if scale <= 1 {
        return base_l;
    }
    let mut cand_l = base_l
        .saturating_mul(scale)
        .min(ADAPTIVE_FILTER_MAX_L)
        .min(eligible)
        .max(base_l);
    let descent_hops = (64 - (eligible.max(1) as u64).leading_zeros()) as usize + 8;
    let physical_degree = generation.build.physical_degree();
    let per_exp = physical_degree
        .saturating_add(physical_degree / 2)
        .saturating_add(4);
    let rerank_reserve = (4 * count)
        .max(base_l)
        .saturating_add(if project_vector { count } else { 0 })
        .saturating_add(64);
    let shortfall_reserve = filter_len.min(budget.max_visits / 4);
    let visit_cap = budget.max_visits * 3 / 4;
    let retired_estimate = match RetiredBitmap::estimated_bytes(generation.total_count) {
        Ok(bytes) => bytes,
        Err(_) => return base_l,
    };
    let memory_reserve = REPREPARE_HEADROOM
        .saturating_add(retired_estimate)
        .saturating_add(MAX_READER_BYTES)
        .saturating_add(SLAB_MAX_BYTES)
        .saturating_add(SLAB_ENTRY_OVERHEAD);
    loop {
        let visits_fit = cand_l
            .saturating_add(descent_hops)
            .saturating_mul(per_exp)
            .saturating_add(rerank_reserve)
            .saturating_add(shortfall_reserve)
            <= visit_cap;
        let memory_fit = workspace_floor_for(table, &generation.build, budget, cand_l)
            .ok()
            .is_some_and(|floor| budget.head_bytes().saturating_sub(floor) >= memory_reserve);
        if visits_fit && memory_fit {
            return cand_l;
        }
        if cand_l <= base_l {
            return base_l;
        }
        cand_l = (cand_l / 2).max(base_l);
    }
}

/// Whole-core admission floor for the route's effective list.
///
/// Only the four graph-construction parameters come from `params` - the
/// PUBLISHED generation's `build` for a graph query, or a maintenance
/// override that has not been built yet; every runtime/search limit stays a
/// table-level fact (`search_list_size` and `max_visits` are never
/// overridable). An invalid probe configuration is reported as `Err`, and
/// admission then keeps the scalar path so core reports exactly the error HEAD
/// would report.
pub(super) fn workspace_floor_for(
    table: &DiskAnnTable,
    params: &DiskAnnBuildParams,
    budget: &Budget,
    effective_l: usize,
) -> Result<usize> {
    let options = table.options();
    GraphConfig {
        dimension: table.space().dim,
        distance: table.space().distance_type,
        max_degree: params.degree,
        construction_l: params.build_list_size,
        search_l: options.search_list_size,
        alpha: params.alpha,
        limits: ResourceLimits {
            max_visits: options.max_visits,
            max_cached_vectors: 2048,
            max_vector_bytes: budget.head_bytes(),
        },
    }
    .workspace_floor(effective_l)
}

/// Rejects a maintenance override that could not serve KNN under `cache_bytes`.
///
/// Build/import admission charges the job's `memory_budget_bytes`, whereas KNN
/// charges the table's runtime `cache_bytes`. A raised `degree` or
/// `build_list_size` therefore has to prove its query budget BEFORE publication,
/// or `publish` could swap a serving graph for an unservable one.
///
/// Default-only and downward tuning return immediately, so legacy tight
/// `cache_bytes` behaviour is bit-identical to before this gate existed.
pub(crate) fn admit_override_query_budget(
    table: &DiskAnnTable,
    params: &DiskAnnBuildParams,
) -> Result<()> {
    let defaults = DiskAnnBuildParams::from_options(table.options());
    if !override_raises_build_params(&defaults, params) {
        return Ok(());
    }
    // (a) The minimal non-empty KNN owner reservation must still fit.
    let min_budget = Budget::admit_for_degree(
        table,
        params.physical_degree(),
        1,
        &SearchFilter::None,
        false,
    )?;
    // (b) Only when the table's own defaults already admitted the graph-route
    // core floor does the override have to admit it too; a table that never
    // served the graph route keeps its exact current behaviour.
    let admits_default_floor = Budget::admit_for_degree(
        table,
        defaults.physical_degree(),
        1,
        &SearchFilter::None,
        false,
    )
    .ok()
    .and_then(|default_budget| {
        workspace_floor_for(
            table,
            &defaults,
            &default_budget,
            table.options().search_list_size,
        )
        .ok()
        .filter(|floor| *floor <= default_budget.head_bytes())
    })
    .is_some();
    if !admits_default_floor {
        return Ok(());
    }
    let floor = workspace_floor_for(table, params, &min_budget, table.options().search_list_size)?;
    if floor > min_budget.head_bytes() {
        return Err(too_big(
            "DiskANN build parameters exceed the query cache_bytes budget",
        ));
    }
    Ok(())
}

/// Whether an override has to prove the query budget at all.
///
/// Only raising `degree` or `build_list_size` above the declaration can turn
/// a servable table into an unservable one, because both grow the owner
/// reservation and the core floor the table's fixed `cache_bytes` has to hold.
/// Equal or downward tuning (and an `alpha`/`quantization`-only change, which
/// never moves either term) keeps exactly the pre-gate behaviour, so every
/// legacy default-only tight-`cache_bytes` fixture stays byte-identical.
pub(super) fn override_raises_build_params(
    defaults: &DiskAnnBuildParams,
    params: &DiskAnnBuildParams,
) -> bool {
    params.degree > defaults.degree || params.build_list_size > defaults.build_list_size
}

// --- retained query statements (D3.2/D3.3) ---------------------------------
//
// The connection-scoped pool is consulted before every setup read and every
// route reader. A reused slot is one SQLite statement execution shorter, while a
// cold prepare is staged and only admitted after the operation proved its
// snapshot did not move, so no retained statement can ever describe a
// half-verified read set.

/// What a pooled reader does when `admit` refuses its measured footprint.
///
/// Every caller whose `admit` never refuses uses `ReturnSlot`, which keeps the
/// pre-`serve_refused` contract. `ServeThenDiscard` exists for the exact route's
/// root reader: a replacement prepared for the same read would be the same size,
/// so the taken statement serves the read and leaves through exactly one
/// `discard_taken` instead of being put back beside a second VM.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum RefusedReuse {
    /// Put the slot back unchanged and let the caller prepare its own reader.
    ReturnSlot,
    /// Serve the read with the taken statement, then finalize it exactly once.
    ServeThenDiscard,
}

/// One retained-slot reuse cycle: take, re-measure only after a transparent
/// reprepare, admit against the caller's envelope, run, then put back (or
/// finalize on failure).
///
/// Returns `None` when retention is off, no slot was retained, or (under
/// `RefusedReuse::ReturnSlot`) `admit` refuses the measured bytes or the
/// re-measure is unavailable, so the caller takes the operation-local prepare
/// path. A refused slot is returned unchanged and is never a "hit". A slot is
/// never stepped while the pool's `RefCell` is borrowed.
///
/// `admit` runs again after the read when SQLite transparently rebuilt the
/// program while it stepped: a reader that grew past the envelope that admitted
/// it is finalized instead of retained, but the completed read still succeeds.
pub(super) fn with_pooled_reader<T>(
    table: &DiskAnnTable,
    slot: usize,
    retain: bool,
    refusal: RefusedReuse,
    admit: impl Fn(usize) -> bool,
    read: impl FnOnce(&mut Statement<'static>) -> Result<T>,
) -> Option<Result<T>> {
    if !retain {
        return None;
    }
    let mut retained = table.query_statements().take(slot)?;
    let mut measured = true;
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
            // An unmeasurable reader is an accounting event, never a query error.
            // It can never be retained against an unknown footprint; a caller
            // that must not prepare a second statement for the same read still
            // serves the read from this one and lets it leave the gauge once.
            if refusal == RefusedReuse::ReturnSlot {
                table.query_statements().discard_taken(retained);
                return None;
            }
            measured = false;
        }
    }
    let admitted = measured && admit(retained.bytes);
    if admitted {
        note_query_stmt_hit();
    } else if refusal == RefusedReuse::ReturnSlot {
        // The slot is still on the gauge: returning it unchanged leaves the
        // accounting exactly as it was, and the caller prepares its own reader.
        table.query_statements().put(slot, retained);
        return None;
    }
    // From here every exit finalizes the taken statement exactly once: it either
    // goes back through `put` or leaves through `discard_taken`, and a statement
    // that already served the read is never finalized twice and never put back
    // beside the replacement the caller would otherwise prepare. A refused
    // (`ServeThenDiscard`) reader therefore still answers the read with its own
    // row and leaves the slot empty.
    match read(&mut retained.statement) {
        Ok(value) => {
            if !admitted {
                table.query_statements().discard_taken(retained);
                return Some(Ok(value));
            }
            let current = retained.statement.reprepares();
            if current != retained.reprepares {
                let Some(bytes) = measure_statement(&retained.statement) else {
                    table.query_statements().discard_taken(retained);
                    return Some(Ok(value));
                };
                if !admit(bytes) {
                    table.query_statements().discard_taken(retained);
                    return Some(Ok(value));
                }
                retained.bytes = bytes;
                retained.reprepares = current;
            }
            table.query_statements().put(slot, retained);
            Some(Ok(value))
        }
        Err(error) => {
            table.query_statements().discard_taken(retained);
            Some(Err(error))
        }
    }
}

/// Stages one cold Tier-B prepare for the post-verify commit.
///
/// The measurement is taken here, at admission time, exactly like every other
/// cold prepare; a statement SQLite cannot measure (or one this operation may not
/// retain) is finalized immediately and never retained against an unknown
/// footprint.
pub(super) fn stage_pending(
    pending: &mut PendingSetupStmts,
    slot: usize,
    statement: Statement<'static>,
    retain: bool,
) {
    if !retain {
        let _ = statement.finish();
        return;
    }
    match measure_statement(&statement) {
        Some(bytes) => pending.stage(slot, statement, bytes),
        None => {
            let _ = statement.finish();
        }
    }
}

/// The one retired-count projection, shared by the retained slot and the cold
/// prepare so the two can never drift apart.
pub(super) fn retired_count_sql(names: &StorageNames) -> String {
    format!(
        "SELECT count(*) FROM {} WHERE generation_id=?1",
        names.generation_retired
    )
}

/// Reads the metadata anchor, reusing `QSLOT_META_ANCHOR` when it is retained.
///
/// The returned statement stays positioned on `Step::Row`: that is what holds
/// the host read transaction open for the whole cursor. A reused anchor is
/// re-measured only when its REPREPARE counter moved, and a fresh one leaves
/// `anchor_lease = None` so the commit step decides whether it may be retained.
pub(super) fn read_metadata_anchor(
    table: &DiskAnnTable,
    retain: bool,
) -> Result<(Metadata, Statement<'static>, Option<AnchorLease>)> {
    if retain {
        if let Some((mut anchor, mut lease)) = table.query_statements().take_anchor() {
            note_query_stmt_hit();
            let outcome = (|| -> Result<Metadata> {
                anchor.reset_read_anchor()?;
                if anchor.step()? != Step::Row {
                    return Err(corrupt("DiskANN metadata missing"));
                }
                table.metadata_from_row(&anchor)
            })();
            match outcome {
                Ok(metadata) => {
                    // A transparent reprepare moves the retained footprint: the
                    // lease must carry the new measurement so a later return
                    // cannot admit an under-counted anchor.
                    let current = anchor.reprepares();
                    match reprepare_sample(lease.reprepares, current, || measure_statement(&anchor))
                    {
                        ReprepareSample::Unchanged => {}
                        ReprepareSample::Measured(bytes) => {
                            lease.bytes = bytes;
                            lease.reprepares = current;
                        }
                        ReprepareSample::Unmeasurable => {
                            // The slot leaves the gauge exactly once and the
                            // anchor is prepared transiently below: an
                            // unmeasurable reader is an accounting event, never a
                            // query error.
                            table.query_statements().discard_anchor(anchor, lease);
                            return read_metadata_anchor_transient(table);
                        }
                    }
                    return Ok((metadata, anchor, Some(lease)));
                }
                Err(error) => {
                    table.query_statements().discard_anchor(anchor, lease);
                    return Err(error);
                }
            }
        }
    }
    read_metadata_anchor_transient(table)
}

/// The operation-local metadata anchor: prepared, stepped to its one row, and
/// owned by the cursor as a transient (never admitted) statement.
pub(super) fn read_metadata_anchor_transient(
    table: &DiskAnnTable,
) -> Result<(Metadata, Statement<'static>, Option<AnchorLease>)> {
    let mut anchor = table.connection().prepare(&metadata_sql(table))?;
    let outcome = (|| -> Result<Metadata> {
        if anchor.step()? != Step::Row {
            return Err(corrupt("DiskANN metadata missing"));
        }
        table.metadata_from_row(&anchor)
    })();
    match outcome {
        Ok(metadata) => Ok((metadata, anchor, None)),
        Err(error) => {
            let _ = anchor.finish();
            Err(error)
        }
    }
}

/// Reads one published generation, reusing `QSLOT_GENERATION` when retained.
///
/// A cold prepare is staged instead of admitted: the operation has not proved
/// its snapshot yet, and `admitted_cap` for this operation is not known until
/// the reader split runs.
pub(super) fn read_generation(
    table: &DiskAnnTable,
    id: u64,
    retain: bool,
    pending: &mut PendingSetupStmts,
) -> Result<Generation> {
    let pooled = with_pooled_reader(
        table,
        QSLOT_GENERATION,
        retain,
        RefusedReuse::ReturnSlot,
        |_| true,
        |statement| {
            reset_reader(statement)?;
            statement.bind_i64(1, checked_id(id)?)?;
            table.generation_row(id, statement)
        },
    );
    if let Some(outcome) = pooled {
        return outcome;
    }
    let mut statement = table.connection().prepare(&generation_sql(table))?;
    let outcome = (|| -> Result<Generation> {
        statement.bind_i64(1, checked_id(id)?)?;
        table.generation_row(id, &mut statement)
    })();
    match outcome {
        Ok(generation) => {
            stage_pending(pending, QSLOT_GENERATION, statement, retain);
            Ok(generation)
        }
        Err(error) => {
            let _ = statement.finish();
            Err(error)
        }
    }
}

/// Reads the retired-entry count, reusing `QSLOT_RETIRED_COUNT` when retained.
pub(super) fn read_retired_count(
    table: &DiskAnnTable,
    generation: &Generation,
    retain: bool,
    pending: &mut PendingSetupStmts,
) -> Result<u64> {
    let read = |statement: &mut Statement<'static>| -> Result<u64> {
        statement.bind_i64(1, checked_id(generation.generation_id)?)?;
        if statement.step()? != Step::Row {
            return Err(corrupt("DiskANN retired count is missing"));
        }
        let count = nonnegative(statement, 0, "retired count")?;
        if statement.step()? != Step::Done {
            return Err(corrupt("DiskANN retired count is not unique"));
        }
        Ok(count)
    };
    let pooled = with_pooled_reader(
        table,
        QSLOT_RETIRED_COUNT,
        retain,
        RefusedReuse::ReturnSlot,
        |_| true,
        |statement| {
            reset_reader(statement)?;
            read(statement)
        },
    );
    if let Some(outcome) = pooled {
        return outcome;
    }
    let mut statement = table
        .connection()
        .prepare(&retired_count_sql(table.names()))?;
    let outcome = read(&mut statement);
    match outcome {
        Ok(count) => {
            stage_pending(pending, QSLOT_RETIRED_COUNT, statement, retain);
            Ok(count)
        }
        Err(error) => {
            let _ = statement.finish();
            Err(error)
        }
    }
}

/// PRAGMA of the quoted schema name, reusing its retained slot when present.
///
/// A retained `PRAGMA` slot is reset and stepped exactly like the other setup
/// reads. A cold one is staged for the post-verify commit. A host authorizer
/// that denies the pragma finalizes the slot and degrades to `Ok(None)` instead
/// of failing a query Format 7 would have served.
pub(super) fn read_schema_pragma(
    table: &DiskAnnTable,
    pragma: &str,
    slot: usize,
    retain: bool,
    pending: &mut PendingSetupStmts,
) -> Result<Option<i64>> {
    let read = |statement: &mut Statement<'static>| -> Result<i64> {
        if statement.step()? != Step::Row {
            return Err(corrupt("DiskANN schema pragma returned no row"));
        }
        let value = statement.column_i64(0)?;
        if statement.step()? != Step::Done {
            return Err(corrupt("DiskANN schema pragma returned more than one row"));
        }
        Ok(value)
    };
    let pooled = with_pooled_reader(
        table,
        slot,
        retain,
        RefusedReuse::ReturnSlot,
        |_| true,
        |statement| {
            reset_reader(statement)?;
            read(statement)
        },
    );
    if let Some(outcome) = pooled {
        return pragma_value(outcome);
    }
    let sql = format!(
        "PRAGMA {}.{pragma}",
        quote_identifier(&table.names().schema)?
    );
    let mut statement = match table.connection().prepare(&sql) {
        Ok(statement) => statement,
        // A denied prepare is the same authorizer denial as a denied step.
        Err(error) => return pragma_value(Err(error)),
    };
    let outcome = read(&mut statement);
    match outcome {
        Ok(value) => {
            stage_pending(pending, slot, statement, retain);
            Ok(Some(value))
        }
        Err(error) => {
            let _ = statement.finish();
            pragma_value(Err(error))
        }
    }
}

/// PRAGMA of the quoted schema name that reports cross-connection commits (D2.2).
pub(super) fn read_data_version(
    table: &DiskAnnTable,
    retain: bool,
    pending: &mut PendingSetupStmts,
) -> Result<Option<i64>> {
    read_schema_pragma(
        table,
        "data_version",
        QSLOT_PRAGMA_DATA_VERSION,
        retain,
        pending,
    )
}

/// PRAGMA of the quoted schema name that reports same-connection DDL changes.
pub(super) fn read_schema_version(
    table: &DiskAnnTable,
    retain: bool,
    pending: &mut PendingSetupStmts,
) -> Result<Option<i64>> {
    read_schema_pragma(
        table,
        "schema_version",
        QSLOT_PRAGMA_SCHEMA_VERSION,
        retain,
        pending,
    )
}

/// Finalizes the readers that were not committed (D3.3 Priority 5 decline).
///
/// A survivor that came from the retained pool still holds its
/// `query_stmt_retained` credit (taking a slot does not un-count it), so it may
/// only leave through `QueryStatements::discard_taken`. A freshly prepared
/// survivor was never admitted and is finalized directly.
pub(super) fn finalize_survivors(
    pool: &mut QueryStatements,
    survivors: Vec<(ReaderShape, Statement<'static>, usize, i32, bool)>,
) {
    for (_, statement, bytes, reprepares, pooled) in survivors {
        match pooled_exit(pooled, false) {
            PooledExit::Discard => pool.discard_taken(RetainedQueryStmt {
                statement,
                bytes,
                reprepares,
            }),
            PooledExit::Return | PooledExit::Finish => {
                let _ = statement.finish();
            }
        }
    }
}

/// Finalizes the shadow-stamp statement without admitting it.
pub(super) fn discard_stamped(pool: &mut QueryStatements, stamped: StampedStatement) {
    match stamped {
        StampedStatement::Retained { retained } => pool.discard_taken(retained),
        StampedStatement::Fresh { statement, .. } => {
            let _ = statement.finish();
        }
    }
}

/// Whether a checked-out anchor lease still belongs to the pool's Tier-B epoch.
///
/// `evict()`/`evict_tier_b()` advance the epoch and reclaim every leased byte,
/// so a lease from an older epoch must never be charged again, never demote a
/// resident Tier-B reader and never be replaced. Leaving it untouched is what
/// lets `x_close` -> `return_anchor` observe the mismatch, finalize the anchor
/// and release its retained gauge credit exactly once.
pub(super) fn anchor_lease_charges(lease: &AnchorLease, pool_epoch: u64) -> bool {
    lease.tier_b_epoch == pool_epoch
}

/// Refreshes admission-time bytes/counter after a transparent reprepare.
///
/// Returns `false` when SQLite no longer measures the statement, so the caller
/// finalizes it instead of retaining an unknown footprint.
pub(super) fn refresh_retained_measurement(
    statement: &Statement<'static>,
    bytes: &mut usize,
    reprepares: &mut i32,
) -> bool {
    let current = statement.reprepares();
    if current == *reprepares {
        return true;
    }
    let Some(measured) = statement.memory_used() else {
        return false;
    };
    *bytes = measured;
    *reprepares = current;
    true
}

/// Resolves one survivor whose reprepare counter moved but that SQLite can no
/// longer measure.
///
/// A pooled survivor still holds exactly one `QUERY_STMT_RETAINED` credit, so
/// finalizing it directly would leak that credit forever; it must leave through
/// `QueryStatements::discard_taken`, which finalizes it and releases the credit
/// exactly once. A freshly prepared survivor was never admitted, so it is only
/// finalized and the gauge never moves.
pub(super) fn release_unmeasured_survivor(
    pool: &mut QueryStatements,
    statement: Statement<'static>,
    bytes: usize,
    reprepares: i32,
    pooled: bool,
) {
    let retained = RetainedQueryStmt {
        statement,
        bytes,
        reprepares,
    };
    if pooled {
        pool.discard_taken(retained);
    } else {
        let _ = retained.statement.finish();
    }
}

/// Commits this operation's survived statements after `guard.verify` (D3.3 P5).
///
/// Every admission is bounded twice: by the fresh Tier-B cursor (`tier_b_budget`)
/// and by the pool's exact `admitted_cap`, which the pre-`open_navigation` split
/// already carved out of the navigation cache's slice. Tier-A survivors are put
/// back into the slots they came from or admitted within the cap, and anything
/// that no longer fits is finalized instead of retained.
///
/// `generation_id` is recorded on the pool only here, after the mutation guard
/// proved the snapshot did not move: every reader above was prepared for exactly
/// that generation, so the next publish can compare against it and evict.
#[allow(clippy::too_many_arguments)]
pub(super) fn commit_query_statements(
    table: &DiskAnnTable,
    admitted_cap: usize,
    tier_b_budget: usize,
    generation_id: u64,
    anchor: &mut Statement<'static>,
    anchor_lease: &mut Option<AnchorLease>,
    survivors: Vec<(ReaderShape, Statement<'static>, usize, i32, bool)>,
    mut staged: Vec<StagedReader>,
    stamped: StampedStatement,
    pending: &mut PendingSetupStmts,
) {
    let mut pool = table.query_statements();
    pool.set_admitted_cap(admitted_cap);
    pool.set_generation_id(generation_id);
    for (shape, statement, mut bytes, mut reprepares, pooled) in survivors {
        if !refresh_retained_measurement(&statement, &mut bytes, &mut reprepares) {
            release_unmeasured_survivor(&mut pool, statement, bytes, reprepares, pooled);
            continue;
        }
        let retained = RetainedQueryStmt {
            statement,
            bytes,
            reprepares,
        };
        let Some(slot) = shape.slot() else {
            // No route reader is slot-less today; a pooled one would still hold
            // its credit, so it is released through the pool.
            match pooled_exit(pooled, false) {
                PooledExit::Discard => pool.discard_taken(retained),
                PooledExit::Return | PooledExit::Finish => {
                    let _ = retained.statement.finish();
                }
            }
            continue;
        };
        if !pooled {
            if pool.try_admit_within_cap(slot, retained) {
                note_query_stmt_miss();
            }
            continue;
        }
        // A pooled survivor must go back through the pool. `put()` decrements the
        // gauge only when it finalizes an unmeasurable reprepare, so an
        // unexpectedly occupied slot (or an out-of-range slot) is released here
        // instead of silently leaking its credit.
        match pooled_exit(true, pool.slot_bytes(slot) == 0) {
            PooledExit::Return => {
                pool.put(slot, retained);
            }
            PooledExit::Discard => pool.discard_taken(retained),
            PooledExit::Finish => {
                let _ = retained.statement.finish();
            }
        }
    }
    // Tier-A lazy readers come after the retained route readers and before any
    // Tier-B byte, so a tight `tier_b_budget` can never displace
    // `RerankPoint`/`NodeIdentity` (D3.3 Priority 2 then 5).
    for entry in &mut staged {
        if commit_stage(entry.slot) != CommitStage::TierA {
            continue;
        }
        let Some(statement) = entry.statement.take() else {
            continue;
        };
        if !refresh_retained_measurement(&statement, &mut entry.bytes, &mut entry.reprepares) {
            let _ = statement.finish();
            continue;
        }
        let retained = RetainedQueryStmt {
            statement,
            bytes: entry.bytes,
            reprepares: entry.reprepares,
        };
        if pool.try_admit_within_cap(entry.slot, retained) {
            note_query_stmt_miss();
        }
    }
    // Tier-B is offered strictly inside the reserved budget, highest value
    // first: the metadata anchor that holds this cursor's snapshot, then the
    // mutation stamp, then the setup/pragma reads.
    let mut cursor = ReaderAllowance::new(tier_b_budget);
    let mut tier_b_open = true;
    if let Some(lease) = *anchor_lease {
        // A lease issued before this operation's generation-change eviction was
        // already reclaimed: `evict()` zeroed `leased_anchor_bytes` and advanced
        // the epoch. Charging it again would double-count, `evict_tier_b()` would
        // drop a resident reader for a phantom overrun, and overwriting
        // `*anchor_lease` would hide the stale epoch from `return_anchor` - the
        // only place that may finalize this anchor and release its gauge credit
        // exactly once. So a stale lease is left completely untouched.
        if anchor_lease_charges(&lease, pool.tier_b_epoch())
            && cursor.offer_non_closing(Some(lease.bytes)).is_none()
        {
            // The leased anchor no longer fits: advancing the epoch makes
            // `x_close` finalize it instead of returning an over-budget slot.
            pool.evict_tier_b();
            tier_b_open = false;
        }
    } else if let Some(bytes) = measure_statement(anchor) {
        let reprepares = anchor.reprepares();
        if cursor.offer_non_closing(Some(bytes)).is_some() {
            let lease = pool.register_new_anchor(bytes, reprepares);
            *anchor_lease = Some(lease);
            note_query_stmt_miss();
        }
    }
    if !tier_b_open {
        discard_stamped(&mut pool, stamped);
        pending.finish_all();
        finalize_staged(&mut staged);
        pool.trim_to_cap();
        return;
    }
    match stamped {
        StampedStatement::Retained { retained } => {
            if cursor.offer_non_closing(Some(retained.bytes)).is_some() {
                pool.put(QSLOT_SHADOW_STAMP, retained);
            } else {
                pool.discard_taken(retained);
            }
        }
        StampedStatement::Fresh { statement, bytes } => match bytes {
            Some(bytes) if cursor.offer_non_closing(Some(bytes)).is_some() => {
                let retained = RetainedQueryStmt {
                    reprepares: statement.reprepares(),
                    statement,
                    bytes,
                };
                if pool.try_admit_within_cap(QSLOT_SHADOW_STAMP, retained) {
                    note_query_stmt_miss();
                }
            }
            _ => {
                let _ = statement.finish();
            }
        },
    }
    pending.commit(&mut pool, &mut cursor);
    // Tier-B lazy readers last: the frozen-root score reader is the lowest
    // priority slot, so a tight budget declines it instead of any Tier-A reader.
    for entry in &mut staged {
        if commit_stage(entry.slot) != CommitStage::TierB {
            continue;
        }
        let Some(statement) = entry.statement.take() else {
            continue;
        };
        if !refresh_retained_measurement(&statement, &mut entry.bytes, &mut entry.reprepares) {
            let _ = statement.finish();
            continue;
        }
        if !commit_admits(CommitStage::TierB, tier_b_budget)
            || cursor.offer_non_closing(Some(entry.bytes)).is_none()
        {
            let _ = statement.finish();
            continue;
        }
        let retained = RetainedQueryStmt {
            statement,
            bytes: entry.bytes,
            reprepares: entry.reprepares,
        };
        if pool.try_admit_within_cap(entry.slot, retained) {
            note_query_stmt_miss();
        }
    }
    finalize_staged(&mut staged);
    pool.trim_to_cap();
}
