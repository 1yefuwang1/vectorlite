use super::*;

/// The published generation's retired-entry identities, resolved once at
/// operation start inside the metadata anchor's snapshot.
#[derive(Debug)]
pub(super) enum Retired {
    /// The invariant count was zero: every state-0 node is live, no reads.
    Empty,
    /// A dense `N/8`-byte authenticated bitmap, admitted either from the warm
    /// navigation cache (`from_cache`) or from the cold decoupled loader.
    Admitted {
        bitmap: RetiredBitmap,
        from_cache: bool,
    },
    /// The set could not be admitted: the whole query uses the three-table path.
    Unavailable,
}
impl Retired {
    /// Whether this native local id is a retired navigation bridge.
    ///
    /// The loader proves the bitmap is dense, unique and inside the published
    /// population, so one O(1) bit lookup answers membership exactly.
    pub(super) fn contains_native(&self, native: u32) -> bool {
        match self {
            Self::Empty => false,
            Self::Admitted { bitmap, .. } => bitmap.contains_native(native),
            Self::Unavailable => false,
        }
    }
    pub(super) fn retained_bytes(&self) -> usize {
        match self {
            Self::Admitted { bitmap, .. } => bitmap.retained_bytes(),
            _ => 0,
        }
    }
    pub(super) fn is_from_cache(&self) -> bool {
        matches!(
            self,
            Self::Admitted {
                from_cache: true,
                ..
            }
        )
    }
    /// Takes the bitmap for the navigation-cache commit; membership is no longer
    /// consulted after the traversal and rerank completed.
    pub(super) fn take_bitmap(&mut self) -> Option<RetiredBitmap> {
        match std::mem::replace(self, Self::Empty) {
            Self::Admitted { bitmap, .. } => Some(bitmap),
            other => {
                *self = other;
                None
            }
        }
    }
    pub(super) fn is_unavailable(&self) -> bool {
        matches!(self, Self::Unavailable)
    }
}

pub(super) struct PublishedGraph<'a, 'f> {
    pub(super) table: &'a DiskAnnTable,
    pub(super) generation: Generation,
    /// Anchored metadata revision of this operation. A scored row's retirement
    /// revision must never exceed it (D4/D10 row 4 interval bound).
    pub(super) revision: u64,
    pub(super) budget: Budget,
    pub(super) readers: Readers,
    pub(super) decode: Vec<f32>,
    pub(super) retired: Retired,
    /// Bytes charged to the retired bitmap for the copied core allowance. It is
    /// separate from `readers.pinned_total` so the bitmap is subtracted exactly
    /// once on both `NavRoute::Cached` and `NavRoute::Local`.
    pub(super) retired_reserved: usize,
    /// True when the retired set could not be admitted: every traversal read
    /// uses the three-table scalar path so eligibility never weakens.
    pub(super) fallback: bool,
    /// Resolved-rowid carry; None when the D6 allowance could not cover it.
    pub(super) carry: Option<CarryRing>,
    /// Active quantized traversal: the code-slab scorer plus the bounded top-R
    /// collector. None on every exact FP32 route (quantization=none, a declined
    /// quantizer slice, or the three-table fallback).
    pub(super) quant: Option<QuantTraversal<'a>>,
    /// This operation's navigation-cache entry, if any (D1). It is owned here
    /// while the traversal runs so both the cached slab scoring and the cached
    /// adjacency lookups can reach it through disjoint field borrows, and it
    /// leaves through take() so only a verified operation commits it back.
    pub(super) nav_cache: Option<NavCache>,
    /// Byte ceiling this entry was shrunk to; every lazy admission honours it.
    pub(super) nav_cap: usize,
    /// Total navigation-cache ceiling the operation may commit (including a
    /// retirement bitmap that is currently leased into `retired`).
    pub(super) nav_commit_cap: usize,
    /// Whether the cached RowidMap hit was already noted for this operation.
    pub(super) rowid_map_hit_noted: bool,
    /// The SQL filter set the quantized traversal serves. With a set, both the
    /// scored batch and `rowid()` resolve the real public rowid so core's
    /// `filter.contains` decision stays exact; without one, liveness is decided in
    /// RAM from the retire-maintained set and the native local id is a sufficient
    /// acceptance hint.
    pub(super) filter: Option<&'f RowidSet>,
    /// `(public_rowid, entry_id)` of every accepted quantized rerank row, so the
    /// accepted-row projection can prove the projected entry id is the scored one.
    pub(super) scored_entries: Vec<(u64, u64)>,
    /// Real (release-active) post-processing boundary. Only decision reads taken
    /// while this is set populate the carry.
    pub(super) in_post_process: bool,
    /// Whether this operation may reuse and commit retained query statements
    /// (D5 `force_query_readers_off` clears it for exactly one operation).
    pub(super) retain: bool,
    /// The `PRAGMA schema_version` this operation read while probing the
    /// navigation cache; the lazy projection's fast-path mid-cursor mutation
    /// guard uses it to skip the ten-table stamp.
    pub(super) schema_version: Option<i64>,
    /// Tier-B statement bytes reserved away from the copied core allowance when
    /// `open_navigation()` fell through to `NavRoute::Local`, where the
    /// navigation cache does not exist and the core would otherwise receive them.
    pub(super) reserved_tier_b: usize,
    /// Cold lazy route readers this operation prepared but may not admit until
    /// `commit_query_statements` runs (D3.3 Priority 5): `QSLOT_NODE_EXPAND`,
    /// `QSLOT_EXACT_UNFILTERED`, `QSLOT_EXACT_POINT` and
    /// `QSLOT_CURRENT_VERIFY` as Tier-A, and `QSLOT_ROOT_SCORE` as Tier-B. The
    /// exact route's `QSLOT_ROOT_NODE` is the one Tier-B reader staged through
    /// `PendingSetupStmts` instead, because it is bounded by the exact envelope
    /// before it steps and charged at commit after the anchor and the stamp.
    /// Staging keeps `admitted_cap` closed for the whole traversal, so a
    /// mid-traversal lazy reader can never displace a retained route reader.
    pub(super) staged: Vec<StagedReader>,
    /// Reused while converting a validated neighbor list into the four-byte
    /// adjacency the navigation cache stores. The expansion still returns an
    /// owned `Vec<u64>` because `GraphStore::neighbors` requires that contract.
    pub(super) adj_scratch: Vec<u32>,
    #[cfg(debug_assertions)]
    pub(super) phase: Phase,
}

impl<'a, 'f> PublishedGraph<'a, 'f> {
    /// Copied core allowance: readers and the retired bitmap are disjoint from
    /// `REPREPARE_HEADROOM`, and both are charged exactly once on every route.
    pub(super) fn graph_core_bytes(&self) -> usize {
        self.budget.core_bytes(
            self.readers
                .admitted_total()
                .saturating_add(self.retired_reserved),
        )
    }

    /// Notes the cached-RowidMap hit once per operation.
    pub(super) fn note_rowid_map_hit(&mut self) {
        if !self.rowid_map_hit_noted {
            self.rowid_map_hit_noted = true;
            note(Verb::RowidMapHit);
        }
    }

    /// O(1) filter hint from the resident RowidMap, excluding retired bridges.
    pub(super) fn rowid_map_hint(&mut self, id: u64, set: &RowidSet) -> Option<u64> {
        self.nav_cache.as_ref().and_then(NavCache::rowid_map)?;
        self.note_rowid_map_hit();
        let local = u32::try_from(id).ok()?;
        if self.retired.contains_native(local) {
            return None;
        }
        self.nav_cache
            .as_ref()
            .and_then(NavCache::rowid_map)
            .and_then(|map| map.get(local))
            .filter(|rowid| set.contains(rowid))
    }

    /// Releases the filtered traversal's RowidMap pin after search completion.
    pub(super) fn clear_rowid_map_pin(&mut self) {
        if let Some(cache) = self.nav_cache.as_mut() {
            cache.set_pin_rowid_map(false);
        }
    }

    /// Prepares and measures only the route's needed readers against the shared
    /// admission cursor, in priority order.
    ///
    /// Preparation is attempted only while the envelope is open: the first shape
    /// whose measured size does not fit closes admission, and no lower-priority
    /// shape is built or prepared after that, so "unused shapes are never
    /// prepared" holds. A shape whose SQL cannot be built, whose prepare fails
    /// (including the Debug-only forced failure), or whose MEMUSED is unavailable
    /// is silently scalar-only and does not end admission. Admission never raises
    /// a setup error; a rejected local statement is finalized by Drop and its
    /// shape keeps HEAD's scalar prepare/finalize path.
    pub(super) fn admit_readers(&mut self, plan: &ReaderPlan, cursor: &mut ReaderAllowance) {
        for &shape in plan.as_slice() {
            if cursor.closed() {
                break;
            }
            // Priority 2a: reuse an already-retained Tier-A slot. It is never
            // re-measured or re-prepared, so a warm query #2 does zero MEMUSED
            // samples, zero prepares and zero finalizes for this shape. The
            // Debug forced-failure bit is left untouched: it selects the next
            // *prepare* of that shape, and a reused slot never prepares one.
            if !self.readers.force_demote {
                if let Some(slot) = shape.slot() {
                    if let Some(retained) = take_pooled(self.table, slot) {
                        if shape == ReaderShape::RerankPoint {
                            note_point_slot(
                                point_columns(self.generation.build.quantization)
                                    .current
                                    .is_some(),
                            );
                        }
                        let bytes = retained.bytes;
                        match cursor.offer(Some(bytes)) {
                            Some(admitted) => {
                                // Remember that this shape came from the pool so
                                // the commit step puts it back instead of
                                // re-admitting it.
                                self.readers
                                    .retain_retained(shape, retained.statement, admitted);
                            }
                            None => {
                                // The slot no longer fits this operation's
                                // allowance: return it unchanged and keep the
                                // admission closed exactly as a fresh decline.
                                self.table.query_statements().put(slot, retained);
                            }
                        }
                        continue;
                    }
                }
            }
            let Some(sql) = shape.sql(self.table, &self.generation) else {
                continue;
            };
            let Ok(statement) = self.prepare_reader(shape, &sql) else {
                continue;
            };
            if shape == ReaderShape::RerankPoint {
                note_point_slot(
                    point_columns(self.generation.build.quantization)
                        .current
                        .is_some(),
                );
            }
            if let Some(bytes) = cursor.offer(measure_statement(&statement)) {
                self.readers.retain(shape, statement, bytes);
            }
        }
    }
    /// Offers the carry as the operation's last admitted shape (D6 order:
    /// retired shape, node readers, then the carry) with non-closing decline.
    ///
    /// The ring's fixed (L + 1) slots plus container slack are pinned
    /// non-demotably, exactly like the retired Vec's bytes. When the cursor
    /// declines (tight budgets) or the Debug-only hook disables it, the
    /// operation keeps the final loop on ordinary charged NodeIdentity reads.
    pub(super) fn admit_carry(
        &mut self,
        effective_l: usize,
        forced_off: bool,
        cursor: &mut ReaderAllowance,
    ) -> Result<()> {
        if forced_off {
            return Ok(());
        }
        let capacity = carry_capacity(effective_l)?;
        let Some(admitted) = cursor.offer_non_closing(Some(carry_bytes(effective_l))) else {
            return Ok(());
        };
        note_carry_admission(admitted);
        self.readers.pin(admitted);
        self.carry = Some(CarryRing::with_capacity(capacity)?);
        Ok(())
    }
    /// Prepares one reader shape, honoring the Debug-only forced-failure hook.
    ///
    /// The hook selects shapes by ReaderShape::mask and fails only the next
    /// attempt for each selected shape. A forced failure is a real prepare
    /// dispatch with invalid SQL, so the attempt counter sees it while the
    /// successful-prepare counter does not, and the shape silently falls back to
    /// the scalar path exactly like any other admission prepare failure.
    pub(super) fn prepare_reader(
        &self,
        shape: ReaderShape,
        sql: &str,
    ) -> Result<Statement<'static>> {
        prepare_reader_sql(self.table, shape, sql)
    }
    /// Releases the gauge credit of every pooled reader this operation finalized.
    ///
    /// A statement taken out of `QueryStatements` stays counted until it is put
    /// back or discarded; demotion, an unmeasurable reprepare and a failed
    /// operation finalize it here, so the pool is charged exactly once.
    pub(super) fn flush_obsolete(&mut self) {
        if self.readers.obsolete.is_empty() {
            return;
        }
        let obsolete = std::mem::take(&mut self.readers.obsolete);
        for retained in obsolete {
            self.table.query_statements().discard_taken(retained);
        }
    }
    /// Restores a completed reader and samples it, or finalizes the affected
    /// reader on a failed read while preserving the primary error.
    pub(super) fn finish_reader<T>(
        &mut self,
        shape: ReaderShape,
        statement: Statement<'static>,
        outcome: Result<T>,
    ) -> Result<T> {
        match outcome {
            Ok(value) => {
                self.readers.restore(shape, statement);
                self.readers.note_read(shape);
                self.flush_obsolete();
                Ok(value)
            }
            Err(error) => {
                // The read failed with the statement checked out, so the shape's
                // slot is empty and `finish_all` will never see it. Recover its
                // pooled origin first: a retained read must leave the gauge
                // through `discard_taken`, exactly once.
                let (bytes, pooled) = self.readers.abandon(shape);
                match pooled_exit(pooled, false) {
                    PooledExit::Discard => {
                        self.table
                            .query_statements()
                            .discard_taken(RetainedQueryStmt {
                                statement,
                                bytes: bytes.unwrap_or(0),
                                reprepares: i32::MIN,
                            });
                    }
                    // A statement this operation prepared itself carries no
                    // gauge credit.
                    PooledExit::Return | PooledExit::Finish => {
                        let _ = statement.finish();
                    }
                }
                Err(error)
            }
        }
    }
    /// Finalizes every retained reader before knn returns. A primary error is
    /// never replaced by a cleanup error.
    pub(super) fn finish_readers<T>(&mut self, result: Result<T>) -> Result<T> {
        let cleanup = self.readers.finish_all();
        self.flush_obsolete();
        match result {
            Err(error) => Err(error),
            Ok(value) => cleanup.map(|()| value),
        }
    }
    /// Switches the instrumentation phase to traversal on the first expansion.
    pub(super) fn enter_traversal(&mut self) {
        #[cfg(debug_assertions)]
        {
            if self.phase == Phase::Setup {
                self.phase = Phase::Traversal;
            }
        }
    }
    /// Attributes one charged rowid() resolution to its instrumentation phase.
    /// This never changes a visit, a statement, or a result. Carry hits/misses
    /// are recorded separately by rowid() itself.
    pub(super) fn note_rowid_phase(&self) {
        #[cfg(debug_assertions)]
        match self.phase {
            Phase::Setup => note(Verb::Setup),
            Phase::Traversal => {}
            Phase::PostProcess => note(Verb::Decision),
            Phase::Final => {}
        }
    }
    /// Identity-only read that also reports the frozen entry id: retire-maintained
    /// eligibility on a format-served route, current-based classification on the
    /// D3 fallback (whose join has no slot identity to report).
    pub(super) fn identity_roles(
        &mut self,
        id: u64,
    ) -> Result<(NodeState, Option<u64>, Option<u64>)> {
        if self.fallback {
            note(Verb::Identity3Table);
            note(Verb::Fallback3Table);
            return fallback_identity_scalar(self.table, &self.generation, self.revision, id)
                .map(|(state, rowid)| (state, rowid, None));
        }
        note(Verb::NodeIdentity);
        let Some(mut statement) = self.readers.take(ReaderShape::NodeIdentity) else {
            return node_identity_scalar(self.table, &self.generation, &self.retired, id);
        };
        note_reader_execution();
        let outcome = node_identity_read(&self.generation, &self.retired, &mut statement, id);
        self.finish_reader(ReaderShape::NodeIdentity, statement, outcome)
    }
    /// Identity-only read without the entry id, exactly as HEAD charges it.
    pub(super) fn identity(&mut self, id: u64) -> Result<(NodeState, Option<u64>)> {
        self.identity_roles(id)
            .map(|(state, rowid, _)| (state, rowid))
    }
    /// Scored-candidate vector read: the frozen root still reads its node row,
    /// every live candidate reads its RerankPoint row (published identity,
    /// canonical entries interval/vector and the `current` entry id), and the D3
    /// fallback keeps HEAD's three-table projection.
    ///
    /// Scoring ignores the `current` column: Format 5 validated current
    /// membership at projection time on this route, and a quantized generation
    /// that fell back to FP32 traversal keeps exactly that behaviour.
    pub(super) fn score_vector(
        &mut self,
        id: u64,
        action: &mut dyn FnMut(StoredVector<'_>) -> Result<()>,
    ) -> Result<()> {
        self.budget.visit()?;
        if self.fallback {
            note(Verb::Fallback3Table);
            return fallback_vector_scalar(
                self.table,
                &self.generation,
                self.revision,
                id,
                &mut self.decode,
                action,
            );
        }
        note(Verb::Scored);
        if Some(id) == self.generation.root_local_id {
            // The frozen root's node-row score read has its own lazily admitted
            // Tier-B slot, so a warm `quantization=none` query prepares and
            // finalizes nothing for the start point. A quantized route never
            // reaches here: it scores the root from its setup-time code distance.
            if self.retain {
                if let Some(mut retained) = take_pooled(self.table, QSLOT_ROOT_SCORE) {
                    let outcome = root_score_read(
                        self.table,
                        &self.generation,
                        &self.retired,
                        &mut retained.statement,
                        id,
                        &mut self.decode,
                        action,
                    );
                    return match outcome {
                        Ok(()) => {
                            self.table
                                .query_statements()
                                .put(QSLOT_ROOT_SCORE, retained);
                            Ok(())
                        }
                        Err(error) => {
                            self.table.query_statements().discard_taken(retained);
                            Err(error)
                        }
                    };
                }
            }
            // A cold prepare is a real host prepare, never the Debug
            // forced-failure hook: that hook selects `ReaderShape` prepares and
            // the root score is not one of them. It is staged as a Tier-B reader
            // and admitted only after `guard.verify()`, so a tight budget commits
            // the Tier-A readers first and can decline this slot outright.
            let sql = root_score_sql(self.table);
            let staged = {
                let table = self.table;
                let retain = self.retain;
                let generation = &self.generation;
                let retired = &self.retired;
                let decode = &mut self.decode;
                let staged = &mut self.staged;
                staged_read(
                    staged,
                    retain,
                    QSLOT_ROOT_SCORE,
                    || table.connection().prepare(&sql).ok(),
                    |statement| {
                        root_score_read(table, generation, retired, statement, id, decode, action)
                    },
                )
            };
            if let Some(outcome) = staged {
                return outcome;
            }
            let mut statement = self.table.connection().prepare(&sql)?;
            let outcome = root_score_read(
                self.table,
                &self.generation,
                &self.retired,
                &mut statement,
                id,
                &mut self.decode,
                action,
            );
            return finish(statement, outcome);
        }
        note(Verb::RerankPoint);
        // A retained RerankPoint is reused here with require_current = false, so a
        // quantized generation that declined its slice or stores a kind-0 fallback
        // header keeps exactly Format-5's projection-time semantics; a
        // quantization=none generation holds the two-table NodeScore form.
        let columns = point_columns(self.generation.build.quantization);
        let mut deliver =
            |_state: NodeState, _rowid: u64, _entry: u64, vector: StoredVector<'_>| action(vector);
        let Some(mut statement) = self.readers.take(ReaderShape::RerankPoint) else {
            return rerank_point_scalar(
                self.table,
                &self.generation,
                &self.retired,
                self.revision,
                id,
                columns,
                false,
                &mut self.decode,
                &mut deliver,
            );
        };
        note_reader_execution();
        let outcome = rerank_point_read(
            self.table,
            &self.generation,
            &self.retired,
            self.revision,
            &mut statement,
            id,
            columns,
            false,
            &mut self.decode,
            &mut deliver,
        );
        self.finish_reader(ReaderShape::RerankPoint, statement, outcome)
    }
    /// One chunk of HEAD's default with_vectors_batch loop: a rowid read and a
    /// vector read, each charging one visit before its validation.
    pub(super) fn scalar_batch_slot(
        &mut self,
        index: usize,
        id: u64,
        need_rowid: bool,
        action: &mut VectorBatchAction<'_>,
    ) -> Result<()> {
        let rowid = if need_rowid { self.rowid(id)? } else { None };
        self.with_vector(id, &mut |vector| action(index, id, rowid, vector))
    }

    /// Batch slot: one RerankPoint read per scored candidate replaces HEAD's
    /// identity plus vector pair. The rowid charge and the eligibility decide
    /// still precede the vector charge and payload validation, so visit totals
    /// match HEAD; a missing retained reader keeps HEAD's two-statement scalar
    /// path unchanged.
    pub(super) fn batch_slot(
        &mut self,
        index: usize,
        id: u64,
        need_rowid: bool,
        action: &mut VectorBatchAction<'_>,
    ) -> Result<()> {
        // The fallback route and the frozen root (which has no entries row) keep
        // HEAD's two-statement scalar path: a charged rowid read plus a charged
        // vector read, so visit totals never depend on the rerank reader.
        if self.fallback || Some(id) == self.generation.root_local_id {
            return self.scalar_batch_slot(index, id, need_rowid, action);
        }
        let Some(mut statement) = self.readers.take(ReaderShape::RerankPoint) else {
            return self.scalar_batch_slot(index, id, need_rowid, action);
        };
        note_reader_execution();
        note(Verb::RerankPoint);
        note(Verb::Scored);
        let outcome = (|| {
            if need_rowid {
                self.budget.visit()?;
            }
            self.budget.visit()?;
            let mut deliver =
                |state: NodeState, rowid: u64, _entry: u64, vector: StoredVector<'_>| {
                    let resolved = if state == NodeState::Live {
                        Some(rowid)
                    } else {
                        None
                    };
                    deliver_batch_vector(action, index, id, need_rowid, resolved, vector)
                };
            rerank_point_read(
                self.table,
                &self.generation,
                &self.retired,
                self.revision,
                &mut statement,
                id,
                point_columns(self.generation.build.quantization),
                false,
                &mut self.decode,
                &mut deliver,
            )
        })();
        self.finish_reader(ReaderShape::RerankPoint, statement, outcome)
    }

    pub(super) fn exact(
        &mut self,
        query: &[f32],
        k: usize,
        filter: &SearchFilter<'_>,
    ) -> Result<Vec<SearchResult>> {
        let mut results = Vec::new();
        reserve(&mut results, k)?;
        match filter {
            SearchFilter::Equals(rowid) => self.exact_scan(query, k, Some(*rowid), &mut results)?,
            SearchFilter::In(ids) => {
                self.exact_in_chunks(query, k, ids, &mut results)?;
            }
            SearchFilter::None => self.exact_scan(query, k, None, &mut results)?,
        }
        Ok(results)
    }
    /// Exact stream scan: the unfiltered reader for a full stream, the point
    /// reader for one rowid probe (including IN loops and misses).
    pub(super) fn exact_scan(
        &mut self,
        query: &[f32],
        k: usize,
        rowid: Option<u64>,
        results: &mut Vec<SearchResult>,
    ) -> Result<()> {
        if rowid.is_some_and(|r| r > i64::MAX as u64) {
            return Ok(());
        }
        let shape = if rowid.is_some() {
            ReaderShape::ExactPoint
        } else {
            ReaderShape::ExactUnfiltered
        };
        if let Some(mut statement) = self.readers.take(shape) {
            note_reader_execution();
            let outcome = exact_stream(
                self.table,
                &self.generation,
                &mut self.budget,
                &mut self.decode,
                &mut statement,
                query,
                k,
                rowid,
                results,
            );
            return self.finish_reader(shape, statement, outcome);
        }
        // D2: the stream shape is never admitted eagerly on a graph route. A
        // retained slot is still reused when it exists (an earlier exact route
        // admitted it), and only a genuinely cold shortfall prepares one.
        let sql = exact_sql(self.table, rowid.is_some(), true);
        let pooled = {
            let table = self.table;
            let retain = self.retain;
            let generation = &self.generation;
            let budget = &mut self.budget;
            let decode = &mut self.decode;
            pooled_read(table, retain, shape, |statement| {
                exact_stream(
                    table, generation, budget, decode, statement, query, k, rowid, results,
                )
            })
        };
        if let Some(outcome) = pooled {
            note_reader_execution();
            return outcome;
        }
        // D3.3: a cold shortfall reader is staged operation-locally and admitted
        // only after `guard.verify()`; the pool's envelope stays closed now.
        if let Some(slot) = shape.slot() {
            let staged = {
                let table = self.table;
                let retain = self.retain;
                let generation = &self.generation;
                let budget = &mut self.budget;
                let decode = &mut self.decode;
                let staged = &mut self.staged;
                staged_read(
                    staged,
                    retain,
                    slot,
                    || table.connection().prepare(&sql).ok(),
                    |statement| {
                        exact_stream(
                            table, generation, budget, decode, statement, query, k, rowid, results,
                        )
                    },
                )
            };
            if let Some(outcome) = staged {
                return outcome;
            }
        }
        // Retention is off or the cold prepare failed: HEAD's transient reader.
        let mut statement = self.table.connection().prepare(&sql)?;
        let outcome = exact_stream(
            self.table,
            &self.generation,
            &mut self.budget,
            &mut self.decode,
            &mut statement,
            query,
            k,
            rowid,
            results,
        );
        finish(statement, outcome)
    }
    /// One neighbour expansion read (D2.3).
    ///
    /// `NodeExpand` is deliberately absent from the admission plan so a warm
    /// navigation-cache hit prepares nothing: the first real adjacency miss takes
    /// the retained slot when one exists, and only a genuinely cold operation
    /// prepares a transient reader, admitting it within `admitted_cap` after the
    /// read drained.
    pub(super) fn node_expand_into(&mut self, id: u64, ids: &mut Vec<u64>) -> Result<()> {
        if let Some(mut statement) = self.readers.take(ReaderShape::NodeExpand) {
            note_reader_execution();
            let outcome =
                node_expand_read(&self.generation, &self.retired, &mut statement, id, ids);
            return self.finish_reader(ReaderShape::NodeExpand, statement, outcome);
        }
        let pooled = {
            let table = self.table;
            let retain = self.retain;
            let generation = &self.generation;
            let retired = &self.retired;
            pooled_read(table, retain, ReaderShape::NodeExpand, |statement| {
                node_expand_read(generation, retired, statement, id, ids)
            })
        };
        if let Some(outcome) = pooled {
            note_reader_execution();
            return outcome;
        }
        let Some(sql) = node_expand_sql(self.table, self.generation.build.physical_degree()) else {
            return node_expand_scalar(self.table, &self.generation, &self.retired, id, ids);
        };
        // D3.3: the first cold expansion stages the reader operation-locally. It
        // is admitted only after `guard.verify()`, so a mid-traversal lazy reader
        // can never displace a retained route reader.
        let staged = {
            let table = self.table;
            let retain = self.retain;
            let generation = &self.generation;
            let retired = &self.retired;
            let staged = &mut self.staged;
            staged_read(
                staged,
                retain,
                QSLOT_NODE_EXPAND,
                || prepare_reader_sql(table, ReaderShape::NodeExpand, &sql).ok(),
                |statement| node_expand_read(generation, retired, statement, id, ids),
            )
        };
        if let Some(outcome) = staged {
            return outcome;
        }
        // Retention is off, or the forced/exhausted prepare kept HEAD's exact
        // scalar prepare/finalize expansion.
        let Ok(mut statement) = self.prepare_reader(ReaderShape::NodeExpand, &sql) else {
            return node_expand_scalar(self.table, &self.generation, &self.retired, id, ids);
        };
        let outcome = node_expand_read(&self.generation, &self.retired, &mut statement, id, ids);
        finish(statement, outcome)
    }
    /// Proves every accepted row still resolves through `current` (D1.2).
    ///
    /// The routes whose traversal shape never joined `diskann_current`
    /// (`quantization=none`, a kind-0 fallback header, a declined quantizer slice
    /// and the exact streams) verify each winner here, charging exactly one owner
    /// visit per row, so D10's current-membership corruption checks stay
    /// identical on `SELECT rowid, distance`. The projection verb is deliberately
    /// not noted: this is an eligibility read, not a projected vector.
    pub(super) fn verify_current_rows(&mut self, results: &[SearchResult]) -> Result<()> {
        if results.is_empty() {
            return Ok(());
        }
        // The vector-less point shape is taken once for the whole pass.
        if self.retain {
            if let Some(mut retained) = take_pooled(self.table, QSLOT_CURRENT_VERIFY) {
                let outcome = current_verify_pass(
                    &self.generation,
                    &mut self.budget,
                    &mut retained.statement,
                    results,
                );
                return match outcome {
                    Ok(()) => {
                        self.table
                            .query_statements()
                            .put(QSLOT_CURRENT_VERIFY, retained);
                        Ok(())
                    }
                    Err(error) => {
                        self.table.query_statements().discard_taken(retained);
                        Err(error)
                    }
                };
            }
        }
        let sql = exact_sql(self.table, true, false);
        let staged = {
            let table = self.table;
            let retain = self.retain;
            let generation = &self.generation;
            let budget = &mut self.budget;
            let staged = &mut self.staged;
            staged_read(
                staged,
                retain,
                QSLOT_CURRENT_VERIFY,
                || table.connection().prepare(&sql).ok(),
                |statement| current_verify_pass(generation, budget, statement, results),
            )
        };
        if let Some(outcome) = staged {
            return outcome;
        }
        // Retention is off or the cold prepare failed: HEAD's transient verifier.
        let mut statement = self.table.connection().prepare(&sql)?;
        let outcome =
            current_verify_pass(&self.generation, &mut self.budget, &mut statement, results);
        finish(statement, outcome)
    }
    /// Releases the streaming code reader and drops the bulk code buffer.
    ///
    /// Called explicitly on both the success and failure paths of the quantized
    /// traversal, before any rerank read, so no BLOB handle, SQL slab statement or
    /// slab payload outlives the traversal.
    pub(super) fn release_code_store(&mut self) -> Result<()> {
        match self.quant.as_mut() {
            Some(quant) => quant.store.close(),
            None => Ok(()),
        }
    }
    /// Runs Format 7's exact FP32 traversal plus its shortfall fallback.
    ///
    /// Used by every route that serves exact vectors instead of code slabs: the
    /// three-table fallback, quantization=none, a valid kind-0 header, a declined
    /// quantizer slice, and a warm entry that caches adjacency only.
    pub(super) fn search_exact(
        &mut self,
        config: &GraphConfig,
        normalized: &[f32],
        count: usize,
        override_l: Option<usize>,
        filter: &SearchFilter<'_>,
    ) -> Result<Vec<SearchResult>> {
        let set = match filter {
            SearchFilter::In(ids) => Some(*ids),
            _ => None,
        };
        let found = diskann_core::search(self, config, normalized, count, override_l, set)?;
        if found.len() < count {
            // Same owner budget; never reset visits or search raw current rows.
            self.exact(normalized, count, filter)
        } else {
            Ok(found)
        }
    }
    /// Format 7's operation-local navigation for one graph route (D5/D6.1).
    ///
    /// Builds the per-operation quantizer slice and traverses it, or traverses
    /// exact FP32 vectors when the slice is not admitted. An already validated
    /// header is handed in by a declined cold navigation cache, so the header and
    /// trailing-slab reads happen at most once per operation.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn search_operation_local(
        &mut self,
        config: &mut GraphConfig,
        normalized: &[f32],
        count: usize,
        base_l: usize,
        search_l: usize,
        core_floor: Option<usize>,
        force_blob_open_fail: bool,
        header: Option<&CodeHeader>,
        override_l: Option<usize>,
        filter: &SearchFilter<'_>,
        root_payload: Option<&[u8]>,
    ) -> Result<Vec<SearchResult>> {
        // Without a valid whole-core floor there is no quantizer slice at all.
        let Some(core_floor) = core_floor else {
            return self.search_exact(config, normalized, count, override_l, filter);
        };
        let quantized = if self.fallback {
            None
        } else {
            match header {
                Some(header) => self.setup_quantizer_with_header(
                    header,
                    normalized,
                    root_payload,
                    count,
                    base_l,
                    core_floor,
                    force_blob_open_fail,
                )?,
                None => self.setup_quantizer(
                    normalized,
                    root_payload,
                    count,
                    base_l,
                    core_floor,
                    force_blob_open_fail,
                )?,
            }
        };
        let Some((traversal, max_vector_bytes)) = quantized else {
            return self.search_exact(config, normalized, count, override_l, filter);
        };
        // The traversal owns the whole quantizer slice, so the core receives
        // exactly the remainder (>= the reserved floor).
        config.limits.max_vector_bytes = max_vector_bytes;
        self.quant = Some(traversal);
        let set = match filter {
            SearchFilter::In(ids) => Some(*ids),
            _ => None,
        };
        let search =
            diskann_core::search_candidates(self, config, normalized, count, Some(search_l), set);
        // Explicit cleanup on BOTH paths: the BLOB handle, the SQL slab
        // statement and every resident code byte are released before the rerank
        // reads any canonical row.
        let cleanup = self.release_code_store();
        let found = match search {
            Ok(found) => {
                cleanup?;
                found
            }
            Err(error) => {
                let _ = cleanup;
                return Err(error);
            }
        };
        self.rerank(&found, count, normalized, filter)
    }
    /// Applies the deferred navigation-cache decision to this operation (D6.1).
    ///
    /// Every precondition is checked before either cache-key pragma is prepared,
    /// so a budget with no post-reader surplus, the Debug hook, a nested lease and
    /// an uncommitted write transaction each execute zero pragma prepares. A warm
    /// entry returns a traversal built from cached parameters alone; a cold route
    /// reads the root exactly once and admits the entry only when every D5 gate
    /// holds, handing the already validated header back otherwise.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn open_navigation(
        &mut self,
        taken: Option<NavCache>,
        allowed: bool,
        identity: &NavIdentity,
        query: &[f32],
        count: usize,
        base_l: usize,
        eligible: usize,
        surplus: usize,
        core_floor: usize,
        force_blob_open_fail: bool,
        early_probe: Option<(Option<i64>, Option<i64>)>,
        retired_count: u64,
        pending: &mut PendingSetupStmts,
    ) -> Result<NavRoute<'a>> {
        let mut taken = taken;
        if !allowed {
            // No probe at all: zero pragma prepares, and any taken entry is
            // released so no unverified navigation state survives.
            evict_nav_cache(taken.take());
            return Ok(NavRoute::Local(
                None,
                read_root(self.table, &self.generation)?,
            ));
        }
        // The two cache-key probes run once, inside the open anchor. Only a
        // primary SQLITE_AUTH degrades; every other status propagates verbatim
        // after the taken entry is released. An early warm-retirement probe that
        // already read them is reused verbatim, so the same operation never
        // prepares the two pragmas twice.
        let (data_version, schema_version) = match early_probe {
            Some(probed) => probed,
            None => {
                let data_version = match read_data_version(self.table, self.retain, pending) {
                    Ok(value) => value,
                    Err(error) => {
                        evict_nav_cache(taken.take());
                        return Err(error);
                    }
                };
                let schema_version = match read_schema_version(self.table, self.retain, pending) {
                    Ok(value) => value,
                    Err(error) => {
                        evict_nav_cache(taken.take());
                        return Err(error);
                    }
                };
                (data_version, schema_version)
            }
        };
        // The lazy projection's fast-path mid-cursor guard re-steps this exact
        // value later, so it is captured here instead of being read twice.
        if schema_version.is_some() {
            self.schema_version = schema_version;
        }
        let (Some(data_version), Some(schema_version)) = (data_version, schema_version) else {
            // A host authorizer denied a probe: cross-query caching is off for
            // this operation, which still succeeds through Format 7.
            evict_nav_cache(taken.take());
            return Ok(NavRoute::Local(
                None,
                read_root(self.table, &self.generation)?,
            ));
        };
        let current_key = navigation_key(
            identity,
            &self.generation,
            data_version,
            schema_version,
            retired_count,
        );
        // The retirement bitmap has already been leased into `self.retired`
        // before this point, and `graph_core_bytes()` already subtracted it from
        // the core allowance, so `surplus` is the cache ceiling with the bitmap
        // excluded. The cache may fill with slabs/adjacency/RowidMap up to it,
        // and the post-commit ceiling adds the bitmap back exactly once, so
        // `put_retired` on a warm churned commit never triggers a spurious
        // `shrink_to` of the entry it has just restored.
        self.nav_commit_cap = nav_commit_ceiling(surplus, self.retired_reserved);
        let cache_surplus = surplus;
        // The cache geometry follows the PUBLISHED generation's quantization,
        // not the table declaration: a maintenance override may have switched
        // the serving graph between quantized and exact FP32 traversal.
        let unquantized_table = self.generation.build.quantization == QuantizationMode::None;
        // Warm hit: the key, the cache mode and the byte budget must all hold, and
        // the entry must survive the shrink to this query's ceiling.
        let warm = warm_entry(
            &mut taken,
            &current_key,
            unquantized_table,
            cache_surplus,
            count,
            base_l,
            eligible,
        )?;
        if let Some((nav_cap, r_cap)) = warm {
            note(Verb::NavCacheHit);
            let mut cache = taken.take().expect("a warm hit takes the entry");
            // Every setup step below is fallible and the entry has already left
            // the table, so the whole warm-hit setup is one fallible step: any
            // `Err` releases the entry through the D7 eviction path, which keeps
            // `NAV_CACHE_BYTES` exact and records the eviction, instead of
            // dropping a committed entry's gauge credit on the floor.
            let prepared = (|| -> Result<Option<QuantTraversal<'a>>> {
                if cache.is_quantized() {
                    // A quantization=none entry stores no codes: there is no map
                    // to load and the legacy NodeIdentity reader already serves
                    // its filter checks, so the optional scan never runs for it.
                    ensure_rowid_map(
                        self.table,
                        &self.generation,
                        self.filter,
                        &mut cache,
                        nav_cap,
                    )?;
                }
                // A quantized entry rebuilds only the per-query scorer: the frozen
                // root encoding and the parsed parameters come from the cache, and no
                // root, header or parameter read happens at all.
                let Some((header, _, layout, params)) = cache.quant_params() else {
                    return Ok(None);
                };
                let (scorer, root_distance) =
                    QuantScorer::from_cached(params, query).map_err(quant_corrupt)?;
                let mut top_r: Vec<(f32, u32)> = Vec::new();
                reserve(&mut top_r, r_cap.saturating_add(1))?;
                let store = open_cached_lazy_codes(
                    self.table,
                    &self.generation,
                    header,
                    layout,
                    force_blob_open_fail,
                )?;
                Ok(Some(QuantTraversal {
                    scorer,
                    store,
                    root_distance,
                    top_r,
                    r_cap,
                    distances: Vec::new(),
                    order: Vec::new(),
                    slab_of: Vec::new(),
                }))
            })();
            let traversal = match prepared {
                Ok(traversal) => traversal,
                Err(error) => {
                    evict_nav_cache(Some(cache));
                    return Err(error);
                }
            };
            if rowid_map_pin_needed(&cache, self.filter.is_some()) {
                cache.set_pin_rowid_map(true);
            }
            self.nav_cache = Some(cache);
            self.nav_cap = nav_cap;
            // An adjacency-only entry keeps the exact FP32 traversal but still
            // hands the core exactly the floor its cache does not occupy.
            return Ok(NavRoute::Cached(traversal, core_floor));
        }
        // Cold: the entry is stale or cannot represent this budget.
        evict_nav_cache(taken.take());
        note(Verb::NavCacheMiss);
        let root_payload = read_root(self.table, &self.generation)?;
        if unquantized_table {
            // quantization=none stores no codes at all: adjacency only.
            return Ok(self.cold_unquantized_cache(
                current_key,
                cache_surplus,
                core_floor,
                root_payload,
            ));
        }
        // A quantized table validates the header and the trailing-slab geometry
        // exactly once, then decides from the header alone (D5).
        let header = read_code_header(self.table, &self.generation)?;
        check_trailing_slabs(self.table, &self.generation, &header)?;
        if header.effective_kind == EffectiveQuantizer::None {
            // A valid one-row kind-0 overflow fallback: adjacency only, and
            // Format 7 never reads a code slab for it either. The validated header
            // still travels on so the operation-local path never re-reads it.
            let route =
                self.cold_unquantized_cache(current_key, cache_surplus, core_floor, root_payload);
            return Ok(match route {
                NavRoute::Local(None, payload) => NavRoute::Local(Some(header), payload),
                other => other,
            });
        }
        let Some(payload) = root_payload.as_deref() else {
            return Ok(NavRoute::Local(Some(header), root_payload));
        };
        let r_cap = rerank_capacity(header.effective_kind, count, base_l, eligible)?;
        if r_cap == 0 {
            return Ok(NavRoute::Local(Some(header), root_payload));
        }
        let metric = build_metric(self.table.space().distance_type)?;
        let dimension = self.table.space().dim;
        let query_fixed = quant_lut_bytes(&header)?
            .saturating_add(top_r_bytes(r_cap)?)
            .saturating_add(STREAMING_RETAINED_BYTES);
        let nav_cap = cache_surplus.saturating_sub(query_fixed);
        let setup_peak =
            setup_peak_bytes(&header, r_cap).map_err(|error| too_big(error.to_string()))?;
        let build_peak = CachedQuantParams::build_peak_bytes(&header, r_cap)
            .map_err(|error| too_big(error.to_string()))?;
        let base = NavCache::estimated_quantized_base_bytes(&header)
            .map_err(|error| too_big(error.to_string()))?;
        // Every cold gate is decided BEFORE the parameter block is read, and the
        // validated header travels on so the operation-local setup never repeats
        // the header or trailing-slab reads.
        if setup_peak > cache_surplus
            || build_peak > cache_surplus
            || base
                .saturating_add(SLAB_MAX_BYTES)
                .saturating_add(SLAB_ENTRY_OVERHEAD)
                > nav_cap
        {
            return Ok(NavRoute::Local(Some(header), root_payload));
        }
        let param_bytes = read_param_bytes(self.table, &self.generation, &header)?;
        if param_hash64(&param_bytes) != header.params_hash64 {
            return Err(corrupt("DiskANN quantized parameter checksum mismatch"));
        }
        let mut root_vector: Vec<f32> = Vec::new();
        decode_vector_into(payload, dimension, &mut root_vector)?;
        let params = CachedQuantParams::from_params(&header, &param_bytes, metric, &root_vector)
            .map_err(quant_corrupt)?;
        // Only the parsed parameters and the frozen root encoding survive.
        drop(param_bytes);
        drop(root_vector);
        let layout = CodeSlabs {
            stride: usize::try_from(header.code_stride)
                .map_err(|_| too_big("DiskANN code stride overflow"))?,
            per_slab: usize::try_from(header.vectors_per_slab)
                .map_err(|_| too_big("DiskANN vectors-per-slab overflow"))?,
            population: usize::try_from(header.population)
                .map_err(|_| too_big("DiskANN code population overflow"))?,
            code_slabs: header.code_slabs,
        };
        let first_code_slab = 1u32
            .checked_add(header.param_chunks)
            .ok_or_else(|| corrupt("DiskANN code slab key overflow"))?;
        let mut cache =
            NavCache::new_quantized(current_key, header, first_code_slab, layout, params);
        // Defense in depth: the retained base must still fit the slice it was
        // admitted against before anything is attached to the traversal.
        if cache
            .base_bytes()
            .saturating_add(SLAB_MAX_BYTES)
            .saturating_add(SLAB_ENTRY_OVERHEAD)
            > nav_cap
        {
            return Ok(NavRoute::Local(Some(header), root_payload));
        }
        ensure_rowid_map(
            self.table,
            &self.generation,
            self.filter,
            &mut cache,
            nav_cap,
        )?;
        let Some((_, _, _, params)) = cache.quant_params() else {
            return Ok(NavRoute::Local(Some(header), root_payload));
        };
        let (scorer, root_distance) =
            QuantScorer::from_cached(params, query).map_err(quant_corrupt)?;
        drop(root_payload);
        let mut top_r: Vec<(f32, u32)> = Vec::new();
        reserve(&mut top_r, r_cap.saturating_add(1))?;
        let store = open_cached_lazy_codes(
            self.table,
            &self.generation,
            &header,
            layout,
            force_blob_open_fail,
        )?;
        let traversal = QuantTraversal {
            scorer,
            store,
            root_distance,
            top_r,
            r_cap,
            distances: Vec::new(),
            order: Vec::new(),
            slab_of: Vec::new(),
        };
        if rowid_map_pin_needed(&cache, self.filter.is_some()) {
            cache.set_pin_rowid_map(true);
        }
        self.nav_cache = Some(cache);
        self.nav_cap = nav_cap;
        Ok(NavRoute::Cached(Some(traversal), core_floor))
    }
    /// Scores one batch from the warm navigation cache's slabs (D6.2).
    ///
    /// The steady-state path is the fast one, and it is a single optimistic pass:
    /// every candidate is scored in caller order from the resident slab it lands
    /// in, with one map lookup per candidate, and the pass stops at the first slab
    /// the cache does not hold. A fully warm batch therefore allocates no
    /// permutation, fills no slab table and returns without sorting anything.
    ///
    /// Only a batch with at least one miss plans its tail: those slots are sorted
    /// by (slab, index) so batched misses still coalesce into one validated read
    /// and one admission per slab, while the prefix's hits keep costing zero
    /// SQLite calls and zero extra lookups.
    pub(super) fn score_batch_cached(&mut self, ids: &[u64], root_id: u64) -> Result<()> {
        let len = ids.len();
        let Self {
            quant,
            nav_cache,
            nav_cap,
            ..
        } = self;
        let Some(quant) = quant.as_mut() else {
            return Ok(());
        };
        let Some(cache) = nav_cache.as_mut() else {
            return Ok(());
        };
        let cap = *nav_cap;
        let stride = quant.store.layout.stride;
        let per_slab = quant.store.layout.per_slab;
        quant.distances.clear();
        reserve(&mut quant.distances, len)?;
        quant.distances.resize(len, 0.0);
        let mut first_miss: Option<usize> = None;
        for (index, &id) in ids.iter().enumerate() {
            if id == root_id {
                // The frozen root is scored from its setup-time code distance
                // and never touches a slab.
                quant.distances[index] = quant.root_distance;
                continue;
            }
            let slab = quant.store.layout.slab_of(id).ok_or_else(|| {
                corrupt("DiskANN scored candidate is outside the code population")
            })?;
            let Some(codes) = cache.get_slab(slab) else {
                first_miss = Some(index);
                break;
            };
            note(Verb::NavCacheSlabHit);
            let offset = (id as usize - slab as usize * per_slab) * stride;
            quant.distances[index] = quant
                .scorer
                .score_code(&codes[offset..offset + stride])
                .map_err(quant_corrupt)?;
        }
        let Some(start_miss) = first_miss else {
            // Fully warm: nothing was allocated for an ordering that would only
            // permute hits.
            return Ok(());
        };
        // Plan only the unplanned tail: the prefix is already scored and resident.
        quant.order.clear();
        reserve(&mut quant.order, len - start_miss)?;
        quant.order.extend(start_miss..len);
        quant.slab_of.clear();
        reserve(&mut quant.slab_of, len - start_miss)?;
        for (offset, &id) in ids[start_miss..].iter().enumerate() {
            if id == root_id {
                quant.slab_of.push(u32::MAX);
                quant.distances[start_miss + offset] = quant.root_distance;
                continue;
            }
            let slab = quant.store.layout.slab_of(id).ok_or_else(|| {
                corrupt("DiskANN scored candidate is outside the code population")
            })?;
            quant.slab_of.push(slab);
        }
        {
            let slab_of = &quant.slab_of;
            quant
                .order
                .sort_unstable_by_key(|&index| (slab_of[index - start_miss], index));
        }
        let planned = quant.order.len();
        let mut at = 0usize;
        while at < planned {
            let slab = quant.slab_of[quant.order[at] - start_miss];
            if slab == u32::MAX {
                at += 1;
                continue;
            }
            let mut end = at + 1;
            while end < planned && quant.slab_of[quant.order[end] - start_miss] == slab {
                end += 1;
            }
            let base = slab as usize * per_slab;
            if let Some(codes) = cache.get_slab(slab) {
                note(Verb::NavCacheSlabHit);
                for &index in &quant.order[at..end] {
                    let offset = (ids[index] as usize - base) * stride;
                    quant.distances[index] = quant
                        .scorer
                        .score_code(&codes[offset..offset + stride])
                        .map_err(quant_corrupt)?;
                }
            } else {
                let stored = quant
                    .store
                    .layout
                    .stored_len(slab)
                    .ok_or_else(|| corrupt("DiskANN quantized code slab length overflow"))?;
                note(Verb::NavCacheSlabMiss);
                // One read per missed slab. When the cache can still take this
                // slab, the bytes are read straight into the box that is admitted,
                // so the buffer is never copied a second time; a declined
                // admission hands that same box back and is scored from directly.
                let mut spare: Option<Box<[u8]>> = None;
                let mut admitted = false;
                if cache.can_admit_slab(stored, cap) {
                    let mut buf: Vec<u8> = Vec::new();
                    reserve(&mut buf, stored)?;
                    buf.resize(stored, 0);
                    quant.store.read_into(slab, &mut buf)?;
                    match cache.try_insert_slab_boxed(slab, buf.into_boxed_slice(), cap) {
                        Ok(()) => admitted = true,
                        Err(boxed) => spare = Some(boxed),
                    }
                }
                let codes: &[u8] = match spare.as_deref() {
                    Some(spare) => spare,
                    None if admitted => cache
                        .get_slab(slab)
                        .ok_or_else(|| corrupt("DiskANN cached code slab disappeared"))?,
                    None => {
                        // The cache cannot take this slab: read into the reader's
                        // resident scratch buffer, which is reused as is, and let
                        // the borrow-based admission keep the old behaviour of
                        // serving from exactly the bytes it just validated.
                        let bytes = quant.store.lazy_read(slab, stored)?;
                        cache.try_insert_slab(slab, bytes, cap);
                        bytes
                    }
                };
                for &index in &quant.order[at..end] {
                    let offset = (ids[index] as usize - base) * stride;
                    quant.distances[index] = quant
                        .scorer
                        .score_code(&codes[offset..offset + stride])
                        .map_err(quant_corrupt)?;
                }
            }
            at = end;
        }
        Ok(())
    }

    /// Admits an adjacency-only entry when it fits the post-reader surplus.
    pub(super) fn cold_unquantized_cache(
        &mut self,
        key: CacheKey,
        surplus: usize,
        core_floor: usize,
        root_payload: Option<Vec<u8>>,
    ) -> NavRoute<'a> {
        let physical = self.generation.build.physical_degree();
        let fits = checked_product(physical, 4, "query adjacency")
            .map(|bytes| {
                NavCache::estimated_unquantized_base_bytes()
                    .saturating_add(bytes)
                    .saturating_add(ADJ_ENTRY_OVERHEAD)
                    <= surplus
            })
            .unwrap_or(false);
        if !fits {
            return NavRoute::Local(None, root_payload);
        }
        self.nav_cache = Some(NavCache::new_unquantized(key));
        self.nav_cap = surplus;
        NavRoute::Cached(None, core_floor)
    }
    /// Admits and builds the post-reader quantizer slice (D10 §2).
    ///
    /// Reads and validates the generation's code header first. Every caller that
    /// already holds a validated header uses setup_quantizer_with_header instead,
    /// so a declined cold navigation cache never repeats the header read or the
    /// trailing-slab probe (D5).
    pub(super) fn setup_quantizer(
        &mut self,
        query: &[f32],
        root_payload: Option<&[u8]>,
        count: usize,
        effective_l: usize,
        core_floor: usize,
        force_blob_open_fail: bool,
    ) -> Result<Option<(QuantTraversal<'a>, usize)>> {
        if self.generation.build.quantization == QuantizationMode::None
            || self.generation.total_count == 0
        {
            return Ok(None);
        }
        let header = read_code_header(self.table, &self.generation)?;
        // The one-seek trailing-slab probe runs for every quantized header,
        // including the kind-0 overflow fallback, so a deleted or extra slab row
        // always fails closed.
        check_trailing_slabs(self.table, &self.generation, &header)?;
        self.setup_quantizer_with_header(
            &header,
            query,
            root_payload,
            count,
            effective_l,
            core_floor,
            force_blob_open_fail,
        )
    }
    /// Builds the quantizer slice from an already validated header (D5).
    ///
    /// Returns the admitted traversal plus the max_vector_bytes GraphConfig must
    /// receive, or None when this generation must traverse with exact FP32
    /// vectors: a valid one-row kind-0 fallback header, a setup peak above the
    /// surplus, or a code store that a tight budget cannot cover. No admission
    /// decision here can fail a query that fits unquantized.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn setup_quantizer_with_header(
        &mut self,
        header: &CodeHeader,
        query: &[f32],
        root_payload: Option<&[u8]>,
        count: usize,
        effective_l: usize,
        core_floor: usize,
        force_blob_open_fail: bool,
    ) -> Result<Option<(QuantTraversal<'a>, usize)>> {
        if header.effective_kind == EffectiveQuantizer::None {
            return Ok(None);
        }
        let metric = build_metric(self.table.space().distance_type)?;
        let dimension = self.table.space().dim;
        let post_reader_core = self.graph_core_bytes().saturating_sub(self.reserved_tier_b);
        let quant_surplus = post_reader_core.saturating_sub(core_floor);
        let eligible = usize::try_from(self.generation.eligible_count)
            .map_err(|_| too_big("DiskANN eligible population overflow"))?;
        // Right-sized R per quantizer (v4/v5), always capped at the eligible set.
        let r_cap = rerank_capacity(header.effective_kind, count, effective_l, eligible)?;
        if r_cap == 0 {
            return Ok(None);
        }
        let top_r_bytes = top_r_bytes(r_cap)?;
        let setup_peak =
            setup_peak_bytes(header, r_cap).map_err(|error| too_big(error.to_string()))?;
        if setup_peak > quant_surplus {
            return Ok(None);
        }
        // Retained M * K LUT (or the scalar lookup buffer) plus the same 64-byte
        // slack the setup peaks reserve.
        let lut_bytes = quant_lut_bytes(header)?;
        let param_bytes = read_param_bytes(self.table, &self.generation, header)?;
        if param_hash64(&param_bytes) != header.params_hash64 {
            return Err(corrupt("DiskANN quantized parameter checksum mismatch"));
        }
        let payload =
            root_payload.ok_or_else(|| corrupt("DiskANN frozen root has no inline vector"))?;
        let mut root_vector: Vec<f32> = Vec::new();
        decode_vector_into(payload, dimension, &mut root_vector)?;
        let scorer = QuantScorer::from_params(header, &param_bytes, query, metric, &root_vector)
            .map_err(quant_corrupt)?;
        // The frozen root is scored through the same quantizer while its vector is
        // still live, so a start point or an edge back to the root never mixes
        // exact and quantized units.
        let root_distance = scorer
            .score_fp32_root(&root_vector)
            .map_err(quant_corrupt)?;
        // Only the LUT (and the cached root distance) survive: the raw parameter
        // chunks, the decoded shift/pivot tables and the root vector are dropped
        // here, before traversal.
        drop(param_bytes);
        drop(root_vector);
        let code_surplus = quant_surplus
            .saturating_sub(lut_bytes)
            .saturating_sub(top_r_bytes);
        let layout = CodeSlabs {
            stride: usize::try_from(header.code_stride)
                .map_err(|_| too_big("DiskANN code stride overflow"))?,
            per_slab: usize::try_from(header.vectors_per_slab)
                .map_err(|_| too_big("DiskANN vectors-per-slab overflow"))?,
            population: usize::try_from(header.population)
                .map_err(|_| too_big("DiskANN code population overflow"))?,
            code_slabs: header.code_slabs,
        };
        let total_code_bytes = checked_product(layout.population, layout.stride, "code slabs")?;
        let slab_count = usize::try_from(header.code_slabs)
            .map_err(|_| too_big("DiskANN code slab count overflow"))?;
        // The streaming-vs-bulk decision is made BEFORE the Debug hook is
        // consulted, so force_blob_open_fail always reaches SqlStreaming instead of
        // silently falling back into the InMemory bulk store.
        let prefer_memoized = total_code_bytes > MEMOIZED_BULK_THRESHOLD;
        let streaming_reachable =
            SLAB_MAX_BYTES.saturating_add(SLAB_READER_OVERHEAD) <= code_surplus;
        let store = if prefer_memoized {
            let memo_bytes = total_code_bytes
                .checked_add(slab_count)
                .and_then(|bytes| bytes.checked_add(SLAB_READER_OVERHEAD))
                .ok_or_else(|| too_big("DiskANN memoized code slab workspace overflow"))?;
            // A generation whose memoized workspace does not fit is not served by
            // the bulk store, but it is not declined either: the same reachability
            // test the bulk branch uses decides whether the uncached streaming
            // reader can still cover one slab. Only a generation that cannot cover
            // even that falls back to the exact FP32 traversal.
            let memoized = if memo_bytes <= code_surplus {
                open_memoized_codes(
                    self.table,
                    &self.generation,
                    header,
                    layout,
                    memo_bytes,
                    force_blob_open_fail,
                )?
            } else {
                None
            };
            match memoized {
                Some(store) => store,
                // An unavailable/denied incremental-BLOB handle falls through to
                // the uncached streaming path, never into the bulk store.
                None if streaming_reachable => open_streaming_codes(
                    self.table,
                    &self.generation,
                    header,
                    layout,
                    STREAMING_RETAINED_BYTES,
                    force_blob_open_fail,
                )?,
                None => return Ok(None),
            }
        } else if total_code_bytes.saturating_add(QUANT_SETUP_STMT_OVERHEAD) <= code_surplus {
            load_bulk_codes(
                self.table,
                &self.generation,
                header,
                layout,
                total_code_bytes,
            )?
        } else if streaming_reachable {
            open_streaming_codes(
                self.table,
                &self.generation,
                header,
                layout,
                STREAMING_RETAINED_BYTES,
                force_blob_open_fail,
            )?
        } else {
            return Ok(None);
        };
        let quant_retained = lut_bytes
            .checked_add(top_r_bytes)
            .and_then(|bytes| bytes.checked_add(store.retained))
            .ok_or_else(|| too_big("DiskANN quantized workspace overflow"))?;
        let max_vector_bytes = post_reader_core.saturating_sub(quant_retained);
        let mut top_r: Vec<(f32, u32)> = Vec::new();
        reserve(&mut top_r, r_cap.saturating_add(1))?;
        let traversal = QuantTraversal {
            scorer,
            store,
            root_distance,
            top_r,
            r_cap,
            distances: Vec::new(),
            order: Vec::new(),
            slab_of: Vec::new(),
        };
        Ok(Some((traversal, max_vector_bytes)))
    }
    /// Exact FP32 rerank of the collected top-R candidates (D10 §3).
    ///
    /// The traversal distances only select the candidate set. Every collected
    /// local id is re-read through RerankPoint (one charged owner visit and one
    /// `rerank` note each), validated against the published identity, the
    /// canonical interval, the retire-maintained set and, inside a quantized
    /// rerank, the `current` mapping, and scored with the same Highway FP32 kernel
    /// the exact route uses. A shortfall falls back to the exact route rather than
    /// returning fewer rows than requested.
    pub(super) fn rerank(
        &mut self,
        found: &[diskann::neighbor::Neighbor<u64>],
        count: usize,
        query: &[f32],
        filter: &SearchFilter<'_>,
    ) -> Result<Vec<SearchResult>> {
        let metric = self.table.space().distance_type;
        let dimension = self.table.space().dim;
        let Some(quant) = self.quant.as_mut() else {
            return Ok(Vec::new());
        };
        let r_cap = quant.r_cap;
        // The traversal's own candidates are read in place: the collector copies
        // at most r_cap entries, so nothing is allocated per candidate here.
        for neighbor in found {
            insert_top_r(
                &mut quant.top_r,
                r_cap,
                *neighbor.distance(),
                *neighbor.id() as u32,
            );
        }
        let candidates = std::mem::take(&mut quant.top_r);
        // The rerank reads the retained Slot 1 reader, so its column layout must
        // be the layout that reader was prepared with: the generation's own.
        // `require_current` fails closed if that layout has no current column.
        let columns = point_columns(self.generation.build.quantization);
        let mut reranked: Vec<(f32, u64, u64)> = Vec::new();
        reserve(&mut reranked, candidates.len())?;
        self.rerank_candidates_chunked(
            &candidates,
            query,
            filter,
            columns,
            metric,
            dimension,
            &mut reranked,
        )?;
        reranked.sort_unstable_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
        reranked.truncate(count);
        if reranked.len() < count {
            self.scored_entries.clear();
            return self.exact(query, count, filter);
        }
        self.scored_entries.clear();
        let mut results = Vec::new();
        reserve(&mut results, reranked.len())?;
        for (distance, rowid, entry) in reranked {
            self.scored_entries.push((rowid, entry));
            results.push(SearchResult::new(distance, rowid));
        }
        Ok(results)
    }
    pub(super) fn exact_in_chunks(
        &mut self,
        query: &[f32],
        k: usize,
        ids: &RowidSet,
        results: &mut Vec<SearchResult>,
    ) -> Result<()> {
        let ids: Vec<u64> = ids.iter().copied().collect();
        let sql = exact_chunk_sql(self.table, POINT_CHUNK);
        self.with_chunk_reader(QSLOT_EXACT_IN_CHUNK, sql, |graph, statement| {
            for chunk in ids.chunks(POINT_CHUNK) {
                for &rowid in chunk {
                    if rowid > i64::MAX as u64 {
                        continue;
                    }
                    graph.budget.visit()?;
                }
                reset_reader(statement)?;
                statement.bind_i64(1, checked_id(graph.generation.generation_id)?)?;
                for slot in 0..POINT_CHUNK {
                    let rowid = chunk.get(slot).copied().unwrap_or(u64::MAX);
                    if rowid > i64::MAX as u64 {
                        statement.bind_i64(slot + 2, -1)?;
                    } else {
                        statement.bind_i64(slot + 2, checked_id(rowid)?)?;
                    }
                }
                note_reader_execution();
                let mut seen = HashMap::new();
                while statement.step()? == Step::Row {
                    let (_, label) = exact_identity(&graph.generation, statement)?;
                    if seen.insert(label, ()).is_some() {
                        return Err(corrupt("DiskANN eligible count/rowid uniqueness mismatch"));
                    }
                    if !chunk.contains(&label) {
                        return Err(corrupt("DiskANN exact chunk returned an unrequested rowid"));
                    }
                    check_blob(statement, 6, 7, graph.table.vector_bytes(), "query vector")?;
                    let metric = graph.table.space().distance_type;
                    let dimension = graph.table.space().dim;
                    let mut distance = 0.0;
                    statement.with_column_blob(7, |bytes| {
                        with_decoded_vector(bytes, dimension, &mut graph.decode, &mut |vector| {
                            let vector = vector
                                .validate(dimension)
                                .map_err(|_| corrupt("DiskANN eligible vector invalid"))?;
                            distance = score(metric, query, vector)?;
                            Ok(())
                        })
                    })?;
                    insert_best(results, SearchResult::new(distance, label), k);
                }
            }
            Ok(())
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn rerank_candidates_chunked(
        &mut self,
        candidates: &[(f32, u32)],
        query: &[f32],
        filter: &SearchFilter<'_>,
        columns: PointColumns,
        metric: DistanceType,
        dimension: usize,
        reranked: &mut Vec<(f32, u64, u64)>,
    ) -> Result<()> {
        let locals: Vec<u64> = candidates
            .iter()
            .map(|(_, local)| u64::from(*local))
            .collect();
        let quantization = self.generation.build.quantization;
        let sql = rerank_chunk_sql(self.table, quantization, POINT_CHUNK);
        self.with_chunk_reader(QSLOT_RERANK_CHUNK, sql, |graph, statement| {
            for chunk in locals.chunks(POINT_CHUNK) {
                for _ in chunk {
                    graph.budget.visit()?;
                    note(Verb::Rerank);
                }
                reset_reader(statement)?;
                for slot in 0..POINT_CHUNK {
                    if let Some(&id) = chunk.get(slot) {
                        bind_chunk_node(&graph.generation, statement, slot + 1, id)?;
                    } else {
                        statement.bind_i64(slot + 1, -1)?;
                    }
                }
                note_reader_execution();
                let key_column = columns.payload + 1;
                let mut found = HashMap::new();
                while statement.step()? == Step::Row {
                    let packed = nonnegative(statement, key_column, "rerank node key")?;
                    let native = packed & 0xffff_ffff;
                    if !chunk.contains(&native) {
                        return Err(corrupt("DiskANN rerank chunk returned an unrequested node"));
                    }
                    if found.contains_key(&native) {
                        return Err(corrupt("DiskANN query node identity not unique"));
                    }
                    let mut row = None;
                    {
                        let mut deliver =
                            |state: NodeState, rowid: u64, entry: u64, vector: StoredVector<'_>| {
                                if state != NodeState::Live {
                                    return Ok(());
                                }
                                if let SearchFilter::In(set) = filter {
                                    if !set.contains(&rowid) {
                                        return Ok(());
                                    }
                                }
                                let vector = vector
                                    .validate(dimension)
                                    .map_err(|_| corrupt("DiskANN rerank vector invalid"))?;
                                row = Some((score(metric, query, vector)?, rowid, entry));
                                Ok(())
                            };
                        rerank_point_of(
                            graph.table,
                            &graph.generation,
                            &graph.retired,
                            graph.revision,
                            statement,
                            native,
                            columns,
                            true,
                            &mut graph.decode,
                            &mut deliver,
                        )?;
                    }
                    found.insert(native, row);
                }
                for &id in chunk {
                    match found.get(&id) {
                        Some(Some(row)) => reranked.push(*row),
                        Some(None) => {}
                        None => {
                            return Err(corrupt("DiskANN referenced query node/entry is missing"));
                        }
                    }
                }
            }
            Ok(())
        })
    }

    /// Reuses one retained shape-stable chunk reader across every chunk of this
    /// operation, then returns it to its Tier-B slot so a warm query prepares 0.
    pub(super) fn with_chunk_reader<W>(&mut self, slot: usize, sql: String, work: W) -> Result<()>
    where
        W: FnOnce(&mut Self, &mut Statement<'static>) -> Result<()>,
    {
        if self.retain {
            if let Some(mut retained) = take_pooled(self.table, slot) {
                let outcome = work(self, &mut retained.statement);
                return match outcome {
                    Ok(()) => {
                        self.table.query_statements().put(slot, retained);
                        Ok(())
                    }
                    Err(error) => {
                        self.table.query_statements().discard_taken(retained);
                        Err(error)
                    }
                };
            }
            if let Some(index) = self.staged.iter().position(|entry| entry.slot == slot) {
                if let Some(mut statement) = self.staged[index].statement.take() {
                    let outcome = work(self, &mut statement);
                    self.staged[index].statement = Some(statement);
                    return outcome;
                }
            }
            let mut statement = self.table.connection().prepare(&sql)?;
            let Some(bytes) = measure_statement(&statement) else {
                let outcome = work(self, &mut statement);
                let _ = statement.finish();
                return outcome;
            };
            let reprepares = statement.reprepares();
            let outcome = work(self, &mut statement);
            return match outcome {
                Ok(()) => {
                    self.staged.push(StagedReader {
                        slot,
                        statement: Some(statement),
                        bytes,
                        reprepares,
                    });
                    Ok(())
                }
                Err(error) => {
                    let _ = statement.finish();
                    Err(error)
                }
            };
        }
        let mut statement = self.table.connection().prepare(&sql)?;
        let outcome = work(self, &mut statement);
        let finish = statement.finish();
        outcome.and(finish)
    }

    /// The entry id the quantized rerank scored for one returned public rowid.
    pub(super) fn scored_entry(&self, rowid: u64) -> Option<u64> {
        self.scored_entries
            .iter()
            .find(|(scored, _)| *scored == rowid)
            .map(|(_, entry)| *entry)
    }
}
