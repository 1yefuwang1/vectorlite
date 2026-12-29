use super::*;

// --- Format-7 quantized navigation (D10 §2/§3) ------------------------------

/// Where the admitted navigation codes live for one operation.
///
/// Every variant is strictly operation-scoped and is released (handle closed,
/// statement finalized, buffers dropped) before the exact rerank reads a single
/// canonical row.
pub(super) enum CodeSource {
    /// Every slab resident: one sequential bulk scan copies all raw packed codes
    /// into one owned buffer, after verifying typeof(payload)='blob' and the exact
    /// expected byte length of every slab.
    InMemory,
    /// One invalidatable incremental-BLOB handle plus a per-slab loaded bitmap: a
    /// slab is read on its first touch and never again, so revisiting a slab
    /// nonconsecutively costs zero extra reads.
    MemoizedBlob { handle: Option<BlobHandle<'static>> },
    /// One invalidatable incremental-BLOB handle repointed per slab, keeping only
    /// the current slab bytes resident.
    BlobStreaming(Option<BlobHandle<'static>>),
    /// One bounded SQL point statement over slab_key, keeping only the current
    /// slab bytes resident.
    SqlStreaming(Option<Statement<'static>>),
    /// Warm navigation cache: resident slabs are scored straight from
    /// PublishedGraph::nav_cache, and a miss is read and validated through this
    /// operation-local lazy miss reader (D6.2). Nothing about the cache itself is
    /// borrowed here, so the slab store and the adjacency store can share it.
    CachedLazy(LazyMissReader),
}

/// Where a cached-lazy traversal's next slab miss is read from.
pub(super) enum LazyMissSource {
    /// No SQLite resource is held until the first miss actually needs one.
    Unopened,
    /// One invalidatable incremental-BLOB handle, reopened per missed slab.
    Blob(BlobHandle<'static>),
    /// One bounded SQL point statement over slab_key.
    Sql(Statement<'static>),
}

/// The `slab_key` a code slab id addresses within one generation's codes table.
///
/// The key is the generation id plus the slab's absolute index, so this is the one
/// place that decides how a local slab id maps onto a row. Every lazy read goes
/// through it, so the miss path and the reopen diagnosis can never disagree.
pub(super) fn code_slab_key(generation: u64, first_code_slab: u32, slab: u32) -> Result<i64> {
    pack_gen_key(
        generation,
        first_code_slab
            .checked_add(slab)
            .ok_or_else(|| corrupt("DiskANN quantized code slab key overflow"))?,
    )
}

/// Operation-local reader for the first slab the navigation cache does not hold.
///
/// It is deliberately lazy: a fully warm traversal opens nothing at all, while a
/// cold or partially warm one opens exactly one incremental-BLOB handle (when the
/// host offers one and the Debug hook permits it) or one bounded SQL statement.
/// Both validate the same three invariants Format 7's streaming readers validate
/// (reopen diagnosis, exact stored length, blob type), and both are closed in
/// release_code_store before any rerank read and on every error path.
pub(super) struct LazyMissReader {
    pub(super) source: LazyMissSource,
    /// The slab bytes most recently read; at most one slab is ever resident.
    ///
    /// The buffer is never shrunk and never re-zeroed while it already covers the
    /// next slab, so a stream of misses reuses one allocation instead of
    /// rewriting the whole slab body before every read.
    pub(super) scratch: Vec<u8>,
    /// The slab key the incremental-BLOB handle is already bound to.
    ///
    /// `open` binds the handle to its key, so the first read of that slab must not
    /// reopen a handle that is already positioned correctly: it would be a
    /// redundant host call per cold traversal. The first read consumes this, and
    /// every later miss reopens as before.
    pub(super) opened_key: Option<i64>,
    pub(super) force_blob_open_fail: bool,
}

impl LazyMissReader {
    pub(super) fn new(force_blob_open_fail: bool) -> Self {
        Self {
            source: LazyMissSource::Unopened,
            scratch: Vec::new(),
            opened_key: None,
            force_blob_open_fail,
        }
    }

    /// Reads and validates one missed slab, opening the reader on first use.
    ///
    /// The resident scratch buffer is reused whenever it already covers `stored`,
    /// so a miss never re-reserves (and never re-zeros) bytes that are about to be
    /// overwritten by the read itself. Callers that can hand the read straight to
    /// a buffer they keep use [Self::read_into] instead.
    pub(super) fn read<'s>(
        &'s mut self,
        table: &DiskAnnTable,
        generation: u64,
        first_code_slab: u32,
        slab: u32,
        stored: usize,
    ) -> Result<&'s [u8]> {
        let key = code_slab_key(generation, first_code_slab, slab)?;
        if matches!(self.source, LazyMissSource::Unopened) {
            self.open(table, key)?;
        }
        let resident = self.scratch.len();
        if resident < stored {
            // Exactly the shortfall: a buffer that is already large enough is
            // never re-reserved, and a grown one is never over-reserved. Only the
            // new tail is zeroed, and the read below overwrites all of it.
            reserve(&mut self.scratch, stored - resident)?;
            self.scratch.resize(stored, 0);
        }
        {
            let Self {
                source,
                opened_key,
                scratch,
                ..
            } = self;
            let dst = &mut scratch[..stored];
            match source {
                LazyMissSource::Blob(_) => {
                    Self::read_blob(source, opened_key, table, key, dst)?;
                }
                LazyMissSource::Sql(_) => Self::read_sql(source, key, dst)?,
                // open() either installs a reader or returns an error.
                LazyMissSource::Unopened => {
                    return Err(corrupt("DiskANN quantized code slab reader is closed"))
                }
            }
        }
        Ok(&self.scratch[..stored])
    }

    /// Reads and validates one missed slab straight into a caller-owned buffer.
    ///
    /// `dst` must be exactly the slab's stored length. The caller allocates it
    /// once - a slab the navigation cache can admit is read into the very box it is
    /// admitted as - so an admitted miss never copies its bytes twice.
    pub(super) fn read_into(
        &mut self,
        table: &DiskAnnTable,
        generation: u64,
        first_code_slab: u32,
        slab: u32,
        dst: &mut [u8],
    ) -> Result<()> {
        let key = code_slab_key(generation, first_code_slab, slab)?;
        if matches!(self.source, LazyMissSource::Unopened) {
            self.open(table, key)?;
        }
        let Self {
            source, opened_key, ..
        } = self;
        match source {
            LazyMissSource::Blob(_) => Self::read_blob(source, opened_key, table, key, dst),
            LazyMissSource::Sql(_) => Self::read_sql(source, key, dst),
            // open() either installs a reader or returns an error.
            LazyMissSource::Unopened => {
                Err(corrupt("DiskANN quantized code slab reader is closed"))
            }
        }
    }

    /// Opens the streaming reader on the first missed slab.
    ///
    /// The incremental-BLOB fast path is used when the host offers it and the
    /// Debug hook has not denied it; otherwise the bounded SQL point statement is
    /// prepared here, never a bulk load.
    pub(super) fn open(&mut self, table: &DiskAnnTable, key: i64) -> Result<()> {
        if !self.force_blob_open_fail {
            if let Some(handle) = table.connection().open_blob_ro(
                &table.names().schema,
                &table.names().base("diskann_generation_codes"),
                "payload",
                key,
            )? {
                self.source = LazyMissSource::Blob(handle);
                // The handle is already bound to `key`; remember that so the read
                // that follows does not reopen it.
                self.opened_key = Some(key);
                return Ok(());
            }
        }
        let projection = blob_projection("payload", SLAB_MAX_BYTES, false);
        let statement = table.connection().prepare(&format!(
            "SELECT {projection} FROM {} WHERE slab_key=?1",
            table.names().generation_codes
        ))?;
        self.source = LazyMissSource::Sql(statement);
        self.opened_key = None;
        Ok(())
    }

    /// Repoints the BLOB handle onto one slab and reads its validated bytes.
    ///
    /// `opened_key` carries the binding `open` just made, so the first read of a
    /// cold traversal reads through that handle instead of reopening it.
    pub(super) fn read_blob(
        source: &mut LazyMissSource,
        opened_key: &mut Option<i64>,
        table: &DiskAnnTable,
        key: i64,
        dst: &mut [u8],
    ) -> Result<()> {
        if opened_key.take() != Some(key) {
            let reopened = match source {
                LazyMissSource::Blob(handle) => handle.reopen(key),
                _ => return Err(corrupt("DiskANN quantized code slab reader is closed")),
            };
            if let Err(error) = reopened {
                // The failed reopen already invalidated the handle: close it so a
                // poisoned BLOB can never be reused and the open/close counters
                // balance.
                if let LazyMissSource::Blob(handle) =
                    std::mem::replace(source, LazyMissSource::Unopened)
                {
                    let _ = handle.close();
                }
                return Err(reopen_failure(table, error, key, dst.len()));
            }
        }
        let handle = match source {
            LazyMissSource::Blob(handle) => handle,
            _ => return Err(corrupt("DiskANN quantized code slab reader is closed")),
        };
        if handle.bytes()? != dst.len() {
            return Err(corrupt("DiskANN quantized code slab length mismatch"));
        }
        handle.read(0, dst)?;
        note_code_slab_blob_read();
        Ok(())
    }

    /// Reads one slab through the bounded SQL point statement into `dst`.
    pub(super) fn read_sql(source: &mut LazyMissSource, key: i64, dst: &mut [u8]) -> Result<()> {
        let LazyMissSource::Sql(statement) = source else {
            return Err(corrupt("DiskANN quantized code slab reader is closed"));
        };
        reset_reader(statement)?;
        statement.bind_i64(1, key)?;
        if statement.step()? != Step::Row {
            return Err(corrupt("DiskANN quantized code slab is missing"));
        }
        if nonnegative(statement, 0, "code slab length")? != dst.len() as u64 {
            return Err(corrupt("DiskANN quantized code slab length mismatch"));
        }
        statement.with_column_blob(1, |bytes| {
            if bytes.len() != dst.len() {
                return Err(corrupt("DiskANN quantized code slab byte length changed"));
            }
            dst.copy_from_slice(bytes);
            Ok(())
        })?;
        if statement.step()? != Step::Done {
            return Err(corrupt("DiskANN quantized code slab is not unique"));
        }
        note_code_slab_sql_read();
        Ok(())
    }

    /// Closes the streaming reader and drops the resident slab bytes.
    pub(super) fn close(&mut self) -> Result<()> {
        let source = std::mem::replace(&mut self.source, LazyMissSource::Unopened);
        self.opened_key = None;
        self.scratch = Vec::new();
        match source {
            LazyMissSource::Unopened => Ok(()),
            LazyMissSource::Blob(handle) => handle.close(),
            LazyMissSource::Sql(statement) => statement.finish(),
        }
    }
}

/// One operation's admitted quantized traversal state (D10 §2/§3).
pub(super) struct QuantTraversal<'a> {
    pub(super) scorer: QuantScorer,
    pub(super) store: CodeStore<'a>,
    /// The frozen root scored through the same quantizer, so exact and quantized
    /// units can never mix at a start point or on an edge back to the root.
    pub(super) root_distance: f32,
    /// Bounded deterministic top-R collector, keyed by (distance, local id).
    pub(super) top_r: Vec<(f32, u32)>,
    pub(super) r_cap: usize,
    /// Per-caller-slot distances of the batch currently being scored.
    pub(super) distances: Vec<f32>,
    /// Reused batch scratch: caller slots sorted by slab, and each slot's slab.
    pub(super) order: Vec<usize>,
    pub(super) slab_of: Vec<u32>,
}

impl QuantTraversal<'_> {
    /// Scores one caller batch from the admitted slab codes (D10 §3).
    ///
    /// Streaming reads are grouped by slab so neighbours in the same slab share
    /// one reopen/read, and the results land in the caller's exact slot order, so
    /// InMemory, MemoizedBlob, BlobStreaming and SqlStreaming produce identical
    /// distances and an identical top-R candidate set.
    pub(super) fn score_batch(&mut self, ids: &[u64], root_id: u64) -> Result<()> {
        let len = ids.len();
        self.distances.clear();
        reserve(&mut self.distances, len)?;
        self.distances.resize(len, 0.0);
        self.order.clear();
        reserve(&mut self.order, len)?;
        self.order.extend(0..len);
        self.slab_of.clear();
        reserve(&mut self.slab_of, len)?;
        for (index, &id) in ids.iter().enumerate() {
            if id == root_id {
                // The frozen root is scored from its setup-time code distance
                // and never touches the code store.
                self.slab_of.push(u32::MAX);
                self.distances[index] = self.root_distance;
                continue;
            }
            let slab = self.store.layout.slab_of(id).ok_or_else(|| {
                corrupt("DiskANN scored candidate is outside the code population")
            })?;
            self.slab_of.push(slab);
        }
        {
            let slab_of = &self.slab_of;
            self.order
                .sort_unstable_by_key(|&index| (slab_of[index], index));
        }
        let stride = self.store.layout.stride;
        let per_slab = self.store.layout.per_slab;
        let mut at = 0usize;
        while at < len {
            let slab = self.slab_of[self.order[at]];
            if slab == u32::MAX {
                at += 1;
                continue;
            }
            let mut end = at + 1;
            while end < len && self.slab_of[self.order[end]] == slab {
                end += 1;
            }
            {
                let codes = self.store.read_slab(slab)?;
                let base = slab as usize * per_slab;
                for &index in &self.order[at..end] {
                    let local = ids[index] as usize;
                    let offset = (local - base) * stride;
                    self.distances[index] = self
                        .scorer
                        .score_code(&codes[offset..offset + stride])
                        .map_err(quant_corrupt)?;
                }
            }
            at = end;
        }
        Ok(())
    }
}

/// The MemoizedBlob per-slab loaded state machine.
///
/// It is deliberately independent of SQLite so its exact contract is unit
/// testable: a slab is read on its first touch, marked loaded only after the
/// caller's exact-length read succeeded, and then never read again, even when the
/// traversal revisits it nonconsecutively.
#[derive(Debug, Default)]
pub(super) struct SlabMemo {
    pub(super) loaded: Vec<bool>,
}

impl SlabMemo {
    /// The empty state used by every non-memoized code source.
    pub(super) fn empty() -> Self {
        Self { loaded: Vec::new() }
    }

    /// Builds one entry per code slab with a fallible allocation.
    pub(super) fn new(slabs: usize) -> Result<Self> {
        let mut loaded = Vec::new();
        reserve(&mut loaded, slabs)?;
        loaded.resize(slabs, false);
        Ok(Self { loaded })
    }

    /// Whether the slab at this index must still be read from storage.
    pub(super) fn needs_read(&self, index: usize) -> Result<bool> {
        match self.loaded.get(index) {
            Some(&flag) => Ok(!flag),
            None => Err(corrupt("DiskANN quantized code slab index is out of range")),
        }
    }

    /// Marks one slab loaded after its exact-length read succeeded.
    pub(super) fn mark_loaded(&mut self, index: usize) -> Result<()> {
        match self.loaded.get_mut(index) {
            Some(flag) => {
                *flag = true;
                Ok(())
            }
            None => Err(corrupt("DiskANN quantized code slab index is out of range")),
        }
    }
}

/// Operation-local navigation-code reader over one generation's code slabs.
///
/// The store is built after reader admission, released explicitly before the
/// exact rerank, and dropped before knn returns. Slab bytes are authenticated by
/// exact expected length on every path (the only per-slab structural invariant of
/// the tagless layout), by typeof(payload)='blob' on the InMemory and SqlStreaming
/// paths, by finite cosine compensation at scoring time, and by the full SHA-256
/// topology digest plus staged byte-for-byte validation before publication.
pub(super) struct CodeStore<'a> {
    /// Host table the streaming diagnosis statement is prepared on.
    pub(super) table: &'a DiskAnnTable,
    pub(super) source: CodeSource,
    pub(super) layout: CodeSlabs,
    pub(super) generation: u64,
    /// Slab id of this generation's first code slab (param_chunks + 1).
    pub(super) first_code_slab: u32,
    /// Whole-generation packed codes (InMemory) or the current slab's bytes.
    pub(super) codes: Vec<u8>,
    /// Per-slab loaded state for MemoizedBlob; empty on every other path.
    pub(super) memo: SlabMemo,
    /// Slab the uncached streaming readers are currently positioned on.
    pub(super) current: Option<u32>,
    /// Admitted retained bytes for this store.
    pub(super) retained: usize,
}

impl CodeStore<'_> {
    /// Closes the streaming reader and drops every resident code byte.
    pub(super) fn close(&mut self) -> Result<()> {
        let outcome = match &mut self.source {
            CodeSource::InMemory => Ok(()),
            CodeSource::MemoizedBlob { handle } => match handle.take() {
                Some(handle) => handle.close(),
                None => Ok(()),
            },
            CodeSource::BlobStreaming(slot) => match slot.take() {
                Some(handle) => handle.close(),
                None => Ok(()),
            },
            CodeSource::SqlStreaming(slot) => match slot.take() {
                Some(statement) => statement.finish(),
                None => Ok(()),
            },
            CodeSource::CachedLazy(miss) => miss.close(),
        };
        self.current = None;
        self.codes = Vec::new();
        self.memo = SlabMemo::empty();
        outcome
    }

    /// Whether this traversal's slabs are served by the navigation cache.
    pub(super) fn is_cached(&self) -> bool {
        matches!(self.source, CodeSource::CachedLazy(_))
    }

    /// Reads one missed slab through the lazy reader (cached-lazy path only).
    pub(super) fn lazy_read(&mut self, slab: u32, stored: usize) -> Result<&[u8]> {
        let table = self.table;
        let generation = self.generation;
        let first_code_slab = self.first_code_slab;
        match &mut self.source {
            CodeSource::CachedLazy(miss) => {
                miss.read(table, generation, first_code_slab, slab, stored)
            }
            _ => Err(corrupt("DiskANN quantized code slab reader is not cached")),
        }
    }

    /// Reads one missed slab straight into `dst` (cached-lazy path only).
    pub(super) fn read_into(&mut self, slab: u32, dst: &mut [u8]) -> Result<()> {
        let table = self.table;
        let generation = self.generation;
        let first_code_slab = self.first_code_slab;
        match &mut self.source {
            CodeSource::CachedLazy(miss) => {
                miss.read_into(table, generation, first_code_slab, slab, dst)
            }
            _ => Err(corrupt("DiskANN quantized code slab reader is not cached")),
        }
    }

    /// The packed codes of one slab, authenticated before they are scored.
    pub(super) fn read_slab(&mut self, slab: u32) -> Result<&[u8]> {
        let (first, stop_vector) = self
            .layout
            .local_range(slab)
            .ok_or_else(|| corrupt("DiskANN quantized code slab index is out of range"))?;
        let stride = self.layout.stride;
        let stored = self
            .layout
            .stored_len(slab)
            .ok_or_else(|| corrupt("DiskANN quantized code slab length overflow"))?;
        let start = first
            .checked_mul(stride)
            .ok_or_else(|| corrupt("DiskANN quantized code slab offset overflow"))?;
        let end = stop_vector
            .checked_mul(stride)
            .ok_or_else(|| corrupt("DiskANN quantized code slab offset overflow"))?;
        let index = usize::try_from(slab)
            .map_err(|_| corrupt("DiskANN quantized code slab index is out of range"))?;
        let table = self.table;
        let generation = self.generation;
        let first_code_slab = self.first_code_slab;
        let sub = |offset: u32| -> Result<u32> {
            first_code_slab
                .checked_add(offset)
                .ok_or_else(|| corrupt("DiskANN quantized code slab key overflow"))
        };
        let CodeStore {
            source,
            codes,
            memo,
            current,
            ..
        } = self;
        match source {
            // The cached batch path scores resident slabs before it ever reaches
            // here; a direct uncached read still uses the same lazy reader and the
            // same validation.
            CodeSource::CachedLazy(miss) => {
                miss.read(table, generation, first_code_slab, slab, stored)
            }
            CodeSource::InMemory => Ok(&codes[start..end]),
            CodeSource::MemoizedBlob { handle } => {
                if memo.needs_read(index)? {
                    let key = pack_gen_key(generation, sub(slab)?)?;
                    read_memoized_slab(handle, table, key, &mut codes[start..end])?;
                    // Set only after the exact-length read succeeded, so a failed
                    // read can never mark a slab resident.
                    memo.mark_loaded(index)?;
                    note_code_slab_blob_read();
                }
                Ok(&codes[start..end])
            }
            CodeSource::BlobStreaming(slot) => {
                if *current != Some(slab) {
                    let key = pack_gen_key(generation, sub(slab)?)?;
                    blob_slab_read(slot, codes, table, key, stored)?;
                    *current = Some(slab);
                }
                Ok(&codes[..stored])
            }
            CodeSource::SqlStreaming(slot) => {
                if *current != Some(slab) {
                    let key = pack_gen_key(generation, sub(slab)?)?;
                    sql_slab_read(slot, codes, key, stored)?;
                    *current = Some(slab);
                }
                Ok(&codes[..stored])
            }
        }
    }
}

/// One memoized incremental-BLOB slab read straight into its final code range.
pub(super) fn read_memoized_slab(
    slot: &mut Option<BlobHandle<'static>>,
    table: &DiskAnnTable,
    key: i64,
    dst: &mut [u8],
) -> Result<()> {
    let Some(handle) = slot.as_mut() else {
        return Err(corrupt("DiskANN quantized code slab reader is closed"));
    };
    if let Err(error) = handle.reopen(key) {
        // The failed reopen already invalidated the handle: close it here so a
        // poisoned BLOB can never be reused and the open/close counters balance.
        if let Some(handle) = slot.take() {
            let _ = handle.close();
        }
        return Err(reopen_failure(table, error, key, dst.len()));
    }
    let handle = slot.as_mut().expect("checked above");
    if handle.bytes()? != dst.len() {
        return Err(corrupt("DiskANN quantized code slab length mismatch"));
    }
    handle.read(0, dst)
}

/// Root cause of a `reopen` failure, preserving ordinary host errors verbatim.
///
/// A failed `sqlite3_blob_reopen` is ambiguous: the host may be interrupting,
/// out of memory or blocked on a lock, or the slab row may have been deleted or
/// rewritten underneath us. Only the two ambiguous statuses run one bounded
/// diagnostic SQL probe; when that probe completes and confirms the row is absent
/// or malformed the failure is reported as corruption, and otherwise the original
/// status wins.
///
/// A probe that itself fails (prepare, bind or step) never rewrites the host
/// status: the original `reopen` error is propagated verbatim.
pub(super) fn reopen_failure(
    table: &DiskAnnTable,
    error: IndexError,
    key: i64,
    expected: usize,
) -> IndexError {
    let base = error.code & 0xFF;
    let ambiguous = base == ffi::SQLITE_ABORT as i32 || base == ffi::SQLITE_ERROR as i32;
    if ambiguous && matches!(slab_is_present(table, key, expected), Ok(false)) {
        return corrupt("DiskANN quantized code slab is missing or malformed");
    }
    error
}

/// Whether one `slab_key` still serves a blob of exactly `expected` bytes.
///
/// This is the diagnosis, never the read path. A probe failure is reported as an
/// error so the caller can preserve its original reopen status instead of
/// collapsing a diagnostic failure into SQLITE_CORRUPT.
pub(super) fn slab_is_present(table: &DiskAnnTable, key: i64, expected: usize) -> Result<bool> {
    let sql = format!(
        "SELECT typeof(payload),CASE WHEN typeof(payload)='blob' THEN length(payload) ELSE -1 END FROM {} WHERE slab_key=?1",
        table.names().generation_codes
    );
    let mut statement = table.connection().prepare(&sql)?;
    let outcome = (|| -> Result<bool> {
        statement.bind_i64(1, key)?;
        if statement.step()? != Step::Row {
            return Ok(false);
        }
        let kind = statement.column_text(0)?;
        let length = statement.column_i64(1)?;
        Ok(kind == "blob" && length == expected as i64)
    })();
    finish(statement, outcome)
}

/// The table metric as the quantizer wire enum.
pub(super) fn build_metric(distance: DistanceType) -> Result<BuildMetric> {
    match distance {
        DistanceType::L2 => Ok(BuildMetric::L2Squared),
        DistanceType::Cosine => Ok(BuildMetric::CosineNormalized),
        DistanceType::InnerProduct => Err(corrupt("DiskANN does not support inner product")),
    }
}

/// Maps one stored-code inconsistency onto the SQL corruption status.
pub(super) fn quant_corrupt(error: QuantCorrupt) -> IndexError {
    corrupt(error.message())
}

/// The right-sized top-R capacity for one quantizer (D10 §3).
///
/// SQ8 keeps (2*k).max(20) candidates, SQ4 (3*k).max(24) and PQ (4*k).max(l),
/// always capped at the eligible population. This is what cuts RerankPoint SQL
/// executions at L=100 from 100 down to 20 (SQ8) or 30 (SQ4) while preserving the
/// full recall of the exact FP32 rerank.
pub(super) fn rerank_capacity(
    kind: EffectiveQuantizer,
    count: usize,
    effective_l: usize,
    eligible: usize,
) -> Result<usize> {
    let requested = match kind {
        EffectiveQuantizer::Sq8 => count
            .checked_mul(2)
            .ok_or_else(|| too_big("DiskANN rerank capacity overflow"))?
            .max(20),
        EffectiveQuantizer::Sq4 => count
            .checked_mul(3)
            .ok_or_else(|| too_big("DiskANN rerank capacity overflow"))?
            .max(24),
        EffectiveQuantizer::Pq => count
            .checked_mul(4)
            .ok_or_else(|| too_big("DiskANN rerank capacity overflow"))?
            .max(effective_l),
        // No quantizer means no quantized traversal at all.
        EffectiveQuantizer::None => return Ok(0),
    };
    Ok(requested.min(eligible))
}

/// The RAM acceptance hint of one native local id in unfiltered quantized mode.
///
/// Liveness is exactly `id < total_count && !retired.contains_native(id)`: the
/// frozen root (`id == total_count`) is navigation structure and a retired bridge
/// stays navigable, so neither is ever a live result candidate. This needs no SQL
/// at all, which is what makes an unfiltered quantized traversal read zero
/// per-candidate rows.
pub(super) fn live_hint(generation: &Generation, retired: &Retired, id: u64) -> Option<u64> {
    let Ok(local) = u32::try_from(id) else {
        return None;
    };
    (id < generation.total_count && !retired.contains_native(local)).then_some(id)
}

/// Inserts one candidate into the bounded deterministic top-R collector.
///
/// The order is strictly `(distance.total_cmp, local_id.cmp)`, so the collected
/// set never depends on delivery order or on which code path produced it. An id
/// already collected is skipped (its score is deterministic), and the collector
/// never grows past `r_cap`.
pub(super) fn insert_top_r(top_r: &mut Vec<(f32, u32)>, r_cap: usize, distance: f32, local: u32) {
    if r_cap == 0 {
        return;
    }
    // O(1) worst-bound early reject BEFORE the linear duplicate scan. Once the
    // collector is full, any candidate that would sort at or after the current
    // worst entry can never displace it, and any existing entry for this local id
    // has a score <= the worst entry, so the linear scan below could not change
    // the outcome either. This removes ~95% of the scans and memmoves while being
    // mathematically identical to the full path.
    if top_r.len() == r_cap
        && distance
            .total_cmp(&top_r[r_cap - 1].0)
            .then(local.cmp(&top_r[r_cap - 1].1))
            != std::cmp::Ordering::Less
    {
        return;
    }
    if let Some(position) = top_r.iter().position(|&(_, collected)| collected == local) {
        // A repeated local id keeps its best (deterministic) score; a NaN or
        // equal score is never accepted over the collected one.
        if distance.total_cmp(&top_r[position].0) != std::cmp::Ordering::Less {
            return;
        }
        top_r.remove(position);
    }
    let position = top_r
        .binary_search_by(|(other, id)| other.total_cmp(&distance).then(id.cmp(&local)))
        .unwrap_or_else(|position| position);
    if position >= r_cap {
        return;
    }
    if top_r.len() == r_cap {
        top_r.pop();
    }
    top_r.insert(position, (distance, local));
}

/// Reads and authenticates the one 64-byte generation header (`slab_id = 0`).
///
/// A quantized generation always stores its header when it stores anything, so a
/// missing row is corruption, never "this generation is unquantized". The header
/// checksum is verified by `CodeHeader::decode`, and its dimension, metric and
/// population must describe exactly this table and this published generation.
pub(super) fn read_code_header(
    table: &DiskAnnTable,
    generation: &Generation,
) -> Result<CodeHeader> {
    let projection = blob_projection("payload", SLAB_MAX_BYTES, false);
    let mut statement = table.connection().prepare(&format!(
        "SELECT {projection} FROM {} WHERE slab_key=?1",
        table.names().generation_codes
    ))?;
    let outcome = (|| {
        statement.bind_i64(1, pack_gen_key(generation.generation_id, 0)?)?;
        if statement.step()? != Step::Row {
            return Err(corrupt("DiskANN quantized code header is missing"));
        }
        let bytes = bounded_blob(&statement, 0, 1, SLAB_MAX_BYTES, false, "code header")?;
        if statement.step()? != Step::Done {
            return Err(corrupt("DiskANN quantized code header is not unique"));
        }
        Ok(bytes)
    })();
    let bytes = finish(statement, outcome)?;
    let header = CodeHeader::decode(&bytes).map_err(quant_corrupt)?;
    if usize::try_from(header.dim).ok() != Some(table.space().dim) {
        return Err(corrupt(
            "DiskANN code header dimension does not match the table",
        ));
    }
    if header.metric != build_metric(table.space().distance_type)? {
        return Err(corrupt(
            "DiskANN code header metric does not match the table",
        ));
    }
    if u64::from(header.population) != generation.total_count {
        return Err(corrupt(
            "DiskANN code header population does not match the generation",
        ));
    }
    Ok(header)
}

/// The one-seek trailing-slab probe for every quantized header (D10 §2).
///
/// `after_last` is the first slab id the header does not declare, computed in
/// `u64` and narrowed with `u32::try_from` so it can never wrap. For the kind-0
/// overflow fallback the first undeclared slab is `1`: the header verified every
/// zeroed field before this runs, so a stray parameter or code row still fails
/// closed. When the first undeclared slab is not representable as a `u32` the
/// generation cannot address another slab and there is nothing to probe.
pub(super) fn check_trailing_slabs(
    table: &DiskAnnTable,
    generation: &Generation,
    header: &CodeHeader,
) -> Result<()> {
    let after_last = if header.effective_kind == EffectiveQuantizer::None {
        1u64
    } else {
        1u64 + u64::from(header.param_chunks) + u64::from(header.code_slabs)
    };
    let Ok(after_sub) = u32::try_from(after_last) else {
        return Ok(());
    };
    let low = pack_gen_key(generation.generation_id, after_sub)?;
    let (_, high) = gen_key_bounds(generation.generation_id)?;
    let mut statement = table.connection().prepare(&format!(
        "SELECT 1 FROM {} WHERE slab_key BETWEEN ?1 AND ?2 LIMIT 1",
        table.names().generation_codes
    ))?;
    let outcome = (|| {
        statement.bind_i64(1, low)?;
        statement.bind_i64(2, high)?;
        if statement.step()? == Step::Row {
            return Err(corrupt(
                "DiskANN quantized code slabs exceed the declared header geometry",
            ));
        }
        Ok(())
    })();
    finish(statement, outcome)
}

/// Concatenates and authenticates this generation's parameter chunks.
///
/// `param_chunks` consecutive slabs starting at `slab_id = 1`, every one of them
/// exactly `SLAB_MAX_BYTES` except the remainder in the last, joined in slab
/// order and checked against the header's single 64-bit parameter checksum.
pub(super) fn read_param_bytes(
    table: &DiskAnnTable,
    generation: &Generation,
    header: &CodeHeader,
) -> Result<Vec<u8>> {
    let chunks = header.param_chunks;
    let total = usize::try_from(header.param_total_bytes)
        .map_err(|_| too_big("DiskANN parameter length overflow"))?;
    let mut bytes: Vec<u8> = Vec::new();
    reserve(&mut bytes, total)?;
    if chunks == 0 {
        return Err(corrupt("DiskANN quantized header declares no parameters"));
    }
    let projection = blob_projection("payload", SLAB_MAX_BYTES, false);
    let mut statement = table.connection().prepare(&format!(
        "SELECT {projection} FROM {} WHERE slab_key BETWEEN ?1 AND ?2 ORDER BY slab_key",
        table.names().generation_codes
    ))?;
    let outcome = (|| {
        statement.bind_i64(1, pack_gen_key(generation.generation_id, 1)?)?;
        statement.bind_i64(2, pack_gen_key(generation.generation_id, chunks)?)?;
        let mut seen = 0u32;
        while statement.step()? == Step::Row {
            if seen >= chunks {
                return Err(corrupt("DiskANN parameter slab count exceeds the header"));
            }
            let payload = bounded_blob(&statement, 0, 1, SLAB_MAX_BYTES, false, "code parameters")?;
            let first = seen as usize * SLAB_MAX_BYTES;
            let expected = total.saturating_sub(first).min(SLAB_MAX_BYTES);
            if payload.len() != expected {
                return Err(corrupt("DiskANN parameter slab length mismatch"));
            }
            bytes.extend_from_slice(&payload);
            seen += 1;
        }
        if seen != chunks || bytes.len() != total {
            return Err(corrupt("DiskANN parameter slab count mismatch"));
        }
        Ok(())
    })();
    finish(statement, outcome)?;
    Ok(bytes)
}

/// Bulk-loads every code slab into one owned buffer (CodeStore::InMemory).
///
/// This is the in-operation fast path for a generation whose whole code payload
/// fits the D10 bulk threshold: one sequential indexed scan verifies
/// typeof(payload)='blob' and the exact expected byte length of every slab and
/// copies the raw packed codes into one pre-reserved buffer. The tagless layout
/// carries no per-slab checksum, so this path performs zero slab hashing.
pub(super) fn load_bulk_codes<'a>(
    table: &'a DiskAnnTable,
    generation: &Generation,
    header: &CodeHeader,
    layout: CodeSlabs,
    retained: usize,
) -> Result<CodeStore<'a>> {
    let slabs = header.code_slabs;
    if slabs == 0 {
        return Err(corrupt("DiskANN code header declares no code slabs"));
    }
    let total = layout
        .population
        .checked_mul(layout.stride)
        .ok_or_else(|| too_big("DiskANN code slab workspace overflow"))?;
    // One exact-size reservation, filled by the streaming copy below: no upfront
    // zero fill and no temporary per-slab copy at all.
    let mut codes: Vec<u8> = Vec::new();
    reserve(&mut codes, total)?;
    let first_slab = 1u32
        .checked_add(header.param_chunks)
        .ok_or_else(|| corrupt("DiskANN code slab key overflow"))?;
    let last_slab = first_slab
        .checked_add(slabs - 1)
        .ok_or_else(|| corrupt("DiskANN code slab key overflow"))?;
    let projection = blob_projection("payload", SLAB_MAX_BYTES, false);
    let mut statement = table.connection().prepare(&format!(
        "SELECT {projection} FROM {} WHERE slab_key BETWEEN ?1 AND ?2 ORDER BY slab_key",
        table.names().generation_codes
    ))?;
    let outcome = (|| -> Result<()> {
        statement.bind_i64(1, pack_gen_key(generation.generation_id, first_slab)?)?;
        statement.bind_i64(2, pack_gen_key(generation.generation_id, last_slab)?)?;
        let mut seen = 0u32;
        while statement.step()? == Step::Row {
            let stored = layout
                .stored_len(seen)
                .ok_or_else(|| corrupt("DiskANN code slab geometry overflow"))?;
            // The projection proves typeof(payload)='blob' and the exact stored
            // length before any byte is copied, then the borrowed view is copied
            // straight into the pre-reserved whole-generation buffer.
            check_blob(&statement, 0, 1, stored, "code slab")?;
            statement.with_column_blob(1, |bytes| {
                if bytes.len() != stored {
                    return Err(corrupt("DiskANN quantized code slab byte length changed"));
                }
                if codes.len().saturating_add(bytes.len()) > total {
                    return Err(corrupt("DiskANN quantized code slab geometry mismatch"));
                }
                codes.extend_from_slice(bytes);
                Ok(())
            })?;
            seen += 1;
        }
        if seen != slabs || codes.len() != total {
            return Err(corrupt("DiskANN quantized code slab count mismatch"));
        }
        Ok(())
    })();
    finish(statement, outcome)?;
    note_code_bulk_load();
    debug_assert_eq!(codes.len(), total);
    Ok(CodeStore {
        table,
        source: CodeSource::InMemory,
        layout,
        generation: generation.generation_id,
        first_code_slab: first_slab,
        codes,
        memo: SlabMemo::empty(),
        current: None,
        retained,
    })
}

/// Opens the memoized lazy-slab reader (CodeStore::MemoizedBlob).
///
/// Returns Ok(None) when the host offers no incremental-BLOB capability, when the
/// initial open is denied, or when the Debug hook denies it: the caller then falls
/// through to the uncached SqlStreaming/BlobStreaming path, never to InMemory. Both
/// buffers use fallible allocation; an allocation failure closes the handle before
/// returning SQLITE_NOMEM so no BLOB can leak.
pub(super) fn open_memoized_codes<'a>(
    table: &'a DiskAnnTable,
    generation: &Generation,
    header: &CodeHeader,
    layout: CodeSlabs,
    retained: usize,
    force_blob_open_fail: bool,
) -> Result<Option<CodeStore<'a>>> {
    if force_blob_open_fail {
        return Ok(None);
    }
    let first_slab = 1u32
        .checked_add(header.param_chunks)
        .ok_or_else(|| corrupt("DiskANN code slab key overflow"))?;
    let key = pack_gen_key(generation.generation_id, first_slab)?;
    let Some(handle) = table.connection().open_blob_ro(
        &table.names().schema,
        &table.names().base("diskann_generation_codes"),
        "payload",
        key,
    )?
    else {
        return Ok(None);
    };
    let total = layout
        .population
        .checked_mul(layout.stride)
        .ok_or_else(|| too_big("DiskANN code slab workspace overflow"))?;
    let slab_count = usize::try_from(header.code_slabs)
        .map_err(|_| too_big("DiskANN code slab count overflow"))?;
    let mut codes: Vec<u8> = Vec::new();
    if let Err(error) = reserve(&mut codes, total) {
        let _ = handle.close();
        return Err(error);
    }
    codes.resize(total, 0);
    let memo = match SlabMemo::new(slab_count) {
        Ok(memo) => memo,
        Err(error) => {
            let _ = handle.close();
            return Err(error);
        }
    };
    Ok(Some(CodeStore {
        table,
        source: CodeSource::MemoizedBlob {
            handle: Some(handle),
        },
        layout,
        generation: generation.generation_id,
        first_code_slab: first_slab,
        codes,
        memo,
        current: None,
        retained,
    }))
}

/// Opens the uncached streaming slab reader (D10 step 3).
///
/// The incremental-BLOB handle is used when the host offers one (and the Debug
/// hook has not denied it), otherwise the bounded SQL point statement. Both read
/// exactly the same bytes and keep only the current slab resident.
pub(super) fn open_streaming_codes<'a>(
    table: &'a DiskAnnTable,
    generation: &Generation,
    header: &CodeHeader,
    layout: CodeSlabs,
    retained: usize,
    force_blob_open_fail: bool,
) -> Result<CodeStore<'a>> {
    let first_slab = 1u32
        .checked_add(header.param_chunks)
        .ok_or_else(|| corrupt("DiskANN code slab key overflow"))?;
    let mut codes: Vec<u8> = Vec::new();
    reserve(&mut codes, SLAB_MAX_BYTES)?;
    if !force_blob_open_fail {
        let first_key = pack_gen_key(generation.generation_id, first_slab)?;
        let handle = table.connection().open_blob_ro(
            &table.names().schema,
            &table.names().base("diskann_generation_codes"),
            "payload",
            first_key,
        )?;
        if let Some(handle) = handle {
            return Ok(CodeStore {
                table,
                source: CodeSource::BlobStreaming(Some(handle)),
                layout,
                generation: generation.generation_id,
                first_code_slab: first_slab,
                codes,
                memo: SlabMemo::empty(),
                current: None,
                retained,
            });
        }
    }
    let projection = blob_projection("payload", SLAB_MAX_BYTES, false);
    let statement = table.connection().prepare(&format!(
        "SELECT {projection} FROM {} WHERE slab_key=?1",
        table.names().generation_codes
    ))?;
    Ok(CodeStore {
        table,
        source: CodeSource::SqlStreaming(Some(statement)),
        layout,
        generation: generation.generation_id,
        first_code_slab: first_slab,
        codes,
        memo: SlabMemo::empty(),
        current: None,
        retained,
    })
}

/// Opens the navigation cache's lazy miss reader (CodeStore::CachedLazy).
///
/// Nothing is opened here: the incremental-BLOB handle or SQL statement is
/// created on the first slab the cache does not already hold, so a fully warm
/// traversal issues zero SQLite reads and holds zero SQLite handles (D6.2).
pub(super) fn open_cached_lazy_codes<'a>(
    table: &'a DiskAnnTable,
    generation: &Generation,
    header: &CodeHeader,
    layout: CodeSlabs,
    force_blob_open_fail: bool,
) -> Result<CodeStore<'a>> {
    let first_code_slab = 1u32
        .checked_add(header.param_chunks)
        .ok_or_else(|| corrupt("DiskANN code slab key overflow"))?;
    Ok(CodeStore {
        table,
        source: CodeSource::CachedLazy(LazyMissReader::new(force_blob_open_fail)),
        layout,
        generation: generation.generation_id,
        first_code_slab,
        codes: Vec::new(),
        memo: SlabMemo::empty(),
        current: None,
        retained: STREAMING_RETAINED_BYTES,
    })
}

/// Reopens the admitted incremental-BLOB handle onto one slab and reads it.
pub(super) fn blob_slab_read(
    slot: &mut Option<BlobHandle<'static>>,
    codes: &mut Vec<u8>,
    table: &DiskAnnTable,
    key: i64,
    stored: usize,
) -> Result<()> {
    if slot.is_none() {
        return Err(corrupt("DiskANN quantized code slab reader is closed"));
    }
    let reopened = {
        let handle = slot.as_mut().expect("checked above");
        handle.reopen(key)
    };
    if let Err(error) = reopened {
        // The failed reopen already invalidated the handle: close it here so a
        // poisoned BLOB can never be reused and the open/close counters balance.
        if let Some(handle) = slot.take() {
            let _ = handle.close();
        }
        return Err(reopen_failure(table, error, key, stored));
    }
    let handle = slot.as_mut().expect("checked above");
    if handle.bytes()? != stored {
        return Err(corrupt("DiskANN quantized code slab length mismatch"));
    }
    codes.clear();
    reserve(codes, stored)?;
    codes.resize(stored, 0);
    handle.read(0, &mut codes[..stored])?;
    note_code_slab_blob_read();
    Ok(())
}

/// Reads one slab through the bounded SQL slab statement.
pub(super) fn sql_slab_read(
    slot: &mut Option<Statement<'static>>,
    codes: &mut Vec<u8>,
    key: i64,
    stored: usize,
) -> Result<()> {
    let Some(statement) = slot.as_mut() else {
        return Err(corrupt("DiskANN quantized code slab statement is closed"));
    };
    reset_reader(statement)?;
    statement.bind_i64(1, key)?;
    if statement.step()? != Step::Row {
        return Err(corrupt("DiskANN quantized code slab is missing"));
    }
    if nonnegative(statement, 0, "code slab length")? != stored as u64 {
        return Err(corrupt("DiskANN quantized code slab length mismatch"));
    }
    codes.clear();
    reserve(codes, stored)?;
    codes.resize(stored, 0);
    statement.with_column_blob(1, |bytes| {
        if bytes.len() != stored {
            return Err(corrupt("DiskANN quantized code slab byte length changed"));
        }
        codes[..stored].copy_from_slice(bytes);
        Ok(())
    })?;
    if statement.step()? != Step::Done {
        return Err(corrupt("DiskANN quantized code slab is not unique"));
    }
    note_code_slab_sql_read();
    Ok(())
}

// --- Phase 3 bounded navigation cache (D2.2/D5/D6) --------------------------

/// Reads the frozen root's inline payload exactly as Format 7 does.
///
/// Exactly one setup read, issued only on the routes that need it: the empty
/// route (root validation), the exact route through `read_root_node` and every
/// cold or degraded graph route (quantizer setup). A warm navigation-cache hit
/// never reads the root at all, which is what removes one point seek from every
/// warm query (D6.1).
pub(super) fn read_root(table: &DiskAnnTable, generation: &Generation) -> Result<Option<Vec<u8>>> {
    let Some(root) = generation.root_local_id else {
        return Ok(None);
    };
    let record = table.read_graph_node(generation, root)?;
    note(Verb::Setup);
    Ok(record.frozen_vector)
}

/// The exact route's frozen-root read through the retained `QSLOT_ROOT_NODE`
/// Tier-B slot (P3c).
///
/// The slot runs the same `graph_node_sql` projection as `read_graph_node`, so
/// the frozen-root role/vector checks and `decode_u32_ids` adjacency validation
/// still run on every exact-route query.
///
/// Reuse is admitted by `ExactEnvelope::reuse_room`, which credits the resident
/// slot's own bytes because `live_stmt_bytes` already counts them once. That is
/// what admits a second ordinary warm query - every warm query holds its own
/// leased anchor, so refusing reuse while an anchor is leased would make the slot
/// dead code - and a leaf that a transparent reprepare grew past the current
/// envelope is served by the taken statement and finalized exactly once instead
/// of being returned to its slot beside a second prepare of the same size.
///
/// A cold prepare is admitted only inside `ExactEnvelope::cold_room` (the unspent
/// exact reader allowance, with `REPREPARE_HEADROOM` left free) BEFORE it steps,
/// so the root statement can never raise the peak past the cap the navigation
/// entry was shrunk to. It is staged through `PendingSetupStmts::stage`, so the
/// commit charges it to the Tier-B budget strictly after the metadata anchor and
/// the mutation stamp; the pre-step test is a peak-byte bound, not a budget
/// reservation, and never pre-deducts from `tier_b_budget`. Retention off, an
/// unmeasurable statement or a tight envelope reads and finalizes in place
/// exactly like HEAD.
pub(super) fn read_root_node(
    table: &DiskAnnTable,
    generation: &Generation,
    retain: bool,
    pending: &mut PendingSetupStmts,
    envelope: ExactEnvelope,
) -> Result<Option<Vec<u8>>> {
    let Some(root) = generation.root_local_id else {
        return Ok(None);
    };
    let pooled = with_pooled_reader(
        table,
        QSLOT_ROOT_NODE,
        retain,
        RefusedReuse::ServeThenDiscard,
        |bytes| bytes <= envelope.reuse_room(),
        |statement| {
            reset_reader(statement)?;
            root_node_payload(table, generation, root, statement)
        },
    );
    if let Some(outcome) = pooled {
        return outcome;
    }
    let mut statement = table.connection().prepare(&graph_node_sql(table))?;
    if !retain {
        // Retention off: HEAD's prepare/read/finalize path, with no sample and
        // no staging so the forced-hook windows stay byte-for-byte identical.
        let outcome = root_node_payload(table, generation, root, &mut statement);
        return finish(statement, outcome);
    }
    let Some(bytes) = measure_statement(&statement) else {
        // An unmeasurable reader is an accounting event, never a query error:
        // HEAD's transient prepare/finalize path still validates the root.
        let outcome = root_node_payload(table, generation, root, &mut statement);
        return finish(statement, outcome);
    };
    if bytes > envelope.cold_room() {
        // The unspent exact allowance cannot hold this statement without
        // spending the reprepare reserve, so HEAD's prepare/read/finalize path
        // serves the read; the resident slot (if any) is untouched.
        let outcome = root_node_payload(table, generation, root, &mut statement);
        return finish(statement, outcome);
    }
    // The counter sampled with the admission measurement. A transparent rebuild
    // while the statement stepped would make `bytes` describe the old program,
    // so such a reader is served unpooled rather than retained under a stale
    // measurement.
    let reprepares = statement.reprepares();
    let outcome = root_node_payload(table, generation, root, &mut statement);
    match outcome {
        Ok(payload) => {
            if statement.reprepares() != reprepares {
                let _ = statement.finish();
                return Ok(payload);
            }
            // Post-verify admission charges this statement to the Tier-B budget
            // strictly after the metadata anchor and the mutation stamp, so the
            // cold root can never displace them, and re-measures it if the
            // counter moved during the commit.
            pending.stage(QSLOT_ROOT_NODE, statement, bytes);
            Ok(payload)
        }
        Err(error) => finish(statement, Err(error)),
    }
}

/// The exact route's statement envelope, captured once its byte accounting ran.
///
/// The route split its head into disjoint slices before reading the root, and
/// the sum is the whole budget:
///
/// `owner + nav_cap + allowance + REPREPARE_HEADROOM <= cache_bytes`
///
/// where `nav_cap = exact_nav_cache_cap(head, allowance, live)`, `head` is
/// `cache_bytes - owner`, and the stale-slot trim just ran the pool down to
/// `allowance - readers.retained_total - guard.held_bytes()` so `live <=
/// allowance`. Because `nav_cap` already subtracted the reserve, the reserve is
/// never handed back out as statement room here - neither to a cold prepare nor
/// to a re-prepared resident:
///
/// * a **new** statement may only use the unspent exact reader allowance,
///   `allowance - live_stmt_bytes`;
/// * the resident `QSLOT_ROOT_NODE` statement is **already counted once** inside
///   `live_stmt_bytes` (it is in `pool.aggregate()`), so its own bytes are
///   credited before the comparison and a transparently re-prepared footprint
///   must still fit `allowance - (live_stmt_bytes - resident_bytes)`.
///
/// The second form is what admits an ordinary warm query: it tests
/// `live + resident <= allowance` instead of `live + 2 * resident <= allowance`,
/// while never refusing reuse merely because the operation holds its own leased
/// anchor (that anchor is inside `live_stmt_bytes` and simply shrinks the
/// unspent allowance).
#[derive(Clone, Copy, Debug)]
pub(super) struct ExactEnvelope {
    /// The exact route's reader allowance: `reader_allowance(head, None)`, i.e.
    /// `head - REPREPARE_HEADROOM` capped at `MAX_READER_BYTES`. It is the whole
    /// statement budget the route reserved at its two-tier split.
    pub(super) allowance: usize,
    /// `pool.aggregate() + pool.leased_anchor_bytes() +
    /// readers.retained_total + guard.held_bytes()`: every statement byte
    /// already live, **including** the resident root slot.
    pub(super) live_stmt_bytes: usize,
    /// The resident `QSLOT_ROOT_NODE` footprint counted inside
    /// `live_stmt_bytes`; zero when no root statement is retained.
    pub(super) resident_bytes: usize,
}

impl ExactEnvelope {
    /// Peak-safe room for one freshly prepared statement.
    ///
    /// The reserve stays free: `REPREPARE_HEADROOM` is what a later transparent
    /// reprepare may grow into, not room a new prepare may occupy. Adding it back
    /// here (`head - live - nav_cap`) would spend it and let the peak reach
    /// `owner + nav + live + new + headroom > cache_bytes`.
    pub(super) fn cold_room(&self) -> usize {
        self.allowance.saturating_sub(self.live_stmt_bytes)
    }

    /// Room for the resident root statement, whose own bytes are already counted.
    ///
    /// The refreshed footprint of a re-prepared resident is compared against
    /// this, never against a remainder the resident itself was subtracted from.
    pub(super) fn reuse_room(&self) -> usize {
        self.allowance
            .saturating_sub(self.live_stmt_bytes.saturating_sub(self.resident_bytes))
    }
}

/// Runs the frozen-root node projection and charges the one setup read.
pub(super) fn root_node_payload(
    table: &DiskAnnTable,
    generation: &Generation,
    root: u64,
    statement: &mut Statement<'static>,
) -> Result<Option<Vec<u8>>> {
    let record = table.read_graph_node_with(generation, root, statement)?;
    note(Verb::Setup);
    Ok(record.frozen_vector)
}

/// Whether the connection is outside an uncommitted write transaction.
///
/// `-1` means the host could not report a state, which fails closed exactly like
/// `SQLITE_TXN_WRITE`: no cached navigation state may be probed or committed.
pub(super) fn txn_is_clean(txn: c_int) -> bool {
    txn == ffi::SQLITE_TXN_NONE as c_int || txn == ffi::SQLITE_TXN_READ as c_int
}

/// Whether this operation may probe the navigation cache at all (D2.2/D5).
///
/// Every clause must hold before either cache-key pragma is prepared: a real
/// post-reader surplus above the core floor, the Debug hook not armed, the table
/// granting its lease, and a connection that is not inside an uncommitted write
/// transaction. When any clause fails the operation runs Format 7 unchanged and
/// executes zero pragma prepares, so the tight-budget admission boundaries (for
/// example PARTIAL_ADMISSION_TABLE) keep their exact attempt counts.
pub(super) fn nav_cache_allowed(
    floor: Option<usize>,
    post_reader_core: usize,
    forced_off: bool,
    leased: bool,
    txn: c_int,
) -> bool {
    let Some(floor) = floor else {
        return false;
    };
    post_reader_core > floor && !forced_off && leased && txn_is_clean(txn)
}

/// The canonical key one navigation-cache entry is tagged with.
pub(super) fn navigation_key(
    identity: &NavIdentity,
    generation: &Generation,
    data_version: i64,
    schema_version: i64,
    retired_count: u64,
) -> CacheKey {
    CacheKey {
        instance_id: identity.instance_id,
        generation_id: generation.generation_id,
        source_revision: generation.source_revision,
        // A published generation always stores its source hash: the schema
        // requires it for state 1 and read_generation validates it.
        source_hash: generation.source_hash.unwrap_or_default(),
        config_hash: generation.config_hash,
        total_count: generation.total_count,
        root_local_id: generation.root_local_id.unwrap_or_default(),
        total_changes: identity.total_changes,
        shadow_stamp: identity.shadow_stamp,
        data_version,
        schema_version,
        retired_count,
    }
}

/// Authenticates one warmed retirement bitmap with a bounded 1-row probe.
///
/// The probe runs the exact four retirement columns through the host authorizer
/// and the same typed validation as the cold loader, so `SQLITE_DENY` still
/// fails closed with `SQLITE_AUTH` at prepare time and `SQLITE_IGNORE` masks a
/// column to NULL and fails closed with `SQLITE_CORRUPT`. A statement whose
/// measurement exceeds the reserved transient budget is declined (the caller
/// falls back to the cold loader) rather than admitted outside the envelope.
pub(super) fn warm_retired_probe(
    table: &DiskAnnTable,
    generation: &Generation,
    bitmap: &RetiredBitmap,
) -> Result<bool> {
    let mut statement = table.connection().prepare(&format!(
        "SELECT r.entry_id,r.native_local_id,n.native_local_id,n.state FROM {} r LEFT JOIN {} n ON n.generation_id=r.generation_id AND n.entry_id=r.entry_id WHERE r.generation_id=?1 ORDER BY r.entry_id LIMIT 1",
        table.names().generation_retired,
        table.names().graph_nodes
    ))?;
    let Some(measured) = measure_statement(&statement) else {
        let _ = statement.finish();
        return Ok(false);
    };
    if measured > TRANSIENT_PROBE_RESERVE {
        let _ = statement.finish();
        return Ok(false);
    }
    let outcome = (|| {
        statement.bind_i64(1, checked_id(generation.generation_id)?)?;
        if statement.step()? != Step::Row {
            return Err(corrupt("DiskANN retirement probe returned no row"));
        }
        let entry = nonnegative(&statement, 0, "retired entry ID")?;
        let native = nonnegative(&statement, 1, "retired native local ID")?;
        let published = optional_id(&statement, 2, "retired graph native local ID")?;
        let state = optional_id(&statement, 3, "retired graph state")?;
        if entry == 0
            || published != Some(native)
            || state != Some(0)
            || native >= generation.total_count
        {
            return Err(corrupt(
                "DiskANN retirement probe disagrees with the published graph node",
            ));
        }
        let native = u32::try_from(native)
            .map_err(|_| corrupt("DiskANN retired native local ID exceeds u32"))?;
        if !bitmap.contains_native(native) {
            return Err(corrupt(
                "DiskANN cached retirement bitmap disagrees with storage",
            ));
        }
        if statement.step()? != Step::Done {
            return Err(corrupt("DiskANN retirement probe is not unique"));
        }
        Ok(())
    })();
    finish(statement, outcome)?;
    Ok(true)
}

/// Whether one prepared scan error is the optional projection's auth denial.
pub(super) fn is_auth_error(error: &IndexError) -> bool {
    error.code & 0xff == ffi::SQLITE_AUTH as i32
}

/// Whether a taken entry may carry the filtered traversal's `RowidMap` pin.
///
/// Only a quantized entry that actually retains a `RowidMap` can be pinned. A
/// `quantization=none` entry caches adjacency only and never installs a map, so
/// the legacy `NodeIdentity` reader already is its exact path; an entry whose
/// map was declined must not travel on with a pin either, because a pin
/// suppresses the shrink that releases the map. Pinning anything else would
/// leak `pin_rowid_map == true` into the committed entry.
pub(super) fn rowid_map_pin_needed(cache: &NavCache, filtered: bool) -> bool {
    filtered && cache.is_quantized() && cache.rowid_map().is_some()
}

/// Lazily scans and admits the dense native-local-id to public-rowid map.
///
/// Runs only for a filtered QUANTIZED graph route. A `quantization=none` entry
/// stores no codes at all, so it never needs a map and never pays this scan: it
/// returns before the map's bytes are even estimated. The cache is shrunk BEFORE
/// the scan is prepared, so `retained + statement + map` stays inside `nav_cap`
/// at every instant. A primary `SQLITE_AUTH` on the optional scan declines the
/// map and leaves the legacy `NodeIdentity` reader in charge; every other error
/// propagates verbatim.
pub(super) fn ensure_rowid_map(
    table: &DiskAnnTable,
    generation: &Generation,
    filter: Option<&RowidSet>,
    cache: &mut NavCache,
    nav_cap: usize,
) -> Result<()> {
    if filter.is_none()
        || !cache.is_quantized()
        || cache.rowid_map().is_some()
        || generation.total_count == 0
    {
        return Ok(());
    }
    let map_bytes = RowidMap::estimated_bytes(generation.total_count)
        .map_err(|error| too_big(error.to_string()))?;
    let base = cache.base_bytes();
    if map_bytes > nav_cap / 2
        || base
            .saturating_add(map_bytes)
            .saturating_add(SLAB_MAX_BYTES)
            .saturating_add(SLAB_ENTRY_OVERHEAD)
            > nav_cap
        || base
            .saturating_add(map_bytes)
            .saturating_add(ROWID_SCAN_RESERVE)
            > nav_cap
    {
        return Ok(());
    }
    let pre_scan_target = nav_cap
        .saturating_sub(map_bytes)
        .saturating_sub(ROWID_SCAN_RESERVE);
    if !cache.shrink_to(pre_scan_target) {
        return Ok(());
    }
    let last = u32::try_from(generation.total_count - 1)
        .map_err(|_| corrupt("DiskANN generation population exceeds u32"))?;
    let sql = format!(
        "SELECT {},{},{},{} FROM {} WHERE node_key BETWEEN ?1 AND ?2 ORDER BY node_key",
        int_projection("native_local_id"),
        int_projection("entry_id"),
        int_projection("public_rowid"),
        int_projection("state"),
        table.names().graph_nodes
    );
    let mut statement = match table.connection().prepare(&sql) {
        Ok(statement) => statement,
        Err(error) if is_auth_error(&error) => return Ok(()),
        Err(error) => return Err(error),
    };
    let Some(measured) = measure_statement(&statement) else {
        let _ = statement.finish();
        return Ok(());
    };
    if measured > ROWID_SCAN_RESERVE {
        let _ = statement.finish();
        return Ok(());
    }
    let expected =
        usize::try_from(generation.total_count).map_err(|_| too_big("rowid map overflow"))?;
    let outcome = (|| {
        statement.bind_i64(1, pack_gen_key(generation.generation_id, 0)?)?;
        statement.bind_i64(2, pack_gen_key(generation.generation_id, last)?)?;
        let mut rowids = Vec::new();
        reserve(&mut rowids, expected)?;
        while statement.step()? == Step::Row {
            if rowids.len() >= expected {
                return Err(corrupt("DiskANN rowid map has too many rows"));
            }
            let local = nonnegative(&statement, 0, "rowid map native local ID")?;
            let entry = nonnegative(&statement, 1, "rowid map entry ID")?;
            let rowid = nonnegative(&statement, 2, "rowid map public rowid")?;
            let state = nonnegative(&statement, 3, "rowid map node state")?;
            if local != rowids.len() as u64 || entry == 0 || state != 0 {
                return Err(corrupt("DiskANN rowid map role/order invalid"));
            }
            rowids.push(rowid);
        }
        if rowids.len() != expected {
            return Err(corrupt("DiskANN rowid map population changed"));
        }
        Ok(rowids)
    })();
    let rowids = match outcome {
        Ok(rowids) => rowids,
        Err(error) if is_auth_error(&error) => {
            let _ = statement.finish();
            return Ok(());
        }
        Err(error) => {
            let _ = statement.finish();
            return Err(error);
        }
    };
    finish(statement, Ok(()))?;
    let map = RowidMap::try_from_vec(rowids).map_err(|error| too_big(error.to_string()))?;
    debug_assert_eq!(map.len(), expected);
    cache.set_rowid_map(map);
    note(Verb::RowidMapLoad);
    Ok(())
}

/// Releases one taken navigation-cache entry and records the D7 eviction.
pub(super) fn evict_nav_cache(cache: Option<NavCache>) {
    if cache.is_some() {
        note(Verb::NavCacheEviction);
        note_nav_cache_bytes(0);
    }
}

/// Whether a taken entry still describes this exact operation (D2.3).
///
/// The key carries every canonical identity plus the mutation counter, the
/// ten-table shadow stamp, the data version and the schema version, so one moved
/// component forces a miss. A quantization=none table stores no codes at all, so
/// a quantized entry can only describe a stale option setting and is dropped.
pub(super) fn nav_cache_matches(cache: &NavCache, key: &CacheKey, unquantized_table: bool) -> bool {
    cache.key() == key && !(unquantized_table && cache.is_quantized())
}

/// Maps one cache-key pragma outcome: only a primary SQLITE_AUTH degrades.
///
/// A host authorizer that denies the pragma turns cross-query caching off for
/// this operation instead of failing a query Format 7 would have served. Every
/// other status (SQLITE_INTERRUPT, SQLITE_NOMEM, SQLITE_IOERR, SQLITE_CORRUPT,
/// ...) propagates verbatim.
pub(super) fn pragma_value(outcome: Result<i64>) -> Result<Option<i64>> {
    match outcome {
        Ok(value) => Ok(Some(value)),
        Err(error) if error.code & 0xff == ffi::SQLITE_AUTH as i32 => Ok(None),
        Err(error) => Err(error),
    }
}

/// Retained bytes of one quantizer's per-query lookup table plus its 64-byte
/// slack, matching the scalar and PQ setup peaks.
pub(super) fn quant_lut_bytes(header: &CodeHeader) -> Result<usize> {
    match header.effective_kind {
        EffectiveQuantizer::Sq8 | EffectiveQuantizer::Sq4 => usize::try_from(header.code_stride)
            .map_err(|_| too_big("DiskANN SQ code stride overflow"))?
            .checked_add(64)
            .ok_or_else(|| too_big("DiskANN SQ lookup buffer overflow")),
        EffectiveQuantizer::Pq => checked_product(
            checked_product(
                usize::from(header.pq_chunks_m),
                usize::from(header.pq_centers_k),
                "pq lut",
            )?,
            4,
            "pq lut",
        )?
        .checked_add(64)
        .ok_or_else(|| too_big("DiskANN PQ lookup buffer overflow")),
        EffectiveQuantizer::None => Ok(0),
    }
}

/// Bytes of the bounded top-R collector for one capacity.
pub(super) fn top_r_bytes(r_cap: usize) -> Result<usize> {
    checked_product(
        r_cap
            .checked_add(1)
            .ok_or_else(|| too_big("DiskANN rerank buffer overflow"))?,
        2 * size_of::<(f32, u32)>(),
        "rerank buffer",
    )
}

/// The cache ceiling this query can offer a taken entry, and the quantized R it
/// implies (D5).
///
/// A quantized entry shares the post-reader surplus with the per-query quantizer
/// scratch, so the fixed query bytes are subtracted first. None means the entry
/// cannot represent this budget and must be dropped instead of trimmed.
pub(super) fn nav_cache_capacity(
    cache: &NavCache,
    surplus: usize,
    count: usize,
    effective_l: usize,
    eligible: usize,
) -> Result<Option<(usize, usize)>> {
    if !cache.is_quantized() {
        return Ok(Some((surplus, 0)));
    }
    let Some((header, _, _, _)) = cache.quant_params() else {
        return Ok(None);
    };
    let r_cap = rerank_capacity(header.effective_kind, count, effective_l, eligible)?;
    if r_cap == 0 {
        return Ok(None);
    }
    let query_fixed = quant_lut_bytes(header)?
        .saturating_add(top_r_bytes(r_cap)?)
        .saturating_add(STREAMING_RETAINED_BYTES);
    Ok(Some((surplus.saturating_sub(query_fixed), r_cap)))
}

/// Classifies a taken entry against this operation, shrinking it to the ceiling
/// this query can offer (D2.3/D5).
///
/// None means the operation takes the cold path: the entry is missing, its key or
/// cache mode no longer matches, or it cannot represent this budget at all. A
/// Some result carries the ceiling and the quantized R the entry implies, and the
/// entry has already been shrunk so its retained bytes fit that ceiling.
pub(super) fn warm_entry(
    taken: &mut Option<NavCache>,
    key: &CacheKey,
    unquantized_table: bool,
    surplus: usize,
    count: usize,
    effective_l: usize,
    eligible: usize,
) -> Result<Option<(usize, usize)>> {
    let Some(candidate) = taken.as_mut() else {
        return Ok(None);
    };
    if !nav_cache_matches(candidate, key, unquantized_table) {
        return Ok(None);
    }
    let Some((nav_cap, r_cap)) =
        nav_cache_capacity(candidate, surplus, count, effective_l, eligible)?
    else {
        return Ok(None);
    };
    if !candidate.shrink_to(nav_cap) {
        return Ok(None);
    }
    Ok(Some((nav_cap, r_cap)))
}

/// Commits or drops one operation's navigation-cache claim (D1).
///
/// The entry is returned to the table only after the operation's mutation guard
/// verified that the snapshot did not move; every other shape - a query error, a
/// failed verification, a write transaction, or a route that never leased - drops
/// it and records the release through the D7 counters.
pub(super) fn finish_nav_cache(
    lease: Option<NavCacheLease<'_>>,
    cache: Option<NavCache>,
    verified: bool,
) {
    match (verified, lease, cache) {
        (true, Some(lease), Some(cache)) => {
            let bytes = cache.retained_bytes();
            lease.commit(cache);
            note_nav_cache_bytes(bytes);
        }
        (_, lease, cache) => {
            drop(lease);
            evict_nav_cache(cache);
        }
    }
}

/// Commit ceiling for an entry whose retirement bitmap was leased out.
///
/// `surplus` comes from `PublishedGraph::graph_core_bytes()`, which already
/// subtracted the leased bitmap exactly once, so the entry may fill `surplus`
/// completely and still receive the bitmap back without a spurious shrink.
pub(super) fn nav_commit_ceiling(surplus: usize, retired_reserved: usize) -> usize {
    surplus.saturating_add(retired_reserved)
}

/// Cache ceiling an exact route may keep while its whole reader allowance is
/// still unspent.
///
/// The exact route prepares its readers after this pre-shrink, so the cache and
/// the entire allowance plus the reprepare headroom must fit `head` at every
/// instant - including during `admit_readers`, before the final, tighter cap is
/// computed from the readers that were actually admitted.
pub(super) fn exact_pre_reader_cap(head: usize, allowance: usize) -> usize {
    head.saturating_sub(allowance)
        .saturating_sub(REPREPARE_HEADROOM)
}

/// Final exact-route cache ceiling once readers and stale pool slots are known.
pub(super) fn exact_nav_cache_cap(head: usize, allowance: usize, live_stmt_bytes: usize) -> usize {
    head.saturating_sub(allowance.max(live_stmt_bytes))
        .saturating_sub(REPREPARE_HEADROOM)
}

/// Shrinks a taken entry to `cap`, dropping it when even its base does not fit.
pub(super) fn keep_nav_cache_inside(taken: &mut Option<NavCache>, cap: usize) {
    if taken
        .as_ref()
        .is_some_and(|entry| entry.retained_bytes() <= cap)
    {
        return;
    }
    let shrunk = taken
        .as_mut()
        .is_some_and(|entry| cap > 0 && entry.shrink_to(cap));
    if !shrunk {
        evict_nav_cache(taken.take());
    }
}

/// The navigation route one non-fallback graph operation was admitted to (D6.1).
// Exactly one route exists per operation, so the larger variant's inline size is
// paid once - not worth an allocation and an indirection on the traversal.
#[allow(clippy::large_enum_variant)]
pub(super) enum NavRoute<'a> {
    /// A warm or cold-admitted entry. The traversal is None when the entry caches
    /// adjacency only, and the operation then keeps the exact FP32 traversal. The
    /// second value is the core byte allowance GraphConfig must receive.
    Cached(Option<QuantTraversal<'a>>, usize),
    /// Format 7's operation-local path. A Some header is already validated, so
    /// the setup path never repeats the header and trailing-slab reads, and the
    /// root payload was already read on this route.
    Local(Option<CodeHeader>, Option<Vec<u8>>),
}

/// The canonical identity a navigation-cache key is built from (D2).
pub(super) struct NavIdentity {
    pub(super) instance_id: [u8; 16],
    pub(super) total_changes: i64,
    pub(super) shadow_stamp: ShadowStamp,
}
