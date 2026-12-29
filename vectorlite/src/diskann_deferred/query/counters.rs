use super::*;

// --- debug-only adapter instrumentation ---
//
// The counters are monotonic process-wide totals. A native test host measures a
// single query by reading before and after it. Release builds compile this
// module out, so no vectorlite_test_ symbol may appear in a release artifact.
#[cfg(debug_assertions)]
pub(super) mod instrumentation {
    use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

    /// Effective search list of the most recent knn operation.
    static LAST_SEARCH_L: AtomicU64 = AtomicU64::new(0);
    /// Completed reader executions since process start.
    static READER_EXECUTIONS: AtomicU64 = AtomicU64::new(0);
    /// with_vectors_batch override invocations since process start.
    static BATCH_CALLS: AtomicU64 = AtomicU64::new(0);
    /// One-shot request used by Debug-only contract tests to force demotion on
    /// the next query; consumed at operation start.
    static FORCE_DEMOTE: AtomicBool = AtomicBool::new(false);
    /// One-shot request used by Debug-only contract tests to disable the carry
    /// for the next query, exercising the D6 tight-budget path exactly; consumed
    /// at operation start.
    static FORCE_CARRY_OFF: AtomicBool = AtomicBool::new(false);
    /// One-shot request used by Debug-only contract tests to deny the streaming
    /// slab reader's incremental-BLOB open, exercising the bounded SQL slab path
    /// exactly; consumed at operation start.
    static FORCE_BLOB_OPEN_FAIL: AtomicBool = AtomicBool::new(false);
    /// Reader shapes whose next admission prepare attempt must be forced to fail,
    /// one bit per ReaderShape::ALL index.
    static FAIL_READER_PREPARE: AtomicU64 = AtomicU64::new(0);
    /// Three-table identity executions. Format-served routes must report zero;
    /// the D3 fallback's executions are counted here and in FALLBACK_3TABLE.
    static IDENTITY_3TABLE: AtomicU64 = AtomicU64::new(0);
    /// Every three-table execution performed by the D3 fallback route.
    static FALLBACK_3TABLE: AtomicU64 = AtomicU64::new(0);
    /// NodeExpand single-table reader/scalar executions.
    static NODE_EXPAND: AtomicU64 = AtomicU64::new(0);
    /// RerankPoint single-table reader/scalar executions.
    static RERANK_POINT: AtomicU64 = AtomicU64::new(0);
    /// NodeIdentity single-table reader/scalar executions.
    static NODE_IDENTITY: AtomicU64 = AtomicU64::new(0);
    /// Fixed non-traversal statement executions (C3 setup reads).
    static SETUP_READS: AtomicU64 = AtomicU64::new(0);
    /// Operations that admitted the retired-entry set through the reader cursor.
    static RETIRED_ADMISSIONS: AtomicU64 = AtomicU64::new(0);
    /// Operations whose retired set could not be admitted (whole-query fallback).
    static RETIRED_FALLBACKS: AtomicU64 = AtomicU64::new(0);
    /// Graph operations served from a cached, authenticated RetiredBitmap.
    static RETIRED_CACHE_HITS: AtomicU64 = AtomicU64::new(0);
    /// Filtered quantized operations served from a cached RowidMap.
    static ROWID_MAP_HITS: AtomicU64 = AtomicU64::new(0);
    /// RowidMap scans admitted into the navigation cache.
    static ROWID_MAP_LOADS: AtomicU64 = AtomicU64::new(0);
    /// Retired-entry set size resolved by the most recent graph-route query
    /// (zero when no member exists, the count when the set fell back).
    static RETIRED_SIZE: AtomicU64 = AtomicU64::new(0);
    /// Post-processing decision reads (charged rowid() resolutions).
    static DECISION_READS: AtomicU64 = AtomicU64::new(0);
    /// Neighbour-expansion reads (one per neighbors() call).
    static EXPANSIONS: AtomicU64 = AtomicU64::new(0);
    /// Scored candidate reads (one per single-table score execution).
    static SCORED_CANDIDATES: AtomicU64 = AtomicU64::new(0);
    /// Projection reads: one ExactPoint execution per projected result row.
    static PROJECTION_READS: AtomicU64 = AtomicU64::new(0);
    /// Resolved-rowid carry counters: consulted hits, real charged reads on a
    /// miss, admitted operations and the bytes of the last admitted shape.
    static CARRY_HITS: AtomicU64 = AtomicU64::new(0);
    static CARRY_MISSES: AtomicU64 = AtomicU64::new(0);
    static CARRY_ADMISSIONS: AtomicU64 = AtomicU64::new(0);
    static CARRY_BYTES: AtomicU64 = AtomicU64::new(0);
    /// Whole-generation bulk code loads: one lazy per-slab checksum verification
    /// in CodeStore::InMemory.
    static CODE_BULK_LOADS: AtomicU64 = AtomicU64::new(0);
    /// Streaming slab reads served by the incremental-BLOB handle.
    static CODE_SLAB_BLOB_READS: AtomicU64 = AtomicU64::new(0);
    /// Streaming slab reads served by the bounded SQL statement.
    static CODE_SLAB_SQL_READS: AtomicU64 = AtomicU64::new(0);
    /// Exact FP32 rerank reads over the collected top-R candidates.
    static RERANK_READS: AtomicU64 = AtomicU64::new(0);
    /// Slot-1 preparations of the two-table NodeScore form (quantization=none).
    static POINT_SLOT_NODE_SCORE: AtomicU64 = AtomicU64::new(0);
    /// Slot-1 preparations of the three-table RerankPoint form (quantized).
    static POINT_SLOT_RERANK_POINT: AtomicU64 = AtomicU64::new(0);
    /// Cumulative owner visits across completed queries.
    static OWNER_VISITS: AtomicU64 = AtomicU64::new(0);
    /// Owner visits of the most recently completed query.
    static LAST_QUERY_VISITS: AtomicU64 = AtomicU64::new(0);
    /// SQLite MEMUSED samples taken by this operation: admission plus every
    /// reprepare-gated re-measure. A non-reprepared reader is never re-sampled.
    static MEMUSED_SAMPLES: AtomicU64 = AtomicU64::new(0);
    /// Navigation-cache operations that served from a matching warm entry.
    static NAV_CACHE_HITS: AtomicU64 = AtomicU64::new(0);
    /// Navigation-cache operations that had to take the cold/uncached path.
    static NAV_CACHE_MISSES: AtomicU64 = AtomicU64::new(0);
    /// Navigation-cache entries dropped stale, over budget or on a write path.
    static NAV_CACHE_EVICTIONS: AtomicU64 = AtomicU64::new(0);
    /// Batch slab lookups answered by the cached packed codes.
    static NAV_CACHE_SLAB_HITS: AtomicU64 = AtomicU64::new(0);
    /// Batch slab lookups that had to read and validate a slab from storage.
    static NAV_CACHE_SLAB_MISSES: AtomicU64 = AtomicU64::new(0);
    /// Neighbour expansions answered by the cached four-byte adjacency lists.
    static NAV_CACHE_ADJ_HITS: AtomicU64 = AtomicU64::new(0);
    /// Neighbour expansions that had to execute one NodeExpand read.
    static NAV_CACHE_ADJ_MISSES: AtomicU64 = AtomicU64::new(0);
    /// Retained bytes of the cache entry last committed or released.
    static NAV_CACHE_BYTES: AtomicU64 = AtomicU64::new(0);
    /// One-shot request used by Debug-only contract tests to disable the
    /// navigation cache for the next query, exercising exactly the uncached
    /// Format 7 path; consumed at operation start.
    static FORCE_NAV_CACHE_OFF: AtomicBool = AtomicBool::new(false);
    /// Live process-wide gauge of retained read-only query statements. It is
    /// incremented on every admission (including a leased `QSLOT_META_ANCHOR`)
    /// and decremented only when the statement is actually finalized.
    static QUERY_STMT_RETAINED: AtomicU64 = AtomicU64::new(0);
    /// Reused retained slot executions/takes since the last counter reset.
    static QUERY_STMT_HITS: AtomicU64 = AtomicU64::new(0);
    /// Cold prepares that were admitted (or staged) into the retained pool.
    static QUERY_STMT_MISSES: AtomicU64 = AtomicU64::new(0);
    /// Evictions that finalized at least one retained query statement.
    static QUERY_STMT_EVICTIONS: AtomicU64 = AtomicU64::new(0);
    /// One-shot request used by Debug-only contract tests to run the next query
    /// with cross-query statement retention disabled; consumed at operation
    /// start.
    static FORCE_QUERY_READERS_OFF: AtomicBool = AtomicBool::new(false);

    pub(in super::super) fn set_search_l(l: usize) {
        LAST_SEARCH_L.store(u64::try_from(l).unwrap_or(u64::MAX), Ordering::Relaxed);
    }
    pub(in super::super) fn note_reader_execution() {
        READER_EXECUTIONS.fetch_add(1, Ordering::Relaxed);
    }
    pub(in super::super) fn note_batch_call() {
        BATCH_CALLS.fetch_add(1, Ordering::Relaxed);
    }
    pub(in super::super) fn take_force_demote() -> bool {
        FORCE_DEMOTE.swap(false, Ordering::Relaxed)
    }
    pub(in super::super) fn take_force_carry_off() -> bool {
        FORCE_CARRY_OFF.swap(false, Ordering::Relaxed)
    }
    pub(in super::super) fn take_force_blob_open_fail() -> bool {
        FORCE_BLOB_OPEN_FAIL.swap(false, Ordering::Relaxed)
    }
    pub(in super::super) fn take_force_nav_cache_off() -> bool {
        FORCE_NAV_CACHE_OFF.swap(false, Ordering::Relaxed)
    }
    pub(in super::super) fn note_nav_cache_eviction() {
        NAV_CACHE_EVICTIONS.fetch_add(1, Ordering::Relaxed);
    }
    pub(in super::super) fn note_nav_cache_bytes(bytes: usize) {
        NAV_CACHE_BYTES.store(u64::try_from(bytes).unwrap_or(u64::MAX), Ordering::Relaxed);
    }
    pub(in super::super) fn note_query_stmt_retained_add() {
        QUERY_STMT_RETAINED.fetch_add(1, Ordering::Relaxed);
    }
    pub(in super::super) fn note_query_stmt_retained_remove() {
        QUERY_STMT_RETAINED.fetch_sub(1, Ordering::Relaxed);
    }
    pub(in super::super) fn note_query_stmt_hit() {
        QUERY_STMT_HITS.fetch_add(1, Ordering::Relaxed);
    }
    pub(in super::super) fn note_query_stmt_miss() {
        QUERY_STMT_MISSES.fetch_add(1, Ordering::Relaxed);
    }
    pub(in super::super) fn note_query_stmt_eviction() {
        QUERY_STMT_EVICTIONS.fetch_add(1, Ordering::Relaxed);
    }
    pub(in super::super) fn take_force_query_readers_off() -> bool {
        FORCE_QUERY_READERS_OFF.swap(false, Ordering::Relaxed)
    }
    /// Zeroes the per-window retained-statement counters. `retained` is a live
    /// gauge, like `nav_cache_bytes`, and is deliberately left alone.
    pub(in super::super) fn reset_query_stmt_counters() {
        QUERY_STMT_HITS.store(0, Ordering::Relaxed);
        QUERY_STMT_MISSES.store(0, Ordering::Relaxed);
        QUERY_STMT_EVICTIONS.store(0, Ordering::Relaxed);
    }
    /// Current retained-statement gauge (the exported hook reads it directly
    /// and this crate's unit tests use this accessor).
    #[cfg(test)]
    pub(in super::super) fn query_stmt_retained() -> u64 {
        QUERY_STMT_RETAINED.load(Ordering::Relaxed)
    }
    /// Zeroes all eight navigation-cache counters for one measured operation.
    pub(in super::super) fn reset_nav_cache_counters() {
        NAV_CACHE_HITS.store(0, Ordering::Relaxed);
        NAV_CACHE_MISSES.store(0, Ordering::Relaxed);
        NAV_CACHE_EVICTIONS.store(0, Ordering::Relaxed);
        NAV_CACHE_SLAB_HITS.store(0, Ordering::Relaxed);
        NAV_CACHE_SLAB_MISSES.store(0, Ordering::Relaxed);
        NAV_CACHE_ADJ_HITS.store(0, Ordering::Relaxed);
        NAV_CACHE_ADJ_MISSES.store(0, Ordering::Relaxed);
        NAV_CACHE_BYTES.store(0, Ordering::Relaxed);
    }
    pub(in super::super) fn note_code_bulk_load() {
        CODE_BULK_LOADS.fetch_add(1, Ordering::Relaxed);
    }
    pub(in super::super) fn note_code_slab_blob_read() {
        CODE_SLAB_BLOB_READS.fetch_add(1, Ordering::Relaxed);
    }
    pub(in super::super) fn note_code_slab_sql_read() {
        CODE_SLAB_SQL_READS.fetch_add(1, Ordering::Relaxed);
    }
    /// Records which Slot-1 form this operation prepared.
    pub(in super::super) fn note_point_slot(with_current: bool) {
        if with_current {
            POINT_SLOT_RERANK_POINT.fetch_add(1, Ordering::Relaxed);
        } else {
            POINT_SLOT_NODE_SCORE.fetch_add(1, Ordering::Relaxed);
        }
    }
    pub(in super::super) fn note_carry_admission(bytes: usize) {
        CARRY_ADMISSIONS.fetch_add(1, Ordering::Relaxed);
        CARRY_BYTES.store(u64::try_from(bytes).unwrap_or(u64::MAX), Ordering::Relaxed);
    }
    /// Consumes one armed forced-failure bit for a shape.
    pub(in super::super) fn take_failed_prepare(shape_mask: u64) -> bool {
        let mut current = FAIL_READER_PREPARE.load(Ordering::Relaxed);
        loop {
            if current & shape_mask == 0 {
                return false;
            }
            match FAIL_READER_PREPARE.compare_exchange_weak(
                current,
                current & !shape_mask,
                Ordering::Relaxed,
                Ordering::Relaxed,
            ) {
                Ok(_) => return true,
                Err(observed) => current = observed,
            }
        }
    }
    pub(in super::super) fn note_verb(verb: super::Verb) {
        let counter = match verb {
            super::Verb::Identity3Table => &IDENTITY_3TABLE,
            super::Verb::Fallback3Table => &FALLBACK_3TABLE,
            super::Verb::NodeExpand => &NODE_EXPAND,
            super::Verb::RerankPoint => &RERANK_POINT,
            super::Verb::NodeIdentity => &NODE_IDENTITY,
            super::Verb::Setup => &SETUP_READS,
            super::Verb::RetiredAdmission => &RETIRED_ADMISSIONS,
            super::Verb::RetiredFallback => &RETIRED_FALLBACKS,
            super::Verb::RetiredCacheHit => &RETIRED_CACHE_HITS,
            super::Verb::RowidMapHit => &ROWID_MAP_HITS,
            super::Verb::RowidMapLoad => &ROWID_MAP_LOADS,
            super::Verb::Decision => &DECISION_READS,
            super::Verb::Expansion => &EXPANSIONS,
            super::Verb::Scored => &SCORED_CANDIDATES,
            super::Verb::Projection => &PROJECTION_READS,
            super::Verb::CarryHit => &CARRY_HITS,
            super::Verb::CarryMiss => &CARRY_MISSES,
            super::Verb::Rerank => &RERANK_READS,
            super::Verb::NavCacheHit => &NAV_CACHE_HITS,
            super::Verb::NavCacheMiss => &NAV_CACHE_MISSES,
            super::Verb::NavCacheEviction => &NAV_CACHE_EVICTIONS,
            super::Verb::NavCacheSlabHit => &NAV_CACHE_SLAB_HITS,
            super::Verb::NavCacheSlabMiss => &NAV_CACHE_SLAB_MISSES,
            super::Verb::NavCacheAdjHit => &NAV_CACHE_ADJ_HITS,
            super::Verb::NavCacheAdjMiss => &NAV_CACHE_ADJ_MISSES,
        };
        counter.fetch_add(1, Ordering::Relaxed);
    }
    pub(in super::super) fn note_retired_size(size: u64) {
        RETIRED_SIZE.store(size, Ordering::Relaxed);
    }
    pub(in super::super) fn record_owner_visits(visits: usize) {
        let visits = u64::try_from(visits).unwrap_or(u64::MAX);
        OWNER_VISITS.fetch_add(visits, Ordering::Relaxed);
        LAST_QUERY_VISITS.store(visits, Ordering::Relaxed);
    }
    /// Counts one MEMUSED sample of a live retained reader.
    pub(in super::super) fn note_memused_sample() {
        MEMUSED_SAMPLES.fetch_add(1, Ordering::Relaxed);
    }
    /// Resets the MEMUSED sample counter with the other query counters.
    pub(in super::super) fn reset_memused_samples() {
        MEMUSED_SAMPLES.store(0, Ordering::Relaxed);
    }

    /// Reports the effective search list used by the most recent query.
    ///
    /// Debug builds only; release artifacts export no instrumentation.
    #[no_mangle]
    pub extern "C" fn vectorlite_test_last_search_l() -> u64 {
        LAST_SEARCH_L.load(Ordering::Relaxed)
    }
    /// Reports the monotonic count of reused-reader executions.
    ///
    /// Debug builds only; release artifacts export no instrumentation.
    #[no_mangle]
    pub extern "C" fn vectorlite_test_reader_executions() -> u64 {
        READER_EXECUTIONS.load(Ordering::Relaxed)
    }
    /// Reports the monotonic count of with_vectors_batch override calls.
    ///
    /// Debug builds only; release artifacts export no instrumentation.
    #[no_mangle]
    pub extern "C" fn vectorlite_test_batch_calls() -> u64 {
        BATCH_CALLS.load(Ordering::Relaxed)
    }
    /// Reports three-table identity executions (zero on format-served routes).
    ///
    /// Debug builds only; release artifacts export no instrumentation.
    #[no_mangle]
    pub extern "C" fn vectorlite_test_identity_3table_executions() -> u64 {
        IDENTITY_3TABLE.load(Ordering::Relaxed)
    }
    /// Reports every three-table execution performed by the D3 fallback route.
    ///
    /// Debug builds only; release artifacts export no instrumentation.
    #[no_mangle]
    pub extern "C" fn vectorlite_test_fallback_3table_executions() -> u64 {
        FALLBACK_3TABLE.load(Ordering::Relaxed)
    }
    /// Reports single-table NodeExpand executions.
    ///
    /// Debug builds only; release artifacts export no instrumentation.
    #[no_mangle]
    pub extern "C" fn vectorlite_test_node_expand_executions() -> u64 {
        NODE_EXPAND.load(Ordering::Relaxed)
    }
    /// Reports single-table RerankPoint executions.
    ///
    /// Debug builds only; release artifacts export no instrumentation.
    #[no_mangle]
    pub extern "C" fn vectorlite_test_rerank_point_executions() -> u64 {
        RERANK_POINT.load(Ordering::Relaxed)
    }
    /// Reports whole-generation bulk code loads (one lazy slab verification each).
    ///
    /// Debug builds only; release artifacts export no instrumentation.
    #[no_mangle]
    pub extern "C" fn vectorlite_test_code_bulk_loads() -> u64 {
        CODE_BULK_LOADS.load(Ordering::Relaxed)
    }
    /// Reports streaming code slabs read through the incremental-BLOB handle.
    ///
    /// Debug builds only; release artifacts export no instrumentation.
    #[no_mangle]
    pub extern "C" fn vectorlite_test_code_slab_blob_reads() -> u64 {
        CODE_SLAB_BLOB_READS.load(Ordering::Relaxed)
    }
    /// Reports streaming code slabs read through the bounded SQL statement.
    ///
    /// Debug builds only; release artifacts export no instrumentation.
    #[no_mangle]
    pub extern "C" fn vectorlite_test_code_slab_sql_reads() -> u64 {
        CODE_SLAB_SQL_READS.load(Ordering::Relaxed)
    }
    /// Reports exact FP32 rerank reads over the collected top-R candidates.
    ///
    /// The value is bounded by the admitted `R` cap, so a quantized route reads
    /// at most `R` canonical entries rows however deep the traversal went.
    /// Debug builds only; release artifacts export no instrumentation.
    #[no_mangle]
    pub extern "C" fn vectorlite_test_rerank_reads() -> u64 {
        RERANK_READS.load(Ordering::Relaxed)
    }
    /// Reports two-table NodeScore Slot-1 preparations.
    ///
    /// A `quantization=none` operation must prepare exactly this form and never
    /// the three-table one. Debug builds only; release artifacts export no
    /// instrumentation.
    #[no_mangle]
    pub extern "C" fn vectorlite_test_point_slot_node_score() -> u64 {
        POINT_SLOT_NODE_SCORE.load(Ordering::Relaxed)
    }
    /// Reports three-table RerankPoint Slot-1 preparations.
    ///
    /// Every quantized operation must prepare exactly this form (it carries the
    /// current entry id its rerank validates). Debug builds only; release
    /// artifacts export no instrumentation.
    #[no_mangle]
    pub extern "C" fn vectorlite_test_point_slot_rerank_point() -> u64 {
        POINT_SLOT_RERANK_POINT.load(Ordering::Relaxed)
    }
    /// Resets the quantized-route code and rerank counters with the others.
    ///
    /// Debug builds only, matching every other process-wide query counter, so a
    /// native host can measure exactly one operation.
    pub(in super::super) fn reset_quant_counters() {
        CODE_BULK_LOADS.store(0, Ordering::Relaxed);
        CODE_SLAB_BLOB_READS.store(0, Ordering::Relaxed);
        CODE_SLAB_SQL_READS.store(0, Ordering::Relaxed);
        RERANK_READS.store(0, Ordering::Relaxed);
        POINT_SLOT_NODE_SCORE.store(0, Ordering::Relaxed);
        POINT_SLOT_RERANK_POINT.store(0, Ordering::Relaxed);
    }
    /// Zeroes the retired-cache and rowid-map counters with the others.
    pub(in super::super) fn reset_retired_map_counters() {
        RETIRED_CACHE_HITS.store(0, Ordering::Relaxed);
        ROWID_MAP_HITS.store(0, Ordering::Relaxed);
        ROWID_MAP_LOADS.store(0, Ordering::Relaxed);
    }
    /// Reports single-table NodeIdentity executions.
    ///
    /// Debug builds only; release artifacts export no instrumentation.
    #[no_mangle]
    pub extern "C" fn vectorlite_test_node_identity_executions() -> u64 {
        NODE_IDENTITY.load(Ordering::Relaxed)
    }
    /// Reports fixed non-traversal setup reads.
    ///
    /// Debug builds only; release artifacts export no instrumentation.
    #[no_mangle]
    pub extern "C" fn vectorlite_test_setup_reads() -> u64 {
        SETUP_READS.load(Ordering::Relaxed)
    }
    /// Reports retired-set reader admissions since process start.
    ///
    /// Debug builds only; release artifacts export no instrumentation.
    #[no_mangle]
    pub extern "C" fn vectorlite_test_retired_admissions() -> u64 {
        RETIRED_ADMISSIONS.load(Ordering::Relaxed)
    }
    /// Reports whole-query retired-set fallbacks since process start.
    ///
    /// Debug builds only; release artifacts export no instrumentation.
    #[no_mangle]
    pub extern "C" fn vectorlite_test_retired_fallbacks() -> u64 {
        RETIRED_FALLBACKS.load(Ordering::Relaxed)
    }
    /// Reports the size of the most recently admitted retired-entry set.
    ///
    /// Debug builds only; release artifacts export no instrumentation.
    #[no_mangle]
    pub extern "C" fn vectorlite_test_retired_size() -> u64 {
        RETIRED_SIZE.load(Ordering::Relaxed)
    }
    /// Reports graph operations served from a cached RetiredBitmap.
    ///
    /// Debug builds only; release artifacts export no instrumentation.
    #[no_mangle]
    pub extern "C" fn vectorlite_test_retired_cache_hits() -> u64 {
        RETIRED_CACHE_HITS.load(Ordering::Relaxed)
    }
    /// Reports filtered quantized operations served from a cached RowidMap.
    ///
    /// Debug builds only; release artifacts export no instrumentation.
    #[no_mangle]
    pub extern "C" fn vectorlite_test_rowid_map_hits() -> u64 {
        ROWID_MAP_HITS.load(Ordering::Relaxed)
    }
    /// Reports RowidMap scans admitted into the navigation cache.
    ///
    /// Debug builds only; release artifacts export no instrumentation.
    #[no_mangle]
    pub extern "C" fn vectorlite_test_rowid_map_loads() -> u64 {
        ROWID_MAP_LOADS.load(Ordering::Relaxed)
    }
    /// Reports post-processing decision reads.
    ///
    /// Debug builds only; release artifacts export no instrumentation.
    #[no_mangle]
    pub extern "C" fn vectorlite_test_decision_reads() -> u64 {
        DECISION_READS.load(Ordering::Relaxed)
    }
    /// Reports neighbour-expansion reads.
    ///
    /// Debug builds only; release artifacts export no instrumentation.
    #[no_mangle]
    pub extern "C" fn vectorlite_test_expansions() -> u64 {
        EXPANSIONS.load(Ordering::Relaxed)
    }
    /// Reports scored candidate reads.
    ///
    /// Debug builds only; release artifacts export no instrumentation.
    #[no_mangle]
    pub extern "C" fn vectorlite_test_scored_candidates() -> u64 {
        SCORED_CANDIDATES.load(Ordering::Relaxed)
    }
    /// Reports projection reads (one ExactPoint execution per projected row).
    ///
    /// A public knn_search() query always references the vector column, so the
    /// adapter always requests its vector payload: this is the per-result
    /// projection term the C3 identity must include alongside setup, expansion,
    /// scored-candidate and decision reads. Debug builds only; release artifacts
    /// export no instrumentation.
    #[no_mangle]
    pub extern "C" fn vectorlite_test_projection_reads() -> u64 {
        PROJECTION_READS.load(Ordering::Relaxed)
    }
    /// Reports carry hits (consulted resolutions that needed no SQL).
    ///
    /// Debug builds only; release artifacts export no instrumentation.
    #[no_mangle]
    pub extern "C" fn vectorlite_test_carry_hits() -> u64 {
        CARRY_HITS.load(Ordering::Relaxed)
    }
    /// Reports carry misses (real charged NodeIdentity reads).
    ///
    /// Debug builds only; release artifacts export no instrumentation.
    #[no_mangle]
    pub extern "C" fn vectorlite_test_carry_misses() -> u64 {
        CARRY_MISSES.load(Ordering::Relaxed)
    }
    /// Reports operations that admitted the carry through the reader cursor.
    ///
    /// Debug builds only; release artifacts export no instrumentation.
    #[no_mangle]
    pub extern "C" fn vectorlite_test_carry_admissions() -> u64 {
        CARRY_ADMISSIONS.load(Ordering::Relaxed)
    }
    /// Reports the charged bytes of the most recently admitted carry shape.
    ///
    /// Debug builds only; release artifacts export no instrumentation.
    #[no_mangle]
    pub extern "C" fn vectorlite_test_carry_bytes() -> u64 {
        CARRY_BYTES.load(Ordering::Relaxed)
    }
    /// Reports cumulative owner visits across completed queries.
    ///
    /// Debug builds only; release artifacts export no instrumentation.
    #[no_mangle]
    pub extern "C" fn vectorlite_test_owner_visit_total() -> u64 {
        OWNER_VISITS.load(Ordering::Relaxed)
    }
    /// Reports owner visits of the most recently completed query.
    ///
    /// Debug builds only; release artifacts export no instrumentation.
    #[no_mangle]
    pub extern "C" fn vectorlite_test_last_query_visits() -> u64 {
        LAST_QUERY_VISITS.load(Ordering::Relaxed)
    }
    /// Requests demotion of every admitted reader after its first completed read.
    ///
    /// The hook is one-shot, applies to the next knn operation initiated after the
    /// call (consumed at operation start), and is Debug builds only. It exists so
    /// contract tests can exercise the demotion path without corrupting the
    /// retained readers; results and visit charges must stay identical to the
    /// non-demoted path and an empty or reader-less operation consumes the request
    /// without demoting anything.
    #[no_mangle]
    pub extern "C" fn vectorlite_test_force_demote() {
        FORCE_DEMOTE.store(true, Ordering::Relaxed);
    }
    /// Disables the resolved-rowid carry for the next knn operation.
    ///
    /// The hook is one-shot, consumed at operation start, and Debug builds only.
    /// It exercises exactly the D6 tight-budget path (carry not admitted, final
    /// loop falls back to charged NodeIdentity reads) without changing the
    /// operation's budget, results, or visit charges. Release artifacts export
    /// no instrumentation.
    #[no_mangle]
    pub extern "C" fn vectorlite_test_force_carry_off() {
        FORCE_CARRY_OFF.store(true, Ordering::Relaxed);
    }
    /// Denies the streaming code-slab incremental-BLOB open for the next knn
    /// operation, so it takes the bounded SQL slab reader instead.
    ///
    /// The hook is one-shot, consumed at operation start, and Debug builds only.
    /// It changes neither the operation's budget, its results, nor its visit
    /// charges: the two streaming readers return identical bytes and distances.
    /// Release artifacts export no instrumentation.
    #[no_mangle]
    pub extern "C" fn vectorlite_test_force_blob_open_fail() {
        FORCE_BLOB_OPEN_FAIL.store(true, Ordering::Relaxed);
    }
    /// Reports operations that served from a matching warm navigation cache.
    ///
    /// Debug builds only; release artifacts export no instrumentation.
    #[no_mangle]
    pub extern "C" fn vectorlite_test_nav_cache_hits() -> u64 {
        NAV_CACHE_HITS.load(Ordering::Relaxed)
    }
    /// Reports operations that took the cold or uncached navigation path.
    ///
    /// Debug builds only; release artifacts export no instrumentation.
    #[no_mangle]
    pub extern "C" fn vectorlite_test_nav_cache_misses() -> u64 {
        NAV_CACHE_MISSES.load(Ordering::Relaxed)
    }
    /// Reports navigation-cache entries dropped by eviction.
    ///
    /// Debug builds only; release artifacts export no instrumentation.
    #[no_mangle]
    pub extern "C" fn vectorlite_test_nav_cache_evictions() -> u64 {
        NAV_CACHE_EVICTIONS.load(Ordering::Relaxed)
    }
    /// Reports batch slab lookups answered from cached packed codes.
    ///
    /// Debug builds only; release artifacts export no instrumentation.
    #[no_mangle]
    pub extern "C" fn vectorlite_test_nav_cache_slab_hits() -> u64 {
        NAV_CACHE_SLAB_HITS.load(Ordering::Relaxed)
    }
    /// Reports batch slab lookups that read and validated a stored slab.
    ///
    /// Debug builds only; release artifacts export no instrumentation.
    #[no_mangle]
    pub extern "C" fn vectorlite_test_nav_cache_slab_misses() -> u64 {
        NAV_CACHE_SLAB_MISSES.load(Ordering::Relaxed)
    }
    /// Reports neighbour expansions answered by cached adjacency lists.
    ///
    /// Debug builds only; release artifacts export no instrumentation.
    #[no_mangle]
    pub extern "C" fn vectorlite_test_nav_cache_adj_hits() -> u64 {
        NAV_CACHE_ADJ_HITS.load(Ordering::Relaxed)
    }
    /// Reports neighbour expansions that executed one NodeExpand read.
    ///
    /// Debug builds only; release artifacts export no instrumentation.
    #[no_mangle]
    pub extern "C" fn vectorlite_test_nav_cache_adj_misses() -> u64 {
        NAV_CACHE_ADJ_MISSES.load(Ordering::Relaxed)
    }
    /// Reports the retained bytes of the navigation cache entry last committed
    /// or released; zero means no entry is retained.
    ///
    /// Debug builds only; release artifacts export no instrumentation.
    #[no_mangle]
    pub extern "C" fn vectorlite_test_nav_cache_bytes() -> u64 {
        NAV_CACHE_BYTES.load(Ordering::Relaxed)
    }
    /// Disables the navigation cache for the next knn operation.
    ///
    /// The hook is one-shot, consumed at operation start even on an early route,
    /// and Debug builds only. It exercises exactly the uncached Format 7 path
    /// (bulk code load, memoized/streaming slabs, NodeExpand seeks) with results,
    /// budget and visit charges identical to the cached path. Release artifacts
    /// export no instrumentation.
    #[no_mangle]
    pub extern "C" fn vectorlite_test_force_nav_cache_off() {
        FORCE_NAV_CACHE_OFF.store(true, Ordering::Relaxed);
    }
    /// Reports SQLite MEMUSED samples taken since the last counter reset.
    ///
    /// One sample per admitted reader plus one per reprepare-gated re-measure:
    /// a reader whose REPREPARE counter did not move is never re-sampled, so
    /// `1 <= memused_samples <= prepares` holds for one operation.
    /// Debug builds only; release artifacts export no instrumentation.
    #[no_mangle]
    pub extern "C" fn vectorlite_test_memused_samples() -> u64 {
        MEMUSED_SAMPLES.load(Ordering::Relaxed)
    }
    /// Forces the next admission prepare attempt of each selected reader shape to
    /// fail, so a query silently falls back to scalar readers.
    ///
    /// mask selects shapes by ReaderShape::ALL bit index: bit 0 NodeExpand, bit 1
    /// RerankPoint, bit 2 NodeIdentity, bit 3 ExactUnfiltered, bit 4 ExactPoint.
    /// Each selected shape fails exactly one attempt and then behaves normally.
    /// The failure is a real sqlite3_prepare_v2 dispatch with invalid SQL, so
    /// vectorlite_test_prepare_attempts counts it while the successful-prepare
    /// counter does not. Debug builds only; release artifacts export none of this.
    #[no_mangle]
    pub extern "C" fn vectorlite_test_fail_reader_prepare(mask: u64) {
        FAIL_READER_PREPARE.fetch_or(mask, Ordering::Relaxed);
    }
    /// Reports reused retained query-statement slots since the last reset.
    ///
    /// Debug builds only; release artifacts export no instrumentation.
    #[no_mangle]
    pub extern "C" fn vectorlite_test_query_stmt_hits() -> u64 {
        QUERY_STMT_HITS.load(Ordering::Relaxed)
    }
    /// Reports cold prepares admitted into the retained query-statement pool.
    ///
    /// Debug builds only; release artifacts export no instrumentation.
    #[no_mangle]
    pub extern "C" fn vectorlite_test_query_stmt_misses() -> u64 {
        QUERY_STMT_MISSES.load(Ordering::Relaxed)
    }
    /// Reports evictions that finalized at least one retained query statement.
    ///
    /// Debug builds only; release artifacts export no instrumentation.
    #[no_mangle]
    pub extern "C" fn vectorlite_test_query_stmt_evictions() -> u64 {
        QUERY_STMT_EVICTIONS.load(Ordering::Relaxed)
    }
    /// Reports the live process-wide gauge of retained query statements.
    ///
    /// This is a live gauge, not a per-window counter: it is never zeroed by
    /// `reset_query_counters()`, so a native host can prove the exact
    /// `prepares + retained_before == finalizes + retained_after` conservation
    /// law and that a closed connection retained nothing. Debug builds only;
    /// release artifacts export no instrumentation.
    #[no_mangle]
    pub extern "C" fn vectorlite_test_query_stmt_retained() -> u64 {
        QUERY_STMT_RETAINED.load(Ordering::Relaxed)
    }
    /// Disables cross-query statement retention for the next knn operation.
    ///
    /// The hook is one-shot, consumed at operation start even on an early route,
    /// and Debug builds only. The operation evicts every retained statement and
    /// then runs exactly the per-query prepare/finalize path, so results, budget
    /// and visit charges are identical to the retained path. Release artifacts
    /// export no instrumentation.
    #[no_mangle]
    pub extern "C" fn vectorlite_test_force_query_readers_off() {
        FORCE_QUERY_READERS_OFF.store(true, Ordering::Relaxed);
    }
}

pub(super) fn record_search_l(l: usize) {
    #[cfg(debug_assertions)]
    instrumentation::set_search_l(l);
    #[cfg(not(debug_assertions))]
    let _ = l;
}
pub(super) fn note_reader_execution() {
    #[cfg(debug_assertions)]
    instrumentation::note_reader_execution();
}
pub(super) fn note_batch_call() {
    #[cfg(debug_assertions)]
    instrumentation::note_batch_call();
}
pub(super) fn take_force_demote() -> bool {
    #[cfg(debug_assertions)]
    {
        instrumentation::take_force_demote()
    }
    #[cfg(not(debug_assertions))]
    {
        false
    }
}
pub(super) fn take_failed_reader_prepare(shape: ReaderShape) -> bool {
    #[cfg(debug_assertions)]
    {
        instrumentation::take_failed_prepare(shape.mask())
    }
    #[cfg(not(debug_assertions))]
    {
        let _ = shape;
        false
    }
}
pub(super) fn take_force_carry_off() -> bool {
    #[cfg(debug_assertions)]
    {
        instrumentation::take_force_carry_off()
    }
    #[cfg(not(debug_assertions))]
    {
        false
    }
}
pub(super) fn take_force_blob_open_fail() -> bool {
    #[cfg(debug_assertions)]
    {
        instrumentation::take_force_blob_open_fail()
    }
    #[cfg(not(debug_assertions))]
    {
        false
    }
}
pub(super) fn take_force_nav_cache_off() -> bool {
    #[cfg(debug_assertions)]
    {
        instrumentation::take_force_nav_cache_off()
    }
    #[cfg(not(debug_assertions))]
    {
        false
    }
}
pub(super) fn take_force_query_readers_off() -> bool {
    #[cfg(debug_assertions)]
    {
        instrumentation::take_force_query_readers_off()
    }
    #[cfg(not(debug_assertions))]
    {
        false
    }
}
/// Records navigation-cache entries dropped by eviction, stale, over budget or
/// on a write path; a no-op in release builds.
///
/// Exposed to the store so DiskAnnTable::evict_nav_cache reports through the
/// same counter as the query path (D2.4).
pub(crate) fn note_nav_cache_eviction() {
    #[cfg(debug_assertions)]
    instrumentation::note_nav_cache_eviction();
}
/// Records the retained bytes of the cache entry last committed or released.
///
/// Zero means no entry is retained, so a host can prove a failed or write-path
/// operation left nothing behind. Exposed to the store for the same reason as
/// note_nav_cache_eviction; a no-op in release builds.
pub(crate) fn note_nav_cache_bytes(bytes: usize) {
    #[cfg(debug_assertions)]
    instrumentation::note_nav_cache_bytes(bytes);
    #[cfg(not(debug_assertions))]
    let _ = bytes;
}
/// Records one newly retained read-only query statement in the Debug gauge.
///
/// Exposed to the store, which owns the retained pool; a no-op in release
/// builds, where the whole instrumentation module is compiled out.
pub(crate) fn note_query_stmt_retained_add() {
    #[cfg(debug_assertions)]
    instrumentation::note_query_stmt_retained_add();
}
/// Records one finalized retained query statement in the Debug gauge.
///
/// The complement of [`note_query_stmt_retained_add`]; leasable anchors stay
/// counted until the return path finalizes them, never when they are taken.
pub(crate) fn note_query_stmt_retained_remove() {
    #[cfg(debug_assertions)]
    instrumentation::note_query_stmt_retained_remove();
}
/// Records one reused retained query-statement slot.
pub(super) fn note_query_stmt_hit() {
    #[cfg(debug_assertions)]
    instrumentation::note_query_stmt_hit();
}
/// Records one cold prepare admitted into the retained query-statement pool.
pub(super) fn note_query_stmt_miss() {
    #[cfg(debug_assertions)]
    instrumentation::note_query_stmt_miss();
}
/// Records one retained-query-statement eviction that finalized a slot.
pub(crate) fn note_query_stmt_eviction() {
    #[cfg(debug_assertions)]
    instrumentation::note_query_stmt_eviction();
}
/// Reports the live retained-query-statement gauge to this crate's unit tests.
#[cfg(all(test, debug_assertions))]
pub(crate) fn query_stmt_retained() -> u64 {
    instrumentation::query_stmt_retained()
}

pub(super) fn note_code_bulk_load() {
    #[cfg(debug_assertions)]
    instrumentation::note_code_bulk_load();
}
pub(super) fn note_code_slab_blob_read() {
    #[cfg(debug_assertions)]
    instrumentation::note_code_slab_blob_read();
}
pub(super) fn note_code_slab_sql_read() {
    #[cfg(debug_assertions)]
    instrumentation::note_code_slab_sql_read();
}
pub(super) fn note_carry_admission(bytes: usize) {
    #[cfg(debug_assertions)]
    instrumentation::note_carry_admission(bytes);
    #[cfg(not(debug_assertions))]
    let _ = bytes;
}

/// Debug-only counter selector shared by the query adapter call sites.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Verb {
    Identity3Table,
    Fallback3Table,
    NodeExpand,
    RerankPoint,
    NodeIdentity,
    Setup,
    RetiredAdmission,
    RetiredFallback,
    /// Noted when a warm navigation-cache entry supplies the certified bitmap.
    RetiredCacheHit,
    /// Noted once per filtered quantized query served by the cached RowidMap.
    RowidMapHit,
    /// Noted when a RowidMap scan is admitted into the navigation cache.
    RowidMapLoad,
    // Noted only from Debug-only phase instrumentation, so it is never
    // constructed by a release build.
    #[cfg_attr(not(debug_assertions), allow(dead_code))]
    Decision,
    Expansion,
    Scored,
    Projection,
    CarryHit,
    CarryMiss,
    /// Noted once per exact FP32 rerank read of a collected top-R candidate.
    Rerank,
    /// Noted when a matching warm navigation-cache entry served the operation.
    NavCacheHit,
    /// Noted when the operation had to take the cold or uncached navigation path.
    NavCacheMiss,
    /// Noted when a navigation-cache entry was dropped.
    NavCacheEviction,
    /// Noted per batch slab lookup answered from the cached packed codes.
    NavCacheSlabHit,
    /// Noted per batch slab lookup that read and validated a stored slab.
    NavCacheSlabMiss,
    /// Noted per neighbour expansion answered from cached adjacency lists.
    NavCacheAdjHit,
    /// Noted per neighbour expansion that executed one NodeExpand read.
    NavCacheAdjMiss,
}

/// Records one Debug-only counter event; a no-op in release builds.
pub(super) fn note(verb: Verb) {
    #[cfg(debug_assertions)]
    instrumentation::note_verb(verb);
    #[cfg(not(debug_assertions))]
    let _ = verb;
}
pub(super) fn note_retired_size(size: u64) {
    #[cfg(debug_assertions)]
    instrumentation::note_retired_size(size);
    #[cfg(not(debug_assertions))]
    let _ = size;
}
pub(super) fn record_owner_visits(visits: usize) {
    #[cfg(debug_assertions)]
    instrumentation::record_owner_visits(visits);
    #[cfg(not(debug_assertions))]
    let _ = visits;
}
pub(super) fn note_memused_sample() {
    #[cfg(debug_assertions)]
    instrumentation::note_memused_sample();
}
/// Records which Slot-1 form this operation prepared; a no-op in release builds.
pub(super) fn note_point_slot(with_current: bool) {
    #[cfg(debug_assertions)]
    instrumentation::note_point_slot(with_current);
    #[cfg(not(debug_assertions))]
    let _ = with_current;
}
/// Resets the Debug-only MEMUSED sample counter.
///
/// The FFI counter reset owns every process-wide query counter, so it calls this
/// so a native host can measure exactly one operation's samples. That reset is
/// Debug-only itself, so this helper is compiled out of release builds instead
/// of existing there as an uncalled no-op.
#[cfg(debug_assertions)]
pub(crate) fn reset_query_counters() {
    instrumentation::reset_memused_samples();
    instrumentation::reset_quant_counters();
    instrumentation::reset_retired_map_counters();
    // All eight D7 navigation-cache counters, so one native measurement covers
    // exactly one operation (D7).
    instrumentation::reset_nav_cache_counters();
    // The three per-window retained-statement counters; the retained gauge is a
    // live value and is never zeroed here (D5).
    instrumentation::reset_query_stmt_counters();
}
