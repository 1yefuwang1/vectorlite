//! Operation-local, read-only search of one published Format6 generation.
//! The metadata cursor anchors every read and all accepted projected bytes.
//! Native ID zero is ordinary data; the only frozen start point is explicit N.
//!
//! Format 6 addresses every published node by one packed `node_key` INTEGER
//! PRIMARY KEY, so the graph shapes are single `rowid=?` seeks and adjacency is
//! a four-byte `native_local_id` list. A quantized generation additionally
//! navigates on page-local code slabs (`diskann_generation_codes`) admitted from
//! the separate post-reader surplus slice, then reranks its bounded top-R
//! candidates against canonical FP32 vectors; `quantization=none`, a declined
//! slice and the three-table fallback all keep the exact FP32 traversal.
use std::mem::size_of;
use std::os::raw::c_int;

use crate::core::{RowidSet, SearchFilter, SearchResult};
use crate::diskann_build::BuildMetric;
use crate::diskann_core::{
    self, GraphConfig, GraphStore, NodeState, ResourceLimits, StoredVector, VectorBatchAction,
    EXPAND_BATCH_MAX,
};
use crate::diskann_quant::{
    param_hash64, setup_peak_bytes, CachedQuantParams, CodeHeader, EffectiveQuantizer,
    QuantCorrupt, QuantScorer, QUANT_SETUP_STMT_OVERHEAD, SLAB_MAX_BYTES,
};
use crate::diskann_store::codec::{
    blob_projection, bounded_blob, checked_id, checked_product, corrupt, decode_u32_ids,
    decode_vector_into, gen_key_bounds, int_projection, nonnegative, normalize_input, pack_gen_key,
    reserve, too_big, with_decoded_vector,
};
// The navigation cache owns the one canonical definition of both geometry types
// and of the mutation stamp, so `CacheKey`/`NavCache` and this adapter can never
// drift apart (D2/D3).
use crate::diskann_store::nav_cache::{
    CacheKey, CodeSlabs, NavCache, RetiredBitmap, RowidMap, ShadowStamp, ADJ_ENTRY_OVERHEAD,
    SLAB_ENTRY_OVERHEAD,
};
use crate::diskann_store::{
    generation_sql, graph_node_sql, metadata_sql, AnchorLease, DiskAnnTable, Generation,
    LazyProjection, Metadata, NavCacheLease, QueryProjection, QueryRows, QueryStatements,
    RetainedQueryStmt, StorageNames, QSLOT_CURRENT_VERIFY, QSLOT_EXACT_POINT,
    QSLOT_EXACT_UNFILTERED, QSLOT_GENERATION, QSLOT_NODE_EXPAND, QSLOT_NODE_IDENTITY,
    QSLOT_PRAGMA_DATA_VERSION, QSLOT_PRAGMA_SCHEMA_VERSION, QSLOT_RERANK_POINT,
    QSLOT_RETIRED_COUNT, QSLOT_ROOT_NODE, QSLOT_ROOT_SCORE, QSLOT_SHADOW_STAMP, QUERY_TIER_A_SLOTS,
};
use crate::ffi;
use crate::index_error::IndexError;
use crate::index_options::{DiskAnnBuildParams, QuantizationMode};
use crate::ops;
use crate::sqlite::{qualified_name, quote_identifier, BlobHandle, Statement, Step};
use crate::vector_space::DistanceType;

type Result<T> = std::result::Result<T, IndexError>;

/// Upper bound on the aggregate MEMUSED retained by one operation's eager reader
/// set. The set is prepared before GraphConfig exists, so the retained statements
/// and the core's copied allowance are disjoint by construction.
///
/// MEMUSED is an approximate, process-state-sensitive measure: the pinned SQLite
/// 3.51.2 reports roughly 68-80 KiB for the five shapes once a deferred build has
/// run in the process (about 8 prepares' worth fits easily in a fresh process at
/// the older 64 KiB cap, but that cap then silently demotes the projection-capable
/// shape and every projected result re-prepares). This cap is therefore a reserve
/// bound with room for that measurement variance rather than a tight fit. The
/// allowance still subtracts the core floor and the reprepare headroom from
/// cache_bytes before applying the cap, so tight budgets keep their partial/none
/// admission behaviour.
const MAX_READER_BYTES: usize = 256 * 1024;
/// Reserved above the admitted readers for SQLite transparent reprepare growth
/// and for the bytes released when a reader is demoted mid-operation.
const REPREPARE_HEADROOM: usize = 16 * 1024;
/// Number of distinct per-operation reader shapes (see ReaderShape).
const READER_SHAPES: usize = 5;
/// Bytes charged for one carry ring slot: an INTEGER-only native local id plus
/// an optional public rowid. The carry is operation-scoped and caches no
/// payload, only these two INTEGER columns.
const CARRY_SLOT_BYTES: usize = size_of::<(u64, Option<u64>)>();
/// Fixed container slack charged with the ring (Vec header plus cursor state).
const CARRY_CONTAINER_BYTES: usize = size_of::<CarryRing>();
/// Temporary SQL allowance charged for the one-shot slab/parameter scan
/// statements and the bounded streaming slab reader.
const SLAB_READER_OVERHEAD: usize = 16 * 1024;
/// Total-code-byte threshold above which the lazy MemoizedBlob reader is
/// preferred over the bulk InMemory load (D10 step 1/2).
const MEMOIZED_BULK_THRESHOLD: usize = 1_500_000;
/// Retained bytes of one uncached streaming slab reader: the current slab's
/// scratch plus its live BLOB handle or SQL statement VM.
const STREAMING_RETAINED_BYTES: usize = SLAB_MAX_BYTES + SLAB_READER_OVERHEAD;
/// Pre-prepare upper bound for the bounded 1-row warm retirement authentication
/// probe. The probe is prepared only after the cache entry has been trimmed so
/// this reserve still fits the post-floor head.
const TRANSIENT_PROBE_RESERVE: usize = 32 * 1024;
/// Pre-prepare upper bound for the four-column lazy rowid map scan.
const ROWID_SCAN_RESERVE: usize = 32 * 1024;
/// Calibrated filtered `exact_route` cutoff: a `rowid IN` set of at most this
/// many ids runs the exact point probes instead of a filtered graph traversal
/// whenever the visit budget can cover every probe and projection.
const FILTERED_EXACT_MAX_IDS: usize = 512;
/// Largest effective search list the low-selectivity adaptive beam may choose.
const ADAPTIVE_FILTER_MAX_L: usize = 800;
/// Largest multiplicative widening the low-selectivity adaptive beam may apply.
const ADAPTIVE_FILTER_MAX_SCALE: usize = 6;
/// Adaptive widening is disabled below this per-operation visit cap, so tight
/// `max_visits` fixtures always keep their exact `base_l` behaviour.
const ADAPTIVE_FILTER_MIN_MAX_VISITS: usize = 16_384;

// --- debug-only adapter instrumentation ---
//
// The counters are monotonic process-wide totals. A native test host measures a
// single query by reading before and after it. Release builds compile this
// module out, so no vectorlite_test_ symbol may appear in a release artifact.
#[cfg(debug_assertions)]
mod instrumentation {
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
    /// Format 6 path; consumed at operation start.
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

    pub(super) fn set_search_l(l: usize) {
        LAST_SEARCH_L.store(u64::try_from(l).unwrap_or(u64::MAX), Ordering::Relaxed);
    }
    pub(super) fn note_reader_execution() {
        READER_EXECUTIONS.fetch_add(1, Ordering::Relaxed);
    }
    pub(super) fn note_batch_call() {
        BATCH_CALLS.fetch_add(1, Ordering::Relaxed);
    }
    pub(super) fn take_force_demote() -> bool {
        FORCE_DEMOTE.swap(false, Ordering::Relaxed)
    }
    pub(super) fn take_force_carry_off() -> bool {
        FORCE_CARRY_OFF.swap(false, Ordering::Relaxed)
    }
    pub(super) fn take_force_blob_open_fail() -> bool {
        FORCE_BLOB_OPEN_FAIL.swap(false, Ordering::Relaxed)
    }
    pub(super) fn take_force_nav_cache_off() -> bool {
        FORCE_NAV_CACHE_OFF.swap(false, Ordering::Relaxed)
    }
    pub(super) fn note_nav_cache_eviction() {
        NAV_CACHE_EVICTIONS.fetch_add(1, Ordering::Relaxed);
    }
    pub(super) fn note_nav_cache_bytes(bytes: usize) {
        NAV_CACHE_BYTES.store(u64::try_from(bytes).unwrap_or(u64::MAX), Ordering::Relaxed);
    }
    pub(super) fn note_query_stmt_retained_add() {
        QUERY_STMT_RETAINED.fetch_add(1, Ordering::Relaxed);
    }
    pub(super) fn note_query_stmt_retained_remove() {
        QUERY_STMT_RETAINED.fetch_sub(1, Ordering::Relaxed);
    }
    pub(super) fn note_query_stmt_hit() {
        QUERY_STMT_HITS.fetch_add(1, Ordering::Relaxed);
    }
    pub(super) fn note_query_stmt_miss() {
        QUERY_STMT_MISSES.fetch_add(1, Ordering::Relaxed);
    }
    pub(super) fn note_query_stmt_eviction() {
        QUERY_STMT_EVICTIONS.fetch_add(1, Ordering::Relaxed);
    }
    pub(super) fn take_force_query_readers_off() -> bool {
        FORCE_QUERY_READERS_OFF.swap(false, Ordering::Relaxed)
    }
    /// Zeroes the per-window retained-statement counters. `retained` is a live
    /// gauge, like `nav_cache_bytes`, and is deliberately left alone.
    pub(super) fn reset_query_stmt_counters() {
        QUERY_STMT_HITS.store(0, Ordering::Relaxed);
        QUERY_STMT_MISSES.store(0, Ordering::Relaxed);
        QUERY_STMT_EVICTIONS.store(0, Ordering::Relaxed);
    }
    /// Current retained-statement gauge (the exported hook reads it directly
    /// and this crate's unit tests use this accessor).
    #[cfg(test)]
    pub(super) fn query_stmt_retained() -> u64 {
        QUERY_STMT_RETAINED.load(Ordering::Relaxed)
    }
    /// Zeroes all eight navigation-cache counters for one measured operation.
    pub(super) fn reset_nav_cache_counters() {
        NAV_CACHE_HITS.store(0, Ordering::Relaxed);
        NAV_CACHE_MISSES.store(0, Ordering::Relaxed);
        NAV_CACHE_EVICTIONS.store(0, Ordering::Relaxed);
        NAV_CACHE_SLAB_HITS.store(0, Ordering::Relaxed);
        NAV_CACHE_SLAB_MISSES.store(0, Ordering::Relaxed);
        NAV_CACHE_ADJ_HITS.store(0, Ordering::Relaxed);
        NAV_CACHE_ADJ_MISSES.store(0, Ordering::Relaxed);
        NAV_CACHE_BYTES.store(0, Ordering::Relaxed);
    }
    pub(super) fn note_code_bulk_load() {
        CODE_BULK_LOADS.fetch_add(1, Ordering::Relaxed);
    }
    pub(super) fn note_code_slab_blob_read() {
        CODE_SLAB_BLOB_READS.fetch_add(1, Ordering::Relaxed);
    }
    pub(super) fn note_code_slab_sql_read() {
        CODE_SLAB_SQL_READS.fetch_add(1, Ordering::Relaxed);
    }
    /// Records which Slot-1 form this operation prepared.
    pub(super) fn note_point_slot(with_current: bool) {
        if with_current {
            POINT_SLOT_RERANK_POINT.fetch_add(1, Ordering::Relaxed);
        } else {
            POINT_SLOT_NODE_SCORE.fetch_add(1, Ordering::Relaxed);
        }
    }
    pub(super) fn note_carry_admission(bytes: usize) {
        CARRY_ADMISSIONS.fetch_add(1, Ordering::Relaxed);
        CARRY_BYTES.store(u64::try_from(bytes).unwrap_or(u64::MAX), Ordering::Relaxed);
    }
    /// Consumes one armed forced-failure bit for a shape.
    pub(super) fn take_failed_prepare(shape_mask: u64) -> bool {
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
    pub(super) fn note_verb(verb: super::Verb) {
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
    pub(super) fn note_retired_size(size: u64) {
        RETIRED_SIZE.store(size, Ordering::Relaxed);
    }
    pub(super) fn record_owner_visits(visits: usize) {
        let visits = u64::try_from(visits).unwrap_or(u64::MAX);
        OWNER_VISITS.fetch_add(visits, Ordering::Relaxed);
        LAST_QUERY_VISITS.store(visits, Ordering::Relaxed);
    }
    /// Counts one MEMUSED sample of a live retained reader.
    pub(super) fn note_memused_sample() {
        MEMUSED_SAMPLES.fetch_add(1, Ordering::Relaxed);
    }
    /// Resets the MEMUSED sample counter with the other query counters.
    pub(super) fn reset_memused_samples() {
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
    pub(super) fn reset_quant_counters() {
        CODE_BULK_LOADS.store(0, Ordering::Relaxed);
        CODE_SLAB_BLOB_READS.store(0, Ordering::Relaxed);
        CODE_SLAB_SQL_READS.store(0, Ordering::Relaxed);
        RERANK_READS.store(0, Ordering::Relaxed);
        POINT_SLOT_NODE_SCORE.store(0, Ordering::Relaxed);
        POINT_SLOT_RERANK_POINT.store(0, Ordering::Relaxed);
    }
    /// Zeroes the retired-cache and rowid-map counters with the others.
    pub(super) fn reset_retired_map_counters() {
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
    /// and Debug builds only. It exercises exactly the uncached Format 6 path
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

fn record_search_l(l: usize) {
    #[cfg(debug_assertions)]
    instrumentation::set_search_l(l);
    #[cfg(not(debug_assertions))]
    let _ = l;
}
fn note_reader_execution() {
    #[cfg(debug_assertions)]
    instrumentation::note_reader_execution();
}
fn note_batch_call() {
    #[cfg(debug_assertions)]
    instrumentation::note_batch_call();
}
fn take_force_demote() -> bool {
    #[cfg(debug_assertions)]
    {
        instrumentation::take_force_demote()
    }
    #[cfg(not(debug_assertions))]
    {
        false
    }
}
fn take_failed_reader_prepare(shape: ReaderShape) -> bool {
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
fn take_force_carry_off() -> bool {
    #[cfg(debug_assertions)]
    {
        instrumentation::take_force_carry_off()
    }
    #[cfg(not(debug_assertions))]
    {
        false
    }
}
fn take_force_blob_open_fail() -> bool {
    #[cfg(debug_assertions)]
    {
        instrumentation::take_force_blob_open_fail()
    }
    #[cfg(not(debug_assertions))]
    {
        false
    }
}
fn take_force_nav_cache_off() -> bool {
    #[cfg(debug_assertions)]
    {
        instrumentation::take_force_nav_cache_off()
    }
    #[cfg(not(debug_assertions))]
    {
        false
    }
}
fn take_force_query_readers_off() -> bool {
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
fn note_query_stmt_hit() {
    #[cfg(debug_assertions)]
    instrumentation::note_query_stmt_hit();
}
/// Records one cold prepare admitted into the retained query-statement pool.
fn note_query_stmt_miss() {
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

fn note_code_bulk_load() {
    #[cfg(debug_assertions)]
    instrumentation::note_code_bulk_load();
}
fn note_code_slab_blob_read() {
    #[cfg(debug_assertions)]
    instrumentation::note_code_slab_blob_read();
}
fn note_code_slab_sql_read() {
    #[cfg(debug_assertions)]
    instrumentation::note_code_slab_sql_read();
}
fn note_carry_admission(bytes: usize) {
    #[cfg(debug_assertions)]
    instrumentation::note_carry_admission(bytes);
    #[cfg(not(debug_assertions))]
    let _ = bytes;
}

/// Debug-only counter selector shared by the query adapter call sites.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Verb {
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
fn note(verb: Verb) {
    #[cfg(debug_assertions)]
    instrumentation::note_verb(verb);
    #[cfg(not(debug_assertions))]
    let _ = verb;
}
fn note_retired_size(size: u64) {
    #[cfg(debug_assertions)]
    instrumentation::note_retired_size(size);
    #[cfg(not(debug_assertions))]
    let _ = size;
}
fn record_owner_visits(visits: usize) {
    #[cfg(debug_assertions)]
    instrumentation::record_owner_visits(visits);
    #[cfg(not(debug_assertions))]
    let _ = visits;
}
fn note_memused_sample() {
    #[cfg(debug_assertions)]
    instrumentation::note_memused_sample();
}
/// Records which Slot-1 form this operation prepared; a no-op in release builds.
fn note_point_slot(with_current: bool) {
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

/// The single query-side SQLite MEMUSED sample.
///
/// Every query sample goes through here so `vectorlite_test_memused_samples`
/// counts exactly the times SQLite is asked for a reader's heap footprint. A
/// retained reader is measured at admission and then only when its REPREPARE
/// counter moved, which is what makes transparent reprepares visible without
/// re-measuring every read.
fn measure_statement(statement: &Statement<'_>) -> Option<usize> {
    note_memused_sample();
    statement.memory_used()
}

/// Instrumentation phase of one graph-route operation. It attributes rowid()
/// resolutions to setup, expansion, post-processing or the post-processing tail
/// without changing any charge or result.
#[cfg(debug_assertions)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Phase {
    Setup,
    Traversal,
    PostProcess,
    Final,
}

fn unsupported() -> IndexError {
    IndexError::with_code(
        ffi::SQLITE_READONLY as i32,
        "DiskANN published query adapter is read-only",
    )
}

// Explicitly finalize on both success and failure. A primary SQL/read error is
// never replaced by a later cleanup failure. No auxiliary statement escapes.
fn finish<T>(statement: Statement<'_>, result: Result<T>) -> Result<T> {
    let cleanup = statement.finish();
    match result {
        Err(error) => Err(error),
        Ok(value) => cleanup.map(|()| value),
    }
}

/// Core's admitted effective search list: override.unwrap_or(search_l).max(k).
fn effective_l(override_l: Option<usize>, search_list_size: usize, count: usize) -> usize {
    override_l.unwrap_or(search_list_size).max(count)
}

/// Route-aware retained-reader allowance.
///
/// The graph route must leave the whole core floor plus the reprepare headroom
/// for GraphConfig; the exact route has no core admission and only reserves the
/// headroom. The allowance never exceeds MAX_READER_BYTES, and a head budget
/// that cannot cover the reservation yields zero (scalar-only operation).
fn reader_allowance(head: usize, floor: Option<usize>) -> usize {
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
fn core_bytes(head: usize, admitted: usize) -> usize {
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
fn exact_stream(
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
enum PooledExit {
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
fn pooled_exit(pooled: bool, slot_free: bool) -> PooledExit {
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
struct PendingSetup {
    slot: usize,
    statement: Option<Statement<'static>>,
    bytes: usize,
    reprepares: i32,
}

#[derive(Default)]
struct PendingSetupStmts {
    items: Vec<PendingSetup>,
}

impl PendingSetupStmts {
    fn new() -> Self {
        Self { items: Vec::new() }
    }
    /// Stages one freshly prepared statement and its MEMUSED measurement.
    ///
    /// Staging reserves nothing: `commit` is the only place a staged statement is
    /// charged, so the Tier-B budget keeps its strict priority order (metadata
    /// anchor, mutation stamp, then these setup/pragma/root statements) and a
    /// lower-priority reader can never displace a higher-priority one.
    fn stage(&mut self, slot: usize, statement: Statement<'static>, bytes: usize) {
        self.items.push(PendingSetup {
            slot,
            reprepares: statement.reprepares(),
            statement: Some(statement),
            bytes,
        });
    }
    /// Finalizes every staged statement. A staged statement was never admitted,
    /// so this never touches the retained gauge.
    fn finish_all(&mut self) {
        for item in &mut self.items {
            if let Some(statement) = item.statement.take() {
                let _ = statement.finish();
            }
        }
        self.items.clear();
    }
    /// Offers each staged statement inside `cursor` and admits it within the
    /// pool's `admitted_cap`, finalizing anything that does not fit (D3.3 P5).
    fn commit(&mut self, pool: &mut QueryStatements, cursor: &mut ReaderAllowance) {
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
struct TierSplit {
    /// Bytes the six setup/pragma statements may retain.
    tier_b_budget: usize,
    /// Bytes handed to the navigation cache.
    nav_surplus: usize,
    /// Bytes the split reserved away from the navigation cache for Tier-B
    /// statements, the mutation stamp checked out for this operation and any
    /// anchor a concurrent cursor still holds.
    reserved: usize,
    /// The same reservation without the operation-local mutation stamp: on
    /// `NavRoute::Local` only statements that survive the operation occupy the
    /// copied core allowance, and a transient stamp is finalized instead.
    core_reserved: usize,
    /// Exact ceiling admitted Tier-A plus Tier-B statements may occupy.
    admitted_cap: usize,
    /// Whether the tight branch was taken.
    tight: bool,
}

fn two_tier_split(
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
fn lazy_admit_projection(lazy: &mut LazyProjection, outstanding: usize) -> Result<()> {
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
fn lazy_charge_projection_visit(lazy: &mut LazyProjection) {
    lazy.remaining_visits = lazy.remaining_visits.saturating_sub(1);
    lazy.total_visits_so_far = lazy.total_visits_so_far.saturating_add(1);
    record_owner_visits(lazy.total_visits_so_far);
}

/// The single-row repeat cache answer, so a second `COL_VECTOR` reference on the
/// same row executes no SQL and charges no second visit.
fn lazy_cached_row(lazy: &LazyProjection, current: usize) -> Option<&[u8]> {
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
fn pooled_read<T>(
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
fn prepare_reader_sql(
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
enum ReprepareSample {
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
fn reprepare_sample(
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
fn take_pooled(table: &DiskAnnTable, slot: usize) -> Option<RetainedQueryStmt> {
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
struct StagedReader {
    slot: usize,
    statement: Option<Statement<'static>>,
    /// MEMUSED at the cold prepare; the commit admits exactly this measurement.
    bytes: usize,
    reprepares: i32,
}

/// Runs one lazy route read on the operation-local staged statement for `slot`.
///
/// Returns `None` when retention is off or the cold prepare failed, so the
/// caller serves the read from its transient prepare/finalize path. A reused
/// staged statement costs zero prepares, zero MEMUSED samples and zero gauge
/// changes; a cold one is prepared and measured exactly once.
fn staged_read<T>(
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
enum CommitStage {
    TierA,
    TierB,
}

/// Classifies one staged slot by its commit stage.
fn commit_stage(slot: usize) -> CommitStage {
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
fn commit_admits(stage: CommitStage, tier_b_budget: usize) -> bool {
    match stage {
        CommitStage::TierA => true,
        CommitStage::TierB => tier_b_budget > 0,
    }
}

/// Finalizes every staged lazy reader that was not admitted.
///
/// A staged reader was never admitted, so this never touches the retained
/// gauge: it is the operation's own transient cleanup.
fn finalize_staged(staged: &mut Vec<StagedReader>) {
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
fn current_verify_pass(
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
struct ReaderAllowance {
    remaining: usize,
    closed: bool,
}
impl ReaderAllowance {
    fn new(allowance: usize) -> Self {
        Self {
            remaining: allowance,
            closed: false,
        }
    }
    /// Whether admission has ended, so no lower-priority shape may be prepared.
    fn closed(&self) -> bool {
        self.closed
    }
    /// Returns the measured bytes when the offered shape is admitted.
    fn offer(&mut self, measured: Option<usize>) -> Option<usize> {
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
    fn offer_non_closing(&mut self, measured: Option<usize>) -> Option<usize> {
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
enum ReaderShape {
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
    const ALL: [Self; READER_SHAPES] = [
        Self::NodeExpand,
        Self::RerankPoint,
        Self::NodeIdentity,
        Self::ExactUnfiltered,
        Self::ExactPoint,
    ];
    fn index(self) -> usize {
        self as usize
    }
    /// The retained query-statement slot this shape occupies (D3.2).
    fn slot(self) -> Option<usize> {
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
    fn mask(self) -> u64 {
        1u64 << self.index()
    }
    /// SQL text for this shape under one published generation. None means the
    /// shape cannot be represented for this generation, which silently keeps it
    /// on the scalar path.
    ///
    /// Both generation-dependent shapes (the adjacency bound and the Slot 1
    /// point form) must be prepared from `generation.build`, never from the
    /// table declaration, so a retained reader always matches the graph it reads.
    fn sql(self, table: &DiskAnnTable, generation: &Generation) -> Option<String> {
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
struct ReaderPlan {
    shapes: [ReaderShape; READER_SHAPES],
    len: usize,
}
impl ReaderPlan {
    fn new() -> Self {
        Self {
            shapes: [ReaderShape::NodeExpand; READER_SHAPES],
            len: 0,
        }
    }
    fn push(&mut self, shape: ReaderShape) {
        if self.len < READER_SHAPES && !self.as_slice().contains(&shape) {
            self.shapes[self.len] = shape;
            self.len += 1;
        }
    }
    fn as_slice(&self) -> &[ReaderShape] {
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
fn graph_reader_plan(filter: &SearchFilter<'_>, project: bool) -> ReaderPlan {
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
fn exact_reader_plan(filter: &SearchFilter<'_>, project: bool) -> ReaderPlan {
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
fn demotion_order(measured: &[Option<usize>]) -> Vec<usize> {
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
fn demotion_needed(high_water: usize, admitted_total: usize) -> bool {
    high_water > admitted_total.saturating_add(REPREPARE_HEADROOM)
}

/// Whether a retained reader must be re-measured before this read.
///
/// SQLite rebuilds a prepared program transparently after DDL and leaves the
/// admission-time MEMUSED stale. Its REPREPARE counter is the only signal that
/// the compiled program moved, so an unmoved counter never re-samples and a
/// moved one re-measures exactly once per movement.
fn should_remeasure(last: i32, current: i32) -> bool {
    last != current
}

/// Per-operation reused readers. Every retained statement is finalized before
/// knn returns; a shape falls back to HEAD's scalar prepare/finalize path once
/// it is not retained (never admitted, or demoted).
struct Readers {
    statements: [Option<Statement<'static>>; READER_SHAPES],
    /// Latest MEMUSED for each retained shape (None when not retained).
    measurements: [Option<usize>; READER_SHAPES],
    /// REPREPARE counter sampled with the retained measurement. `i32::MIN` is
    /// the never-measured sentinel, so even a first read from counter zero
    /// re-measures once and every finalized slot starts over.
    reprepares: [i32; READER_SHAPES],
    /// True for a shape whose statement was taken from the retained pool, so the
    /// commit step puts it back instead of trying to admit it again.
    pooled: [bool; READER_SHAPES],
    /// Sum of the admission measurements for the retained shapes.
    retained_total: usize,
    /// Non-demotable admitted bytes (the retired-set shape). The load statement
    /// itself drains and finalizes, but its measured bytes and the owned id set
    /// stay recorded so demotion and the copied core allowance never forget them.
    pinned_total: usize,
    /// Highest retained aggregate observed since the last demotion.
    high_water: usize,
    /// One-shot Debug demotion request captured at operation start; always false
    /// in release builds and never read while a reader is on a row.
    force_demote: bool,
    /// Whether any reader was demoted (or `force_demote` fired) during this
    /// operation. A demoted operation never commits its readers back (D3.3).
    demoted: bool,
    /// Statements that came from the retained pool and were finalized here
    /// (demotion, an unmeasurable reprepare or a failed operation). The pool owns
    /// their gauge credit, so the graph drains this list and discards them
    /// through `QueryStatements::discard_taken` exactly once.
    obsolete: Vec<RetainedQueryStmt>,
}
impl Readers {
    fn new() -> Self {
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
    fn arm_force_demote(&mut self, force: bool) {
        self.force_demote = force;
    }
    /// Takes the retained statement for one logical read. The slot stays empty
    /// until the read has drained to Done and the statement is restored, so a
    /// partially consumed reader can never be handed out twice.
    fn take(&mut self, shape: ReaderShape) -> Option<Statement<'static>> {
        self.statements[shape.index()].take()
    }
    fn restore(&mut self, shape: ReaderShape, statement: Statement<'static>) {
        self.statements[shape.index()] = Some(statement);
    }
    fn retain(&mut self, shape: ReaderShape, statement: Statement<'static>, bytes: usize) {
        self.retain_with_origin(shape, statement, bytes, false);
    }
    /// Retains a shape whose statement was taken from the retained pool.
    fn retain_retained(&mut self, shape: ReaderShape, statement: Statement<'static>, bytes: usize) {
        self.retain_with_origin(shape, statement, bytes, true);
    }
    fn retain_with_origin(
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
    fn abandon(&mut self, shape: ReaderShape) -> (Option<usize>, bool) {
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
    fn survivors(&mut self) -> Vec<(ReaderShape, Statement<'static>, usize, i32, bool)> {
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
    fn has_obsolete(&self) -> bool {
        !self.obsolete.is_empty()
    }
    /// Records a non-demotable admitted shape (the retired-set load).
    fn pin(&mut self, bytes: usize) {
        self.pinned_total = self.pinned_total.saturating_add(bytes);
    }
    /// Every admitted byte: pinned shapes plus the retained reader set.
    fn admitted_total(&self) -> usize {
        self.retained_total.saturating_add(self.pinned_total)
    }
    /// Non-demotable bytes only, for admission arithmetic tests.
    #[cfg(test)]
    fn pinned_total(&self) -> usize {
        self.pinned_total
    }
    /// Summed retained measurements in shape order.
    ///
    /// A retained shape is exactly one with a recorded measurement: `retain`
    /// records both and `finalize` clears both. `note_read` lifts the statement
    /// out of its slot while it samples, but keeps the measurement, so the shape
    /// stays in the demotion arithmetic until the sample decides its fate.
    fn aggregate(&self) -> usize {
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
    fn note_read(&mut self, shape: ReaderShape) {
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
    fn apply_read_sample(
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
    fn finalize(&mut self, shape: ReaderShape) {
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
    fn demote_all(&mut self) {
        for shape in ReaderShape::ALL {
            self.finalize(shape);
        }
        self.reprepares.fill(i32::MIN);
        self.pooled.fill(false);
        self.high_water = 0;
        self.demoted = true;
    }
    fn demote_to_admitted(&mut self) {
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
    fn finish_all(&mut self) -> Result<()> {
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
struct CarryRing {
    slots: Vec<(u64, Option<u64>)>,
    /// Fixed logical capacity; the allocated Vec may report more.
    capacity: usize,
    /// Next slot to overwrite once the ring is full.
    next: usize,
}
impl CarryRing {
    fn with_capacity(capacity: usize) -> Result<Self> {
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
    fn get(&self, id: u64) -> Option<Option<u64>> {
        self.slots
            .iter()
            .find(|(candidate, _)| *candidate == id)
            .map(|(_, rowid)| *rowid)
    }
    /// Inserts one resolution, overwriting the oldest slot once the ring is full.
    fn insert(&mut self, id: u64, rowid: Option<u64>) {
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
fn carry_capacity(effective_l: usize) -> Result<usize> {
    effective_l
        .checked_add(1)
        .ok_or_else(|| too_big("DiskANN carry capacity overflow"))
}

/// Charged bytes of the carry shape: one fixed slot per ring entry plus the
/// container slack. Independent of runtime measurements, so it is unit-pinned
/// and the T0 boundary constants apply unchanged.
fn carry_bytes(effective_l: usize) -> usize {
    effective_l
        .saturating_add(1)
        .saturating_mul(CARRY_SLOT_BYTES)
        .saturating_add(CARRY_CONTAINER_BYTES)
}

/// Consults the carry. Returning None means a miss and therefore a real read;
/// a disabled carry (tight budget) is a permanent miss for this operation.
fn carry_lookup(carry: &Option<CarryRing>, id: u64) -> Option<Option<u64>> {
    carry.as_ref().and_then(|carry| carry.get(id))
}

/// Whether a rowid() call may record its resolution: only the decision reads
/// performed inside Output::post_process populate the carry.
fn carry_populates(in_post_process: bool) -> bool {
    in_post_process
}

#[derive(Debug)]
struct Budget {
    visits: usize,
    max_visits: usize,
    /// HEAD's unchanged owner reservation.
    owner: usize,
    cache_bytes: usize,
}
impl Budget {
    fn admit(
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
    fn admit_for_degree(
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
        // slot: Format 6 stores a four-byte slot, so the copied slot blob (4 B),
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
    fn head_bytes(&self) -> usize {
        self.cache_bytes - self.owner
    }
    fn reader_allowance(&self, floor: Option<usize>) -> usize {
        reader_allowance(self.head_bytes(), floor)
    }
    fn core_bytes(&self, admitted: usize) -> usize {
        core_bytes(self.head_bytes(), admitted)
    }
    fn visit(&mut self) -> Result<()> {
        if self.visits >= self.max_visits {
            return Err(too_big("DiskANN query exceeded max_visits"));
        }
        self.visits += 1;
        Ok(())
    }
    fn remaining(&self) -> usize {
        self.max_visits - self.visits
    }
}

// --- statement shapes -------------------------------------------------------
//
// Format 5 makes the published node row self-contained, so every graph-route
// read is a single-table point lookup. The exact routes keep an indexed
// two-table plan and the D3 fallback keeps HEAD's three-table join shape with
// Format-5 role semantics.

/// Single-table identity columns carried by every node-row reader shape.
const NODE_IDENTITY_COLUMNS: &str = "entry_id,public_rowid,state";

/// NodeIdentity: identity columns only, the smallest prefix read.
fn node_identity_sql(table: &DiskAnnTable) -> String {
    node_identity_sql_for(table.names())
}

/// Shape-preserving builder for `node_identity_sql`, shared with the unit test.
fn node_identity_sql_for(names: &StorageNames) -> String {
    format!(
        "SELECT {NODE_IDENTITY_COLUMNS} FROM {} WHERE node_key=?1",
        names.graph_nodes
    )
}

/// Column positions of the one point reader slot (Slot 1).
///
/// Slot 1 depends on the PUBLISHED generation's quantization but is never a new
/// reader shape (READER_SHAPES = 5): a `quantization=none` generation prepares
/// the nine-column two-table NodeScore shape (no current join), and every other
/// generation prepares the ten-column three-table RerankPoint shape.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct PointColumns {
    /// Column carrying `c.entry_id`, present only on the three-table shape.
    current: Option<usize>,
    /// Column carrying the canonical vector byte length.
    length: usize,
    /// Column carrying the canonical vector payload.
    payload: usize,
}

/// NodeScore (quantization=none): nine columns, two tables, no current join.
const NODE_SCORE_COLUMNS: PointColumns = PointColumns {
    current: None,
    length: 7,
    payload: 8,
};

/// RerankPoint (quantized): ten columns, three tables, current entry at 7.
const RERANK_POINT_COLUMNS: PointColumns = PointColumns {
    current: Some(7),
    length: 8,
    payload: 9,
};

/// The point-column layout Slot 1 prepares for one generation's quantization.
///
/// The shape follows the published generation, never the table declaration: a
/// maintenance override may have built the serving graph with a different
/// `quantization` than `CREATE VIRTUAL TABLE` declared.
fn point_columns(quantization: QuantizationMode) -> PointColumns {
    if quantization == QuantizationMode::None {
        NODE_SCORE_COLUMNS
    } else {
        RERANK_POINT_COLUMNS
    }
}

/// The point-reader SQL Slot 1 prepares for one generation's quantization.
fn point_sql(table: &DiskAnnTable, quantization: QuantizationMode) -> String {
    point_sql_for(table.names(), table.vector_bytes(), quantization)
}

/// Shape-preserving builder for `point_sql`, shared with the unit test.
fn point_sql_for(
    names: &StorageNames,
    vector_bytes: usize,
    quantization: QuantizationMode,
) -> String {
    if quantization == QuantizationMode::None {
        node_score_sql_for(names, vector_bytes)
    } else {
        rerank_point_sql_for(names, vector_bytes)
    }
}

/// NodeScore: one node-key seek plus the canonical entries row and its vector.
///
/// This is Slot 1 for `quantization=none`: eligibility is the retire-maintained
/// set exactly as Format 5, so scoring never needs the `current` join at all. It
/// keeps the same seven identity/interval columns as RerankPoint and appends the
/// vector length and payload at columns 7 and 8.
///
/// Shape-preserving builder for this Slot 1 form, shared with `point_sql_for`
/// and the unit test.
fn node_score_sql_for(names: &StorageNames, vector_bytes: usize) -> String {
    let vector = blob_projection("e.vector", vector_bytes, true);
    format!(
        "SELECT n.entry_id,n.public_rowid,n.state,e.entry_id,e.public_rowid,e.created_revision,e.retired_revision,{vector} FROM {} n LEFT JOIN {} e ON e.entry_id=n.entry_id WHERE n.node_key=?1",
        names.graph_nodes, names.entries
    )
}

/// RerankPoint: one node-key seek plus the canonical entries row and the
/// `current` row that public rowid serves.
///
/// Format 6 keeps the node row payload-free, so a scored candidate's vector is
/// read from `diskann_entries` by the entry id the published node froze at
/// import. The row also carries the creation/retirement interval columns (D10 row
/// 4: interval bounds first, then exact agreement between `retired_revision` and
/// the retire-maintained set) and the `current` entry id for this public rowid.
/// A quantized route requires `c.entry_id == n.entry_id` on every reranked
/// candidate, and a retained RerankPoint is reused with `require_current = false`
/// when a quantized generation declines quantization or stores a kind-0 fallback
/// header, which keeps exactly Format-5's projection-time semantics.
///
/// Shape-preserving builder for this Slot 1 form, shared with `point_sql_for`
/// and the unit test.
fn rerank_point_sql_for(names: &StorageNames, vector_bytes: usize) -> String {
    let vector = blob_projection("e.vector", vector_bytes, true);
    format!(
        "SELECT n.entry_id,n.public_rowid,n.state,e.entry_id,e.public_rowid,e.created_revision,e.retired_revision,c.entry_id,{vector} FROM {} n LEFT JOIN {} e ON e.entry_id=n.entry_id LEFT JOIN {} c ON c.public_rowid=n.public_rowid WHERE n.node_key=?1",
        names.graph_nodes, names.entries, names.current
    )
}

/// RootScore: the frozen root's identity columns and inline vector.
///
/// Only the explicit start point still carries a payload on its node row; every
/// other native id is scored from the canonical entries table.
fn root_score_sql(table: &DiskAnnTable) -> String {
    root_score_sql_for(table.names(), table.vector_bytes())
}

/// Shape-preserving builder for `root_score_sql`, shared with the unit test.
fn root_score_sql_for(names: &StorageNames, vector_bytes: usize) -> String {
    let vector = blob_projection("vector", vector_bytes, true);
    format!(
        "SELECT {NODE_IDENTITY_COLUMNS},{vector} FROM {} WHERE node_key=?1",
        names.graph_nodes
    )
}

/// NodeExpand: identity columns and the adjacency, never the vector payload.
///
/// Format 6 neighbours are four-byte `native_local_id` slots, so the whole-row
/// adjacency bound is `physical_degree * 4` bytes for the GENERATION being
/// read: the bound is an argument because a published override may have built
/// the graph with a different degree than the table declaration.
fn node_expand_sql(table: &DiskAnnTable, physical_degree: usize) -> Option<String> {
    node_expand_sql_for(table.names(), physical_degree)
}

/// Shape-preserving builder for `node_expand_sql`, shared with the unit test.
fn node_expand_sql_for(names: &StorageNames, physical_degree: usize) -> Option<String> {
    let adjacency = checked_product(physical_degree, 4, "query adjacency").ok()?;
    let neighbors = blob_projection("neighbors", adjacency, false);
    Some(format!(
        "SELECT {NODE_IDENTITY_COLUMNS},{neighbors} FROM {} WHERE node_key=?1",
        names.graph_nodes
    ))
}

/// Three-table fallback with HEAD's join shape. Current membership still decides
/// eligibility because the fallback runs precisely when the retire-maintained set
/// could not be admitted, and the vector payload reverts to the canonical
/// `e.vector` (Format-4 semantics). The row projects the entries interval columns
/// so the restored retirement-consistency checks run on this route too (D10 row
/// 4), and the `n.vector IS NULL` flag reports the root-only node payload shape so
/// role validation can reject a mis-shaped row.
fn fallback_sql(table: &DiskAnnTable, vector: bool) -> String {
    fallback_sql_for(table.names(), table.vector_bytes(), vector)
}

/// Shape-preserving builder for `fallback_sql`, shared with the unit test that
/// pins the restored retirement columns (D10 row 4).
fn fallback_sql_for(names: &StorageNames, vector_bytes: usize, vector: bool) -> String {
    let payload = if vector {
        // Exactly HEAD's role-dependent payload: the frozen root has no entries
        // row, so its node-row copy is the only source; every live node reverts
        // to the canonical entries vector.
        format!(
            ",{}",
            blob_projection(
                "CASE WHEN n.state=2 THEN n.vector ELSE e.vector END",
                vector_bytes,
                true
            )
        )
    } else {
        String::new()
    };
    format!(
        "SELECT n.entry_id,n.state,n.public_rowid,e.public_rowid,e.created_revision,e.retired_revision,c.entry_id,(n.vector IS NULL){payload} FROM {} n LEFT JOIN {} e ON e.entry_id=n.entry_id LEFT JOIN {} c ON c.public_rowid=e.public_rowid WHERE n.node_key=?1",
        names.graph_nodes, names.entries, names.current
    )
}

/// Indexed exact plan: current's primary key plus the existing
/// UNIQUE(generation_id, entry_id) index on the published nodes. Eligibility is
/// current membership exactly as HEAD, with HEAD's `eligible_sql` interval columns
/// restored: the published rowid, `e.created_revision`, `e.retired_revision` and
/// the current rowid are projected on both shapes, and the vector payload reverts
/// to the canonical entries row (Format-4 semantics), joined by the same entry id.
///
/// The `entries` LEFT JOIN is unconditional — even for `internal_id`'s
/// `vector = false` shape — so the validation column indices are identical on
/// both shapes and a missing entries row is corruption, never a silently shorter
/// row.
fn exact_sql(table: &DiskAnnTable, point: bool, vector: bool) -> String {
    exact_sql_for(table.names(), table.vector_bytes(), point, vector)
}

/// Shape-preserving builder for `exact_sql`, shared with the unit test that pins
/// the unconditional entries join and the restored retirement columns.
fn exact_sql_for(names: &StorageNames, vector_bytes: usize, point: bool, vector: bool) -> String {
    let payload = if vector {
        format!(",{}", blob_projection("e.vector", vector_bytes, true))
    } else {
        String::new()
    };
    // The unfiltered stream binds the whole packed generation range
    // (`gen_key_bounds`): one INTEGER PRIMARY KEY range seek with zero
    // `TEMP B-TREE FOR ORDER BY`, and a forged `state=0` row above
    // `total_count` still reaches `exact_identity`, which rejects it.
    let selection = if point {
        "n.generation_id=?1 AND n.state=0 AND c.public_rowid=?2"
    } else {
        "n.node_key BETWEEN ?1 AND ?2 AND n.state=0 ORDER BY n.node_key"
    };
    format!(
        "SELECT n.native_local_id,n.entry_id,n.public_rowid,e.created_revision,e.retired_revision,c.public_rowid{payload} FROM {} n JOIN {} c ON c.entry_id=n.entry_id LEFT JOIN {} e ON e.entry_id=n.entry_id WHERE {selection}",
        names.graph_nodes, names.current, names.entries
    )
}

/// Moves a retained reader through one reuse cycle: reset only.
///
/// Every retained query shape binds all of its parameters unconditionally before
/// it steps (`NodeExpand`/`RerankPoint`/`NodeIdentity` bind the packed `?1`;
/// `ExactUnfiltered` binds the packed `?1`/`?2` range; `ExactPoint` binds the
/// generation id and rowid), so a stale
/// value can never survive into a read. SQLite keeps bindings across `reset()`,
/// so clearing them would re-copy ten strings per read and buy nothing; the
/// write-loop carrier (`LoopStatement::begin`/`resume_writer`) keeps its own
/// `clear_bindings` because its bindings are conditional.
fn reset_reader(statement: &mut Statement<'static>) -> Result<()> {
    statement.reset()
}

/// Binds one published node by its packed `node_key`.
///
/// Format 6 addresses a node with one `INTEGER PRIMARY KEY` seek, so the point
/// shapes bind exactly one parameter. `total_count` also bounds the frozen root
/// (`root_local_id = total_count`), and the schema CHECK keeps
/// `native_local_id` inside `u32`, so the cast is the same one import used.
fn bind_node(generation: &Generation, statement: &mut Statement<'static>, id: u64) -> Result<()> {
    if generation.total_count == 0 || id > generation.total_count {
        return Err(corrupt("DiskANN query local ID exceeds generation"));
    }
    let local =
        u32::try_from(id).map_err(|_| corrupt("DiskANN query local ID exceeds generation"))?;
    statement.bind_i64(1, pack_gen_key(generation.generation_id, local)?)
}

fn optional_id(statement: &Statement<'_>, column: usize, name: &str) -> Result<Option<u64>> {
    if statement.column_is_null(column)? {
        Ok(None)
    } else {
        Ok(Some(nonnegative(statement, column, name)?))
    }
}

/// Role/identity validation shared by the single-table node shapes.
///
/// Eligibility is retire-maintained membership, never a per-read join. The entry
/// id is returned alongside the class because the lean layout scores a live
/// candidate from the canonical entries row instead of an inline payload.
fn node_identity_of(
    generation: &Generation,
    retired: &Retired,
    statement: &Statement<'_>,
    id: u64,
) -> Result<(NodeState, Option<u64>, Option<u64>)> {
    let state = nonnegative(statement, 2, "query node state")?;
    let entry = optional_id(statement, 0, "query node entry ID")?;
    let rowid = optional_id(statement, 1, "query node rowid")?;
    if Some(id) == generation.root_local_id {
        if state != 2 || entry.is_some() || rowid.is_some() {
            return Err(corrupt("DiskANN explicit frozen root role invalid"));
        }
        return Ok((NodeState::Frozen, None, None));
    }
    if state != 0
        || id >= generation.total_count
        || entry.is_none_or(|value| value == 0)
        || rowid.is_none()
    {
        return Err(corrupt("DiskANN query node role/version invalid"));
    }
    let entry = entry.ok_or_else(|| corrupt("DiskANN query node entry ID missing"))?;
    let rowid = rowid.ok_or_else(|| corrupt("DiskANN query node rowid missing"))?;
    let native =
        u32::try_from(id).map_err(|_| corrupt("DiskANN query local ID exceeds generation"))?;
    if retired.contains_native(native) {
        Ok((NodeState::Deleted, None, Some(entry)))
    } else {
        Ok((NodeState::Live, Some(rowid), Some(entry)))
    }
}

/// Vector payload guard plus decode for a node-row reader positioned on its row.
fn node_vector_of(
    table: &DiskAnnTable,
    statement: &mut Statement<'_>,
    length: usize,
    payload: usize,
    decode: &mut Vec<f32>,
    action: &mut dyn FnMut(StoredVector<'_>) -> Result<()>,
) -> Result<()> {
    check_blob(
        statement,
        length,
        payload,
        table.vector_bytes(),
        "query vector",
    )?;
    statement.with_column_blob(payload, |bytes| {
        with_decoded_vector(bytes, table.space().dim, decode, action)
    })?;
    Ok(())
}

/// Four-byte adjacency decode for a NodeExpand row.
///
/// The row also carries identity columns, so the node role is validated first: a
/// missing/dangling or role-shifted node is corruption, never EOF. Every valid
/// target is emitted unchanged and in slot order; retired bridges and the frozen
/// root are never filtered. The only transient buffers are the copied slot blob
/// (4 B per slot), the decoded u32 ids (4 B per slot) and the traversal ids (8 B
/// per slot), which stays inside the unchanged 24 B-per-slot owner term.
fn node_expand_of(
    generation: &Generation,
    retired: &Retired,
    statement: &Statement<'_>,
    id: u64,
    ids: &mut Vec<u64>,
) -> Result<()> {
    // The row also carries identity columns; validate the node role so a
    // missing/dangling or role-shifted node is corruption, never EOF.
    node_identity_of(generation, retired, statement, id)?;
    let physical = generation.build.physical_degree();
    let adjacency = checked_product(physical, 4, "query adjacency")?;
    let bytes = bounded_blob(statement, 3, 4, adjacency, false, "neighbors")?;
    let local =
        u32::try_from(id).map_err(|_| corrupt("DiskANN query local ID exceeds generation"))?;
    let root = u32::try_from(generation.total_count)
        .map_err(|_| corrupt("DiskANN generation root exceeds the local ID range"))?;
    // Four-byte `native_local_id` slots: the decoder validates the degree bound,
    // the whole-slot envelope, the frozen-root sentinel, self edges and duplicates
    // in one pass, exactly like the Format-5 pair stream.
    let neighbors = decode_u32_ids(&bytes, physical, Some(local), root)?;
    ids.clear();
    reserve(ids, neighbors.len())?;
    ids.extend(neighbors.into_iter().map(u64::from));
    Ok(())
}

/// Fallback-route classification: HEAD's `classify` asymmetry, kept exactly.
///
/// The fallback runs when the retire-maintained set could not be admitted, so it
/// decides eligibility from `current` and validates the interval columns instead
/// of set membership (D10 row 4):
/// - creation lies inside the frozen snapshot;
/// - when a retirement revision is present it must follow creation and must not
///   exceed the anchored metadata revision;
/// - a still-current entry carrying ANY retirement revision is corruption (HEAD's
///   original rule; the retire-direction tamper is query-visible here too);
/// - a non-current entry is a `Deleted` bridge WITHOUT requiring a revision: a
///   shadow-deleted `current` row is excluded, not corrupt (D10 row 3), which is
///   exactly HEAD's asymmetry.
fn fallback_retirement_state(
    created: u64,
    retired_revision: Option<u64>,
    current: bool,
    snapshot_revision: u64,
    revision: u64,
) -> Result<NodeState> {
    if created == 0 || created > snapshot_revision {
        return Err(corrupt("DiskANN graph entry lies outside frozen snapshot"));
    }
    if let Some(retired) = retired_revision {
        if retired <= created || retired > revision {
            return Err(corrupt("DiskANN query immutable interval invalid"));
        }
        if current {
            return Err(corrupt("DiskANN current graph entry is retired"));
        }
    }
    Ok(if current {
        NodeState::Live
    } else {
        NodeState::Deleted
    })
}

/// Format-5 role classification for the three-table fallback. The published
/// columns decide the rowid and role; `current` membership plus HEAD's classify
/// asymmetry decide eligibility, with the retirement interval validated on every
/// scored row.
fn fallback_identity_of(
    generation: &Generation,
    revision: u64,
    statement: &Statement<'_>,
    id: u64,
) -> Result<(NodeState, Option<u64>)> {
    let state = nonnegative(statement, 1, "query node state")?;
    let entry = optional_id(statement, 0, "query node entry ID")?;
    let rowid = optional_id(statement, 2, "query node rowid")?;
    // Lean layout: only the frozen root carries an inline vector, so the node's
    // own vector IS NULL flag must be one for a live node and zero for the root.
    let vector_null = nonnegative(statement, 7, "query vector NULL flag")?;
    if Some(id) == generation.root_local_id {
        if state != 2 || entry.is_some() || rowid.is_some() || vector_null != 0 {
            return Err(corrupt("DiskANN explicit frozen root role invalid"));
        }
        return Ok((NodeState::Frozen, None));
    }
    if state != 0
        || id >= generation.total_count
        || entry.is_none_or(|value| value == 0)
        || rowid.is_none()
        || vector_null != 1
    {
        return Err(corrupt("DiskANN query node role/version invalid"));
    }
    // The entries row stays a validation-only join, exactly as HEAD reads it.
    if optional_id(statement, 3, "query original rowid")?.is_none() {
        return Err(corrupt("DiskANN graph entry is missing"));
    }
    let created = nonnegative(statement, 4, "query creation revision")?;
    let retired_revision = optional_id(statement, 5, "query retirement revision")?;
    let current = optional_id(statement, 6, "query current entry ID")?;
    if current == Some(0) {
        return Err(corrupt("DiskANN query current entry is zero"));
    }
    match fallback_retirement_state(
        created,
        retired_revision,
        current == entry,
        generation.source_revision,
        revision,
    )? {
        NodeState::Live => Ok((NodeState::Live, rowid)),
        _ => Ok((NodeState::Deleted, None)),
    }
}

/// HEAD's `eligible_identity` interval rule, restored for the exact and
/// projection routes (T6'/D10 row 4): creation lies inside the frozen snapshot and
/// the entry carries no retirement revision, because an eligible published row can
/// never be retired while a `current` row still points at it.
fn eligible_entry_interval(created: u64, retired_is_null: bool, snapshot_revision: u64) -> bool {
    created != 0 && created <= snapshot_revision && retired_is_null
}

/// Identity validation for the indexed exact shapes, with HEAD's interval checks
/// restored. The published rowid stays the result label; it must agree with the
/// row `current` serves for this entry, exactly as HEAD compared its entries and
/// current rowids.
fn exact_identity(generation: &Generation, statement: &Statement<'_>) -> Result<(u64, u64)> {
    let id = nonnegative(statement, 0, "eligible local ID")?;
    let entry = nonnegative(statement, 1, "eligible entry ID")?;
    let rowid = nonnegative(statement, 2, "eligible original rowid")?;
    let created = nonnegative(statement, 3, "eligible creation revision")?;
    if id >= generation.total_count
        || entry == 0
        || !eligible_entry_interval(
            created,
            statement.column_is_null(4)?,
            generation.source_revision,
        )
        || rowid != nonnegative(statement, 5, "eligible current rowid")?
    {
        return Err(corrupt(
            "DiskANN eligible graph/current/entry identity invalid",
        ));
    }
    Ok((id, rowid))
}

/// One scalar single-table node read: prepare, bind, consume exactly one row,
/// and drain to DONE. Used only when the retained reader for the shape is absent.
fn scalar_node_row<T>(
    table: &DiskAnnTable,
    sql: &str,
    generation: &Generation,
    id: u64,
    missing: &'static str,
    not_unique: &'static str,
    action: impl FnOnce(&mut Statement<'static>) -> Result<T>,
) -> Result<T> {
    let mut statement = table.connection().prepare(sql)?;
    let outcome = (|| {
        bind_node(generation, &mut statement, id)?;
        if statement.step()? != Step::Row {
            return Err(corrupt(missing));
        }
        let value = action(&mut statement)?;
        if statement.step()? != Step::Done {
            return Err(corrupt(not_unique));
        }
        Ok(value)
    })();
    finish(statement, outcome)
}

fn node_identity_scalar(
    table: &DiskAnnTable,
    generation: &Generation,
    retired: &Retired,
    id: u64,
) -> Result<(NodeState, Option<u64>, Option<u64>)> {
    let sql = node_identity_sql(table);
    scalar_node_row(
        table,
        &sql,
        generation,
        id,
        "DiskANN referenced query node is missing",
        "DiskANN query node identity not unique",
        |statement| node_identity_of(generation, retired, statement, id),
    )
}

/// One retained NodeIdentity-reader execution. Charges nothing: the caller owns
/// the visit accounting.
fn node_identity_read(
    generation: &Generation,
    retired: &Retired,
    statement: &mut Statement<'static>,
    id: u64,
) -> Result<(NodeState, Option<u64>, Option<u64>)> {
    reset_reader(statement)?;
    bind_node(generation, statement, id)?;
    if statement.step()? != Step::Row {
        return Err(corrupt("DiskANN referenced query node is missing"));
    }
    let identity = node_identity_of(generation, retired, statement, id)?;
    if statement.step()? != Step::Done {
        return Err(corrupt("DiskANN query node identity not unique"));
    }
    Ok(identity)
}

/// The frozen root is the only node whose vector is still read from its node
/// row: it has no canonical entries row and no adjacency slot identity.
///
/// One `root_score_sql` execution: reset, bind the packed `node_key`, prove the
/// root's role/identity and hand its node-row vector to `action`. It charges
/// nothing (the caller owns the scored-candidate visit) and drains to `DONE`, so
/// a reused `QSLOT_ROOT_SCORE` statement always goes back resettable.
fn root_score_read(
    table: &DiskAnnTable,
    generation: &Generation,
    retired: &Retired,
    statement: &mut Statement<'static>,
    id: u64,
    decode: &mut Vec<f32>,
    action: &mut dyn FnMut(StoredVector<'_>) -> Result<()>,
) -> Result<()> {
    reset_reader(statement)?;
    bind_node(generation, statement, id)?;
    if statement.step()? != Step::Row {
        return Err(corrupt("DiskANN referenced root node is missing"));
    }
    node_identity_of(generation, retired, statement, id)?;
    node_vector_of(table, statement, 3, 4, decode, action)?;
    if statement.step()? != Step::Done {
        return Err(corrupt("DiskANN root node not unique"));
    }
    Ok(())
}

/// Fast-route scored-row classification: interval bounds first, then exact
/// agreement between `entries.retired_revision` and the retire-maintained set.
///
/// D10 row 4 / C1(ii), both directions: a retirement revision present while the
/// entry is not in the retire-maintained set is corruption (one rule subsuming
/// both the `<= source_revision` and the `> source_revision` bookkeeping-bypassing
/// shadow edits), and a set member whose revision is NULL is corruption (the
/// symmetric un-retire rule). A set member carrying a validated revision is a
/// `Deleted` navigation bridge: `neighbors()` still returns it, but a search can
/// never return it. Intervals are validated before membership, so a malformed
/// interval on a set member is corruption too.
fn fast_retirement_state(
    created: u64,
    retired_revision: Option<u64>,
    in_retired_set: bool,
    snapshot_revision: u64,
    revision: u64,
) -> Result<NodeState> {
    if created == 0 || created > snapshot_revision {
        return Err(corrupt("DiskANN graph entry lies outside frozen snapshot"));
    }
    if retired_revision.is_some_and(|value| value <= created || value > revision) {
        return Err(corrupt("DiskANN query immutable interval invalid"));
    }
    match (retired_revision, in_retired_set) {
        (Some(_), true) => Ok(NodeState::Deleted),
        (None, false) => Ok(NodeState::Live),
        _ => Err(corrupt("DiskANN query retirement bookkeeping disagreement")),
    }
}

/// Validates one positioned RerankPoint row and delivers its class, public
/// rowid, frozen entries identity and canonical FP32 vector to `action`.
///
/// One node-key seek supplies the published identity, one entries primary-key
/// seek supplies the interval columns and the canonical vector, and one
/// `current` primary-key seek supplies the entry that serves this public rowid.
/// `require_current` is true only inside the quantized post-traversal exact
/// rerank, whose contract validates every top-R runner-up before truncation to
/// `k`; `quantization=none` keeps Format-5 projection-time semantics and ignores
/// that column while scoring.
#[allow(clippy::too_many_arguments)]
fn rerank_point_of(
    table: &DiskAnnTable,
    generation: &Generation,
    retired: &Retired,
    revision: u64,
    statement: &mut Statement<'_>,
    id: u64,
    columns: PointColumns,
    require_current: bool,
    decode: &mut Vec<f32>,
    action: &mut dyn FnMut(NodeState, u64, u64, StoredVector<'_>) -> Result<()>,
) -> Result<()> {
    let raw_state = nonnegative(statement, 2, "query node state")?;
    let entry = optional_id(statement, 0, "query node entry ID")?;
    let rowid = optional_id(statement, 1, "query node rowid")?;
    // The frozen root has no canonical entries row, so it never takes this shape.
    if Some(id) == generation.root_local_id
        || raw_state != 0
        || id >= generation.total_count
        || entry.is_none_or(|value| value == 0)
        || rowid.is_none()
    {
        return Err(corrupt("DiskANN query node role/version invalid"));
    }
    let entry = entry.ok_or_else(|| corrupt("DiskANN query node entry ID missing"))?;
    let rowid = rowid.ok_or_else(|| corrupt("DiskANN query node rowid missing"))?;
    // The entries row is a validation-only join for identity: it must serve the
    // same entry and the same public rowid the published node froze.
    if optional_id(statement, 3, "query entry ID")? != Some(entry)
        || optional_id(statement, 4, "query original rowid")? != Some(rowid)
    {
        return Err(corrupt("DiskANN query entry identity/rowid mismatch"));
    }
    let created = nonnegative(statement, 5, "query creation revision")?;
    let retired_revision = optional_id(statement, 6, "query retirement revision")?;
    let native =
        u32::try_from(id).map_err(|_| corrupt("DiskANN query local ID exceeds generation"))?;
    // Intervals first, then exact agreement with the retire-maintained set, so a
    // retired navigation bridge stays readable but is never returned.
    let state = fast_retirement_state(
        created,
        retired_revision,
        retired.contains_native(native),
        generation.source_revision,
        revision,
    )?;
    if require_current {
        // Only the three-table RerankPoint shape carries the current entry id;
        // requiring it on the two-table NodeScore shape is a contract violation.
        let Some(current) = columns.current else {
            return Err(corrupt(
                "DiskANN quantized rerank requires the current mapping column",
            ));
        };
        if optional_id(statement, current, "query current entry ID")? != Some(entry) {
            return Err(corrupt(
                "DiskANN current/graph entry disagreement on a reranked candidate",
            ));
        }
    }
    check_blob(
        statement,
        columns.length,
        columns.payload,
        table.vector_bytes(),
        "query vector",
    )?;
    let dimension = table.space().dim;
    statement.with_column_blob(columns.payload, |bytes| {
        with_decoded_vector(bytes, dimension, decode, &mut |vector| {
            action(state, rowid, entry, vector)
        })
    })?;
    Ok(())
}

/// One scalar RerankPoint read. Used only when the retained reader is absent.
#[allow(clippy::too_many_arguments)]
fn rerank_point_scalar(
    table: &DiskAnnTable,
    generation: &Generation,
    retired: &Retired,
    revision: u64,
    id: u64,
    columns: PointColumns,
    require_current: bool,
    decode: &mut Vec<f32>,
    action: &mut dyn FnMut(NodeState, u64, u64, StoredVector<'_>) -> Result<()>,
) -> Result<()> {
    let sql = point_sql(table, generation.build.quantization);
    scalar_node_row(
        table,
        &sql,
        generation,
        id,
        "DiskANN referenced query node/entry is missing",
        "DiskANN query node identity not unique",
        move |statement| {
            rerank_point_of(
                table,
                generation,
                retired,
                revision,
                statement,
                id,
                columns,
                require_current,
                decode,
                action,
            )
        },
    )
}

/// One retained RerankPoint-reader execution. Charges nothing: the caller owns
/// the visit accounting.
#[allow(clippy::too_many_arguments)]
fn rerank_point_read(
    table: &DiskAnnTable,
    generation: &Generation,
    retired: &Retired,
    revision: u64,
    statement: &mut Statement<'static>,
    id: u64,
    columns: PointColumns,
    require_current: bool,
    decode: &mut Vec<f32>,
    action: &mut dyn FnMut(NodeState, u64, u64, StoredVector<'_>) -> Result<()>,
) -> Result<()> {
    reset_reader(statement)?;
    bind_node(generation, statement, id)?;
    if statement.step()? != Step::Row {
        return Err(corrupt("DiskANN referenced query node/entry is missing"));
    }
    rerank_point_of(
        table,
        generation,
        retired,
        revision,
        statement,
        id,
        columns,
        require_current,
        decode,
        action,
    )?;
    if statement.step()? != Step::Done {
        return Err(corrupt("DiskANN query node identity not unique"));
    }
    Ok(())
}

fn node_expand_scalar(
    table: &DiskAnnTable,
    generation: &Generation,
    retired: &Retired,
    id: u64,
    ids: &mut Vec<u64>,
) -> Result<()> {
    let Some(sql) = node_expand_sql(table, generation.build.physical_degree()) else {
        return Err(too_big("DiskANN query adjacency size overflow"));
    };
    scalar_node_row(
        table,
        &sql,
        generation,
        id,
        "DiskANN referenced graph node is missing",
        "DiskANN graph node is not unique",
        |statement| node_expand_of(generation, retired, statement, id, ids),
    )
}

/// One retained NodeExpand-reader execution. Charges nothing: neighbors() owns
/// the single expansion visit.
fn node_expand_read(
    generation: &Generation,
    retired: &Retired,
    statement: &mut Statement<'static>,
    id: u64,
    ids: &mut Vec<u64>,
) -> Result<()> {
    reset_reader(statement)?;
    bind_node(generation, statement, id)?;
    if statement.step()? != Step::Row {
        return Err(corrupt("DiskANN referenced graph node is missing"));
    }
    node_expand_of(generation, retired, statement, id, ids)?;
    if statement.step()? != Step::Done {
        return Err(corrupt("DiskANN graph node is not unique"));
    }
    Ok(())
}

fn fallback_identity_scalar(
    table: &DiskAnnTable,
    generation: &Generation,
    revision: u64,
    id: u64,
) -> Result<(NodeState, Option<u64>)> {
    let sql = fallback_sql(table, false);
    scalar_node_row(
        table,
        &sql,
        generation,
        id,
        "DiskANN referenced query node/entry missing",
        "DiskANN query node identity not unique",
        |statement| fallback_identity_of(generation, revision, statement, id),
    )
}

fn fallback_vector_scalar(
    table: &DiskAnnTable,
    generation: &Generation,
    revision: u64,
    id: u64,
    decode: &mut Vec<f32>,
    action: &mut dyn FnMut(StoredVector<'_>) -> Result<()>,
) -> Result<()> {
    let sql = fallback_sql(table, true);
    scalar_node_row(
        table,
        &sql,
        generation,
        id,
        "DiskANN referenced vector node/entry missing",
        "DiskANN query vector node not unique",
        move |statement| {
            fallback_identity_of(generation, revision, statement, id)?;
            node_vector_of(table, statement, 8, 9, decode, action)
        },
    )
}

/// Proves one projected BLOB column carries exactly the expected byte count.
///
/// The projection exposes the typeof/length guard in its first column and the
/// payload in its second, so both the exact length and the BLOB storage type are
/// checked before any bytes are lent or copied. The sqlite3_column_bytes typed
/// accessor is the last word, so a length that changed mid-row still fails closed.
fn check_blob(
    statement: &Statement<'_>,
    length: usize,
    payload: usize,
    expected: usize,
    name: &str,
) -> Result<()> {
    if nonnegative(statement, length, name)? != expected as u64
        || statement.column_type(payload)? != ffi::SQLITE_BLOB as i32
    {
        return Err(corrupt(format!(
            "DiskANN {name} has an invalid byte length/type"
        )));
    }
    Ok(())
}
fn score(metric: DistanceType, query: &[f32], vector: &[f32]) -> Result<f32> {
    // Dimension/finite proof precedes these unchecked native SIMD operations.
    let distance = match metric {
        DistanceType::L2 => ops::l2_sq_f32(query, vector),
        DistanceType::Cosine => ops::ip_dist_f32(query, vector),
        DistanceType::InnerProduct => {
            return Err(IndexError::new("DiskANN does not support inner product"))
        }
    };
    if distance.is_finite() {
        Ok(distance)
    } else {
        Err(corrupt("DiskANN non-finite query distance"))
    }
}
fn insert_best(results: &mut Vec<SearchResult>, result: SearchResult, k: usize) {
    let position = results
        .binary_search_by(|other| {
            other
                .distance
                .total_cmp(&result.distance)
                .then(other.rowid.cmp(&result.rowid))
        })
        .unwrap_or_else(|p| p);
    if position < k {
        if results.len() == k {
            results.pop();
        }
        results.insert(position, result);
    }
}

/// Delivers one combined-reader vector to a batch action slot with exactly the
/// rowid semantics of diskann_core's default loop: the resolved identity rowid is
/// passed only in need_rowid mode and None is passed in vector-only mode.
fn deliver_batch_vector(
    action: &mut VectorBatchAction<'_>,
    index: usize,
    id: u64,
    need_rowid: bool,
    identity_rowid: Option<u64>,
    vector: StoredVector<'_>,
) -> Result<()> {
    let rowid = if need_rowid { identity_rowid } else { None };
    action(index, id, rowid, vector)
}

/// One successful graph route: the sorted results and their lazy projection.
type QueryOutcome = (Vec<SearchResult>, QueryProjection);

/// The published generation's retired-entry identities, resolved once at
/// operation start inside the metadata anchor's snapshot.
#[derive(Debug)]
enum Retired {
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
    fn contains_native(&self, native: u32) -> bool {
        match self {
            Self::Empty => false,
            Self::Admitted { bitmap, .. } => bitmap.contains_native(native),
            Self::Unavailable => false,
        }
    }
    fn retained_bytes(&self) -> usize {
        match self {
            Self::Admitted { bitmap, .. } => bitmap.retained_bytes(),
            _ => 0,
        }
    }
    fn is_from_cache(&self) -> bool {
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
    fn take_bitmap(&mut self) -> Option<RetiredBitmap> {
        match std::mem::replace(self, Self::Empty) {
            Self::Admitted { bitmap, .. } => Some(bitmap),
            other => {
                *self = other;
                None
            }
        }
    }
    fn is_unavailable(&self) -> bool {
        matches!(self, Self::Unavailable)
    }
}

struct PublishedGraph<'a, 'f> {
    table: &'a DiskAnnTable,
    generation: Generation,
    /// Anchored metadata revision of this operation. A scored row's retirement
    /// revision must never exceed it (D4/D10 row 4 interval bound).
    revision: u64,
    budget: Budget,
    readers: Readers,
    decode: Vec<f32>,
    retired: Retired,
    /// Bytes charged to the retired bitmap for the copied core allowance. It is
    /// separate from `readers.pinned_total` so the bitmap is subtracted exactly
    /// once on both `NavRoute::Cached` and `NavRoute::Local`.
    retired_reserved: usize,
    /// True when the retired set could not be admitted: every traversal read
    /// uses the three-table scalar path so eligibility never weakens.
    fallback: bool,
    /// Resolved-rowid carry; None when the D6 allowance could not cover it.
    carry: Option<CarryRing>,
    /// Active quantized traversal: the code-slab scorer plus the bounded top-R
    /// collector. None on every exact FP32 route (quantization=none, a declined
    /// quantizer slice, or the three-table fallback).
    quant: Option<QuantTraversal<'a>>,
    /// This operation's navigation-cache entry, if any (D1). It is owned here
    /// while the traversal runs so both the cached slab scoring and the cached
    /// adjacency lookups can reach it through disjoint field borrows, and it
    /// leaves through take() so only a verified operation commits it back.
    nav_cache: Option<NavCache>,
    /// Byte ceiling this entry was shrunk to; every lazy admission honours it.
    nav_cap: usize,
    /// Total navigation-cache ceiling the operation may commit (including a
    /// retirement bitmap that is currently leased into `retired`).
    nav_commit_cap: usize,
    /// Whether the cached RowidMap hit was already noted for this operation.
    rowid_map_hit_noted: bool,
    /// The SQL filter set the quantized traversal serves. With a set, both the
    /// scored batch and `rowid()` resolve the real public rowid so core's
    /// `filter.contains` decision stays exact; without one, liveness is decided in
    /// RAM from the retire-maintained set and the native local id is a sufficient
    /// acceptance hint.
    filter: Option<&'f RowidSet>,
    /// `(public_rowid, entry_id)` of every accepted quantized rerank row, so the
    /// accepted-row projection can prove the projected entry id is the scored one.
    scored_entries: Vec<(u64, u64)>,
    /// Real (release-active) post-processing boundary. Only decision reads taken
    /// while this is set populate the carry.
    in_post_process: bool,
    /// Whether this operation may reuse and commit retained query statements
    /// (D5 `force_query_readers_off` clears it for exactly one operation).
    retain: bool,
    /// The `PRAGMA schema_version` this operation read while probing the
    /// navigation cache; the lazy projection's fast-path mid-cursor mutation
    /// guard uses it to skip the ten-table stamp.
    schema_version: Option<i64>,
    /// Tier-B statement bytes reserved away from the copied core allowance when
    /// `open_navigation()` fell through to `NavRoute::Local`, where the
    /// navigation cache does not exist and the core would otherwise receive them.
    reserved_tier_b: usize,
    /// Cold lazy route readers this operation prepared but may not admit until
    /// `commit_query_statements` runs (D3.3 Priority 5): `QSLOT_NODE_EXPAND`,
    /// `QSLOT_EXACT_UNFILTERED`, `QSLOT_EXACT_POINT` and
    /// `QSLOT_CURRENT_VERIFY` as Tier-A, and `QSLOT_ROOT_SCORE` as Tier-B. The
    /// exact route's `QSLOT_ROOT_NODE` is the one Tier-B reader staged through
    /// `PendingSetupStmts` instead, because it is bounded by the exact envelope
    /// before it steps and charged at commit after the anchor and the stamp.
    /// Staging keeps `admitted_cap` closed for the whole traversal, so a
    /// mid-traversal lazy reader can never displace a retained route reader.
    staged: Vec<StagedReader>,
    #[cfg(debug_assertions)]
    phase: Phase,
}

impl<'a, 'f> PublishedGraph<'a, 'f> {
    /// Copied core allowance: readers and the retired bitmap are disjoint from
    /// `REPREPARE_HEADROOM`, and both are charged exactly once on every route.
    fn graph_core_bytes(&self) -> usize {
        self.budget.core_bytes(
            self.readers
                .admitted_total()
                .saturating_add(self.retired_reserved),
        )
    }

    /// Notes the cached-RowidMap hit once per operation.
    fn note_rowid_map_hit(&mut self) {
        if !self.rowid_map_hit_noted {
            self.rowid_map_hit_noted = true;
            note(Verb::RowidMapHit);
        }
    }

    /// O(1) filter hint from the resident RowidMap, excluding retired bridges.
    fn rowid_map_hint(&mut self, id: u64, set: &RowidSet) -> Option<u64> {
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
    fn clear_rowid_map_pin(&mut self) {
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
    fn admit_readers(&mut self, plan: &ReaderPlan, cursor: &mut ReaderAllowance) {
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
    fn admit_carry(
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
    fn prepare_reader(&self, shape: ReaderShape, sql: &str) -> Result<Statement<'static>> {
        prepare_reader_sql(self.table, shape, sql)
    }
    /// Releases the gauge credit of every pooled reader this operation finalized.
    ///
    /// A statement taken out of `QueryStatements` stays counted until it is put
    /// back or discarded; demotion, an unmeasurable reprepare and a failed
    /// operation finalize it here, so the pool is charged exactly once.
    fn flush_obsolete(&mut self) {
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
    fn finish_reader<T>(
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
    fn finish_readers<T>(&mut self, result: Result<T>) -> Result<T> {
        let cleanup = self.readers.finish_all();
        self.flush_obsolete();
        match result {
            Err(error) => Err(error),
            Ok(value) => cleanup.map(|()| value),
        }
    }
    /// Switches the instrumentation phase to traversal on the first expansion.
    fn enter_traversal(&mut self) {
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
    fn note_rowid_phase(&self) {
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
    fn identity_roles(&mut self, id: u64) -> Result<(NodeState, Option<u64>, Option<u64>)> {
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
    fn identity(&mut self, id: u64) -> Result<(NodeState, Option<u64>)> {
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
    fn score_vector(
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
    fn scalar_batch_slot(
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
    fn batch_slot(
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

    fn exact(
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
                for &rowid in *ids {
                    self.exact_scan(query, k, Some(rowid), &mut results)?;
                }
            }
            SearchFilter::None => self.exact_scan(query, k, None, &mut results)?,
        }
        Ok(results)
    }
    /// Exact stream scan: the unfiltered reader for a full stream, the point
    /// reader for one rowid probe (including IN loops and misses).
    fn exact_scan(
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
    fn node_expand_into(&mut self, id: u64, ids: &mut Vec<u64>) -> Result<()> {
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
    fn verify_current_rows(&mut self, results: &[SearchResult]) -> Result<()> {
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
    fn release_code_store(&mut self) -> Result<()> {
        match self.quant.as_mut() {
            Some(quant) => quant.store.close(),
            None => Ok(()),
        }
    }
    /// Runs Format 6's exact FP32 traversal plus its shortfall fallback.
    ///
    /// Used by every route that serves exact vectors instead of code slabs: the
    /// three-table fallback, quantization=none, a valid kind-0 header, a declined
    /// quantizer slice, and a warm entry that caches adjacency only.
    fn search_exact(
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
    /// Format 6's operation-local navigation for one graph route (D5/D6.1).
    ///
    /// Builds the per-operation quantizer slice and traverses it, or traverses
    /// exact FP32 vectors when the slice is not admitted. An already validated
    /// header is handed in by a declined cold navigation cache, so the header and
    /// trailing-slab reads happen at most once per operation.
    #[allow(clippy::too_many_arguments)]
    fn search_operation_local(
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
    fn open_navigation(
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
            // this operation, which still succeeds through Format 6.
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
            // Format 6 never reads a code slab for it either. The validated header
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
    fn score_batch_cached(&mut self, ids: &[u64], root_id: u64) -> Result<()> {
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
    fn cold_unquantized_cache(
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
    fn setup_quantizer(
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
    fn setup_quantizer_with_header(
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
    fn rerank(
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
        for (_, local) in candidates {
            self.budget.visit()?;
            note(Verb::Rerank);
            let mut row = None;
            let mut deliver =
                |state: NodeState, rowid: u64, entry: u64, vector: StoredVector<'_>| {
                    if state != NodeState::Live {
                        return Ok(());
                    }
                    // Authoritative D10 membership check: a tampered or stale
                    // navigation hint can never return a rowid outside the
                    // caller's filter even if it reached top-R.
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
            let id = u64::from(local);
            match self.readers.take(ReaderShape::RerankPoint) {
                Some(mut statement) => {
                    note_reader_execution();
                    // A quantized rerank always validates the current mapping
                    // (three-table RerankPoint) on every top-R candidate before
                    // truncation to k.
                    let outcome = rerank_point_read(
                        self.table,
                        &self.generation,
                        &self.retired,
                        self.revision,
                        &mut statement,
                        id,
                        columns,
                        true,
                        &mut self.decode,
                        &mut deliver,
                    );
                    self.finish_reader(ReaderShape::RerankPoint, statement, outcome)?;
                }
                None => rerank_point_scalar(
                    self.table,
                    &self.generation,
                    &self.retired,
                    self.revision,
                    id,
                    columns,
                    true,
                    &mut self.decode,
                    &mut deliver,
                )?,
            }
            if let Some(row) = row {
                reranked.push(row);
            }
        }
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
    /// The entry id the quantized rerank scored for one returned public rowid.
    fn scored_entry(&self, rowid: u64) -> Option<u64> {
        self.scored_entries
            .iter()
            .find(|(scored, _)| *scored == rowid)
            .map(|(_, entry)| *entry)
    }
}

// --- Format-6 quantized navigation (D10 §2/§3) ------------------------------

/// Where the admitted navigation codes live for one operation.
///
/// Every variant is strictly operation-scoped and is released (handle closed,
/// statement finalized, buffers dropped) before the exact rerank reads a single
/// canonical row.
enum CodeSource {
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
enum LazyMissSource {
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
fn code_slab_key(generation: u64, first_code_slab: u32, slab: u32) -> Result<i64> {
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
/// Both validate the same three invariants Format 6's streaming readers validate
/// (reopen diagnosis, exact stored length, blob type), and both are closed in
/// release_code_store before any rerank read and on every error path.
struct LazyMissReader {
    source: LazyMissSource,
    /// The slab bytes most recently read; at most one slab is ever resident.
    ///
    /// The buffer is never shrunk and never re-zeroed while it already covers the
    /// next slab, so a stream of misses reuses one allocation instead of
    /// rewriting the whole slab body before every read.
    scratch: Vec<u8>,
    /// The slab key the incremental-BLOB handle is already bound to.
    ///
    /// `open` binds the handle to its key, so the first read of that slab must not
    /// reopen a handle that is already positioned correctly: it would be a
    /// redundant host call per cold traversal. The first read consumes this, and
    /// every later miss reopens as before.
    opened_key: Option<i64>,
    force_blob_open_fail: bool,
}

impl LazyMissReader {
    fn new(force_blob_open_fail: bool) -> Self {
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
    fn read<'s>(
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
    fn read_into(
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
    fn open(&mut self, table: &DiskAnnTable, key: i64) -> Result<()> {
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
    fn read_blob(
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
    fn read_sql(source: &mut LazyMissSource, key: i64, dst: &mut [u8]) -> Result<()> {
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
    fn close(&mut self) -> Result<()> {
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
struct QuantTraversal<'a> {
    scorer: QuantScorer,
    store: CodeStore<'a>,
    /// The frozen root scored through the same quantizer, so exact and quantized
    /// units can never mix at a start point or on an edge back to the root.
    root_distance: f32,
    /// Bounded deterministic top-R collector, keyed by (distance, local id).
    top_r: Vec<(f32, u32)>,
    r_cap: usize,
    /// Per-caller-slot distances of the batch currently being scored.
    distances: Vec<f32>,
    /// Reused batch scratch: caller slots sorted by slab, and each slot's slab.
    order: Vec<usize>,
    slab_of: Vec<u32>,
}

impl QuantTraversal<'_> {
    /// Scores one caller batch from the admitted slab codes (D10 §3).
    ///
    /// Streaming reads are grouped by slab so neighbours in the same slab share
    /// one reopen/read, and the results land in the caller's exact slot order, so
    /// InMemory, MemoizedBlob, BlobStreaming and SqlStreaming produce identical
    /// distances and an identical top-R candidate set.
    fn score_batch(&mut self, ids: &[u64], root_id: u64) -> Result<()> {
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
struct SlabMemo {
    loaded: Vec<bool>,
}

impl SlabMemo {
    /// The empty state used by every non-memoized code source.
    fn empty() -> Self {
        Self { loaded: Vec::new() }
    }

    /// Builds one entry per code slab with a fallible allocation.
    fn new(slabs: usize) -> Result<Self> {
        let mut loaded = Vec::new();
        reserve(&mut loaded, slabs)?;
        loaded.resize(slabs, false);
        Ok(Self { loaded })
    }

    /// Whether the slab at this index must still be read from storage.
    fn needs_read(&self, index: usize) -> Result<bool> {
        match self.loaded.get(index) {
            Some(&flag) => Ok(!flag),
            None => Err(corrupt("DiskANN quantized code slab index is out of range")),
        }
    }

    /// Marks one slab loaded after its exact-length read succeeded.
    fn mark_loaded(&mut self, index: usize) -> Result<()> {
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
struct CodeStore<'a> {
    /// Host table the streaming diagnosis statement is prepared on.
    table: &'a DiskAnnTable,
    source: CodeSource,
    layout: CodeSlabs,
    generation: u64,
    /// Slab id of this generation's first code slab (param_chunks + 1).
    first_code_slab: u32,
    /// Whole-generation packed codes (InMemory) or the current slab's bytes.
    codes: Vec<u8>,
    /// Per-slab loaded state for MemoizedBlob; empty on every other path.
    memo: SlabMemo,
    /// Slab the uncached streaming readers are currently positioned on.
    current: Option<u32>,
    /// Admitted retained bytes for this store.
    retained: usize,
}

impl CodeStore<'_> {
    /// Closes the streaming reader and drops every resident code byte.
    fn close(&mut self) -> Result<()> {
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
    fn is_cached(&self) -> bool {
        matches!(self.source, CodeSource::CachedLazy(_))
    }

    /// Reads one missed slab through the lazy reader (cached-lazy path only).
    fn lazy_read(&mut self, slab: u32, stored: usize) -> Result<&[u8]> {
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
    fn read_into(&mut self, slab: u32, dst: &mut [u8]) -> Result<()> {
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
    fn read_slab(&mut self, slab: u32) -> Result<&[u8]> {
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
fn read_memoized_slab(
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
fn reopen_failure(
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
fn slab_is_present(table: &DiskAnnTable, key: i64, expected: usize) -> Result<bool> {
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
fn build_metric(distance: DistanceType) -> Result<BuildMetric> {
    match distance {
        DistanceType::L2 => Ok(BuildMetric::L2Squared),
        DistanceType::Cosine => Ok(BuildMetric::CosineNormalized),
        DistanceType::InnerProduct => Err(corrupt("DiskANN does not support inner product")),
    }
}

/// Maps one stored-code inconsistency onto the SQL corruption status.
fn quant_corrupt(error: QuantCorrupt) -> IndexError {
    corrupt(error.message())
}

/// The right-sized top-R capacity for one quantizer (D10 §3).
///
/// SQ8 keeps (2*k).max(20) candidates, SQ4 (3*k).max(24) and PQ (4*k).max(l),
/// always capped at the eligible population. This is what cuts RerankPoint SQL
/// executions at L=100 from 100 down to 20 (SQ8) or 30 (SQ4) while preserving the
/// full recall of the exact FP32 rerank.
fn rerank_capacity(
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
fn live_hint(generation: &Generation, retired: &Retired, id: u64) -> Option<u64> {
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
fn insert_top_r(top_r: &mut Vec<(f32, u32)>, r_cap: usize, distance: f32, local: u32) {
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
fn read_code_header(table: &DiskAnnTable, generation: &Generation) -> Result<CodeHeader> {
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
fn check_trailing_slabs(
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
fn read_param_bytes(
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
fn load_bulk_codes<'a>(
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
fn open_memoized_codes<'a>(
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
fn open_streaming_codes<'a>(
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
fn open_cached_lazy_codes<'a>(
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
fn blob_slab_read(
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
fn sql_slab_read(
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

/// Reads the frozen root's inline payload exactly as Format 6 does.
///
/// Exactly one setup read, issued only on the routes that need it: the empty
/// route (root validation), the exact route through `read_root_node` and every
/// cold or degraded graph route (quantizer setup). A warm navigation-cache hit
/// never reads the root at all, which is what removes one point seek from every
/// warm query (D6.1).
fn read_root(table: &DiskAnnTable, generation: &Generation) -> Result<Option<Vec<u8>>> {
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
fn read_root_node(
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
struct ExactEnvelope {
    /// The exact route's reader allowance: `reader_allowance(head, None)`, i.e.
    /// `head - REPREPARE_HEADROOM` capped at `MAX_READER_BYTES`. It is the whole
    /// statement budget the route reserved at its two-tier split.
    allowance: usize,
    /// `pool.aggregate() + pool.leased_anchor_bytes() +
    /// readers.retained_total + guard.held_bytes()`: every statement byte
    /// already live, **including** the resident root slot.
    live_stmt_bytes: usize,
    /// The resident `QSLOT_ROOT_NODE` footprint counted inside
    /// `live_stmt_bytes`; zero when no root statement is retained.
    resident_bytes: usize,
}

impl ExactEnvelope {
    /// Peak-safe room for one freshly prepared statement.
    ///
    /// The reserve stays free: `REPREPARE_HEADROOM` is what a later transparent
    /// reprepare may grow into, not room a new prepare may occupy. Adding it back
    /// here (`head - live - nav_cap`) would spend it and let the peak reach
    /// `owner + nav + live + new + headroom > cache_bytes`.
    fn cold_room(&self) -> usize {
        self.allowance.saturating_sub(self.live_stmt_bytes)
    }

    /// Room for the resident root statement, whose own bytes are already counted.
    ///
    /// The refreshed footprint of a re-prepared resident is compared against
    /// this, never against a remainder the resident itself was subtracted from.
    fn reuse_room(&self) -> usize {
        self.allowance
            .saturating_sub(self.live_stmt_bytes.saturating_sub(self.resident_bytes))
    }
}

/// Runs the frozen-root node projection and charges the one setup read.
fn root_node_payload(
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
fn txn_is_clean(txn: c_int) -> bool {
    txn == ffi::SQLITE_TXN_NONE as c_int || txn == ffi::SQLITE_TXN_READ as c_int
}

/// Whether this operation may probe the navigation cache at all (D2.2/D5).
///
/// Every clause must hold before either cache-key pragma is prepared: a real
/// post-reader surplus above the core floor, the Debug hook not armed, the table
/// granting its lease, and a connection that is not inside an uncommitted write
/// transaction. When any clause fails the operation runs Format 6 unchanged and
/// executes zero pragma prepares, so the tight-budget admission boundaries (for
/// example PARTIAL_ADMISSION_TABLE) keep their exact attempt counts.
fn nav_cache_allowed(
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
fn navigation_key(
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
fn warm_retired_probe(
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
fn is_auth_error(error: &IndexError) -> bool {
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
fn rowid_map_pin_needed(cache: &NavCache, filtered: bool) -> bool {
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
fn ensure_rowid_map(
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
fn evict_nav_cache(cache: Option<NavCache>) {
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
fn nav_cache_matches(cache: &NavCache, key: &CacheKey, unquantized_table: bool) -> bool {
    cache.key() == key && !(unquantized_table && cache.is_quantized())
}

/// Maps one cache-key pragma outcome: only a primary SQLITE_AUTH degrades.
///
/// A host authorizer that denies the pragma turns cross-query caching off for
/// this operation instead of failing a query Format 6 would have served. Every
/// other status (SQLITE_INTERRUPT, SQLITE_NOMEM, SQLITE_IOERR, SQLITE_CORRUPT,
/// ...) propagates verbatim.
fn pragma_value(outcome: Result<i64>) -> Result<Option<i64>> {
    match outcome {
        Ok(value) => Ok(Some(value)),
        Err(error) if error.code & 0xff == ffi::SQLITE_AUTH as i32 => Ok(None),
        Err(error) => Err(error),
    }
}

/// Retained bytes of one quantizer's per-query lookup table plus its 64-byte
/// slack, matching the scalar and PQ setup peaks.
fn quant_lut_bytes(header: &CodeHeader) -> Result<usize> {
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
fn top_r_bytes(r_cap: usize) -> Result<usize> {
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
fn nav_cache_capacity(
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
fn warm_entry(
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
fn finish_nav_cache(lease: Option<NavCacheLease<'_>>, cache: Option<NavCache>, verified: bool) {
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
fn nav_commit_ceiling(surplus: usize, retired_reserved: usize) -> usize {
    surplus.saturating_add(retired_reserved)
}

/// Cache ceiling an exact route may keep while its whole reader allowance is
/// still unspent.
///
/// The exact route prepares its readers after this pre-shrink, so the cache and
/// the entire allowance plus the reprepare headroom must fit `head` at every
/// instant - including during `admit_readers`, before the final, tighter cap is
/// computed from the readers that were actually admitted.
fn exact_pre_reader_cap(head: usize, allowance: usize) -> usize {
    head.saturating_sub(allowance)
        .saturating_sub(REPREPARE_HEADROOM)
}

/// Final exact-route cache ceiling once readers and stale pool slots are known.
fn exact_nav_cache_cap(head: usize, allowance: usize, live_stmt_bytes: usize) -> usize {
    head.saturating_sub(allowance.max(live_stmt_bytes))
        .saturating_sub(REPREPARE_HEADROOM)
}

/// Shrinks a taken entry to `cap`, dropping it when even its base does not fit.
fn keep_nav_cache_inside(taken: &mut Option<NavCache>, cap: usize) {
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
enum NavRoute<'a> {
    /// A warm or cold-admitted entry. The traversal is None when the entry caches
    /// adjacency only, and the operation then keeps the exact FP32 traversal. The
    /// second value is the core byte allowance GraphConfig must receive.
    Cached(Option<QuantTraversal<'a>>, usize),
    /// Format 6's operation-local path. A Some header is already validated, so
    /// the setup path never repeats the header and trailing-slab reads, and the
    /// root payload was already read on this route.
    Local(Option<CodeHeader>, Option<Vec<u8>>),
}

/// The canonical identity a navigation-cache key is built from (D2).
struct NavIdentity {
    instance_id: [u8; 16],
    total_changes: i64,
    shadow_stamp: ShadowStamp,
}

// --- operation-start eligibility, fallback, and mutation detector ----------

/// One indexed count of this generation's retired entries. Equality against
/// total_count - eligible_count is the D3 invariant over existing columns.
fn retired_count(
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
fn load_retired_bitmap(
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
fn shadow_stamp_sql(names: &StorageNames) -> Result<String> {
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
fn read_shadow_stamp(statement: &mut Statement<'_>) -> Result<ShadowStamp> {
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
fn capture_stamp(statement: &mut Statement<'static>) -> Result<ShadowStamp> {
    statement.reset()?;
    read_shadow_stamp(statement)
}

/// Whether either detector stamp moved between capture and verification.
///
fn detector_moved(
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
enum StampedStatement {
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
struct MutationGuard {
    changes: i64,
    stamp: ShadowStamp,
    statement: Option<Statement<'static>>,
    /// True when the statement came from `QSLOT_SHADOW_STAMP`.
    retained: bool,
    bytes: Option<usize>,
    reprepares: i32,
}
impl MutationGuard {
    /// Bytes this guard keeps out of the pool for the whole operation.
    ///
    /// The statement is checked out from capture to verify, so the pre-
    /// `open_navigation` disjoint split must reserve its bytes explicitly.
    fn held_bytes(&self) -> usize {
        self.bytes.unwrap_or(0)
    }
    fn capture(table: &DiskAnnTable, retain: bool) -> Result<Self> {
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
    fn changes(&self) -> i64 {
        self.changes
    }
    /// The ten-table shadow stamp captured with that counter.
    fn stamp(&self) -> ShadowStamp {
        self.stamp
    }
    fn verify(mut self, table: &DiskAnnTable) -> Result<StampedStatement> {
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
    fn abort(mut self, table: &DiskAnnTable) {
        if let Some(statement) = self.statement.take() {
            discard_stamp(table, statement, self.retained, self.bytes, self.reprepares);
        }
    }
}

/// Finalizes one stamp statement, releasing a retained slot's gauge exactly once.
fn discard_stamp(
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
                let mut adj: Vec<u32> = Vec::new();
                // A cache-side allocation failure must never fail an expansion
                // that Format 6 already answered.
                if adj.try_reserve_exact(ids.len()).is_ok() {
                    let mut complete = true;
                    for &neighbor in &ids {
                        match u32::try_from(neighbor) {
                            Ok(value) => adj.push(value),
                            Err(_) => {
                                complete = false;
                                break;
                            }
                        }
                    }
                    if complete {
                        cache.try_insert_adj(local, &adj, self.nav_cap);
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
fn adaptive_filter_l(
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
fn workspace_floor_for(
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
fn override_raises_build_params(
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
enum RefusedReuse {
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
fn with_pooled_reader<T>(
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
fn stage_pending(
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
fn retired_count_sql(names: &StorageNames) -> String {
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
fn read_metadata_anchor(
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
fn read_metadata_anchor_transient(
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
fn read_generation(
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
fn read_retired_count(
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
/// of failing a query Format 6 would have served.
fn read_schema_pragma(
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
fn read_data_version(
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
fn read_schema_version(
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
fn finalize_survivors(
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
fn discard_stamped(pool: &mut QueryStatements, stamped: StampedStatement) {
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
fn anchor_lease_charges(lease: &AnchorLease, pool_epoch: u64) -> bool {
    lease.tier_b_epoch == pool_epoch
}

/// Refreshes admission-time bytes/counter after a transparent reprepare.
///
/// Returns `false` when SQLite no longer measures the statement, so the caller
/// finalizes it instead of retaining an unknown footprint.
fn refresh_retained_measurement(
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
fn release_unmeasured_survivor(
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
fn commit_query_statements(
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

pub(crate) fn knn(
    table: &DiskAnnTable,
    query: &[f32],
    k: usize,
    override_l: Option<usize>,
    filter: SearchFilter<'_>,
    project_vector: bool,
) -> Result<QueryRows> {
    if override_l.is_some_and(|l| l == 0 || l > table.options().max_visits) {
        return Err(IndexError::new(
            "DiskANN search list override must be positive and no greater than max_visits",
        ));
    }
    if query.len() != table.space().dim {
        return Err(IndexError::new("DiskANN vector dimension mismatch"));
    }
    // Capture the one-shot Debug requests for exactly this operation, so a host
    // hook applies to the next query even when that query takes an early route
    // (where nothing is demoted, carried, cached or retained). Always false in
    // release builds.
    let force_demote = take_force_demote();
    let force_carry_off = take_force_carry_off();
    let force_blob_open_fail = take_force_blob_open_fail();
    let force_nav_cache_off = take_force_nav_cache_off();
    // D5: an armed "query readers off" request evicts the retained pool and
    // disables cross-query retention for this operation only, so the same
    // results and visit charges hold on the per-query prepare/finalize path.
    let force_query_readers_off = take_force_query_readers_off();
    if force_query_readers_off {
        table.evict_query_statements();
    }
    let retain = !force_query_readers_off;
    // D7: an armed bypass means "off" for the whole operation, so the retained
    // entry is dropped before this query picks a route. Without this the exact
    // route, the empty route and a query with no published generation never
    // consult the cache, and arming the hook before one of them would leave the
    // old entry resident. [DiskAnnTable::evict_nav_cache] reports one eviction
    // and zero bytes only when an entry was actually stored, so a repeated call
    // on a route that also evicts below never double-counts.
    if force_nav_cache_off {
        table.evict_nav_cache();
    }
    let mut normalized = Vec::new();
    reserve(&mut normalized, query.len())?;
    normalized.extend_from_slice(query);
    normalize_input(
        &mut normalized,
        table.space().dim,
        table.space().distance_type,
    )?;
    // D3.3 step 1: the metadata anchor is the first setup read and is reused
    // from `QSLOT_META_ANCHOR` when the pool still holds it.
    let mut pending = PendingSetupStmts::new();
    let (metadata, anchor, anchor_lease) = match read_metadata_anchor(table, retain) {
        Ok(value) => value,
        Err(error) => {
            pending.finish_all();
            table.evict_query_statements();
            return Err(error);
        }
    };
    let mut anchor = anchor;
    let mut anchor_lease = anchor_lease;
    note(Verb::Setup);
    let Some(id) = metadata.published_generation else {
        // D7: no published generation means this route can never probe or
        // commit navigation state, so a retained entry is dropped here.
        table.evict_nav_cache();
        // D3.3: a non-graph route retains nothing. The anchor's stale lease is
        // handed to `x_close`, which finalizes it and releases the gauge.
        pending.finish_all();
        table.evict_query_statements();
        // No generation exists to size the graph reader from, so the empty
        // route keeps charging the table declaration's degree exactly as before.
        Budget::admit(table, 0, &filter, project_vector)?;
        return Ok(QueryRows {
            results: Vec::new(),
            projection: QueryProjection::None,
            anchor,
            anchor_lease,
        });
    };
    // A cross-connection WAL publish never runs `suppress_writer_retention` on
    // this reader connection, so the retained pool is invalidated here, before
    // the mutation guard or any reader reuse: `QSLOT_NODE_EXPAND` and
    // `QSLOT_RERANK_POINT` must re-prepare with THIS generation's adjacency
    // bound and Slot 1 shape instead of describing the previous graph.
    //
    // The eviction also advances `tier_b_epoch` and zeroes
    // `leased_anchor_bytes`, so the anchor lease this operation already holds
    // becomes stale by construction; `commit_query_statements` refuses to
    // charge it and leaves it to `x_close` -> `return_anchor`, which finalizes
    // the anchor and releases its gauge credit exactly once.
    table.evict_query_statements_if_generation_ne(id);
    // D3: capture both detector stamps immediately after the metadata anchor and
    // before any other operation read. All later reads stay on the anchor's
    // snapshot; both stamps are verified before this function returns Ok.
    let guard = match MutationGuard::capture(table, retain) {
        Ok(guard) => guard,
        Err(error) => {
            pending.finish_all();
            table.evict_query_statements();
            table.return_query_anchor(anchor, anchor_lease);
            return Err(error);
        }
    };
    // The claimed navigation-cache entry this operation may commit back, and the
    // lease that owns the table's slot for the whole operation (D1). Both stay
    // empty on every route that never probes the cache.
    let mut nav_lease: Option<NavCacheLease<'_>> = None;
    let mut finished_cache: Option<NavCache> = None;
    // Reader statements that survived the operation, awaiting the post-verify
    // commit (D3.3 Priority 5).
    let mut survivors: Vec<(ReaderShape, Statement<'static>, usize, i32, bool)> = Vec::new();
    // Lazy route readers this operation staged; admitted only by the commit.
    let mut staged: Vec<StagedReader> = Vec::new();
    let mut admitted_cap = 0usize;
    let mut tier_b_budget = 0usize;
    let mut demoted = false;
    let result = (|| -> Result<QueryOutcome> {
        let generation = read_generation(table, id, retain, &mut pending)?;
        note(Verb::Setup);
        if generation.state != 1 || generation.source_revision > metadata.revision {
            return Err(corrupt(
                "DiskANN published generation identity/revision invalid",
            ));
        }
        let eligible = usize::try_from(generation.eligible_count)
            .map_err(|_| too_big("DiskANN eligible population overflow"))?;
        let count = k.min(eligible).min(match &filter {
            SearchFilter::Equals(_) => 1,
            SearchFilter::In(ids) => ids.len(),
            SearchFilter::None => usize::MAX,
        });
        let budget = Budget::admit_for_degree(
            table,
            generation.build.physical_degree(),
            count,
            &filter,
            project_vector,
        )?;
        if count == 0 {
            // D6.1: the empty route keeps Format 6's frozen-root validation (a
            // corrupt root still fails closed) and never caches anything.
            // D7: it also never probes the cache, so any retained entry is
            // dropped before the root read. D3.3: it retains no statements.
            table.evict_nav_cache();
            let _root_payload = read_root(table, &generation)?;
            record_owner_visits(budget.visits);
            pending.finish_all();
            table.evict_query_statements();
            return Ok((Vec::new(), QueryProjection::None));
        }
        let base_l = effective_l(override_l, table.options().search_list_size, count);
        let filtered_ids = match &filter {
            SearchFilter::In(ids) => Some(*ids),
            _ => None,
        };
        let base_filtered_small = match &filter {
            SearchFilter::Equals(_) => true,
            SearchFilter::In(ids) => ids.len() <= base_l,
            SearchFilter::None => false,
        };
        let expanded_filtered_small = filtered_ids.is_some_and(|ids| {
            eligible > FILTERED_EXACT_MAX_IDS
                && ids.len() <= FILTERED_EXACT_MAX_IDS
                && ids.len().saturating_add(if project_vector {
                    count.min(ids.len())
                } else {
                    0
                }) <= table.options().max_visits
        });
        let filtered_small = base_filtered_small || expanded_filtered_small;
        let exact_route = eligible <= base_l || count >= eligible || filtered_small;
        let search_l = if !exact_route
            && generation.build.quantization != QuantizationMode::None
            && filtered_ids.is_some_and(|ids| !ids.is_empty() && ids.len() < eligible)
        {
            adaptive_filter_l(
                table,
                &generation,
                &budget,
                base_l,
                count,
                eligible,
                filtered_ids.map_or(0, RowidSet::len),
                project_vector,
            )
        } else {
            base_l
        };
        record_search_l(search_l);
        let mut readers = Readers::new();
        readers.arm_force_demote(force_demote);
        let mut graph = PublishedGraph {
            table,
            generation,
            revision: metadata.revision,
            budget,
            readers,
            decode: Vec::new(),
            retired: Retired::Empty,
            retired_reserved: 0,
            fallback: false,
            carry: None,
            quant: None,
            nav_cache: None,
            nav_cap: 0,
            nav_commit_cap: 0,
            rowid_map_hit_noted: false,
            filter: filtered_ids,
            scored_entries: Vec::new(),
            in_post_process: false,
            retain,
            schema_version: None,
            reserved_tier_b: 0,
            staged: Vec::new(),
            #[cfg(debug_assertions)]
            phase: Phase::Setup,
        };
        let outcome = (|| -> Result<QueryOutcome> {
            let mut results = if exact_route {
                // No core admission: the exact route only has to keep the owner,
                // the exact/shared readers and the headroom inside cache_bytes.
                // There is no core call and no final top-k loop, so no carry.
                // D6.1 keeps Format 6's frozen-root read for validation only.
                // D2.4: a warm NavCache is preserved through the exact scan when
                // it fits the exact envelope; a tight budget shrinks or drops it,
                // and any error/BUSY exit evicts it through finish_nav_cache.
                nav_lease = table.begin_nav_cache();
                let mut taken = nav_lease.as_mut().and_then(|lease| lease.take());
                let drop_stale = force_nav_cache_off
                    || !txn_is_clean(table.connection().txn_state())
                    || taken.as_ref().is_some_and(|entry| {
                        entry.key().generation_id != graph.generation.generation_id
                            || entry.key().instance_id != metadata.instance_id
                    });
                if drop_stale {
                    evict_nav_cache(taken.take());
                }
                let plan = exact_reader_plan(&filter, project_vector);
                let allowance = graph.budget.reader_allowance(None);
                // Pre-shrink the survivor to the exact envelope BEFORE any reader
                // statement is prepared: a large-`IN` exact query must reserve its
                // whole reader allowance plus the reprepare headroom, so no
                // prepared statement can overlap retained cache bytes.
                let pre_reader_cap = exact_pre_reader_cap(graph.budget.head_bytes(), allowance);
                keep_nav_cache_inside(&mut taken, pre_reader_cap);
                let mut cursor = ReaderAllowance::new(allowance);
                graph.admit_readers(&plan, &mut cursor);
                // Trim stale live slots outside this route's statement envelope
                // BEFORE deciding whether the cache can survive alongside them.
                let pool_cap = allowance
                    .saturating_sub(graph.readers.retained_total)
                    .saturating_sub(guard.held_bytes());
                table.query_statements().trim_to_cap_with_leased(pool_cap);
                // Captured in one borrow: the resident root slot's own bytes are
                // counted exactly once in `live_stmt_bytes` and credited back by
                // `ExactEnvelope::reuse_room`. The trim above may already have
                // finalized the slot, in which case both terms are zero.
                let (live_stmt_bytes, resident_bytes) = {
                    let pool = table.query_statements();
                    (
                        pool.aggregate()
                            + pool.leased_anchor_bytes()
                            + graph.readers.retained_total
                            + guard.held_bytes(),
                        pool.slot_bytes(QSLOT_ROOT_NODE),
                    )
                };
                let exact_nav_cap =
                    exact_nav_cache_cap(graph.budget.head_bytes(), allowance, live_stmt_bytes);
                graph.nav_commit_cap = exact_nav_cap;
                keep_nav_cache_inside(&mut taken, exact_nav_cap);
                graph.nav_cache = taken.take();
                // Only now read the frozen root: the survivor above is already
                // inside the exact envelope, so the root statement and payload
                // never overlap bytes the cache is still holding. The retained
                // `QSLOT_ROOT_NODE` reader is admitted by the envelope's reuse
                // room (the resident's own bytes credited once); a cold prepare
                // is admitted by the envelope's cold room before it steps and
                // staged for the post-`guard.verify` commit, without touching
                // `cursor` so `tier_b_budget` keeps its priority order.
                let _root_payload = read_root_node(
                    table,
                    &graph.generation,
                    retain,
                    &mut pending,
                    ExactEnvelope {
                        allowance,
                        live_stmt_bytes,
                        resident_bytes,
                    },
                )?;
                // D2.4: unlike the archived D3.3 note, a surviving navigation
                // entry CAN exist here - the exact route preserves one when it
                // fits - and it was already shrunk to `exact_nav_cap` above, so
                // the whole reader allowance plus the entry still fit
                // `head_bytes`. The pool's cap is closed during the scan itself:
                // the eager plan already admitted every shape that fits, and the
                // post-verify commit re-opens this exact envelope for the Tier-B
                // statements.
                table.query_statements().set_admitted_cap(0);
                admitted_cap = allowance;
                tier_b_budget = cursor.remaining;
                graph.exact(&normalized, count, &filter)?
            } else {
                // Eager route-aware envelope: the whole core floor and the
                // reprepare headroom are reserved before GraphConfig copies its
                // allowance. D1.4 value order: the warm/cold retired bitmap
                // first, then the node readers, then the carry; every shape
                // shares one cursor. When the retired set cannot be admitted the
                // whole query keeps HEAD's three-table eligibility path.
                let floor =
                    workspace_floor_for(table, &graph.generation.build, &graph.budget, search_l)
                        .ok();
                let post_floor_head = floor.map_or(0, |floor| {
                    graph
                        .budget
                        .head_bytes()
                        .saturating_sub(floor)
                        .saturating_sub(REPREPARE_HEADROOM)
                });
                let retired_count =
                    retired_count(table, &graph.generation, graph.retain, &mut pending)?;
                let identity = NavIdentity {
                    instance_id: metadata.instance_id,
                    total_changes: guard.changes(),
                    shadow_stamp: guard.stamp(),
                };
                let clean_txn = txn_is_clean(table.connection().txn_state());
                let mut warm_bitmap: Option<RetiredBitmap> = None;
                let mut early_taken: Option<NavCache> = None;
                let mut early_probe: Option<(Option<i64>, Option<i64>)> = None;
                if retired_count > 0 && !force_nav_cache_off && clean_txn && floor.is_some() {
                    nav_lease = table.begin_nav_cache();
                    early_taken = nav_lease.as_mut().and_then(|lease| lease.take());
                    if let Some(entry) = early_taken.as_mut() {
                        let live = {
                            let pool = table.query_statements();
                            pool.aggregate() + pool.leased_anchor_bytes()
                        } + guard.held_bytes();
                        let target = post_floor_head
                            .saturating_sub(live)
                            .saturating_sub(TRANSIENT_PROBE_RESERVE);
                        let retired_bytes = entry.retired_bytes();
                        if retired_bytes > 0
                            && entry.base_bytes().saturating_add(retired_bytes) <= target
                            && entry.shrink_to(target)
                        {
                            let data_version =
                                match read_data_version(table, graph.retain, &mut pending) {
                                    Ok(value) => value,
                                    Err(error) => {
                                        evict_nav_cache(early_taken.take());
                                        return Err(error);
                                    }
                                };
                            let schema_version =
                                match read_schema_version(table, graph.retain, &mut pending) {
                                    Ok(value) => value,
                                    Err(error) => {
                                        evict_nav_cache(early_taken.take());
                                        return Err(error);
                                    }
                                };
                            if schema_version.is_some() {
                                graph.schema_version = schema_version;
                            }
                            early_probe = Some((data_version, schema_version));
                            if let (Some(data_version), Some(schema_version)) =
                                (data_version, schema_version)
                            {
                                let key = navigation_key(
                                    &identity,
                                    &graph.generation,
                                    data_version,
                                    schema_version,
                                    retired_count,
                                );
                                if entry.key() == &key {
                                    if let Some(bitmap) = entry.take_retired() {
                                        match warm_retired_probe(table, &graph.generation, &bitmap)
                                        {
                                            Ok(true) => {
                                                warm_bitmap = Some(bitmap);
                                                note(Verb::RetiredCacheHit);
                                            }
                                            Ok(false) => {}
                                            Err(error) => {
                                                evict_nav_cache(early_taken.take());
                                                return Err(error);
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                    if warm_bitmap.is_none() {
                        // A stale, mismatched or uncertified entry must never
                        // overlap the cold load statement or its allocation.
                        evict_nav_cache(early_taken.take());
                    }
                }
                let warm_hit = warm_bitmap.is_some();
                // D2.4/D1.4: an entry this operation could not even probe - an
                // unreadable or writing transaction, no computed core floor, or
                // the Debug `force_nav_cache_off` hook - is evicted here, BEFORE
                // the cold retirement load, so a stale entry never overlaps that
                // load's statement or allocation and never survives a failing
                // load either. A certified warm hit already leased the entry, so
                // the table cell is empty and this call is a no-op there.
                if !clean_txn || floor.is_none() || force_nav_cache_off {
                    table.evict_nav_cache();
                }
                let retired = if let Some(bitmap) = warm_bitmap {
                    Retired::Admitted {
                        bitmap,
                        from_cache: true,
                    }
                } else {
                    load_retired_bitmap(table, &graph.generation, retired_count, post_floor_head)?
                };
                debug_assert_eq!(retired.is_from_cache(), warm_hit);
                if retired.is_unavailable() {
                    // The whole query keeps HEAD's three-table eligibility path,
                    // which never retains a statement or a navigation entry.
                    graph.fallback = true;
                    graph.retired = Retired::Unavailable;
                    evict_nav_cache(early_taken.take());
                    drop(nav_lease.take());
                    pending.finish_all();
                    table.evict_query_statements();
                    graph.retain = false;
                    let options = table.options();
                    let config = GraphConfig {
                        dimension: table.space().dim,
                        distance: table.space().distance_type,
                        max_degree: graph.generation.build.degree,
                        construction_l: graph.generation.build.build_list_size,
                        search_l: options.search_list_size,
                        alpha: graph.generation.build.alpha,
                        limits: ResourceLimits {
                            max_visits: options.max_visits,
                            max_cached_vectors: 2048,
                            max_vector_bytes: graph.graph_core_bytes(),
                        },
                    };
                    // D6.1: the three-table route keeps Format 6's
                    // operation-local root read and never caches or quantizes.
                    table.evict_nav_cache();
                    let _root_payload = read_root(table, &graph.generation)?;
                    graph.search_exact(&config, &normalized, count, override_l, &filter)?
                } else {
                    graph.retired_reserved = retired.retained_bytes();
                    graph.retired = retired;
                    let after_retired_head = post_floor_head.saturating_sub(graph.retired_reserved);
                    let allowance = after_retired_head.min(MAX_READER_BYTES);
                    let mut cursor = ReaderAllowance::new(allowance);
                    if allowance == 0 {
                        // D3.3: a budget with no statement allowance retains
                        // nothing at all, leaving `admitted_total == 0` and
                        // `core_bytes == head` byte-exact.
                        pending.finish_all();
                        table.evict_query_statements();
                        graph.retain = false;
                    }
                    let plan = graph_reader_plan(&filter, project_vector);
                    graph.admit_readers(&plan, &mut cursor);
                    // The carry is offered after the node readers and its decline
                    // never closes admission; admitted bytes join the
                    // non-demotable slice.
                    graph.admit_carry(search_l, force_carry_off, &mut cursor)?;
                    // The four graph-construction parameters come from the
                    // PUBLISHED generation (a maintenance override may have built
                    // it with different values than the declaration), while the
                    // runtime search limits stay table-level facts charged to
                    // THIS cache_bytes.
                    let options = table.options();
                    let mut config = GraphConfig {
                        dimension: table.space().dim,
                        distance: table.space().distance_type,
                        max_degree: graph.generation.build.degree,
                        construction_l: graph.generation.build.build_list_size,
                        search_l: options.search_list_size,
                        alpha: graph.generation.build.alpha,
                        limits: ResourceLimits {
                            max_visits: options.max_visits,
                            max_cached_vectors: 2048,
                            max_vector_bytes: graph.graph_core_bytes(),
                        },
                    };
                    {
                        let post_reader_core = config.limits.max_vector_bytes;
                        let raw_surplus =
                            floor.map_or(0, |floor| post_reader_core.saturating_sub(floor));
                        let core_floor = floor.unwrap_or(0);
                        // D3.3 P4: capture the checked-out anchor bytes BEFORE any
                        // Tier-B trim, so a concurrent cursor's anchor always stays
                        // inside the reservation.
                        let live_leased = table.query_statements().leased_anchor_bytes();
                        let held = guard.held_bytes();
                        let split = two_tier_split(
                            raw_surplus,
                            cursor.remaining,
                            live_leased,
                            held,
                            graph.readers.retained_total,
                        );
                        if split.tight {
                            table.query_statements().evict_tier_b();
                            pending.finish_all();
                        } else {
                            table.query_statements().trim_tier_b_to(split.tier_b_budget);
                        }
                        // D3.3: the pool's envelope stays closed for the whole
                        // traversal. `commit_query_statements` opens it only after
                        // `guard.verify()`, so a mid-traversal lazy reader can never
                        // displace a retained route reader.
                        admitted_cap = split.admitted_cap;
                        tier_b_budget = split.tier_b_budget;
                        // The lease is taken only after reader admission, so a
                        // nested call declines cleanly instead of borrowing the
                        // cell twice. A warm-retirement probe already owns it.
                        if nav_lease.is_none() {
                            nav_lease = table.begin_nav_cache();
                            early_taken = nav_lease.as_mut().and_then(|lease| lease.take());
                        }
                        let route = graph.open_navigation(
                            early_taken,
                            nav_cache_allowed(
                                floor,
                                post_reader_core,
                                force_nav_cache_off,
                                nav_lease.is_some(),
                                table.connection().txn_state(),
                            ),
                            &identity,
                            &normalized,
                            count,
                            base_l,
                            eligible,
                            split.nav_surplus,
                            core_floor,
                            force_blob_open_fail,
                            early_probe,
                            retired_count,
                            &mut pending,
                        )?;
                        match route {
                            NavRoute::Cached(Some(traversal), max_vector_bytes) => {
                                // The traversal and the cache own the whole
                                // quantizer slice, so the core receives exactly
                                // the floor.
                                config.limits.max_vector_bytes = max_vector_bytes;
                                graph.quant = Some(traversal);
                                let set = match &filter {
                                    SearchFilter::In(ids) => Some(*ids),
                                    _ => None,
                                };
                                let search = diskann_core::search_candidates(
                                    &mut graph,
                                    &config,
                                    &normalized,
                                    count,
                                    Some(search_l),
                                    set,
                                );
                                graph.clear_rowid_map_pin();
                                // Explicit cleanup on BOTH paths: the lazy miss
                                // reader's BLOB handle or SQL statement is closed
                                // before the rerank reads any canonical row.
                                let cleanup = graph.release_code_store();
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
                                graph.rerank(&found, count, &normalized, &filter)?
                            }
                            NavRoute::Cached(None, max_vector_bytes) => {
                                // An adjacency-only entry keeps the exact FP32
                                // traversal inside the slice it does not occupy.
                                config.limits.max_vector_bytes = max_vector_bytes;
                                graph.search_exact(
                                    &config,
                                    &normalized,
                                    count,
                                    override_l,
                                    &filter,
                                )?
                            }
                            NavRoute::Local(header, root_payload) => {
                                // No navigation cache exists on this route, so the
                                // Tier-B reservation comes out of the copied core
                                // allowance instead of a cache slice.
                                graph.reserved_tier_b = split.core_reserved;
                                config.limits.max_vector_bytes = config
                                    .limits
                                    .max_vector_bytes
                                    .saturating_sub(split.core_reserved);
                                graph.search_operation_local(
                                    &mut config,
                                    &normalized,
                                    count,
                                    base_l,
                                    search_l,
                                    floor,
                                    force_blob_open_fail,
                                    header.as_ref(),
                                    override_l,
                                    &filter,
                                    root_payload.as_deref(),
                                )?
                            }
                        }
                    }
                }
            };
            results.sort_unstable_by(|a, b| {
                a.distance
                    .total_cmp(&b.distance)
                    .then(a.rowid.cmp(&b.rowid))
            });
            // D1.2: on an unquantized non-fallback exact FP32 route the
            // traversal never joined `diskann_current`, so current-table
            // membership is proved here for every accepted row, one charged
            // owner visit each, keeping D10's corruption checks identical on
            // `SELECT rowid, distance`.
            let mut current_verified_in_filter = false;
            if !exact_route && !graph.fallback && graph.quant.is_none() {
                graph.verify_current_rows(&results)?;
                current_verified_in_filter = true;
            }
            let projection = if project_vector && !results.is_empty() {
                let mut scored_entries = Vec::new();
                reserve(&mut scored_entries, results.len())?;
                for result in &results {
                    // A quantized route carries the entry id its rerank scored
                    // into the lazy projection, which then proves the projected
                    // row still serves that exact entry.
                    scored_entries.push(graph.scored_entry(result.rowid));
                }
                QueryProjection::Lazy(LazyProjection {
                    generation_id: graph.generation.generation_id,
                    build: graph.generation.build,
                    source_revision: graph.generation.source_revision,
                    total_count: graph.generation.total_count,
                    eligible_count: graph.generation.eligible_count,
                    root_local_id: graph.generation.root_local_id,
                    changes_stamp: guard.changes(),
                    shadow_stamp: guard.stamp(),
                    schema_version_stamp: graph.schema_version,
                    scored_entries,
                    current_verified_in_filter,
                    remaining_visits: graph.budget.remaining(),
                    total_visits_so_far: graph.budget.visits,
                    projection_admitted: false,
                    cached_row: None,
                })
            } else {
                QueryProjection::None
            };
            Ok((results, projection))
        })();
        // Every retained reader and the lazy miss reader are closed here, so the
        // entry that leaves the graph holds no SQLite handle (D1). On success the
        // still-admitted readers are handed to the post-verify commit instead of
        // being finalized; a failed operation finalizes them all.
        if let Some(mut cache) = graph.nav_cache.take() {
            // Defense in depth (D2.1): the pin suppresses the shrink that
            // releases a RowidMap, so no code path may ever commit a pinned
            // entry - only the filtered traversal of the current operation may
            // hold it, and that traversal is over.
            cache.set_pin_rowid_map(false);
            if let Some(bitmap) = graph.retired.take_bitmap() {
                cache.put_retired(bitmap);
            }
            let cap = graph.nav_commit_cap;
            if cache.retained_bytes() <= cap || cache.shrink_to(cap) {
                finished_cache = Some(cache);
            } else {
                evict_nav_cache(Some(cache));
            }
        } else {
            let _ = graph.retired.take_bitmap();
        }
        let value = match outcome {
            Ok(value) => {
                demoted = graph.readers.demoted;
                survivors = graph.readers.survivors();
                graph.flush_obsolete();
                debug_assert!(!graph.readers.has_obsolete());
                staged = std::mem::take(&mut graph.staged);
                record_owner_visits(graph.budget.visits);
                value
            }
            Err(error) => return graph.finish_readers(Err(error)),
        };
        Ok(value)
    })();
    // Both stamps were captured immediately after the anchor opened; any move
    // observed now fails closed on every route and before any row is returned.
    // A failed operation releases the owned stamp statement without masking the
    // primary error, so no path can leak or double-finalize it.
    let rows = match result {
        Ok((results, projection)) => {
            let stamped = match guard.verify(table) {
                Ok(stamped) => stamped,
                Err(error) => {
                    // The failure path still owns the taken readers: a pooled
                    // survivor holds a gauge credit that only `discard_taken`
                    // may release, and every staged lazy reader is finalized with
                    // zero gauge impact.
                    finalize_survivors(&mut table.query_statements(), survivors);
                    finalize_staged(&mut staged);
                    pending.finish_all();
                    table.evict_query_statements();
                    table.return_query_anchor(anchor, anchor_lease);
                    finish_nav_cache(nav_lease.take(), finished_cache.take(), false);
                    return Err(error);
                }
            };
            // D3.3 Priority 5: commit only after the guard proved the snapshot
            // did not move, and never for a demoted, disabled or never-admitted
            // operation (`admitted_cap == 0` marks the early and non-graph
            // routes, whose pool was already evicted).
            if retain && !force_demote && !demoted && admitted_cap > 0 {
                commit_query_statements(
                    table,
                    admitted_cap,
                    tier_b_budget,
                    id,
                    &mut anchor,
                    &mut anchor_lease,
                    survivors,
                    staged,
                    stamped,
                    &mut pending,
                );
            } else {
                finalize_survivors(&mut table.query_statements(), survivors);
                finalize_staged(&mut staged);
                discard_stamped(&mut table.query_statements(), stamped);
                pending.finish_all();
                if !retain || force_demote {
                    table.evict_query_statements();
                } else {
                    // A demotion only closes Tier-A admission for this
                    // operation; the pool keeps what it already holds, trimmed
                    // to its exact cap.
                    table.query_statements().trim_to_cap();
                }
            }
            // D1: the cache is committed back only after the mutation guard
            // proved the snapshot did not move, and only when both the lease and a
            // finished entry exist. Every other exit drops the entry.
            finish_nav_cache(nav_lease.take(), finished_cache.take(), true);
            QueryRows {
                results,
                projection,
                anchor,
                anchor_lease,
            }
        }
        Err(error) => {
            guard.abort(table);
            pending.finish_all();
            table.evict_query_statements();
            table.return_query_anchor(anchor, anchor_lease);
            finish_nav_cache(nav_lease.take(), finished_cache.take(), false);
            return Err(error);
        }
    };
    Ok(rows)
}

/// The one `Generation` identity a lazy projection re-validates per row.
///
/// Only the immutable fields `exact_identity` proves are carried: the projection
/// stores no SQLite handle and no borrowed state.
fn lazy_generation(lazy: &LazyProjection) -> Generation {
    Generation {
        generation_id: lazy.generation_id,
        job_id: 0,
        state: 1,
        source_revision: lazy.source_revision,
        source_hash: None,
        config_hash: [0u8; 32],
        total_count: lazy.total_count,
        eligible_count: lazy.eligible_count,
        root_local_id: lazy.root_local_id,
        build: lazy.build,
    }
}

/// Drops every cross-operation retained statement and navigation entry.
///
/// Both are strictly non-authoritative, so the mid-cursor mutation guard's
/// fail-closed path releases them before returning `SQLITE_BUSY`.
fn evict_lazy_state(table: &DiskAnnTable) {
    table.evict_query_statements();
    table.evict_nav_cache();
}

/// Admits one finished cold reader into its slot inside the disjoint cap.
///
/// A refused admission finalizes the statement, so a lazy reader can never grow
/// the pool past `admitted_cap` and never encroaches on `NavCache`.
fn admit_lazy_slot(table: &DiskAnnTable, slot: usize, statement: Statement<'static>) {
    if table.query_statements().admitted_cap() == 0 {
        let _ = statement.finish();
        return;
    }
    let Some(bytes) = measure_statement(&statement) else {
        let _ = statement.finish();
        return;
    };
    let retained = RetainedQueryStmt {
        reprepares: statement.reprepares(),
        statement,
        bytes,
    };
    if table
        .query_statements()
        .try_admit_within_cap(slot, retained)
    {
        note_query_stmt_miss();
    }
}

/// Re-steps `PRAGMA <schema>.schema_version` for the fast mid-cursor guard.
///
/// A retained slot is reused and returned; a transient prepare is admitted inside
/// the disjoint cap. A host authorizer denial degrades to `Ok(None)`, which sends
/// the guard to the ten-table stamp instead of failing the query.
fn read_lazy_schema_version(table: &DiskAnnTable) -> Result<Option<i64>> {
    let read = |statement: &mut Statement<'static>| -> Result<i64> {
        reset_reader(statement)?;
        if statement.step()? != Step::Row {
            return Err(corrupt("DiskANN schema pragma returned no row"));
        }
        let value = statement.column_i64(0)?;
        if statement.step()? != Step::Done {
            return Err(corrupt("DiskANN schema pragma returned more than one row"));
        }
        Ok(value)
    };
    if let Some(mut retained) = take_pooled(table, QSLOT_PRAGMA_SCHEMA_VERSION) {
        let outcome = read(&mut retained.statement);
        return match outcome {
            Ok(value) => {
                table
                    .query_statements()
                    .put(QSLOT_PRAGMA_SCHEMA_VERSION, retained);
                Ok(Some(value))
            }
            Err(error) => {
                table.query_statements().discard_taken(retained);
                pragma_value(Err(error))
            }
        };
    }
    let sql = format!(
        "PRAGMA {}.schema_version",
        quote_identifier(&table.names().schema)?
    );
    let mut statement = match table.connection().prepare(&sql) {
        Ok(statement) => statement,
        Err(error) => return pragma_value(Err(error)),
    };
    match read(&mut statement) {
        Ok(value) => {
            admit_lazy_slot(table, QSLOT_PRAGMA_SCHEMA_VERSION, statement);
            Ok(Some(value))
        }
        Err(error) => {
            let _ = statement.finish();
            pragma_value(Err(error))
        }
    }
}

/// The ten-table `QSLOT_SHADOW_STAMP` fallback of the mid-cursor guard.
fn lazy_shadow_stamp(table: &DiskAnnTable, lazy: &LazyProjection) -> Result<()> {
    let stamp = if let Some(mut retained) = take_pooled(table, QSLOT_SHADOW_STAMP) {
        let outcome = capture_stamp(&mut retained.statement);
        match outcome {
            Ok(stamp) => {
                table.query_statements().put(QSLOT_SHADOW_STAMP, retained);
                stamp
            }
            Err(error) => {
                table.query_statements().discard_taken(retained);
                return Err(error);
            }
        }
    } else {
        let mut statement = table
            .connection()
            .prepare(&shadow_stamp_sql(table.names())?)?;
        let bound = (|| {
            for (index, base) in table.names().shadow_bases().iter().enumerate() {
                statement.bind_text(index + 1, base)?;
            }
            Ok(())
        })();
        if let Err(error) = bound {
            let _ = statement.finish();
            return Err(error);
        }
        match capture_stamp(&mut statement) {
            Ok(stamp) => {
                admit_lazy_slot(table, QSLOT_SHADOW_STAMP, statement);
                stamp
            }
            Err(error) => return finish(statement, Err(error)),
        }
    };
    if detector_moved(
        lazy.shadow_stamp,
        stamp,
        lazy.changes_stamp,
        lazy.changes_stamp,
    ) {
        evict_lazy_state(table);
        return Err(IndexError::with_code(
            ffi::SQLITE_BUSY as i32,
            "DiskANN query observed a concurrent mutation",
        ));
    }
    Ok(())
}

/// Whether the fast `PRAGMA schema_version` read proves no same-connection DDL
/// happened, so the ten-table `ShadowStamp` scan can be skipped.
fn lazy_fast_path_clears(stamp: Option<i64>, observed: Option<i64>) -> bool {
    match (stamp, observed) {
        (Some(expected), Some(actual)) => expected == actual,
        _ => false,
    }
}

/// Fast-path mid-cursor mutation guard (D1.3 step 3).
///
/// A same-connection DML always moves `total_changes` and a same-connection DDL
/// always moves `PRAGMA schema_version`; a cross-connection WAL commit moves
/// neither and is isolated by the cursor's open snapshot. The ten-table stamp
/// only runs when the schema version is unavailable, denied or moved.
fn lazy_mutation_guard(table: &DiskAnnTable, lazy: &LazyProjection) -> Result<()> {
    if table.connection().total_changes() != lazy.changes_stamp {
        evict_lazy_state(table);
        return Err(IndexError::with_code(
            ffi::SQLITE_BUSY as i32,
            "DiskANN query observed a concurrent mutation",
        ));
    }
    let expected = lazy.schema_version_stamp;
    if expected.is_some() {
        let observed = match read_lazy_schema_version(table) {
            Ok(observed) => observed,
            Err(error) if error.code & 0xff == ffi::SQLITE_AUTH as i32 => None,
            Err(error) => return Err(error),
        };
        if lazy_fast_path_clears(expected, observed) {
            return Ok(());
        }
    }
    lazy_shadow_stamp(table, lazy)
}

/// One accepted-row point read, validated against the cursor's snapshot.
///
/// Returns the canonical vector bytes exactly as committed: identity, the scored
/// entry id on a quantized route, the bounded BLOB length and finiteness are all
/// proved before the bytes can reach SQLite.
fn lazy_exact_point(
    table: &DiskAnnTable,
    lazy: &LazyProjection,
    rowid: u64,
    expected_entry: Option<u64>,
) -> Result<Vec<u8>> {
    let generation = lazy_generation(lazy);
    let mut decode = Vec::new();
    let mut read = |statement: &mut Statement<'static>| -> Result<Vec<u8>> {
        reset_reader(statement)?;
        statement.bind_i64(1, checked_id(generation.generation_id)?)?;
        statement.bind_i64(2, checked_id(rowid)?)?;
        if statement.step()? != Step::Row {
            return Err(corrupt("DiskANN accepted immutable projection missing"));
        }
        exact_identity(&generation, statement)?;
        if let Some(expected) = expected_entry {
            if nonnegative(statement, 1, "eligible entry ID")? != expected {
                return Err(corrupt(
                    "DiskANN projected entry ID differs from the reranked entry ID",
                ));
            }
        }
        let bytes = bounded_blob(
            statement,
            6,
            7,
            table.vector_bytes(),
            true,
            "accepted vector",
        )?;
        with_decoded_vector(&bytes, table.space().dim, &mut decode, &mut |_| Ok(()))?;
        if statement.step()? != Step::Done {
            return Err(corrupt("DiskANN accepted rowid not unique"));
        }
        Ok(bytes)
    };
    if let Some(mut retained) = take_pooled(table, QSLOT_EXACT_POINT) {
        return match read(&mut retained.statement) {
            Ok(bytes) => {
                table.query_statements().put(QSLOT_EXACT_POINT, retained);
                Ok(bytes)
            }
            Err(error) => {
                table.query_statements().discard_taken(retained);
                Err(error)
            }
        };
    }
    let sql = exact_sql(table, true, true);
    let mut statement = table.connection().prepare(&sql)?;
    match read(&mut statement) {
        Ok(bytes) => {
            admit_lazy_slot(table, QSLOT_EXACT_POINT, statement);
            Ok(bytes)
        }
        Err(error) => finish(statement, Err(error)),
    }
}

/// Resolves one lazily projected vector row inside `x_column(COL_VECTOR)`.
///
/// Runs inside the cursor's live `snapshot_anchor`, so every read observes the
/// same committed snapshot the accepted rows came from. The single-row repeat
/// cache answers a second `COL_VECTOR` reference on the same row with zero SQL
/// and zero extra visits, and the atomic visit admission runs before the first
/// projected row leaves SQLite so `max_visits` exhaustion returns no partial row.
pub(crate) fn project_lazy_row<'a>(
    table: &DiskAnnTable,
    lazy: &'a mut LazyProjection,
    results: &[SearchResult],
    current: usize,
) -> Result<&'a [u8]> {
    let outcome = project_lazy_row_inner(table, lazy, results, current);
    if outcome.is_err() {
        // Every failure leaves the retained pool describing a read set this
        // cursor can no longer prove: the slot table is evicted on every error
        // kind, including `SQLITE_TOOBIG` (`max_visits`), `SQLITE_CORRUPT`,
        // `SQLITE_BUSY`, I/O and interrupt. Advancing `tier_b_epoch` also makes
        // `x_close` finalize a leased anchor instead of returning it.
        table.evict_query_statements();
    }
    outcome
}

/// The fallible body of [`project_lazy_row`], kept separate so every error exit
/// goes through the single eviction point above.
fn project_lazy_row_inner<'a>(
    table: &DiskAnnTable,
    lazy: &'a mut LazyProjection,
    results: &[SearchResult],
    current: usize,
) -> Result<&'a [u8]> {
    // 1. Single-row repeat cache: a second `COL_VECTOR` reference on the same
    // row answers with zero SQL and zero extra visits.
    let cached = matches!(&lazy.cached_row, Some((row, _)) if *row == current);
    if !cached {
        let Some(result) = results.get(current) else {
            return Err(IndexError::with_code(
                ffi::SQLITE_MISUSE as i32,
                "DiskANN vector projection row is out of range",
            ));
        };
        let rowid = result.rowid;
        let expected_entry = lazy.scored_entries.get(current).copied().flatten();
        // 2. Atomic visit admission for every row this cursor will still project.
        lazy_admit_projection(lazy, results.len().saturating_sub(current))?;
        // 3. Mid-cursor mutation guard (fast path, then the stamp fallback).
        lazy_mutation_guard(table, lazy)?;
        // 4. The canonical point read.
        let bytes = lazy_exact_point(table, lazy, rowid, expected_entry)?;
        // 5. Charge the projection read and cache this row.
        note(Verb::Projection);
        if !lazy.current_verified_in_filter {
            lazy_charge_projection_visit(lazy);
        }
        lazy.cached_row = Some((current, bytes));
    }
    lazy_cached_row(lazy, current)
        .ok_or_else(|| corrupt("DiskANN lazy projection cache is missing"))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashSet;

    #[test]
    fn bounded_topk_has_deterministic_public_label_ties() {
        let mut results = Vec::with_capacity(2);
        for rowid in [8, 0, i64::MAX as u64, 3] {
            insert_best(&mut results, SearchResult::new(1.0, rowid), 2);
        }
        assert_eq!(results.iter().map(|r| r.rowid).collect::<Vec<_>>(), [0, 3]);
        insert_best(&mut results, SearchResult::new(0.0, 7), 2);
        assert_eq!(results.iter().map(|r| r.rowid).collect::<Vec<_>>(), [7, 0]);
    }
    #[test]
    fn zero_k_does_not_insert() {
        let mut results = Vec::new();
        insert_best(&mut results, SearchResult::new(0.0, 0), 0);
        assert!(results.is_empty());
    }

    #[test]
    fn effective_list_uses_override_then_search_list_and_never_below_k() {
        assert_eq!(effective_l(Some(10), 64, 10), 10);
        assert_eq!(effective_l(None, 64, 10), 64);
        assert_eq!(effective_l(None, 4, 16), 16);
        assert_eq!(effective_l(Some(8), 4, 16), 16);
        assert_eq!(effective_l(Some(100), 64, 10), 100);
        assert_eq!(effective_l(None, 64, 0), 64);
    }

    #[test]
    fn reader_allowance_saturates_and_reserves_floor_and_headroom() {
        assert_eq!(reader_allowance(0, Some(0)), 0);
        assert_eq!(reader_allowance(0, None), 0);
        // A head budget below the floor reservation yields zero (scalar-only).
        assert_eq!(reader_allowance(10_000, Some(20_000)), 0);
        // Exactly the reservation fits nothing.
        assert_eq!(reader_allowance(REPREPARE_HEADROOM, None), 0);
        assert_eq!(reader_allowance(REPREPARE_HEADROOM, Some(0)), 0);
        // One spare byte is the whole allowance, never more than MAX_READER_BYTES.
        assert_eq!(reader_allowance(REPREPARE_HEADROOM + 1, None), 1);
        assert_eq!(reader_allowance(REPREPARE_HEADROOM + 100, Some(30)), 70);
        assert_eq!(
            reader_allowance(REPREPARE_HEADROOM + MAX_READER_BYTES * 4, Some(0)),
            MAX_READER_BYTES
        );
    }

    #[test]
    fn reader_cap_is_a_reserve_bound_that_still_admits_partial_or_none() {
        // No allowance ever exceeds the reserve bound, whatever the budget or floor.
        for head in [
            0usize,
            1,
            REPREPARE_HEADROOM,
            100_000,
            1_000_000,
            64 * 1024 * 1024,
        ] {
            for floor in [None, Some(0usize), Some(4_096), Some(head)] {
                assert!(reader_allowance(head, floor) <= MAX_READER_BYTES);
            }
        }
        // A budget that can cover the whole set admits it in full; the cap binds
        // only after that, independently of additional head room.
        let full = REPREPARE_HEADROOM + MAX_READER_BYTES;
        assert_eq!(reader_allowance(full, Some(0)), MAX_READER_BYTES);
        assert_eq!(
            reader_allowance(full + 4 * MAX_READER_BYTES, Some(0)),
            MAX_READER_BYTES
        );
        // A tight budget still yields the partial fallback: shapes are admitted in
        // priority order and the first shape that does not fit ends admission.
        let mut partial =
            ReaderAllowance::new(reader_allowance(REPREPARE_HEADROOM + 32 * 1024, Some(0)));
        assert_eq!(partial.offer(Some(20 * 1024)), Some(20 * 1024));
        assert_eq!(partial.offer(Some(20 * 1024)), None);
        assert_eq!(partial.offer(Some(1)), None);
        // Below the reprepare reservation nothing is admitted at all.
        let mut none = ReaderAllowance::new(reader_allowance(REPREPARE_HEADROOM, None));
        assert_eq!(none.offer(Some(1)), None);
    }

    #[test]
    fn core_bytes_keeps_the_headroom_only_when_a_reader_is_admitted() {
        let head = 1_000_000;
        // No reader: HEAD's exact value is passed so every HEAD admission
        // outcome is preserved at every cache_bytes.
        assert_eq!(core_bytes(head, 0), head);
        assert_eq!(core_bytes(head, 1), head - 1 - REPREPARE_HEADROOM);
        assert_eq!(
            core_bytes(head, MAX_READER_BYTES),
            head - MAX_READER_BYTES - REPREPARE_HEADROOM
        );
    }

    #[test]
    fn disjointness_holds_at_existing_budget_boundaries() {
        // owner values around the recorded fixtures; the head is cache - owner.
        for &(cache_bytes, owner) in &[
            (131_072usize, 66_000usize),
            (131_072, 131_072),
            (64 * 1024 * 1024, 84_000),
            (24_576, 9_000),
            (4_096, 4_000),
        ] {
            let head = cache_bytes - owner;
            for &floor in &[0usize, 1, 4_096, head / 2, head] {
                let allowance = reader_allowance(head, Some(floor));
                assert!(
                    allowance
                        <= head
                            .saturating_sub(floor)
                            .saturating_sub(REPREPARE_HEADROOM)
                );
                // The exact route reserve: owner + readers + headroom <= cache_bytes
                // whenever a reader is admitted; otherwise the HEAD scalar path only
                // enforces HEAD's own owner <= cache_bytes check.
                let exact_allowance = reader_allowance(head, None);
                if exact_allowance > 0 {
                    assert!(owner + exact_allowance + REPREPARE_HEADROOM <= cache_bytes);
                    assert!(owner + exact_allowance + REPREPARE_HEADROOM <= head + owner);
                }
                // The graph route: admitted readers + headroom + core <= head, so
                // core never receives less than the floor it was reserved for.
                if allowance > 0 {
                    let core = core_bytes(head, allowance);
                    assert!(core >= floor);
                    // owner + admitted readers + headroom + core_bytes <= cache_bytes
                    assert_eq!(owner + allowance + REPREPARE_HEADROOM + core, cache_bytes);
                } else {
                    // No admitted reader keeps HEAD's scalar admission value.
                    assert_eq!(core_bytes(head, 0), head);
                }
            }
        }
    }

    #[test]
    fn allowance_cursor_is_priority_ordered_and_partial() {
        let mut cursor = ReaderAllowance::new(1_000);
        assert!(!cursor.closed());
        assert_eq!(cursor.offer(Some(200)), Some(200));
        assert!(!cursor.closed());
        assert_eq!(cursor.offer(Some(801)), None);
        // The first shape that does not fit ends admission, so admit_readers
        // stops before building or preparing any lower-priority shape.
        assert!(cursor.closed());
        assert_eq!(cursor.offer(Some(1)), None);
        assert!(cursor.closed());
    }

    #[test]
    fn allowance_cursor_skips_unavailable_measurements_without_closing() {
        let mut cursor = ReaderAllowance::new(1_000);
        assert_eq!(cursor.offer(None), None);
        assert_eq!(cursor.offer(Some(1_000)), Some(1_000));
        assert_eq!(cursor.offer(None), None);
    }

    #[test]
    fn retired_shape_is_offered_before_the_node_readers() {
        // The retired shape is offered first; the remaining envelope then covers
        // the node readers in priority order.
        let mut cursor = ReaderAllowance::new(30_000);
        assert_eq!(cursor.offer(Some(20_000)), Some(20_000));
        assert_eq!(cursor.offer(Some(9_000)), Some(9_000));
        assert_eq!(cursor.offer(Some(1_001)), None);
        assert!(cursor.closed());
        // A retired shape that does not fit closes admission: the whole query
        // falls back to the three-table path and no node reader is admitted.
        let mut cursor = ReaderAllowance::new(1_000);
        assert_eq!(cursor.offer(Some(1_001)), None);
        assert!(cursor.closed());
        assert_eq!(cursor.offer(Some(1)), None);
    }

    #[test]
    fn pinned_retired_shape_is_charged_and_never_demoted() {
        let head = 1_000_000;
        let mut readers = Readers::new();
        readers.pin(4_096);
        assert_eq!(readers.pinned_total(), 4_096);
        assert_eq!(readers.admitted_total(), 4_096);
        // Demotion only finalizes retained statements; the pinned set stays.
        readers.demote_all();
        assert_eq!(readers.pinned_total(), 4_096);
        assert_eq!(readers.admitted_total(), 4_096);
        // The pinned bytes reduce the copied core allowance by exactly their own
        // size plus the unchanged reprepare headroom.
        assert_eq!(
            core_bytes(head, readers.admitted_total()),
            head - 4_096 - REPREPARE_HEADROOM
        );
    }

    #[test]
    fn retired_set_membership_is_dense_and_zero_set_means_live() {
        let empty = Retired::Empty;
        assert!(!empty.contains_native(7));
        assert!(!empty.is_unavailable());
        let mut bitmap = RetiredBitmap::try_new(32).unwrap();
        for native in [4u32, 11, 30] {
            assert!(bitmap.insert(native));
        }
        let admitted = Retired::Admitted {
            bitmap,
            from_cache: false,
        };
        assert!(admitted.contains_native(4));
        assert!(admitted.contains_native(11));
        assert!(admitted.contains_native(30));
        assert!(!admitted.contains_native(5));
        assert!(!admitted.contains_native(32));
        // The fallback route never consults membership; it must report
        // unavailability so the whole query switches paths.
        assert!(Retired::Unavailable.is_unavailable());
        assert!(!Retired::Unavailable.contains_native(5));
        let mut admitted = admitted;
        assert!(!admitted.is_from_cache());
        assert!(admitted.take_bitmap().is_some());
        assert!(matches!(admitted, Retired::Empty));
    }

    #[test]
    fn detector_reports_either_stamp_move() {
        let stamp = ShadowStamp {
            tables: 9,
            rootpage_sum: 42,
        };
        assert!(!detector_moved(stamp, stamp, 7, 7));
        // A same-connection DML moves only the change counter.
        assert!(detector_moved(stamp, stamp, 7, 8));
        // A relocating DDL moves only the shadow-schema stamp.
        assert!(detector_moved(
            stamp,
            ShadowStamp {
                tables: 9,
                rootpage_sum: 43
            },
            7,
            7
        ));
        // A rename away drops the matched table count.
        assert!(detector_moved(
            stamp,
            ShadowStamp {
                tables: 8,
                rootpage_sum: 42
            },
            7,
            7
        ));
    }

    #[test]
    fn zero_allowance_admits_no_reader_and_keeps_head_core_budget() {
        let mut cursor = ReaderAllowance::new(0);
        assert_eq!(cursor.offer(Some(1)), None);
        let mut readers = Readers::new();
        assert!(readers.take(ReaderShape::NodeExpand).is_none());
        assert!(readers.take(ReaderShape::RerankPoint).is_none());
        assert!(readers.take(ReaderShape::NodeIdentity).is_none());
        assert_eq!(readers.admitted_total(), 0);
        assert_eq!(core_bytes(1_000_000, readers.admitted_total()), 1_000_000);
    }

    #[test]
    fn batch_delivery_passes_a_rowid_only_in_need_rowid_mode() {
        let mut calls: Vec<(usize, u64, Option<u64>)> = Vec::new();
        let mut action = |index: usize, id: u64, rowid: Option<u64>, _vector: StoredVector<'_>| {
            calls.push((index, id, rowid));
            Ok(())
        };
        let data = [0.0f32, 1.0];
        // diskann_core's default loop passes None in vector-only mode, so the
        // combined reader must withhold a resolved identity rowid there too.
        deliver_batch_vector(
            &mut action,
            0,
            7,
            false,
            Some(70),
            StoredVector::Unvalidated(&data),
        )
        .unwrap();
        deliver_batch_vector(
            &mut action,
            1,
            8,
            true,
            Some(80),
            StoredVector::Unvalidated(&data),
        )
        .unwrap();
        deliver_batch_vector(
            &mut action,
            2,
            9,
            false,
            None,
            StoredVector::Unvalidated(&data),
        )
        .unwrap();
        deliver_batch_vector(
            &mut action,
            3,
            10,
            true,
            None,
            StoredVector::Unvalidated(&data),
        )
        .unwrap();
        assert_eq!(
            calls,
            [(0, 7, None), (1, 8, Some(80)), (2, 9, None), (3, 10, None)]
        );
    }

    #[test]
    fn demotion_prefers_the_largest_retained_readers() {
        // Largest first; ties keep shape priority (lower index first).
        assert_eq!(
            demotion_order(&[Some(10), Some(20), None, Some(20), None]),
            vec![1, 3, 0]
        );
        // Aggregate headroom boundary: exactly the headroom is still inside.
        let admitted = 10_000;
        assert!(!demotion_needed(admitted + REPREPARE_HEADROOM, admitted));
        assert!(demotion_needed(admitted + REPREPARE_HEADROOM + 1, admitted));
        // Partial drain restores the admitted envelope.
        let measured = [Some(6_000), Some(6_000), Some(2_000), None, None];
        let mut aggregate: usize = 14_000;
        let mut drained = Vec::new();
        for index in demotion_order(&measured) {
            if aggregate <= admitted {
                break;
            }
            aggregate -= measured[index].unwrap_or(0);
            drained.push(index);
        }
        assert_eq!(drained, vec![0]);
        assert_eq!(aggregate, 8_000);
    }

    #[test]
    fn graph_plan_is_filter_aware_and_never_repeats_a_shape() {
        // D2: the graph plan is minimal. The exact stream reader is never
        // eagerly prepared, projection never plans the point reader, and
        // `NodeExpand` is deferred until the first adjacency miss.
        let plan = graph_reader_plan(&SearchFilter::None, false);
        assert_eq!(
            plan.as_slice(),
            &[ReaderShape::RerankPoint, ReaderShape::NodeIdentity]
        );
        let plan = graph_reader_plan(&SearchFilter::None, true);
        assert_eq!(
            plan.as_slice(),
            &[ReaderShape::RerankPoint, ReaderShape::NodeIdentity],
            "a projected unfiltered query prepares no exact reader at all"
        );
        assert!(!plan.as_slice().contains(&ReaderShape::ExactUnfiltered));
        assert!(!plan.as_slice().contains(&ReaderShape::NodeExpand));
        // The point shape is the rowid-filter fallback; it is planned once.
        let plan = graph_reader_plan(&SearchFilter::Equals(7), true);
        assert_eq!(
            plan.as_slice(),
            &[
                ReaderShape::RerankPoint,
                ReaderShape::NodeIdentity,
                ReaderShape::ExactPoint
            ]
        );
        let ids = RowidSet::from_unsorted_vec(vec![1u64, 2]);
        let plan = graph_reader_plan(&SearchFilter::In(&ids), false);
        assert_eq!(
            plan.as_slice(),
            &[
                ReaderShape::RerankPoint,
                ReaderShape::NodeIdentity,
                ReaderShape::ExactPoint
            ]
        );
        // No plan ever repeats a shape or plans the deferred/lazy readers.
        for filter in [
            SearchFilter::None,
            SearchFilter::Equals(3),
            SearchFilter::In(&ids),
        ] {
            for project in [false, true] {
                let plan = graph_reader_plan(&filter, project);
                let mut seen = HashSet::new();
                for shape in plan.as_slice() {
                    assert!(seen.insert(shape.index()), "shape planned twice");
                    assert_ne!(*shape, ReaderShape::NodeExpand);
                    assert_ne!(*shape, ReaderShape::ExactUnfiltered);
                }
            }
        }
    }

    #[test]
    fn exact_plan_needs_exactly_one_stream_shape_plus_projection() {
        // D2: the exact route is the only place the unfiltered stream reader is
        // eagerly prepared, and projection reuses the point shape.
        assert_eq!(
            exact_reader_plan(&SearchFilter::None, false).as_slice(),
            &[ReaderShape::ExactUnfiltered]
        );
        assert_eq!(
            exact_reader_plan(&SearchFilter::None, true).as_slice(),
            &[ReaderShape::ExactUnfiltered, ReaderShape::ExactPoint]
        );
        let ids = RowidSet::from_unsorted_vec(vec![1u64, 2]);
        assert_eq!(
            exact_reader_plan(&SearchFilter::In(&ids), false).as_slice(),
            &[ReaderShape::ExactPoint]
        );
        assert_eq!(
            exact_reader_plan(&SearchFilter::Equals(3), true).as_slice(),
            &[ReaderShape::ExactPoint]
        );
    }

    // --- resolved-rowid carry (T5) -----------------------------------------

    /// T0-recorded fixed budget constant for the small-budget fixture
    /// (degree=4, build_list_size=4, search_list_size=4, max_visits=4096, dim=2,
    /// 16 published rows; binding shape "filter"). T6 asserts the database-level
    /// carry-on/off outcome at one byte below/at/above this value; the constant
    /// and the pure carry arithmetic are pinned here and never re-derived.
    ///
    /// T8 re-pins it after the compact `RowidSet` filter: the 8-id `IN` list now
    /// charges `16 * 8 = 128 B` of filter storage instead of the `HashSet`'s
    /// `14 * 64 = 896 B`, so the binding "filter" owner drops by exactly `768 B`
    /// (`711_832 - 768 = 711_064`), and the "project" shape now ties it. Measured
    /// on the Debug artifact at `711_063` (rejected) / `711_064` (admitted).
    const T0_SMALL_BUDGET_MIN_ADMITTED_CACHE_BYTES: usize = 711_064;

    /// The T0 small-budget fixture's core workspace floor, computed with the same
    /// formulas the query path uses (no reader measurements involved).
    fn small_budget_fixture_floor() -> usize {
        let options = crate::index_options::DiskAnnOptions::parse(
            "diskann(degree=4,build_list_size=4,search_list_size=4,max_visits=4096)",
        )
        .expect("T0 small-budget options");
        GraphConfig {
            dimension: 2,
            distance: DistanceType::L2,
            max_degree: options.degree,
            construction_l: options.build_list_size,
            search_l: options.search_list_size,
            alpha: options.alpha,
            limits: ResourceLimits {
                max_visits: options.max_visits,
                max_cached_vectors: 2048,
                max_vector_bytes: 64 * 1024 * 1024,
            },
        }
        .workspace_floor(4)
        .expect("T0 small-budget floor")
    }

    #[test]
    fn carry_ring_wraps_and_overwrites_the_oldest_slot() {
        let mut carry = CarryRing::with_capacity(3).unwrap();
        carry.insert(10, Some(100));
        carry.insert(11, Some(110));
        carry.insert(12, None);
        assert_eq!(carry.get(11), Some(Some(110)));
        carry.insert(13, Some(130));
        // The oldest slot is overwritten; the ring never grows past capacity.
        assert_eq!(carry.get(10), None);
        assert_eq!(carry.get(13), Some(Some(130)));
        assert_eq!(carry.get(12), Some(None));
        assert_eq!(carry.slots.len(), 3);
    }

    #[test]
    fn carry_ring_preserves_optional_rowids_and_misses() {
        let mut carry = CarryRing::with_capacity(2).unwrap();
        carry.insert(7, None);
        carry.insert(8, Some(80));
        // Retired nodes and the frozen root resolve to a carried None rowid; that
        // is a hit, not a miss, and must stay distinguishable from one.
        assert_eq!(carry.get(7), Some(None));
        assert_eq!(carry.get(8), Some(Some(80)));
        assert_eq!(carry.get(9), None);
        // A zero-capacity ring is never admitted, but it must not panic.
        let mut empty = CarryRing::with_capacity(0).unwrap();
        empty.insert(1, Some(1));
        assert_eq!(empty.get(1), None);
    }

    #[test]
    fn carry_capacity_and_bytes_follow_the_effective_search_list() {
        for l in [1usize, 4, 10, 100, 65_536] {
            assert_eq!(carry_capacity(l).unwrap(), l + 1);
            assert_eq!(
                carry_bytes(l),
                (l + 1) * CARRY_SLOT_BYTES + CARRY_CONTAINER_BYTES
            );
        }
        // The ring holds one INTEGER id plus an optional INTEGER rowid, and the
        // fixed container slack stays inside the reprepare headroom.
        let slot = CARRY_SLOT_BYTES;
        let container = CARRY_CONTAINER_BYTES;
        assert_eq!(slot, size_of::<(u64, Option<u64>)>());
        assert!(container <= 64);
        assert!(container < REPREPARE_HEADROOM);
        // A capacity that cannot be represented is an error, never a wrap; the
        // byte charge saturates so the offer stays well formed at extremes.
        assert!(carry_capacity(usize::MAX).is_err());
        assert_eq!(
            carry_bytes(usize::MAX),
            usize::MAX
                .saturating_mul(CARRY_SLOT_BYTES)
                .saturating_add(CARRY_CONTAINER_BYTES)
        );
    }

    #[test]
    fn carry_consult_never_populates_and_only_post_processing_populates() {
        let mut carry = Some(CarryRing::with_capacity(1).unwrap());
        assert_eq!(carry_lookup(&carry, 5), None);
        // Setup, traversal, and final-loop callers consult but never populate.
        assert!(!carry_populates(false));
        // Only the post-processing decision read records its resolution.
        assert!(carry_populates(true));
        carry.as_mut().unwrap().insert(5, Some(50));
        assert_eq!(carry_lookup(&carry, 5), Some(Some(50)));
        // A disabled carry is a permanent miss: the caller must read for real.
        assert_eq!(carry_lookup(&None, 5), None);
    }

    #[test]
    fn carry_is_offered_last_and_declines_without_closing_admission() {
        // D6 value order: retired shape, node readers, then the carry.
        let mut cursor = ReaderAllowance::new(10_000);
        assert_eq!(cursor.offer(Some(4_000)), Some(4_000));
        assert_eq!(cursor.offer(Some(5_000)), Some(5_000));
        assert_eq!(cursor.offer_non_closing(Some(1_001)), None);
        assert!(!cursor.closed(), "a carry decline must not close admission");
        assert_eq!(cursor.offer_non_closing(Some(1_000)), Some(1_000));
        assert_eq!(cursor.remaining, 0);
        // A cursor already closed by a reader still declines the carry.
        let mut closed = ReaderAllowance::new(10);
        assert_eq!(closed.offer(Some(11)), None);
        assert!(closed.closed());
        assert_eq!(closed.offer_non_closing(Some(1)), None);
        assert!(closed.closed());
    }

    #[test]
    fn carry_bytes_are_pinned_non_demotable_and_reduce_core_bytes() {
        let head = 1_000_000;
        let carry = carry_bytes(10);
        let mut readers = Readers::new();
        readers.pin(carry);
        assert_eq!(readers.admitted_total(), carry);
        readers.demote_all();
        assert_eq!(
            readers.admitted_total(),
            carry,
            "pinned carry bytes are never demoted"
        );
        assert_eq!(
            core_bytes(head, readers.admitted_total()),
            head - carry - REPREPARE_HEADROOM
        );
        // The retired Vec and the carry share the non-demotable slice.
        let retired = 4_096usize;
        let mut both = Readers::new();
        both.pin(retired);
        both.pin(carry);
        assert_eq!(both.admitted_total(), retired + carry);
        both.demote_all();
        assert_eq!(both.admitted_total(), retired + carry);
    }

    #[test]
    fn carry_admission_keeps_the_core_floor_reserved() {
        // The retired shape, node readers, and carry all consume the same
        // cursor, so the copied core allowance can never drop below the floor
        // the envelope reserved, and one admitted carry always costs exactly its
        // charged bytes.
        let head = 900_000;
        let floor = 500_000;
        let allowance = reader_allowance(head, Some(floor));
        for carry in [0usize, carry_bytes(1), carry_bytes(10), carry_bytes(100)] {
            let readers = allowance.saturating_sub(carry);
            let mut cursor = ReaderAllowance::new(allowance);
            assert_eq!(cursor.offer(Some(readers)), Some(readers));
            assert_eq!(cursor.offer_non_closing(Some(carry)), Some(carry));
            let admitted = readers + carry;
            assert!(admitted <= allowance);
            let core = core_bytes(head, admitted);
            assert_eq!(core, head - admitted - REPREPARE_HEADROOM);
            assert!(
                core >= floor,
                "core allowance fell below the reserved floor"
            );
        }
    }

    #[test]
    fn t0_small_budget_carry_boundary_is_pinned_for_t6() {
        const MIN: usize = T0_SMALL_BUDGET_MIN_ADMITTED_CACHE_BYTES;
        let floor = small_budget_fixture_floor();
        assert!(floor > 0);
        assert!(
            floor < MIN,
            "the fixture's core floor fits inside the recorded minimum budget"
        );
        // The fixture always runs an effective L of 4, so the carry is five
        // slots: a few hundred charged bytes, well below the reprepare headroom.
        let carry = carry_bytes(4);
        assert_eq!(carry, 5 * CARRY_SLOT_BYTES + CARRY_CONTAINER_BYTES);
        assert!(carry < 256);
        assert!(carry < REPREPARE_HEADROOM);
        // Carry-on/carry-off boundary: with a reader set that exactly exhausts
        // the allowance (the meaning of the recorded T0 minimum) the carry is
        // disabled; it is enabled only once the spare envelope covers its whole
        // shape, and the decline never closes admission. The database-level
        // outcome at MIN - 1 / MIN / MIN + 1 is measured in T6 because the
        // owner reserve depends on the runtime RowidSet capacity.
        let readers = 70_000usize;
        let mut off = ReaderAllowance::new(readers);
        assert_eq!(off.offer(Some(readers)), Some(readers));
        assert_eq!(off.offer_non_closing(Some(carry)), None);
        assert!(!off.closed());
        let mut one_short = ReaderAllowance::new(readers + carry - 1);
        assert_eq!(one_short.offer(Some(readers)), Some(readers));
        assert_eq!(one_short.offer_non_closing(Some(carry)), None);
        assert!(!one_short.closed());
        let mut on = ReaderAllowance::new(readers + carry);
        assert_eq!(on.offer(Some(readers)), Some(readers));
        assert_eq!(on.offer_non_closing(Some(carry)), Some(carry));
    }

    // --- Format-6 adjacency, code slabs and top-R collector (D6, D10) -------

    #[test]
    fn maximum_adjacency_workspace_matches_the_owner_term() {
        // The largest legal configuration is degree=10_000 => physical=13_000.
        // The D6 owner adjacency term is unchanged at 24 B per slot: the copied
        // four-byte slot blob, the decoded u32 native id and the u64 traversal id
        // are exactly 16 B, so the term still bounds the whole decode.
        let physical = 13_000usize;
        assert_eq!(physical * 16 + physical * size_of::<u64>(), physical * 24);
        let mut bytes = Vec::new();
        for id in 0..physical as u32 {
            bytes.extend_from_slice(&id.to_le_bytes());
        }
        assert_eq!(bytes.len(), physical * 4);
        let decoded = decode_u32_ids(&bytes, physical, None, physical as u32).unwrap();
        assert_eq!(decoded.len(), physical);
        assert_eq!(decoded.capacity(), physical);
        let mut ids = Vec::new();
        reserve(&mut ids, decoded.len()).unwrap();
        ids.extend(decoded.into_iter().map(u64::from));
        assert_eq!(ids.capacity(), physical);
        assert_eq!(bytes.len(), physical * 4);
        assert_eq!(
            physical * 4 + physical * 4 + ids.capacity() * size_of::<u64>(),
            physical * 16
        );
        assert!(physical * 16 <= physical * 24);
        // The degree bound and the whole-slot envelope still reject a corrupt row.
        assert!(decode_u32_ids(&bytes, physical - 1, None, physical as u32).is_err());
        assert!(
            decode_u32_ids(&bytes[..bytes.len() - 1], physical, None, physical as u32).is_err()
        );
    }

    /// The builder packs each slab with exactly its local ids
    /// [i * vectors_per_slab, (i + 1) * vectors_per_slab) and every payload is
    /// exactly that many raw tagless code bytes.
    #[test]
    fn code_slab_geometry_matches_the_builder_packing() {
        let layout = CodeSlabs {
            stride: 3,
            per_slab: 4,
            population: 10,
            code_slabs: 3,
        };
        assert_eq!(layout.local_range(0), Some((0, 4)));
        assert_eq!(layout.local_range(1), Some((4, 8)));
        assert_eq!(layout.local_range(2), Some((8, 10)));
        assert_eq!(layout.local_range(3), None);
        // v2-tagless: the stored length is exactly slab_vec_count * code_stride.
        assert_eq!(layout.stored_len(0), Some(4 * 3));
        assert_eq!(layout.stored_len(2), Some(2 * 3));
        assert_eq!(layout.stored_len(3), None);
        assert_eq!(layout.slab_of(0), Some(0));
        assert_eq!(layout.slab_of(3), Some(0));
        assert_eq!(layout.slab_of(4), Some(1));
        assert_eq!(layout.slab_of(9), Some(2));
        // The frozen root (local id == population) is not a code slab.
        assert_eq!(layout.slab_of(10), None);
        // A population that exactly fills its slabs keeps the last slab full.
        let exact = CodeSlabs {
            stride: 2,
            per_slab: 5,
            population: 10,
            code_slabs: 2,
        };
        assert_eq!(exact.local_range(1), Some((5, 10)));
        assert_eq!(exact.stored_len(1), Some(5 * 2));
    }

    /// The bounded collector is ordered strictly by `(distance, local id)` and
    /// never keeps more than `R` candidates, so the candidate set can never depend
    /// on delivery order.
    #[test]
    fn top_r_collector_is_bounded_and_tie_breaks_by_local_id() {
        let mut top: Vec<(f32, u32)> = Vec::new();
        for (distance, local) in [(1.0f32, 9u32), (1.0, 3), (0.5, 7), (2.0, 1)] {
            insert_top_r(&mut top, 3, distance, local);
        }
        assert_eq!(top, [(0.5, 7), (1.0, 3), (1.0, 9)]);
        // A worse candidate never displaces the collected set.
        insert_top_r(&mut top, 3, 9.0, 2);
        assert_eq!(top, [(0.5, 7), (1.0, 3), (1.0, 9)]);
        // A better one does, and a repeated local id is never collected twice.
        insert_top_r(&mut top, 3, 0.25, 4);
        insert_top_r(&mut top, 3, 0.1, 4);
        assert_eq!(top, [(0.1, 4), (0.5, 7), (1.0, 3)]);
        // A zero-capacity collector is never populated and never panics.
        let mut empty: Vec<(f32, u32)> = Vec::new();
        insert_top_r(&mut empty, 0, 0.0, 1);
        assert!(empty.is_empty());
        // Even at an oversized R the collector keeps the insertion order rule.
        let mut wide: Vec<(f32, u32)> = Vec::new();
        for local in [3u32, 1, 2] {
            insert_top_r(&mut wide, 10, 1.0, local);
        }
        assert_eq!(wide, [(1.0, 1), (1.0, 2), (1.0, 3)]);
    }

    /// Unfiltered quantized liveness is a pure RAM decision: the root and every
    /// retired bridge are rejected, every other published node is live.
    #[test]
    fn live_hint_is_ram_only_and_excludes_root_and_retired() {
        let generation = Generation {
            generation_id: 1,
            job_id: 1,
            state: 1,
            source_revision: 1,
            source_hash: None,
            config_hash: [0; 32],
            total_count: 5,
            eligible_count: 3,
            root_local_id: Some(5),
            build: DiskAnnBuildParams::from_options(
                &crate::index_options::DiskAnnOptions::default(),
            ),
        };
        let mut bitmap = RetiredBitmap::try_new(16).unwrap();
        for native in [1u32, 3] {
            assert!(bitmap.insert(native));
        }
        let retired = Retired::Admitted {
            bitmap,
            from_cache: false,
        };
        // Live nodes 0, 2 and 4; retired bridges 1 and 3; the root 5.
        assert_eq!(live_hint(&generation, &retired, 0), Some(0));
        assert_eq!(live_hint(&generation, &retired, 1), None);
        assert_eq!(live_hint(&generation, &retired, 2), Some(2));
        assert_eq!(live_hint(&generation, &retired, 3), None);
        assert_eq!(live_hint(&generation, &retired, 4), Some(4));
        assert_eq!(live_hint(&generation, &retired, 5), None);
        // With no retired set every published node below the root is live.
        assert_eq!(live_hint(&generation, &Retired::Empty, 1), Some(1));
        // The unavailable set never reaches a quantized traversal (the whole
        // query takes the three-table fallback instead), and like every other
        // membership probe it never reports a retired native id.
        assert!(!Retired::Unavailable.contains_native(1));
        assert_eq!(live_hint(&generation, &Retired::Unavailable, 1), Some(1));
    }

    /// D10 §3: R is right-sized per quantizer and never exceeds the eligible set.
    #[test]
    fn rerank_capacity_is_right_sized_per_quantizer() {
        // k=10 at L=100: SQ8 reads at most 20, SQ4 at most 30, PQ keeps max(4k, L).
        assert_eq!(
            rerank_capacity(EffectiveQuantizer::Sq8, 10, 100, 5_000),
            Ok(20)
        );
        assert_eq!(
            rerank_capacity(EffectiveQuantizer::Sq4, 10, 100, 5_000),
            Ok(30)
        );
        assert_eq!(
            rerank_capacity(EffectiveQuantizer::Pq, 10, 100, 5_000),
            Ok(100)
        );
        // The floor covers k below the multipliers.
        assert_eq!(
            rerank_capacity(EffectiveQuantizer::Sq8, 3, 4, 5_000),
            Ok(20)
        );
        assert_eq!(
            rerank_capacity(EffectiveQuantizer::Sq4, 3, 4, 5_000),
            Ok(24)
        );
        assert_eq!(rerank_capacity(EffectiveQuantizer::Pq, 3, 4, 5_000), Ok(12));
        // A small population caps R instead of over-admitting it.
        assert_eq!(rerank_capacity(EffectiveQuantizer::Sq8, 10, 100, 7), Ok(7));
        assert_eq!(rerank_capacity(EffectiveQuantizer::Sq4, 10, 100, 7), Ok(7));
        assert_eq!(rerank_capacity(EffectiveQuantizer::Pq, 10, 100, 7), Ok(7));
        // No quantizer means no quantized traversal and no rerank buffer.
        assert_eq!(rerank_capacity(EffectiveQuantizer::None, 10, 100, 7), Ok(0));
        // An unrepresentable product fails closed instead of wrapping.
        assert!(rerank_capacity(EffectiveQuantizer::Sq8, usize::MAX, 100, 7).is_err());
        assert!(rerank_capacity(EffectiveQuantizer::Pq, usize::MAX, 100, 7).is_err());
    }

    /// D10 §2: the memoized bitmap reads each slab at most once, even when the
    /// traversal revisits slabs nonconsecutively.
    #[test]
    fn memoized_slab_bitmap_reads_each_slab_at_most_once() {
        let layout = CodeSlabs {
            stride: 2,
            per_slab: 2,
            population: 8,
            code_slabs: 4,
        };
        let mut memo = SlabMemo::new(4).unwrap();
        let mut reads = 0usize;
        // A deliberately nonconsecutive revisit pattern: 0, 2, 0, 3, 2, 3, 0, 1.
        for slab in [0u32, 2, 0, 3, 2, 3, 0, 1, 1, 0, 3, 2] {
            let index = usize::try_from(slab).unwrap();
            assert_eq!(layout.slab_of(u64::from(slab) * 2).unwrap(), slab);
            if memo.needs_read(index).unwrap() {
                reads += 1;
                memo.mark_loaded(index).unwrap();
            }
        }
        assert_eq!(reads, 4, "one read per slab, zero on every revisit");
        for index in 0..4 {
            assert!(!memo.needs_read(index).unwrap());
        }
        // The empty state is used by every non-memoized source and never reads.
        let empty = SlabMemo::empty();
        assert!(empty.needs_read(0).is_err());
        // Out-of-range indices fail closed instead of panicking.
        let mut memo = SlabMemo::new(1).unwrap();
        assert!(memo.needs_read(1).is_err());
        assert!(memo.mark_loaded(1).is_err());
        assert!(memo.needs_read(0).unwrap());
        memo.mark_loaded(0).unwrap();
        assert!(!memo.needs_read(0).unwrap());
    }

    // --- retirement consistency (C1(ii), D10 row 4, T6') -------------------

    fn assert_corrupt<T: std::fmt::Debug>(result: Result<T>) -> IndexError {
        let error = result.expect_err("expected SQLITE_CORRUPT");
        assert_eq!(error.code, ffi::SQLITE_CORRUPT as i32);
        error
    }

    /// Fast route (D10 row 4, both directions). Snapshot 10, anchored revision 12:
    /// supported post-publish churn carries revisions above the snapshot, so set
    /// membership -- not the revision bound -- separates a booked bridge from an
    /// unbooked tamper.
    #[test]
    fn fast_retirement_requires_exact_membership_symmetry() {
        const SNAPSHOT: u64 = 10;
        const REVISION: u64 = 12;
        // Control: live rows and a correctly booked bridge, including one retired
        // after the frozen snapshot (supported post-publish churn).
        assert_eq!(
            fast_retirement_state(3, None, false, SNAPSHOT, REVISION).unwrap(),
            NodeState::Live
        );
        assert_eq!(
            fast_retirement_state(3, Some(SNAPSHOT + 1), true, SNAPSHOT, REVISION).unwrap(),
            NodeState::Deleted
        );
        assert_eq!(
            fast_retirement_state(3, Some(4), true, SNAPSHOT, REVISION).unwrap(),
            NodeState::Deleted
        );
        // Retire direction: a revision present while the entry is NOT in the set is
        // corruption -- one rule covering both the <= source_revision edit (4) and
        // the > source_revision edits (11, 12).
        for retired in [Some(4u64), Some(SNAPSHOT + 1), Some(REVISION)] {
            let error =
                assert_corrupt(fast_retirement_state(3, retired, false, SNAPSHOT, REVISION));
            assert!(error
                .message
                .contains("retirement bookkeeping disagreement"));
        }
        // Un-retire direction: a set member whose revision was cleared.
        let error = assert_corrupt(fast_retirement_state(3, None, true, SNAPSHOT, REVISION));
        assert!(error
            .message
            .contains("retirement bookkeeping disagreement"));
        // Interval validation runs first and includes set members: creation outside
        // the snapshot, ordering, and revisions beyond the anchored metadata
        // revision fail before membership decides.
        for (created, retired) in [
            (0u64, None),
            (SNAPSHOT + 1, None),
            (3, Some(3)),
            (3, Some(REVISION + 1)),
        ] {
            assert_corrupt(fast_retirement_state(
                created, retired, true, SNAPSHOT, REVISION,
            ));
            assert_corrupt(fast_retirement_state(
                created, retired, false, SNAPSHOT, REVISION,
            ));
        }
    }

    /// Fallback route keeps HEAD's exact classify asymmetry: intervals first, then
    /// current membership; no revision is required on the non-current side.
    #[test]
    fn fallback_retirement_keeps_head_classify_asymmetry() {
        const SNAPSHOT: u64 = 10;
        const REVISION: u64 = 12;
        // Live control.
        assert_eq!(
            fallback_retirement_state(3, None, true, SNAPSHOT, REVISION).unwrap(),
            NodeState::Live
        );
        // A still-current entry carrying ANY retirement revision is corruption.
        for retired in [Some(4u64), Some(SNAPSHOT + 1), Some(REVISION)] {
            let error = assert_corrupt(fallback_retirement_state(
                3, retired, true, SNAPSHOT, REVISION,
            ));
            assert!(error.message.contains("current graph entry is retired"));
        }
        // Non-current entries are Deleted bridges: a shadow-deleted current row
        // without a revision is excluded, not corruption (D10 row 3), so no
        // revision is required on this side.
        assert_eq!(
            fallback_retirement_state(3, None, false, SNAPSHOT, REVISION).unwrap(),
            NodeState::Deleted
        );
        assert_eq!(
            fallback_retirement_state(3, Some(SNAPSHOT + 1), false, SNAPSHOT, REVISION).unwrap(),
            NodeState::Deleted
        );
        // A present revision is still interval-validated on the non-current side.
        for retired in [Some(0u64), Some(3), Some(REVISION + 1)] {
            let error = assert_corrupt(fallback_retirement_state(
                3, retired, false, SNAPSHOT, REVISION,
            ));
            assert!(error.message.contains("immutable interval invalid"));
        }
        // Creation must lie inside the frozen snapshot on both sides.
        for current in [true, false] {
            assert_corrupt(fallback_retirement_state(
                0, None, current, SNAPSHOT, REVISION,
            ));
            assert_corrupt(fallback_retirement_state(
                SNAPSHOT + 1,
                None,
                current,
                SNAPSHOT,
                REVISION,
            ));
        }
    }

    /// Exact/projection routes restore HEAD's eligible_identity interval checks.
    #[test]
    fn exact_routes_require_unretired_entries_inside_the_snapshot() {
        const SNAPSHOT: u64 = 10;
        for created in [1u64, 5, SNAPSHOT] {
            assert!(eligible_entry_interval(created, true, SNAPSHOT));
        }
        // Creation outside the frozen snapshot is corruption, never exclusion.
        for created in [0u64, SNAPSHOT + 1, u64::MAX] {
            assert!(!eligible_entry_interval(created, true, SNAPSHOT));
        }
        // A retired entry can never be served by an exact/projection shape.
        for created in [1u64, SNAPSHOT] {
            assert!(!eligible_entry_interval(created, false, SNAPSHOT));
        }
        assert!(!eligible_entry_interval(0, false, SNAPSHOT));
        // Exact-shape note (T6'): the SQL-level route split for the un-retire
        // variant B (ExactPoint serves; ExactUnfiltered fails its population /
        // eligible_count guard exactly as HEAD) is pinned by the Python suite,
        // because this crate never opens a SQLite connection from a unit test.
        // This predicate is the shared rule both exact shapes apply per row.
    }

    /// The restored retirement checks read fixed column positions, so pin the SQL
    /// shapes: the exact/projection plan joins `entries` unconditionally (both
    /// `vector = true` and `internal_id`'s `vector = false`) and projects the
    /// interval columns in the same order; the fallback projects the entries
    /// interval and current columns before the `n.vector IS NULL` role flag.
    #[test]
    fn scored_row_sql_shapes_pin_the_restored_retirement_columns() {
        let names = test_storage_names();
        for vector in [false, true] {
            for point in [false, true] {
                let sql = exact_sql_for(&names, 8, point, vector);
                assert!(sql.contains("LEFT JOIN v_diskann_entries e ON e.entry_id=n.entry_id"));
                assert!(sql.contains(
                    "SELECT n.native_local_id,n.entry_id,n.public_rowid,e.created_revision,e.retired_revision,c.public_rowid"
                ));
                assert_eq!(sql.contains("e.vector"), vector);
                assert_eq!(sql.contains(" AND c.public_rowid=?2"), point);
            }
        }
        let identity = fallback_sql_for(&names, 8, false);
        let payload = fallback_sql_for(&names, 8, true);
        for sql in [&identity, &payload] {
            assert!(sql.contains(
                "e.public_rowid,e.created_revision,e.retired_revision,c.entry_id,(n.vector IS NULL)"
            ));
        }
        assert!(payload.contains("CASE WHEN n.state=2 THEN n.vector ELSE e.vector END"));
        assert!(!identity.contains("CASE WHEN"));
    }

    /// Format 6 addresses every point read by the packed `node_key` and keeps the
    /// unfiltered exact stream on a packed generation range, so the plans stay
    /// `SEARCH ... USING INTEGER PRIMARY KEY` with no ORDER BY sorter.
    #[test]
    fn format6_reader_sql_shapes_pin_the_packed_node_key() {
        let names = test_storage_names();
        // Every single-row shape binds exactly the packed node key.
        let identity = node_identity_sql_for(&names);
        assert!(identity.contains("WHERE node_key=?1"), "{identity}");
        assert!(!identity.contains("native_local_id"));
        let root = root_score_sql_for(&names, 8);
        assert!(root.contains("WHERE node_key=?1"), "{root}");
        assert!(root.contains("length(vector)=8"));
        // Format 6 neighbours are four-byte slots: a physical degree of 41 caps
        // the row at 164 bytes, the same bound the schema CHECK enforces.
        let node_expand = node_expand_sql_for(&names, 41).expect("neighbor shape");
        assert!(node_expand.contains("WHERE node_key=?1"), "{node_expand}");
        assert!(
            node_expand.contains("length(neighbors)<=164"),
            "{node_expand}"
        );
        // The vector column is never projected by the expansion shape.
        assert!(!node_expand.contains("vector"));
        // RerankPoint joins the canonical entries row and the current row that
        // serves the published public rowid, and still keys on one node.
        let rerank = rerank_point_sql_for(&names, 8);
        assert!(rerank.contains("LEFT JOIN v_diskann_current c ON c.public_rowid=n.public_rowid"));
        assert!(rerank.contains("c.entry_id"));
        assert!(rerank.ends_with("WHERE n.node_key=?1"));
        assert!(!rerank.contains("generation_id"));
        // The interval columns keep their positional order (created, retired).
        assert!(rerank.contains("e.created_revision,e.retired_revision"));
        // The unfiltered exact stream is one packed range seek with the ordering
        // the INTEGER PRIMARY KEY already provides.
        let stream = exact_sql_for(&names, 8, false, true);
        assert!(
            stream.contains("WHERE n.node_key BETWEEN ?1 AND ?2 AND n.state=0 ORDER BY n.node_key")
        );
        assert!(!stream.contains("generation_id=?1"));
        // The point shape keeps the indexed generation/current probe.
        let point = exact_sql_for(&names, 8, true, true);
        assert!(point.contains("WHERE n.generation_id=?1 AND n.state=0 AND c.public_rowid=?2"));
        assert!(!point.contains("BETWEEN"));
        // The three-table fallback also binds one packed node key.
        for vector in [false, true] {
            let fallback = fallback_sql_for(&names, 8, vector);
            assert!(fallback.contains("WHERE n.node_key=?1"));
            assert!(!fallback.contains("native_local_id"));
        }
    }

    fn test_storage_names() -> StorageNames {
        StorageNames {
            schema: "main".to_owned(),
            table: "v".to_owned(),
            meta: "v_diskann_meta".to_owned(),
            entries: "v_diskann_entries".to_owned(),
            current: "v_diskann_current".to_owned(),
            generations: "v_diskann_generations".to_owned(),
            graph_nodes: "v_diskann_graph_nodes".to_owned(),
            generation_codes: "v_diskann_generation_codes".to_owned(),
            generation_retired: "v_diskann_generation_retired".to_owned(),
            jobs: "v_diskann_jobs".to_owned(),
            snapshot_map: "v_diskann_snapshot_map".to_owned(),
            txn: "v_diskann_txn".to_owned(),
        }
    }

    // --- retired-set bitmap bound -------------------------------------------

    /// The dense bitmap rejects an out-of-range native id and a duplicate
    /// mapping in O(1), so the loader can never materialize more than the
    /// admitted population even under a reentrant count-preserving rewrite.
    #[test]
    fn retired_bitmap_rejects_out_of_range_and_duplicate_native_ids() {
        const ADMITTED: usize = 3;
        let mut bitmap = RetiredBitmap::try_new(ADMITTED as u32).unwrap();
        for native in [2u32, 0, 1] {
            assert!(bitmap.insert(native));
            assert!(bitmap.contains_native(native));
        }
        assert_eq!(bitmap.count(), ADMITTED as u64);
        // A fourth distinct native id is outside the admitted population.
        assert!(!bitmap.insert(ADMITTED as u32));
        // A swapped retirement mapping onto the same published node is rejected.
        assert!(!bitmap.insert(1));
        assert_eq!(bitmap.count(), ADMITTED as u64);
        // The estimated bytes are constant in churn percentage.
        assert_eq!(
            RetiredBitmap::estimated_bytes(ADMITTED as u64).unwrap(),
            8 + size_of::<RetiredBitmap>()
        );
    }

    // --- reprepare-gated MEMUSED sampling (Phase-1 T1) ----------------------

    /// A reader is re-measured only when its REPREPARE counter moved, and a
    /// fresh measurement raises the high water mark used by demotion.
    #[test]
    fn read_sample_is_gated_by_the_reprepare_counter_and_raises_the_high_water() {
        let shape = ReaderShape::NodeExpand;
        let index = shape.index();
        // The never-measured sentinel always samples once; an unchanged counter
        // never re-samples.
        assert!(!should_remeasure(i32::MIN, i32::MIN));
        assert!(should_remeasure(i32::MIN, 0));
        assert!(!should_remeasure(3, 3));
        assert!(should_remeasure(3, 4));

        let mut readers = Readers::new();
        readers.measurements[index] = Some(1_000);
        readers.reprepares[index] = 0;
        readers.retained_total = 1_000;
        readers.high_water = 1_000;
        // Stable counter: zero re-measures, so the sample closure never runs.
        readers.apply_read_sample(shape, 0, || {
            panic!("an unreprepared reader must never be re-measured")
        });
        assert_eq!(readers.measurements[index], Some(1_000));
        assert_eq!(readers.high_water, 1_000);

        // One transparent reprepare: exactly one re-measure, new high water.
        let mut samples = 0;
        readers.apply_read_sample(shape, 1, || {
            samples += 1;
            Some(2_500)
        });
        assert_eq!(samples, 1);
        assert_eq!(readers.measurements[index], Some(2_500));
        assert_eq!(readers.reprepares[index], 1);
        assert_eq!(readers.high_water, 2_500);
        // The admission sum stays the admission sum, not the new measurement.
        assert_eq!(readers.retained_total, 1_000);
        assert_eq!(readers.admitted_total(), 1_000);
    }

    /// An unavailable re-measure demotes the shape instead of keeping a stale
    /// measurement.
    #[test]
    fn unavailable_read_sample_finalizes_the_shape_and_clears_its_sentinel() {
        let shape = ReaderShape::RerankPoint;
        let index = shape.index();
        let mut readers = Readers::new();
        readers.measurements[index] = Some(4_096);
        readers.reprepares[index] = 2;
        readers.retained_total = 4_096;
        readers.high_water = 4_096;
        let mut samples = 0;
        readers.apply_read_sample(shape, 3, || {
            samples += 1;
            None
        });
        assert_eq!(samples, 1);
        // The shape returns to the scalar prepare/finalize path.
        assert_eq!(readers.measurements[index], None);
        assert_eq!(readers.reprepares[index], i32::MIN);
        assert_eq!(readers.aggregate(), 0);
    }

    /// The Debug demotion hook still demotes when no reprepare happened.
    #[test]
    fn force_demote_still_demotes_when_the_reprepare_counter_is_stable() {
        let mut readers = Readers::new();
        let first = ReaderShape::NodeExpand.index();
        let second = ReaderShape::NodeIdentity.index();
        for index in [first, second] {
            readers.measurements[index] = Some(2_048);
            readers.reprepares[index] = 5;
        }
        readers.retained_total = 4_096;
        readers.high_water = 4_096;
        readers.arm_force_demote(true);
        readers.apply_read_sample(ReaderShape::NodeExpand, 5, || {
            panic!("an unreprepared reader must never be re-measured")
        });
        assert!(!readers.force_demote);
        assert_eq!(readers.measurements, [None; READER_SHAPES]);
        assert_eq!(readers.reprepares, [i32::MIN; READER_SHAPES]);
        assert_eq!(readers.high_water, 0);
        assert_eq!(readers.aggregate(), 0);
    }

    /// A reprepared reader that outgrows the envelope by more than the reprepare
    /// headroom is demoted largest-first, exactly like an admission overshoot.
    #[test]
    fn reprepared_growth_beyond_the_envelope_demotes_the_largest_reader() {
        let mut readers = Readers::new();
        let grown = ReaderShape::NodeExpand.index();
        let kept = ReaderShape::NodeIdentity.index();
        readers.measurements[grown] = Some(10_000);
        readers.measurements[kept] = Some(10_000);
        readers.reprepares[grown] = 0;
        readers.reprepares[kept] = 0;
        readers.retained_total = 20_000;
        readers.high_water = 20_000;
        readers.apply_read_sample(ReaderShape::NodeExpand, 1, || Some(40_000));
        // aggregate 50_000 > 20_000 + REPREPARE_HEADROOM: the grown reader goes.
        assert_eq!(readers.measurements[grown], None);
        assert_eq!(readers.reprepares[grown], i32::MIN);
        assert_eq!(readers.measurements[kept], Some(10_000));
        assert_eq!(readers.high_water, 10_000);
    }

    /// Format 6 binds all ten shadow tables in one prepared stamp statement.
    #[test]
    fn shadow_stamp_sql_binds_the_ten_shadow_tables_once() {
        let names = test_storage_names();
        let bases = names.shadow_bases();
        assert_eq!(bases.len(), 10, "Format 6 has ten shadow tables");
        assert!(bases.contains(&"v_diskann_generation_codes".to_owned()));
        let sql = shadow_stamp_sql(&names).expect("shadow stamp SQL");
        assert!(sql.contains("FROM \"main\".\"sqlite_schema\""), "{sql}");
        assert!(
            sql.contains("WHERE type='table' AND name COLLATE NOCASE IN ("),
            "{sql}"
        );
        // Exactly one placeholder per shadow base, numbered 1..=10.
        assert_eq!(sql.matches('?').count(), bases.len());
        for index in 1..=bases.len() {
            assert!(
                sql.contains(&format!("?{index}")),
                "missing ?{index}: {sql}"
            );
        }
        assert!(!sql.contains("?11"), "{sql}");
    }

    /// The guard owns its stamp statement (no `Copy`/`Clone`), so every path has
    /// to finalize it exactly once and verification never recompiles ten names.
    #[test]
    fn mutation_guard_owns_a_finalizable_ten_table_stamp_statement() {
        // The per-read stamp this replaced had no drop glue; an owned prepared
        // statement always does, so a regression to a copied stamp is visible.
        assert!(std::mem::needs_drop::<MutationGuard>());
        // A Format-5 guard matched nine tables; Format 6 must match ten.
        assert_eq!(test_storage_names().shadow_bases().len(), 10);
    }

    // --- Phase 3 bounded navigation cache (T3) ------------------------------

    /// Serializes the tests that assert process-wide navigation-cache counters.
    static NAV_COUNTER_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

    /// The canonical key every navigation-cache test tags its entry with.
    fn nav_key(generation_id: u64) -> CacheKey {
        CacheKey {
            instance_id: [0x51; 16],
            generation_id,
            source_revision: 3,
            source_hash: [0x52; 32],
            config_hash: [0x53; 32],
            total_count: 16,
            root_local_id: 16,
            total_changes: 9,
            shadow_stamp: ShadowStamp {
                tables: 10,
                rootpage_sum: 4_242,
            },
            data_version: 5,
            schema_version: 6,
            retired_count: 0,
        }
    }

    /// A PQ header whose geometry matches [pq_layout] and [pq_cached_params].
    fn pq_header() -> CodeHeader {
        CodeHeader {
            effective_kind: EffectiveQuantizer::Pq,
            metric: BuildMetric::L2Squared,
            dim: 8,
            population: 16,
            code_stride: 2,
            vectors_per_slab: 4,
            param_chunks: 1,
            code_slabs: 4,
            pq_chunks_m: 2,
            pq_centers_k: 8,
            param_total_bytes: 4 * 3 + 4 * 8 * 8,
            params_hash64: 0,
            codes_hash64: 0,
        }
    }

    fn pq_layout() -> CodeSlabs {
        CodeSlabs {
            stride: 2,
            per_slab: 4,
            population: 16,
            code_slabs: 4,
        }
    }

    /// Parsed PQ parameters with the same geometry as [pq_header].
    fn pq_cached_params() -> CachedQuantParams {
        CachedQuantParams::Pq {
            header: pq_header(),
            metric: BuildMetric::L2Squared,
            offsets: vec![0, 2],
            pivots: vec![0.0; 8 * 8],
            root_code: vec![0u8; 2],
        }
    }

    fn quantized_cache(key: CacheKey) -> NavCache {
        NavCache::new_quantized(key, pq_header(), 1, pq_layout(), pq_cached_params())
    }

    /// The per-query bytes a quantized entry must leave inside the surplus.
    fn pq_query_fixed() -> usize {
        quant_lut_bytes(&pq_header())
            .unwrap()
            .saturating_add(top_r_bytes(16).unwrap())
            .saturating_add(STREAMING_RETAINED_BYTES)
    }

    #[test]
    fn warm_hit_requires_an_exact_key_and_mode_match() {
        let key = nav_key(7);
        let entry = quantized_cache(key);
        assert!(nav_cache_matches(&entry, &key, false));
        // A moved component of any kind forces a cold path.
        let mut moved = key;
        moved.total_changes += 1;
        assert!(!nav_cache_matches(&entry, &moved, false));
        let mut moved = key;
        moved.data_version += 1;
        assert!(!nav_cache_matches(&entry, &moved, false));
        let mut moved = key;
        moved.schema_version += 1;
        assert!(!nav_cache_matches(&entry, &moved, false));
        let mut moved = key;
        moved.shadow_stamp.rootpage_sum += 1;
        assert!(!nav_cache_matches(&entry, &moved, false));
        let mut moved = key;
        moved.root_local_id += 1;
        assert!(!nav_cache_matches(&entry, &moved, false));
        // A quantization=none table can never serve a quantized entry, while an
        // adjacency-only entry serves both table modes.
        assert!(!nav_cache_matches(&entry, &key, true));
        let adjacency = NavCache::new_unquantized(key);
        assert!(nav_cache_matches(&adjacency, &key, true));
        assert!(nav_cache_matches(&adjacency, &key, false));
    }

    #[test]
    fn warm_entry_serves_only_inside_the_quantized_ceiling() {
        let key = nav_key(7);
        let fixed = pq_query_fixed();
        // R is right-sized per quantizer and capped at the eligible population.
        let mut taken = Some(quantized_cache(key));
        let (nav_cap, r_cap) = warm_entry(
            &mut taken,
            &key,
            false,
            fixed.saturating_add(4_096),
            10,
            100,
            16,
        )
        .unwrap()
        .expect("the key and ceiling hold");
        assert_eq!(nav_cap, 4_096);
        assert_eq!(r_cap, 16);
        // The caller keeps the entry, so the graph can own it.
        assert!(taken.is_some());
        // A missing entry is the cold path, never an error.
        let mut empty: Option<NavCache> = None;
        assert!(warm_entry(&mut empty, &key, false, 1 << 20, 10, 100, 16)
            .unwrap()
            .is_none());
        // An adjacency-only entry keeps the whole surplus as its ceiling.
        let mut adjacency = Some(NavCache::new_unquantized(key));
        let (cap, r) = warm_entry(&mut adjacency, &key, true, 12_345, 10, 100, 16)
            .unwrap()
            .expect("adjacency-only entry");
        assert_eq!((cap, r), (12_345, 0));
    }

    #[test]
    fn tighter_budget_shrinks_a_warm_entry_and_drops_it_when_base_does_not_fit() {
        let key = nav_key(7);
        let fixed = pq_query_fixed();
        let mut probe = quantized_cache(key);
        assert!(probe.try_insert_slab(0, &[0x11; 64], usize::MAX));
        let base = probe.base_bytes();
        // Room to spare: the entry serves with its slab intact.
        let mut taken = Some(quantized_cache(key));
        assert!(taken
            .as_mut()
            .unwrap()
            .try_insert_slab(0, &[0x11; 64], usize::MAX));
        assert!(warm_entry(
            &mut taken,
            &key,
            false,
            fixed.saturating_add(base).saturating_add(4_096),
            10,
            100,
            16
        )
        .unwrap()
        .is_some());
        assert!(taken.as_ref().unwrap().get_slab(0).is_some());
        // A ceiling one byte above the base trims the newest slab instead of
        // rejecting the entry, and the trimmed entry still fits.
        let mut taken = Some(quantized_cache(key));
        assert!(taken
            .as_mut()
            .unwrap()
            .try_insert_slab(0, &[0x11; 64], usize::MAX));
        let warm = warm_entry(
            &mut taken,
            &key,
            false,
            fixed.saturating_add(base).saturating_add(1),
            10,
            100,
            16,
        )
        .unwrap();
        assert!(warm.is_some(), "a trimmable entry still serves");
        let entry = taken.as_ref().expect("the warm entry survives");
        assert!(entry.retained_bytes() <= base.saturating_add(1));
        assert!(entry.get_slab(0).is_none(), "the newest slab is the victim");
        // A ceiling below the base cannot represent this entry at all.
        let mut taken = Some(quantized_cache(key));
        assert!(warm_entry(
            &mut taken,
            &key,
            false,
            fixed.saturating_add(base).saturating_sub(1),
            10,
            100,
            16
        )
        .unwrap()
        .is_none());
        assert!(taken.is_some(), "the caller owns the release");
    }

    #[test]
    fn nav_cache_gate_needs_surplus_a_lease_and_a_non_write_transaction() {
        // SQLITE_TXN_NONE and SQLITE_TXN_READ are the only acceptable states.
        assert!(nav_cache_allowed(Some(100), 200, false, true, 0));
        assert!(nav_cache_allowed(Some(100), 200, false, true, 1));
        // SQLITE_TXN_WRITE excludes an uncommitted write transaction, and any
        // negative/unknown state fails closed the same way.
        assert!(!nav_cache_allowed(Some(100), 200, false, true, 2));
        assert!(!nav_cache_allowed(Some(100), 200, false, true, -1));
        // No surplus over the floor: zero pragma prepares (PARTIAL_ADMISSION).
        assert!(!nav_cache_allowed(Some(100), 100, false, true, 0));
        assert!(!nav_cache_allowed(Some(100), 99, false, true, 1));
        // No floor at all, the Debug hook, and a nested call each decline.
        assert!(!nav_cache_allowed(None, 200, false, true, 0));
        assert!(!nav_cache_allowed(Some(100), 200, true, true, 0));
        assert!(!nav_cache_allowed(Some(100), 200, false, false, 0));
    }

    #[test]
    fn pragma_auth_degrades_and_every_other_status_propagates() {
        assert_eq!(pragma_value(Ok(7)).unwrap(), Some(7));
        // The primary SQLITE_AUTH degrades to "cache off", including an extended
        // code whose low byte is SQLITE_AUTH.
        let denied = IndexError::with_code(ffi::SQLITE_AUTH as i32, "denied");
        assert!(pragma_value(Err(denied)).is_ok_and(|value| value.is_none()));
        let extended = IndexError::with_code(ffi::SQLITE_AUTH as i32 | (1 << 8), "extended denial");
        assert!(pragma_value(Err(extended)).is_ok_and(|value| value.is_none()));
        // Every other status propagates verbatim.
        for code in [
            ffi::SQLITE_INTERRUPT,
            ffi::SQLITE_NOMEM,
            ffi::SQLITE_IOERR,
            ffi::SQLITE_CORRUPT,
        ] {
            let error = IndexError::with_code(code as i32, "boom");
            let propagated = pragma_value(Err(error)).expect_err("must not degrade");
            assert_eq!(propagated.code, code as i32);
        }
    }

    #[test]
    fn failed_or_unverified_operations_drop_the_claimed_entry() {
        let _guard = NAV_COUNTER_LOCK
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        instrumentation::reset_nav_cache_counters();
        // A claim released without verification records the eviction and leaves
        // the retained-byte gauge at zero.
        finish_nav_cache(None, Some(quantized_cache(nav_key(7))), false);
        assert_eq!(instrumentation::vectorlite_test_nav_cache_evictions(), 1);
        assert_eq!(instrumentation::vectorlite_test_nav_cache_bytes(), 0);
        // Nothing claimed: nothing recorded.
        finish_nav_cache(None, None, false);
        assert_eq!(instrumentation::vectorlite_test_nav_cache_evictions(), 1);
        // A verified operation with no lease cannot commit either.
        finish_nav_cache(None, Some(NavCache::new_unquantized(nav_key(8))), true);
        assert_eq!(instrumentation::vectorlite_test_nav_cache_evictions(), 2);
        assert_eq!(instrumentation::vectorlite_test_nav_cache_bytes(), 0);
        instrumentation::reset_nav_cache_counters();
    }

    // --- a92e8bb audit fixes (T8) -------------------------------------------

    /// a92e8bb audit fix (A): a warm churned commit restores the leased bitmap
    /// and commits the entry at `surplus + retired_reserved`.
    #[test]
    fn warm_churned_commit_keeps_the_whole_entry_after_put_retired() {
        let key = nav_key(7);
        let slab = [0x11u8; 4 * 1024];
        let mut probe = quantized_cache(key);
        assert!(probe.try_insert_slab(0, &slab, usize::MAX));
        assert!(probe.try_insert_slab(1, &slab, usize::MAX));
        // The cache-only ceiling its slabs were admitted against: the leased
        // bitmap is already excluded through `graph_core_bytes()`.
        let surplus = probe.retained_bytes();
        let retired_bytes = RetiredBitmap::estimated_bytes(16).unwrap();
        let cap = nav_commit_ceiling(surplus, retired_bytes);
        assert_eq!(cap, surplus + retired_bytes);

        let mut cache = quantized_cache(key);
        assert!(cache.try_insert_slab(0, &slab, usize::MAX));
        assert!(cache.try_insert_slab(1, &slab, usize::MAX));
        assert!(cache.shrink_to(surplus));
        let mut bitmap = RetiredBitmap::try_new(16).unwrap();
        assert!(bitmap.insert(3));
        assert_eq!(bitmap.retained_bytes(), retired_bytes);
        cache.put_retired(bitmap);
        assert_eq!(cache.retained_bytes(), surplus + retired_bytes);
        // The commit ceiling admits the restored entry unchanged: the bitmap and
        // both slabs survive with zero spurious shrink.
        assert!(cache.shrink_to(cap));
        assert_eq!(cache.retired_bytes(), retired_bytes);
        assert!(cache.get_slab(0).is_some());
        assert!(cache.get_slab(1).is_some());

        // The pre-fix ceiling (`surplus` alone) evicts the newest slab instead.
        let mut buggy = quantized_cache(key);
        assert!(buggy.try_insert_slab(0, &slab, usize::MAX));
        assert!(buggy.try_insert_slab(1, &slab, usize::MAX));
        assert!(buggy.shrink_to(surplus));
        let mut bitmap = RetiredBitmap::try_new(16).unwrap();
        assert!(bitmap.insert(3));
        buggy.put_retired(bitmap);
        assert!(buggy.shrink_to(surplus));
        assert!(
            buggy.get_slab(1).is_none(),
            "the pre-fix ceiling shrinks the entry it just restored"
        );
        assert_eq!(buggy.retired_bytes(), retired_bytes);
    }

    /// a92e8bb audit fix (B): the exact route reserves its whole reader
    /// allowance plus the headroom before any reader or root statement exists.
    #[test]
    fn exact_route_reserves_its_envelope_before_reading_the_root() {
        let slab = [0x22u8; 4 * 1024];
        // A wide budget leaves the whole 256 KiB statement allowance, so the
        // survivor keeps only `head - allowance - headroom` before admission.
        let head = 300 * 1024;
        let allowance = reader_allowance(head, None);
        assert_eq!(allowance, MAX_READER_BYTES);
        let pre_reader_cap = exact_pre_reader_cap(head, allowance);
        assert_eq!(pre_reader_cap, head - MAX_READER_BYTES - REPREPARE_HEADROOM);
        let mut taken = Some(quantized_cache(nav_key(7)));
        let entry = taken.as_mut().unwrap();
        for id in 0..8 {
            assert!(entry.try_insert_slab(id, &slab, usize::MAX));
        }
        assert!(entry.retained_bytes() > pre_reader_cap);
        keep_nav_cache_inside(&mut taken, pre_reader_cap);
        let survivor = taken
            .as_ref()
            .expect("a wide budget keeps a shrunk survivor");
        assert!(survivor.retained_bytes() <= pre_reader_cap);
        // The reader admission and the root statement that follow both fit the
        // same head, so `read_root()` never overlaps retained cache bytes.
        assert!(survivor.retained_bytes() + allowance + REPREPARE_HEADROOM <= head);

        // A tight budget leaves exactly the allowance and the headroom: the
        // pre-reader ceiling is zero and the entry is evicted before the read.
        let tight_head = REPREPARE_HEADROOM + MAX_READER_BYTES;
        let tight_allowance = reader_allowance(tight_head, None);
        assert_eq!(tight_allowance, MAX_READER_BYTES);
        assert_eq!(exact_pre_reader_cap(tight_head, tight_allowance), 0);
        let mut tight = Some(quantized_cache(nav_key(7)));
        assert!(tight
            .as_mut()
            .unwrap()
            .try_insert_slab(0, &slab, usize::MAX));
        keep_nav_cache_inside(&mut tight, 0);
        assert!(tight.is_none(), "a zero ceiling evicts the entry");

        // The final cap uses the statements actually admitted, so a partially
        // used envelope may keep more of the entry than the pre-shrink allowed.
        let live = 4 * 1024;
        let final_cap = exact_nav_cache_cap(head, allowance, live);
        assert_eq!(final_cap, pre_reader_cap);
        assert!(final_cap > 0);
        let mut kept = Some(quantized_cache(nav_key(7)));
        let entry = kept.as_mut().unwrap();
        assert!(entry.try_insert_slab(0, &slab, usize::MAX));
        assert!(entry.try_insert_slab(1, &slab, usize::MAX));
        keep_nav_cache_inside(&mut kept, final_cap);
        assert!(kept.is_some());
    }

    /// a92e8bb audit fix (B): the source order inside the exact branch is
    /// pre-shrink, reader admission/trim, final shrink/evict, then `read_root`.
    #[test]
    fn exact_route_source_orders_the_root_read_after_the_shrink() {
        let source = include_str!("query.rs");
        let exact = source
            .find("let mut results = if exact_route {")
            .expect("the exact branch");
        let rest = &source[exact..];
        let pre = rest.find("exact_pre_reader_cap").expect("pre-shrink");
        let trim = rest
            .find("trim_to_cap_with_leased")
            .expect("stale-slot trim");
        let keep = rest
            .find("keep_nav_cache_inside(&mut taken, exact_nav_cap)")
            .expect("final shrink");
        let root = rest
            .find("let _root_payload = read_root_node(")
            .expect("root read");
        assert!(pre < trim, "the pre-shrink precedes the stale-slot trim");
        assert!(trim < keep, "the trim precedes the final shrink");
        assert!(
            keep < root,
            "the survivor is shrunk or evicted before the root is read"
        );
    }

    #[test]
    fn filtered_in_exact_iteration_is_deterministic_and_ascending() {
        // `PublishedGraph::exact` walks `for &rowid in *ids`; two sets built from
        // different SQLite list orders visit the same ascending sequence.
        let first = RowidSet::from_unsorted_vec(vec![9u64, 2, 5, 2]);
        let second = RowidSet::from_unsorted_vec(vec![5, 9, 2]);
        assert_eq!(first.as_slice(), second.as_slice());
        for set in [&first, &second] {
            let filter = SearchFilter::In(set);
            let mut visited = Vec::new();
            if let SearchFilter::In(ids) = &filter {
                for &rowid in *ids {
                    visited.push(rowid);
                }
            }
            assert_eq!(visited, vec![2, 5, 9]);
        }
    }

    // --- retained query statements & lazy projection (Phase 4 T3) -----------

    /// Serializes the tests that assert process-wide retained-statement
    /// counters. The Debug counters are shared by the whole test binary.
    static QUERY_STMT_COUNTER_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

    fn query_stmt_counter_lock() -> std::sync::MutexGuard<'static, ()> {
        QUERY_STMT_COUNTER_LOCK
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
    }

    /// One lazy projection state with no cached row and no admitted projection.
    fn lazy_fixture(remaining_visits: usize) -> LazyProjection {
        LazyProjection {
            generation_id: 4,
            build: DiskAnnBuildParams::from_options(
                &crate::index_options::DiskAnnOptions::default(),
            ),
            source_revision: 9,
            total_count: 32,
            eligible_count: 30,
            root_local_id: Some(31),
            changes_stamp: 11,
            shadow_stamp: ShadowStamp {
                tables: 10,
                rootpage_sum: 4_242,
            },
            schema_version_stamp: Some(6),
            scored_entries: vec![None, Some(77)],
            current_verified_in_filter: false,
            remaining_visits,
            total_visits_so_far: 40,
            projection_admitted: false,
            cached_row: None,
        }
    }

    #[test]
    fn two_tier_split_reserves_tier_b_before_the_navigation_cache() {
        // Normal budget: the whole remaining Tier-A allowance is reserved for the
        // setup/pragma statements and only the true surplus reaches NavCache.
        let normal = two_tier_split(512 * 1024, 200 * 1024, 0, 0, 40 * 1024);
        assert!(!normal.tight);
        assert_eq!(normal.tier_b_budget, 200 * 1024);
        assert_eq!(normal.reserved, 200 * 1024);
        assert_eq!(normal.nav_surplus, 512 * 1024 - 200 * 1024);
        assert_eq!(normal.admitted_cap, 40 * 1024 + 200 * 1024);
        // The two slices can never overlap.
        assert_eq!(
            normal.admitted_cap + normal.nav_surplus,
            normal.tier_b_budget + 40 * 1024 + normal.nav_surplus
        );
        assert!(normal.tier_b_budget + normal.nav_surplus <= 512 * 1024);
        // A concurrent cursor's leased anchor never overlaps the cache slice.
        let leased = two_tier_split(512 * 1024, 64 * 1024, 27_792, 0, 0);
        assert_eq!(
            leased.reserved,
            64 * 1024,
            "the budget already covers the anchor"
        );
        assert_eq!(leased.nav_surplus, 512 * 1024 - 64 * 1024);
        let oversized = two_tier_split(512 * 1024, 8 * 1024, 27_792, 0, 0);
        assert_eq!(
            oversized.reserved, 27_792,
            "the anchor is reserved explicitly"
        );
        assert_eq!(oversized.nav_surplus, 512 * 1024 - 27_792);
        // Exactly twice the remaining allowance still takes the normal branch.
        let edge = two_tier_split(2 * 100, 100, 0, 0, 10);
        assert!(!edge.tight);
        assert_eq!(edge.nav_surplus, 100);
    }

    #[test]
    fn tight_two_tier_split_closes_tier_b_and_hands_the_surplus_to_the_cache() {
        // One byte below the normal threshold: Tier-B is closed entirely and the
        // navigation cache receives every surplus byte.
        let tight = two_tier_split(2 * 100 - 1, 100, 0, 0, 5_000);
        assert!(tight.tight);
        assert_eq!(tight.tier_b_budget, 0);
        assert_eq!(tight.reserved, 0);
        assert_eq!(tight.nav_surplus, 199);
        assert_eq!(
            tight.admitted_cap, 5_000,
            "Tier-A stays admitted, so a lazy point reader may still use it"
        );
        // A leased anchor still comes out of the surplus before NavCache sees it.
        let leased = two_tier_split(1_000, 10_000, 300, 0, 0);
        assert!(leased.tight);
        assert_eq!(leased.tier_b_budget, 0);
        assert_eq!(leased.reserved, 300);
        assert_eq!(leased.nav_surplus, 700);
        // A surplus smaller than the leased anchor saturates instead of wrapping.
        let saturated = two_tier_split(100, 10_000, 300, 0, 0);
        assert_eq!(saturated.nav_surplus, 0);
        assert_eq!(saturated.admitted_cap, 0);
    }

    #[test]
    fn zero_allowance_declines_every_retained_statement() {
        // A head budget that cannot cover the whole core floor plus the
        // reprepare headroom yields exactly zero allowance, which is the
        // condition that finalizes the pending setup statements and closes the
        // pool instead of running the two-tier split.
        let floor = small_budget_fixture_floor();
        let boundary = floor + REPREPARE_HEADROOM;
        let tight = Budget {
            visits: 0,
            max_visits: 4_096,
            owner: 0,
            cache_bytes: boundary,
        };
        assert_eq!(tight.reader_allowance(Some(floor)), 0);
        // core_bytes with admitted == 0 is HEAD's exact value, so the core sees
        // the whole head and the pool holds nothing.
        assert_eq!(tight.core_bytes(0), tight.head_bytes());
        // One byte above the floor plus headroom is the first admitted byte.
        let first = Budget {
            visits: 0,
            max_visits: 4_096,
            owner: 0,
            cache_bytes: boundary + 1,
        };
        assert_eq!(first.reader_allowance(Some(floor)), 1);
        // A budget with real headroom does allow statements.
        let roomy = Budget {
            visits: 0,
            max_visits: 4_096,
            owner: 0,
            cache_bytes: 64 * 1024 * 1024,
        };
        let allowance = roomy.reader_allowance(Some(floor));
        assert!(allowance > 0);
        assert!(allowance <= MAX_READER_BYTES);
    }

    #[test]
    fn lazy_projection_repeat_row_cache_answers_without_sql() {
        let mut lazy = lazy_fixture(10);
        assert!(lazy_cached_row(&lazy, 3).is_none(), "no row is cached yet");
        lazy.cached_row = Some((3, vec![1u8, 2, 3, 4]));
        assert_eq!(lazy_cached_row(&lazy, 3), Some(&[1u8, 2, 3, 4][..]));
        assert!(
            lazy_cached_row(&lazy, 2).is_none(),
            "a different row must re-query"
        );
        // Serving the cached row never charges a visit or an admission.
        assert_eq!(lazy.remaining_visits, 10);
        assert!(!lazy.projection_admitted);
        assert_eq!(lazy.total_visits_so_far, 40);
    }

    #[test]
    fn lazy_projection_admission_is_atomic_and_charges_one_window() {
        // The window is every row the cursor will still project.
        let mut insufficient = lazy_fixture(4);
        let error = lazy_admit_projection(&mut insufficient, 5).expect_err("5 > 4");
        assert_eq!(error.code, ffi::SQLITE_TOOBIG as i32);
        assert!(
            !insufficient.projection_admitted,
            "a rejected admission must not admit anything"
        );
        assert_eq!(insufficient.remaining_visits, 4, "and must charge nothing");

        let mut enough = lazy_fixture(5);
        lazy_admit_projection(&mut enough, 5).expect("exactly enough visits");
        assert!(enough.projection_admitted);
        assert_eq!(enough.remaining_visits, 5);
        // A later row never re-checks or re-charges the window.
        lazy_admit_projection(&mut enough, 0).expect("already admitted");
        lazy_admit_projection(&mut enough, usize::MAX / 2)
            .expect("an admitted window is never re-tested");

        // A route that already charged its winners in `x_filter` admits
        // unconditionally, even with zero remaining visits.
        let mut verified = lazy_fixture(0);
        verified.current_verified_in_filter = true;
        lazy_admit_projection(&mut verified, 10).expect("pre-charged in x_filter");
        assert!(!verified.projection_admitted);

        // Per-row charging walks the window down exactly once per row.
        let mut charged = lazy_fixture(2);
        lazy_charge_projection_visit(&mut charged);
        assert_eq!(charged.remaining_visits, 1);
        assert_eq!(charged.total_visits_so_far, 41);
        lazy_charge_projection_visit(&mut charged);
        assert_eq!(charged.remaining_visits, 0);
        assert_eq!(charged.total_visits_so_far, 42);
        // Saturation never wraps.
        lazy_charge_projection_visit(&mut charged);
        assert_eq!(charged.remaining_visits, 0);
        assert_eq!(charged.total_visits_so_far, 43);
    }

    #[test]
    fn lazy_guard_fast_path_only_clears_on_an_unchanged_schema_version() {
        assert!(lazy_fast_path_clears(Some(6), Some(6)));
        assert!(!lazy_fast_path_clears(Some(6), Some(7)), "DDL moved it");
        assert!(
            !lazy_fast_path_clears(Some(6), None),
            "a denied pragma falls back to the shadow stamp"
        );
        assert!(
            !lazy_fast_path_clears(None, Some(6)),
            "no captured stamp always falls back"
        );
        assert!(!lazy_fast_path_clears(None, None));
        // The ten-table fallback detects either stamp moving.
        let before = ShadowStamp {
            tables: 10,
            rootpage_sum: 4_242,
        };
        assert!(!detector_moved(before, before, 7, 7));
        assert!(detector_moved(
            before,
            ShadowStamp {
                tables: 10,
                rootpage_sum: 4_243
            },
            7,
            7
        ));
        assert!(detector_moved(before, before, 7, 8));
    }

    #[test]
    fn force_query_readers_off_is_a_one_shot_operation_request() {
        let _guard = query_stmt_counter_lock();
        // The one-shot hook is consumed by exactly one operation.
        assert!(!take_force_query_readers_off(), "never armed");
        instrumentation::vectorlite_test_force_query_readers_off();
        assert!(
            take_force_query_readers_off(),
            "the armed operation sees it"
        );
        assert!(!take_force_query_readers_off(), "and never the next one");
    }

    #[test]
    fn retained_statement_counters_reset_but_the_live_gauge_does_not() {
        let _guard = query_stmt_counter_lock();
        instrumentation::reset_query_stmt_counters();
        let before = instrumentation::vectorlite_test_query_stmt_retained();
        instrumentation::note_query_stmt_retained_add();
        note_query_stmt_hit();
        note_query_stmt_hit();
        note_query_stmt_miss();
        instrumentation::note_query_stmt_eviction();
        assert_eq!(instrumentation::vectorlite_test_query_stmt_hits(), 2);
        assert_eq!(instrumentation::vectorlite_test_query_stmt_misses(), 1);
        assert_eq!(instrumentation::vectorlite_test_query_stmt_evictions(), 1);
        assert_eq!(
            instrumentation::vectorlite_test_query_stmt_retained(),
            before + 1
        );
        // The per-window reset zeroes the three counters and leaves the live
        // gauge alone, exactly like `nav_cache_bytes`.
        reset_query_counters();
        assert_eq!(instrumentation::vectorlite_test_query_stmt_hits(), 0);
        assert_eq!(instrumentation::vectorlite_test_query_stmt_misses(), 0);
        assert_eq!(instrumentation::vectorlite_test_query_stmt_evictions(), 0);
        assert_eq!(
            instrumentation::vectorlite_test_query_stmt_retained(),
            before + 1
        );
        instrumentation::note_query_stmt_retained_remove();
        assert_eq!(
            instrumentation::vectorlite_test_query_stmt_retained(),
            before
        );
    }

    #[test]
    fn pending_setup_statements_finalize_without_touching_the_gauge() {
        let _guard = query_stmt_counter_lock();
        instrumentation::reset_query_stmt_counters();
        let before = instrumentation::vectorlite_test_query_stmt_retained();
        let mut pending = PendingSetupStmts::new();
        pending.stage(QSLOT_GENERATION, crate::sqlite::test_statement(), 1_024);
        pending.stage(QSLOT_RETIRED_COUNT, crate::sqlite::test_statement(), 512);
        assert_eq!(pending.items.len(), 2);
        pending.finish_all();
        assert!(pending.items.is_empty(), "every staged statement is gone");
        assert_eq!(
            instrumentation::vectorlite_test_query_stmt_retained(),
            before,
            "a staged statement was never admitted, so the gauge never moved"
        );
        assert_eq!(instrumentation::vectorlite_test_query_stmt_misses(), 0);
    }

    #[test]
    fn note_read_releases_a_demoted_pooled_reader_through_the_pool() {
        // A pooled reader that `apply_read_sample` demotes is outside the slot
        // table (note_read took it), so its gauge credit can only be released by
        // handing it to `obsolete` for `discard_taken`. The three demotion
        // triggers are pinned here.
        let shape = ReaderShape::NodeExpand;
        let index = shape.index();

        // (a) An unmeasurable reprepare: the fixture statement has no VM, and the
        // never-measured sentinel forces the re-measure.
        let mut readers = Readers::new();
        readers.statements[index] = Some(crate::sqlite::test_statement());
        readers.measurements[index] = Some(1_024);
        readers.reprepares[index] = i32::MIN;
        readers.pooled[index] = true;
        readers.retained_total = 1_024;
        readers.high_water = 1_024;
        readers.note_read(shape);
        assert_eq!(readers.obsolete.len(), 1, "the pooled credit is released");
        assert_eq!(readers.obsolete[0].bytes, 1_024);
        assert!(readers.statements[index].is_none());
        assert!(readers.measurements[index].is_none());
        assert!(!readers.pooled[index]);
        assert!(
            !readers.demoted,
            "an unmeasurable sample finalizes one reader, it is not a demotion"
        );

        // (b) The Debug force-demote hook: `demote_all` clears every shape, and
        // the checked-out statement is still released exactly once.
        let mut readers = Readers::new();
        readers.statements[index] = Some(crate::sqlite::test_statement());
        readers.measurements[index] = Some(2_048);
        readers.reprepares[index] = 0;
        readers.pooled[index] = true;
        readers.retained_total = 2_048;
        readers.high_water = 2_048;
        readers.force_demote = true;
        readers.note_read(shape);
        assert_eq!(readers.obsolete.len(), 1);
        assert_eq!(readers.obsolete[0].bytes, 2_048);
        assert!(readers.demoted, "a forced demotion blocks the commit");
        assert!(readers.measurements[index].is_none());

        // (c) Growth-driven `demote_to_admitted`: a reprepare raised the retained
        // measurement above the admitted sum, so the pooled reader is demoted
        // largest-first, handed to `obsolete`, and the operation is marked
        // demoted (D3.3 Priority 5 gate).
        let mut readers = Readers::new();
        readers.statements[index] = Some(crate::sqlite::test_statement());
        readers.measurements[index] = Some(8_192);
        readers.reprepares[index] = 0;
        readers.pooled[index] = true;
        readers.retained_total = 4_096;
        readers.high_water = 8_192;
        readers.demote_to_admitted();
        assert_eq!(readers.obsolete.len(), 1);
        assert_eq!(readers.obsolete[0].bytes, 8_192);
        assert!(readers.demoted, "a growth demotion blocks the commit");
        assert!(readers.measurements[index].is_none());
        assert_eq!(readers.high_water, 0);

        // A freshly prepared reader reports no pooled credit: finalizing it is a
        // pure `finish` and never reaches the pool.
        let mut readers = Readers::new();
        readers.statements[index] = Some(crate::sqlite::test_statement());
        readers.measurements[index] = Some(512);
        readers.reprepares[index] = i32::MIN;
        readers.retained_total = 512;
        readers.high_water = 512;
        readers.note_read(shape);
        assert!(readers.obsolete.is_empty());
        assert!(!readers.demoted);
    }

    #[test]
    fn tight_budget_commits_tier_a_readers_before_any_tier_b_slot() {
        // D3.3 P5 order: every staged Tier-A reader is committed before any
        // Tier-B slot, so a zero `tier_b_budget` can only decline Tier-B.
        assert_eq!(commit_stage(QSLOT_NODE_EXPAND), CommitStage::TierA);
        assert_eq!(commit_stage(QSLOT_EXACT_UNFILTERED), CommitStage::TierA);
        assert_eq!(commit_stage(QSLOT_EXACT_POINT), CommitStage::TierA);
        assert_eq!(commit_stage(QSLOT_CURRENT_VERIFY), CommitStage::TierA);
        assert_eq!(commit_stage(QSLOT_RERANK_POINT), CommitStage::TierA);
        assert_eq!(commit_stage(QSLOT_NODE_IDENTITY), CommitStage::TierA);
        assert_eq!(commit_stage(QSLOT_ROOT_SCORE), CommitStage::TierB);
        assert_eq!(commit_stage(QSLOT_ROOT_NODE), CommitStage::TierB);
        assert!(commit_stage(QSLOT_ROOT_SCORE) > commit_stage(QSLOT_RERANK_POINT));
        assert!(commit_stage(QSLOT_NODE_IDENTITY) <= commit_stage(QSLOT_NODE_EXPAND));
        for slot in [
            QSLOT_NODE_EXPAND,
            QSLOT_EXACT_UNFILTERED,
            QSLOT_CURRENT_VERIFY,
            QSLOT_ROOT_SCORE,
            QSLOT_ROOT_NODE,
        ] {
            assert_eq!(
                commit_admits(commit_stage(slot), 0),
                commit_stage(slot) == CommitStage::TierA,
                "a zero Tier-B budget admits Tier-A only (slot {slot})"
            );
        }
        assert!(commit_admits(CommitStage::TierB, 1));
        assert!(
            !commit_admits(CommitStage::TierB, 0),
            "the tight branch retains no Tier-B slot, including the root slots"
        );
    }

    // --- exact-route root envelope (P3c) ------------------------------------
    //
    // These tests drive the real `read_root_node` through the fixture host API:
    // every statement owns an opaque VM whose MEMUSED footprint, REPREPARE
    // counter, scripted graph-node row and finalize dispatch are observable, so
    // the envelope arithmetic is exercised with real statements instead of
    // synthetic integers.

    /// One exact-route statement envelope over explicit byte accounting.
    fn exact_envelope(allowance: usize, live: usize, resident: usize) -> ExactEnvelope {
        ExactEnvelope {
            allowance,
            live_stmt_bytes: live,
            resident_bytes: resident,
        }
    }

    /// The frozen root's canonical vector bytes: eight finite f32 values.
    fn frozen_root_vector() -> Vec<u8> {
        let mut bytes = Vec::with_capacity(32);
        for value in 1..=8u32 {
            bytes.extend_from_slice(&(value as f32).to_le_bytes());
        }
        bytes
    }

    /// The scripted `graph_node_sql` row of one frozen root: NULL entry id,
    /// `state = 2`, the canonical vector and an empty adjacency list.
    fn frozen_root_rows() -> Vec<Vec<crate::sqlite::host_fixture::Value>> {
        use crate::sqlite::host_fixture::Value;
        vec![vec![
            Value::Null,
            Value::Int(2),
            Value::Int(32),
            Value::Blob(frozen_root_vector()),
            Value::Int(0),
            Value::Blob(Vec::new()),
            Value::Int(1),
        ]]
    }

    /// P3c: a warm exact query reuses `QSLOT_ROOT_NODE` - the resident's own
    /// bytes are credited once, so the test is `live + resident <= allowance`
    /// and not the impossible `live + 2 * resident <= allowance`.
    #[test]
    fn exact_root_node_reuse_credits_the_resident_slot_once() {
        let _guard = query_stmt_counter_lock();
        crate::sqlite::host_fixture::install();
        crate::sqlite::host_fixture::reset_counts();
        let table =
            crate::diskann_store::test_table(crate::index_options::DiskAnnOptions::default());
        let generation = generation_fixture(8, 4);
        let allowance = reader_allowance(300 * 1024, None);
        assert_eq!(allowance, MAX_READER_BYTES);
        let resident = 8 * 1024;
        let readers = 240 * 1024;
        let anchor = 4 * 1024;
        // Cold query 1: nothing is retained yet, so no resident bytes are
        // credited and the new statement must fit the unspent allowance.
        let cold = exact_envelope(allowance, readers + anchor, 0);
        assert_eq!(cold.cold_room(), allowance - readers - anchor);
        assert!(cold.cold_room() >= resident, "the cold root fits the room");
        crate::sqlite::host_fixture::script_next(Some(resident), 0, frozen_root_rows());
        let mut pending = PendingSetupStmts::new();
        let gauge = instrumentation::vectorlite_test_query_stmt_retained();
        let misses = instrumentation::vectorlite_test_query_stmt_misses();
        let payload = read_root_node(&table, &generation, true, &mut pending, cold)
            .expect("the cold exact-route read succeeds");
        assert_eq!(
            payload,
            Some(frozen_root_vector()),
            "the caller gets the row the statement projected"
        );
        assert_eq!(
            crate::sqlite::host_fixture::prepared_count(),
            1,
            "the cold query prepared exactly one root statement"
        );
        assert_eq!(pending.items.len(), 1, "the measured root is staged");
        // Post-verify admission: the staged statement becomes the resident slot.
        table.query_statements().set_admitted_cap(allowance);
        let mut tier_b = ReaderAllowance::new(cold.cold_room());
        pending.commit(&mut table.query_statements(), &mut tier_b);
        assert_eq!(
            table.query_statements().slot_bytes(QSLOT_ROOT_NODE),
            resident
        );
        assert_eq!(
            instrumentation::vectorlite_test_query_stmt_retained(),
            gauge + 1,
            "one admitted slot"
        );
        assert_eq!(
            instrumentation::vectorlite_test_query_stmt_misses(),
            misses + 1
        );

        // Query 2 is an ordinary warm exact query that holds its OWN leased
        // anchor. `live_stmt_bytes` counts the resident slot and that anchor, so
        // the resident's own bytes are the only ones that may be credited.
        table.query_statements().register_new_anchor(anchor, 0);
        let live = {
            let pool = table.query_statements();
            pool.aggregate() + pool.leased_anchor_bytes() + readers
        };
        assert_eq!(live, readers + anchor + resident);
        assert!(
            live <= allowance,
            "the stale-slot trim keeps live inside it"
        );
        let warm = exact_envelope(allowance, live, resident);
        assert_eq!(warm.reuse_room(), allowance - (live - resident));
        assert!(
            resident <= warm.reuse_room(),
            "the resident statement is admitted by crediting its own bytes"
        );
        assert!(
            resident > allowance - live,
            "the pre-fix double count (live + resident <= allowance) would refuse"
        );
        // The leased anchor is itself a gauged retained statement, so the
        // baseline for the warm phase is taken after it is registered.
        let gauge = instrumentation::vectorlite_test_query_stmt_retained();
        let hits = instrumentation::vectorlite_test_query_stmt_hits();
        for query in 0..2 {
            let payload = read_root_node(&table, &generation, true, &mut pending, warm)
                .unwrap_or_else(|error| panic!("warm query {query} failed: {error}"));
            assert_eq!(payload, Some(frozen_root_vector()));
        }
        assert_eq!(
            crate::sqlite::host_fixture::prepared_count(),
            1,
            "warm exact queries prepared nothing: the slot was reused"
        );
        assert_eq!(instrumentation::vectorlite_test_query_stmt_hits(), hits + 2);
        assert_eq!(
            table.query_statements().slot_bytes(QSLOT_ROOT_NODE),
            resident,
            "every reuse returns the statement to its slot"
        );
        assert_eq!(
            instrumentation::vectorlite_test_query_stmt_retained(),
            gauge,
            "a reuse keeps the resident's single gauge credit"
        );

        // Retention off keeps HEAD's prepare/read/finalize path and never
        // touches the resident slot.
        let gauge = instrumentation::vectorlite_test_query_stmt_retained();
        let finalized = crate::sqlite::host_fixture::finalized_count();
        // The fixture host answers the same scripted row for the fresh prepare.
        crate::sqlite::host_fixture::script_next(Some(resident), 0, frozen_root_rows());
        let payload = read_root_node(&table, &generation, false, &mut pending, warm)
            .expect("the unpooled read succeeds");
        assert_eq!(payload, Some(frozen_root_vector()));
        assert_eq!(crate::sqlite::host_fixture::prepared_count(), 2);
        assert_eq!(
            crate::sqlite::host_fixture::finalized_count(),
            finalized + 1
        );
        assert_eq!(
            table.query_statements().slot_bytes(QSLOT_ROOT_NODE),
            resident,
            "an unpooled reader never steals or finalizes the slot"
        );
        assert_eq!(
            instrumentation::vectorlite_test_query_stmt_retained(),
            gauge
        );
    }

    /// P3c: a taken root statement whose REPREPARE counter moved is re-measured
    /// against the CURRENT envelope, and a footprint that no longer fits is
    /// served by the taken statement and finalized exactly once - never left in
    /// the slot beside a second prepare of the same size.
    #[test]
    fn taken_root_reprepare_is_compared_with_the_current_envelope() {
        let _guard = query_stmt_counter_lock();
        crate::sqlite::host_fixture::install();
        crate::sqlite::host_fixture::reset_counts();
        let table =
            crate::diskann_store::test_table(crate::index_options::DiskAnnOptions::default());
        let generation = generation_fixture(8, 4);
        let allowance = reader_allowance(300 * 1024, None);
        let initial = 8 * 1024;
        let others = 92 * 1024;
        // Cold admission at the initial footprint.
        let cold = exact_envelope(allowance, others, 0);
        crate::sqlite::host_fixture::script_next(Some(initial), 0, frozen_root_rows());
        let mut pending = PendingSetupStmts::new();
        let gauge = instrumentation::vectorlite_test_query_stmt_retained();
        let payload = read_root_node(&table, &generation, true, &mut pending, cold).unwrap();
        assert_eq!(payload, Some(frozen_root_vector()));
        table.query_statements().set_admitted_cap(allowance);
        let mut tier_b = ReaderAllowance::new(cold.cold_room());
        pending.commit(&mut table.query_statements(), &mut tier_b);
        assert_eq!(
            table.query_statements().slot_bytes(QSLOT_ROOT_NODE),
            initial
        );
        assert_eq!(
            instrumentation::vectorlite_test_query_stmt_retained(),
            gauge + 1,
            "the cold root took one gauge credit"
        );

        // SQLite transparently rebuilt the idle program: the counter moves and
        // the measured footprint grows, while the pool still records the
        // admission sample.
        let grown = 40 * 1024;
        crate::sqlite::host_fixture::rebuild_last(grown);
        let wide = exact_envelope(allowance, others + initial, initial);
        assert!(
            grown <= wide.reuse_room(),
            "the current envelope admits the refreshed footprint"
        );
        let samples = instrumentation::vectorlite_test_memused_samples();
        let hits = instrumentation::vectorlite_test_query_stmt_hits();
        let payload = read_root_node(&table, &generation, true, &mut pending, wide)
            .expect("the re-measured reuse succeeds");
        assert_eq!(payload, Some(frozen_root_vector()));
        assert_eq!(
            crate::sqlite::host_fixture::prepared_count(),
            1,
            "the taken statement served the read; nothing was prepared"
        );
        assert_eq!(
            instrumentation::vectorlite_test_memused_samples(),
            samples + 1,
            "the moved REPREPARE counter forced exactly one re-measure"
        );
        assert_eq!(instrumentation::vectorlite_test_query_stmt_hits(), hits + 1);
        assert_eq!(
            table.query_statements().slot_bytes(QSLOT_ROOT_NODE),
            grown,
            "the slot records the refreshed footprint"
        );
        assert_eq!(
            instrumentation::vectorlite_test_query_stmt_retained(),
            gauge + 1,
            "a retained reuse keeps its one gauge credit"
        );

        // Shrink the envelope so the next refreshed footprint cannot be
        // re-admitted: the taken statement must serve the row and leave.
        let tight = exact_envelope(128 * 1024, 128 * 1024, grown);
        let too_big = tight.reuse_room() + 1;
        assert!(too_big > tight.reuse_room());
        crate::sqlite::host_fixture::rebuild_last(too_big);
        let samples = instrumentation::vectorlite_test_memused_samples();
        let hits = instrumentation::vectorlite_test_query_stmt_hits();
        let finalized = crate::sqlite::host_fixture::finalized_count();
        let payload = read_root_node(&table, &generation, true, &mut pending, tight)
            .expect("the refused reuse still serves the read");
        assert_eq!(
            payload,
            Some(frozen_root_vector()),
            "the caller still gets the row from the taken statement"
        );
        assert_eq!(
            instrumentation::vectorlite_test_memused_samples(),
            samples + 1,
            "the refusal compared the re-measured footprint, not the stale one"
        );
        assert_eq!(
            crate::sqlite::host_fixture::prepared_count(),
            1,
            "no replacement statement was prepared for the same read"
        );
        assert_eq!(
            crate::sqlite::host_fixture::finalized_count(),
            finalized + 1,
            "the taken statement was finalized exactly once"
        );
        assert_eq!(
            table.query_statements().slot_bytes(QSLOT_ROOT_NODE),
            0,
            "the refused statement is not left in the slot"
        );
        assert_eq!(
            instrumentation::vectorlite_test_query_stmt_retained(),
            gauge,
            "its gauge credit left exactly once"
        );
        assert_eq!(
            instrumentation::vectorlite_test_query_stmt_hits(),
            hits,
            "a refused reuse is not a hit"
        );
    }

    /// P3c: the cold path may only use the unspent exact allowance. The
    /// reprepare reserve is never room, so a statement one byte over it keeps
    /// HEAD's prepare/read/finalize path.
    #[test]
    fn exact_root_node_cold_room_never_spends_the_reprepare_reserve() {
        let _guard = query_stmt_counter_lock();
        crate::sqlite::host_fixture::install();
        crate::sqlite::host_fixture::reset_counts();
        let table =
            crate::diskann_store::test_table(crate::index_options::DiskAnnOptions::default());
        let generation = generation_fixture(8, 4);
        let head = 300 * 1024;
        let allowance = reader_allowance(head, None);
        assert_eq!(allowance, MAX_READER_BYTES);
        let live = 244 * 1024;
        let nav_cap = exact_nav_cache_cap(head, allowance, live);
        assert_eq!(nav_cap, 28 * 1024);
        let envelope = exact_envelope(allowance, live, 0);
        assert_eq!(
            envelope.cold_room(),
            allowance - live,
            "cold room is the unspent allowance, exactly"
        );
        assert_eq!(
            live + envelope.cold_room() + nav_cap + REPREPARE_HEADROOM,
            head,
            "owner + nav + live + new + reserve is exactly cache_bytes"
        );
        assert!(
            live + 20 * 1024 + nav_cap + REPREPARE_HEADROOM > head,
            "the pre-fix 20 KiB admission peaked past cache_bytes"
        );

        // One byte over the room: HEAD's path serves the read and nothing is
        // retained.
        let gauge = instrumentation::vectorlite_test_query_stmt_retained();
        let finalized = crate::sqlite::host_fixture::finalized_count();
        crate::sqlite::host_fixture::script_next(
            Some(envelope.cold_room() + 1),
            0,
            frozen_root_rows(),
        );
        let mut pending = PendingSetupStmts::new();
        let payload = read_root_node(&table, &generation, true, &mut pending, envelope)
            .expect("the over-room statement still serves the read");
        assert_eq!(payload, Some(frozen_root_vector()));
        assert!(pending.items.is_empty(), "nothing is staged past the room");
        assert_eq!(
            table.query_statements().slot_bytes(QSLOT_ROOT_NODE),
            0,
            "the over-room statement is finalized in place"
        );
        assert_eq!(
            crate::sqlite::host_fixture::finalized_count(),
            finalized + 1
        );
        assert_eq!(
            instrumentation::vectorlite_test_query_stmt_retained(),
            gauge
        );

        // Exactly at the room: staged, then admitted by the post-verify commit.
        crate::sqlite::host_fixture::script_next(Some(envelope.cold_room()), 0, frozen_root_rows());
        let payload = read_root_node(&table, &generation, true, &mut pending, envelope)
            .expect("the at-room statement serves and stages");
        assert_eq!(payload, Some(frozen_root_vector()));
        assert_eq!(pending.items.len(), 1);
        assert_eq!(
            crate::sqlite::host_fixture::prepared_count(),
            2,
            "one prepare per cold read"
        );
        table.query_statements().set_admitted_cap(allowance);
        let mut tier_b = ReaderAllowance::new(envelope.cold_room());
        pending.commit(&mut table.query_statements(), &mut tier_b);
        assert_eq!(
            table.query_statements().slot_bytes(QSLOT_ROOT_NODE),
            envelope.cold_room()
        );
        assert_eq!(
            instrumentation::vectorlite_test_query_stmt_retained(),
            gauge + 1
        );
    }

    /// P3c: a staged cold root is charged only at commit, so the Tier-B budget
    /// keeps its strict priority order (anchor, stamp, then the setup readers)
    /// instead of the root pre-deducting itself from `tier_b_budget`.
    #[test]
    fn staged_root_is_charged_at_commit_after_the_anchor_and_the_stamp() {
        let _guard = query_stmt_counter_lock();
        crate::sqlite::host_fixture::install();
        crate::sqlite::host_fixture::reset_counts();
        let table =
            crate::diskann_store::test_table(crate::index_options::DiskAnnOptions::default());

        // A staged reader that the commit cursor cannot pay for is finalized
        // instead of admitted, and one that fits is admitted with its gauge
        // credit - so the charge happens at commit, not at staging.
        let gauge = instrumentation::vectorlite_test_query_stmt_retained();
        let finalized = crate::sqlite::host_fixture::finalized_count();
        let misses = instrumentation::vectorlite_test_query_stmt_misses();
        let mut pending = PendingSetupStmts::new();
        crate::sqlite::host_fixture::script_next(Some(2_048), 0, Vec::new());
        let statement = table
            .connection()
            .prepare("root-node")
            .expect("the fixture host prepares");
        assert!(pending.items.is_empty(), "staging reserves no Tier-B bytes");
        pending.stage(QSLOT_ROOT_NODE, statement, 2_048);
        table.query_statements().set_admitted_cap(64 * 1024);
        let mut tier_b = ReaderAllowance::new(2_047);
        pending.commit(&mut table.query_statements(), &mut tier_b);
        assert_eq!(
            table.query_statements().slot_bytes(QSLOT_ROOT_NODE),
            0,
            "the commit could not pay for the staged root"
        );
        assert_eq!(
            crate::sqlite::host_fixture::finalized_count(),
            finalized + 1
        );
        assert_eq!(
            instrumentation::vectorlite_test_query_stmt_retained(),
            gauge
        );

        let mut pending = PendingSetupStmts::new();
        crate::sqlite::host_fixture::script_next(Some(2_048), 0, Vec::new());
        let statement = table
            .connection()
            .prepare("root-node")
            .expect("the fixture host prepares");
        pending.stage(QSLOT_ROOT_NODE, statement, 2_048);
        let mut tier_b = ReaderAllowance::new(2_048);
        pending.commit(&mut table.query_statements(), &mut tier_b);
        assert_eq!(
            table.query_statements().slot_bytes(QSLOT_ROOT_NODE),
            2_048,
            "the commit cursor paid for the staged root"
        );
        assert_eq!(
            instrumentation::vectorlite_test_query_stmt_retained(),
            gauge + 1
        );
        assert_eq!(
            instrumentation::vectorlite_test_query_stmt_misses(),
            misses + 1
        );

        // The commit order inside `commit_query_statements` is the priority
        // order: the anchor, then the mutation stamp, then the staged setup
        // readers (which include the exact route's root).
        let source = include_str!("query.rs");
        let commit = source
            .find("fn commit_query_statements(")
            .expect("the commit entry point");
        let rest = &source[commit..];
        let anchor = rest
            .find("} else if let Some(bytes) = measure_statement(anchor) {")
            .expect("the anchor charge");
        let stamp = rest.find("match stamped {").expect("the stamp charge");
        let staged = rest
            .find("pending.commit(&mut pool, &mut cursor);")
            .expect("the staged setup charge");
        assert!(anchor < stamp, "the anchor is charged before the stamp");
        assert!(
            stamp < staged,
            "the staged setup readers are charged after the anchor and the stamp"
        );
    }

    /// P3c: a reprepare that grows the statement while it steps is re-measured
    /// after the read and discarded instead of retained; the completed read
    /// still returns its row and the gauge credit leaves exactly once.
    #[test]
    fn post_step_reprepare_growth_is_discarded_instead_of_retained() {
        let _guard = query_stmt_counter_lock();
        crate::sqlite::host_fixture::install();
        crate::sqlite::host_fixture::reset_counts();
        let table =
            crate::diskann_store::test_table(crate::index_options::DiskAnnOptions::default());
        let generation = generation_fixture(8, 4);
        let allowance = reader_allowance(300 * 1024, None);
        let initial = 8 * 1024;
        let others = 200 * 1024;
        let grown = 64 * 1024;
        // A retained root statement whose program SQLite rebuilds while it steps.
        crate::sqlite::host_fixture::script_next(Some(initial), 0, frozen_root_rows());
        crate::sqlite::host_fixture::script_rebuild_on_step(grown);
        let statement = table
            .connection()
            .prepare("root-node")
            .expect("the fixture host prepares");
        table.query_statements().set_admitted_cap(allowance);
        let gauge = instrumentation::vectorlite_test_query_stmt_retained();
        assert!(table.query_statements().try_admit_within_cap(
            QSLOT_ROOT_NODE,
            RetainedQueryStmt {
                statement,
                bytes: initial,
                reprepares: 0,
            }
        ));
        assert_eq!(
            instrumentation::vectorlite_test_query_stmt_retained(),
            gauge + 1
        );
        // The envelope admits the footprint that was admitted before (the
        // counter had not moved yet) but not what the read's rebuild produces.
        let envelope = exact_envelope(allowance, others + initial, initial);
        assert!(initial <= envelope.reuse_room());
        assert!(
            grown > envelope.reuse_room(),
            "the mid-read growth leaves the current envelope"
        );
        let samples = instrumentation::vectorlite_test_memused_samples();
        let hits = instrumentation::vectorlite_test_query_stmt_hits();
        let finalized = crate::sqlite::host_fixture::finalized_count();
        let mut pending = PendingSetupStmts::new();
        let payload = read_root_node(&table, &generation, true, &mut pending, envelope)
            .expect("the read itself succeeds");
        assert_eq!(
            payload,
            Some(frozen_root_vector()),
            "the caller still gets the row the taken statement projected"
        );
        assert_eq!(
            crate::sqlite::host_fixture::prepared_count(),
            1,
            "no replacement statement was prepared for the same read"
        );
        assert_eq!(
            instrumentation::vectorlite_test_memused_samples(),
            samples + 1,
            "the post-read rebuild was re-measured exactly once"
        );
        assert_eq!(
            crate::sqlite::host_fixture::finalized_count(),
            finalized + 1,
            "the grown statement was finalized exactly once"
        );
        assert!(pending.items.is_empty(), "nothing is staged for the commit");
        assert_eq!(
            table.query_statements().slot_bytes(QSLOT_ROOT_NODE),
            0,
            "the grown statement is not left in the slot"
        );
        assert_eq!(
            instrumentation::vectorlite_test_query_stmt_retained(),
            gauge,
            "its gauge credit left exactly once"
        );
        assert_eq!(
            instrumentation::vectorlite_test_query_stmt_hits(),
            hits + 1,
            "the reuse was admitted before the rebuild moved the footprint"
        );
    }

    /// P3c: a taken root whose rebuild leaves SQLite unable to report MEMUSED is
    /// not retained either; the read still comes from the taken statement, so no
    /// replacement is prepared for the same row.
    #[test]
    fn unmeasurable_taken_root_serves_the_read_and_leaves_the_gauge_once() {
        let _guard = query_stmt_counter_lock();
        crate::sqlite::host_fixture::install();
        crate::sqlite::host_fixture::reset_counts();
        let table =
            crate::diskann_store::test_table(crate::index_options::DiskAnnOptions::default());
        let generation = generation_fixture(8, 4);
        let allowance = reader_allowance(300 * 1024, None);
        let initial = 4 * 1024;
        let others = 92 * 1024;
        crate::sqlite::host_fixture::script_next(Some(initial), 0, frozen_root_rows());
        let statement = table
            .connection()
            .prepare("root-node")
            .expect("the fixture host prepares");
        table.query_statements().set_admitted_cap(allowance);
        let gauge = instrumentation::vectorlite_test_query_stmt_retained();
        assert!(table.query_statements().try_admit_within_cap(
            QSLOT_ROOT_NODE,
            RetainedQueryStmt {
                statement,
                bytes: initial,
                reprepares: 0,
            }
        ));
        // The rebuild leaves the VM with a zero MEMUSED report, which SQLite
        // normalizes to "unknown" rather than "free".
        crate::sqlite::host_fixture::rebuild_last(0);
        let envelope = exact_envelope(allowance, others + initial, initial);
        let hits = instrumentation::vectorlite_test_query_stmt_hits();
        let finalized = crate::sqlite::host_fixture::finalized_count();
        let mut pending = PendingSetupStmts::new();
        let payload = read_root_node(&table, &generation, true, &mut pending, envelope)
            .expect("an unmeasurable reader is not a query error");
        assert_eq!(payload, Some(frozen_root_vector()));
        assert_eq!(
            crate::sqlite::host_fixture::prepared_count(),
            1,
            "the taken statement served the read"
        );
        assert_eq!(
            crate::sqlite::host_fixture::finalized_count(),
            finalized + 1,
            "the unmeasurable statement was finalized exactly once"
        );
        assert_eq!(
            table.query_statements().slot_bytes(QSLOT_ROOT_NODE),
            0,
            "an unmeasurable statement is never left in the slot"
        );
        assert_eq!(
            instrumentation::vectorlite_test_query_stmt_retained(),
            gauge,
            "its gauge credit left exactly once"
        );
        assert_eq!(instrumentation::vectorlite_test_query_stmt_hits(), hits);
        assert!(pending.items.is_empty());
    }

    /// P3c: a caller whose `admit` refuses under `RefusedReuse::ReturnSlot`
    /// still gets its slot back untouched, which is what every non-root pooled
    /// reader relies on.
    #[test]
    fn refused_return_slot_readers_keep_their_slot_and_gauge() {
        let _guard = query_stmt_counter_lock();
        crate::sqlite::host_fixture::install();
        crate::sqlite::host_fixture::reset_counts();
        let table =
            crate::diskann_store::test_table(crate::index_options::DiskAnnOptions::default());
        crate::sqlite::host_fixture::script_next(Some(1_024), 0, Vec::new());
        let statement = table
            .connection()
            .prepare("generation")
            .expect("the fixture host prepares");
        table.query_statements().set_admitted_cap(64 * 1024);
        let gauge = instrumentation::vectorlite_test_query_stmt_retained();
        let finalized = crate::sqlite::host_fixture::finalized_count();
        assert!(table.query_statements().try_admit_within_cap(
            QSLOT_GENERATION,
            RetainedQueryStmt {
                statement,
                bytes: 1_024,
                reprepares: 0,
            }
        ));
        let hits = instrumentation::vectorlite_test_query_stmt_hits();
        assert!(
            with_pooled_reader(
                &table,
                QSLOT_GENERATION,
                true,
                RefusedReuse::ReturnSlot,
                |_| false,
                |_| Ok(()),
            )
            .is_none(),
            "the caller falls back to its own prepare"
        );
        assert_eq!(
            table.query_statements().slot_bytes(QSLOT_GENERATION),
            1_024,
            "the refused slot is returned unchanged"
        );
        assert_eq!(
            instrumentation::vectorlite_test_query_stmt_hits(),
            hits,
            "a refused admission is not a hit"
        );
        assert_eq!(
            crate::sqlite::host_fixture::finalized_count(),
            finalized,
            "a returned slot is never finalized"
        );
        assert_eq!(
            instrumentation::vectorlite_test_query_stmt_retained(),
            gauge + 1
        );
    }

    #[test]
    fn an_unmeasurable_reprepare_degrades_to_the_scalar_path() {
        // An unmeasurable reader is an accounting event, never a query error: the
        // slot leaves the gauge and the read is served by the transient prepare.
        assert_eq!(
            reprepare_sample(3, 3, || panic!("an unreprepared reader is never sampled")),
            ReprepareSample::Unchanged
        );
        assert_eq!(
            reprepare_sample(i32::MIN, 0, || Some(2_048)),
            ReprepareSample::Measured(2_048)
        );
        assert_eq!(
            reprepare_sample(3, 4, || None),
            ReprepareSample::Unmeasurable
        );
    }

    #[test]
    fn abandoned_and_declined_pooled_readers_keep_the_gauge_neutral() {
        // D3.2 gauge law: a statement taken out of a slot keeps its
        // `query_stmt_retained` credit until it is put back or discarded, so
        // every non-returning exit of a pooled statement must resolve to
        // `Discard` (one credit leaves) and every exit of a freshly prepared
        // one to `Finish` (the gauge never moves).
        assert_eq!(pooled_exit(false, true), PooledExit::Finish);
        assert_eq!(pooled_exit(false, false), PooledExit::Finish);
        assert_eq!(pooled_exit(true, true), PooledExit::Return);
        // A failed read (`finish_reader`) and a declined commit
        // (`finalize_survivors`) both pass `slot_free = false`, and so does an
        // unexpectedly occupied slot in `commit_query_statements`.
        assert_eq!(pooled_exit(true, false), PooledExit::Discard);

        // The `finish_reader` error path recovers the pooled origin and the
        // measurement from a shape whose statement `take()` already removed, so
        // the credit can be released exactly once by `discard_taken` and
        // `finish_all` never sees a half-cleared shape.
        let mut readers = Readers::new();
        let shape = ReaderShape::NodeExpand;
        let index = shape.index();
        readers.statements[index] = None; // taken for the read that failed
        readers.measurements[index] = Some(4_096);
        readers.reprepares[index] = 3;
        readers.pooled[index] = true;
        assert_eq!(readers.abandon(shape), (Some(4_096), true));
        assert_eq!(readers.measurements[index], None);
        assert_eq!(readers.reprepares[index], i32::MIN);
        assert!(!readers.pooled[index]);
        // A second abandon of the same shape is a no-op, so no path can release
        // the same credit twice.
        assert_eq!(readers.abandon(shape), (None, false));
        // A freshly prepared reader reports `Finish`, which never touches the
        // gauge even when a measurement was recorded for it.
        readers.measurements[index] = Some(1_024);
        readers.pooled[index] = false;
        assert_eq!(readers.abandon(shape), (Some(1_024), false));
        assert_eq!(pooled_exit(false, false), PooledExit::Finish);
    }

    #[test]
    fn root_score_is_a_distinct_lazy_tier_b_slot() {
        use crate::diskann_store::{QUERY_SLOTS, QUERY_TIER_A_SLOTS};
        // The frozen root's score reader is slot 12 and the exact route's
        // node-row reader is slot 13: both are Tier-B slots above every route
        // reader. The score slot is admitted lazily from `score_vector`; the node
        // slot only serves the exact route.
        assert_eq!(QSLOT_ROOT_SCORE, 12);
        assert_eq!(QSLOT_ROOT_NODE, QSLOT_ROOT_SCORE + 1);
        assert_eq!(QUERY_SLOTS, QSLOT_ROOT_NODE + 1);
        let highest_route_slot = ReaderShape::ALL
            .iter()
            .filter_map(|shape| shape.slot())
            .max()
            .expect("every route reader has a slot");
        // Every route reader is a Tier-A slot and both root slots are Tier-B
        // slots above all of them, so no route plan can ever collide with them.
        assert!(QSLOT_ROOT_SCORE > highest_route_slot);
        assert!(QSLOT_ROOT_NODE > highest_route_slot);
        assert!(highest_route_slot < QUERY_TIER_A_SLOTS);
        for filter in [SearchFilter::None, SearchFilter::Equals(3)] {
            for project in [false, true] {
                let plan = graph_reader_plan(&filter, project);
                assert!(!plan.as_slice().contains(&ReaderShape::NodeExpand));
                assert!(!plan.as_slice().contains(&ReaderShape::ExactUnfiltered));
            }
        }
    }

    #[test]
    fn reader_shapes_map_onto_their_retained_slots() {
        assert_eq!(ReaderShape::NodeExpand.slot(), Some(QSLOT_NODE_EXPAND));
        assert_eq!(ReaderShape::RerankPoint.slot(), Some(QSLOT_RERANK_POINT));
        assert_eq!(ReaderShape::NodeIdentity.slot(), Some(QSLOT_NODE_IDENTITY));
        assert_eq!(
            ReaderShape::ExactUnfiltered.slot(),
            Some(QSLOT_EXACT_UNFILTERED)
        );
        assert_eq!(ReaderShape::ExactPoint.slot(), Some(QSLOT_EXACT_POINT));
        // The deferred and lazy shapes are exactly the ones `graph_reader_plan`
        // never plans eagerly.
        let plan = graph_reader_plan(&SearchFilter::None, true);
        assert!(!plan.as_slice().contains(&ReaderShape::ExactUnfiltered));
        assert!(!plan.as_slice().contains(&ReaderShape::NodeExpand));
    }

    // --- per-generation build parameters (T3) -------------------------------

    /// The four graph-construction parameters one published generation carries.
    fn generation_build(degree: usize, quantization: QuantizationMode) -> DiskAnnBuildParams {
        DiskAnnBuildParams {
            degree,
            build_list_size: 100,
            alpha: 1.2,
            quantization,
        }
    }

    /// Slot 1's shape is a property of the PUBLISHED generation, so a
    /// maintenance override that switches `quantization` re-shapes the reader
    /// without touching the table declaration.
    #[test]
    fn point_slot_shape_follows_the_generation_quantization() {
        let names = test_storage_names();
        let vector_bytes = 8;
        // quantization=none: the nine-column two-table NodeScore form, which
        // never joins the current table at all.
        assert_eq!(point_columns(QuantizationMode::None), NODE_SCORE_COLUMNS);
        let unquantized = point_sql_for(&names, vector_bytes, QuantizationMode::None);
        assert_eq!(
            unquantized,
            node_score_sql_for(&names, vector_bytes),
            "an unquantized generation prepares NodeScore"
        );
        assert!(!unquantized.contains("v_diskann_current"));
        // Every quantized mode keeps the ten-column three-table RerankPoint
        // form, including `auto`, whose effective kind is only known once the
        // build resolved a code header.
        for quantization in [
            QuantizationMode::Auto,
            QuantizationMode::Sq8,
            QuantizationMode::Sq4,
            QuantizationMode::Pq,
        ] {
            assert_eq!(
                point_columns(quantization),
                RERANK_POINT_COLUMNS,
                "{quantization:?} keeps the quantized layout"
            );
            let quantized = point_sql_for(&names, vector_bytes, quantization);
            assert_eq!(quantized, rerank_point_sql_for(&names, vector_bytes));
            assert!(quantized.contains("v_diskann_current"));
            assert_ne!(
                quantized, unquantized,
                "the two generation shapes must never be interchangeable"
            );
        }
        // The layouts read different columns, so reusing a Slot 1 reader across
        // a quantization change would misread the canonical payload instead of
        // failing closed.
        assert_eq!(NODE_SCORE_COLUMNS.current, None);
        assert_eq!(NODE_SCORE_COLUMNS.length, 7);
        assert_eq!(NODE_SCORE_COLUMNS.payload, 8);
        assert_eq!(RERANK_POINT_COLUMNS.current, Some(7));
        assert_eq!(RERANK_POINT_COLUMNS.length, 8);
        assert_eq!(RERANK_POINT_COLUMNS.payload, 9);
    }

    /// The adjacency bound is the generation's own `physical_degree * 4`, so a
    /// generation built with a raised degree re-prepares a wider bound and a
    /// generation built with a lower one re-prepares a tighter bound.
    #[test]
    fn node_expand_bound_follows_the_generation_degree() {
        let names = test_storage_names();
        // `physical_degree` is `(degree as f32 * 1.3) as usize`, so the row cap
        // is exactly four bytes per physical-degree slot.
        let low = generation_build(8, QuantizationMode::None);
        let declared = generation_build(32, QuantizationMode::Auto);
        let raised = generation_build(64, QuantizationMode::Sq4);
        assert_eq!(
            (low.physical_degree(), declared.physical_degree()),
            (10, 41)
        );
        assert_eq!(raised.physical_degree(), 83);
        let bound = |build: &DiskAnnBuildParams| {
            node_expand_sql_for(&names, build.physical_degree()).expect("neighbor shape")
        };
        let (low_sql, declared_sql, raised_sql) = (bound(&low), bound(&declared), bound(&raised));
        assert!(low_sql.contains("length(neighbors)<=40"), "{low_sql}");
        assert!(
            declared_sql.contains("length(neighbors)<=164"),
            "{declared_sql}"
        );
        assert!(
            raised_sql.contains("length(neighbors)<=332"),
            "{raised_sql}"
        );
        // Every shape keeps the same identity columns and one packed key seek,
        // so only the bound moves with the generation.
        for sql in [&low_sql, &declared_sql, &raised_sql] {
            assert!(sql.contains(NODE_IDENTITY_COLUMNS), "{sql}");
            assert!(sql.contains("WHERE node_key=?1"), "{sql}");
            assert!(!sql.contains("vector"), "{sql}");
        }
        // An unrepresentable bound keeps the scalar path instead of preparing a
        // shape whose `physical_degree * 4` overflows.
        assert!(node_expand_sql_for(&names, usize::MAX).is_none());
    }

    /// A generation-change eviction advances `tier_b_epoch`, which makes the
    /// anchor lease the operation already holds stale. The commit must not
    /// charge it, must not demote resident Tier-B readers for it, and must not
    /// replace it: `x_close` -> `return_anchor` owns that anchor's gauge credit
    /// and finalizes a stale-epoch lease exactly once.
    #[test]
    fn stale_anchor_lease_is_never_charged_against_the_tier_b_budget() {
        let pool_epoch = 7u64;
        let current = AnchorLease {
            tier_b_epoch: pool_epoch,
            bytes: 900,
            reprepares: 0,
        };
        let stale = AnchorLease {
            tier_b_epoch: pool_epoch - 1,
            bytes: 900,
            reprepares: 0,
        };
        assert!(anchor_lease_charges(&current, pool_epoch));
        assert!(
            !anchor_lease_charges(&stale, pool_epoch),
            "an eviction already reclaimed these bytes"
        );
        // Charging the stale lease would exhaust this narrow Tier-B budget and
        // close the cursor, evicting the resident stamp/setup readers for bytes
        // that are no longer leased.
        let mut stale_cursor = ReaderAllowance::new(256);
        assert_eq!(
            stale_cursor.offer_non_closing(Some(200)),
            Some(200),
            "the whole budget stays available after the eviction"
        );
        assert_eq!(stale_cursor.remaining, 56);
        // Without the epoch guard those same bytes would close admission, which
        // is exactly the `evict_tier_b()` the guard has to prevent.
        let mut unguarded = ReaderAllowance::new(256);
        assert_eq!(unguarded.offer_non_closing(Some(stale.bytes)), None);
        assert_eq!(unguarded.remaining, 256);
        // A lease from the current epoch is still charged when it fits.
        let mut current_cursor = ReaderAllowance::new(1024);
        assert_eq!(
            current_cursor.offer_non_closing(Some(current.bytes)),
            Some(900)
        );
        assert_eq!(current_cursor.remaining, 124);
        // `return_anchor` finalizes a stale-epoch lease and decrements the
        // retained gauge exactly once, and every `evict()` (including
        // `evict_query_statements_if_generation_ne`) is what moves the epoch;
        // both halves are pinned by `diskann_store::query_statement_tests`.
    }

    /// Only raising `degree` or `build_list_size` above the declaration has to
    /// prove the query budget, so every default-only, downward or
    /// `alpha`/`quantization`-only override keeps the pre-gate behaviour the
    /// legacy tight-`cache_bytes` fixtures pin.
    #[test]
    fn override_budget_gate_only_gates_a_raised_degree_or_build_list() {
        let defaults = generation_build(32, QuantizationMode::Auto);
        // The declaration itself, and every override that resolves to it, is
        // never gated.
        assert!(!override_raises_build_params(&defaults, &defaults));
        // Downward tuning of either field, alone or together, is never gated.
        for params in [
            DiskAnnBuildParams {
                degree: 16,
                ..defaults
            },
            DiskAnnBuildParams {
                build_list_size: 50,
                ..defaults
            },
            DiskAnnBuildParams {
                degree: 2,
                build_list_size: 1,
                ..defaults
            },
        ] {
            assert!(!override_raises_build_params(&defaults, &params));
        }
        // `alpha` and `quantization` change neither the owner reservation nor
        // the core floor, so they are never gated even when they differ.
        for params in [
            DiskAnnBuildParams {
                alpha: 1.4,
                ..defaults
            },
            DiskAnnBuildParams {
                quantization: QuantizationMode::None,
                ..defaults
            },
            DiskAnnBuildParams {
                alpha: 1.0,
                quantization: QuantizationMode::Sq4,
                ..defaults
            },
        ] {
            assert!(!override_raises_build_params(&defaults, &params));
        }
        // Either raised field on its own has to prove the budget, and a degree
        // drop never excuses a build_list_size raise.
        for params in [
            DiskAnnBuildParams {
                degree: 33,
                ..defaults
            },
            DiskAnnBuildParams {
                build_list_size: 101,
                ..defaults
            },
            DiskAnnBuildParams {
                degree: 8,
                build_list_size: 150,
                ..defaults
            },
            DiskAnnBuildParams {
                degree: 64,
                build_list_size: 150,
                alpha: 1.3,
                quantization: QuantizationMode::Sq8,
            },
        ] {
            assert!(override_raises_build_params(&defaults, &params));
        }
    }

    // --- P0 D2.2/D2.4/D3.3 regression tests (T2/T3, Blocker 1-2) ------------

    /// `txn_is_clean` is the single fail-closed gate every cache probe and
    /// commit shares: only `SQLITE_TXN_NONE` and `SQLITE_TXN_READ` pass.
    #[test]
    fn txn_is_clean_accepts_none_and_read_and_fails_closed_otherwise() {
        assert!(txn_is_clean(ffi::SQLITE_TXN_NONE as c_int));
        assert!(txn_is_clean(ffi::SQLITE_TXN_READ as c_int));
        assert!(
            !txn_is_clean(-1),
            "an unreportable transaction state fails closed"
        );
        assert!(!txn_is_clean(ffi::SQLITE_TXN_WRITE as c_int));
        // The probe gate consumes exactly this predicate, so an unreadable state
        // refuses the cache like an uncommitted write transaction does.
        assert!(nav_cache_allowed(
            Some(100),
            200,
            false,
            true,
            ffi::SQLITE_TXN_READ as c_int
        ));
        for state in [-1, ffi::SQLITE_TXN_WRITE as c_int] {
            assert!(!nav_cache_allowed(Some(100), 200, false, true, state));
        }
    }

    /// One published generation shape for the pure-Rust query-path tests.
    fn generation_fixture(total_count: u64, degree: usize) -> Generation {
        Generation {
            generation_id: 1,
            job_id: 1,
            state: 2,
            source_revision: 1,
            source_hash: None,
            config_hash: [0; 32],
            total_count,
            eligible_count: total_count,
            root_local_id: Some(0),
            build: generation_build(degree, QuantizationMode::None),
        }
    }

    /// One bounded-filter-beam fixture: the declared table, the published
    /// generation shape and this operation's budget.
    fn filter_beam_fixture(
        degree: usize,
        total_count: u64,
        cache_bytes: usize,
        max_visits: usize,
    ) -> (DiskAnnTable, Generation, Budget) {
        let table = crate::diskann_store::test_table(
            crate::index_options::DiskAnnOptions::parse(
                "diskann(degree=4,build_list_size=4,search_list_size=4,max_visits=4096)",
            )
            .expect("filter beam options"),
        );
        let generation = generation_fixture(total_count, degree);
        let budget = Budget {
            visits: 0,
            max_visits,
            owner: 0,
            cache_bytes,
        };
        (table, generation, budget)
    }

    /// Every documented selectivity tier applies, and nothing below
    /// `inv_sel = 25` widens the beam at all.
    #[test]
    fn adaptive_filter_beam_scales_by_selectivity_tier() {
        let (table, generation, budget) = filter_beam_fixture(4, 10_000, 8 << 20, 1 << 20);
        let beam = |filter_len: usize| {
            adaptive_filter_l(
                &table,
                &generation,
                &budget,
                100,
                10,
                10_000,
                filter_len,
                false,
            )
        };
        // u5 (eligible / filter_len == 20) is below the gate: 1x, no widening.
        assert_eq!(beam(500), 100);
        // inv_sel == 25 -> 2x, inv_sel == 100 -> 4x, inv_sel == 200 -> 6x.
        assert_eq!(beam(400), 200);
        assert_eq!(beam(100), 400);
        assert_eq!(beam(50), 600);
        // An empty filter and an empty eligible set keep `base_l` exactly.
        assert_eq!(beam(0), 100);
        assert_eq!(
            adaptive_filter_l(&table, &generation, &budget, 100, 10, 0, 50, false),
            100
        );
    }

    /// Below the 16,384-visit gate the beam keeps `base_l`, so a tight
    /// `max_visits` fixture can never overrun its single traversal.
    #[test]
    fn adaptive_filter_beam_never_widens_below_the_visit_gate() {
        for max_visits in [548, 16_383] {
            let (table, generation, budget) = filter_beam_fixture(4, 800, 8 << 20, max_visits);
            // inv_sel == 25 would widen to 2x if the gate let it through.
            assert_eq!(
                adaptive_filter_l(&table, &generation, &budget, 10, 10, 800, 32, false),
                10,
                "max_visits {max_visits}"
            );
        }
    }

    /// An explicit search list at or above `ADAPTIVE_FILTER_MAX_L` is never
    /// widened or shrunk: the beam leaves `base_l = 900` exactly as written.
    #[test]
    fn adaptive_filter_beam_preserves_an_explicit_base_l_above_the_cap() {
        let (table, generation, budget) = filter_beam_fixture(4, 10_000, 8 << 20, 1 << 20);
        for filter_len in [50, 400, 500] {
            assert_eq!(
                adaptive_filter_l(
                    &table,
                    &generation,
                    &budget,
                    900,
                    10,
                    10_000,
                    filter_len,
                    false
                ),
                900,
                "filter_len {filter_len}"
            );
        }
    }

    /// The widened pass is admitted only when the descent, rerank, projection
    /// and shortfall reserves all fit `0.75 * max_visits`; otherwise the beam
    /// descends back to `base_l` instead of overrunning the visit counter.
    #[test]
    fn adaptive_filter_beam_caps_the_widened_pass_on_projection_and_shortfall() {
        // (a) The lazy projection's one-visit-per-row reserve alone decides a
        // 200 vs 100 outcome on the same canonical inputs.
        let (table, generation, budget) = filter_beam_fixture(4, 10_000, 8 << 20, 16_384);
        assert_eq!(
            adaptive_filter_l(&table, &generation, &budget, 100, 2_000, 10_000, 400, false),
            200
        );
        assert_eq!(
            adaptive_filter_l(&table, &generation, &budget, 100, 2_000, 10_000, 400, true),
            100
        );
        // (b) Descent + shortfall: an 800-wide pass plus the 4,000-id shortfall
        // reserve exceeds the tight cap, so the beam descends to `base_l`; the
        // same query under a 4x larger `max_visits` widens.
        let (table, generation, tight) = filter_beam_fixture(4, 100_000, 8 << 20, 16_384);
        assert_eq!(
            adaptive_filter_l(&table, &generation, &tight, 400, 10, 100_000, 4_000, false),
            400
        );
        let (_, _, loose) = filter_beam_fixture(4, 100_000, 8 << 20, 65_536);
        assert_eq!(
            adaptive_filter_l(&table, &generation, &loose, 400, 10, 100_000, 4_000, false),
            800
        );
    }

    /// `NavRoute::Local` still charges the leased retirement bitmap: with no
    /// admitted reader `graph_core_bytes()` hands core
    /// `head - retired_reserved - REPREPARE_HEADROOM` instead of HEAD's scalar
    /// `head`, so readers + bitmap + headroom + core never exceed the budget.
    #[test]
    fn local_route_charges_the_retirement_bitmap_inside_the_core_allowance() {
        let table =
            crate::diskann_store::test_table(crate::index_options::DiskAnnOptions::default());
        let head = 1_000_000usize;
        let retired_reserved = 4_096usize;
        let mut graph = PublishedGraph {
            table: &table,
            generation: generation_fixture(64, 4),
            revision: 1,
            budget: Budget {
                visits: 0,
                max_visits: 4_096,
                owner: 0,
                cache_bytes: head,
            },
            readers: Readers::new(),
            decode: Vec::new(),
            retired: Retired::Unavailable,
            retired_reserved: 0,
            fallback: false,
            carry: None,
            quant: None,
            nav_cache: None,
            nav_cap: 0,
            nav_commit_cap: 0,
            rowid_map_hit_noted: false,
            filter: None,
            scored_entries: Vec::new(),
            in_post_process: false,
            retain: true,
            schema_version: None,
            reserved_tier_b: 0,
            staged: Vec::new(),
            #[cfg(debug_assertions)]
            phase: Phase::Setup,
        };
        // No bitmap and no reader: HEAD's scalar value is passed unchanged.
        assert_eq!(graph.readers.admitted_total(), 0);
        assert_eq!(graph.graph_core_bytes(), head);
        // The local route leases the bitmap into `retired`, so the core
        // allowance reserves the bitmap AND the reprepare headroom exactly once
        // even though `admitted_total()` is still zero.
        graph.retired_reserved = retired_reserved;
        assert_eq!(
            graph.readers.admitted_total(),
            0,
            "a leased bitmap is not a reader"
        );
        assert_eq!(
            graph.graph_core_bytes(),
            head - retired_reserved - REPREPARE_HEADROOM
        );
        // The local route subtracts its own Tier-B reservation from that same
        // value, so the whole sum still fits `head` byte-exactly.
        graph.reserved_tier_b = 2_048;
        let core = graph
            .graph_core_bytes()
            .saturating_sub(graph.reserved_tier_b);
        assert_eq!(
            retired_reserved + REPREPARE_HEADROOM + graph.reserved_tier_b + core,
            head
        );
    }

    /// A pooled survivor whose reprepare can no longer be measured leaves
    /// through the pool, so `QUERY_STMT_RETAINED` returns to its exact balance;
    /// a never-admitted survivor is only finalized and never moves the gauge.
    #[test]
    fn unmeasured_pooled_survivor_releases_exactly_one_gauge_credit() {
        let _guard = query_stmt_counter_lock();
        instrumentation::reset_query_stmt_counters();
        let table =
            crate::diskann_store::test_table(crate::index_options::DiskAnnOptions::default());
        let mut pool = table.query_statements();
        pool.set_admitted_cap(usize::MAX);
        let before = instrumentation::vectorlite_test_query_stmt_retained();
        assert!(pool.try_admit_within_cap(
            QSLOT_NODE_EXPAND,
            RetainedQueryStmt {
                statement: crate::sqlite::test_statement(),
                bytes: 2_048,
                reprepares: 0,
            },
        ));
        // Checking the reader out for the traversal keeps its credit: it is
        // still retained until it is put back or discarded.
        let taken = pool.take(QSLOT_NODE_EXPAND).expect("admitted reader");
        assert_eq!(
            instrumentation::vectorlite_test_query_stmt_retained(),
            before + 1
        );
        // The fixture statement owns no host VM, so a moved reprepare counter can
        // no longer be measured - exactly the survivor the commit sees after a
        // transparent reprepare.
        let mut bytes = taken.bytes;
        let mut reprepares = i32::MIN;
        assert!(!refresh_retained_measurement(
            &taken.statement,
            &mut bytes,
            &mut reprepares
        ));
        release_unmeasured_survivor(&mut pool, taken.statement, bytes, reprepares, true);
        assert_eq!(
            instrumentation::vectorlite_test_query_stmt_retained(),
            before,
            "discard_taken released the taken survivor's only credit"
        );
        assert_eq!(pool.slot_bytes(QSLOT_NODE_EXPAND), 0);
        // A never-admitted survivor is finalized directly: the gauge never moves.
        release_unmeasured_survivor(
            &mut pool,
            crate::sqlite::test_statement(),
            512,
            i32::MIN,
            false,
        );
        assert_eq!(
            instrumentation::vectorlite_test_query_stmt_retained(),
            before
        );
        instrumentation::reset_query_stmt_counters();
    }

    /// A filtered `quantization=none` entry never installs a `RowidMap` and is
    /// never pinned, so a warm commit can never leak `pin_rowid_map == true`
    /// into the entry the next operation takes.
    #[test]
    fn unquantized_filtered_entries_never_pin_a_rowid_map() {
        let key = nav_key(7);
        // The gate refuses a filtered adjacency-only entry: no map, no pin.
        let adjacency = NavCache::new_unquantized(key);
        assert!(adjacency.rowid_map().is_none());
        assert!(!rowid_map_pin_needed(&adjacency, true));
        assert!(!adjacency.is_rowid_map_pinned());
        // A quantized entry without an admitted map is refused too: the pin may
        // only describe a map the entry actually retains.
        let quantized = quantized_cache(key);
        assert!(quantized.rowid_map().is_none());
        assert!(!rowid_map_pin_needed(&quantized, true));
        assert!(!quantized.is_rowid_map_pinned());
        // Only a filtered quantized entry that holds a map is pinned.
        let mut mapped = quantized_cache(key);
        mapped.set_rowid_map(RowidMap::try_from_vec(vec![1, 2, 3]).expect("rowid map"));
        assert!(!rowid_map_pin_needed(&mapped, false));
        assert!(rowid_map_pin_needed(&mapped, true));
        // A leaked pin is not inert: it suppresses the shrink that releases the
        // map. The commit block's defensive clear is what releases it again.
        let map_bytes = 3 * 8 + size_of::<RowidMap>();
        mapped.set_pin_rowid_map(true);
        assert!(mapped.shrink_to(mapped.base_bytes() + map_bytes));
        assert!(
            mapped.rowid_map().is_some(),
            "a pinned map survives the shrink"
        );
        let mut committed = quantized_cache(key);
        committed.set_rowid_map(RowidMap::try_from_vec(vec![1, 2, 3]).expect("rowid map"));
        committed.set_pin_rowid_map(false);
        assert!(committed.shrink_to(committed.base_bytes()));
        assert!(
            committed.rowid_map().is_none(),
            "the unpinned map is the shrink's first victim"
        );
    }
}
