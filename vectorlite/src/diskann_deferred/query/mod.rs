//! Operation-local, read-only search of one published Format 7 generation.
//! The metadata cursor anchors every read and all accepted projected bytes.
//! Native ID zero is ordinary data; the only frozen start point is explicit N.
//!
//! Format 7 addresses every published node by one packed `node_key` INTEGER
//! PRIMARY KEY, so the graph shapes are single `rowid=?` seeks and adjacency is
//! a four-byte `native_local_id` list. A quantized generation additionally
//! navigates on page-local code slabs (`diskann_generation_codes`) admitted from
//! the separate post-reader surplus slice, then reranks its bounded top-R
//! candidates against canonical FP32 vectors; `quantization=none`, a declined
//! slice and the three-table fallback all keep the exact FP32 traversal.
use std::collections::HashMap;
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
    RetainedQueryStmt, StorageNames, QSLOT_CURRENT_VERIFY, QSLOT_EXACT_IN_CHUNK, QSLOT_EXACT_POINT,
    QSLOT_EXACT_UNFILTERED, QSLOT_GENERATION, QSLOT_NODE_EXPAND, QSLOT_NODE_IDENTITY,
    QSLOT_PRAGMA_DATA_VERSION, QSLOT_PRAGMA_SCHEMA_VERSION, QSLOT_RERANK_CHUNK, QSLOT_RERANK_POINT,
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
/// Shape-stable point-reader width for rerank and exact IN probes.
const POINT_CHUNK: usize = 16;
/// Largest effective search list the low-selectivity adaptive beam may choose.
const ADAPTIVE_FILTER_MAX_L: usize = 800;
/// Largest multiplicative widening the low-selectivity adaptive beam may apply.
const ADAPTIVE_FILTER_MAX_SCALE: usize = 6;
/// Adaptive widening is disabled below this per-operation visit cap, so tight
/// `max_visits` fixtures always keep their exact `base_l` behaviour.
const ADAPTIVE_FILTER_MIN_MAX_VISITS: usize = 16_384;

mod counters;
mod eligibility;
mod exact;
mod knn;
mod navigation;
mod pool;
mod projection;
mod shapes;

use counters::*;
use eligibility::*;
use exact::*;
use navigation::*;
use pool::*;
#[cfg(test)]
use projection::*;
use shapes::*;

#[cfg(all(test, debug_assertions))]
pub(crate) use counters::query_stmt_retained;
#[cfg(debug_assertions)]
pub(crate) use counters::reset_query_counters;
pub(crate) use counters::{
    note_nav_cache_bytes, note_nav_cache_eviction, note_query_stmt_eviction,
    note_query_stmt_retained_add, note_query_stmt_retained_remove,
};
pub(crate) use eligibility::admit_override_query_budget;
pub(crate) use knn::knn;
pub(crate) use projection::project_lazy_row;

#[cfg(test)]
mod tests;
