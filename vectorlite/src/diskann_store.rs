//! SQLite-authoritative deferred DiskANN canonical/version storage (Format 7).
//! Mutations remain inside the ordinary two-row journal carrier. No constructor,
//! graph traversal, runtime, background work, recovery write, or GC is performed
//! by canonical DML or open. All names refer to the borrowed host connection.
use crate::batch_input::BatchView;
use crate::core::{SearchFilter, SearchResult};
use crate::diskann_core::{StoredVector, ValidatedVector, VectorValidationError};
use crate::ffi;
use crate::index_error::IndexError;
use crate::index_options::{
    DiskAnnBuildParams, DiskAnnOptions, QuantizationMode, MAX_ADJACENCY_BYTES, MAX_ALPHA_BITS,
    MIN_ALPHA_BITS,
};
use crate::ops;
use crate::sqlite::{qualified_name, quote_identifier, Connection, Statement, Step};
use crate::vector_space::{DistanceType, NamedVectorSpace, VectorType};
use std::cell::{Cell, RefCell, RefMut};
use std::mem::size_of;
type Result<T> = std::result::Result<T, IndexError>;
pub(crate) const FORMAT_VERSION: i64 = 7;
pub(crate) const MAX_DESCRIPTOR_BYTES: usize = 16 * 1024;
const MAX_ID: u64 = i64::MAX as u64;
const MAX_INSERT_BATCH: usize = 32;
/// Upper bound on the SQLite VM memory one table's retained write statements may
/// hold, matching the query reader cap.
const MAX_WRITER_BYTES: usize = 256 * 1024;
/// Reserve above the admitted writers for SQLite's transparent reprepare growth
/// after DDL, which rewrites a retained statement's compiled program in place.
const WRITER_REPREPARE_HEADROOM: usize = 16 * 1024;
#[path = "diskann_deferred/codec.rs"]
pub(crate) mod codec;
use codec::*;
#[path = "diskann_deferred/import.rs"]
pub(crate) mod import;
#[path = "diskann_deferred/jobs.rs"]
pub(crate) mod jobs;
#[path = "diskann_deferred/lifecycle.rs"]
pub(crate) mod lifecycle;
#[path = "diskann_deferred/nav_cache.rs"]
pub(crate) mod nav_cache;
#[path = "diskann_deferred/schema.rs"]
mod schema;

/// Qualified names are immutable across callbacks; rollback cannot poison them.
#[derive(Clone, Debug)]
pub(crate) struct StorageNames {
    pub(crate) schema: String,
    pub(crate) table: String,
    pub(crate) meta: String,
    pub(crate) entries: String,
    pub(crate) current: String,
    pub(crate) generations: String,
    pub(crate) graph_nodes: String,
    pub(crate) generation_codes: String,
    pub(crate) generation_retired: String,
    pub(crate) jobs: String,
    pub(crate) snapshot_map: String,
    pub(crate) txn: String,
}
impl StorageNames {
    pub(crate) fn base(&self, suffix: &str) -> String {
        format!("{}_{}", self.table, suffix)
    }
    /// The ten shadow-table base names in layout order, exactly as SQLite
    /// stores them in `sqlite_schema.name`. The query-side mutation stamp binds
    /// only these names, never the catalog version or unrelated tables.
    pub(crate) fn shadow_bases(&self) -> Vec<String> {
        schema::LAYOUTS
            .iter()
            .map(|layout| self.base(layout.suffix))
            .collect()
    }
    pub(crate) fn qualified(&self, suffix: &str) -> Result<String> {
        qualified_name(&self.schema, &self.base(suffix))
    }
    pub(crate) fn new(schema: &str, table: &str) -> Result<Self> {
        let name = |suffix| qualified_name(schema, &format!("{table}_{suffix}"));
        Ok(Self {
            schema: schema.into(),
            table: table.into(),
            meta: name("diskann_meta")?,
            entries: name("diskann_entries")?,
            current: name("diskann_current")?,
            generations: name("diskann_generations")?,
            graph_nodes: name("diskann_graph_nodes")?,
            generation_codes: name("diskann_generation_codes")?,
            generation_retired: name("diskann_generation_retired")?,
            jobs: name("diskann_jobs")?,
            snapshot_map: name("diskann_snapshot_map")?,
            txn: name("diskann_txn")?,
        })
    }
}

pub(crate) struct DiskAnnTable {
    connection: Connection<'static>,
    names: StorageNames,
    space: NamedVectorSpace,
    options: DiskAnnOptions,
    descriptor: serde_json::Value,
    /// Canonical serialization of `descriptor`, produced once when the table is
    /// opened (P3b). The per-query descriptor check compares stored bytes against
    /// it and skips the JSON parse on equality; any difference still goes through
    /// `codec::validate_descriptor`'s unchanged value comparison.
    descriptor_bytes: Vec<u8>,
    vector_bytes: usize,
    /// Non-Send retained writer statements, finalized in Drop before the
    /// borrowed host connection can close.
    writer: RefCell<WriterStatements>,
    /// Connection-scoped retained read-only query statements (D3.2). It is
    /// evicted by every boundary that invalidates a retained read set, so it can
    /// never coexist with `writer`.
    query_stmts: RefCell<QueryStatements>,
    /// Connection-local, strictly non-authoritative navigation cache for the
    /// generation this table last queried (D1). It holds only owned Rust buffers:
    /// no SQLite handle, statement or BLOB survives a query in it.
    nav_cache: RefCell<Option<nav_cache::NavCache>>,
    /// True while a [`NavCacheLease`] owns the taken cache. A nested call then
    /// runs uncached instead of borrowing the cell twice or double-spending the
    /// same `cache_bytes` budget.
    nav_cache_in_use: Cell<bool>,
}
impl Drop for DiskAnnTable {
    fn drop(&mut self) {
        // The navigation cache is pure Rust memory, so it only has to be released
        // before the fields it was budgeted against go away (D2.4).
        self.evict_nav_cache();
        // D5: retained statements are finalized here, on the callback thread,
        // before the table (and its connection borrow) goes away. A deferred
        // finalize error is unreportable at this point and a statement is only
        // ever retained after it drained to DONE, so no step error can be lost.
        // The query pool goes first: its slots may still hold a leased-anchor
        // gauge credit that only this eviction may release.
        self.evict_query_statements();
        self.writer.get_mut().evict();
    }
}

/// RAII lease over one table's navigation cache (D1).
///
/// While the lease is alive the table reports the cache as in use, so any nested
/// entry point returns `None` and serves the uncached path rather than panicking
/// on a `RefCell` borrow or spending the same budget twice. Dropping the lease
/// without [`NavCacheLease::commit`] discards the taken cache - the shape every
/// error, `SQLITE_BUSY` and write-transaction exit takes - and always restores
/// the table's availability.
pub(crate) struct NavCacheLease<'a> {
    table: &'a DiskAnnTable,
    cached: Option<nav_cache::NavCache>,
}

impl NavCacheLease<'_> {
    /// Takes the leased cache out of the guard so the operation can mutate it.
    pub(crate) fn take(&mut self) -> Option<nav_cache::NavCache> {
        self.cached.take()
    }

    /// Restores a cache for the next operation, after the query proved that it
    /// still describes the same, still-committed generation.
    pub(crate) fn commit(mut self, cache: nav_cache::NavCache) {
        self.cached = Some(cache);
        *self.table.nav_cache.borrow_mut() = self.cached.take();
    }
}

impl Drop for NavCacheLease<'_> {
    fn drop(&mut self) {
        // Unconditional, including the committing path: the next operation must
        // always be able to lease again.
        self.table.nav_cache_in_use.set(false);
    }
}
pub(crate) struct QueryRows {
    pub(crate) results: Vec<SearchResult>,
    pub(crate) projection: QueryProjection,
    pub(crate) anchor: Statement<'static>,
    /// Set only when the anchor is currently admitted into `QSLOT_META_ANCHOR`
    /// (or freshly registered for it). `None` marks a transient anchor that
    /// `x_close`/`x_filter` finalizes without touching the retained gauge.
    pub(crate) anchor_lease: Option<AnchorLease>,
}

/// How one query rows result carries its projected vector bytes (D1.1).
///
/// `select_rowids()` keeps the eager representation; graph queries let
/// `x_column(COL_VECTOR)` resolve each row lazily from the cursor's live
/// snapshot anchor, so a `SELECT rowid, distance` never copies a vector.
pub(crate) enum QueryProjection {
    /// No vector projection requested.
    None,
    /// Eagerly materialized rows, kept unchanged for `select_rowids()`.
    Eager(Vec<Vec<u8>>),
    /// Resolved per row inside `x_column(COL_VECTOR)`.
    Lazy(LazyProjection),
}

/// Pure Rust state one cursor needs to resolve a projected vector lazily.
///
/// It holds no SQLite handle and no callback context: every read happens inside
/// the cursor's live `snapshot_anchor` within `x_column(COL_VECTOR)`. T3 fills
/// these fields in `knn()` and consumes them in `project_lazy_row()`.
pub(crate) struct LazyProjection {
    pub(crate) generation_id: u64,
    /// The exact build parameters this generation's graph was built with, so a
    /// projection read re-derives the same adjacency bound as the query did.
    pub(crate) build: DiskAnnBuildParams,
    pub(crate) source_revision: u64,
    pub(crate) total_count: u64,
    pub(crate) eligible_count: u64,
    pub(crate) root_local_id: Option<u64>,
    pub(crate) changes_stamp: i64,
    pub(crate) shadow_stamp: nav_cache::ShadowStamp,
    pub(crate) schema_version_stamp: Option<i64>,
    /// Index-aligned with `QueryRows::results`; carries the exact `entry_id`
    /// scored by a quantized rerank and `None` on other routes.
    pub(crate) scored_entries: Vec<Option<u64>>,
    /// Set when `x_filter` already proved current-table membership and charged
    /// the winning rows' owner visits, so `x_column` must not charge again.
    pub(crate) current_verified_in_filter: bool,
    pub(crate) remaining_visits: usize,
    pub(crate) total_visits_so_far: usize,
    pub(crate) projection_admitted: bool,
    /// One-row repeat cache so a second `COL_VECTOR` reference on the same row
    /// executes no SQL and charges no second visit.
    pub(crate) cached_row: Option<(usize, Vec<u8>)>,
}
/// IDs are committed non-reused allocators; rolled-back IDs never escape SQL.
#[derive(Clone, Debug)]
pub(crate) struct Metadata {
    pub(crate) instance_id: [u8; 16],
    pub(crate) revision: u64,
    pub(crate) next_entry_id: u64,
    pub(crate) next_job_id: u64,
    pub(crate) next_generation_id: u64,
    /// Committed fences are never reused; only T3 controls allocate this value.
    pub(crate) next_fence: u64,
    /// Last examined historical entry; zero resets the bounded lifecycle scan.
    pub(crate) cleanup_entry_id: u64,
    pub(crate) canonical_count: u64,
    pub(crate) retired_count: u64,
    pub(crate) published_generation: Option<u64>,
    pub(crate) candidate_generation: Option<u64>,
    pub(crate) active_job: Option<u64>,
}
#[derive(Debug)]
pub(crate) struct EntryRecord {
    pub(crate) entry_id: u64,
    pub(crate) public_rowid: u64,
    pub(crate) created_revision: u64,
    pub(crate) retired_revision: Option<u64>,
    pub(crate) vector: Vec<u8>,
}
#[derive(Debug)]
pub(crate) struct Generation {
    pub(crate) generation_id: u64,
    pub(crate) job_id: u64,
    pub(crate) state: u64,
    pub(crate) source_revision: u64,
    pub(crate) source_hash: Option<[u8; 32]>,
    pub(crate) config_hash: [u8; 32],
    pub(crate) total_count: u64,
    pub(crate) eligible_count: u64,
    pub(crate) root_local_id: Option<u64>,
    /// The exact build parameters this generation was built with (Format 7).
    pub(crate) build: DiskAnnBuildParams,
}
/// Graph payloads retain native local IDs, including LIVE zero and frozen N.
#[allow(dead_code)] // T5/T6 consume these checked operation-local records.
#[derive(Debug)]
pub(crate) struct GraphNodeRecord {
    pub(crate) native_local_id: u64,
    pub(crate) entry_id: Option<u64>,
    pub(crate) frozen_vector: Option<Vec<u8>>,
    /// Four-byte `native_local_id` slots in stored order (Format 7 adjacency).
    pub(crate) neighbors: Vec<u32>,
}
/// Durable progress is authoritative; no state here survives a callback.
#[allow(dead_code)] // Snapshot/control registration is integrated by the lead.
#[derive(Debug)]
pub(crate) struct Job {
    pub(crate) job_id: u64,
    pub(crate) generation_id: u64,
    pub(crate) parent_generation: Option<u64>,
    pub(crate) cutoff_revision: u64,
    pub(crate) cutoff_entry_id: u64,
    /// Opaque resumable SHA chain; T3 defines seed/progress, not storage.
    pub(crate) snapshot_chain: [u8; 32],
    pub(crate) fence: u64,
    pub(crate) owner_nonce: Option<[u8; 16]>,
    pub(crate) phase: u64,
    pub(crate) expected_count: u64,
    pub(crate) scan_entry_id: u64,
    pub(crate) captured_count: u64,
    pub(crate) import_cursor: u64,
    pub(crate) validation_cursor: u64,
    pub(crate) cleanup_cursor: u64,
    pub(crate) source_hash: Option<[u8; 32]>,
    pub(crate) config_hash: [u8; 32],
    pub(crate) candidate_hash: Option<[u8; 32]>,
    pub(crate) failure_code: Option<i64>,
    /// The exact build parameters this job was prepared with (Format 7).
    pub(crate) build: DiskAnnBuildParams,
}
fn optional_id(s: &Statement<'_>, column: usize, name: &str) -> Result<Option<u64>> {
    if s.column_is_null(column)? {
        Ok(None)
    } else {
        Ok(Some(nonnegative(s, column, name)?))
    }
}
/// Drains one statement to DONE. A statement that never reaches DONE is an
/// error, so a retained slot can never be reset from a half-executed statement.
fn drain(statement: &mut Statement<'_>) -> Result<()> {
    while statement.step()? == Step::Row {}
    Ok(())
}
fn done(mut statement: Statement<'_>) -> Result<()> {
    drain(&mut statement)?;
    statement.finish()
}

/// Stable slot numbering for the retained per-row write statements (D5).
///
/// The five catalog pragma shapes already bind the layout name as a parameter, so
/// one retained statement per shape serves all eight layouts: SQLite replaces a
/// per-layout compile with an argument. Each slot has exactly one SQL text,
/// derived only from immutable per-table state (qualified names, vector bytes,
/// physical degree, schema), so a retained statement is never reused for a
/// different statement.
const SLOT_CATALOG_KIND: usize = 0;
const SLOT_CATALOG_COLUMNS: usize = 1;
const SLOT_CATALOG_INDEX_LIST: usize = 2;
const SLOT_CATALOG_INDEX_INFO: usize = 3;
const SLOT_CATALOG_FOREIGN_KEYS: usize = 4;
const SLOT_GUARD_INDEX_LIST: usize = 5;
const SLOT_GUARD_FOREIGN_KEYS: usize = 6;
const SLOT_GUARD_ROWS: usize = 7;
const SLOT_GUARD_TRIGGER: usize = 8;
const SLOT_GUARD_TEMP_TRIGGER: usize = 9;
const SLOT_JOURNAL_MODE: usize = 10;
const SLOT_FORMAT: usize = 11;
const SLOT_METADATA: usize = 12;
const SLOT_GENERATION: usize = 13;
const SLOT_GRAPH_NODE: usize = 14;
const SLOT_JOB: usize = 15;
const SLOT_LIVE_ID: usize = 16;
const SLOT_INSERT_ENTRY: usize = 17;
const SLOT_INSERT_CURRENT: usize = 18;
const SLOT_UPDATE_METADATA: usize = 19;
const SLOT_RETIRE_NODE: usize = 20;
const SLOT_RETIRE_ELIGIBLE: usize = 21;
const SLOT_RETIRE_ENTRY: usize = 22;
const SLOT_RETIRE_CURRENT: usize = 23;
/// Per-use, non-retained insert into `generation_retired`. It sits outside
/// `retains_statement`'s retained range deliberately: retained DML re-executed
/// inside the journal carrier would stale the carrier's cached key (11-17).
const SLOT_RETIRE_RETIRED: usize = 24;

/// Whether a slot may be retained across uses.
///
/// Only read-only statements are retained. Retaining a DML statement and
/// re-executing it from inside the journal-carrier callback makes SQLite's
/// debug build abort in `sqlite3BtreeInsert` ("BTCF_ValidNKey", the
/// BTREE_SAVEPOSITION branch) as soon as the carrier resumes its own
/// one-pass UPDATE: the nested write leaves the outer cursor's cached key
/// stale. Release builds compile that assertion out, so this is not merely a
/// debug-build inconvenience - it is a state inconsistency we do not want to
/// ship. The measured cost of the four write statements is small next to the
/// read paths (catalog, guard, journal, format, metadata, identity, live-id),
/// which stay retained.
const fn retains_statement(slot: usize) -> bool {
    slot <= SLOT_LIVE_ID
}
/// Number of retained writer slots; every slot is lazy and may stay empty.
const WRITER_SLOTS: usize = 25;

/// Proof that the frontend's pre-write live-id probe already observed a public
/// rowid absent in this callback, so insertion must not probe a second time.
///
/// The token is produced only where that probe runs (the virtual-table insert
/// branch) and consumed only by insert(), which keeps the single probe before
/// every write.
#[derive(Clone, Copy, Debug)]
pub(crate) struct LiveIdProbe(());

impl LiveIdProbe {
    /// Records the frontend's completed live-id probe.
    ///
    /// Callers must have executed this table's live-id probe for the inserted
    /// rowid earlier in the same callback, before any write.
    pub(crate) fn after_frontend_probe() -> Self {
        Self(())
    }
}

/// Space a retained writer set may occupy: cache_bytes minus the canonical
/// workspace reservation and the reprepare headroom, capped by MAX_WRITER_BYTES.
fn writer_allowance(cache_bytes: usize, floor: usize, reservation: usize) -> usize {
    cache_bytes
        .saturating_sub(floor)
        .saturating_sub(reservation)
        .saturating_sub(WRITER_REPREPARE_HEADROOM)
        .min(MAX_WRITER_BYTES)
}

/// One retained statement plus the budget evidence that admitted it.
struct Retained {
    statement: Statement<'static>,
    /// MEMUSED at admission, refreshed after any transparent reprepare.
    bytes: usize,
    /// REPREPARE counter sampled at that measurement.
    reprepares: i32,
}

/// Admission state of a table's retained writer set.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Admission {
    /// Measured statements may still be retained.
    Open,
    /// The measured envelope is spent; this set keeps what it proved and
    /// prepares everything else per use until a new budget re-opens admission.
    Full,
    /// SQLite reported no MEMUSED for a statement, so nothing is ever retained
    /// for this table: exactly today's prepare/finalize behaviour.
    Unavailable,
}

/// Per-table retained statement set for the per-row write path (D5-D7).
///
/// Every retained statement binds copied values only: no scoped pointer, no
/// borrowed sqlite3_value, and no callback lease. A statement is taken out of
/// its slot while it runs and is only put back after it drained to DONE, so a
/// statement left on ROW or in FAILED is finalized instead of reused.
struct WriterStatements {
    slots: [Option<Retained>; WRITER_SLOTS],
    /// Workspace reservation the allowance was computed against.
    reservation: usize,
    /// Largest aggregate MEMUSED this set may retain.
    allowance: usize,
    admission: Admission,
    /// Only the per-row write path enables retention.
    armed: bool,
    /// Set while a maintenance/control operation owns the budget. Retention is
    /// refused for the whole operation, including the carrier's own pre-guard
    /// arm, so the set cannot be re-admitted underneath it.
    suppressed: bool,
}

impl WriterStatements {
    fn new() -> Self {
        Self {
            slots: std::array::from_fn(|_| None),
            reservation: 0,
            allowance: 0,
            admission: Admission::Open,
            armed: false,
            suppressed: false,
        }
    }
    fn take(&mut self, slot: usize) -> Option<Retained> {
        self.slots.get_mut(slot).and_then(Option::take)
    }
    /// Summed measurements of the retained statements, so a transparent
    /// reprepare is accounted at its new size rather than its admission size.
    fn aggregate(&self) -> usize {
        self.slots
            .iter()
            .flatten()
            .map(|retained| retained.bytes)
            .sum()
    }
    /// Drops the retained set and closes retention for the rest of this callback
    /// sequence, so a query or maintenance operation started after the drop
    /// cannot re-admit statements against the budget it just claimed. The next
    /// write-path arm re-opens it.
    fn release(&mut self) {
        self.evict();
        self.armed = false;
        if self.admission == Admission::Full {
            self.admission = Admission::Open;
        }
    }
    /// Finalizes every retained statement. Eviction is a budget decision, so a
    /// cleanup error never replaces a primary result.
    fn evict(&mut self) {
        for slot in &mut self.slots {
            if let Some(retained) = slot.take() {
                let _ = retained.statement.finish();
            }
        }
    }
    /// Re-derives the envelope for a callback's workspace reservation.
    ///
    /// A tighter reservation evicts the set only when its measured footprint no
    /// longer fits; a looser or unchanged one keeps it. A permanently
    /// unavailable measurement is never re-opened.
    fn arm(&mut self, reservation: usize, allowance: usize) {
        // A suppressed set stays empty: the operation that suppressed it owns
        // the budget, including through any carrier pre-guard that calls here.
        if self.suppressed {
            self.evict();
            self.armed = false;
            return;
        }
        if !self.armed || self.reservation != reservation {
            if self.aggregate() > allowance {
                self.evict();
            }
            if self.admission == Admission::Full {
                self.admission = Admission::Open;
            }
            self.reservation = reservation;
            self.allowance = allowance;
        }
        self.armed = true;
        if self.admission == Admission::Open && allowance == 0 {
            self.admission = Admission::Full;
        }
    }
    /// Takes ownership of a completed statement when the measured budget admits
    /// it; otherwise finalizes it and keeps today's per-use behaviour.
    fn admit(&mut self, slot: usize, statement: Statement<'static>) {
        if !retains_statement(slot) || !self.armed || self.admission != Admission::Open {
            let _ = statement.finish();
            return;
        }
        let Some(bytes) = statement.memory_used() else {
            // D7: unavailable MEMUSED means scalar fallback, not a free statement.
            self.admission = Admission::Unavailable;
            self.evict();
            let _ = statement.finish();
            return;
        };
        if self.aggregate().saturating_add(bytes) > self.allowance {
            // Admission ends at the first statement that does not fit; the
            // already admitted slots keep their measured proof.
            self.admission = Admission::Full;
            let _ = statement.finish();
            return;
        }
        let reprepares = statement.reprepares();
        if let Some(target) = self.slots.get_mut(slot) {
            *target = Some(Retained {
                statement,
                bytes,
                reprepares,
            });
        }
    }
    /// Re-measures a statement whose compiled program was transparently rebuilt.
    ///
    /// Growth beyond the admitted envelope demotes the whole set to today's
    /// per-use behaviour rather than letting an estimate drift.
    fn settle(&mut self, slot: usize, mut retained: Retained) {
        let reprepares = retained.statement.reprepares();
        if reprepares != retained.reprepares {
            let Some(bytes) = retained.statement.memory_used() else {
                self.admission = Admission::Unavailable;
                let _ = retained.statement.finish();
                self.evict();
                return;
            };
            retained.bytes = bytes;
            retained.reprepares = reprepares;
        }
        if let Some(target) = self.slots.get_mut(slot) {
            *target = Some(retained);
        }
        if self.aggregate() > self.allowance {
            self.admission = Admission::Full;
            self.evict();
        }
    }
}

/// Stable slot numbering for the fourteen retained read-only query statements
/// (D3.2/P3c).
///
/// Tier-A slots (0..=5) are the per-route readers admitted inside the query's
/// reader allowance. Tier-B slots (6..=15) are the setup/pragma statements, the
/// lazily admitted frozen-root score reader, the exact route's frozen-root
/// node reader, and the shape-stable chunked point readers, whose retention is
/// bounded by the pre-`open_navigation` `tier_b_budget` split. Every slot holds
/// only a `SELECT` or a read-only `PRAGMA`: no DML and no borrowed pointer ever
/// survives a callback.
pub(crate) const QSLOT_NODE_EXPAND: usize = 0;
pub(crate) const QSLOT_RERANK_POINT: usize = 1;
pub(crate) const QSLOT_NODE_IDENTITY: usize = 2;
pub(crate) const QSLOT_EXACT_UNFILTERED: usize = 3;
pub(crate) const QSLOT_EXACT_POINT: usize = 4;
pub(crate) const QSLOT_CURRENT_VERIFY: usize = 5;
pub(crate) const QSLOT_META_ANCHOR: usize = 6;
pub(crate) const QSLOT_SHADOW_STAMP: usize = 7;
pub(crate) const QSLOT_GENERATION: usize = 8;
pub(crate) const QSLOT_RETIRED_COUNT: usize = 9;
pub(crate) const QSLOT_PRAGMA_DATA_VERSION: usize = 10;
pub(crate) const QSLOT_PRAGMA_SCHEMA_VERSION: usize = 11;
/// The frozen root's node-row score read. It is admitted lazily from
/// `PublishedGraph::score_vector` on the exact FP32 routes, so a warm
/// `quantization=none` query neither prepares nor finalizes it. Quantized
/// routes score the root from their setup-time code distance and never touch it.
pub(crate) const QSLOT_ROOT_SCORE: usize = 12;
/// The exact route's frozen-root node read (P3c). It runs the same
/// `graph_node_sql` shape as `read_graph_node`, so the adjacency validation
/// (`decode_u32_ids` length bound, self edges, duplicates) still runs on every
/// exact-route query; the vector-only `QSLOT_ROOT_SCORE` shape could not serve
/// it. It is a Tier-B slot: a warm query returns it through `with_pooled_reader`
/// only inside the exact envelope the route just committed to.
pub(crate) const QSLOT_ROOT_NODE: usize = 13;
/// Shape-stable `IN (?1…?16)` rerank reader. Admitted lazily after the first
/// quantized rerank so a warm query does not re-prepare the chunk SQL.
pub(crate) const QSLOT_RERANK_CHUNK: usize = 14;
/// Shape-stable `IN (?2…?17)` exact-IN reader. Admitted lazily after the first
/// exact `rowid IN` probe so a warm filtered query does not re-prepare.
pub(crate) const QSLOT_EXACT_IN_CHUNK: usize = 15;
/// Total read-only query slots (Tier-A plus Tier-B).
pub(crate) const QUERY_SLOTS: usize = 16;
/// First Tier-B slot: slots at or above this index are setup/pragma reads.
pub(crate) const QUERY_TIER_A_SLOTS: usize = 6;

/// Compile-time slot map: every slot index appears exactly once, at its own
/// position, so the numbering above can never drift or collide while T3 wires
/// the slots into the query path.
const _: [usize; QUERY_SLOTS] = [
    QSLOT_NODE_EXPAND,
    QSLOT_RERANK_POINT,
    QSLOT_NODE_IDENTITY,
    QSLOT_EXACT_UNFILTERED,
    QSLOT_EXACT_POINT,
    QSLOT_CURRENT_VERIFY,
    QSLOT_META_ANCHOR,
    QSLOT_SHADOW_STAMP,
    QSLOT_GENERATION,
    QSLOT_RETIRED_COUNT,
    QSLOT_PRAGMA_DATA_VERSION,
    QSLOT_PRAGMA_SCHEMA_VERSION,
    QSLOT_ROOT_SCORE,
    QSLOT_ROOT_NODE,
    QSLOT_RERANK_CHUNK,
    QSLOT_EXACT_IN_CHUNK,
];

/// One retained read-only query statement plus the budget evidence around it.
pub(crate) struct RetainedQueryStmt {
    pub(crate) statement: Statement<'static>,
    /// MEMUSED at admission, refreshed after any transparent reprepare.
    pub(crate) bytes: usize,
    /// REPREPARE counter sampled at that measurement.
    pub(crate) reprepares: i32,
}

/// Accounting proof that one checked-out `QSLOT_META_ANCHOR` is still retained.
///
/// A lease is valid only while the table's Tier-B epoch is unchanged: every
/// `evict()`/`evict_tier_b()` advances it so a cursor that still holds an
/// anchor finalizes instead of putting it back into a slot whose budget the
/// eviction already reclaimed.
#[derive(Clone, Copy, Debug)]
pub(crate) struct AnchorLease {
    pub(crate) tier_b_epoch: u64,
    pub(crate) bytes: usize,
    pub(crate) reprepares: i32,
}

/// Per-table retained read-only query statement set (D3.2).
///
/// Every method is safe Rust and no statement is ever executed while the owning
/// `RefCell` is borrowed: a statement is taken out of its slot before it is
/// stepped, and every statement this set finalizes is taken out first. A
/// statement left on ROW or in FAILED is never stored, so a slot always holds a
/// resettable reader.
pub(crate) struct QueryStatements {
    slots: [Option<RetainedQueryStmt>; QUERY_SLOTS],
    /// Incremented by every `evict()` and `evict_tier_b()`; an `AnchorLease`
    /// from an older epoch can never be returned to a slot.
    tier_b_epoch: u64,
    /// Exact ceiling admitted Tier-A plus Tier-B bytes may occupy.
    admitted_cap: usize,
    /// Bytes of `QSLOT_META_ANCHOR` while it is checked out to a live cursor.
    leased_anchor_bytes: usize,
    /// The published generation every retained reader was prepared for.
    ///
    /// `None` means no generation was ever recorded (or an eviction cleared it),
    /// so the next generation switch always evicts instead of reusing a reader
    /// whose SQL shape and adjacency bound belong to an older generation.
    generation_id: Option<u64>,
}

impl QueryStatements {
    fn new() -> Self {
        Self {
            slots: std::array::from_fn(|_| None),
            tier_b_epoch: 0,
            admitted_cap: 0,
            leased_anchor_bytes: 0,
            generation_id: None,
        }
    }
    /// The published generation the retained readers currently describe.
    pub(crate) fn generation_id(&self) -> Option<u64> {
        self.generation_id
    }
    /// Records the generation this operation's retained readers were prepared for.
    ///
    /// `commit_query_statements` calls this once the snapshot is proved current,
    /// so the next generation switch evicts instead of reusing them.
    pub(crate) fn set_generation_id(&mut self, id: u64) {
        self.generation_id = Some(id);
    }
    /// Removes one slot's statement for one use.
    ///
    /// The taken statement stays on the retained gauge until it is put back or
    /// finalized, so no caller can make the gauge under-count a live reader.
    pub(crate) fn take(&mut self, slot: usize) -> Option<RetainedQueryStmt> {
        self.slots.get_mut(slot).and_then(Option::take)
    }
    /// Returns a statement taken from the same slot.
    ///
    /// Putting a taken statement back is not a new admission: it is still on the
    /// gauge, so the gauge never changes unless this call finalizes it. A
    /// statement whose compiled program was transparently rebuilt is re-measured
    /// and, when the new footprint leaves the envelope, the pool demotes
    /// largest-first exactly like `return_anchor` does. A rejected return
    /// (out-of-range or occupied slot) and a statement SQLite no longer measures
    /// are finalized here and leave the gauge, because `put` exclusively consumes
    /// a taken statement's gauge credit.
    pub(crate) fn put(&mut self, slot: usize, mut retained: RetainedQueryStmt) -> bool {
        if slot >= QUERY_SLOTS || self.slots[slot].is_some() {
            // Never evict an occupant implicitly: the caller proved an empty
            // slot by taking it, and a foreign occupant keeps its own gauge slot.
            let _ = retained.statement.finish();
            note_query_stmt_removed();
            return false;
        }
        let reprepares = retained.statement.reprepares();
        if reprepares != retained.reprepares {
            let Some(bytes) = retained.statement.memory_used() else {
                let _ = retained.statement.finish();
                note_query_stmt_removed();
                return false;
            };
            retained.bytes = bytes;
            retained.reprepares = reprepares;
        }
        self.slots[slot] = Some(retained);
        if self.admitted_cap > 0
            && self.aggregate().saturating_add(self.leased_anchor_bytes) > self.admitted_cap
        {
            // A transparent reprepare can grow a retained program past the
            // envelope this operation reserved: demote largest-first, preferring
            // Tier-B, exactly like a returned lease that no longer fits.
            //
            // A zero cap means admission is closed (the pool was evicted, or the
            // operation has not committed yet and is only checking retained
            // readers out and back in during its traversal): trimming then would
            // finalize every retained reader, so the envelope is enforced only
            // while it is open.
            self.trim_to_cap();
        }
        true
    }
    /// Finalizes one statement taken out of a slot without putting it back.
    ///
    /// Every path that takes a slot and then decides the statement is unusable
    /// comes here: the statement is finalized exactly once and its retained
    /// gauge credit is released exactly once, so a taken reader can never leak
    /// the gauge or leave a stale slot behind.
    pub(crate) fn discard_taken(&mut self, retained: RetainedQueryStmt) {
        let _ = retained.statement.finish();
        note_query_stmt_removed();
    }
    /// Finalizes one checked-out anchor without returning it to its slot.
    ///
    /// The lease owns the gauge credit for a checked-out anchor, so this
    /// releases the gauge exactly once. The leased bytes are only subtracted in
    /// the epoch the lease was issued in: an eviction already reclaimed them.
    pub(crate) fn discard_anchor(&mut self, anchor: Statement<'static>, lease: AnchorLease) {
        if lease.tier_b_epoch == self.tier_b_epoch {
            self.leased_anchor_bytes = self.leased_anchor_bytes.saturating_sub(lease.bytes);
        }
        let _ = anchor.finish();
        note_query_stmt_removed();
    }
    pub(crate) fn slot_bytes(&self, slot: usize) -> usize {
        self.slots
            .get(slot)
            .and_then(Option::as_ref)
            .map_or(0, |retained| retained.bytes)
    }
    /// Summed measurements of every retained statement, so a transparent
    /// reprepare is accounted at its new size rather than its admission size.
    #[cfg_attr(not(test), allow(dead_code))]
    pub(crate) fn aggregate(&self) -> usize {
        self.slots
            .iter()
            .flatten()
            .map(|retained| retained.bytes)
            .sum()
    }
    #[cfg_attr(not(test), allow(dead_code))]
    pub(crate) fn tier_a_bytes(&self) -> usize {
        self.range_bytes(0..QUERY_TIER_A_SLOTS)
    }
    pub(crate) fn tier_b_bytes(&self) -> usize {
        self.range_bytes(QUERY_TIER_A_SLOTS..QUERY_SLOTS)
    }
    fn range_bytes(&self, slots: std::ops::Range<usize>) -> usize {
        self.slots[slots]
            .iter()
            .flatten()
            .map(|retained| retained.bytes)
            .sum()
    }
    pub(crate) fn leased_anchor_bytes(&self) -> usize {
        self.leased_anchor_bytes
    }
    #[cfg_attr(not(test), allow(dead_code))]
    pub(crate) fn tier_b_epoch(&self) -> u64 {
        self.tier_b_epoch
    }
    #[cfg_attr(not(test), allow(dead_code))]
    pub(crate) fn admitted_cap(&self) -> usize {
        self.admitted_cap
    }
    pub(crate) fn set_admitted_cap(&mut self, cap: usize) {
        self.admitted_cap = cap;
    }
    /// Checks `QSLOT_META_ANCHOR` out to a live cursor.
    ///
    /// The gauge is unchanged because the anchor remains retained; only the
    /// disjoint-budget accounting moves it from slot bytes to leased bytes.
    pub(crate) fn take_anchor(&mut self) -> Option<(Statement<'static>, AnchorLease)> {
        let retained = self.slots[QSLOT_META_ANCHOR].take()?;
        self.leased_anchor_bytes = self.leased_anchor_bytes.saturating_add(retained.bytes);
        Some((
            retained.statement,
            AnchorLease {
                tier_b_epoch: self.tier_b_epoch,
                bytes: retained.bytes,
                reprepares: retained.reprepares,
            },
        ))
    }
    /// Registers a freshly prepared anchor admitted into the Tier-B budget.
    ///
    /// The caller keeps the statement in `QueryRows::anchor` and returns it
    /// through `return_anchor()`; the gauge counts it from this point, exactly
    /// like a slot-admitted statement.
    pub(crate) fn register_new_anchor(&mut self, bytes: usize, reprepares: i32) -> AnchorLease {
        self.leased_anchor_bytes = self.leased_anchor_bytes.saturating_add(bytes);
        note_query_stmt_added();
        AnchorLease {
            tier_b_epoch: self.tier_b_epoch,
            bytes,
            reprepares,
        }
    }
    /// Returns one cursor's metadata anchor after `x_close`/`x_filter`.
    ///
    /// A transient anchor (`lease == None`) is finalized with no gauge change.
    /// A leased anchor is put back only when the Tier-B epoch still matches, the
    /// slot is empty and the statement resets cleanly; otherwise it is finalized
    /// and the gauge is decremented exactly once.
    pub(crate) fn return_anchor(
        &mut self,
        mut anchor: Statement<'static>,
        lease: Option<AnchorLease>,
    ) {
        let Some(lease) = lease else {
            let _ = anchor.finish();
            return;
        };
        let reprepares = anchor.reprepares();
        let reusable = lease.tier_b_epoch == self.tier_b_epoch
            && self.slots[QSLOT_META_ANCHOR].is_none()
            && anchor.reset_read_anchor().is_ok();
        if reusable {
            self.leased_anchor_bytes = self.leased_anchor_bytes.saturating_sub(lease.bytes);
            let bytes = if reprepares == lease.reprepares {
                lease.bytes
            } else {
                let Some(bytes) = anchor.memory_used() else {
                    // The compiled program grew into an unmeasurable state:
                    // finalize instead of retaining an unbounded reader.
                    let _ = anchor.finish();
                    note_query_stmt_removed();
                    return;
                };
                bytes
            };
            self.slots[QSLOT_META_ANCHOR] = Some(RetainedQueryStmt {
                statement: anchor,
                bytes,
                reprepares,
            });
            if self.aggregate().saturating_add(self.leased_anchor_bytes) > self.admitted_cap {
                self.trim_to_cap();
            }
            return;
        }
        if lease.tier_b_epoch == self.tier_b_epoch {
            self.leased_anchor_bytes = self.leased_anchor_bytes.saturating_sub(lease.bytes);
        }
        let _ = anchor.finish();
        note_query_stmt_removed();
    }
    /// Finalizes in-slot Tier-B statements largest-first until the live Tier-B
    /// bytes plus any leased anchor fit `budget`.
    pub(crate) fn trim_tier_b_to(&mut self, budget: usize) {
        while self.tier_b_bytes().saturating_add(self.leased_anchor_bytes) > budget {
            let Some(slot) = self.largest_slot(QUERY_TIER_A_SLOTS..QUERY_SLOTS) else {
                break;
            };
            self.finalize_slot(slot);
        }
    }
    /// Demotes largest-first, preferring Tier-B before Tier-A, until admitted
    /// bytes fit `admitted_cap`.
    pub(crate) fn trim_to_cap(&mut self) {
        let cap = self.admitted_cap;
        self.trim_to_cap_with_leased(cap);
    }

    /// Demotes largest-first until in-slot bytes plus the live leased anchor fit
    /// an explicit cap, without changing the pool's admission ceiling.
    ///
    /// The exact route uses this to trim stale slots to the envelope it is about
    /// to occupy before preserving a warm navigation entry.
    pub(crate) fn trim_to_cap_with_leased(&mut self, cap: usize) {
        while self.aggregate().saturating_add(self.leased_anchor_bytes) > cap {
            let Some(slot) = self
                .largest_slot(QUERY_TIER_A_SLOTS..QUERY_SLOTS)
                .or_else(|| self.largest_slot(0..QUERY_TIER_A_SLOTS))
            else {
                break;
            };
            self.finalize_slot(slot);
        }
    }
    /// Largest in-slot statement in `slots`, ties resolved to the higher slot so
    /// demotion is deterministic and prefers the least critical reader.
    fn largest_slot(&self, slots: std::ops::Range<usize>) -> Option<usize> {
        let mut best: Option<(usize, usize)> = None;
        for (offset, retained) in self.slots[slots.clone()].iter().enumerate() {
            let Some(retained) = retained else {
                continue;
            };
            let candidate = (retained.bytes, slots.start + offset);
            if best.is_none_or(|best| candidate >= best) {
                best = Some(candidate);
            }
        }
        best.map(|(_, slot)| slot)
    }
    /// Takes one slot's statement out and finalizes it, adjusting the gauge only
    /// when a statement was actually finalized.
    fn finalize_slot(&mut self, slot: usize) -> bool {
        let Some(retained) = self.slots.get_mut(slot).and_then(Option::take) else {
            return false;
        };
        let _ = retained.statement.finish();
        note_query_stmt_removed();
        true
    }
    /// Takes one completed statement when the disjoint envelope still admits it.
    ///
    /// The check includes `leased_anchor_bytes`, so a lazily admitted
    /// `QSLOT_EXACT_POINT` can never encroach on the Tier-B budget a concurrent
    /// cursor holds, and never on the navigation cache's slice.
    pub(crate) fn try_admit_within_cap(
        &mut self,
        slot: usize,
        retained: RetainedQueryStmt,
    ) -> bool {
        let fits = slot < QUERY_SLOTS
            && self.slots[slot].is_none()
            && self
                .aggregate()
                .saturating_add(self.leased_anchor_bytes)
                .saturating_add(retained.bytes)
                <= self.admitted_cap;
        if !fits {
            let _ = retained.statement.finish();
            return false;
        }
        self.slots[slot] = Some(retained);
        note_query_stmt_added();
        true
    }
    /// Finalizes every in-slot Tier-B statement and invalidates outstanding
    /// Tier-B leases without touching Tier-A slots.
    pub(crate) fn evict_tier_b(&mut self) {
        for slot in QUERY_TIER_A_SLOTS..QUERY_SLOTS {
            self.finalize_slot(slot);
        }
        self.leased_anchor_bytes = 0;
        self.tier_b_epoch = self.tier_b_epoch.wrapping_add(1);
    }
    /// Finalizes every in-slot statement and closes admission entirely.
    ///
    /// Returns whether at least one statement was finalized, which is exactly
    /// when the Debug eviction counter is noted.
    pub(crate) fn evict(&mut self) -> bool {
        let mut finalized = 0usize;
        for slot in 0..QUERY_SLOTS {
            finalized += usize::from(self.finalize_slot(slot));
        }
        self.leased_anchor_bytes = 0;
        self.admitted_cap = 0;
        self.generation_id = None;
        self.tier_b_epoch = self.tier_b_epoch.wrapping_add(1);
        if finalized >= 1 {
            crate::diskann_query::note_query_stmt_eviction();
            true
        } else {
            false
        }
    }
}

/// Debug-only gauge hooks shared by every retained-query-statement owner.
fn note_query_stmt_added() {
    crate::diskann_query::note_query_stmt_retained_add();
}
fn note_query_stmt_removed() {
    crate::diskann_query::note_query_stmt_retained_remove();
}

/// Restores writer retention when a maintenance or control action finishes.
///
/// Dropping this guard does not re-admit anything: the next per-row write arms
/// the set again from the budget it then holds.
pub(crate) struct WriterSuppression<'a>(&'a DiskAnnTable);
impl Drop for WriterSuppression<'_> {
    fn drop(&mut self) {
        self.0.restore_writer_retention();
    }
}

/// The one live-id projection read by the frontend probe and the write path.
fn live_id_sql(table: &DiskAnnTable) -> String {
    format!("SELECT c.entry_id,e.public_rowid,e.created_revision,e.retired_revision FROM {} c LEFT JOIN {} e ON e.entry_id=c.entry_id WHERE c.public_rowid=?1",table.names.current,table.names.entries)
}
/// The one durable job projection read by scalar and retained callers alike.
fn job_sql(table: &DiskAnnTable) -> String {
    // Columns 26..30 are the four Format-7 build parameters, projected through
    // the pre-copy typeof guard so a tampered payload fails closed as SQL NULL.
    format!("SELECT generation_id,parent_generation,cutoff_revision,fence,owner_nonce IS NULL,{},phase,expected_count,scan_entry_id,captured_count,import_cursor,validation_cursor,cleanup_cursor,source_hash IS NULL,{}, {},candidate_hash IS NULL,{},failure_code,cutoff_entry_id,{},{},{},{},{} FROM {} WHERE job_id=?1",blob_projection("owner_nonce",16,true),blob_projection("source_hash",32,true),blob_projection("config_hash",32,true),blob_projection("candidate_hash",32,true),blob_projection("snapshot_chain",32,true),int_projection("degree"),int_projection("build_list_size"),int_projection("alpha_bits"),int_projection("quantization"),table.names.jobs)
}
/// The one graph-node projection read by scalar and retained callers alike.
///
/// The query-side `QSLOT_ROOT_NODE` reader prepares this exact text, so the
/// pooled statement and `read_graph_node` can never disagree about which
/// columns, length bound or adjacency projection they validate.
pub(crate) fn graph_node_sql(table: &DiskAnnTable) -> String {
    // Format 7 addresses a node by its packed `node_key` INTEGER PRIMARY KEY, so
    // this is `SEARCH ... USING INTEGER PRIMARY KEY (rowid=?)` with no index and
    // no `generation_id` prefix scan.
    format!(
        "SELECT entry_id,state,{},{},vector IS NULL FROM {} WHERE node_key=?1",
        blob_projection("vector", table.vector_bytes, true),
        // The adjacency bound is this generation's own `physical_degree * 4`,
        // bound as `?2`: one retained slot then serves every generation while
        // still enforcing a pre-copy length bound inside SQLite.
        "CASE WHEN typeof(neighbors)='blob' THEN length(neighbors) ELSE -1 END,CASE WHEN typeof(neighbors)='blob' AND length(neighbors)<=?2 THEN neighbors ELSE NULL END",
        table.names.graph_nodes
    )
}
/// The one generation projection read by both scalar and retained callers.
pub(crate) fn generation_sql(table: &DiskAnnTable) -> String {
    // Columns 11..15 are the four Format-7 build parameters, projected through
    // the pre-copy typeof guard so a tampered payload fails closed as SQL NULL.
    format!("SELECT job_id,state,source_revision,{},{},total_count,eligible_count,root_local_id,source_hash IS NULL,{},{},{},{} FROM {} WHERE generation_id=?1",blob_projection("source_hash",32,true),blob_projection("config_hash",32,true),int_projection("degree"),int_projection("build_list_size"),int_projection("alpha_bits"),int_projection("quantization"),table.names.generations)
}
/// The one metadata projection read by both the anchor and retained readers.
pub(crate) fn metadata_sql(table: &DiskAnnTable) -> String {
    format!("SELECT format_version,{},{},revision,next_entry_id,next_job_id,next_generation_id,canonical_count,retired_count,published_generation,candidate_generation,active_job,(SELECT count(*) FROM (SELECT singleton FROM {} LIMIT 2)),next_fence,cleanup_entry_id FROM {} WHERE singleton=1",blob_projection("instance_id",16,true),blob_projection("descriptor",MAX_DESCRIPTOR_BYTES,false),table.names.meta,table.names.meta)
}
/// Moves a retained statement through one reuse cycle: reset, clear, bind.
fn resume_writer(statement: &mut Statement<'static>) -> Result<()> {
    statement.reset()?;
    statement.clear_bindings()
}

fn canonical_workspace_floor(names: &StorageNames, vector_bytes: usize) -> Result<usize> {
    // The per-use, non-retained retired writer fits the fixed 24 KiB slack;
    // query-side retired reads are admitted separately from the query budget.
    //
    // `diskann_generation_codes` is excluded alongside the retired table for the
    // same reason: its slab readers are admitted from the separate post-reader
    // quantizer slice, never from this canonical floor. Excluding both keeps the
    // short-name ("v") floor at exactly 26,824 B, so the pinned `cache_bytes`
    // 27,000 boundary is unchanged by the tenth shadow table.
    let name_bytes = schema::LAYOUTS
        .iter()
        .filter(|l| {
            !matches!(
                l.suffix,
                "diskann_generation_retired" | "diskann_generation_codes"
            )
        })
        .try_fold(0usize, |sum, l| {
            sum.checked_add(names.base(l.suffix).len())
                .ok_or_else(|| too_big("DiskANN SQL identifier workspace overflow"))
        })?;
    checked_product(vector_bytes, 3, "canonical buffers")?
        .checked_add(checked_product(name_bytes, 16, "SQL names")?)
        .and_then(|v| v.checked_add(24 * 1024))
        .ok_or_else(|| too_big("DiskANN canonical workspace overflow"))
}

impl DiskAnnTable {
    pub(crate) fn open(
        connection: Connection<'static>,
        schema: &str,
        table: &str,
        space: NamedVectorSpace,
        options: DiskAnnOptions,
        is_create: bool,
    ) -> Result<Self> {
        options.validate()?;
        if space.dim == 0
            || space.vector_type != VectorType::Float32
            || !matches!(space.distance_type, DistanceType::L2 | DistanceType::Cosine)
        {
            return Err(IndexError::new(
                "DiskANN supports only positive-dimension float32 squared L2 or cosine",
            ));
        }
        // SQ8 and SQ4 codes each have a fixed stride (`dim`/`dim + 4` and
        // `dim.div_ceil(2)`/`dim.div_ceil(2) + 4`), so a declaration asking for
        // either above the tagless slab payload bound must fail here, before any
        // shadow table or graph exists.
        if let Some(maximum) = options
            .quantization
            .max_dim(space.distance_type == DistanceType::Cosine)
        {
            if space.dim > maximum {
                return Err(IndexError::new(format!(
                    "DiskANN quantization={} supports at most {maximum} dimensions on this metric; this table requests {}",
                    options.quantization.as_str(),
                    space.dim
                )));
            }
        }
        let vector_bytes = checked_product(space.dim, 4, "vector")?;
        if vector_bytes > i32::MAX as usize {
            return Err(too_big("DiskANN vector exceeds SQLite BLOB length limit"));
        }
        // Format 7 stores four-byte `native_local_id` slots. The whole-row
        // adjacency cap is per generation (`Generation::build`), so the table
        // itself carries no baked degree: the DDL ceiling is MAX_ADJACENCY_BYTES
        // and every read enforces the exact `physical_degree * 4` bound.
        let descriptor = descriptor(&space, &options);
        // P3b: serialize the canonical descriptor once per table open. The bytes
        // equal what `create_schema` writes for a fresh table, because both come
        // from this same declared value, so an untouched descriptor takes the
        // byte-equality path on every later query.
        let descriptor_bytes =
            serde_json::to_vec(&descriptor).map_err(|e| IndexError::new(e.to_string()))?;
        let handle = Self {
            connection,
            names: StorageNames::new(schema, table)?,
            space,
            options,
            descriptor,
            descriptor_bytes,
            vector_bytes,
            writer: RefCell::new(WriterStatements::new()),
            query_stmts: RefCell::new(QueryStatements::new()),
            nav_cache: RefCell::new(None),
            nav_cache_in_use: Cell::new(false),
        };
        handle.check_workspace(0)?;
        if is_create {
            handle.require_rollback_journal()?;
            handle.create_schema()?;
        }
        // Format is checked first: an old experimental database never gets a
        // mutation or reinterpretation, so it fails closed before anything else.
        handle.check_format()?;
        handle.validate_schema()?;
        let (metadata, anchor) = handle.read_metadata()?;
        handle.verify_guard()?;
        handle.validate_generation_identities(&metadata)?;
        anchor.finish()?;
        Ok(handle)
    }
    pub(crate) fn space(&self) -> &NamedVectorSpace {
        &self.space
    }
    pub(crate) fn options(&self) -> &DiskAnnOptions {
        &self.options
    }
    // Integration seams are read-only, host-thread-bound, and never cache progress.
    #[allow(dead_code)]
    pub(crate) fn names(&self) -> &StorageNames {
        &self.names
    }
    #[allow(dead_code)]
    pub(crate) fn connection(&self) -> &Connection<'static> {
        &self.connection
    }
    /// Starts one operation's exclusive lease over the navigation cache (D1).
    ///
    /// Returns `None` - never panics and never borrows the cell - while another
    /// lease is outstanding, so a nested call simply runs the uncached Format 7
    /// path with its own operation-local reads.
    pub(crate) fn begin_nav_cache(&self) -> Option<NavCacheLease<'_>> {
        if self.nav_cache_in_use.get() {
            return None;
        }
        self.nav_cache_in_use.set(true);
        let cached = self.nav_cache.borrow_mut().take();
        Some(NavCacheLease {
            table: self,
            cached,
        })
    }
    /// Releases the stored cache unless an operation is currently leasing it.
    ///
    /// Returns whether an entry was actually dropped. A leased cache cannot be
    /// evicted here; the in-flight operation either commits it back only after
    /// proving the generation is still current, or discards it.
    pub(crate) fn evict_nav_cache(&self) -> bool {
        if self.nav_cache_in_use.get() {
            return false;
        }
        let dropped = self.nav_cache.borrow_mut().take();
        // D2.4/D7: report the release through the same counters the query path
        // uses, so a native host sees write, maintenance and lifecycle evictions.
        if dropped.is_some() {
            crate::diskann_query::note_nav_cache_eviction();
            crate::diskann_query::note_nav_cache_bytes(0);
        }
        dropped.is_some()
    }
    /// Evicts every retained query statement and advances the Tier-B epoch.
    ///
    /// Every boundary that invalidates a retained read set calls this: a writer
    /// arm, a suppressed maintenance/control action, an exact rowid scan, DROP,
    /// RENAME and table Drop. It is also the pool's only all-slot finalizer, so
    /// a leased anchor held by an open cursor becomes unreusable at once.
    pub(crate) fn evict_query_statements(&self) -> bool {
        self.query_stmts.borrow_mut().evict()
    }
    /// Evicts the retained readers when they describe a different generation.
    ///
    /// One short borrow covers the whole decision, so a caller that just observed
    /// a new `published_generation` can never hit a `RefCell` double borrow
    /// between checking `generation_id()` and evicting. Returns whether an
    /// eviction actually happened (which is exactly when the Tier-B epoch moved).
    pub(crate) fn evict_query_statements_if_generation_ne(&self, id: u64) -> bool {
        let mut pool = self.query_stmts.borrow_mut();
        if pool.generation_id() == Some(id) {
            return false;
        }
        pool.evict()
    }
    /// Returns one cursor's metadata anchor to the retained pool.
    ///
    /// The pool proves the anchor still resets cleanly and that the Tier-B epoch
    /// did not advance; otherwise it finalizes the anchor and decrements the
    /// retained gauge exactly once.
    pub(crate) fn return_query_anchor(
        &self,
        anchor: Statement<'static>,
        lease: Option<AnchorLease>,
    ) {
        self.query_stmts.borrow_mut().return_anchor(anchor, lease);
    }
    /// Short borrow of the retained query-statement pool (T3).
    ///
    /// Callers must take a statement out of its slot before stepping it and
    /// must drop this borrow before any other table method that can evict the
    /// pool, so the cell is never borrowed twice.
    pub(crate) fn query_statements(&self) -> RefMut<'_, QueryStatements> {
        self.query_stmts.borrow_mut()
    }
    pub(crate) fn vector_bytes(&self) -> usize {
        self.vector_bytes
    }
    /// Canonical workspace reservation, before any caller-specific request.
    fn workspace_floor(&self) -> Result<usize> {
        canonical_workspace_floor(&self.names, self.vector_bytes)
    }
    fn check_workspace(&self, extra: usize) -> Result<()> {
        let minimum = self
            .workspace_floor()?
            .checked_add(extra)
            .ok_or_else(|| too_big("DiskANN canonical workspace overflow"))?;
        if minimum > self.options.cache_bytes {
            return Err(too_big("DiskANN canonical workspace exceeds cache_bytes"));
        }
        Ok(())
    }
    /// Enables and budgets retention for the current per-row write callback.
    ///
    /// Called only from the write path (verify_writable_guard and the native
    /// batch), so read-only operations - open, control status, maintenance steps
    /// and queries - keep preparing their statements exactly as they do today.
    fn arm_writer(&self, reservation: usize) -> Result<()> {
        // D2.4/D3.2: a write claims the budget cached navigation state and the
        // retained query readers occupy, and the two statement sets never
        // coexist.
        self.evict_query_statements();
        self.evict_nav_cache();
        let allowance = writer_allowance(
            self.options.cache_bytes,
            self.workspace_floor()?,
            reservation,
        );
        self.writer.borrow_mut().arm(reservation, allowance);
        Ok(())
    }
    /// Drops the retained set before an operation that needs the same budget.
    ///
    /// Query reads, accepted-row projection and live-id lookups that follow it
    /// then prepare per use, exactly as before retention existed.
    pub(crate) fn release_writer(&self) {
        self.writer.borrow_mut().release();
    }
    /// Suppresses retention for the duration of a maintenance or control action.
    ///
    /// The carrier's pre-guard calls `arm_writer`, so a one-shot release before
    /// `atomic_write` would be undone immediately. Suppression spans preparation,
    /// the carrier and the action, and the guard restores the previous state when
    /// it drops, so the next per-row write can retain again.
    pub(crate) fn suppress_writer_retention(&self) -> WriterSuppression<'_> {
        // D2.4/D3.2: maintenance and control actions invalidate navigation state
        // and the retained read-only query readers too.
        self.evict_query_statements();
        self.evict_nav_cache();
        {
            let mut writer = self.writer.borrow_mut();
            writer.suppressed = true;
            writer.release();
        }
        WriterSuppression(self)
    }
    fn restore_writer_retention(&self) {
        self.writer.borrow_mut().suppressed = false;
    }
    /// Runs one logical statement use against a retained slot.
    ///
    /// A retained statement is reused only from DONE: it is reset and cleared
    /// before the action, and put back only after the action succeeded (which
    /// means it drained to DONE). Any other outcome finalizes it and propagates
    /// the original SQL error unchanged, so nothing is ever retried. The SQL text
    /// is built only when a statement actually has to be prepared.
    fn with_writer<T>(
        &self,
        slot: usize,
        sql: impl FnOnce() -> String,
        action: impl FnOnce(&mut Statement<'static>) -> Result<T>,
    ) -> Result<T> {
        let cached = self
            .writer
            .borrow_mut()
            .take(slot)
            .filter(|_| retains_statement(slot));
        let Some(mut retained) = cached else {
            let mut statement = self.connection.prepare(&sql())?;
            return match action(&mut statement) {
                Ok(value) => {
                    self.writer.borrow_mut().admit(slot, statement);
                    Ok(value)
                }
                Err(error) => {
                    let _ = statement.finish();
                    Err(error)
                }
            };
        };
        if let Err(error) = resume_writer(&mut retained.statement) {
            // A statement left on ROW or in FAILED is never reused.
            let _ = retained.statement.finish();
            return Err(error);
        }

        match action(&mut retained.statement) {
            Ok(value) => {
                self.writer.borrow_mut().settle(slot, retained);
                Ok(value)
            }
            Err(error) => {
                let _ = retained.statement.finish();
                Err(error)
            }
        }
    }
    fn check_format(&self) -> Result<()> {
        self.with_writer(
            SLOT_FORMAT,
            || {
                format!(
                    "SELECT format_version FROM {} WHERE singleton=1",
                    self.names.meta
                )
            },
            |s| {
                if s.step()? != Step::Row {
                    return Err(corrupt("DiskANN singleton metadata is missing"));
                }
                if nonnegative(s, 0, "format version")? != FORMAT_VERSION as u64 {
                    return Err(corrupt(
                    "DiskANN experimental layout version is unsupported; this unreleased on-disk format never shipped, so the index must be recreated (drop the table and rebuild it)",
                ));
                }
                if s.step()? != Step::Done {
                    return Err(corrupt("DiskANN singleton metadata is not unique"));
                }
                Ok(())
            },
        )
    }
    /// Metadata reader whose cursor the caller keeps open as a read anchor.
    ///
    /// Snapshot-holding callers (the cursor anchor, status) keep this fresh,
    /// owned statement; the per-row write path uses read_metadata_drained.
    pub(crate) fn read_metadata(&self) -> Result<(Metadata, Statement<'static>)> {
        let mut anchor = self.connection.prepare(&metadata_sql(self))?;
        if anchor.step()? != Step::Row {
            return Err(corrupt("DiskANN metadata missing"));
        }
        let metadata = self.metadata_from_row(&anchor)?;
        Ok((metadata, anchor))
    }
    /// Retained metadata reader for the write path (D5b).
    ///
    /// It is always drained to DONE before the slot is reset, so it never holds
    /// a read cursor across rows the way the anchor statement does.
    fn read_metadata_drained(&self) -> Result<Metadata> {
        self.with_writer(
            SLOT_METADATA,
            || metadata_sql(self),
            |anchor| {
                if anchor.step()? != Step::Row {
                    return Err(corrupt("DiskANN metadata missing"));
                }
                let metadata = self.metadata_from_row(anchor)?;
                // The singleton count column already proved uniqueness; the
                // drain only returns the statement to a resettable state.
                drain(anchor)?;
                Ok(metadata)
            },
        )
    }
    pub(crate) fn metadata_from_row(&self, anchor: &Statement<'_>) -> Result<Metadata> {
        if nonnegative(anchor, 0, "format version")? != FORMAT_VERSION as u64 {
            return Err(corrupt("DiskANN format version is unsupported"));
        }
        if nonnegative(anchor, 14, "metadata count")? != 1 {
            return Err(corrupt("DiskANN metadata singleton count"));
        }
        let instance_id = bounded_blob(anchor, 1, 2, 16, true, "instance ID")?
            .try_into()
            .map_err(|_| corrupt("DiskANN instance ID"))?;
        validate_descriptor(
            &bounded_blob(anchor, 3, 4, MAX_DESCRIPTOR_BYTES, false, "descriptor")?,
            &self.descriptor,
            Some(&self.descriptor_bytes),
        )?;
        let metadata = Metadata {
            instance_id,
            revision: nonnegative(anchor, 5, "revision")?,
            next_entry_id: nonnegative(anchor, 6, "next entry")?,
            next_job_id: nonnegative(anchor, 7, "next job")?,
            next_generation_id: nonnegative(anchor, 8, "next generation")?,
            next_fence: nonnegative(anchor, 15, "next fence")?,
            cleanup_entry_id: nonnegative(anchor, 16, "cleanup entry ID")?,
            canonical_count: nonnegative(anchor, 9, "canonical count")?,
            retired_count: nonnegative(anchor, 10, "retired count")?,
            published_generation: optional_id(anchor, 11, "published generation")?,
            candidate_generation: optional_id(anchor, 12, "candidate generation")?,
            active_job: optional_id(anchor, 13, "active job")?,
        };
        if metadata.next_entry_id == 0
            || metadata.next_job_id == 0
            || metadata.next_generation_id == 0
            || metadata.next_fence == 0
            || metadata.cleanup_entry_id >= metadata.next_entry_id
            || metadata
                .canonical_count
                .checked_add(metadata.retired_count)
                .is_none_or(|n| n >= metadata.next_entry_id)
            || metadata.candidate_generation.is_some() != metadata.active_job.is_some()
            || metadata
                .published_generation
                .is_some_and(|g| g == 0 || g >= metadata.next_generation_id)
            || metadata.candidate_generation.is_some_and(|g| {
                g == 0
                    || g >= metadata.next_generation_id
                    || Some(g) == metadata.published_generation
            })
            || metadata
                .active_job
                .is_some_and(|j| j == 0 || j >= metadata.next_job_id)
        {
            return Err(corrupt(
                "DiskANN metadata counters/identities are inconsistent",
            ));
        }
        Ok(metadata)
    }
    fn validate_generation_identities(&self, m: &Metadata) -> Result<()> {
        let mut candidate: Option<Generation> = None;
        for (id, state) in [(m.published_generation, 1), (m.candidate_generation, 0)] {
            if let Some(id) = id {
                let g = self.read_generation(id)?;
                if g.state != state
                    || g.source_revision > m.revision
                    || (state == 0 && Some(g.job_id) != m.active_job)
                {
                    return Err(corrupt("DiskANN generation identity/state mismatch"));
                }
                if state == 1 {
                    if let Some(root) = g.root_local_id {
                        self.read_graph_node(&g, root)?;
                    }
                } else {
                    candidate = Some(g);
                }
            }
        }
        if let Some(id) = m.active_job {
            let j = self.read_job(id)?;
            if Some(j.generation_id) != m.candidate_generation
                || j.cutoff_revision > m.revision
                || j.cutoff_entry_id >= m.next_entry_id
                || j.fence >= m.next_fence
            {
                return Err(corrupt("DiskANN active job binding/cutoff mismatch"));
            }
            // The candidate generation and its job must describe ONE build: the
            // same digest and the same bit-exact parameters. Each row already
            // proved its own columns hash to its own config_hash, so this closes
            // the split-tamper window where both are individually consistent.
            let g = candidate.ok_or_else(|| corrupt("DiskANN candidate generation is missing"))?;
            if g.config_hash != j.config_hash || !g.build.same_bits(&j.build) {
                return Err(corrupt("DiskANN candidate/job build config mismatch"));
            }
        }
        Ok(())
    }
    /// Reads and validates one durable build-parameter row.
    ///
    /// Every column arrives through `int_projection`, so a non-INTEGER corrupt
    /// payload is SQL NULL here and `nonnegative` fails closed before any bytes
    /// are copied. The decoded parameters are then range-checked exactly like a
    /// `CREATE VIRTUAL TABLE` declaration and re-validated against this table's
    /// metric/dimension caps.
    fn read_build_params(
        &self,
        s: &Statement<'_>,
        degree_column: usize,
        build_list_size_column: usize,
        alpha_bits_column: usize,
        quantization_column: usize,
    ) -> Result<DiskAnnBuildParams> {
        let degree = usize::try_from(nonnegative(s, degree_column, "build degree")?)
            .map_err(|_| corrupt("DiskANN persisted build degree"))?;
        let build_list_size =
            usize::try_from(nonnegative(s, build_list_size_column, "build list size")?)
                .map_err(|_| corrupt("DiskANN persisted build list size"))?;
        let alpha_bits = u32::try_from(nonnegative(s, alpha_bits_column, "alpha bits")?)
            .ok()
            .filter(|bits| (MIN_ALPHA_BITS..=MAX_ALPHA_BITS).contains(bits))
            .ok_or_else(|| corrupt("DiskANN persisted build alpha is out of range"))?;
        let quantization = u8::try_from(nonnegative(s, quantization_column, "quantization tag")?)
            .ok()
            .and_then(QuantizationMode::from_tag)
            .ok_or_else(|| corrupt("DiskANN persisted quantization tag is unknown"))?;
        let build = DiskAnnBuildParams {
            degree,
            build_list_size,
            alpha: f32::from_bits(alpha_bits),
            quantization,
        };
        build
            .validate(
                self.options.max_visits,
                self.space.dim,
                self.space.distance_type == DistanceType::Cosine,
            )
            .map_err(|message| corrupt(format!("DiskANN persisted build parameters: {message}")))?;
        Ok(build)
    }
    /// Proves one row's persisted parameters still hash to its `config_hash`.
    ///
    /// The digest is the same `BuildConfig::digest` the claim/build/import/
    /// publish fence compares, so a split-tampered row can never be served or
    /// continued even when each column individually looks valid.
    fn bind_generation_build(
        &self,
        build: &DiskAnnBuildParams,
        config_hash: &[u8; 32],
    ) -> Result<()> {
        if jobs::build_config_for(self, build).digest() != *config_hash {
            return Err(corrupt(
                "DiskANN persisted build parameters do not match config_hash",
            ));
        }
        Ok(())
    }
    pub(crate) fn read_generation(&self, id: u64) -> Result<Generation> {
        self.with_writer(
            SLOT_GENERATION,
            || generation_sql(self),
            |s| {
                s.bind_i64(1, checked_id(id)?)?;
                self.generation_row(id, s)
            },
        )
    }
    pub(crate) fn generation_row(&self, id: u64, s: &mut Statement<'static>) -> Result<Generation> {
        if s.step()? != Step::Row {
            return Err(corrupt("DiskANN referenced generation is missing"));
        }
        // Columns 11..15: the generation's own Format-7 build parameters, read
        // through the pre-copy typeof guard and range-checked before use.
        let build = self.read_build_params(s, 11, 12, 13, 14)?;
        let g = Generation {
            generation_id: id,
            job_id: nonnegative(s, 0, "generation job")?,
            state: nonnegative(s, 1, "generation state")?,
            source_revision: nonnegative(s, 2, "source revision")?,
            source_hash: if nonnegative(s, 10, "source hash NULL")? == 1 {
                None
            } else {
                Some(
                    bounded_blob(s, 3, 4, 32, true, "source hash")?
                        .try_into()
                        .map_err(|_| corrupt("source hash"))?,
                )
            },
            config_hash: bounded_blob(s, 5, 6, 32, true, "config hash")?
                .try_into()
                .map_err(|_| corrupt("config hash"))?,
            total_count: nonnegative(s, 7, "total count")?,
            eligible_count: nonnegative(s, 8, "eligible count")?,
            root_local_id: optional_id(s, 9, "frozen root")?,
            build,
        };
        self.bind_generation_build(&g.build, &g.config_hash)?;
        if g.job_id == 0
            || g.state > 2
            || (g.state == 1 && g.source_hash.is_none())
            || g.total_count > u64::from(u32::MAX - 1)
            || g.eligible_count > g.total_count
            || if g.total_count == 0 {
                g.root_local_id.is_some()
            } else {
                g.root_local_id != Some(g.total_count)
            }
        {
            return Err(corrupt("DiskANN generation root/counts invalid"));
        }
        if s.step()? != Step::Done {
            return Err(corrupt("DiskANN generation not unique"));
        }
        Ok(g)
    }
    /// Point reader only. It never traverses or accepts results; T6 must match
    /// current(public_rowid)->entry_id BEFORE accepting every result version.
    pub(crate) fn read_graph_node(&self, g: &Generation, id: u64) -> Result<GraphNodeRecord> {
        let (local_id, physical_degree, max_adjacency) = self.graph_node_bounds(g, id)?;
        self.with_writer(
            SLOT_GRAPH_NODE,
            || graph_node_sql(self),
            |s| {
                s.bind_i64(1, pack_gen_key(g.generation_id, local_id)?)?;
                s.bind_i64(2, checked_id(max_adjacency as u64)?)?;
                self.graph_node_row(g, id, physical_degree, max_adjacency, s)
            },
        )
    }
    /// The id cast and adjacency bounds every graph-node reader enforces.
    ///
    /// Shared by `read_graph_node` (writer slot) and `read_graph_node_with`
    /// (query-pool slot) so one shape can never accept a node the other rejects.
    fn graph_node_bounds(&self, g: &Generation, id: u64) -> Result<(u32, usize, usize)> {
        if id > g.total_count || g.total_count == 0 {
            return Err(corrupt("DiskANN local node ID exceeds generation"));
        }
        // `native_local_id` is a u32 on disk, so the packed key needs the same
        // bounded integer cast the schema CHECK enforces.
        let local_id =
            u32::try_from(id).map_err(|_| corrupt("DiskANN local node ID exceeds generation"))?;
        let physical_degree = g.build.physical_degree();
        // The DDL ceiling is the fixed `MAX_ADJACENCY_BYTES`; a generation's own
        // bound must never exceed it, or the table could store a row the shadow
        // table's CHECK rejects. `DiskAnnBuildParams::validate` already caps the
        // degree, so this is the fail-closed cross-check of that invariant.
        let max_adjacency = checked_product(physical_degree, 4, "adjacency")?;
        if max_adjacency > MAX_ADJACENCY_BYTES {
            return Err(corrupt(
                "DiskANN generation adjacency exceeds MAX_ADJACENCY_BYTES",
            ));
        }
        Ok((local_id, physical_degree, max_adjacency))
    }
    /// Runs the exact `read_graph_node` projection on a caller-owned statement.
    ///
    /// The query-side `QSLOT_ROOT_NODE` reader owns its statement across
    /// queries, so it cannot go through the writer slot; this entry binds the
    /// same parameters and calls `graph_node_row` unchanged. The frozen-root
    /// validation (role checks, vector bounds and `decode_u32_ids` adjacency
    /// length/self-edge/duplicate checks) therefore runs on every exact-route
    /// query, exactly as the scalar read does.
    pub(crate) fn read_graph_node_with(
        &self,
        g: &Generation,
        id: u64,
        s: &mut Statement<'static>,
    ) -> Result<GraphNodeRecord> {
        let (local_id, physical_degree, max_adjacency) = self.graph_node_bounds(g, id)?;
        s.bind_i64(1, pack_gen_key(g.generation_id, local_id)?)?;
        // The retained statement has one SQL text, so the generation's exact
        // adjacency bound is a parameter (`?2`) instead of baked text: a
        // higher-degree generation reuses the same slot safely.
        s.bind_i64(2, checked_id(max_adjacency as u64)?)?;
        self.graph_node_row(g, id, physical_degree, max_adjacency, s)
    }
    fn graph_node_row(
        &self,
        g: &Generation,
        id: u64,
        physical_degree: usize,
        max_adjacency: usize,
        s: &mut Statement<'static>,
    ) -> Result<GraphNodeRecord> {
        if s.step()? != Step::Row {
            return Err(corrupt("DiskANN referenced graph node is missing"));
        }
        let entry_id = optional_id(s, 0, "graph entry ID")?;
        let state = nonnegative(s, 1, "graph state")?;
        let frozen = state == 2;
        if (frozen && (g.root_local_id != Some(id) || entry_id.is_some()))
            || (!frozen
                && (state != 0
                    || id >= g.total_count
                    || entry_id.is_none_or(|v| v == 0)
                    || nonnegative(s, 6, "vector NULL flag")? != 1))
        {
            return Err(corrupt("DiskANN native root/node version role mismatch"));
        }
        let frozen_vector = if frozen {
            let bytes = bounded_blob(s, 2, 3, self.vector_bytes, true, "frozen vector")?;
            with_decoded_vector(&bytes, self.space.dim, &mut Vec::new(), &mut |_| Ok(()))?;
            Some(bytes)
        } else {
            None
        };
        // Format 7 slots carry only the four-byte `native_local_id`; the frozen
        // root is the ordinary id `total_count`, and the owner may never appear.
        let local_id =
            u32::try_from(id).map_err(|_| corrupt("DiskANN local node ID exceeds generation"))?;
        let root = u32::try_from(g.total_count)
            .map_err(|_| corrupt("DiskANN generation root exceeds the local ID range"))?;
        let neighbors = decode_u32_ids(
            &bounded_blob(s, 4, 5, max_adjacency, false, "neighbors")?,
            physical_degree,
            Some(local_id),
            root,
        )?;
        if s.step()? != Step::Done {
            return Err(corrupt("DiskANN graph node is not unique"));
        }
        Ok(GraphNodeRecord {
            native_local_id: id,
            entry_id,
            frozen_vector,
            neighbors,
        })
    }
    pub(crate) fn read_job(&self, id: u64) -> Result<Job> {
        self.with_writer(
            SLOT_JOB,
            || job_sql(self),
            |s| {
                s.bind_i64(1, checked_id(id)?)?;
                self.job_row(id, s)
            },
        )
    }
    fn job_row(&self, id: u64, s: &mut Statement<'static>) -> Result<Job> {
        if s.step()? != Step::Row {
            return Err(corrupt("DiskANN active job is missing"));
        }
        // Columns 26..30: the job's own Format-7 build parameters, read through
        // the pre-copy typeof guard and range-checked before use.
        let build = self.read_build_params(s, 26, 27, 28, 29)?;
        let j = Job {
            job_id: id,
            generation_id: nonnegative(s, 0, "job generation")?,
            parent_generation: optional_id(s, 1, "job parent")?,
            cutoff_revision: nonnegative(s, 2, "cutoff revision")?,
            cutoff_entry_id: nonnegative(s, 23, "cutoff entry ID")?,
            snapshot_chain: bounded_blob(s, 24, 25, 32, true, "snapshot chain")?
                .try_into()
                .map_err(|_| corrupt("DiskANN snapshot chain"))?,
            fence: nonnegative(s, 3, "job fence")?,
            owner_nonce: if nonnegative(s, 4, "owner NULL")? == 1 {
                None
            } else {
                Some(
                    bounded_blob(s, 5, 6, 16, true, "owner nonce")?
                        .try_into()
                        .map_err(|_| corrupt("owner nonce"))?,
                )
            },
            phase: nonnegative(s, 7, "job phase")?,
            expected_count: nonnegative(s, 8, "expected count")?,
            scan_entry_id: nonnegative(s, 9, "scan cursor")?,
            captured_count: nonnegative(s, 10, "captured count")?,
            import_cursor: nonnegative(s, 11, "import cursor")?,
            validation_cursor: nonnegative(s, 12, "validation cursor")?,
            cleanup_cursor: nonnegative(s, 13, "cleanup cursor")?,
            source_hash: if nonnegative(s, 14, "source NULL")? == 1 {
                None
            } else {
                Some(
                    bounded_blob(s, 15, 16, 32, true, "job source hash")?
                        .try_into()
                        .map_err(|_| corrupt("source hash"))?,
                )
            },
            config_hash: bounded_blob(s, 17, 18, 32, true, "job config hash")?
                .try_into()
                .map_err(|_| corrupt("config hash"))?,
            candidate_hash: if nonnegative(s, 19, "candidate NULL")? == 1 {
                None
            } else {
                Some(
                    bounded_blob(s, 20, 21, 32, true, "candidate hash")?
                        .try_into()
                        .map_err(|_| corrupt("candidate hash"))?,
                )
            },
            failure_code: if s.column_is_null(22)? {
                None
            } else {
                if s.column_type(22)? != ffi::SQLITE_INTEGER as i32 {
                    return Err(corrupt("DiskANN failure code not integer"));
                }
                Some(s.column_i64(22)?)
            },
            build,
        };
        self.bind_generation_build(&j.build, &j.config_hash)?;
        // Every graph node plus this job's own quantizer plan's maximum stored
        // code rows bound both staged cursors; a 1-row overflow fallback only
        // shrinks the real unit count below this trusted upper bound.
        let max_units = import::max_units_for(self, j.build.quantization, j.expected_count)?;
        if j.job_id == 0
            || j.generation_id == 0
            || j.generation_id > MAX_GENERATION_ID
            || j.parent_generation == Some(0)
            || j.fence == 0
            || j.phase > 6
            || j.expected_count > u64::from(u32::MAX - 1)
            || j.expected_count > j.cutoff_entry_id
            || j.scan_entry_id > j.cutoff_entry_id
            || j.captured_count > j.expected_count
            || j.import_cursor > max_units
            || j.validation_cursor > max_units
        {
            return Err(corrupt("DiskANN durable job counters/identity invalid"));
        }
        if s.step()? != Step::Done {
            return Err(corrupt("DiskANN job not unique"));
        }
        Ok(j)
    }
    pub(crate) fn read_entry(&self, id: u64) -> Result<EntryRecord> {
        let mut s = self.connection.prepare(&format!(
            "SELECT public_rowid,created_revision,retired_revision,{} FROM {} WHERE entry_id=?1",
            blob_projection("vector", self.vector_bytes, true),
            self.names.entries
        ))?;
        s.bind_i64(1, checked_id(id)?)?;
        if s.step()? != Step::Row {
            return Err(corrupt("DiskANN immutable entry missing"));
        }
        let e = EntryRecord {
            entry_id: id,
            public_rowid: nonnegative(&s, 0, "original rowid")?,
            created_revision: nonnegative(&s, 1, "created revision")?,
            retired_revision: optional_id(&s, 2, "retired revision")?,
            vector: bounded_blob(&s, 3, 4, self.vector_bytes, true, "vector")?,
        };
        if e.entry_id == 0
            || e.created_revision == 0
            || e.retired_revision.is_some_and(|r| r <= e.created_revision)
        {
            return Err(corrupt("DiskANN immutable entry interval invalid"));
        }
        // Checks finite values without normalizing already-canonical bytes again.
        with_decoded_vector(&e.vector, self.space.dim, &mut Vec::new(), &mut |_| Ok(()))?;
        if s.step()? != Step::Done {
            return Err(corrupt("DiskANN entry not unique"));
        }
        s.finish()?;
        Ok(e)
    }
    fn lookup_live_id(&self, rowid: u64) -> Result<Option<u64>> {
        if rowid > MAX_ID {
            return Ok(None);
        }
        self.with_writer(
            SLOT_LIVE_ID,
            || live_id_sql(self),
            |s| {
                s.bind_i64(1, checked_id(rowid)?)?;
                if s.step()? == Step::Done {
                    return Ok(None);
                }
                let id = nonnegative(s, 0, "current entry ID")?;
                if id == 0
                    || nonnegative(s, 1, "original public rowid")? != rowid
                    || nonnegative(s, 2, "created revision")? == 0
                    || !s.column_is_null(3)?
                {
                    return Err(corrupt(
                        "DiskANN current mapping references invalid version",
                    ));
                }
                if s.step()? != Step::Done {
                    return Err(corrupt("DiskANN current mapping not unique"));
                }
                Ok(Some(id))
            },
        )
    }
    pub(crate) fn contains(&self, rowid: u64) -> Result<bool> {
        Ok(self.lookup_live_id(rowid)?.is_some())
    }
    fn live_blob(&self, rowid: u64) -> Result<Option<Vec<u8>>> {
        self.lookup_live_id(rowid)?
            .map(|id| {
                self.read_entry(id).and_then(|e| {
                    if e.public_rowid == rowid {
                        Ok(e.vector)
                    } else {
                        Err(corrupt(
                            "DiskANN projected immutable version has a different public rowid",
                        ))
                    }
                })
            })
            .transpose()
    }
    fn encode_input(&self, vector: &[f32]) -> Result<Vec<u8>> {
        if vector.len() != self.space.dim {
            return Err(IndexError::new("DiskANN vector dimension mismatch"));
        }
        let mut owned = Vec::new();
        reserve(&mut owned, vector.len())?;
        owned.extend_from_slice(vector);
        normalize_input(&mut owned, self.space.dim, self.space.distance_type)?;
        encode_vector(&owned)
    }
    fn expect_one_change(&self, operation: &str) -> Result<()> {
        if self.connection.changes() != 1 {
            return Err(corrupt(format!(
                "DiskANN {operation} did not affect exactly one row"
            )));
        }
        Ok(())
    }
    fn write_metadata(&self, m: &Metadata) -> Result<()> {
        self.with_writer(
            SLOT_UPDATE_METADATA,
            || {
                format!(
                    "UPDATE {} SET revision=?1,next_entry_id=?2,canonical_count=?3,retired_count=?4 WHERE singleton=1",
                    self.names.meta
                )
            },
            |s| {
                for (slot, value) in [
                    m.revision,
                    m.next_entry_id,
                    m.canonical_count,
                    m.retired_count,
                ]
                .into_iter()
                .enumerate()
                {
                    s.bind_i64(slot + 1, checked_id(value)?)?;
                }
                drain(s)
            },
        )?;
        self.expect_one_change("canonical metadata")
    }
    /// Inserts one immutable version plus its current mapping.
    ///
    /// A caller that already ran this table's live-id probe for the same rowid in
    /// this callback passes its proof, so exactly one probe precedes the write.
    fn insert_encoded(
        &self,
        rowid: u64,
        bytes: &[u8],
        m: &mut Metadata,
        probed: Option<LiveIdProbe>,
    ) -> Result<()> {
        checked_id(rowid)?;
        if probed.is_none() && self.contains(rowid)? {
            return Err(IndexError::with_code(
                ffi::SQLITE_CONSTRAINT as i32,
                "DiskANN rowid already exists",
            ));
        }
        let id = m.next_entry_id;
        m.next_entry_id = checked_increment(id, "entry ID")?;
        m.canonical_count = checked_increment(m.canonical_count, "canonical count")?;
        self.with_writer(
            SLOT_INSERT_ENTRY,
            || {
                format!(
                    "INSERT INTO {} VALUES(?1,?2,?3,NULL,?4)",
                    self.names.entries
                )
            },
            |s| {
                s.bind_i64(1, checked_id(id)?)?;
                s.bind_i64(2, checked_id(rowid)?)?;
                s.bind_i64(3, checked_id(m.revision)?)?;
                s.bind_blob(4, bytes)?;
                drain(s)
            },
        )?;
        self.expect_one_change("immutable entry insertion")?;
        self.with_writer(
            SLOT_INSERT_CURRENT,
            || format!("INSERT INTO {} VALUES(?1,?2)", self.names.current),
            |s| {
                s.bind_i64(1, checked_id(rowid)?)?;
                s.bind_i64(2, checked_id(id)?)?;
                drain(s)
            },
        )?;
        self.expect_one_change("current insertion")
    }
    /// Inserts one row. The frontend's live-id probe is the single probe for this
    /// row: it runs in the same callback, before any write, and reports the rowid
    /// conflict with its own message and SQLITE_CONSTRAINT code.
    pub(crate) fn insert(&self, rowid: u64, vector: &[f32], probed: LiveIdProbe) -> Result<()> {
        self.check_workspace(0)?;
        let bytes = self.encode_input(vector)?;
        let mut m = self.read_metadata_drained()?;
        m.revision = checked_increment(m.revision, "revision")?;
        self.insert_encoded(rowid, &bytes, &mut m, Some(probed))?;
        self.write_metadata(&m)
    }
    /// The tagged descriptor is borrowed only during this callback. Each bounded
    /// chunk is owned; all chunks share the caller's ONE ordinary journal carrier.
    pub(crate) fn insert_batch(&self, batch: &BatchView<'_>, batch_size: usize) -> Result<()> {
        if !(1..=MAX_INSERT_BATCH).contains(&batch_size) || batch.dimension() != self.space.dim {
            return Err(IndexError::new("invalid DiskANN batch size or dimension"));
        }
        if batch.len() == 0 {
            return Ok(());
        }
        let chunk_bytes = checked_product(batch_size, self.vector_bytes, "batch payload")?
            .checked_add(checked_product(
                batch_size,
                size_of::<(u64, Vec<u8>)>(),
                "batch rows",
            )?)
            .ok_or_else(|| too_big("DiskANN batch workspace overflow"))?;
        self.check_workspace(chunk_bytes)?;
        // The chunk reserve is the budget in force for the whole batch, so the
        // retained set is re-bounded (or evicted) against it once here.
        self.arm_writer(chunk_bytes)?;
        let mut m = self.read_metadata_drained()?;
        let count =
            u64::try_from(batch.len()).map_err(|_| too_big("DiskANN batch population overflow"))?;
        for (base, name) in [
            (m.next_entry_id, "entry IDs"),
            (m.canonical_count, "canonical count"),
        ] {
            if base.checked_add(count).is_none_or(|n| n > MAX_ID) {
                return Err(too_big(format!("DiskANN batch {name} exhausted")));
            }
        }
        m.revision = checked_increment(m.revision, "revision")?;
        for start in (0..batch.len()).step_by(batch_size) {
            let end = start + batch_size.min(batch.len() - start);
            let mut chunk = Vec::new();
            reserve(&mut chunk, end - start)?;
            for index in start..end {
                let rowid = batch.rowid(index)?;
                checked_id(rowid)?;
                let bytes = self.encode_input(batch.vector(index))?;
                chunk.push((rowid, bytes));
            }
            for (rowid, bytes) in chunk {
                self.insert_encoded(rowid, &bytes, &mut m, None)?;
            }
        }
        self.write_metadata(&m)
    }
    /// Only two reverse-map point lookups are examined, regardless of historical
    /// generations. Import adds eligibility iff current still matches; retirement
    /// removes it iff that version has already been imported. No scan at publish.
    fn retire(&self, rowid: u64, id: u64, m: &mut Metadata) -> Result<()> {
        m.canonical_count = m
            .canonical_count
            .checked_sub(1)
            .ok_or_else(|| corrupt("DiskANN canonical count underflow"))?;
        m.retired_count = checked_increment(m.retired_count, "retired count")?;
        for generation in [m.published_generation, m.candidate_generation]
            .into_iter()
            .flatten()
        {
            // The already-selected `native_local_id` is captured here rather than
            // discarded: `generation_retired` records it so the query-side
            // `load_retired` join can reject a swapped or bogus id with
            // SQLITE_CORRUPT instead of trusting an unverified mapping.
            let native_local_id = self.with_writer(
                SLOT_RETIRE_NODE,
                || {
                    format!(
                        "SELECT native_local_id,state FROM {} WHERE generation_id=?1 AND entry_id=?2",
                        self.names.graph_nodes
                    )
                },
                |lookup| {
                    lookup.bind_i64(1, checked_id(generation)?)?;
                    lookup.bind_i64(2, checked_id(id)?)?;
                    let row = if lookup.step()? == Step::Row {
                        let local_id = nonnegative(lookup, 0, "native local ID")?;
                        if nonnegative(lookup, 1, "graph node state")? != 0
                            || lookup.step()? != Step::Done
                        {
                            return Err(corrupt("DiskANN reverse version mapping invalid"));
                        }
                        Some(local_id)
                    } else {
                        None
                    };
                    Ok(row)
                },
            )?;
            if let Some(native_local_id) = native_local_id {
                let g = self.read_generation(generation)?;
                let count = g
                    .eligible_count
                    .checked_sub(1)
                    .ok_or_else(|| corrupt("DiskANN eligible count underflow"))?;
                self.with_writer(
                    SLOT_RETIRE_ELIGIBLE,
                    || {
                        format!(
                            "UPDATE {} SET eligible_count=?1 WHERE generation_id=?2",
                            self.names.generations
                        )
                    },
                    |s| {
                        s.bind_i64(1, checked_id(count)?)?;
                        s.bind_i64(2, checked_id(generation)?)?;
                        drain(s)
                    },
                )?;
                self.expect_one_change("generation eligibility")?;
                // The retired id is the generation's eligibility record: the
                // query-side graph route decides liveness from this table, so
                // it is written in the same transaction as the count decrement.
                self.with_writer(
                    SLOT_RETIRE_RETIRED,
                    || {
                        format!(
                            "INSERT INTO {} VALUES(?1,?2,?3)",
                            self.names.generation_retired
                        )
                    },
                    |insert| {
                        insert.bind_i64(1, checked_id(generation)?)?;
                        insert.bind_i64(2, checked_id(id)?)?;
                        insert.bind_i64(3, checked_id(native_local_id)?)?;
                        drain(insert)
                    },
                )?;
                self.expect_one_change("generation retirement")?;
            }
        }
        self.with_writer(
            SLOT_RETIRE_ENTRY,
            || {
                format!(
                    "UPDATE {} SET retired_revision=?1 WHERE entry_id=?2 AND public_rowid=?3 AND retired_revision IS NULL",
                    self.names.entries
                )
            },
            |s| {
                s.bind_i64(1, checked_id(m.revision)?)?;
                s.bind_i64(2, checked_id(id)?)?;
                s.bind_i64(3, checked_id(rowid)?)?;
                drain(s)
            },
        )?;
        self.expect_one_change("immutable version retirement")?;
        self.with_writer(
            SLOT_RETIRE_CURRENT,
            || {
                format!(
                    "DELETE FROM {} WHERE public_rowid=?1 AND entry_id=?2",
                    self.names.current
                )
            },
            |s| {
                s.bind_i64(1, checked_id(rowid)?)?;
                s.bind_i64(2, checked_id(id)?)?;
                drain(s)
            },
        )?;
        self.expect_one_change("current retirement")
    }
    pub(crate) fn update(&self, old_rowid: u64, new_rowid: u64, vector: &[f32]) -> Result<()> {
        checked_id(old_rowid)?;
        checked_id(new_rowid)?;
        if old_rowid != new_rowid {
            return Err(IndexError::new("DiskANN rowid cannot be changed by UPDATE"));
        }
        let bytes = self.encode_input(vector)?;
        let mut m = self.read_metadata_drained()?;
        m.revision = checked_increment(m.revision, "revision")?;
        checked_increment(m.next_entry_id, "entry ID")?;
        checked_increment(m.retired_count, "retired count")?;
        let id = self
            .lookup_live_id(old_rowid)?
            .ok_or_else(|| IndexError::new("DiskANN update rowid is absent"))?;
        self.retire(old_rowid, id, &mut m)?;
        self.insert_encoded(new_rowid, &bytes, &mut m, None)?;
        self.write_metadata(&m)
    }
    pub(crate) fn mark_delete(&self, rowid: u64) -> Result<()> {
        checked_id(rowid)?;
        let mut m = self.read_metadata_drained()?;
        m.revision = checked_increment(m.revision, "revision")?;
        let id = self
            .lookup_live_id(rowid)?
            .ok_or_else(|| IndexError::new("DiskANN rowid is absent"))?;
        self.retire(rowid, id, &mut m)?;
        self.write_metadata(&m)
    }
    pub(crate) fn knn(
        &self,
        query: &[f32],
        k: usize,
        override_l: Option<usize>,
        filter: SearchFilter<'_>,
        project_vector: bool,
    ) -> Result<QueryRows> {
        // D7: the query operation owns cache_bytes for its own retained readers,
        // so the write set releases its share first.
        self.release_writer();
        crate::diskann_query::knn(self, query, k, override_l, filter, project_vector)
    }
    fn result_budget(&self, count: usize, project: bool, filter: &SearchFilter<'_>) -> Result<()> {
        let per = size_of::<SearchResult>()
            .checked_add(if project {
                self.vector_bytes + size_of::<Vec<u8>>()
            } else {
                0
            })
            .ok_or_else(|| too_big("DiskANN result workspace overflow"))?;
        let filter_bytes = if let SearchFilter::In(ids) = filter {
            checked_product(ids.capacity(), size_of::<u64>(), "filter")?
        } else {
            0
        };
        let extra = checked_product(count, per, "result")?
            .checked_add(filter_bytes)
            .ok_or_else(|| too_big("DiskANN query workspace overflow"))?;
        self.check_workspace(extra)
    }
    pub(crate) fn select_rowids(
        &self,
        filter: SearchFilter<'_>,
        project_vector: bool,
    ) -> Result<QueryRows> {
        // D2.4: an exact or rowid-constrained scan never uses the cached
        // navigation state, so it releases the budget before reading per use.
        // D3.2: it also drops every retained query reader before its own scan.
        self.evict_query_statements();
        self.evict_nav_cache();
        // D7: an exact scan reads per use; the write set must not hold budget
        // while it runs.
        self.release_writer();
        let (m, anchor) = self.read_metadata()?;
        let count = match &filter {
            SearchFilter::None => {
                return Err(IndexError::new(
                    "DiskANN requires a KNN or rowid constraint",
                ))
            }
            SearchFilter::Equals(_) => 1,
            SearchFilter::In(ids) => ids.len(),
        }
        .min(
            usize::try_from(m.canonical_count)
                .map_err(|_| too_big("DiskANN canonical population overflow"))?,
        );
        self.result_budget(count, project_vector, &filter)?;
        let mut results = Vec::new();
        reserve(&mut results, count)?;
        let mut vectors = project_vector.then(Vec::new);
        if let Some(v) = &mut vectors {
            reserve(v, count)?;
        }
        let mut visits = 0usize;
        let mut select = |rowid| -> Result<()> {
            visits = visits
                .checked_add(1)
                .ok_or_else(|| too_big("DiskANN visit overflow"))?;
            if visits > self.options.max_visits {
                return Err(too_big("DiskANN operation exceeded max_visits"));
            }
            let blob = if project_vector {
                self.live_blob(rowid)?
            } else {
                None
            };
            let exists = if project_vector {
                blob.is_some()
            } else {
                self.contains(rowid)?
            };
            if exists {
                if results.len() >= count {
                    return Err(corrupt(
                        "DiskANN canonical count smaller than selected population",
                    ));
                }
                results.push(SearchResult::new(0.0, rowid));
                if let Some(v) = &mut vectors {
                    v.push(blob.ok_or_else(|| corrupt("DiskANN projection missing"))?);
                }
            }
            Ok(())
        };
        match filter {
            SearchFilter::Equals(id) => select(id)?,
            SearchFilter::In(ids) => {
                for &id in ids {
                    select(id)?;
                }
            }
            SearchFilter::None => unreachable!(),
        };
        Ok(QueryRows {
            results,
            projection: match vectors {
                Some(vectors) => QueryProjection::Eager(vectors),
                None => QueryProjection::None,
            },
            anchor,
            anchor_lease: None,
        })
    }
    pub(crate) fn destroy(&self) -> Result<()> {
        // D2.4/D3.2: the generation a cached key names is about to stop
        // existing, and every retained query statement names these shadows.
        self.evict_query_statements();
        self.evict_nav_cache();
        self.require_rollback_journal()?;
        self.validate_schema()?;
        let (m, a) = self.read_metadata()?;
        a.finish()?;
        if m.active_job.is_some() {
            return Err(IndexError::with_code(
                ffi::SQLITE_BUSY as i32,
                "DiskANN active job must be cancelled before DROP",
            ));
        }
        for l in schema::LAYOUTS.iter().rev() {
            self.connection
                .execute(&format!("DROP TABLE {}", self.names.qualified(l.suffix)?))?;
        }
        Ok(())
    }
    /// Reject active ownership rather than silently invalidating an in-flight job.
    /// Cancel first, rename, then prepare/restart with a fresh table-bound attempt.
    pub(crate) fn rename(&self, new_name: &str) -> Result<()> {
        // D2.4/D3.2: every cached shadow name and root page is about to change,
        // so retained query statements must not survive the rename either.
        self.evict_query_statements();
        self.evict_nav_cache();
        self.require_rollback_journal()?;
        self.validate_schema()?;
        let (m, a) = self.read_metadata()?;
        a.finish()?;
        if m.active_job.is_some() {
            return Err(IndexError::with_code(
                ffi::SQLITE_BUSY as i32,
                "DiskANN active job must be cancelled before RENAME",
            ));
        }
        quote_identifier(&self.names.schema)?;
        for l in schema::LAYOUTS {
            self.connection.execute(&format!(
                "ALTER TABLE {} RENAME TO {}",
                self.names.qualified(l.suffix)?,
                quote_identifier(&format!("{new_name}_{}", l.suffix))?
            ))?;
        }
        Ok(())
    }
    /// Runs the complete xUpdate action inside an ordinary SQLite statement's
    /// rollback boundary, without opening or controlling any transaction here.
    pub(crate) fn atomic_write<T>(&self, action: impl FnOnce() -> Result<T>) -> Result<T> {
        crate::atomic_callback::with_action(
            self.connection.raw_handle(),
            || {
                let value = action()?;
                // Graph-table triggers could damage the carrier during action.
                // Reject that damage while the scalar is still executing, so
                // SQLite rolls it and every prior nested write back together.
                self.verify_writable_guard()?;
                Ok(value)
            },
            || self.verify_writable_guard(),
            |invocation| {
                let mut statement = self.connection.prepare(&format!(
                    "UPDATE OR ABORT {} SET value=CASE singleton WHEN 1 THEN {}(?1,?2) ELSE 0 END",
                    self.names.txn,
                    crate::atomic_callback::FUNCTION_NAME
                ))?;
                // SAFETY: with_action leases this private invocation frame until
                // execute returns. The static NUL-terminated tag lives forever;
                // done consumes/finalizes the statement before the frame lease
                // ends, and SQLite receives no destructor/ownership transfer.
                unsafe {
                    statement.bind_pointer(
                        1,
                        invocation.pointer,
                        crate::atomic_callback::POINTER_TAG.as_ptr().cast(),
                    )?;
                }
                statement.bind_i64(2, invocation.token)?;
                done(statement)?;
                // Pre/post scalar validation makes two rows invariant; this is
                // diagnostic only, not the action's rollback/error boundary.
                if self.connection.changes() != 2 {
                    return Err(corrupt(
                        "DiskANN atomic carrier did not update exactly two rows",
                    ));
                }
                Ok(())
            },
        )
    }

    /// Reads the single pragma_table_list row describing one shadow table.
    ///
    /// The per-caller predicates stay with the caller; this reproduces the
    /// shared "exactly one row of integer counters" read, including the caller's
    /// own corruption message for a missing or non-unique row.
    fn pragma_table_row(
        &self,
        table: &str,
        names: [&str; 3],
        message: &'static str,
    ) -> Result<(String, u64, u64, u64)> {
        self.with_writer(
            SLOT_CATALOG_KIND,
            || {
                String::from(
                    "SELECT type,ncol,wr,strict FROM pragma_table_list(?1) WHERE schema=?2 COLLATE NOCASE",
                )
            },
            |kind| {
                kind.bind_text(1, table)?;
                kind.bind_text(2, &self.names.schema)?;
                if kind.step()? != Step::Row {
                    return Err(corrupt(message));
                }
                let name = kind.column_text(0)?;
                let columns = nonnegative(kind, 1, names[0])?;
                let without_rowid = nonnegative(kind, 2, names[1])?;
                let strict = nonnegative(kind, 3, names[2])?;
                if kind.step()? != Step::Done {
                    return Err(corrupt(message));
                }
                Ok((name, columns, without_rowid, strict))
            },
        )
    }
    fn validate_columns(
        &self,
        table: &str,
        expected: &[(&str, &str, u64, u64)],
        slot: usize,
    ) -> Result<()> {
        self.with_writer(
            slot,
            || {
                String::from(
                    "SELECT cid,length(name),name,length(type),type,\"notnull\",pk,hidden FROM pragma_table_xinfo(?1,?2) ORDER BY cid",
                )
            },
            |columns| {
                columns.bind_text(1, table)?;
                columns.bind_text(2, &self.names.schema)?;
                for (index, &(name, kind, not_null, primary_key)) in expected.iter().enumerate() {
                    if columns.step()? != Step::Row
                        || nonnegative(columns, 0, "column position")? != index as u64
                        || nonnegative(columns, 1, "column name length")? != name.len() as u64
                        || nonnegative(columns, 3, "column type length")? != kind.len() as u64
                        || columns.column_text(2)? != name
                        || !columns.column_text(4)?.eq_ignore_ascii_case(kind)
                        || nonnegative(columns, 5, "not null flag")? != not_null
                        || nonnegative(columns, 6, "primary key flag")? != primary_key
                        || nonnegative(columns, 7, "hidden column flag")? != 0
                    {
                        return Err(corrupt("DiskANN shadow-table schema is incompatible"));
                    }
                }
                if columns.step()? != Step::Done {
                    return Err(corrupt(
                        "DiskANN shadow-table schema has additional columns",
                    ));
                }
                Ok(())
            },
        )
    }

    fn require_rollback_journal(&self) -> Result<()> {
        // The schema identifier is validated on every call, even when the
        // retained statement is reused, so no check depends on retention.
        let sql = format!(
            "PRAGMA {}.journal_mode",
            quote_identifier(&self.names.schema)?
        );
        let name = self.with_writer(
            SLOT_JOURNAL_MODE,
            || sql,
            |mode| {
                if mode.step()? != Step::Row {
                    return Err(corrupt("DiskANN could not read SQLite journal_mode"));
                }
                let name = mode.column_text(0)?;
                if mode.step()? != Step::Done {
                    return Err(corrupt("DiskANN journal_mode returned unexpected rows"));
                }
                Ok(name)
            },
        )?;
        validate_journal_mode(&name)
    }
    fn verify_writable_guard(&self) -> Result<()> {
        // The per-row write path is the only caller, so retention is armed here
        // and never by open, control, maintenance or query reads.
        self.arm_writer(0)?;
        // OFF disables SQLite rollback itself, including nested carrier writes.
        // Refuse it before action; never silently change the host's settings.
        self.require_rollback_journal()?;
        self.check_format()?;
        self.validate_schema()?;
        let m = self.read_metadata_drained()?;
        self.validate_generation_identities(&m)?;
        self.verify_guard()
    }

    fn verify_guard(&self) -> Result<()> {
        // A full-table UPDATE over these two immutable rows forces SQLite's
        // carrier to journal every nested graph write. There are intentionally
        // no triggers: ENABLE_TRIGGER=off, FAIL, and IGNORE cannot remove or
        // weaken the statement's rollback boundary.
        let table = self.names.base("diskann_txn");
        let (kind, columns, without_rowid, strict) = self.pragma_table_row(
            &table,
            [
                "atomic guard column count",
                "atomic guard WITHOUT ROWID flag",
                "atomic guard STRICT flag",
            ],
            "DiskANN atomic guard must be an ordinary rowid shadow table",
        )?;
        if !matches!(kind.as_str(), "table" | "shadow")
            || columns != 2
            || without_rowid != 0
            || strict != 0
        {
            return Err(corrupt(
                "DiskANN atomic guard must be an ordinary rowid shadow table",
            ));
        }
        self.validate_columns(
            &table,
            &[("singleton", "INTEGER", 0, 1), ("value", "INTEGER", 1, 0)],
            SLOT_CATALOG_COLUMNS,
        )?;
        self.guard_relations(SLOT_GUARD_INDEX_LIST, "pragma_index_list")?;
        self.guard_relations(SLOT_GUARD_FOREIGN_KEYS, "pragma_foreign_key_list")?;
        self.with_writer(
            SLOT_GUARD_ROWS,
            || {
                format!(
                    "SELECT singleton,value FROM {} ORDER BY singleton LIMIT 3",
                    self.names.txn
                )
            },
            |rows| {
                for singleton in [1, 2] {
                    if rows.step()? != Step::Row
                        || nonnegative(rows, 0, "atomic guard singleton")? != singleton
                        || nonnegative(rows, 1, "atomic guard value")? != 0
                    {
                        return Err(corrupt(
                            "DiskANN atomic guard must contain its two unchanged rows",
                        ));
                    }
                }
                if rows.step()? != Step::Done {
                    return Err(corrupt("DiskANN atomic guard contains unexpected rows"));
                }
                Ok(())
            },
        )?;

        // TEMP triggers can target a non-TEMP table. Conservatively reject the
        // matching base name in both schemas before EVERY carrier preparation.
        self.reject_guard_triggers(&self.names.schema, SLOT_GUARD_TRIGGER)?;
        if !self.names.schema.eq_ignore_ascii_case("temp") {
            self.reject_guard_triggers("temp", SLOT_GUARD_TEMP_TRIGGER)?;
        }
        Ok(())
    }

    fn guard_relations(&self, slot: usize, pragma: &'static str) -> Result<()> {
        self.with_writer(
            slot,
            || format!("SELECT 1 FROM {pragma}(?1,?2) LIMIT 1"),
            |relations| {
                relations.bind_text(1, &self.names.base("diskann_txn"))?;
                relations.bind_text(2, &self.names.schema)?;
                if relations.step()? != Step::Done {
                    return Err(corrupt(
                        "DiskANN atomic guard cannot have indices or foreign keys",
                    ));
                }
                Ok(())
            },
        )
    }

    fn reject_guard_triggers(&self, schema: &str, slot: usize) -> Result<()> {
        let sql = qualified_name(schema, "sqlite_schema")?;
        self.with_writer(
            slot,
            || {
                format!(
                    "SELECT 1 FROM {sql} WHERE type='trigger' AND tbl_name=?1 COLLATE NOCASE LIMIT 1"
                )
            },
            |trigger| {
                trigger.bind_text(1, &self.names.base("diskann_txn"))?;
                if trigger.step()? != Step::Done {
                    return Err(corrupt(
                        "DiskANN atomic guard cannot have schema or TEMP triggers",
                    ));
                }
                Ok(())
            },
        )
    }
}

#[cfg(test)]
mod quant_cap_tests {
    use super::*;
    use crate::index_options::{
        QuantizationMode, SQ4_MAX_DIM_COSINE, SQ4_MAX_DIM_L2, SQ8_MAX_DIM_COSINE, SQ8_MAX_DIM_L2,
    };

    fn space(dim: usize, distance_type: DistanceType) -> NamedVectorSpace {
        NamedVectorSpace {
            vector_name: "embedding".into(),
            dim,
            distance_type,
            vector_type: VectorType::Float32,
        }
    }

    #[test]
    fn scalar_dimension_caps_reject_oversized_tables_before_any_sql() {
        assert_eq!(SQ8_MAX_DIM_L2, 3840);
        assert_eq!(SQ8_MAX_DIM_COSINE, 3836);
        assert_eq!(SQ4_MAX_DIM_L2, 7680);
        assert_eq!(SQ4_MAX_DIM_COSINE, 7672);
        for (mode, cap_l2, cap_cosine) in [
            (QuantizationMode::Sq8, SQ8_MAX_DIM_L2, SQ8_MAX_DIM_COSINE),
            (QuantizationMode::Sq4, SQ4_MAX_DIM_L2, SQ4_MAX_DIM_COSINE),
        ] {
            let options = DiskAnnOptions {
                quantization: mode,
                ..DiskAnnOptions::default()
            };
            for (dim, distance_type, maximum) in [
                (cap_l2 + 1, DistanceType::L2, cap_l2),
                (cap_cosine + 1, DistanceType::Cosine, cap_cosine),
                // Cosine pays four extra compensation bytes, so the L2 bound alone
                // would still overflow one slab.
                (cap_l2, DistanceType::Cosine, cap_cosine),
            ] {
                // SAFETY: the scalar dimension bound rejects the declaration before
                // the constructor performs any SQL, so this dangling borrow is never
                // dereferenced by SQLite.
                let connection =
                    unsafe { Connection::borrow(std::ptr::NonNull::dangling().as_ptr()) }.unwrap();
                let error = DiskAnnTable::open(
                    connection,
                    "main",
                    "v",
                    space(dim, distance_type),
                    options.clone(),
                    false,
                )
                .err()
                .expect("an oversized scalar table must fail closed");
                assert!(
                    error
                        .message
                        .contains(&format!("at most {maximum} dimensions")),
                    "{}",
                    error.message
                );
            }
        }
        // `none`, `auto` and `pq` derive their geometry from the population, so
        // the same dimensions stay declarable for them.
        for mode in [
            QuantizationMode::Auto,
            QuantizationMode::None,
            QuantizationMode::Pq,
        ] {
            let options = DiskAnnOptions {
                quantization: mode,
                ..DiskAnnOptions::default()
            };
            assert_eq!(
                options.quantization.max_dim(true),
                None,
                "{mode:?} has no fixed scalar stride"
            );
        }
    }
}

#[cfg(test)]
mod canonical_floor_tests {
    use super::*;
    #[test]
    fn short_name_floor_preserves_host_boundaries() {
        let floor = canonical_workspace_floor(&StorageNames::new("main", "v").unwrap(), 8).unwrap();
        assert_eq!(floor, 26_824);
        assert!(24_576 < floor);
        assert!(27_000 >= floor);
        assert!(27_000 < floor + 32 * 8);
    }
}

/// A `DiskAnnTable` stub with a dangling host connection for pure-Rust tests.
///
/// The retained statement pool, the writer set, the navigation-cache cell and
/// the query-path budget math are pure Rust accounting: nothing in a unit test
/// that uses this stub issues SQL, so the dangling pointer is never
/// dereferenced and only satisfies the type.
#[cfg(test)]
pub(crate) fn test_table(options: DiskAnnOptions) -> DiskAnnTable {
    // SAFETY: no SQLite routine is called on this connection in any unit test
    // that uses this stub, so the dangling pointer is never dereferenced.
    let connection =
        unsafe { Connection::borrow(std::ptr::NonNull::<ffi::sqlite3>::dangling().as_ptr()) }
            .unwrap();
    let space = NamedVectorSpace {
        vector_name: "embedding".into(),
        dim: 8,
        distance_type: DistanceType::L2,
        vector_type: VectorType::Float32,
    };
    // Same descriptor policy as the real constructor, so a test of the retained
    // canonical bytes sees exactly what a live table holds (P3b).
    let descriptor = descriptor(&space, &options);
    let descriptor_bytes = serde_json::to_vec(&descriptor).expect("descriptor serializes");
    DiskAnnTable {
        connection,
        names: StorageNames::new("main", "v").unwrap(),
        space,
        options,
        descriptor,
        descriptor_bytes,
        vector_bytes: 32,
        writer: RefCell::new(WriterStatements::new()),
        query_stmts: RefCell::new(QueryStatements::new()),
        nav_cache: RefCell::new(None),
        nav_cache_in_use: Cell::new(false),
    }
}

#[cfg(test)]
mod descriptor_bytes_tests {
    use super::*;

    /// P3b: the retained bytes are exactly the serialization of the declared
    /// descriptor, which is what lets the per-query check compare bytes and skip
    /// the parse. Reading the stored copy back through the validator also proves
    /// the two modules agree on the same canonical form.
    #[test]
    fn table_retains_the_canonical_descriptor_serialization() {
        let table = test_table(DiskAnnOptions::default());
        assert_eq!(
            table.descriptor_bytes,
            serde_json::to_vec(&table.descriptor).expect("descriptor serializes")
        );
        validate_descriptor(
            &table.descriptor_bytes,
            &table.descriptor,
            Some(&table.descriptor_bytes),
        )
        .unwrap();
    }
}

#[cfg(test)]
mod nav_cache_lease_tests {
    use super::*;

    /// The shared pure-Rust table stub.
    fn stub() -> DiskAnnTable {
        test_table(DiskAnnOptions::default())
    }

    fn key(generation_id: u64) -> nav_cache::CacheKey {
        nav_cache::CacheKey {
            instance_id: [0x41; 16],
            generation_id,
            source_revision: 1,
            source_hash: [0x42; 32],
            config_hash: [0x43; 32],
            total_count: 16,
            root_local_id: 0,
            total_changes: 0,
            shadow_stamp: nav_cache::ShadowStamp {
                tables: 10,
                rootpage_sum: 4_242,
            },
            data_version: 0,
            schema_version: 0,
            retired_count: 0,
        }
    }

    fn store(table: &DiskAnnTable, generation_id: u64) {
        let lease = table.begin_nav_cache().expect("an idle table leases");
        lease.commit(nav_cache::NavCache::new_unquantized(key(generation_id)));
    }

    #[test]
    fn nested_begin_nav_cache_declines_without_panicking() {
        let table = stub();
        let mut lease = table.begin_nav_cache().expect("an idle table leases");
        // A nested call must neither borrow the cell again nor spend the budget
        // twice: it returns None and runs the uncached path.
        assert!(table.begin_nav_cache().is_none());
        assert!(
            !table.evict_nav_cache(),
            "a leased cache is never dropped underneath the operation"
        );
        // The outstanding lease is unaffected and still commits.
        assert!(lease.take().is_none());
        lease.commit(nav_cache::NavCache::new_unquantized(key(1)));
        assert!(!table.nav_cache_in_use.get());
        let mut next = table
            .begin_nav_cache()
            .expect("the committed cache leases again");
        assert_eq!(next.take().expect("committed cache").key().generation_id, 1);
    }

    #[test]
    fn dropping_a_lease_without_commit_discards_and_releases() {
        let table = stub();
        store(&table, 2);
        {
            let mut lease = table.begin_nav_cache().expect("a stored cache leases");
            assert!(lease.take().is_some());
            assert!(table.begin_nav_cache().is_none());
        }
        assert!(
            !table.nav_cache_in_use.get(),
            "Drop always restores availability"
        );
        assert!(
            table.nav_cache.borrow().is_none(),
            "an uncommitted cache is discarded, not restored"
        );
        let mut lease = table.begin_nav_cache().expect("the next call leases again");
        assert!(lease.take().is_none(), "the discarded cache is gone");
    }

    #[test]
    fn commit_restores_the_cache_for_the_next_lease() {
        let table = stub();
        store(&table, 3);
        let mut lease = table.begin_nav_cache().expect("a stored cache leases");
        let taken = lease.take().expect("the stored cache");
        assert_eq!(taken.key().generation_id, 3);
        // Hand it back exactly as the query path does once the key still holds.
        lease.commit(taken);
        assert!(!table.nav_cache_in_use.get());
        let mut next = table.begin_nav_cache().expect("the restored cache leases");
        assert_eq!(next.take().expect("restored cache").key().generation_id, 3);
    }

    #[test]
    fn evict_nav_cache_drops_a_stored_cache_cleanly() {
        let table = stub();
        assert!(!table.evict_nav_cache(), "nothing is stored yet");
        store(&table, 4);
        assert!(table.evict_nav_cache(), "a stored cache is dropped");
        assert!(table.nav_cache.borrow().is_none());
        assert!(!table.evict_nav_cache(), "and the table is empty again");
        let mut lease = table.begin_nav_cache().expect("an evicted table leases");
        assert!(lease.take().is_none());
    }

    #[test]
    fn dropping_a_table_with_a_stored_cache_is_clean() {
        let table = stub();
        store(&table, 6);
        drop(table);
    }
}

#[cfg(test)]
mod query_statement_tests {
    use super::*;

    /// Serializes the tests that assert process-wide gauge deltas.
    ///
    /// The Debug gauge is shared by the whole test binary, so concurrent tests
    /// in this module would otherwise interleave their increments.
    static GAUGE_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

    fn gauge_lock() -> std::sync::MutexGuard<'static, ()> {
        GAUGE_LOCK
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
    }

    /// The shared pure-Rust table stub.
    fn stub() -> DiskAnnTable {
        test_table(DiskAnnOptions::default())
    }

    /// A retained statement with an explicit measurement.
    ///
    /// The fixture owns no host VM, so storing, taking and finalizing it never
    /// dispatches a mocked SQLite API.
    fn retained(slot_bytes: usize) -> RetainedQueryStmt {
        RetainedQueryStmt {
            statement: crate::sqlite::test_statement(),
            bytes: slot_bytes,
            reprepares: 0,
        }
    }

    #[cfg(debug_assertions)]
    fn gauge() -> u64 {
        crate::diskann_query::query_stmt_retained()
    }

    #[test]
    fn slot_take_and_put_keep_bytes_and_the_retained_gauge_exact() {
        let _guard = gauge_lock();
        let mut pool = QueryStatements::new();
        pool.set_admitted_cap(usize::MAX);
        #[cfg(debug_assertions)]
        let before = gauge();

        assert!(pool.try_admit_within_cap(QSLOT_NODE_EXPAND, retained(120)));
        assert_eq!(pool.slot_bytes(QSLOT_NODE_EXPAND), 120);
        assert_eq!(pool.aggregate(), 120);
        assert_eq!(pool.tier_a_bytes(), 120);
        assert_eq!(pool.tier_b_bytes(), 0);
        #[cfg(debug_assertions)]
        assert_eq!(gauge(), before + 1);

        // Taking a statement out does not un-count it: it stays retained until
        // it is put back or finalized.
        let taken = pool.take(QSLOT_NODE_EXPAND).expect("admitted slot");
        assert_eq!(taken.bytes, 120);
        assert_eq!(pool.slot_bytes(QSLOT_NODE_EXPAND), 0);
        #[cfg(debug_assertions)]
        assert_eq!(gauge(), before + 1);

        assert!(pool.put(QSLOT_NODE_EXPAND, taken));
        assert_eq!(pool.aggregate(), 120);
        #[cfg(debug_assertions)]
        assert_eq!(gauge(), before + 1);

        // A non-empty slot never accepts a second statement silently: the
        // returned statement is finalized and its taken gauge credit is released
        // exactly once, because `put` exclusively consumes a taken statement.
        let taken = pool.take(QSLOT_NODE_EXPAND).expect("admitted slot");
        assert!(pool.try_admit_within_cap(QSLOT_NODE_EXPAND, retained(10)));
        assert_eq!(
            pool.slot_bytes(QSLOT_NODE_EXPAND),
            10,
            "a foreign occupant keeps its own slot"
        );
        #[cfg(debug_assertions)]
        assert_eq!(gauge(), before + 2, "the refill added its own credit");
        assert!(!pool.put(QSLOT_NODE_EXPAND, taken));
        assert_eq!(pool.slot_bytes(QSLOT_NODE_EXPAND), 10);
        #[cfg(debug_assertions)]
        assert_eq!(gauge(), before + 1, "the rejected return left the gauge");
        assert_eq!(pool.aggregate(), 10);

        assert!(pool.evict());
        assert_eq!(pool.aggregate(), 0);
        assert_eq!(pool.admitted_cap(), 0, "eviction closes admission");
        #[cfg(debug_assertions)]
        assert_eq!(gauge(), before);
        assert!(!pool.evict(), "an empty pool reports no eviction");
    }

    #[test]
    fn format7_projections_pin_build_parameters_and_the_adjacency_parameter() {
        let table = stub();
        // Both durable records project the four build parameters contiguously and
        // in this order: the row readers address them by index.
        let tail = ["degree", "build_list_size", "alpha_bits", "quantization"]
            .map(int_projection)
            .join(",");
        let generations = generation_sql(&table);
        assert!(generations.contains(&tail), "{generations}");
        assert!(
            generations.ends_with("FROM \"main\".\"v_diskann_generations\" WHERE generation_id=?1")
        );
        let jobs = job_sql(&table);
        assert!(jobs.contains(&tail), "{jobs}");
        assert!(jobs.ends_with("FROM \"main\".\"v_diskann_jobs\" WHERE job_id=?1"));
        // One retained node slot serves every generation: the adjacency bound is
        // bound as ?2 instead of appearing in the SQL text.
        let node = graph_node_sql(&table);
        assert!(
            node.contains("CASE WHEN typeof(neighbors)='blob' THEN length(neighbors) ELSE -1 END")
        );
        assert!(node.contains("length(neighbors)<=?2"));
        assert!(!node.contains(&format!("<={}", crate::index_options::MAX_ADJACENCY_BYTES)));
        assert!(node.ends_with("FROM \"main\".\"v_diskann_graph_nodes\" WHERE node_key=?1"));
    }
    #[test]
    fn generation_tracking_evicts_only_on_a_published_generation_switch() {
        let _guard = gauge_lock();
        let table = stub();
        #[cfg(debug_assertions)]
        let before = gauge();
        {
            let mut pool = table.query_statements();
            pool.set_admitted_cap(usize::MAX);
            assert_eq!(
                pool.generation_id(),
                None,
                "a fresh pool names no generation"
            );
            assert!(pool.try_admit_within_cap(QSLOT_NODE_EXPAND, retained(120)));
            pool.set_generation_id(7);
            assert_eq!(pool.generation_id(), Some(7));
        }
        // The same generation keeps every retained reader exactly as it is.
        assert!(!table.evict_query_statements_if_generation_ne(7));
        assert_eq!(table.query_statements().aggregate(), 120);
        #[cfg(debug_assertions)]
        assert_eq!(gauge(), before + 1);
        // A new published generation evicts them and forgets the id, so the
        // next commit re-prepares with that generation's own bounds and shape.
        assert!(table.evict_query_statements_if_generation_ne(8));
        assert_eq!(table.query_statements().aggregate(), 0);
        assert_eq!(table.query_statements().generation_id(), None);
        assert_eq!(table.query_statements().admitted_cap(), 0);
        // An already-empty pool reports no eviction, so the Debug counter and
        // the Tier-B epoch are advanced only by a real finalize.
        assert!(!table.evict_query_statements_if_generation_ne(8));
        #[cfg(debug_assertions)]
        assert_eq!(gauge(), before);
    }

    #[test]
    fn anchor_lease_returns_only_in_the_same_tier_b_epoch() {
        let _guard = gauge_lock();
        let mut pool = QueryStatements::new();
        pool.set_admitted_cap(usize::MAX);
        #[cfg(debug_assertions)]
        let before = gauge();

        assert!(pool.try_admit_within_cap(QSLOT_META_ANCHOR, retained(200)));
        let epoch = pool.tier_b_epoch();
        let (anchor, lease) = pool.take_anchor().expect("admitted anchor");
        assert_eq!(lease.tier_b_epoch, epoch);
        assert_eq!(lease.bytes, 200);
        assert_eq!(pool.tier_b_bytes(), 0);
        assert_eq!(pool.leased_anchor_bytes(), 200);
        #[cfg(debug_assertions)]
        assert_eq!(gauge(), before + 1, "a leased anchor stays retained");

        pool.return_anchor(anchor, Some(lease));
        assert_eq!(pool.slot_bytes(QSLOT_META_ANCHOR), 200);
        assert_eq!(pool.leased_anchor_bytes(), 0);
        assert_eq!(pool.tier_b_bytes(), 200);
        #[cfg(debug_assertions)]
        assert_eq!(gauge(), before + 1, "returning the anchor keeps its gauge");

        // A mismatched epoch means an eviction already reclaimed this budget:
        // the anchor is finalized and the gauge drops exactly once.
        let (anchor, lease) = pool.take_anchor().expect("admitted anchor");
        pool.evict_tier_b();
        assert_eq!(pool.tier_b_epoch(), epoch + 1);
        assert_eq!(
            pool.leased_anchor_bytes(),
            0,
            "eviction clears leased bytes"
        );
        pool.return_anchor(anchor, Some(lease));
        assert!(pool.slots[QSLOT_META_ANCHOR].is_none());
        assert_eq!(pool.leased_anchor_bytes(), 0);
        #[cfg(debug_assertions)]
        assert_eq!(gauge(), before);
    }

    #[test]
    fn transient_and_new_anchor_accounting_finalizes_unmeasurable_returns() {
        let _guard = gauge_lock();
        let mut pool = QueryStatements::new();
        pool.set_admitted_cap(usize::MAX);
        #[cfg(debug_assertions)]
        let before = gauge();

        // A transient anchor was never admitted: finalizing it is a gauge no-op.
        pool.return_anchor(crate::sqlite::test_statement(), None);
        #[cfg(debug_assertions)]
        assert_eq!(gauge(), before);

        // A freshly prepared anchor admitted at commit time is counted as soon
        // as it is registered, and putting it back keeps the gauge unchanged.
        let lease = pool.register_new_anchor(300, 0);
        assert_eq!(pool.leased_anchor_bytes(), 300);
        #[cfg(debug_assertions)]
        assert_eq!(gauge(), before + 1);
        pool.return_anchor(crate::sqlite::test_statement(), Some(lease));
        assert_eq!(pool.slot_bytes(QSLOT_META_ANCHOR), 300);
        assert_eq!(pool.leased_anchor_bytes(), 0);
        #[cfg(debug_assertions)]
        assert_eq!(gauge(), before + 1);

        // Check the anchor out again so the slot is empty, then prove a
        // reprepare whose statement SQLite no longer measures is finalized
        // instead of being retained against an unknown footprint.
        let (taken, taken_lease) = pool.take_anchor().expect("admitted anchor");
        let lease = pool.register_new_anchor(300, 7);
        pool.return_anchor(crate::sqlite::test_statement(), Some(lease));
        assert!(pool.slots[QSLOT_META_ANCHOR].is_none());
        assert_eq!(
            pool.leased_anchor_bytes(),
            300,
            "the checked-out anchor remains leased"
        );
        #[cfg(debug_assertions)]
        assert_eq!(gauge(), before + 1);

        pool.return_anchor(taken, Some(taken_lease));
        assert_eq!(pool.slot_bytes(QSLOT_META_ANCHOR), 300);
        assert_eq!(pool.leased_anchor_bytes(), 0);
        #[cfg(debug_assertions)]
        assert_eq!(gauge(), before + 1);

        pool.evict();
        #[cfg(debug_assertions)]
        assert_eq!(gauge(), before);
    }

    #[test]
    fn trim_tier_b_to_finalizes_largest_tier_b_and_counts_leased_bytes() {
        let _guard = gauge_lock();
        let mut pool = QueryStatements::new();
        pool.set_admitted_cap(usize::MAX);
        assert!(pool.try_admit_within_cap(QSLOT_NODE_EXPAND, retained(100)));
        assert!(pool.try_admit_within_cap(QSLOT_GENERATION, retained(200)));
        assert!(pool.try_admit_within_cap(QSLOT_SHADOW_STAMP, retained(300)));
        assert!(pool.try_admit_within_cap(QSLOT_META_ANCHOR, retained(50)));
        #[cfg(debug_assertions)]
        let before = gauge();

        // Largest-first: the 300-byte reader goes before the 200-byte one.
        pool.trim_tier_b_to(250);
        assert_eq!(pool.slot_bytes(QSLOT_SHADOW_STAMP), 0);
        assert_eq!(pool.tier_b_bytes(), 250);
        assert_eq!(
            pool.slot_bytes(QSLOT_NODE_EXPAND),
            100,
            "Tier-A is never trimmed here"
        );
        #[cfg(debug_assertions)]
        assert_eq!(gauge(), before - 1);

        // A checked-out anchor counts against the same Tier-B budget even while
        // its slot is empty, so only the remaining in-slot reader is finalized.
        let (anchor, lease) = pool.take_anchor().expect("admitted anchor");
        assert_eq!(pool.tier_b_bytes(), 200);
        assert_eq!(pool.leased_anchor_bytes(), 50);
        pool.trim_tier_b_to(200);
        assert_eq!(pool.tier_b_bytes(), 0);
        assert_eq!(pool.leased_anchor_bytes(), 50);
        assert_eq!(pool.tier_a_bytes(), 100);
        #[cfg(debug_assertions)]
        assert_eq!(gauge(), before - 2);

        pool.return_anchor(anchor, Some(lease));
        assert_eq!(pool.slot_bytes(QSLOT_META_ANCHOR), 50);
        assert_eq!(pool.leased_anchor_bytes(), 0);
        #[cfg(debug_assertions)]
        assert_eq!(gauge(), before - 2);
    }

    #[test]
    fn trim_to_cap_demotes_tier_b_before_tier_a() {
        let _guard = gauge_lock();
        let mut pool = QueryStatements::new();
        pool.set_admitted_cap(1000);
        assert!(pool.try_admit_within_cap(QSLOT_NODE_EXPAND, retained(150)));
        assert!(pool.try_admit_within_cap(QSLOT_RERANK_POINT, retained(100)));
        assert!(pool.try_admit_within_cap(QSLOT_GENERATION, retained(400)));
        assert!(pool.try_admit_within_cap(QSLOT_SHADOW_STAMP, retained(300)));
        #[cfg(debug_assertions)]
        let before = gauge();

        pool.set_admitted_cap(400);
        pool.trim_to_cap();
        assert_eq!(
            pool.tier_b_bytes(),
            0,
            "both Tier-B readers are demoted first"
        );
        assert_eq!(pool.tier_a_bytes(), 250);
        assert_eq!(pool.slot_bytes(QSLOT_NODE_EXPAND), 150);
        assert_eq!(pool.slot_bytes(QSLOT_RERANK_POINT), 100);
        #[cfg(debug_assertions)]
        assert_eq!(gauge(), before - 2);

        // Tier-A is demoted only after every Tier-B reader is gone, and then
        // largest-first as well.
        pool.set_admitted_cap(120);
        pool.trim_to_cap();
        assert_eq!(pool.tier_a_bytes(), 100);
        assert_eq!(pool.slot_bytes(QSLOT_NODE_EXPAND), 0);
        assert_eq!(pool.slot_bytes(QSLOT_RERANK_POINT), 100);
        #[cfg(debug_assertions)]
        assert_eq!(gauge(), before - 3);
    }

    #[test]
    fn trim_to_cap_with_leased_demotes_around_a_live_anchor() {
        let _guard = gauge_lock();
        let mut pool = QueryStatements::new();
        pool.set_admitted_cap(usize::MAX);
        assert!(pool.try_admit_within_cap(QSLOT_NODE_EXPAND, retained(150)));
        assert!(pool.try_admit_within_cap(QSLOT_GENERATION, retained(400)));
        pool.register_new_anchor(200, 0);
        assert_eq!(pool.aggregate(), 550);
        assert_eq!(pool.leased_anchor_bytes(), 200);
        // The explicit cap includes the live lease: Tier-B goes first and the
        // remaining Tier-A reader fits exactly.
        pool.trim_to_cap_with_leased(350);
        assert_eq!(pool.aggregate(), 150);
        assert_eq!(pool.leased_anchor_bytes(), 200);
        assert_eq!(pool.slot_bytes(QSLOT_NODE_EXPAND), 150);
        // An empty pool over a live lease still stops cleanly.
        pool.trim_to_cap_with_leased(100);
        assert_eq!(pool.aggregate(), 0);
        assert_eq!(pool.leased_anchor_bytes(), 200);
    }

    #[test]
    fn put_demotes_to_the_cap_after_growth_and_releases_a_rejected_return() {
        let _guard = gauge_lock();
        let mut pool = QueryStatements::new();
        pool.set_admitted_cap(100);
        #[cfg(debug_assertions)]
        let before = gauge();

        assert!(pool.try_admit_within_cap(QSLOT_NODE_EXPAND, retained(60)));
        assert!(pool.try_admit_within_cap(QSLOT_GENERATION, retained(30)));
        assert_eq!(pool.aggregate(), 90);
        #[cfg(debug_assertions)]
        assert_eq!(gauge(), before + 2);

        // A transparent reprepare grew the taken Tier-A reader to 80 bytes: the
        // return still stores it, and the pool then demotes largest-first,
        // preferring Tier-B, so the 30-byte generation reader leaves.
        let taken = pool.take(QSLOT_NODE_EXPAND).expect("admitted reader");
        let grown = RetainedQueryStmt {
            statement: taken.statement,
            bytes: 80,
            reprepares: 0,
        };
        assert!(
            pool.take(QSLOT_NODE_EXPAND).is_none(),
            "the slot is empty after take()"
        );
        assert!(pool.put(QSLOT_NODE_EXPAND, grown));
        assert_eq!(pool.aggregate(), 110 - 30, "the Tier-B reader was demoted");
        assert_eq!(pool.slot_bytes(QSLOT_GENERATION), 0);
        assert_eq!(pool.slot_bytes(QSLOT_NODE_EXPAND), 80);
        #[cfg(debug_assertions)]
        assert_eq!(gauge(), before + 1, "growth demoted exactly one reader");

        // A rejected return (occupied slot) finalizes the taken statement and
        // releases its gauge credit exactly once: `put` exclusively consumes it.
        let taken = pool.take(QSLOT_NODE_EXPAND).expect("admitted reader");
        assert!(pool.try_admit_within_cap(QSLOT_NODE_EXPAND, retained(10)));
        #[cfg(debug_assertions)]
        assert_eq!(gauge(), before + 2, "the fresh admission added a credit");
        assert!(
            !pool.put(QSLOT_NODE_EXPAND, taken),
            "an occupied slot refuses the return"
        );
        assert_eq!(
            pool.slot_bytes(QSLOT_NODE_EXPAND),
            10,
            "the foreign occupant keeps its own slot"
        );
        #[cfg(debug_assertions)]
        assert_eq!(
            gauge(),
            before + 1,
            "the rejected return released its credit"
        );
        // An out-of-range return is refused and released the same way.
        let taken = pool.take(QSLOT_NODE_EXPAND).expect("admitted reader");
        assert!(!pool.put(QUERY_SLOTS, taken));
        #[cfg(debug_assertions)]
        assert_eq!(
            gauge(),
            before,
            "out-of-range returns release their credit too"
        );

        pool.evict();
        #[cfg(debug_assertions)]
        assert_eq!(gauge(), before);
    }

    #[test]
    fn try_admit_within_cap_respects_the_cap_slot_and_leased_anchor() {
        let _guard = gauge_lock();
        let mut pool = QueryStatements::new();
        pool.set_admitted_cap(100);
        #[cfg(debug_assertions)]
        let before = gauge();

        assert!(pool.try_admit_within_cap(QSLOT_NODE_IDENTITY, retained(60)));
        // The same slot is never overwritten.
        assert!(!pool.try_admit_within_cap(QSLOT_NODE_IDENTITY, retained(10)));
        assert_eq!(pool.slot_bytes(QSLOT_NODE_IDENTITY), 60);
        // A second statement no longer fits the exact envelope.
        assert!(!pool.try_admit_within_cap(QSLOT_NODE_EXPAND, retained(50)));
        assert_eq!(pool.aggregate(), 60);
        // A leased anchor consumes the same disjoint envelope.
        let lease = pool.register_new_anchor(30, 0);
        assert!(!pool.try_admit_within_cap(QSLOT_NODE_EXPAND, retained(20)));
        assert_eq!(pool.aggregate(), 60);
        // Returning it to its slot frees the lease and admits exactly to the cap.
        pool.return_anchor(crate::sqlite::test_statement(), Some(lease));
        assert_eq!(pool.aggregate(), 90);
        assert!(
            pool.try_admit_within_cap(QSLOT_NODE_EXPAND, retained(10)),
            "a statement exactly at the cap is admitted"
        );
        assert_eq!(pool.admitted_cap(), 100);
        #[cfg(debug_assertions)]
        assert_eq!(gauge(), before + 3);
        // Slots beyond the pool are refused instead of panicking.
        assert!(!pool.try_admit_within_cap(QUERY_SLOTS, retained(1)));

        pool.evict();
        #[cfg(debug_assertions)]
        assert_eq!(gauge(), before);
    }

    #[test]
    fn evict_tier_b_finalizes_only_tier_b_and_advances_the_epoch() {
        let _guard = gauge_lock();
        let mut pool = QueryStatements::new();
        pool.set_admitted_cap(usize::MAX);
        assert!(pool.try_admit_within_cap(QSLOT_NODE_EXPAND, retained(100)));
        assert!(pool.try_admit_within_cap(QSLOT_GENERATION, retained(80)));
        assert!(pool.try_admit_within_cap(QSLOT_META_ANCHOR, retained(50)));
        let (anchor, lease) = pool.take_anchor().expect("admitted anchor");
        #[cfg(debug_assertions)]
        let before = gauge();
        let epoch = pool.tier_b_epoch();

        pool.evict_tier_b();
        assert_eq!(pool.tier_b_bytes(), 0);
        assert_eq!(
            pool.tier_a_bytes(),
            100,
            "Tier-A survives a Tier-B eviction"
        );
        assert_eq!(pool.leased_anchor_bytes(), 0);
        assert_eq!(pool.tier_b_epoch(), epoch + 1);
        #[cfg(debug_assertions)]
        assert_eq!(
            gauge(),
            before - 1,
            "only the in-slot Tier-B reader left the gauge"
        );

        pool.return_anchor(anchor, Some(lease));
        #[cfg(debug_assertions)]
        assert_eq!(gauge(), before - 2, "the stale leased anchor finalizes too");

        assert!(pool.evict());
        assert_eq!(pool.admitted_cap(), 0);
        assert_eq!(pool.tier_b_epoch(), epoch + 2);
        #[cfg(debug_assertions)]
        assert_eq!(gauge(), before - 3);
    }

    #[test]
    fn arming_writer_retention_evicts_the_query_pool() {
        let _guard = gauge_lock();
        let table = stub();
        #[cfg(debug_assertions)]
        let before = gauge();
        {
            let mut pool = table.query_statements();
            pool.set_admitted_cap(usize::MAX);
            assert!(pool.try_admit_within_cap(QSLOT_NODE_EXPAND, retained(120)));
            assert!(pool.try_admit_within_cap(QSLOT_GENERATION, retained(80)));
        }
        assert_eq!(table.query_statements().aggregate(), 200);
        #[cfg(debug_assertions)]
        assert_eq!(gauge(), before + 2);

        // A per-row write claims the budget: the read-only pool is finalized
        // before the writer set arms, so the two retained sets never coexist.
        table.arm_writer(0).expect("the stub has no SQL workspace");
        assert_eq!(table.query_statements().aggregate(), 0);
        assert!(table.writer.borrow().armed);
        #[cfg(debug_assertions)]
        assert_eq!(gauge(), before);

        // The maintenance/control suppression path evicts it the same way.
        {
            let mut pool = table.query_statements();
            pool.set_admitted_cap(usize::MAX);
            assert!(pool.try_admit_within_cap(QSLOT_NODE_IDENTITY, retained(40)));
        }
        let _suppression = table.suppress_writer_retention();
        assert_eq!(table.query_statements().aggregate(), 0);
        #[cfg(debug_assertions)]
        assert_eq!(gauge(), before);
    }

    #[test]
    fn dropping_the_table_finalizes_every_retained_query_statement() {
        let _guard = gauge_lock();
        let table = stub();
        #[cfg(debug_assertions)]
        let before = gauge();
        {
            let mut pool = table.query_statements();
            pool.set_admitted_cap(usize::MAX);
            assert!(pool.try_admit_within_cap(QSLOT_NODE_EXPAND, retained(120)));
            assert!(pool.try_admit_within_cap(QSLOT_META_ANCHOR, retained(50)));
            assert!(pool.try_admit_within_cap(QSLOT_GENERATION, retained(80)));
        }
        #[cfg(debug_assertions)]
        assert_eq!(gauge(), before + 3);
        drop(table);
        #[cfg(debug_assertions)]
        assert_eq!(gauge(), before);
    }
}
