//! SQLite callbacks for vectorlite. Callbacks validate the host's arguments and
//! delegate policy to safe helpers; numeric work lives in `crate::core`.

#![deny(unsafe_op_in_unsafe_fn)]

use crate::diskann_registration::{Registration, TargetLease};
use std::cell::{Cell, UnsafeCell};
use std::ffi::CStr;
use std::marker::PhantomData;
use std::os::raw::{c_char, c_int, c_void};
use std::rc::Rc;
use std::sync::Arc;

use crate::batch_input::BatchView;
use crate::core::{Index, RowidSet, SearchFilter, SearchResult};
use crate::diskann_store::{AnchorLease, DiskAnnTable, LiveIdProbe, QueryProjection, QueryRows};
use crate::ffi::{
    self, sqlite3, sqlite3_context, sqlite3_index_info, sqlite3_module, sqlite3_value,
    sqlite3_vtab, sqlite3_vtab_cursor, Value,
};
use crate::index_error::IndexError;
use crate::index_options::BackendOptions;
use crate::registry::{IndexEntry, Registry, RegistryKey};
use crate::scalar::{self, KnnParam, KNN_PARAM_TYPE};
use crate::sqlite::{Connection, Statement};
use crate::vector;
use crate::vector_space::{parse_named_vector_space, NamedVectorSpace};

const COL_VECTOR: c_int = 0;
const COL_DISTANCE: c_int = 1;
const COL_OPERATION: c_int = 2;
const COL_PATH: c_int = 3;
const COL_FILTER: c_int = 4;
const FUNC_KNN: c_int = ffi::SQLITE_INDEX_CONSTRAINT_FUNCTION as c_int;
const SQLITE_VTAB_DIRECTONLY_MIN_VERSION: c_int = 3_031_000;
// The low bits remain SQLite's argument count, preserving the checked plan.
const PLAN_VECTOR_OUTPUT: c_int = 1 << 30;
/// HNSW has no DiskANN `cache_bytes` budget, so IN/blob filters are capped at a
/// fixed slot count and rejected with SQLITE_TOOBIG above that bound.
const HNSW_IN_LIMIT: usize = 1_048_576;
const UPDATE_ARGC: c_int = 7;

/// SQLite owns the header and can write it while Rust holds shared references
/// to the table state. `UnsafeCell` explicitly permits those writes. `repr(C)`
/// and the first-field layout make a VTab pointer a valid sqlite3_vtab pointer.
/// Callbacks are serialized by the connection; the registry outlives every VTab.
#[repr(C)]
pub struct VTab {
    base: UnsafeCell<sqlite3_vtab>,
    registry: *mut Registry,
    schema: String,
    table: String,
    db: *mut sqlite3,
    // Retaining the entry avoids registry lookups and key allocations in row
    // callbacks, while the registry retains it across xDisconnect/xConnect.
    backend: Backend,
    diskann_registration: Option<Arc<Registration>>,
    diskann_lease: Option<TargetLease>,
}

/// HNSW retains its registry-owned graph. DiskANN owns only host-connection
/// handles; its authoritative data survives independently in shadow tables.
enum Backend {
    Hnsw(Rc<IndexEntry>),
    Diskann(Box<DiskAnnTable>),
}

thread_local! {
    static DISKANN_CALLBACK_ACTIVE: Cell<bool> = const { Cell::new(false) };
}

/// Keeps exact-scan, graph, and HNSW index paths under the same callback
/// reentrancy rule. The marker prevents moving cleanup to a different thread's
/// TLS instance.
struct DiskannCallbackGuard(PhantomData<Rc<()>>);

impl DiskannCallbackGuard {
    fn enter() -> Result<Self, VTabError> {
        DISKANN_CALLBACK_ACTIVE.with(|active| {
            if active.replace(true) {
                return Err(VTabError::with_code(
                    ffi::SQLITE_LOCKED as c_int,
                    "recursive vectorlite callbacks are not supported",
                ));
            }
            Ok(Self(PhantomData))
        })
    }

    fn for_backend(_backend: &Backend) -> Result<Option<Self>, VTabError> {
        Self::enter().map(Some)
    }
}

impl Drop for DiskannCallbackGuard {
    fn drop(&mut self) {
        DISKANN_CALLBACK_ACTIVE.with(|active| active.set(false));
    }
}

impl Backend {
    fn space(&self) -> &NamedVectorSpace {
        match self {
            Self::Hnsw(entry) => &entry.space,
            Self::Diskann(table) => table.space(),
        }
    }

    fn contains(&self, rowid: u64) -> Result<bool, VTabError> {
        match self {
            Self::Hnsw(entry) => Ok(entry.index.contains(rowid)),
            Self::Diskann(table) => table.contains(rowid).map_err(Into::into),
        }
    }

    fn mark_delete(&self, rowid: u64) -> Result<(), VTabError> {
        match self {
            Self::Hnsw(entry) => entry.index.mark_delete(rowid).map_err(VTabError::new),
            Self::Diskann(table) => table.mark_delete(rowid).map_err(Into::into),
        }
    }
}

#[repr(C)]
pub struct Cursor {
    base: sqlite3_vtab_cursor,
    result: Vec<SearchResult>,
    current: usize,
    /// Eagerly projected rows for `select_rowids()` or the lazy projection
    /// state a graph query resolves per row in `x_column(COL_VECTOR)`.
    disk_projection: QueryProjection,
    /// The cursor's live read anchor. While it is positioned on `Row` it holds
    /// the host read transaction open for every callback below.
    snapshot_anchor: Option<Statement<'static>>,
    /// Accounting proof for a `snapshot_anchor` admitted into
    /// `QSLOT_META_ANCHOR`; `None` marks a transient anchor.
    anchor_lease: Option<AnchorLease>,
}

impl Drop for Cursor {
    fn drop(&mut self) {
        // Defensive: `x_close` and the `x_filter` reuse path already return the
        // anchor through the table, so this normally does nothing. If a cursor
        // is ever dropped without one, finish the anchor instead of leaving the
        // retained gauge and leased bytes credited to a statement that is gone.
        if self.snapshot_anchor.is_none() && self.anchor_lease.is_none() {
            return;
        }
        // SAFETY: SQLite closes every cursor before it disconnects or destroys
        // the parent table, so the vtab header is still live while this cursor
        // drops. The callback serialization rule also excludes a concurrent
        // access to the table's retained statement pool.
        let vtab = unsafe { &*self.base.pVtab.cast::<VTab>() };
        release_cursor_anchor(self, &vtab.backend);
    }
}

/// Returns a cursor's snapshot anchor to the table's retained pool.
///
/// Both `x_close` and the `x_filter` reuse path call this before the statement
/// is replaced, so `query_stmt_retained` and the leased-anchor bytes stay exact
/// on every path. A backend without a retained query pool finalizes the anchor.
fn release_cursor_anchor(cursor: &mut Cursor, backend: &Backend) {
    let Some(anchor) = cursor.snapshot_anchor.take() else {
        cursor.anchor_lease = None;
        return;
    };
    let lease = cursor.anchor_lease.take();
    match backend {
        Backend::Diskann(table) => table.return_query_anchor(anchor, lease),
        Backend::Hnsw(_) => {
            let _ = anchor.finish();
        }
    }
}

#[derive(Debug)]
struct VTabError {
    code: c_int,
    message: String,
}

impl VTabError {
    fn new(message: impl Into<String>) -> Self {
        Self {
            code: ffi::SQLITE_ERROR as c_int,
            message: message.into(),
        }
    }

    fn with_code(code: c_int, message: impl Into<String>) -> Self {
        Self {
            code,
            message: message.into(),
        }
    }
}

impl From<IndexError> for VTabError {
    fn from(error: IndexError) -> Self {
        Self::with_code(error.code, error.message)
    }
}

impl From<&str> for VTabError {
    fn from(message: &str) -> Self {
        Self::new(message)
    }
}

impl VTab {
    fn key(&self) -> RegistryKey {
        (self.schema.clone(), self.table.clone())
    }

    fn report(&self, error: VTabError) -> c_int {
        // SAFETY: only the externally mutable header is accessed. SQLite
        // serializes callbacks, owns the existing error allocation, and accepts
        // a replacement allocated by its own allocator. No header reference is
        // kept across this call, and the Rust state is outside the UnsafeCell.
        unsafe {
            ffi::set_err(
                std::ptr::addr_of_mut!((*self.base.get()).zErrMsg),
                &error.message,
            );
        }
        error.code
    }
}

impl Drop for VTab {
    fn drop(&mut self) {
        let header = self.base.get_mut();
        // SAFETY: disconnect/destroy return ownership of this table to us;
        // zErrMsg is either null or a live allocation from SQLite's allocator.
        unsafe { ffi::sqlite_free(header.zErrMsg.cast()) };
        header.zErrMsg = std::ptr::null_mut();
    }
}

/// # Safety
/// `p` is a NUL-terminated string supplied for the current SQLite callback and
/// remains valid for the returned borrow.
unsafe fn cstr<'a>(p: *const c_char) -> Result<&'a str, VTabError> {
    if p.is_null() {
        return Err(VTabError::new("null string"));
    }
    // SAFETY: guaranteed by this helper's caller.
    unsafe { CStr::from_ptr(p) }
        .to_str()
        .map_err(|_| VTabError::new("string is not valid UTF-8"))
}

// ---- create / connect ----

struct TableDefinition {
    space: NamedVectorSpace,
    options: BackendOptions,
    vector_space_str: String,
    index_options_str: String,
}

impl TableDefinition {
    fn parse(vector_space_str: String, index_options_str: String) -> Result<Self, VTabError> {
        let space = parse_named_vector_space(&vector_space_str).map_err(|error| {
            VTabError::new(format!(
                "Invalid vector space: {vector_space_str}. Reason: {error}"
            ))
        })?;
        let options = BackendOptions::parse(&index_options_str).map_err(|error| {
            VTabError::new(format!(
                "Invalid index_options {index_options_str}. Reason: {error}"
            ))
        })?;
        Ok(Self {
            space,
            options,
            vector_space_str,
            index_options_str,
        })
    }
}

fn find_or_create_entry(
    registry: &mut Registry,
    is_create: bool,
    key: RegistryKey,
    definition: TableDefinition,
) -> Result<Rc<IndexEntry>, VTabError> {
    let TableDefinition {
        space,
        options,
        vector_space_str,
        index_options_str,
    } = definition;
    let BackendOptions::Hnsw(options) = options else {
        return Err(VTabError::new("HNSW registry cannot own a DiskANN table"));
    };
    if !is_create {
        if let Some(existing) = registry.find(&key) {
            if existing.vector_space_str == vector_space_str
                && existing.index_options_str == index_options_str
            {
                return Ok(existing);
            }
            return Err(VTabError::new(
                "HNSW connect declaration does not match the live registry entry",
            ));
        }
    }
    let index = Index::create(
        space.dim,
        space.distance_type,
        space.vector_type,
        options.max_elements,
        options.m,
        options.ef_construction,
        options.random_seed,
        options.allow_replace_deleted,
    )
    .map_err(|error| VTabError::new(format!("Failed to create virtual table: {error}")))?;
    Ok(registry.insert(
        key,
        IndexEntry {
            index,
            space,
            vector_space_str,
            index_options_str,
        },
    ))
}

#[allow(clippy::too_many_arguments)]
unsafe fn init_vtab(
    is_create: bool,
    db: *mut sqlite3,
    p_aux: *mut c_void,
    argc: c_int,
    argv: *const *const c_char,
    pp_vtab: *mut *mut sqlite3_vtab,
    pz_err: *mut *mut c_char,
) -> c_int {
    // DIRECTONLY prevents a database schema from invoking the save/load command
    // channel through a trigger or view. Older SQLite hosts do not know this op.
    // SAFETY: extension initialization validated this host API entry.
    if unsafe { ffi::libversion_number() } >= SQLITE_VTAB_DIRECTONLY_MIN_VERSION {
        // SAFETY: called during xCreate/xConnect with SQLite's live connection.
        let rc = unsafe { ffi::vtab_config_directonly(db) };
        if rc != ffi::SQLITE_OK as c_int {
            return rc;
        }
    }
    const MODULE_PARAM_OFFSET: c_int = 3;
    if argc != 2 + MODULE_PARAM_OFFSET {
        let message = format!(
            "vectorlite expects 2 arguments (a vector space and index options), got {}. \
             The index file path argument has been removed; use INSERT INTO \
             <table>(operation, path) VALUES('save', <path>) to persist an index and \
             INSERT INTO <table>(operation, path) VALUES('load', <path>) to restore one.",
            argc.saturating_sub(MODULE_PARAM_OFFSET)
        );
        // SAFETY: SQLite supplies the writable constructor error output.
        unsafe { ffi::set_err(pz_err, &message) };
        return ffi::SQLITE_ERROR as c_int;
    }
    // SAFETY: argc was checked; SQLite supplies argc valid C string pointers.
    let (schema, table, vector_space_str, index_options_str) = unsafe {
        let parse = |index: usize| -> Result<String, VTabError> {
            cstr(*argv.add(index)).map(str::to_owned)
        };
        match (parse(1), parse(2), parse(3), parse(4)) {
            (Ok(schema), Ok(table), Ok(space), Ok(options)) => (schema, table, space, options),
            (Err(error), _, _, _)
            | (_, Err(error), _, _)
            | (_, _, Err(error), _)
            | (_, _, _, Err(error)) => {
                // SAFETY: pz_err is SQLite's writable constructor error output.
                // This match already runs inside the constructor's unsafe block.
                ffi::set_err(pz_err, &error.message);
                return error.code;
            }
        }
    };
    let definition = match TableDefinition::parse(vector_space_str, index_options_str) {
        Ok(definition) => definition,
        Err(error) => {
            // SAFETY: pz_err is SQLite's writable error output.
            unsafe { ffi::set_err(pz_err, &error.message) };
            return error.code;
        }
    };
    let is_diskann = matches!(definition.options, BackendOptions::Diskann(_));
    // SAFETY: constructor callbacks supply a live connection. DiskANN's many
    // shadow writes need ABORT handling, not a promise of pre-write constraints.
    let rc = unsafe {
        if is_diskann {
            ffi::vtab_config_constraint_support_disabled(db)
        } else {
            ffi::vtab_config_constraint_support(db)
        }
    };
    if rc != ffi::SQLITE_OK as c_int {
        return rc;
    }
    // SAFETY: the initialized host API provides its actual version.
    if is_diskann && unsafe { ffi::libversion_number() } < 3038000 {
        // SAFETY: SQLite supplies the constructor's writable error output.
        unsafe { ffi::set_err(pz_err, "DiskANN requires SQLite 3.38.0 or newer") };
        return ffi::SQLITE_ERROR as c_int;
    }
    let declare_sql = format!(
        "CREATE TABLE X({}, distance REAL hidden, operation TEXT hidden, path TEXT hidden, filter BLOB hidden)",
        definition.space.vector_name
    );
    // SAFETY: called from the constructor with its live connection handle.
    // Declare before changing the registry so a failed schema leaves it intact.
    let rc = unsafe { ffi::declare_vtab(db, &declare_sql) };
    if rc != ffi::SQLITE_OK as c_int {
        return rc;
    }
    let registry = p_aux.cast::<Registry>();
    let backend = match &definition.options {
        BackendOptions::Hnsw(_) => {
            // SAFETY: pAux outlives the tables. This HNSW factory performs no
            // SQLite calls while borrowing the connection-local registry.
            find_or_create_entry(
                unsafe { &mut *registry },
                is_create,
                (schema.clone(), table.clone()),
                definition,
            )
            .map(Backend::Hnsw)
        }
        BackendOptions::Diskann(options) => {
            // SAFETY: SQLite owns this VTab and all derived cursors, closes them
            // before closing db, and serializes connection callbacks. The erased
            // lifetime stays private in these non-Send host-borrowing handles.
            let connection: Result<Connection<'static>, IndexError> =
                unsafe { Connection::borrow(db) };
            connection
                .and_then(|connection| {
                    DiskAnnTable::open(
                        connection,
                        &schema,
                        &table,
                        definition.space,
                        options.clone(),
                        is_create,
                    )
                })
                .map(|table| Backend::Diskann(Box::new(table)))
                .map_err(Into::into)
        }
    };
    let backend = match backend {
        Ok(backend) => backend,
        Err(error) => {
            // SAFETY: pz_err is SQLite's writable constructor error output.
            unsafe { ffi::set_err(pz_err, &error.message) };
            return error.code;
        }
    };
    // Clone only owned registration metadata; no registry borrow survives SQL.
    // SAFETY: module pAux retains this Registry throughout constructor callbacks.
    let registration = unsafe { &*registry }.registration.clone();
    let lease = if let Backend::Diskann(table_handle) = &backend {
        let result = (|| {
            let state = registration
                .as_ref()
                .ok_or_else(|| IndexError::new("DiskANN registration missing"))?;
            let metadata = crate::diskann_store::jobs::metadata(table_handle)?;
            state.connect(
                &schema,
                &table,
                table_handle.space().clone(),
                table_handle.options().clone(),
                metadata.instance_id,
            )
        })();
        match result {
            Ok(lease) => Some(lease),
            Err(error) => {
                // SAFETY: constructor error output belongs to this SQLite callback.
                unsafe { ffi::set_err(pz_err, &error.message) };
                return error.code;
            }
        }
    } else {
        None
    };
    let vtab = Box::new(VTab {
        base: UnsafeCell::new(sqlite3_vtab {
            pModule: std::ptr::null(),
            nRef: 0,
            zErrMsg: std::ptr::null_mut(),
        }),
        registry,
        schema,
        table,
        db,
        backend,
        diskann_registration: if lease.is_some() { registration } else { None },
        diskann_lease: lease,
    });
    // SAFETY: SQLite supplies a writable output slot and takes ownership until
    // xDisconnect/xDestroy. VTab's first field has sqlite3_vtab's layout.
    unsafe { *pp_vtab = Box::into_raw(vtab).cast() };
    ffi::SQLITE_OK as c_int
}

unsafe extern "C" fn x_create(
    db: *mut sqlite3,
    p_aux: *mut c_void,
    argc: c_int,
    argv: *const *const c_char,
    pp_vtab: *mut *mut sqlite3_vtab,
    pz_err: *mut *mut c_char,
) -> c_int {
    // SAFETY: forwards SQLite's constructor callback contract unchanged.
    unsafe { init_vtab(true, db, p_aux, argc, argv, pp_vtab, pz_err) }
}

unsafe extern "C" fn x_connect(
    db: *mut sqlite3,
    p_aux: *mut c_void,
    argc: c_int,
    argv: *const *const c_char,
    pp_vtab: *mut *mut sqlite3_vtab,
    pz_err: *mut *mut c_char,
) -> c_int {
    // SAFETY: forwards SQLite's constructor callback contract unchanged.
    unsafe { init_vtab(false, db, p_aux, argc, argv, pp_vtab, pz_err) }
}

unsafe extern "C" fn x_disconnect(p_vtab: *mut sqlite3_vtab) -> c_int {
    // SAFETY: SQLite returns the live Box allocated by init_vtab exactly once,
    // after its cursors close; the registry retains the index for reconnect.
    drop(unsafe { Box::from_raw(p_vtab.cast::<VTab>()) });
    ffi::SQLITE_OK as c_int
}

unsafe extern "C" fn x_destroy(p_vtab: *mut sqlite3_vtab) -> c_int {
    // SAFETY: SQLite retains this live allocation if destruction fails.
    let vtab = unsafe { &*p_vtab.cast::<VTab>() };
    if let Backend::Diskann(table) = &vtab.backend {
        if let Err(error) = table.destroy() {
            return vtab.report(error.into());
        }
    }
    // SAFETY: successful destruction now transfers the allocation exactly once.
    let vtab = unsafe { Box::from_raw(p_vtab.cast::<VTab>()) };
    if matches!(vtab.backend, Backend::Hnsw(_)) {
        // SAFETY: pAux outlives the table. No SQLite call or registry borrow is
        // active; live HNSW handles retain independently owned entries.
        unsafe { &mut *vtab.registry }.erase(&vtab.key());
    }
    drop(vtab);
    ffi::SQLITE_OK as c_int
}

unsafe extern "C" fn x_rename(p_vtab: *mut sqlite3_vtab, z_new: *const c_char) -> c_int {
    // SAFETY: SQLite keeps this wrapper live through the rename callback.
    let vtab = unsafe { &*p_vtab.cast::<VTab>() };
    // SAFETY: z_new is a valid callback-scoped C string.
    let new_table = match unsafe { cstr(z_new) } {
        Ok(name) => name.to_owned(),
        Err(error) => return vtab.report(error),
    };
    if let Backend::Diskann(table) = &vtab.backend {
        let state = vtab
            .diskann_registration
            .as_ref()
            .expect("live DiskANN registration")
            .clone();
        let result = (|| {
            table.rename(&new_table)?;
            let reopened = DiskAnnTable::open(
                table.connection().clone(),
                &vtab.schema,
                &new_table,
                table.space().clone(),
                table.options().clone(),
                false,
            )?;
            let instance = crate::diskann_store::jobs::metadata(&reopened)?.instance_id;
            Ok::<_, IndexError>((reopened, instance))
        })();
        let (reopened, instance) = match result {
            Ok(v) => v,
            Err(e) => return vtab.report(e.into()),
        };
        // SAFETY: all SQL and shared table borrows finished; SQLite serializes this
        // callback. Replace only this wrapper's owned declaration/lifetime lease.
        let vtab = unsafe { &mut *p_vtab.cast::<VTab>() };
        vtab.diskann_lease.take();
        let lease = match state.connect(
            &vtab.schema,
            &new_table,
            reopened.space().clone(),
            reopened.options().clone(),
            instance,
        ) {
            Ok(lease) => lease,
            Err(e) => return vtab.report(e.into()),
        };
        vtab.diskann_lease = Some(lease);
        vtab.table = new_table;
        vtab.backend = Backend::Diskann(Box::new(reopened));
        return ffi::SQLITE_OK as c_int;
    }
    // SAFETY: only HNSW remains; its rename performs no SQLite calls, so no
    // reentrant callback can alias this exclusive registry/name mutation.
    let vtab = unsafe { &mut *p_vtab.cast::<VTab>() };
    let old_key = vtab.key();
    let new_key = (vtab.schema.clone(), new_table.clone());
    // SAFETY: the module registry remains live and no registry borrow is kept
    // in VTab (only its independently owned Rc entry).
    unsafe { &mut *vtab.registry }.rename(&old_key, new_key);
    vtab.table = new_table;
    ffi::SQLITE_OK as c_int
}

// ---- open / close / cursor stepping ----

unsafe extern "C" fn x_open(
    p_vtab: *mut sqlite3_vtab,
    pp_cursor: *mut *mut sqlite3_vtab_cursor,
) -> c_int {
    let cursor = Box::new(Cursor {
        base: sqlite3_vtab_cursor { pVtab: p_vtab },
        result: Vec::new(),
        current: 0,
        disk_projection: QueryProjection::None,
        snapshot_anchor: None,
        anchor_lease: None,
    });
    // SAFETY: SQLite supplies the output slot and retains ownership until
    // xClose. Cursor is repr(C) with sqlite3_vtab_cursor as its first field.
    unsafe { *pp_cursor = Box::into_raw(cursor).cast() };
    ffi::SQLITE_OK as c_int
}

unsafe extern "C" fn x_close(p_cur: *mut sqlite3_vtab_cursor) -> c_int {
    // SAFETY: SQLite closes the allocation from xOpen exactly once and keeps the
    // parent table live until then.
    let cursor = unsafe { &mut *p_cur.cast::<Cursor>() };
    // SAFETY: the cursor's parent table outlives every cursor of that table.
    let vtab = unsafe { &*cursor.base.pVtab.cast::<VTab>() };
    // Returning the anchor here resets the statement cursor and drops the read
    // transaction, preserving vectorlite_index_build's transaction-free guard.
    release_cursor_anchor(cursor, &vtab.backend);
    // SAFETY: SQLite closes the allocation from xOpen exactly once, and no table
    // borrow survives the release above.
    drop(unsafe { Box::from_raw(p_cur.cast::<Cursor>()) });
    ffi::SQLITE_OK as c_int
}

unsafe extern "C" fn x_eof(p_cur: *mut sqlite3_vtab_cursor) -> c_int {
    // SAFETY: this callback receives a live cursor allocated by xOpen.
    let cursor = unsafe { &*p_cur.cast::<Cursor>() };
    (cursor.current >= cursor.result.len()) as c_int
}

unsafe extern "C" fn x_next(p_cur: *mut sqlite3_vtab_cursor) -> c_int {
    // SAFETY: SQLite serializes access to this live cursor for the callback.
    let cursor = unsafe { &mut *p_cur.cast::<Cursor>() };
    if cursor.current < cursor.result.len() {
        cursor.current += 1;
    }
    ffi::SQLITE_OK as c_int
}

unsafe extern "C" fn x_rowid(p_cur: *mut sqlite3_vtab_cursor, p_rowid: *mut i64) -> c_int {
    // SAFETY: SQLite provides a live cursor and writable rowid output.
    let cursor = unsafe { &*p_cur.cast::<Cursor>() };
    if let Some(row) = cursor.result.get(cursor.current) {
        // SAFETY: p_rowid is writable for this callback.
        unsafe { *p_rowid = row.rowid as i64 };
        ffi::SQLITE_OK as c_int
    } else {
        ffi::SQLITE_ERROR as c_int
    }
}

unsafe extern "C" fn x_column(
    p_cur: *mut sqlite3_vtab_cursor,
    ctx: *mut sqlite3_context,
    n: c_int,
) -> c_int {
    // SAFETY: SQLite serializes all callbacks on a cursor, so this exclusive
    // borrow is the only live one for the whole callback. It is needed because
    // a lazy projection records its resolved row in the cursor.
    let cursor = unsafe { &mut *p_cur.cast::<Cursor>() };
    let current = cursor.current;
    let Some(row) = cursor.result.get(current) else {
        return ffi::SQLITE_ERROR as c_int;
    };
    match n {
        COL_DISTANCE => {
            // SAFETY: ctx is the callback's live result context.
            unsafe { ffi::result_double(ctx, row.distance as f64) };
        }
        COL_VECTOR => {
            // SAFETY: SQLite keeps the parent table alive until xClose.
            let vtab = unsafe { &*cursor.base.pVtab.cast::<VTab>() };
            match &vtab.backend {
                Backend::Hnsw(entry) => {
                    let _guard = match DiskannCallbackGuard::for_backend(&vtab.backend) {
                        Ok(guard) => guard,
                        Err(error) => return vtab.report(error),
                    };
                    match entry.index.get_vector(row.rowid) {
                        Some(v) => {
                            // SAFETY: SQLite copies these bytes before return.
                            unsafe { ffi::result_blob(ctx, &vector::blob_from_f32(&v)) };
                        }
                        None => {
                            // SAFETY: ctx is the callback's live result context.
                            unsafe {
                                ffi::result_error(
                                    ctx,
                                    &format!("Can't find vector with rowid {}", row.rowid),
                                )
                            };
                            return ffi::SQLITE_ERROR as c_int;
                        }
                    }
                }
                Backend::Diskann(table) => {
                    // The projection borrow is restricted to its own field, so
                    // the row slice and the snapshot anchor stay readable here.
                    match &mut cursor.disk_projection {
                        QueryProjection::Eager(vectors) => {
                            let Some(bytes) = vectors.get(current) else {
                                return vtab.report(VTabError::with_code(
                                    ffi::SQLITE_MISUSE as c_int,
                                    "DiskANN vector column was not included in its snapshot projection",
                                ));
                            };
                            // SAFETY: ctx is live and SQLite copies cursor-owned
                            // bytes from the same snapshot as the distance.
                            unsafe { ffi::result_blob(ctx, bytes) };
                        }
                        QueryProjection::Lazy(lazy) => {
                            if let Some((row, bytes)) = &lazy.cached_row {
                                if *row == current {
                                    // SAFETY: the cached bytes belong to this
                                    // cursor's snapshot and SQLite copies them.
                                    unsafe { ffi::result_blob(ctx, bytes) };
                                    return ffi::SQLITE_OK as c_int;
                                }
                            }
                            let _guard = match DiskannCallbackGuard::for_backend(&vtab.backend) {
                                Ok(guard) => guard,
                                Err(error) => return vtab.report(error),
                            };
                            if cursor.snapshot_anchor.is_none() {
                                return vtab.report(VTabError::with_code(
                                    ffi::SQLITE_MISUSE as c_int,
                                    "DiskANN vector projection requires an open snapshot anchor",
                                ));
                            }
                            match crate::diskann_query::project_lazy_row(
                                table,
                                lazy,
                                &cursor.result,
                                current,
                            ) {
                                Ok(bytes) => {
                                    // SAFETY: ctx is live and project_lazy_row
                                    // returns bytes owned by the same cursor.
                                    unsafe { ffi::result_blob(ctx, bytes) };
                                }
                                Err(error) => return vtab.report(error.into()),
                            }
                        }
                        QueryProjection::None => {
                            return vtab.report(VTabError::with_code(
                                ffi::SQLITE_MISUSE as c_int,
                                "DiskANN vector column was not included in its snapshot projection",
                            ));
                        }
                    }
                }
            }
        }
        COL_OPERATION | COL_PATH | COL_FILTER => {
            // SAFETY: ctx is the callback's live result context.
            unsafe { ffi::result_null(ctx) };
        }
        _ => {
            // SAFETY: ctx is the callback's live result context.
            unsafe { ffi::result_error(ctx, &format!("Invalid column index: {n}")) };
            return ffi::SQLITE_ERROR as c_int;
        }
    }
    ffi::SQLITE_OK as c_int
}

// ---- best index ----

unsafe extern "C" fn x_best_index(
    p_vtab: *mut sqlite3_vtab,
    info: *mut sqlite3_index_info,
) -> c_int {
    // SAFETY: SQLite supplies a live table and exclusive planning structure.
    let vtab = unsafe { &*p_vtab.cast::<VTab>() };
    // SAFETY: info is exclusively accessible in this planning callback.
    let info = unsafe { &mut *info };
    let mut argv_index = 0;
    let mut short_names = Vec::new();
    for i in 0..info.nConstraint as usize {
        // SAFETY: SQLite supplies nConstraint initialized constraint entries.
        // Copy the fields so no element reference crosses the vtab_in call.
        let (usable, column, op) = unsafe {
            let constraint = &*info.aConstraint.add(i);
            (
                constraint.usable,
                constraint.iColumn,
                constraint.op as c_int,
            )
        };
        if usable == 0 {
            continue;
        }
        let short_name = if op == FUNC_KNN && column == COL_VECTOR {
            info.estimatedCost = 100.0;
            Some("ks")
        } else if column == COL_FILTER && op == ffi::SQLITE_INDEX_CONSTRAINT_EQ as c_int {
            info.estimatedCost = 150.0;
            Some("fb")
        } else if column == -1 {
            // SAFETY: the extension API is initialized before any callback.
            if unsafe { ffi::libversion_number() } < 3038000 {
                return vtab.report(VTabError::new(
                    "SQLite version is too old: sqlite version 3.38.0 or higher is required.",
                ));
            }
            if op == ffi::SQLITE_INDEX_CONSTRAINT_EQ as c_int {
                // SAFETY: called only in xBestIndex, after checking the API's
                // minimum version, using an in-bounds constraint index.
                if unsafe { ffi::vtab_in(info, i as c_int, 1) } != 0 {
                    info.estimatedCost = 200.0;
                    Some("in")
                } else {
                    info.estimatedCost = 100.0;
                    Some("eq")
                }
            } else {
                None
            }
        } else {
            None
        };
        if let Some(short_name) = short_name {
            argv_index += 1;
            // SAFETY: aConstraintUsage has nConstraint writable entries.
            let usage = unsafe { &mut *info.aConstraintUsage.add(i) };
            usage.argvIndex = argv_index;
            usage.omit = 1;
            short_names.push(short_name);
        }
    }
    if short_names.is_empty() {
        return vtab.report(VTabError::with_code(
            ffi::SQLITE_CONSTRAINT as c_int,
            "No valid constraint found in where clause",
        ));
    }
    // SAFETY: initialized SQLite allocator; SQLite frees this plan string.
    let plan = unsafe { ffi::sqlite_strdup(&short_names.concat()) };
    if plan.is_null() {
        return vtab.report(VTabError::with_code(
            ffi::SQLITE_NOMEM as c_int,
            "Failed to allocate memory for idxStr",
        ));
    }
    info.idxStr = plan;
    info.needToFreeIdxStr = 1;
    info.idxNum = argv_index;
    if matches!(vtab.backend, Backend::Diskann(_)) && info.colUsed & 1 != 0 {
        info.idxNum |= PLAN_VECTOR_OUTPUT;
    }
    ffi::SQLITE_OK as c_int
}

// ---- filter ----

#[derive(Debug, PartialEq)]
enum Constraint {
    Knn,
    In,
    Eq,
    FilterBlob,
}

fn parse_plan(idx_num: c_int, codes: &[u8], argc: c_int) -> Result<Vec<Constraint>, VTabError> {
    if argc <= 0
        || idx_num & !PLAN_VECTOR_OUTPUT != argc
        || !codes.len().is_multiple_of(2)
        || codes.len() / 2 != argc as usize
    {
        return Err(VTabError::new(
            "invalid query constraint plan or argument count",
        ));
    }
    codes
        .as_chunks::<2>()
        .0
        .iter()
        .map(|code| match code {
            b"ks" => Ok(Constraint::Knn),
            b"in" => Ok(Constraint::In),
            b"eq" => Ok(Constraint::Eq),
            b"fb" => Ok(Constraint::FilterBlob),
            _ => Err(VTabError::new("unknown constraint short name")),
        })
        .collect()
}

fn in_step_status(code: c_int, has_value: bool) -> Result<bool, VTabError> {
    match code {
        code if code == ffi::SQLITE_DONE as c_int => Ok(false),
        code if code == ffi::SQLITE_OK as c_int && has_value => Ok(true),
        code if code == ffi::SQLITE_OK as c_int => Err(VTabError::new(
            "IN iterator returned no value without SQLITE_DONE",
        )),
        code => Err(VTabError::with_code(
            code,
            format!("Failed to iterate rowid IN constraint (SQLite error {code})"),
        )),
    }
}

/// The token is constructed only for an all-at-once IN argument inside xFilter.
/// Items copy the rowid before advancing, so SQLite's short-lived value pointer
/// cannot escape the iterator. Any terminal error is delivered as an Err item.
struct InRowids<'value, 'callback> {
    value: &'value mut Value<'callback>,
    started: bool,
    done: bool,
}

impl<'value, 'callback> InRowids<'value, 'callback> {
    /// # Safety
    /// `value` is the current xFilter argument selected by xBestIndex for
    /// all-at-once IN processing; this iterator must stay in that callback.
    unsafe fn new(value: &'value mut Value<'callback>) -> Self {
        Self {
            value,
            started: false,
            done: false,
        }
    }
}

impl Iterator for InRowids<'_, '_> {
    type Item = Result<u64, VTabError>;
    fn next(&mut self) -> Option<Self::Item> {
        if self.done {
            return None;
        }
        let mut rowid_value = std::ptr::null_mut();
        // SAFETY: construction records the all-at-once IN callback contract.
        // No returned value survives this method or the next iterator call.
        let code = unsafe {
            if self.started {
                ffi::vtab_in_next(self.value.as_ptr(), &mut rowid_value)
            } else {
                ffi::vtab_in_first(self.value.as_ptr(), &mut rowid_value)
            }
        };
        self.started = true;
        match in_step_status(code, !rowid_value.is_null()) {
            Ok(false) => {
                self.done = true;
                None
            }
            Err(error) => {
                self.done = true;
                Some(Err(error))
            }
            Ok(true) => {
                // SAFETY: SQLITE_OK provided a protected non-null value valid
                // until the next step, and only integer access occurs here.
                let value = unsafe { Value::from_raw(rowid_value) };
                if value.kind() != ffi::SQLITE_INTEGER as c_int {
                    self.done = true;
                    Some(Err(VTabError::new("rowid must be of type INTEGER")))
                } else {
                    let rowid = value.int64();
                    if rowid < 0 {
                        self.done = true;
                        Some(Err(VTabError::new("rowid must be non-negative")))
                    } else {
                        Some(Ok(rowid as u64))
                    }
                }
            }
        }
    }
}

impl RowidSet {
    /// Materializes an all-at-once `rowid IN (...)` list into the invariant
    /// order, within a fixed number of slots.
    ///
    /// SQLite materializes the list in an ephemeral index sorted by signed
    /// `i64`, so a non-negative list arrives strictly ascending: one append per
    /// rowid, no hashing and no sorting. An adjacent duplicate is skipped with
    /// one comparison. Negative SQLite rowids wrap above `i64::MAX` when cast to
    /// `u64`, so the first decrease flips `sorted` and restores the invariant
    /// with one sort/dedup pass. Transient storage is clamped to `limit` slots
    /// while sorted and to `limit * 2` slots while unsorted, and an intermediate
    /// compaction keeps a duplicate flood from ever escaping that bound.
    fn from_in_rowids<I>(rowids: I, limit: Option<usize>) -> Result<Self, VTabError>
    where
        I: IntoIterator<Item = Result<u64, VTabError>>,
    {
        let toobig = || {
            VTabError::with_code(
                ffi::SQLITE_TOOBIG as c_int,
                "rowid filter exceeds its memory budget",
            )
        };
        let nomem = || {
            VTabError::with_code(
                ffi::SQLITE_NOMEM as c_int,
                "cannot allocate DiskANN rowid filter",
            )
        };
        let mut ids: Vec<u64> = Vec::new();
        let mut prev: Option<u64> = None;
        let mut sorted = true;
        for rowid in rowids {
            let rowid = rowid?;
            if prev == Some(rowid) {
                continue;
            }
            if prev.is_some_and(|previous| previous > rowid) {
                sorted = false;
            }
            if let Some(limit) = limit {
                if sorted {
                    if ids.len() >= limit {
                        return Err(toobig());
                    }
                } else if ids.len() >= limit.saturating_mul(2).max(limit) {
                    ids.sort_unstable();
                    ids.dedup();
                    if ids.len() > limit {
                        return Err(toobig());
                    }
                    if ids.binary_search(&rowid).is_ok() {
                        prev = ids.last().copied();
                        sorted = true;
                        continue;
                    }
                    if ids.len() >= limit {
                        return Err(toobig());
                    }
                    prev = ids.last().copied();
                    sorted = prev.is_none_or(|previous| previous < rowid);
                }
                if ids.len() == ids.capacity() {
                    let max_cap = if sorted {
                        limit
                    } else {
                        limit.saturating_mul(2).max(limit)
                    };
                    let target_cap = ids.capacity().saturating_mul(2).max(16).min(max_cap);
                    debug_assert!(target_cap > ids.len());
                    ids.try_reserve_exact(target_cap - ids.len())
                        .map_err(|_| nomem())?;
                }
            } else if ids.len() == ids.capacity() {
                ids.try_reserve(1).map_err(|_| nomem())?;
            }
            ids.push(rowid);
            prev = Some(rowid);
        }
        if !sorted {
            ids.sort_unstable();
            ids.dedup();
            if limit.is_some_and(|limit| ids.len() > limit) {
                return Err(toobig());
            }
        }
        Ok(RowidSet::from_sorted_dedup(ids))
    }
}

#[derive(Default)]
struct Constraints<'a> {
    knn: Option<&'a KnnParam>,
    rowid_in: Option<RowidSet>,
    rowid_eq: Option<u64>,
}

/// # Safety
/// `plan` must describe the values supplied by SQLite to the current xFilter,
/// as selected by this module's xBestIndex. KnnParam pointers must remain live
/// until the returned constraints have been consumed within this callback.
unsafe fn materialize_constraints<'a>(
    plan: &[Constraint],
    values: &mut [Value<'a>],
    diskann_in_limit: Option<usize>,
) -> Result<Constraints<'a>, VTabError> {
    let mut constraints = Constraints::default();
    for (code, value) in plan.iter().zip(values.iter_mut()) {
        match code {
            Constraint::Knn => {
                if constraints.knn.is_some() {
                    return Err(VTabError::new("only one knn_search constraint is allowed"));
                }
                // SAFETY: this stable tag belongs to scalar::knn_param, whose
                // destructor keeps the pointed-to KnnParam alive in this value.
                let pointer =
                    unsafe { value.pointer(KNN_PARAM_TYPE.as_ptr().cast()) }.cast::<KnnParam>();
                if pointer.is_null() {
                    return Err(VTabError::new("Failed to materialize constraint: knn_param() should be used for the 2nd param of knn_search()"));
                }
                // SAFETY: the producer/tag pair guarantees type and alignment;
                // the borrowed object is consumed before xFilter returns.
                constraints.knn = Some(unsafe { &*pointer });
            }
            Constraint::In | Constraint::Eq | Constraint::FilterBlob => {
                if constraints.rowid_in.is_some() || constraints.rowid_eq.is_some() {
                    return Err(VTabError::new("only one rowid constraint is allowed"));
                }
                if *code == Constraint::In {
                    // SAFETY: this checked plan code corresponds to xBestIndex's
                    // successful all-at-once IN selection for this argument.
                    // SAFETY: the selected IN value remains scoped to this
                    // callback. DiskANN limits even the caller's filter set.
                    let rowids = unsafe { InRowids::new(value) };
                    constraints.rowid_in =
                        Some(RowidSet::from_in_rowids(rowids, diskann_in_limit)?);
                } else if *code == Constraint::FilterBlob {
                    constraints.rowid_in = Some(rowid_set_from_blob(value, diskann_in_limit)?);
                } else {
                    if value.kind() != ffi::SQLITE_INTEGER as c_int {
                        return Err(VTabError::new("rowid must be of type INTEGER"));
                    }
                    let rowid = value.int64();
                    if rowid < 0 {
                        return Err(VTabError::new("rowid must be non-negative"));
                    }
                    constraints.rowid_eq = Some(rowid as u64);
                }
            }
        }
    }
    Ok(constraints)
}

fn require_hnsw_autocommit(vtab: &VTab) -> Result<(), VTabError> {
    // SAFETY: VTab stores the constructor's live connection; SQLite serializes
    // callbacks on that connection for the duration of xUpdate.
    match unsafe { ffi::get_autocommit(vtab.db) } {
        Some(flag) if flag != 0 => Ok(()),
        Some(_) => Err(VTabError::new(
            "HNSW INSERT/UPDATE/DELETE/save/load require autocommit; transactional HNSW DML is not supported",
        )),
        None => Err(VTabError::new(
            "SQLite get_autocommit is required to enforce HNSW autocommit DML",
        )),
    }
}

fn rowid_set_from_blob(value: &mut Value<'_>, limit: Option<usize>) -> Result<RowidSet, VTabError> {
    if value.kind() != ffi::SQLITE_BLOB as c_int {
        return Err(VTabError::new("filter must be of type BLOB"));
    }
    let bytes = value.blob().map_err(VTabError::new)?;
    if !bytes.len().is_multiple_of(8) {
        return Err(VTabError::new(
            "filter blob length must be a multiple of 8 little-endian rowid bytes",
        ));
    }
    let count = bytes.len() / 8;
    if limit.is_some_and(|limit| count > limit) {
        return Err(VTabError::with_code(
            ffi::SQLITE_TOOBIG as c_int,
            "rowid filter exceeds its memory budget",
        ));
    }
    let mut ids = Vec::new();
    ids.try_reserve_exact(count).map_err(|_| {
        VTabError::with_code(ffi::SQLITE_NOMEM as c_int, "cannot allocate rowid filter")
    })?;
    for chunk in bytes.as_chunks::<8>().0 {
        let rowid = i64::from_le_bytes(*chunk);
        if rowid < 0 {
            return Err(VTabError::new("rowid must be non-negative"));
        }
        ids.push(rowid as u64);
    }
    Ok(RowidSet::from_unsorted_vec(ids))
}

fn query_rows(
    entry: &IndexEntry,
    constraints: Constraints<'_>,
) -> Result<Vec<SearchResult>, VTabError> {
    if let Some(knn) = constraints.knn {
        if knn.diskann_search_list_size.is_some() {
            return Err(VTabError::new(
                "search_list_size is a DiskANN option; HNSW uses integer ef",
            ));
        }
        if knn.query_vector.len() != entry.space.dim {
            return Err(VTabError::new(format!(
                "query vector's dimension({}) doesn't match {}'s dimension: {}",
                knn.query_vector.len(),
                entry.space.vector_name,
                entry.space.dim
            )));
        }
        let filter = if let Some(ref ids) = constraints.rowid_in {
            SearchFilter::In(ids)
        } else if let Some(eq) = constraints.rowid_eq {
            SearchFilter::Equals(eq)
        } else {
            SearchFilter::None
        };
        let k =
            usize::try_from(knn.k).map_err(|_| VTabError::new("k exceeds the supported range"))?;
        let ef = knn
            .ef
            .map(usize::try_from)
            .transpose()
            .map_err(|_| VTabError::new("ef exceeds the supported range"))?;
        entry
            .index
            .search(&knn.query_vector, k, ef, filter)
            .map_err(|error| VTabError::new(format!("Failed to execute query due to: {error}")))
    } else {
        let mut out = Vec::new();
        if let Some(ids) = constraints.rowid_in {
            for id in ids {
                if entry.index.contains(id) {
                    out.push(SearchResult::new(0.0, id));
                }
            }
        } else if let Some(eq) = constraints.rowid_eq {
            if entry.index.contains(eq) {
                out.push(SearchResult::new(0.0, eq));
            }
        }
        Ok(out)
    }
}

// One stack-scoped x_filter result that is consumed immediately, never stored
// in a collection: boxing the larger DiskANN payload would only add a per-query
// allocation without changing any lifetime.
#[allow(clippy::large_enum_variant)]
enum QueryBatch {
    Hnsw(Vec<SearchResult>),
    Diskann(QueryRows),
}

fn query_backend(
    backend: &Backend,
    constraints: Constraints<'_>,
    project_vector: bool,
) -> Result<QueryBatch, VTabError> {
    let Backend::Diskann(table) = backend else {
        let Backend::Hnsw(entry) = backend else {
            return Err(VTabError::new("unknown vector backend"));
        };
        return query_rows(entry, constraints).map(QueryBatch::Hnsw);
    };
    let filter = if let Some(ref ids) = constraints.rowid_in {
        SearchFilter::In(ids)
    } else if let Some(rowid) = constraints.rowid_eq {
        SearchFilter::Equals(rowid)
    } else {
        SearchFilter::None
    };
    let rows = if let Some(knn) = constraints.knn {
        if knn.ef.is_some() {
            return Err(VTabError::new(
                "integer ef is an HNSW option; DiskANN uses JSON search_list_size",
            ));
        }
        let k =
            usize::try_from(knn.k).map_err(|_| VTabError::new("k exceeds the supported range"))?;
        let search_l = knn
            .diskann_search_list_size
            .map(usize::try_from)
            .transpose()
            .map_err(|_| VTabError::new("search_list_size exceeds the supported range"))?;
        table.knn(&knn.query_vector, k, search_l, filter, project_vector)
    } else {
        table.select_rowids(filter, project_vector)
    }?;
    Ok(QueryBatch::Diskann(rows))
}

unsafe extern "C" fn x_filter(
    p_cur: *mut sqlite3_vtab_cursor,
    idx_num: c_int,
    idx_str: *const c_char,
    argc: c_int,
    argv: *mut *mut sqlite3_value,
) -> c_int {
    // SAFETY: SQLite provides exclusive access to the live cursor.
    let cursor = unsafe { &mut *p_cur.cast::<Cursor>() };
    // SAFETY: SQLite keeps the cursor's parent table alive during the callback.
    let vtab = unsafe { &*cursor.base.pVtab.cast::<VTab>() };
    // A reentrant callback fails closed before this filter touches any cursor or
    // retained-pool state, so the guard is taken first.
    let _operation = match DiskannCallbackGuard::for_backend(&vtab.backend) {
        Ok(guard) => guard,
        Err(error) => return vtab.report(error),
    };
    // SQLite can reuse a cursor for a new plan without closing it, so the old
    // snapshot anchor is returned before the state below is cleared. Its reset
    // also ends the previous read transaction before the new query opens one.
    release_cursor_anchor(cursor, &vtab.backend);
    if matches!(vtab.backend, Backend::Diskann(_)) {
        // Release old capacity before admitting a new operation's workspace.
        cursor.result = Vec::new();
    } else {
        cursor.result.clear();
    }
    cursor.disk_projection = QueryProjection::None;
    cursor.snapshot_anchor = None;
    cursor.anchor_lease = None;
    cursor.current = 0;
    let codes = if idx_str.is_null() {
        &[][..]
    } else {
        // SAFETY: SQLite supplies the NUL-terminated plan created by xBestIndex.
        unsafe { CStr::from_ptr(idx_str) }.to_bytes()
    };
    let plan = match parse_plan(idx_num, codes, argc) {
        Ok(plan) => plan,
        Err(error) => return vtab.report(error),
    };
    // SAFETY: positive argc was checked against the plan. SQLite supplies this
    // many protected values, used exclusively within the current callback.
    let values = unsafe { ffi::arguments(argc, argv) };
    // SAFETY: plan and values come from xBestIndex and this xFilter invocation;
    // both IN iteration and the KnnParam borrow end before this callback exits.
    let in_limit = match &vtab.backend {
        Backend::Diskann(table) => {
            // The query claims this callback's budget, including the rowid-IN
            // set materialised just below. Drop the retained writer set first so
            // it cannot be counted twice.
            table.release_writer();
            Some(table.options().cache_bytes / 256)
        }
        Backend::Hnsw(_) => Some(HNSW_IN_LIMIT),
    };
    // SAFETY: the validated xBestIndex plan describes these protected xFilter
    // values; IN iteration and KnnParam borrows remain within this callback.
    let result =
        unsafe { materialize_constraints(&plan, values, in_limit) }.and_then(|constraints| {
            query_backend(
                &vtab.backend,
                constraints,
                idx_num & PLAN_VECTOR_OUTPUT != 0,
            )
        });
    match result {
        Ok(QueryBatch::Hnsw(rows)) => {
            cursor.result = rows;
            ffi::SQLITE_OK as c_int
        }
        Ok(QueryBatch::Diskann(rows)) => {
            cursor.result = rows.results;
            cursor.disk_projection = rows.projection;
            cursor.snapshot_anchor = Some(rows.anchor);
            cursor.anchor_lease = rows.anchor_lease;
            ffi::SQLITE_OK as c_int
        }
        Err(error) => vtab.report(error),
    }
}

// ---- find function ----

unsafe extern "C" fn x_find_function(
    _p_vtab: *mut sqlite3_vtab,
    _n_arg: c_int,
    z_name: *const c_char,
    px_func: *mut Option<
        unsafe extern "C" fn(*mut sqlite3_context, c_int, *mut *mut sqlite3_value),
    >,
    pp_arg: *mut *mut c_void,
) -> c_int {
    // SAFETY: SQLite supplies a valid NUL-terminated function name.
    if unsafe { cstr(z_name) }.ok() == Some("knn_search") {
        // SAFETY: both output pointers are writable for this callback.
        unsafe {
            *px_func = Some(scalar::knn_search);
            *pp_arg = std::ptr::null_mut();
        }
        FUNC_KNN
    } else {
        0
    }
}

// ---- update (insert / delete / update / persistence) ----

fn execute_persistence(entry: &IndexEntry, values: &mut [Value<'_>]) -> Result<i64, VTabError> {
    let operation = values[(2 + COL_OPERATION) as usize].text()?.to_owned();
    let path_value = &mut values[(2 + COL_PATH) as usize];
    if path_value.kind() != ffi::SQLITE_TEXT as c_int {
        return Err(VTabError::new(format!(
            "path must be provided as TEXT for '{operation}' operation"
        )));
    }
    let path = path_value.text()?;
    match operation.as_str() {
        "save" => entry.index.save(path),
        "load" => entry.index.load(path),
        "load_legacy" => entry.index.load_legacy(path),
        _ => {
            return Err(VTabError::new(format!(
                "unknown operation '{operation}'; expected 'save', 'load' or 'load_legacy'"
            )))
        }
    }
    .map_err(|error| VTabError::new(format!("{operation} failed: {error}")))?;
    Ok(0)
}

/// The options are a strict JSON object, not a path or source-table name.
/// A streaming map visitor rejects duplicate keys before JSON can erase them.
const DEFAULT_INSERT_BATCH: usize = 8;
struct BatchOptions(usize);

impl<'de> serde::Deserialize<'de> for BatchOptions {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        struct Visitor;
        impl<'de> serde::de::Visitor<'de> for Visitor {
            type Value = BatchOptions;
            fn expecting(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                formatter.write_str("an object containing only batch_size (integer 1..=32)")
            }
            fn visit_map<M: serde::de::MapAccess<'de>>(
                self,
                mut map: M,
            ) -> Result<Self::Value, M::Error> {
                let mut batch_size = None;
                while let Some(key) = map.next_key::<String>()? {
                    if key != "batch_size" {
                        return Err(serde::de::Error::custom("unknown insert_batch option"));
                    }
                    if batch_size.is_some() {
                        return Err(serde::de::Error::custom("duplicate batch_size option"));
                    }
                    let value = map.next_value::<usize>()?;
                    if !(1..=32).contains(&value) {
                        return Err(serde::de::Error::custom(
                            "batch_size must be an integer 1..=32",
                        ));
                    }
                    batch_size = Some(value);
                }
                Ok(BatchOptions(batch_size.unwrap_or(DEFAULT_INSERT_BATCH)))
            }
        }
        deserializer.deserialize_map(Visitor)
    }
}

fn parse_batch_options(text: &str) -> Result<usize, VTabError> {
    // The only legal option is tiny; bound allocations even for hostile keys.
    if text.len() > 1024 {
        return Err(VTabError::new("insert_batch options exceed 1024 bytes"));
    }
    serde_json::from_str::<BatchOptions>(text)
        .map(|options| options.0)
        .map_err(|error| VTabError::new(format!("invalid insert_batch options: {error}")))
}

fn execute_insert_batch(table: &DiskAnnTable, values: &mut [Value<'_>]) -> Result<i64, VTabError> {
    if values[1].kind() != ffi::SQLITE_NULL as c_int
        || values[(2 + COL_DISTANCE) as usize].kind() != ffi::SQLITE_NULL as c_int
    {
        return Err(VTabError::new(
            "insert_batch accepts only operation, embedding and optional path",
        ));
    }
    let path = &mut values[(2 + COL_PATH) as usize];
    let batch_size = match path.kind() {
        kind if kind == ffi::SQLITE_NULL as c_int => DEFAULT_INSERT_BATCH,
        kind if kind == ffi::SQLITE_TEXT as c_int => parse_batch_options(path.text()?)?,
        _ => {
            return Err(VTabError::new(
                "insert_batch path must be NULL or a TEXT JSON object",
            ))
        }
    };
    let batch = BatchView::from_value(&values[(2 + COL_VECTOR) as usize], table.space().dim)?;
    table.insert_batch(&batch, batch_size)?;
    Ok(0)
}

/// Applies one row's vector.
///
/// A DiskANN insert carries the proof of the frontend's live-id probe, which is
/// the single pre-write probe for that row (T2); an update re-checks the row
/// exactly as before. HNSW uses the same add for both, as it always has.
fn insert_or_update_vector(
    backend: &Backend,
    value: &mut Value<'_>,
    rowid: u64,
    probe: Option<LiveIdProbe>,
) -> Result<(), VTabError> {
    if value.kind() != ffi::SQLITE_BLOB as c_int {
        return Err(VTabError::new("vector must be of type Blob"));
    }
    let vec = vector::view_from_blob(value.blob()?)
        .map_err(|error| VTabError::new(format!("Failed to perform insertion due to: {error}")))?;
    if vec.len() != backend.space().dim {
        return Err(VTabError::new(format!(
            "Dimension mismatch: vector's dimension {}, table's dimension {}",
            vec.len(),
            backend.space().dim
        )));
    }
    match backend {
        Backend::Hnsw(entry) => entry.index.add(&vec, rowid).map_err(|error| {
            VTabError::new(format!("Failed to insert row {rowid} due to: {error}"))
        }),
        Backend::Diskann(table) => match probe {
            Some(probe) => table.insert(rowid, &vec, probe).map_err(Into::into),
            None => table.update(rowid, rowid, &vec).map_err(Into::into),
        },
    }
}

fn update(
    backend: &Backend,
    values: &mut [Value<'_>],
    insert_rowid: Option<i64>,
) -> Result<i64, VTabError> {
    if values.len() != 1 && values.len() != UPDATE_ARGC as usize {
        return Err(VTabError::new("invalid update argument count"));
    }
    let argv0_type = values[0].kind();
    let null = ffi::SQLITE_NULL as c_int;
    let integer = ffi::SQLITE_INTEGER as c_int;
    if values.len() > 1 && argv0_type == null {
        if values[(2 + COL_OPERATION) as usize].kind() == ffi::SQLITE_TEXT as c_int {
            return match backend {
                Backend::Hnsw(entry) => execute_persistence(entry, values),
                Backend::Diskann(table) => {
                    // Read the operation before inspecting the embedding kind:
                    // sqlite3_bind_pointer values deliberately have SQL NULL type.
                    match values[(2 + COL_OPERATION) as usize].text()? {
                        "insert_batch" => execute_insert_batch(table, values),
                        "consolidate" => Err(VTabError::new("consolidate must use the prepared index_prepare protocol")),
                        "save" | "load" | "load_legacy" => Err(VTabError::new(
                            "DiskANN data persists inside SQLite; use SQLite backup instead of save/load",
                        )),
                        _ => Err(VTabError::new(
                            "DiskANN data persists inside SQLite; use SQLite backup instead of save/load. Supported operations: consolidate, insert_batch",
                        )),
                    }
                }
            };
        }
        if values[1].kind() == null {
            return Err(VTabError::new("rowid must be specified during insertion"));
        }
        let raw_rowid = insert_rowid.ok_or_else(|| VTabError::new("missing insertion rowid"))?;
        if raw_rowid < 0 {
            return Err(VTabError::new(format!("rowid {raw_rowid} out of range")));
        }
        let rowid = raw_rowid as u64;
        if backend.contains(rowid)? {
            return Err(VTabError::with_code(
                ffi::SQLITE_CONSTRAINT as c_int,
                format!("row {rowid} already exists"),
            ));
        }
        // The probe above is this row's single pre-write live-id check.
        insert_or_update_vector(
            backend,
            &mut values[2],
            rowid,
            Some(LiveIdProbe::after_frontend_probe()),
        )?;
        Ok(raw_rowid)
    } else if values.len() == 1 && argv0_type != null {
        let raw_rowid = values[0].int64();
        if raw_rowid < 0 {
            return Err(VTabError::new(format!("rowid {raw_rowid} out of range")));
        }
        backend.mark_delete(raw_rowid as u64)?;
        Ok(raw_rowid)
    } else if values.len() > 1 && argv0_type != null {
        if argv0_type != integer {
            return Err(VTabError::new("rowid must be of type INTEGER"));
        }
        if values[1].kind() != integer {
            return Err(VTabError::new("target rowid must be of type INTEGER"));
        }
        let source_rowid = values[0].int64();
        if source_rowid != values[1].int64() {
            return Err(VTabError::new("rowid cannot be changed"));
        }
        if source_rowid < 0 {
            return Err(VTabError::new(format!("rowid {source_rowid} out of range")));
        }
        let rowid = source_rowid as u64;
        if !backend.contains(rowid)? {
            return Err(VTabError::new(format!("rowid {source_rowid} not found")));
        }
        insert_or_update_vector(backend, &mut values[2], rowid, None)?;
        Ok(source_rowid)
    } else {
        Err(VTabError::new("Operation not supported for now"))
    }
}

unsafe extern "C" fn x_update(
    p_vtab: *mut sqlite3_vtab,
    argc: c_int,
    argv: *mut *mut sqlite3_value,
    p_rowid: *mut i64,
) -> c_int {
    // SAFETY: SQLite provides this module's live table for the callback.
    let vtab = unsafe { &*p_vtab.cast::<VTab>() };
    let _operation = match DiskannCallbackGuard::for_backend(&vtab.backend) {
        Ok(guard) => guard,
        Err(error) => return vtab.report(error),
    };
    if argc != 1 && argc != UPDATE_ARGC {
        return vtab.report(VTabError::new("invalid update argument count"));
    }
    // SAFETY: SQLite supplies the checked number of protected callback values.
    let values = unsafe { ffi::arguments(argc, argv) };
    let insert_rowid = if argc == UPDATE_ARGC
        && values[0].kind() == ffi::SQLITE_NULL as c_int
        && values[(2 + COL_OPERATION) as usize].kind() != ffi::SQLITE_TEXT as c_int
    {
        // SAFETY: preserve SQLite's existing insertion-rowid coercion before
        // borrowing any argument views, including potentially aliased values.
        Some(unsafe { ffi::value_int64(values[1].as_ptr()) })
    } else {
        None
    };
    let result = match &vtab.backend {
        Backend::Hnsw(_) => {
            require_hnsw_autocommit(vtab).and_then(|()| update(&vtab.backend, values, insert_rowid))
        }
        Backend::Diskann(table) => {
            // A control row drives maintenance, which claims the same budget the
            // retained writer set occupies. Suppress retention for the whole
            // callback - candidate copying, the carrier's own pre-guard arm and
            // the action - then restore it, so the next row can retain again.
            let control_action = argc == UPDATE_ARGC
                && values[0].kind() == ffi::SQLITE_NULL as c_int
                && values[(2 + COL_OPERATION) as usize].kind() == ffi::SQLITE_TEXT as c_int
                && values[(2 + COL_OPERATION) as usize]
                    .text()
                    .is_ok_and(crate::diskann_control::is_maintenance_operation);
            let _suppression = control_action.then(|| table.suppress_writer_retention());
            // Parameter parsing, owned token resolution, fresh SQL cursor reads and
            // bounded candidate copying happen BEFORE the journal carrier dispatch.
            let prepared = (|| -> Result<_, VTabError> {
                if argc != UPDATE_ARGC
                    || values[0].kind() != ffi::SQLITE_NULL as c_int
                    || values[(2 + COL_OPERATION) as usize].kind() == ffi::SQLITE_NULL as c_int
                {
                    return Ok(None);
                }
                let operation = values[(2 + COL_OPERATION) as usize].text()?.to_owned();
                if operation == "insert_batch" {
                    return Ok(None);
                }
                if matches!(operation.as_str(), "save" | "load" | "load_legacy") {
                    return Err(VTabError::new(
                        "DiskANN data persists inside SQLite; use SQLite backup instead of save/load",
                    ));
                }
                if values[1].kind() != ffi::SQLITE_NULL as c_int
                    || values[(2 + COL_VECTOR) as usize].kind() != ffi::SQLITE_NULL as c_int
                    || values[(2 + COL_DISTANCE) as usize].kind() != ffi::SQLITE_NULL as c_int
                {
                    return Err(VTabError::new(
                        "DiskANN controls accept only operation and path",
                    ));
                }
                let path = &mut values[(2 + COL_PATH) as usize];
                let path = if operation == "consolidate" && path.kind() == ffi::SQLITE_NULL as c_int
                {
                    "{}"
                } else {
                    if path.kind() != ffi::SQLITE_TEXT as c_int {
                        return Err(VTabError::new("control path must be TEXT JSON"));
                    }
                    // SAFETY: the protected TEXT is not coerced; reject length before the view.
                    if unsafe { ffi::value_bytes(path.as_ptr()) } > 4096 {
                        return Err(VTabError::with_code(
                            ffi::SQLITE_TOOBIG as c_int,
                            "control JSON byte bound",
                        ));
                    }
                    path.text()?
                };
                let state = vtab
                    .diskann_registration
                    .as_ref()
                    .ok_or_else(|| VTabError::new("DiskANN registration missing"))?;
                crate::diskann_control::prepare_action(
                    table,
                    state,
                    &vtab.schema,
                    &vtab.table,
                    &operation,
                    path,
                )
                .map(Some)
                .map_err(Into::into)
            })();
            match prepared {
                Err(error) => Err(error),
                Ok(Some(action)) => {
                    let state = vtab
                        .diskann_registration
                        .as_ref()
                        .expect("validated registration");
                    table
                        .atomic_write(|| {
                            crate::diskann_control::execute_action(table, state, &action)
                        })
                        .and_then(|effect| {
                            crate::diskann_control::after_action(state, &action, effect)
                        })
                        .map(|()| 0)
                        .map_err(Into::into)
                }
                Ok(None) => table
                    .atomic_write(|| {
                        update(&vtab.backend, values, insert_rowid)
                            .map_err(|error| IndexError::with_code(error.code, error.message))
                    })
                    .map_err(Into::into),
            }
        }
    };
    match result {
        Ok(rowid) => {
            // SQLite only requires p_rowid for inserts; do not assume it is
            // writable for DELETE callbacks (argc == 1).
            if argc > 1 && !p_rowid.is_null() {
                // SAFETY: SQLite supplies a writable rowid output for inserts.
                unsafe { *p_rowid = rowid };
            }
            ffi::SQLITE_OK as c_int
        }
        Err(error) => vtab.report(error),
    }
}

// ---- transaction / shadow-table callbacks ----

// DiskANN writes through inside its ordinary, multirow journal-carrier UPDATE.
// SQLite owns semantic undo, including statement savepoints: a single VUpdate
// callback alone is not a sufficient journal boundary for several shadow writes.
// No graph/workspace is buffered between callbacks, and xCommit must never do
// fallible I/O. HNSW mutations require autocommit and are rejected inside a
// transaction; these hooks stay no-ops because HNSW has no undo log.
unsafe extern "C" fn x_transaction(_p_vtab: *mut sqlite3_vtab) -> c_int {
    ffi::SQLITE_OK as c_int
}

unsafe extern "C" fn x_savepoint(_p_vtab: *mut sqlite3_vtab, _savepoint: c_int) -> c_int {
    // Includes SQLite's statement rollback-to(-1) and late enrollment. Every
    // DiskANN operation discarded its transient workspace before this callback.
    ffi::SQLITE_OK as c_int
}

unsafe extern "C" fn x_shadow_name(suffix: *const c_char) -> c_int {
    if suffix.is_null() {
        return 0;
    }
    // SAFETY: SQLite supplies the NUL-terminated suffix synchronously.
    let Ok(suffix) = (unsafe { cstr(suffix) }) else {
        return 0;
    };
    i32::from(matches!(
        suffix,
        "diskann_meta"
            | "diskann_entries"
            | "diskann_current"
            | "diskann_generations"
            | "diskann_graph_nodes"
            | "diskann_generation_codes"
            | "diskann_generation_retired"
            | "diskann_jobs"
            | "diskann_snapshot_map"
            | "diskann_txn"
    ))
}

// ---- module definition ----

struct ModuleWrap(sqlite3_module);
// SAFETY: this static module contains immutable function pointers and null
// optional hooks. SQLite only reads it; per-connection state is stored in pAux.
unsafe impl Sync for ModuleWrap {}

static MODULE: ModuleWrap = ModuleWrap(sqlite3_module {
    iVersion: 3,
    xCreate: Some(x_create),
    xConnect: Some(x_connect),
    xBestIndex: Some(x_best_index),
    xDisconnect: Some(x_disconnect),
    xDestroy: Some(x_destroy),
    xOpen: Some(x_open),
    xClose: Some(x_close),
    xFilter: Some(x_filter),
    xNext: Some(x_next),
    xEof: Some(x_eof),
    xColumn: Some(x_column),
    xRowid: Some(x_rowid),
    xUpdate: Some(x_update),
    xBegin: Some(x_transaction),
    xSync: Some(x_transaction),
    xCommit: Some(x_transaction),
    xRollback: Some(x_transaction),
    xFindFunction: Some(x_find_function),
    xRename: Some(x_rename),
    xSavepoint: Some(x_savepoint),
    xRelease: Some(x_savepoint),
    xRollbackTo: Some(x_savepoint),
    xShadowName: Some(x_shadow_name),
    xIntegrity: None,
});

pub fn module_ptr() -> *const sqlite3_module {
    &MODULE.0
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn batch_options_are_strict_bounded_json_objects() {
        assert_eq!(parse_batch_options("{}").unwrap(), 8);
        assert_eq!(parse_batch_options(r#"{"batch_size":1}"#).unwrap(), 1);
        assert_eq!(parse_batch_options(r#"{"batch_size":32}"#).unwrap(), 32);
        for text in [
            "null",
            "[]",
            "1",
            "true",
            r#""options""#,
            r#"{"batch_size":0}"#,
            r#"{"batch_size":33}"#,
            r#"{"batch_size":-1}"#,
            r#"{"batch_size":1.0}"#,
            r#"{"batch_size":1e0}"#,
            r#"{"batch_size":true}"#,
            r#"{"batch_size":"2"}"#,
            r#"{"batch_size":null}"#,
            r#"{"batch_size":1,"batch_size":2}"#,
            r#"{"batch_size":1,"batch_\u0073ize":2}"#,
            r#"{"unknown":1}"#,
            r#"{"batch_size":1,"extra":2}"#,
            r#"{"batch_size":1} {}"#,
        ] {
            assert!(parse_batch_options(text).is_err(), "accepted {text}");
        }
        assert!(parse_batch_options(&" ".repeat(1025)).is_err());
    }

    #[test]
    fn plan_requires_matching_counts_and_known_codes() {
        assert_eq!(
            parse_plan(2, b"ksin", 2).unwrap(),
            vec![Constraint::Knn, Constraint::In]
        );
        assert_eq!(parse_plan(1, b"eq", 1).unwrap(), vec![Constraint::Eq]);
        assert_eq!(
            parse_plan(1, b"fb", 1).unwrap(),
            vec![Constraint::FilterBlob]
        );
        for (number, codes, count) in [
            (0, &b""[..], 0),
            (1, &b"ks"[..], 0),
            (1, &b"ksin"[..], 1),
            (2, &b"ks"[..], 2),
            (1, &b"k"[..], 1),
            (1, &b"xx"[..], 1),
            (-1, &b"eq"[..], -1),
        ] {
            assert!(parse_plan(number, codes, count).is_err());
        }
    }

    fn in_rowids(values: &[i64]) -> Vec<Result<u64, VTabError>> {
        values.iter().map(|value| Ok(*value as u64)).collect()
    }

    fn collected(set: &RowidSet) -> Vec<u64> {
        set.iter().copied().collect()
    }

    #[test]
    fn rowid_set_streams_sorted_in_lists_without_rehashing() {
        // An empty list is the empty set at every limit, including zero.
        let empty = RowidSet::from_in_rowids(Vec::new(), Some(4)).unwrap();
        assert!(empty.is_empty());
        assert_eq!(empty.as_slice(), &[] as &[u64]);
        assert_eq!(empty.memory_bytes(), Some(0));
        assert!(RowidSet::from_in_rowids(Vec::new(), Some(0))
            .unwrap()
            .is_empty());
        assert!(RowidSet::from_in_rowids(Vec::new(), None)
            .unwrap()
            .is_empty());

        // Sorted ascending: one bounded append per rowid, capacity clamped.
        let set = RowidSet::from_in_rowids(in_rowids(&[0, 1, 2, 3, 7, 9]), Some(6)).unwrap();
        assert_eq!(collected(&set), vec![0, 1, 2, 3, 7, 9]);
        assert_eq!(set.len(), 6);
        assert!(set.capacity() <= 6);
        assert_eq!(set.memory_bytes(), Some(set.capacity() * 8));
        assert!(set.contains(&0));
        assert!(set.contains(&9));
        assert!(!set.contains(&4));
        assert!(!set.contains(&10));

        // Adjacent duplicates collapse in O(1), preserving the invariant.
        let duplicate = RowidSet::from_in_rowids(in_rowids(&[1, 1, 2, 2, 2, 5]), Some(3)).unwrap();
        assert_eq!(collected(&duplicate), vec![1, 2, 5]);

        // `limit == 0` accepts only the empty list; a sorted list is exact.
        assert!(RowidSet::from_in_rowids(in_rowids(&[1]), Some(0)).is_err());
        let error = RowidSet::from_in_rowids(in_rowids(&[1, 2, 3, 4]), Some(3)).unwrap_err();
        assert_eq!(error.code, ffi::SQLITE_TOOBIG as c_int);
    }

    #[test]
    fn rowid_set_compacts_unsorted_duplicate_streams_without_false_rejection() {
        // The v5 panel's exact equivalence case: `limit = 2`, [2, 1, 2, 1, 2]
        // must stay accepted with the same two ids a HashSet would keep.
        let set = RowidSet::from_in_rowids(in_rowids(&[2, 1, 2, 1, 2]), Some(2)).unwrap();
        assert_eq!(collected(&set), vec![1, 2]);
        assert!(set.capacity() <= 4);

        // A duplicate arrives after the sorted prefix already reached `limit`,
        // so the first decrease opens the unsorted window instead of rejecting.
        let prefix = RowidSet::from_in_rowids(in_rowids(&[1, 2, 3, 2, 1, 2]), Some(3)).unwrap();
        assert_eq!(collected(&prefix), vec![1, 2, 3]);
        assert!(prefix.capacity() <= 6);

        // A duplicate flood compacts in place every `limit * 2` rows and never
        // exceeds the transient bound, so a legitimate list is never TOOBIG.
        let mut flood = Vec::new();
        for _ in 0..1_000 {
            flood.push(1i64);
            flood.push(2i64);
        }
        let flooded = RowidSet::from_in_rowids(in_rowids(&flood), Some(2)).unwrap();
        assert_eq!(collected(&flooded), vec![1, 2]);
        assert!(flooded.capacity() <= 4);

        // A decline is still exact: `limit * 2` distinct unsorted ids is TOOBIG.
        let error = RowidSet::from_in_rowids(in_rowids(&[2, 1, 4, 3, 6]), Some(2)).unwrap_err();
        assert_eq!(error.code, ffi::SQLITE_TOOBIG as c_int);
    }

    #[test]
    fn rowid_set_orders_negative_rowids_after_the_wraparound() {
        // `value.int64() as u64` wraps negatives above `i64::MAX`, so the
        // transition to a non-negative rowid is the first decrease.
        let set = RowidSet::from_in_rowids(in_rowids(&[-5, -1, 0, 1]), Some(8)).unwrap();
        let wrapped: Vec<u64> = vec![0, 1, (-5i64) as u64, (-1i64) as u64];
        assert_eq!(set.as_slice(), wrapped.as_slice());
        assert_eq!(collected(&set), wrapped);
        assert!(set.contains(&((-5i64) as u64)));
        assert!(set.contains(&((-1i64) as u64)));
        assert!(set.contains(&0));
        assert!(set.contains(&1));
        let sorted = RowidSet::from_in_rowids(in_rowids(&[-5, -1, 0, 1]), Some(4)).unwrap();
        assert!(sorted.capacity() <= 8);
    }

    #[test]
    fn rowid_set_pins_the_250k_slot_memory_footprint() {
        const IDS: u64 = 250_000;
        let rowids: Vec<Result<u64, VTabError>> = (0..IDS).map(Ok).collect();
        let set = RowidSet::from_in_rowids(rowids, Some(IDS as usize)).unwrap();
        assert_eq!(set.len(), IDS as usize);
        assert!(set.capacity() <= IDS as usize);
        let bytes = set.memory_bytes().expect("eight bytes per slot");
        assert!(bytes <= 2_100_000, "{bytes} bytes exceeds 2.1 MB");
        assert_eq!(bytes, set.capacity() * 8);
        assert!(set.contains(&(IDS - 1)));
        assert!(!set.contains(&IDS));
    }

    #[test]
    fn rowid_set_iteration_is_deterministic_and_ascending() {
        // `select_rowids()` and the exact `IN` scan both iterate the set, so a
        // SQLite list order or a process hash seed can no longer change the
        // order in which rowids are probed.
        let first = RowidSet::from_unsorted_vec(vec![9, 1, 5, 1, 7]);
        let second = RowidSet::from_unsorted_vec(vec![7, 5, 9, 1]);
        assert_eq!(first.as_slice(), &[1, 5, 7, 9]);
        assert_eq!(first.as_slice(), second.as_slice());
        assert_eq!(collected(&first), vec![1, 5, 7, 9]);
        assert_eq!(
            (&first).into_iter().copied().collect::<Vec<_>>(),
            vec![1, 5, 7, 9]
        );
        assert_eq!(
            first.clone().into_iter().collect::<Vec<_>>(),
            vec![1, 5, 7, 9]
        );
        assert_eq!(RowidSet::from_iter([4u64, 2, 4, 8]).as_slice(), &[2, 4, 8]);
    }

    #[test]
    fn in_iteration_distinguishes_completion_from_errors() {
        assert!(in_step_status(ffi::SQLITE_OK as c_int, true).unwrap());
        assert!(!in_step_status(ffi::SQLITE_DONE as c_int, false).unwrap());
        assert!(in_step_status(ffi::SQLITE_OK as c_int, false).is_err());
        for code in [ffi::SQLITE_NOMEM, ffi::SQLITE_ERROR, ffi::SQLITE_INTERRUPT] {
            let error = in_step_status(code as c_int, false).unwrap_err();
            assert_eq!(error.code, code as c_int);
        }
    }

    #[test]
    fn callback_guard_rejects_reentry() {
        let first = DiskannCallbackGuard::enter().expect("first callback");
        match DiskannCallbackGuard::enter() {
            Ok(_) => panic!("nested callback must fail closed"),
            Err(error) => assert_eq!(error.code, ffi::SQLITE_LOCKED as c_int),
        }
        drop(first);
        DiskannCallbackGuard::enter().expect("guard released");
    }
}
