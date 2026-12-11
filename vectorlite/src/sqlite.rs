//! Non-owning SQLite connection and owned statements for shadow-table storage.
//!
//! Every call uses the host's extension API. No connection is opened or closed
//! here, and no handle is Send/Sync. An anchor statement may remain at Row to
//! keep the host connection's read transaction alive for a virtual-table cursor.

use std::ffi::{CStr, CString};
use std::marker::PhantomData;
use std::os::raw::c_int;
use std::ptr::NonNull;
use std::rc::Rc;

use crate::ffi;
use crate::index_error::IndexError;

type Result<T> = std::result::Result<T, IndexError>;

#[derive(Clone)]
pub(crate) struct Connection<'db> {
    db: NonNull<ffi::sqlite3>,
    _lifetime: PhantomData<&'db ffi::sqlite3>,
    _connection_local: PhantomData<Rc<()>>,
}

impl<'db> Connection<'db> {
    /// Borrows, but never assumes ownership of, SQLite's host connection.
    ///
    /// # Safety
    /// The extension API must be initialized. `db` must be a live host connection
    /// that outlives `'db` and every derived statement. All operations must stay
    /// within SQLite's serialized callbacks for this connection. The caller must
    /// not close the connection while any borrowed handle or statement exists.
    pub(crate) unsafe fn borrow(db: *mut ffi::sqlite3) -> Result<Self> {
        let db = NonNull::new(db).ok_or_else(|| {
            IndexError::with_code(ffi::SQLITE_MISUSE as c_int, "SQLite connection is null")
        })?;
        Ok(Self {
            db,
            _lifetime: PhantomData,
            _connection_local: PhantomData,
        })
    }

    /// Prepares exactly one nonempty statement. Values must be bound separately.
    /// Only whitespace may follow the statement; SQL scripts are not accepted.
    pub(crate) fn prepare(&self, sql: &str) -> Result<Statement<'db>> {
        let length = checked_length(sql.len().checked_add(1))?;
        let sql = CString::new(sql).map_err(|_| {
            IndexError::with_code(ffi::SQLITE_MISUSE as c_int, "SQL contains a NUL byte")
        })?;
        let mut pointer = std::ptr::null_mut();
        let mut tail = std::ptr::null();
        // SAFETY: the borrowed host connection is live; the checked CString and
        // writable output slots remain valid throughout preparation.
        let status = unsafe {
            ffi::prepare_v2(
                self.db.as_ptr(),
                sql.as_ptr(),
                length,
                &mut pointer,
                &mut tail,
            )
        };
        if status != ffi::SQLITE_OK as c_int {
            let error = self.error(status, "prepare statement");
            if !pointer.is_null() {
                // SAFETY: a non-null prepare output is an owned statement. Its
                // error was copied above, before cleanup can change host errors.
                unsafe { ffi::finalize(pointer) };
            }
            return Err(error);
        }
        let pointer = NonNull::new(pointer).ok_or_else(|| {
            IndexError::with_code(ffi::SQLITE_MISUSE as c_int, "SQL contains no statement")
        })?;
        let statement = Statement {
            pointer: Some(pointer),
            connection: self.clone(),
            state: State::Ready,
        };
        let start = sql.as_ptr() as usize;
        let end = start + sql.as_bytes().len();
        let tail_address = tail as usize;
        if tail.is_null() || tail_address < start || tail_address > end {
            return Err(IndexError::with_code(
                ffi::SQLITE_MISUSE as c_int,
                "SQLite returned an invalid statement tail",
            ));
        }
        if !sql.as_bytes()[tail_address - start..]
            .iter()
            .all(u8::is_ascii_whitespace)
        {
            return Err(IndexError::with_code(
                ffi::SQLITE_MISUSE as c_int,
                "expected one SQL statement with no trailing SQL",
            ));
        }
        Ok(statement)
    }

    /// Runs one statement to completion; any result rows are discarded.
    pub(crate) fn execute(&self, sql: &str) -> Result<()> {
        let mut statement = self.prepare(sql)?;
        while statement.step()? == Step::Row {}
        statement.finish()
    }

    pub(crate) fn random_instance_id(&self) -> [u8; 16] {
        let mut identity = [0u8; 16];
        // SAFETY: the initialized host API accepts this writable 16-byte buffer
        // and fills it synchronously without retaining its address.
        unsafe { ffi::randomness(16, identity.as_mut_ptr().cast()) };
        identity
    }

    /// Exposes only an opaque identity for scoped callback matching. Accessing
    /// the host connection through this pointer still requires an unsafe API.
    pub(crate) fn raw_handle(&self) -> *mut ffi::sqlite3 {
        self.db.as_ptr()
    }

    pub(crate) fn changes(&self) -> c_int {
        // SAFETY: the constructor's contract keeps the connection live and
        // restricts calls to its serialized callback access.
        unsafe { ffi::changes(self.db.as_ptr()) }
    }

    /// The maximum transaction state across all schemas of this connection.
    ///
    /// Returns SQLite's own code (SQLITE_TXN_NONE, SQLITE_TXN_READ,
    /// SQLITE_TXN_WRITE) or a negative value when the host does not expose the
    /// 3.38 build API at all. Callers must treat anything that is neither NONE nor
    /// READ - including every negative value - as "do not trust uncommitted
    /// state", so a missing capability always fails closed.
    pub(crate) fn txn_state(&self) -> c_int {
        ffi::build_state_api()
            .map(|api| {
                // SAFETY: the constructor's contract keeps the host connection
                // live and confines calls to its serialized callback thread.
                unsafe { api.txn_state(self.db.as_ptr()) }
            })
            .unwrap_or(-1)
    }

    /// Monotonic connection-wide change counter read for the D3 mutation
    /// detector. This is a pure in-memory field read during which no host
    /// callback can fire.
    pub(crate) fn total_changes(&self) -> i64 {
        // SAFETY: the constructor's contract keeps the connection live and
        // restricts calls to its serialized callback access; the DiskANN
        // virtual table requires the SQLite 3.38 prefix that owns this routine.
        unsafe { ffi::total_changes64(self.db.as_ptr()) }
    }

    fn error(&self, status: c_int, operation: &str) -> IndexError {
        // SAFETY: both accessors use the live borrowed connection. Copy the
        // connection-owned error string before any further SQLite operation.
        let (extended, detail) = unsafe {
            let extended = ffi::extended_errcode(self.db.as_ptr());
            let message = ffi::errmsg(self.db.as_ptr());
            let detail = if message.is_null() {
                String::new()
            } else {
                CStr::from_ptr(message).to_string_lossy().into_owned()
            };
            (extended, detail)
        };
        // Some routines return an error without updating the connection's error
        // slot. Never replace it with a stale, unrelated extended error code.
        let code = if status & !0xff != 0 {
            status
        } else if extended & 0xff == status & 0xff {
            extended
        } else {
            status
        };
        let message = if extended & 0xff == status & 0xff && !detail.is_empty() {
            format!("{operation}: {detail}")
        } else {
            format!("{operation}: SQLite error {code}")
        };
        IndexError::with_code(code, message)
    }

    /// Opens one read-only incremental BLOB on this connection.
    ///
    /// Returns `Ok(None)` rather than an error whenever the fast path simply is
    /// not available: a host built with `SQLITE_OMIT_INCRBLOB` exposes no
    /// `blob_*` routines at all, and a host that denies or rejects the open
    /// (`SQLITE_AUTH`, `SQLITE_ERROR`, ...) is not a corrupt database. Every
    /// caller must treat `None` as "fall back to a bounded SQL read".
    ///
    /// `flags` is always `0`: this extension never opens a writable BLOB, so the
    /// canonical `diskann_entries` bytes are only ever read through SQL.
    pub(crate) fn open_blob_ro(
        &self,
        schema: &str,
        table: &str,
        column: &str,
        rowid: i64,
    ) -> Result<Option<BlobHandle<'db>>> {
        let Some(api) = ffi::incrblob_api() else {
            return Ok(None);
        };
        let schema = c_string(schema)?;
        let table = c_string(table)?;
        let column = c_string(column)?;
        let mut handle = std::ptr::null_mut();
        // SAFETY: the borrowed host connection is live and confined to its
        // serialized callback; all three names are NUL-terminated CStrings that
        // outlive the call and `handle` is a writable, unaliased out slot.
        let status = unsafe {
            api.open(
                self.db.as_ptr(),
                schema.as_ptr(),
                table.as_ptr(),
                column.as_ptr(),
                rowid,
                0,
                &mut handle,
            )
        };
        if status != ffi::SQLITE_OK as c_int {
            if let Some(pointer) = NonNull::new(handle) {
                // SAFETY: a failed open that still produced a handle transfers
                // that unique allocation to exactly one close here.
                unsafe { api.close(pointer.as_ptr()) };
            }
            return Ok(None);
        }
        Ok(NonNull::new(handle).map(|pointer| BlobHandle {
            pointer: Some(pointer),
            api,
            connection: self.clone(),
            invalidated: false,
        }))
    }
}

/// Conversion of one SQL identifier fragment into a NUL-terminated C string.
fn c_string(value: &str) -> Result<CString> {
    CString::new(value).map_err(|_| {
        IndexError::with_code(
            ffi::SQLITE_MISUSE as c_int,
            "SQLite name contains a NUL byte",
        )
    })
}

/// One connection-local, read-only incremental BLOB handle.
///
/// The handle lives only inside the Rust callback that opened it: `Connection`
/// carries a `PhantomData<Rc<()>>` marker, so neither this type nor anything
/// holding it is `Send` or `Sync`. It is used exclusively for immutable
/// `diskann_generation_codes.payload` slabs, never for the canonical
/// `diskann_entries` rows whose interval and retirement validation must stay on
/// the SQL path.
pub(crate) struct BlobHandle<'db> {
    pointer: Option<NonNull<ffi::sqlite3_blob>>,
    api: ffi::IncrBlobApi,
    connection: Connection<'db>,
    /// Set by every failed `reopen`; a poisoned handle can never be reused.
    invalidated: bool,
}

impl<'db> BlobHandle<'db> {
    fn misuse(message: &'static str) -> IndexError {
        IndexError::with_code(ffi::SQLITE_MISUSE as c_int, message)
    }

    /// Repoints this open handle at another row of the same table and column.
    ///
    /// On `SQLITE_OK` the handle stays usable. On ANY other return the handle is
    /// marked invalidated so no caller can read through a stale or ambiguous
    /// row binding, and the original SQLite status is returned unchanged so the
    /// caller can preserve `SQLITE_INTERRUPT`/`SQLITE_IOERR`/`SQLITE_NOMEM`
    /// verbatim instead of misreporting them as corruption.
    pub(crate) fn reopen(&mut self, rowid: i64) -> Result<()> {
        if self.invalidated {
            return Err(Self::misuse("DiskANN BLOB handle is invalidated"));
        }
        let Some(pointer) = self.pointer else {
            self.invalidated = true;
            return Err(Self::misuse("DiskANN BLOB handle is already closed"));
        };
        // SAFETY: `pointer` is this handle's live, uniquely owned blob handle on
        // the borrowed connection, and the handle is not aliased during the call.
        let status = unsafe { self.api.reopen(pointer.as_ptr(), rowid) };
        if status != ffi::SQLITE_OK as c_int {
            self.invalidated = true;
            return Err(IndexError::with_code(
                status,
                "reopen DiskANN BLOB handle failed",
            ));
        }
        Ok(())
    }

    /// The exact byte length of the row this handle is currently bound to.
    pub(crate) fn bytes(&self) -> Result<usize> {
        if self.invalidated {
            return Err(Self::misuse("DiskANN BLOB handle is invalidated"));
        }
        let Some(pointer) = self.pointer else {
            return Err(Self::misuse("DiskANN BLOB handle is already closed"));
        };
        // SAFETY: `pointer` is this handle's live, uniquely owned blob handle.
        let length = unsafe { self.api.bytes(pointer.as_ptr()) };
        // A negative length is SQLite's own failure report for an unusable
        // handle, not an on-disk length.
        usize::try_from(length)
            .map_err(|_| IndexError::with_code(length, "read DiskANN BLOB length failed"))
    }

    /// Reads `dst.len()` bytes starting at `offset` into `dst`.
    ///
    /// An empty destination returns `Ok(())` before any host call: SQLite
    /// rejects a zero-length read as `SQLITE_MISUSE`, and a zero-byte slab body
    /// is a legitimate no-op for the caller.
    pub(crate) fn read(&self, offset: usize, dst: &mut [u8]) -> Result<()> {
        if self.invalidated {
            return Err(Self::misuse("DiskANN BLOB handle is invalidated"));
        }
        if dst.is_empty() {
            return Ok(());
        }
        let Some(pointer) = self.pointer else {
            return Err(Self::misuse("DiskANN BLOB handle is already closed"));
        };
        let offset = c_int::try_from(offset).map_err(|_| {
            IndexError::with_code(ffi::SQLITE_RANGE as c_int, "DiskANN BLOB offset overflow")
        })?;
        let length = c_int::try_from(dst.len()).map_err(|_| {
            IndexError::with_code(ffi::SQLITE_TOOBIG as c_int, "DiskANN BLOB read too large")
        })?;
        // SAFETY: `pointer` is this handle's live, uniquely owned blob handle and
        // `dst` is exclusively borrowed for exactly `length` writable bytes, so
        // SQLite's copy stays inside the caller's slice.
        let status = unsafe {
            self.api
                .read(pointer.as_ptr(), dst.as_mut_ptr().cast(), length, offset)
        };
        if status != ffi::SQLITE_OK as c_int {
            return Err(self.connection.error(status, "read DiskANN BLOB bytes"));
        }
        Ok(())
    }

    /// Closes the handle explicitly so a deferred SQLite error is reportable.
    pub(crate) fn close(mut self) -> Result<()> {
        self.finish_blob()
    }

    /// Takes the handle exactly once. A second call sees no pointer and is a
    /// no-op, so `close` and `Drop` can never double-close or double-count.
    fn finish_blob(&mut self) -> Result<()> {
        let Some(pointer) = self.pointer.take() else {
            return Ok(());
        };
        // SAFETY: take() transferred this handle's unique blob allocation here,
        // and the field is now empty so Drop cannot close it a second time.
        let status = unsafe { self.api.close(pointer.as_ptr()) };
        if status != ffi::SQLITE_OK as c_int {
            return Err(self.connection.error(status, "close DiskANN BLOB handle"));
        }
        Ok(())
    }
}

impl Drop for BlobHandle<'_> {
    fn drop(&mut self) {
        // Defensive: an early error return or a dropped streaming code store must
        // still release the host's read lock. A finalize error is unreportable
        // here and must never mask the primary failure the caller is unwinding.
        let _ = self.finish_blob();
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Step {
    Row,
    Done,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum State {
    Ready,
    Row,
    Done,
    Failed,
}

pub(crate) struct Statement<'db> {
    pointer: Option<NonNull<ffi::sqlite3_stmt>>,
    connection: Connection<'db>,
    state: State,
}

impl Statement<'_> {
    // The pointer is taken only by consuming finish(), so every public method
    // that still has access to self retains the live SQLite statement.
    fn raw(&self) -> *mut ffi::sqlite3_stmt {
        self.pointer.map_or(std::ptr::null_mut(), NonNull::as_ptr)
    }

    fn bind_index(&self, index: usize) -> Result<c_int> {
        if self.state != State::Ready {
            return Err(IndexError::with_code(
                ffi::SQLITE_MISUSE as c_int,
                "bind values before stepping the statement",
            ));
        }
        c_int::try_from(index)
            .ok()
            .filter(|&index| index > 0)
            .ok_or_else(|| {
                IndexError::with_code(ffi::SQLITE_RANGE as c_int, "binding index is out of range")
            })
    }

    fn check(&self, status: c_int, operation: &str) -> Result<()> {
        if status == ffi::SQLITE_OK as c_int {
            Ok(())
        } else {
            Err(self.connection.error(status, operation))
        }
    }

    pub(crate) fn bind_i64(&mut self, index: usize, value: i64) -> Result<()> {
        let index = self.bind_index(index)?;
        // SAFETY: the owned statement has not been stepped since preparation.
        // SQLite checks the positive parameter index and copies the value.
        let status = unsafe { ffi::bind_int64(self.raw(), index, value) };
        self.check(status, "bind integer")
    }

    pub(crate) fn bind_blob(&mut self, index: usize, value: &[u8]) -> Result<()> {
        let index = self.bind_index(index)?;
        let length = checked_length(Some(value.len()))?;
        // SAFETY: the ready statement is live, and SQLITE_TRANSIENT copies the
        // full checked buffer before returning. Empty slices still have a
        // non-null address, preserving empty BLOB rather than SQL NULL.
        let status = unsafe {
            ffi::bind_blob(
                self.raw(),
                index,
                value.as_ptr().cast(),
                length,
                ffi::transient(),
            )
        };
        self.check(status, "bind blob")
    }

    pub(crate) fn bind_text(&mut self, index: usize, value: &str) -> Result<()> {
        let index = self.bind_index(index)?;
        let length = checked_length(Some(value.len()))?;
        // SAFETY: this UTF-8 string is readable for the checked byte length;
        // SQLITE_TRANSIENT copies it before return, including interior NULs.
        let status = unsafe {
            ffi::bind_text(
                self.raw(),
                index,
                value.as_ptr().cast(),
                length,
                ffi::transient(),
            )
        };
        self.check(status, "bind text")
    }

    /// Binds a scoped, non-owning pointer that SQL cannot construct or inspect.
    ///
    /// # Safety
    /// The pointer and NUL-terminated tag must follow their private producer/
    /// consumer contract. Its owner must remain pinned and live until this
    /// statement is finalized, including every step/error path. SQLite receives
    /// no destructor and does not own the pointed-to allocation.
    pub(crate) unsafe fn bind_pointer(
        &mut self,
        index: usize,
        value: *mut std::os::raw::c_void,
        tag: *const std::os::raw::c_char,
    ) -> Result<()> {
        let index = self.bind_index(index)?;
        // SAFETY: the caller guarantees the private pointer/tag lifetime; this
        // ready, owned statement remains valid and SQLite retains no ownership.
        let status = unsafe { ffi::bind_pointer(self.raw(), index, value, tag, None) };
        self.check(status, "bind scoped pointer")
    }

    /// Rewinds a completed statement without discarding its bindings. A Row
    /// must be drained through DONE first: resetting unfinished DML can hide a
    /// late error or commit successful effects. Failed steps are never reused.
    ///
    /// Reset is the first half of a reuse cycle: it is accepted only in Ready or
    /// Done and leaves the statement Ready; a reset failure marks it Failed.
    pub(crate) fn reset(&mut self) -> Result<()> {
        if !matches!(self.state, State::Ready | State::Done) {
            return Err(IndexError::with_code(
                ffi::SQLITE_MISUSE as c_int,
                "drain a successful statement through DONE before resetting",
            ));
        }
        // SAFETY: this owns a live, completed (or unstepped) statement; no
        // SQLite column views escape the copying accessors.
        let status = unsafe { ffi::reset(self.raw()) };
        if let Err(error) = self.check(status, "reset statement") {
            self.state = State::Failed;
            return Err(error);
        }
        self.state = State::Ready;
        Ok(())
    }

    /// Rewinds a read-only anchor that may still be positioned on ROW.
    ///
    /// A virtual-table cursor deliberately keeps its metadata anchor on Row so
    /// the host read transaction stays open across rows, which the ordinary
    /// [`Statement::reset`] guard rejects on purpose: a half-consumed statement
    /// is never silently rewound. This narrow method exists only for that
    /// read-anchor reuse cycle. It accepts every live state (Ready, Row, Done),
    /// rejects a failed statement exactly like `reset` does, and returns the
    /// statement to Ready so it can be returned to a retained query slot.
    pub(crate) fn reset_read_anchor(&mut self) -> Result<()> {
        if self.state == State::Failed {
            return Err(IndexError::with_code(
                ffi::SQLITE_MISUSE as c_int,
                "prepare a new statement after a failed step",
            ));
        }
        if self.pointer.is_none() {
            // Only unit-test fixtures own no statement VM; there is nothing for
            // SQLite to rewind and no host API call is possible.
            self.state = State::Ready;
            return Ok(());
        }
        // SAFETY: this owns a live read-only statement in Ready, Row or Done.
        // Resetting only rewinds the compiled program; it never commits, aborts
        // or otherwise affects the enclosing transaction.
        let status = unsafe { ffi::reset(self.raw()) };
        if let Err(error) = self.check(status, "reset read anchor") {
            self.state = State::Failed;
            return Err(error);
        }
        self.state = State::Ready;
        Ok(())
    }

    /// Clears copied buffers and private pointer bindings before reuse. Bindings
    /// are cleared only while Ready, i.e. after a completed statement was reset;
    /// a failure is propagated and the statement stays Ready for another attempt.
    pub(crate) fn clear_bindings(&mut self) -> Result<()> {
        if self.state != State::Ready {
            return Err(IndexError::with_code(
                ffi::SQLITE_MISUSE as c_int,
                "reset a completed statement before clearing bindings",
            ));
        }
        // SAFETY: the uniquely owned ready statement is live. SQLite releases
        // only its own binding storage; non-owning pointer bindings have no dtor.
        let status = unsafe { ffi::clear_bindings(self.raw()) };
        self.check(status, "clear statement bindings")
    }

    /// Heap bytes currently retained by this prepared statement's VM.
    ///
    /// Returns `None` when the measurement is unavailable: a finalized or
    /// consumed statement has no VM, and SQLite reports zero for an unsupported
    /// status or a missing value. A reported zero is normalized to `None`, which
    /// callers must treat as unknown rather than as a free reader.
    pub(crate) fn memory_used(&self) -> Option<usize> {
        let pointer = self.pointer?;
        // SAFETY: the owned statement is live on its borrowed host connection and
        // SQLITE_STMTSTATUS_MEMUSED is a read-only status query that neither steps
        // the statement nor invalidates a column view. The reset flag is zero, so
        // taking the measurement never clears SQLite's accumulated accounting.
        let bytes = unsafe {
            ffi::stmt_status(pointer.as_ptr(), ffi::SQLITE_STMTSTATUS_MEMUSED as c_int, 0)
        };
        usize::try_from(bytes).ok().filter(|&bytes| bytes != 0)
    }

    /// Number of transparent recompilations SQLite has performed for this
    /// statement, which a retained-statement owner samples to know when the
    /// measured VM footprint must be taken again.
    ///
    /// A finalized statement has no VM and reports zero; such a statement is
    /// never reused, so the owner's "unmeasured" branch already handles it.
    pub(crate) fn reprepares(&self) -> c_int {
        let Some(pointer) = self.pointer else {
            return 0;
        };
        // SAFETY: the owned statement is live on its borrowed host connection and
        // this read-only counter query neither steps the statement nor invalidates
        // a column view. REPREPARE is a plain counter slot, never the MEMUSED
        // opcode that SQLite answers from an accounting pass.
        unsafe {
            ffi::stmt_status(
                pointer.as_ptr(),
                ffi::SQLITE_STMTSTATUS_REPREPARE as c_int,
                0,
            )
        }
    }

    pub(crate) fn step(&mut self) -> Result<Step> {
        if self.state == State::Done {
            return Ok(Step::Done);
        }
        if self.state == State::Failed {
            return Err(IndexError::with_code(
                ffi::SQLITE_MISUSE as c_int,
                "prepare a new statement after a failed step",
            ));
        }
        // SAFETY: this uniquely borrowed statement is live and ready or positioned
        // on a row. No SQLite column views escape the owned accessor methods.
        let status = unsafe { ffi::step(self.raw()) };
        match status {
            status if status == ffi::SQLITE_ROW as c_int => {
                self.state = State::Row;
                Ok(Step::Row)
            }
            status if status == ffi::SQLITE_DONE as c_int => {
                self.state = State::Done;
                Ok(Step::Done)
            }
            status => {
                self.state = State::Failed;
                Err(self.connection.error(status, "step statement"))
            }
        }
    }

    fn column_index(&self, column: usize) -> Result<c_int> {
        if self.state != State::Row {
            return Err(IndexError::with_code(
                ffi::SQLITE_MISUSE as c_int,
                "statement is not positioned on a row",
            ));
        }
        // SAFETY: the statement remains live and positioned on the current row.
        let count = unsafe { ffi::column_count(self.raw()) };
        c_int::try_from(column)
            .ok()
            .filter(|&column| column < count)
            .ok_or_else(|| {
                IndexError::with_code(ffi::SQLITE_RANGE as c_int, "column index is out of range")
            })
    }

    pub(crate) fn column_type(&self, column: usize) -> Result<c_int> {
        let column = self.column_index(column)?;
        // SAFETY: column_index checked the live row and in-bounds column.
        Ok(unsafe { ffi::column_type(self.raw(), column) })
    }

    pub(crate) fn column_is_null(&self, column: usize) -> Result<bool> {
        Ok(self.column_type(column)? == ffi::SQLITE_NULL as c_int)
    }

    fn typed_column(&self, column: usize, kind: c_int) -> Result<c_int> {
        let index = self.column_index(column)?;
        // SAFETY: the statement is on a row, with a checked column index. This
        // type check does not convert or invalidate any SQLite column value.
        if unsafe { ffi::column_type(self.raw(), index) } != kind {
            return Err(IndexError::with_code(
                ffi::SQLITE_MISMATCH as c_int,
                format!("column {column} has an unexpected SQLite storage type"),
            ));
        }
        Ok(index)
    }

    pub(crate) fn column_i64(&self, column: usize) -> Result<i64> {
        let column = self.typed_column(column, ffi::SQLITE_INTEGER as c_int)?;
        // SAFETY: the checked live column holds an INTEGER; no coercion is needed.
        Ok(unsafe { ffi::column_int64(self.raw(), column) })
    }

    /// Lends the current row's BLOB to a synchronous, non-escaping callback.
    ///
    /// The exclusive statement borrow prevents stepping, conversion, reset or
    /// finalization through this handle while the view is live. Callers perform
    /// only validation, copying or pure computation here: no yielding or
    /// reentrant storage calls.
    pub(crate) fn with_column_blob<T>(
        &mut self,
        column: usize,
        action: impl FnOnce(&[u8]) -> Result<T>,
    ) -> Result<T> {
        let column = self.typed_column(column, ffi::SQLITE_BLOB as c_int)?;
        // SAFETY: the exclusively borrowed statement is on a checked BLOB row.
        // Obtain the pointer before the matching byte count; neither call
        // converts another representation or advances the statement.
        let (pointer, length) = unsafe {
            let pointer = ffi::column_blob(self.raw(), column).cast::<u8>();
            (pointer, ffi::column_bytes(self.raw(), column))
        };
        let length = usize::try_from(length).map_err(|_| {
            IndexError::with_code(
                ffi::SQLITE_CORRUPT as c_int,
                "negative SQLite column byte length",
            )
        })?;
        if pointer.is_null() {
            // SAFETY: the connection outlives this row. Distinguish a valid
            // empty BLOB from SQLite OOM before lending an empty slice.
            let status = unsafe { ffi::extended_errcode(self.connection.db.as_ptr()) };
            if length != 0 || status & 0xff == ffi::SQLITE_NOMEM as c_int {
                return Err(self
                    .connection
                    .error(ffi::SQLITE_NOMEM as c_int, "read column bytes"));
            }
            return action(&[]);
        }
        // SAFETY: SQLite lends this checked byte range until the next
        // invalidating call on this statement. Its exclusive borrow and the
        // higher-ranked slice lifetime prevent the view escaping `action`.
        let bytes = unsafe { std::slice::from_raw_parts(pointer, length) };
        action(bytes)
    }

    pub(crate) fn column_blob_owned(&self, column: usize) -> Result<Vec<u8>> {
        let column = self.typed_column(column, ffi::SQLITE_BLOB as c_int)?;
        // SAFETY: this is a live BLOB column. Requesting its byte count after its
        // BLOB pointer preserves the pointer; neither API steps/resets the row.
        let (pointer, length) = unsafe {
            let pointer = ffi::column_blob(self.raw(), column).cast::<u8>();
            let length = ffi::column_bytes(self.raw(), column);
            (pointer, length)
        };
        self.copy_column(pointer, length, true)
    }

    pub(crate) fn column_text(&self, column: usize) -> Result<String> {
        let column = self.typed_column(column, ffi::SQLITE_TEXT as c_int)?;
        // SAFETY: obtain the UTF-8 representation before its UTF-8 byte count,
        // and copy before any future statement step or finalization can invalidate it.
        let (pointer, length) = unsafe {
            let pointer = ffi::column_text(self.raw(), column);
            let length = ffi::column_bytes(self.raw(), column);
            (pointer, length)
        };
        String::from_utf8(self.copy_column(pointer, length, false)?).map_err(|_| {
            IndexError::with_code(
                ffi::SQLITE_MISMATCH as c_int,
                "column contains invalid UTF-8",
            )
        })
    }

    fn copy_column(&self, pointer: *const u8, length: c_int, empty_blob: bool) -> Result<Vec<u8>> {
        let length = usize::try_from(length).map_err(|_| {
            IndexError::with_code(
                ffi::SQLITE_CORRUPT as c_int,
                "negative SQLite column byte length",
            )
        })?;
        if pointer.is_null() {
            // SAFETY: the connection outlives the current row. A NULL BLOB
            // pointer may mean either an empty BLOB or an allocation failure;
            // inspect the error before treating zero bytes as a valid value.
            let status = unsafe { ffi::extended_errcode(self.connection.db.as_ptr()) };
            if !(empty_blob && length == 0) || status & 0xff == ffi::SQLITE_NOMEM as c_int {
                return Err(self
                    .connection
                    .error(ffi::SQLITE_NOMEM as c_int, "read column bytes"));
            }
        }
        let mut output = Vec::new();
        output.try_reserve_exact(length).map_err(|_| {
            IndexError::with_code(
                ffi::SQLITE_NOMEM as c_int,
                "cannot allocate SQLite column copy",
            )
        })?;
        if length != 0 {
            // SAFETY: SQLite's current BLOB/text pointer covers this checked byte
            // count until the next step/conversion/finalization. No such call occurs
            // before this synchronous copy; reserve provided full destination.
            output.extend_from_slice(unsafe { std::slice::from_raw_parts(pointer, length) });
        }
        Ok(output)
    }

    /// Finalizes explicitly so a deferred SQLite error can be reported.
    pub(crate) fn finish(mut self) -> Result<()> {
        if let Some(pointer) = self.pointer.take() {
            // SAFETY: take transfers this statement's unique allocation for
            // exactly one finalization; Drop now sees no pointer to finalize.
            let status = unsafe { ffi::finalize(pointer.as_ptr()) };
            self.check(status, "finalize statement")
        } else {
            Ok(())
        }
    }
}

impl Drop for Statement<'_> {
    fn drop(&mut self) {
        if let Some(pointer) = self.pointer.take() {
            // SAFETY: Drop uniquely owns this statement and finalizes it once.
            // The borrowed host connection is not closed. Explicit finish is
            // available when the caller needs to report finalization errors.
            unsafe { ffi::finalize(pointer.as_ptr()) };
        }
    }
}

fn checked_length(length: Option<usize>) -> Result<c_int> {
    length
        .and_then(|length| c_int::try_from(length).ok())
        .ok_or_else(|| {
            IndexError::with_code(
                ffi::SQLITE_TOOBIG as c_int,
                "SQLite byte length is out of range",
            )
        })
}

/// Quotes a SQLite identifier, independently of any surrounding SQL syntax.
pub(crate) fn quote_identifier(identifier: &str) -> Result<String> {
    if identifier.contains('\0') {
        return Err(IndexError::with_code(
            ffi::SQLITE_MISUSE as c_int,
            "SQLite identifier contains a NUL byte",
        ));
    }
    Ok(format!("\"{}\"", identifier.replace('"', "\"\"")))
}

pub(crate) fn qualified_name(schema: &str, table: &str) -> Result<String> {
    Ok(format!(
        "{}.{}",
        quote_identifier(schema)?,
        quote_identifier(table)?
    ))
}

/// A statement fixture that owns no host statement VM.
///
/// Retained-slot accounting tests in other modules need a statement they can
/// store, take and finalize. With no `sqlite3_stmt` allocation every host call
/// on it is skipped, so those tests never dispatch a mocked API.
#[cfg(test)]
pub(crate) fn test_statement() -> Statement<'static> {
    Statement {
        pointer: None,
        connection: Connection {
            db: NonNull::dangling(),
            _lifetime: PhantomData,
            _connection_local: PhantomData,
        },
        state: State::Ready,
    }
}

/// The in-process fake host API behind the statement, blob and query-pool tests.
///
/// Unit tests do not link SQLite, so this installs a fixture extension API for
/// the whole test binary - the same pattern `ffi::tests` uses in a subprocess.
/// Every unused entry is a presence-only placeholder that aborts if dispatched.
///
/// The statement mocks model one opaque VM per prepared statement:
///
/// * `prepare_v2` allocates a distinct opaque handle and records the VM a test
///   queued with [`script_next`]: a scripted MEMUSED footprint, a REPREPARE
///   counter and at most two scripted rows;
/// * `stmt_status(MEMUSED)` reports the scripted footprint (falling back to the
///   legacy [`STATUS_VALUE`] slot the statement-lifecycle tests still drive) and
///   `stmt_status(REPREPARE)` reports the counter a scripted rebuild moves;
/// * `step` walks the scripted rows and the `column_*` entries project the
///   current one, so a caller such as `read_root_node` consumes a real graph-node
///   row instead of a no-op closure;
/// * `reset` rewinds the row cursor, and `finalize` counts the dispatch so a
///   test can prove a taken statement is finalized exactly once.
///
/// The mocks never dereference a SQLite connection or statement and never free a
/// handle: an allocated opaque handle stands in for a prepared VM, and each one
/// is a deliberate one-byte test-process leak.
#[cfg(test)]
pub(crate) mod host_fixture {
    use super::*;
    use std::cell::{Cell, RefCell};
    use std::collections::HashMap;
    use std::os::raw::{c_char, c_void};
    use std::sync::Once;

    thread_local! {
        pub(crate) static RESET_STATUS: Cell<c_int> = const { Cell::new(ffi::SQLITE_OK as c_int) };
        pub(crate) static CLEAR_STATUS: Cell<c_int> = const { Cell::new(ffi::SQLITE_OK as c_int) };
        pub(crate) static STATUS_VALUE: Cell<c_int> = const { Cell::new(0) };
        pub(crate) static STATUS_OP: Cell<c_int> = const { Cell::new(-1) };
        pub(crate) static STATUS_RESET_FLAG: Cell<c_int> = const { Cell::new(-1) };
    }

    /// One SQLite storage class in a scripted row.
    #[derive(Clone, Debug, PartialEq, Eq)]
    pub(crate) enum Value {
        Null,
        Int(i64),
        Blob(Vec<u8>),
    }

    /// The scripted VM one fixture statement owns.
    struct Vm {
        /// Scripted MEMUSED footprint; `None` falls back to [`STATUS_VALUE`].
        bytes: Option<usize>,
        /// Transparent-rebuild counter (`SQLITE_STMTSTATUS_REPREPARE`).
        reprepares: c_int,
        /// Index of the row the next `step` of this read cycle answers.
        next_row: usize,
        rows: Vec<Vec<Value>>,
        /// A transparent rebuild this VM performs on the first step of each read
        /// cycle: the new MEMUSED footprint, which also moves the counter.
        rebuild_on_step: Option<usize>,
        rebuilt: bool,
    }

    thread_local! {
        static VMS: RefCell<HashMap<usize, Vm>> = RefCell::new(HashMap::new());
        static NEXT_ROWS: RefCell<Vec<Vec<Value>>> = const { RefCell::new(Vec::new()) };
        static NEXT_BYTES: Cell<Option<usize>> = const { Cell::new(None) };
        static NEXT_REPREPARES: Cell<c_int> = const { Cell::new(0) };
        static NEXT_REBUILD: Cell<Option<usize>> = const { Cell::new(None) };
        static PREPARED: Cell<usize> = const { Cell::new(0) };
        static FINALIZED: Cell<usize> = const { Cell::new(0) };
        static LAST_KEY: Cell<Option<usize>> = const { Cell::new(None) };
    }

    /// Queues the VM the next `prepare` on this thread hands out.
    pub(crate) fn script_next(bytes: Option<usize>, reprepares: c_int, rows: Vec<Vec<Value>>) {
        NEXT_BYTES.with(|slot| slot.set(bytes));
        NEXT_REPREPARES.with(|slot| slot.set(reprepares));
        NEXT_REBUILD.with(|slot| slot.set(None));
        NEXT_ROWS.with(|queued| *queued.borrow_mut() = rows);
    }

    /// Makes the next prepared statement rebuild itself on its first step.
    ///
    /// SQLite may transparently recompile a statement while it steps; the mock
    /// models that by replacing the MEASURED footprint and moving REPREPARE
    /// exactly once per read cycle.
    pub(crate) fn script_rebuild_on_step(bytes: usize) {
        NEXT_REBUILD.with(|slot| slot.set(Some(bytes)));
    }

    /// Reports how many statements the fixture host prepared on this thread.
    pub(crate) fn prepared_count() -> usize {
        PREPARED.with(Cell::get)
    }

    /// Reports how many statements the fixture host finalized on this thread.
    pub(crate) fn finalized_count() -> usize {
        FINALIZED.with(Cell::get)
    }

    /// Zeroes the fixture's prepare/finalize counters.
    pub(crate) fn reset_counts() {
        PREPARED.with(|slot| slot.set(0));
        FINALIZED.with(|slot| slot.set(0));
    }

    /// Re-scripts the statement the fixture host prepared most recently.
    ///
    /// A pool owns its retained statement, so a test that models an idle
    /// transparent rebuild cannot borrow it: it names the most recent prepare
    /// instead.
    pub(crate) fn rebuild_last(bytes: usize) {
        let Some(key) = LAST_KEY.with(Cell::get) else {
            return;
        };
        VMS.with(|vms| {
            if let Some(vm) = vms.borrow_mut().get_mut(&key) {
                vm.bytes = Some(bytes);
                vm.reprepares += 1;
            }
        });
    }

    unsafe extern "C" fn fixture_version() -> c_int {
        3_020_000
    }

    unsafe extern "C" fn fixture_unused() {
        std::process::abort();
    }

    unsafe extern "C" fn fixture_prepare(
        _db: *mut ffi::sqlite3,
        sql: *const c_char,
        length: c_int,
        statement: *mut *mut ffi::sqlite3_stmt,
        tail: *mut *const c_char,
    ) -> c_int {
        // SAFETY: Connection::prepare supplies its writable output slots and the
        // live NUL-terminated statement text; the mock only stores the opaque
        // handle and reports the end of the single checked statement.
        unsafe {
            let handle = Box::into_raw(Box::new(0u8)).cast::<ffi::sqlite3_stmt>();
            let vm = Vm {
                bytes: NEXT_BYTES.with(Cell::get),
                reprepares: NEXT_REPREPARES.with(Cell::get),
                next_row: 0,
                rows: NEXT_ROWS.with(|queued| std::mem::take(&mut *queued.borrow_mut())),
                rebuild_on_step: NEXT_REBUILD.with(Cell::get),
                rebuilt: false,
            };
            VMS.with(|vms| vms.borrow_mut().insert(handle as usize, vm));
            LAST_KEY.with(|slot| slot.set(Some(handle as usize)));
            NEXT_BYTES.with(|slot| slot.set(None));
            NEXT_REPREPARES.with(|slot| slot.set(0));
            NEXT_REBUILD.with(|slot| slot.set(None));
            PREPARED.with(|slot| slot.set(slot.get() + 1));
            *statement = handle;
            let offset = usize::try_from(length)
                .ok()
                .and_then(|length| length.checked_sub(1))
                .unwrap_or(0);
            *tail = sql.add(offset);
        }
        ffi::SQLITE_OK as c_int
    }

    unsafe extern "C" fn fixture_finalize(_statement: *mut ffi::sqlite3_stmt) -> c_int {
        FINALIZED.with(|slot| slot.set(slot.get() + 1));
        ffi::SQLITE_OK as c_int
    }

    unsafe extern "C" fn fixture_reset(statement: *mut ffi::sqlite3_stmt) -> c_int {
        let status = RESET_STATUS.with(Cell::get);
        if status == ffi::SQLITE_OK as c_int {
            VMS.with(|vms| {
                if let Some(vm) = vms.borrow_mut().get_mut(&(statement as usize)) {
                    vm.next_row = 0;
                    vm.rebuilt = false;
                }
            });
        }
        status
    }

    unsafe extern "C" fn fixture_clear_bindings(_statement: *mut ffi::sqlite3_stmt) -> c_int {
        CLEAR_STATUS.with(Cell::get)
    }

    unsafe extern "C" fn fixture_bind_int64(
        _statement: *mut ffi::sqlite3_stmt,
        _index: c_int,
        _value: i64,
    ) -> c_int {
        ffi::SQLITE_OK as c_int
    }

    unsafe extern "C" fn fixture_stmt_status(
        statement: *mut ffi::sqlite3_stmt,
        op: c_int,
        reset_flag: c_int,
    ) -> c_int {
        STATUS_OP.with(|slot| slot.set(op));
        STATUS_RESET_FLAG.with(|slot| slot.set(reset_flag));
        let key = statement as usize;
        if op == ffi::SQLITE_STMTSTATUS_MEMUSED as c_int {
            return VMS.with(|vms| match vms.borrow().get(&key).and_then(|vm| vm.bytes) {
                Some(bytes) => c_int::try_from(bytes).unwrap_or(c_int::MAX),
                None => STATUS_VALUE.with(Cell::get),
            });
        }
        if op == ffi::SQLITE_STMTSTATUS_REPREPARE as c_int {
            return VMS.with(|vms| vms.borrow().get(&key).map_or(0, |vm| vm.reprepares));
        }
        0
    }

    unsafe extern "C" fn fixture_step(statement: *mut ffi::sqlite3_stmt) -> c_int {
        VMS.with(|vms| {
            let mut vms = vms.borrow_mut();
            let Some(vm) = vms.get_mut(&(statement as usize)) else {
                return ffi::SQLITE_DONE as c_int;
            };
            if vm.next_row >= vm.rows.len() {
                return ffi::SQLITE_DONE as c_int;
            }
            vm.next_row += 1;
            if !vm.rebuilt {
                if let Some(bytes) = vm.rebuild_on_step.take() {
                    vm.bytes = Some(bytes);
                    vm.reprepares += 1;
                    vm.rebuilt = true;
                }
            }
            ffi::SQLITE_ROW as c_int
        })
    }

    /// Runs `action` against the row the statement is currently positioned on.
    fn with_row<T>(
        statement: *mut ffi::sqlite3_stmt,
        action: impl FnOnce(&[Value]) -> T,
    ) -> Option<T> {
        VMS.with(|vms| {
            let vms = vms.borrow();
            let vm = vms.get(&(statement as usize))?;
            if vm.next_row == 0 {
                return None;
            }
            let row = vm.rows.get(vm.next_row - 1)?;
            Some(action(row))
        })
    }

    fn with_column<T>(
        statement: *mut ffi::sqlite3_stmt,
        column: c_int,
        action: impl FnOnce(&Value) -> T,
    ) -> Option<T> {
        let column = usize::try_from(column).ok()?;
        with_row(statement, |row| row.get(column).map(action)).flatten()
    }

    unsafe extern "C" fn fixture_column_count(statement: *mut ffi::sqlite3_stmt) -> c_int {
        with_row(statement, |row| {
            c_int::try_from(row.len()).unwrap_or(c_int::MAX)
        })
        .unwrap_or(0)
    }

    unsafe extern "C" fn fixture_column_type(
        statement: *mut ffi::sqlite3_stmt,
        column: c_int,
    ) -> c_int {
        with_column(statement, column, |value| match value {
            Value::Null => ffi::SQLITE_NULL as c_int,
            Value::Int(_) => ffi::SQLITE_INTEGER as c_int,
            Value::Blob(_) => ffi::SQLITE_BLOB as c_int,
        })
        .unwrap_or(ffi::SQLITE_NULL as c_int)
    }

    unsafe extern "C" fn fixture_column_int64(
        statement: *mut ffi::sqlite3_stmt,
        column: c_int,
    ) -> i64 {
        with_column(statement, column, |value| match value {
            Value::Int(value) => *value,
            _ => 0,
        })
        .unwrap_or(0)
    }

    unsafe extern "C" fn fixture_column_blob(
        statement: *mut ffi::sqlite3_stmt,
        column: c_int,
    ) -> *const c_void {
        // The returned pointer belongs to the scripted row's own Vec. The caller
        // copies it before any call that can re-script or step the VM, and
        // growing the VM map never moves that Vec's heap buffer.
        with_column(statement, column, |value| match value {
            Value::Blob(bytes) => bytes.as_ptr().cast::<c_void>(),
            _ => std::ptr::null(),
        })
        .unwrap_or(std::ptr::null())
    }

    unsafe extern "C" fn fixture_column_bytes(
        statement: *mut ffi::sqlite3_stmt,
        column: c_int,
    ) -> c_int {
        with_column(statement, column, |value| match value {
            Value::Blob(bytes) => c_int::try_from(bytes.len()).unwrap_or(c_int::MAX),
            _ => 0,
        })
        .unwrap_or(0)
    }

    unsafe extern "C" fn fixture_extended_errcode(_db: *mut ffi::sqlite3) -> c_int {
        ffi::SQLITE_ERROR as c_int
    }

    /// Stands in for a host that denies an incremental-BLOB open (`SQLITE_AUTH`).
    ///
    /// SQLite's contract on a failed open is a NULL out-handle, so no closable
    /// handle exists and every other blob stub must stay undispatched.
    unsafe extern "C" fn fixture_blob_denied(
        _db: *mut ffi::sqlite3,
        _schema: *const c_char,
        _table: *const c_char,
        _column: *const c_char,
        _rowid: ffi::sqlite3_int64,
        _flags: c_int,
        handle: *mut *mut ffi::sqlite3_blob,
    ) -> c_int {
        // SAFETY: open_blob_ro supplies this writable out slot and reads it once.
        unsafe { handle.write(std::ptr::null_mut()) };
        ffi::SQLITE_AUTH as c_int
    }

    unsafe extern "C" fn fixture_errmsg(_db: *mut ffi::sqlite3) -> *const c_char {
        std::ptr::null()
    }

    #[allow(clippy::missing_transmute_annotations)]
    fn fixture_table() -> ffi::sqlite3_api_routines {
        // SAFETY: every field of sqlite3_api_routines is an optional function
        // pointer; zero is the valid None representation for all of them.
        let mut table: ffi::sqlite3_api_routines = unsafe { std::mem::zeroed() };
        table.libversion_number = Some(fixture_version);
        macro_rules! present {
            ($($field:ident),+ $(,)?) => {$(
                // SAFETY: the fixture installs this entry only so the required
                // 3.20 prefix validation accepts the table. The placeholder is a
                // correctly typed stand-in that aborts if it is ever dispatched.
                table.$field = Some(unsafe {
                    std::mem::transmute::<unsafe extern "C" fn(), _>(
                        fixture_unused as unsafe extern "C" fn(),
                    )
                });
            )+};
        }
        present!(
            value_type,
            value_bytes,
            value_blob,
            value_text,
            value_int64,
            value_pointer,
            result_double,
            result_null,
            result_blob,
            result_text,
            result_error,
            result_pointer,
            malloc,
            free,
            declare_vtab,
            vtab_config,
            create_module_v2,
            create_function_v2,
            prepare_v2,
            finalize,
            reset,
            clear_bindings,
            bind_int64,
            bind_blob,
            bind_text,
            bind_pointer,
            context_db_handle,
            user_data,
            result_error_code,
            step,
            column_count,
            column_type,
            column_int64,
            column_blob,
            column_bytes,
            column_text,
            errmsg,
            extended_errcode,
            randomness,
            changes,
            stmt_status,
        );
        table.prepare_v2 = Some(fixture_prepare);
        table.finalize = Some(fixture_finalize);
        table.reset = Some(fixture_reset);
        table.clear_bindings = Some(fixture_clear_bindings);
        table.bind_int64 = Some(fixture_bind_int64);
        table.stmt_status = Some(fixture_stmt_status);
        table.step = Some(fixture_step);
        table.column_count = Some(fixture_column_count);
        table.column_type = Some(fixture_column_type);
        table.column_int64 = Some(fixture_column_int64);
        table.column_blob = Some(fixture_column_blob);
        table.column_bytes = Some(fixture_column_bytes);
        table.extended_errcode = Some(fixture_extended_errcode);
        table.errmsg = Some(fixture_errmsg);
        // The incremental-BLOB capability is one optional set: the open is
        // denied, and every other routine aborts if a handle ever existed.
        table.blob_open = Some(fixture_blob_denied);
        macro_rules! absent_handle_routine {
            ($field:ident) => {
                // SAFETY: the fixture only needs a correctly typed non-null slot
                // for capability discovery. The open is denied, so no handle can
                // ever exist and this placeholder can never be dispatched.
                table.$field = Some(unsafe {
                    std::mem::transmute::<unsafe extern "C" fn(), _>(
                        fixture_unused as unsafe extern "C" fn(),
                    )
                });
            };
        }
        absent_handle_routine!(blob_reopen);
        absent_handle_routine!(blob_read);
        absent_handle_routine!(blob_bytes);
        absent_handle_routine!(blob_close);
        table
    }

    /// Installs the fixture extension API once for the whole test binary.
    pub(crate) fn install() {
        static INSTALL: Once = Once::new();
        INSTALL.call_once(|| {
            // Leaked deliberately: set_api retains this table for the rest of the
            // test process, so it must outlive every statement created below.
            let table = Box::leak(Box::new(fixture_table()));
            // SAFETY: the leaked fixture table is readable for the rest of the
            // process and every installed entry is a correctly typed mock.
            let installed = unsafe { ffi::set_api(table) };
            assert_eq!(installed, Ok(()));
        });
    }

    /// A borrowed connection whose host pointer the mocks never dereference.
    pub(crate) fn connection() -> Connection<'static> {
        Connection {
            db: NonNull::<ffi::sqlite3>::dangling(),
            _lifetime: PhantomData,
            _connection_local: PhantomData,
        }
    }

    /// A VM-less statement for the inert retained-slot fixtures.
    pub(crate) fn statement() -> Statement<'static> {
        Statement {
            pointer: None,
            connection: connection(),
            state: State::Ready,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn identifier_quoting_keeps_schema_and_table_separate() {
        assert_eq!(quote_identifier("a\"b").unwrap(), "\"a\"\"b\"");
        assert_eq!(
            qualified_name("attached.db", "a\"b").unwrap(),
            "\"attached.db\".\"a\"\"b\""
        );
        assert_eq!(
            quote_identifier("a\0b").unwrap_err().code,
            ffi::SQLITE_MISUSE as c_int
        );
    }

    #[test]
    fn byte_lengths_fail_without_truncation_or_panicking() {
        assert_eq!(checked_length(Some(0)).unwrap(), 0);
        assert_eq!(
            checked_length(Some(c_int::MAX as usize)).unwrap(),
            c_int::MAX
        );
        assert_eq!(
            checked_length(None).unwrap_err().code,
            ffi::SQLITE_TOOBIG as c_int
        );
        assert_eq!(
            checked_length(Some(c_int::MAX as usize + 1))
                .unwrap_err()
                .code,
            ffi::SQLITE_TOOBIG as c_int
        );
    }

    #[test]
    fn reset_and_clear_reject_unfinished_or_failed_states_before_host_access() {
        let connection = Connection {
            db: NonNull::dangling(),
            _lifetime: PhantomData,
            _connection_local: PhantomData,
        };
        for state in [State::Row, State::Failed] {
            // No raw statement/connection is ever accessed: both guards reject
            // these states, and Drop sees no owned statement allocation.
            let mut statement = Statement {
                pointer: None,
                connection: connection.clone(),
                state,
            };
            assert_eq!(
                statement.reset().unwrap_err().code,
                ffi::SQLITE_MISUSE as c_int
            );
            assert_eq!(
                statement.clear_bindings().unwrap_err().code,
                ffi::SQLITE_MISUSE as c_int
            );
        }
        let mut statement = Statement {
            pointer: None,
            connection,
            state: State::Done,
        };
        assert_eq!(
            statement.clear_bindings().unwrap_err().code,
            ffi::SQLITE_MISUSE as c_int
        );
    }

    #[test]
    fn reset_read_anchor_allows_row_but_keeps_reset_and_failed_guards() {
        install_fixture_api();
        let connection = fixture_connection();

        // Every live state, including the Row a cursor anchor deliberately parks
        // on, rewinds to Ready so the statement can be retained and reused.
        let mut statement = connection.prepare("SELECT 1").unwrap();
        for state in [State::Ready, State::Row, State::Done] {
            statement.state = state;
            statement
                .reset_read_anchor()
                .expect("every live anchor state rewinds");
            assert!(matches!(statement.state, State::Ready));
        }

        // A failed statement is still never reused, and the ordinary reset keeps
        // its stricter Done-only guard untouched.
        statement.state = State::Failed;
        assert_eq!(
            statement.reset_read_anchor().unwrap_err().code,
            ffi::SQLITE_MISUSE as c_int
        );
        assert!(matches!(statement.state, State::Failed));
        statement.state = State::Row;
        assert_eq!(
            statement.reset().unwrap_err().code,
            ffi::SQLITE_MISUSE as c_int
        );

        // A host reset failure marks the anchor Failed and returns the status.
        statement.state = State::Row;
        RESET_STATUS.with(|status| status.set(ffi::SQLITE_ERROR as c_int));
        let error = statement.reset_read_anchor().unwrap_err();
        RESET_STATUS.with(|status| status.set(ffi::SQLITE_OK as c_int));
        assert_eq!(error.code, ffi::SQLITE_ERROR as c_int);
        assert!(matches!(statement.state, State::Failed));
    }

    #[test]
    fn reset_read_anchor_skips_the_host_for_a_fixture_without_a_vm() {
        // Retained-slot tests in other modules use this VM-less fixture; it has
        // nothing to rewind, but a failed state is still rejected first.
        let mut statement = test_statement();
        statement.state = State::Row;
        statement
            .reset_read_anchor()
            .expect("an inert fixture has nothing to rewind");
        assert!(matches!(statement.state, State::Ready));
        statement.state = State::Failed;
        assert_eq!(
            statement.reset_read_anchor().unwrap_err().code,
            ffi::SQLITE_MISUSE as c_int
        );
    }

    #[test]
    fn null_connection_is_rejected_before_host_access() {
        // SAFETY: null is checked before any host API access; no handle is made.
        let error = unsafe { Connection::borrow(std::ptr::null_mut()) }
            .err()
            .unwrap();
        assert_eq!(error.code, ffi::SQLITE_MISUSE as c_int);
    }

    use super::host_fixture::{
        connection as fixture_connection, install as install_fixture_api,
        statement as fixture_statement, CLEAR_STATUS, RESET_STATUS, STATUS_OP, STATUS_RESET_FLAG,
        STATUS_VALUE,
    };
    #[test]
    fn blob_handle_falls_back_on_host_denial_and_guards_poisoned_handles() {
        install_fixture_api();
        let connection = fixture_connection();
        // A host that denies the read-only open is a routing decision, never an
        // on-disk error: the caller must fall back to bounded SQL slab reads.
        assert!(connection
            .open_blob_ro("main", "v_diskann_generation_codes", "payload", 1)
            .expect("a host denial is not a failure")
            .is_none());
        let api = ffi::incrblob_api().expect("the fixture installs the capability");

        // A closed handle owns no host allocation, so every guard must reject
        // before any FFI dispatch. An empty read is the one legal no-op: SQLite
        // reports a zero-length `blob_read` as SQLITE_MISUSE.
        let handle = BlobHandle {
            pointer: None,
            api,
            connection: connection.clone(),
            invalidated: false,
        };
        handle.read(0, &mut []).expect("empty reads are a no-op");
        assert_eq!(
            handle.bytes().unwrap_err().code,
            ffi::SQLITE_MISUSE as c_int
        );
        assert_eq!(
            handle.read(0, &mut [0u8]).unwrap_err().code,
            ffi::SQLITE_MISUSE as c_int
        );
        handle.close().expect("a closed handle closes as a no-op");

        // `reopen` poisons a handle on any non-SQLITE_OK status; a poisoned
        // handle must be refused forever, including for a zero-byte read.
        let mut poisoned = BlobHandle {
            pointer: None,
            api,
            connection,
            invalidated: true,
        };
        assert_eq!(
            poisoned.read(0, &mut []).unwrap_err().code,
            ffi::SQLITE_MISUSE as c_int
        );
        assert_eq!(
            poisoned.bytes().unwrap_err().code,
            ffi::SQLITE_MISUSE as c_int
        );
        assert_eq!(
            poisoned.reopen(2).unwrap_err().code,
            ffi::SQLITE_MISUSE as c_int
        );
        // Drop runs the defensive finish here without a host call.
    }

    #[cfg(debug_assertions)]
    #[test]
    fn debug_blob_counters_count_only_closable_opens() {
        install_fixture_api();
        let connection = fixture_connection();
        let before_opens = ffi::instrumentation::vectorlite_test_blob_opens();
        let before_closes = ffi::instrumentation::vectorlite_test_blob_closes();
        // A denied open produces no handle, so it must never inflate the pair a
        // native host checks for `blob_opens == blob_closes`.
        assert!(connection
            .open_blob_ro("main", "v_diskann_generation_codes", "payload", 7)
            .unwrap()
            .is_none());
        assert_eq!(
            ffi::instrumentation::vectorlite_test_blob_opens(),
            before_opens
        );
        assert_eq!(
            ffi::instrumentation::vectorlite_test_blob_closes(),
            before_closes
        );
    }

    #[test]
    fn statement_reuse_memory_and_debug_finalize_balance() {
        install_fixture_api();
        let connection = fixture_connection();

        // Ready and Done are the only reusable states: reset restores Ready and
        // clear_bindings then drops every copied or pointer binding.
        let mut statement = connection.prepare("SELECT 1").unwrap();
        assert!(matches!(statement.state, State::Ready));
        assert!(statement.reset().is_ok(), "reset while Ready is accepted");
        assert!(
            statement.clear_bindings().is_ok(),
            "clearing bindings while Ready is accepted"
        );
        assert!(
            statement.bind_i64(1, 7).is_ok(),
            "binding is accepted once reset and cleared"
        );
        assert!(statement.reset().is_ok());
        assert!(statement.clear_bindings().is_ok());
        assert!(
            statement.bind_i64(1, 9).is_ok(),
            "rebinding after a full reuse cycle is accepted"
        );
        statement.state = State::Done;
        assert_eq!(
            statement.bind_i64(1, 11).unwrap_err().code,
            ffi::SQLITE_MISUSE as c_int,
            "bindings are bound only while Ready"
        );
        assert!(statement.reset().is_ok(), "reset while Done is accepted");
        assert!(matches!(statement.state, State::Ready));
        assert!(statement.clear_bindings().is_ok());

        // A partially consumed row or a failed step is never reused.
        for state in [State::Row, State::Failed] {
            statement.state = state;
            assert_eq!(
                statement.reset().unwrap_err().code,
                ffi::SQLITE_MISUSE as c_int
            );
            assert_eq!(
                statement.clear_bindings().unwrap_err().code,
                ffi::SQLITE_MISUSE as c_int
            );
        }
        assert_eq!(
            statement.step().unwrap_err().code,
            ffi::SQLITE_MISUSE as c_int,
            "a Failed statement is never stepped again"
        );

        // A reset failure marks the statement Failed and blocks later reuse.
        statement.state = State::Done;
        RESET_STATUS.with(|status| status.set(ffi::SQLITE_ERROR as c_int));
        let error = statement.reset().unwrap_err();
        RESET_STATUS.with(|status| status.set(ffi::SQLITE_OK as c_int));
        assert_eq!(error.code, ffi::SQLITE_ERROR as c_int);
        assert!(matches!(statement.state, State::Failed));
        assert_eq!(
            statement.reset().unwrap_err().code,
            ffi::SQLITE_MISUSE as c_int
        );
        assert_eq!(
            statement.clear_bindings().unwrap_err().code,
            ffi::SQLITE_MISUSE as c_int
        );

        // clear_bindings propagates its error without consuming Ready.
        let mut clearing = connection.prepare("SELECT 1").unwrap();
        CLEAR_STATUS.with(|status| status.set(ffi::SQLITE_CORRUPT as c_int));
        let error = clearing.clear_bindings().unwrap_err();
        CLEAR_STATUS.with(|status| status.set(ffi::SQLITE_OK as c_int));
        assert_eq!(error.code, ffi::SQLITE_CORRUPT as c_int);
        assert!(matches!(clearing.state, State::Ready));
        assert!(clearing.clear_bindings().is_ok());

        // memory_used: unknown for a consumed statement, and a zero report is
        // normalized to unknown instead of being mistaken for a free reader.
        assert_eq!(fixture_statement().memory_used(), None);
        STATUS_VALUE.with(|value| value.set(4096));
        assert_eq!(clearing.memory_used(), Some(4096));
        assert_eq!(
            STATUS_OP.with(|slot| slot.get()),
            ffi::SQLITE_STMTSTATUS_MEMUSED as c_int
        );
        assert_eq!(STATUS_RESET_FLAG.with(|slot| slot.get()), 0);
        STATUS_VALUE.with(|value| value.set(0));
        assert_eq!(clearing.memory_used(), None);
        STATUS_VALUE.with(|value| value.set(-1));
        assert_eq!(clearing.memory_used(), None);
        STATUS_VALUE.with(|value| value.set(0));

        // Debug instrumentation counts every successful prepare and every
        // finalize exactly once, through both Drop and explicit finish.
        #[cfg(debug_assertions)]
        {
            use crate::ffi::instrumentation;
            instrumentation::vectorlite_test_reset_counters();
            let dropped = connection.prepare("SELECT 1").unwrap();
            drop(dropped);
            let finished = connection.prepare("SELECT 1").unwrap();
            finished.finish().unwrap();
            let mut counts = [u64::MAX; 2];
            // SAFETY: counts is a live local two-slot array that stays writable
            // and uniquely borrowed for this call.
            unsafe { instrumentation::vectorlite_test_read_counters(counts.as_mut_ptr()) };
            assert_eq!(counts, [2, 2], "prepare/finalize balance after close");
        }
    }
}
