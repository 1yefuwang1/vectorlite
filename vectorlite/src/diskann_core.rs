//! Connection-local DiskANN adapter.
#![deny(unsafe_op_in_unsafe_fn)]

use std::cell::Cell;
#[cfg(test)]
use std::collections::HashMap;
use std::future::{ready, Future};
use std::marker::PhantomData;
use std::ptr::NonNull;
use std::rc::Rc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, MutexGuard};
use std::task::{Context as TaskContext, Poll, Waker};
use std::thread::{self, ThreadId};

use diskann::graph::config::{Builder, MaxDegree, PruneKind};
use diskann::graph::glue::{self, FilteredAccessor, HybridPredicate, SearchAccessor};
use diskann::graph::search::{InlineFilterSearch, Knn};
use diskann::graph::DiskANNIndex;
#[cfg(test)]
use diskann::graph::{workingset, AdjacencyList};
use diskann::neighbor::Neighbor;
use diskann::provider::{self, DataProvider, ElementStatus, HasId};
#[cfg(test)]
use diskann::provider::{NeighborAccessor, NeighborAccessorMut};
use diskann::{ANNError, ANNResult};
use diskann_utils::Reborrow;
#[cfg(test)]
use diskann_vector::DistanceFunction;

use crate::core::{RowidSet, SearchResult};
use crate::index_error::IndexError;
use crate::ops;
use crate::vector_space::DistanceType;

#[path = "diskann_core/validated_vector.rs"]
mod validated_vector;
pub(crate) use validated_vector::{StoredVector, ValidatedVector, VectorValidationError};

type StoreResult<T> = Result<T, IndexError>;
pub(crate) type VectorBatchAction<'a> =
    dyn FnMut(usize, u64, Option<u64>, StoredVector<'_>) -> StoreResult<()> + 'a;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum NodeState {
    Live,
    Deleted,
    Frozen,
}

/// No Send/Sync requirement is imposed on the host's SQLite owner. The store
/// checks blob/adjacency lengths before allocating snapshots. Published graphs
/// are immutable; mutable provider methods may reject unsupported operations.
/// Start points identify an explicit frozen node, not a reserved numeric ID.
pub(crate) trait GraphStore {
    fn allocate(&mut self, rowid: u64, vector: &[f32]) -> StoreResult<u64>;
    fn internal_id(&mut self, rowid: u64) -> StoreResult<u64>;
    fn rowid(&mut self, id: u64) -> StoreResult<Option<u64>>;
    fn state(&mut self, id: u64) -> StoreResult<NodeState>;
    fn vector(&mut self, id: u64) -> StoreResult<Vec<f32>>;
    fn mutation_stamp(&mut self) -> Option<u64> {
        None
    }
    fn remaining_vector_visits(&self) -> usize {
        usize::MAX
    }
    /// Synchronously lends one stored vector view to `action`. Only a checked
    /// decoder may issue a proof; generic providers lend unvalidated slices and
    /// core stages their validation outcome until provider cleanup succeeds.
    /// Implementations charge one owner vector visit and complete any SQL
    /// cleanup before returning `Ok`.
    fn with_vector(
        &mut self,
        id: u64,
        action: &mut dyn FnMut(StoredVector<'_>) -> StoreResult<()>,
    ) -> StoreResult<()> {
        let vector = self.vector(id)?;
        action(StoredVector::Unvalidated(&vector))
    }
    /// Fetches up to `ids.len()` distinct stored vector views, charging one owner
    /// vector visit per ID and invoking `action(index, id, rowid, slice)` once
    /// per requested slot. Default calls `rowid` + `with_vector` sequentially.
    fn with_vectors_batch(
        &mut self,
        ids: &[u64],
        need_rowid: bool,
        action: &mut VectorBatchAction<'_>,
    ) -> StoreResult<()> {
        for (index, &id) in ids.iter().enumerate() {
            let rowid = if need_rowid { self.rowid(id)? } else { None };
            self.with_vector(id, &mut |vector| action(index, id, rowid, vector))?;
        }
        Ok(())
    }
    /// Scores up to `ids.len()` stored vectors without lending a vector view.
    ///
    /// This is the quantized/scored alternative to `with_vectors_batch`: a store
    /// that can answer it from its own code slabs returns `Ok(true)` and invokes
    /// `action(index, id, rowid, distance)` once per requested slot in caller
    /// order, charging its own owner budget instead of a core vector lease.
    /// `rowid` is delivered only in `need_rowid` mode, exactly like the batch
    /// vector path. `Ok(false)` means the store cannot score this batch, so the
    /// caller runs the unchanged FP32 `with_vectors_batch` path. A distance and
    /// an FP32 distance must never mix: the caller stages one accepted distance
    /// per slot and rejects any non-finite result before it can influence the
    /// search frontier.
    fn score_vectors_batch(
        &mut self,
        _ids: &[u64],
        _need_rowid: bool,
        _action: &mut dyn FnMut(usize, u64, Option<u64>, f32) -> StoreResult<()>,
    ) -> StoreResult<bool> {
        Ok(false)
    }
    fn neighbors(&mut self, id: u64) -> StoreResult<Vec<u64>>;
    #[cfg(test)]
    fn set_neighbors(&mut self, id: u64, neighbors: &[u64]) -> StoreResult<()>;
    fn mark_delete(&mut self, rowid: u64) -> StoreResult<()>;
    fn start_points(&mut self) -> StoreResult<Vec<u64>>;
    /// Scores one frozen start point without lending its vector view.
    ///
    /// `Ok(Some(distance))` is the store's own score for `id`; the caller charges
    /// exactly the one fetch visit `vector()` would charge and caches the value.
    /// `Ok(None)` keeps the unchanged FP32 start-point read, so a store that does
    /// not score start points pays nothing for this hook. The caller rejects a
    /// non-finite distance before it can seed the search frontier.
    fn start_point_distance(&mut self, _id: u64) -> StoreResult<Option<f32>> {
        Ok(None)
    }
    /// Charge-free instrumentation boundary: `Output::post_process` has begun
    /// resolving supplied candidates. The query adapter uses it to count only
    /// post-processing `rowid()` calls as decision reads; it never changes
    /// visits, charges, or results, and the default is a no-op.
    fn begin_post_process(&mut self) {}
    /// Charge-free instrumentation boundary: `Output::post_process` has ended.
    fn end_post_process(&mut self) {}
}

#[derive(Clone, Debug)]
pub(crate) struct ResourceLimits {
    pub(crate) max_visits: usize,
    /// Simultaneous owned snapshots, including queries and prune vectors.
    pub(crate) max_cached_vectors: usize,
    /// Remaining whole-core workspace after the SQL owner reserves its buffers.
    /// Upfront scratch admission and live vector payload/container leases both
    /// consume this budget; SQLite's own page cache is outside it.
    pub(crate) max_vector_bytes: usize,
}
impl Default for ResourceLimits {
    fn default() -> Self {
        Self {
            max_visits: 100_000,
            max_cached_vectors: 2048,
            max_vector_bytes: 64 * 1024 * 1024,
        }
    }
}
#[derive(Clone, Debug)]
pub(crate) struct GraphConfig {
    pub(crate) dimension: usize,
    pub(crate) distance: DistanceType,
    /// Logical pruned target; physical degree is floor(target * 1.3).
    pub(crate) max_degree: usize,
    pub(crate) construction_l: usize,
    pub(crate) search_l: usize,
    pub(crate) alpha: f32,
    pub(crate) limits: ResourceLimits,
}
fn limit(message: &str) -> IndexError {
    IndexError::with_code(crate::ffi::SQLITE_TOOBIG as i32, message)
}
fn allocation_error() -> IndexError {
    IndexError::with_code(
        crate::ffi::SQLITE_NOMEM as i32,
        "DiskANN snapshot allocation failed",
    )
}
impl GraphConfig {
    fn core_config(&self) -> StoreResult<diskann::graph::Config> {
        let bytes = self
            .dimension
            .checked_mul(4)
            .filter(|_| self.dimension != 0)
            .ok_or_else(|| IndexError::new("invalid DiskANN vector dimension"))?;
        if !matches!(self.distance, DistanceType::L2 | DistanceType::Cosine) {
            return Err(IndexError::new("DiskANN supports only float32 L2/cosine"));
        }
        if !self.alpha.is_finite() || self.alpha < 1.0 {
            return Err(IndexError::new("DiskANN alpha must be finite and >= 1"));
        }
        if self.search_l == 0
            || self.limits.max_visits == 0
            || self.limits.max_cached_vectors == 0
            || self.limits.max_vector_bytes < bytes
            || self.construction_l > self.limits.max_visits
            || self.search_l > self.limits.max_visits
            || self.max_degree > self.limits.max_visits
        {
            return Err(limit("invalid DiskANN resource/search limits"));
        }
        Builder::new_with(
            self.max_degree,
            MaxDegree::default_slack(),
            self.construction_l,
            PruneKind::TriangleInequality,
            |b| {
                b.alpha(self.alpha);
            },
        )
        .build()
        .map_err(|e| IndexError::new(e.to_string()))
    }
    /// Shared workspace bounds for one operation at a physical degree and an
    /// effective search list. Returns the operation scratch bytes together with
    /// the floor (scratch plus the minimum vector payload) that admission compares
    /// against `max_vector_bytes`.
    fn workspace_bounds(
        &self,
        physical_degree: usize,
        search_l: usize,
    ) -> StoreResult<(usize, usize)> {
        // Pinned 0.60: fixed best queue + visited HashSet; insert additionally
        // records visited Neighbors, inline search collects matching Neighbors.
        // Account geometric Vec/hash capacities, their initial degree*L reserve,
        // default750 prune states, and OneHop's degree-squared topology work.
        // Conservative single-operation bounds. No paged/resize APIs are used.
        let search_l = search_l
            .max(self.construction_l)
            .checked_add(1)
            .ok_or_else(|| limit("DiskANN scratch estimate overflow"))?;
        let visits = self
            .limits
            .max_visits
            .checked_add(physical_degree)
            .and_then(|n| n.checked_mul(128));
        let initial = physical_degree
            .checked_mul(search_l)
            .and_then(|n| n.checked_mul(256));
        let topology = physical_degree
            .checked_mul(physical_degree)
            .and_then(|n| n.checked_mul(128));
        let recent_adjacency = physical_degree
            .checked_mul(16)
            .and_then(|n| n.checked_add(std::mem::size_of::<(u64, Option<u64>, Vec<u64>)>() + 128));
        let bytes = visits
            .and_then(|a| initial.and_then(|b| a.checked_add(b)))
            .and_then(|a| topology.and_then(|b| a.checked_add(b)))
            .and_then(|a| recent_adjacency.and_then(|b| a.checked_add(b)))
            .and_then(|a| a.checked_add(750 * 128 + 8192))
            .and_then(|a| a.checked_add(std::mem::size_of::<DistanceCache>()))
            .ok_or_else(|| limit("DiskANN scratch estimate overflow"))?;
        let minimum_vector = self
            .dimension
            .checked_mul(4)
            .and_then(|n| n.checked_add(vector_metadata_bytes()))
            .and_then(|n| n.checked_mul(2))
            .ok_or_else(|| limit("DiskANN vector estimate overflow"))?;
        let floor = bytes
            .checked_add(minimum_vector)
            .ok_or_else(|| limit("DiskANN algorithm scratch exceeds workspace limit"))?;
        Ok((bytes, floor))
    }

    fn scratch_bytes(&self, physical_degree: usize) -> StoreResult<usize> {
        let (bytes, floor) = self.workspace_bounds(physical_degree, self.search_l)?;
        if floor > self.limits.max_vector_bytes {
            return Err(limit("DiskANN algorithm scratch exceeds workspace limit"));
        }
        Ok(bytes)
    }

    /// Whole-core admission floor for one search with the given effective list.
    ///
    /// This is exactly `scratch_bytes(physical_degree) + minimum vector payload`,
    /// the sum the existing scratch admission compares with `max_vector_bytes`.
    /// The caller derives `effective_l` as `override_l.unwrap_or(search_l).max(k)`
    /// and passes it here; the helper only substitutes it into the existing
    /// estimate. The physical degree is derived exactly as operation entry does.
    /// The floor is a value, not an admission decision: the caller composes an
    /// allowance from it, and core still rejects when its copied allowance is
    /// below this floor.
    pub(crate) fn workspace_floor(&self, effective_l: usize) -> StoreResult<usize> {
        let physical_degree = self.core_config()?.max_degree().get();
        Ok(self.workspace_bounds(physical_degree, effective_l)?.1)
    }
    fn validate_vector(&self, vector: &[f32]) -> StoreResult<()> {
        self.validate_stored_vector(StoredVector::Unvalidated(vector))
            .map(|_| ())
    }
    fn validate_stored_vector<'a>(&self, vector: StoredVector<'a>) -> StoreResult<&'a [f32]> {
        vector
            .validate(self.dimension)
            .map_err(|_| IndexError::new("DiskANN vector has wrong dimension or non-finite values"))
    }
}
#[derive(Default)]
struct OperationState {
    fatal: Option<IndexError>,
    incomplete_insertion: bool,
    visits: usize,
    vectors: usize,
    bytes: usize,
    tasks: usize,
    guards: usize,
}
#[derive(Clone)]
struct OperationContext {
    token: u64,
    thread: ThreadId,
    config: GraphConfig,
    physical_degree: usize,
    state: Arc<Mutex<OperationState>>,
}
impl provider::ExecutionContext for OperationContext {
    fn wrap_spawn<F, T>(&self, future: F) -> impl Future<Output = T> + Send + 'static
    where
        F: Future<Output = T> + Send + 'static,
    {
        // Account at construction, not first poll, so an unpolled cancelled
        // task cannot evade the cleanup check. No store pointer crosses tasks.
        self.lock().tasks += 1;
        let lease = TaskLease(self.clone());
        async move {
            let _lease = lease;
            future.await
        }
    }
}
struct TaskLease(OperationContext);
impl Drop for TaskLease {
    fn drop(&mut self) {
        if thread::current().id() != self.0.thread {
            self.0.fail(IndexError::new(
                "DiskANN task destroyed on the wrong thread",
            ));
        }
        let mut state = self.0.lock();
        state.tasks = state.tasks.saturating_sub(1);
    }
}
impl OperationContext {
    fn lock(&self) -> MutexGuard<'_, OperationState> {
        self.state.lock().unwrap_or_else(|e| e.into_inner())
    }
    fn fail(&self, error: IndexError) -> IndexError {
        self.lock()
            .fatal
            .get_or_insert_with(|| error.clone())
            .clone()
    }
    fn check(&self) -> StoreResult<()> {
        if thread::current().id() != self.thread {
            return Err(self.fail(IndexError::new(
                "DiskANN operation used on the wrong thread",
            )));
        }
        {
            let state = self.lock();
            if let Some(error) = state.fatal.clone() {
                return Err(error);
            }
            if state.incomplete_insertion {
                // Stop subsequent provider writes, but do not latch this generic
                // fallback ahead of the original algorithm/task failure.
                return Err(IndexError::new(
                    "DiskANN insertion did not complete; rollback required",
                ));
            }
        }
        if !ACTIVE.with(|active| active.get().is_some_and(|frame| frame.token == self.token)) {
            return Err(self.fail(IndexError::new(
                "expired or mismatched DiskANN operation token",
            )));
        }
        Ok(())
    }
    fn visit(&self) -> StoreResult<()> {
        self.check()?;
        let mut state = self.lock();
        if state.visits >= self.config.limits.max_visits {
            let error = limit("DiskANN visit limit exceeded");
            state.fatal.get_or_insert_with(|| error.clone());
            return Err(error);
        }
        state.visits += 1;
        Ok(())
    }
    /// Charges a batch of visits under one lock, for the batch loop in
    /// `expand_neighbors` only.
    ///
    /// That caller caps a batch at `remaining_visits() / 2` pairs, so
    /// `candidates + misses <= remaining` and a production batch always fits.
    /// The boundary behaviour exists for safety and is tested: it is exactly the
    /// scalar `visit()` loop it replaces. Zero charges nothing (no body ever ran),
    /// and an oversized batch charges the remaining headroom, then latches the
    /// same `DiskANN visit limit exceeded` error, never charging past what the
    /// scalar loop would have charged. Errors keep `check()`'s precedence:
    /// latched fatal, incomplete insertion, expired token, then the limit.
    fn visit_n(&self, count: usize) -> StoreResult<()> {
        // A zero-width batch is the no-op the replaced loop is: it never ran a
        // body, so it neither validated nor charged anything.
        if count == 0 {
            return Ok(());
        }
        if thread::current().id() != self.thread {
            return Err(self.fail(IndexError::new(
                "DiskANN operation used on the wrong thread",
            )));
        }
        // One acquisition for the whole batch: `check()`'s fatal/incomplete/token
        // validation and `visit()`'s capacity test happen under this guard. The
        // `ACTIVE` probe only reads a thread-local, so it cannot deadlock here.
        let mut state = self.lock();
        if let Some(error) = state.fatal.clone() {
            return Err(error);
        }
        if state.incomplete_insertion {
            // Same ordering as `check()`: the generic fallback never latches
            // ahead of the original algorithm/task failure.
            return Err(IndexError::new(
                "DiskANN insertion did not complete; rollback required",
            ));
        }
        if !ACTIVE.with(|active| active.get().is_some_and(|frame| frame.token == self.token)) {
            // `fatal` is known empty here, so latching under the held guard is
            // exactly `fail()`'s latch without a second acquisition.
            let error = IndexError::new("expired or mismatched DiskANN operation token");
            state.fatal.get_or_insert_with(|| error.clone());
            return Err(error);
        }
        let remaining = self.config.limits.max_visits.saturating_sub(state.visits);
        if count > remaining {
            // Charge the headroom the scalar loop charges before its first
            // over-limit `visit()` fails, then latch that same error.
            state.visits += remaining;
            let error = limit("DiskANN visit limit exceeded");
            state.fatal.get_or_insert_with(|| error.clone());
            return Err(error);
        }
        state.visits += count;
        Ok(())
    }
    fn remaining_visits(&self) -> usize {
        self.config
            .limits
            .max_visits
            .saturating_sub(self.lock().visits)
    }
    fn reserve_vector(&self) -> StoreResult<VectorLease> {
        self.check()?;
        let bytes = self.config.dimension * 4 + vector_metadata_bytes();
        let mut state = self.lock();
        if state.vectors >= self.config.limits.max_cached_vectors
            || bytes
                > self
                    .config
                    .limits
                    .max_vector_bytes
                    .saturating_sub(state.bytes)
        {
            let error = limit("DiskANN vector working-set limit exceeded");
            state.fatal.get_or_insert_with(|| error.clone());
            return Err(error);
        }
        state.vectors += 1;
        state.bytes += bytes;
        Ok(VectorLease {
            context: self.clone(),
            bytes,
        })
    }
    fn copy_vector(&self, source: &[f32]) -> StoreResult<OwnedVector> {
        self.config
            .validate_vector(source)
            .map_err(|e| self.fail(e))?;
        let lease = self.reserve_vector()?;
        let mut data = Vec::new();
        data.try_reserve_exact(source.len())
            .map_err(|_| self.fail(allocation_error()))?;
        data.extend_from_slice(source);
        Ok(OwnedVector {
            data,
            _lease: lease,
        })
    }
    #[cfg(test)]
    fn fetch_vector(&self, id: u64) -> StoreResult<OwnedVector> {
        self.visit()?;
        let lease = self.reserve_vector()?;
        let mut data = Vec::new();
        let mut outcome = None;
        with_store(self, |store| {
            store.with_vector(id, &mut |vector| {
                // Copy directly into the leased snapshot, but do not publish a
                // validation/allocation error ahead of SQL statement cleanup.
                outcome = Some(
                    self.config
                        .validate_stored_vector(vector)
                        .and_then(|vector| {
                            data.clear();
                            data.try_reserve_exact(vector.len())
                                .map_err(|_| allocation_error())?;
                            data.extend_from_slice(vector);
                            Ok(())
                        }),
                );
                Ok(())
            })
        })?;
        self.check()?;
        outcome
            .ok_or_else(|| IndexError::new("DiskANN vector callback did not run"))
            .and_then(|value| value)
            .map_err(|error| self.fail(error))?;
        Ok(OwnedVector {
            data,
            _lease: lease,
        })
    }
    fn neighbors(&self, id: u64) -> StoreResult<Vec<u64>> {
        let neighbors = with_store(self, |store| store.neighbors(id))?;
        if neighbors.len() > self.physical_degree
            || neighbors
                .iter()
                .enumerate()
                .any(|(i, id)| neighbors[..i].contains(id))
        {
            return Err(self.fail(IndexError::new("corrupt DiskANN adjacency list")));
        }
        Ok(neighbors)
    }
}
struct VectorLease {
    context: OperationContext,
    bytes: usize,
}
impl Drop for VectorLease {
    fn drop(&mut self) {
        let mut state = self.context.lock();
        state.vectors = state.vectors.saturating_sub(1);
        state.bytes = state.bytes.saturating_sub(self.bytes);
    }
}
struct OwnedVector {
    data: Vec<f32>,
    _lease: VectorLease,
}
fn vector_metadata_bytes() -> usize {
    // Allow up to four hash buckets per live item (rounding/load factor),
    // inline OwnedVector/lease/context storage, and allocator metadata.
    std::mem::size_of::<OwnedVector>() * 4 + 128
}
impl<'a> Reborrow<'a> for OwnedVector {
    type Target = &'a [f32];
    fn reborrow(&'a self) -> Self::Target {
        &self.data
    }
}
struct StoreSlot<'a> {
    store: &'a mut dyn GraphStore,
}
#[derive(Clone, Copy)]
struct ActiveStore {
    token: u64,
    pointer: NonNull<()>,
    busy: bool,
}
thread_local! { static ACTIVE: Cell<Option<ActiveStore>> = const { Cell::new(None) }; }
static NEXT_TOKEN: AtomicU64 = AtomicU64::new(1);
/// Lifetime retains the exclusive stack-slot borrow until TLS removal;
/// Rc's marker makes the lease !Send/!Sync. Tokens never contain its pointer.
struct StoreScope<'slot> {
    context: OperationContext,
    _slot: PhantomData<&'slot mut ()>,
    _local: PhantomData<Rc<()>>,
}
impl<'slot> StoreScope<'slot> {
    fn enter(
        slot: &'slot mut StoreSlot<'_>,
        config: &GraphConfig,
        physical_degree: usize,
    ) -> StoreResult<Self> {
        let reserved_bytes = config.scratch_bytes(physical_degree)?;
        let token = NEXT_TOKEN
            .try_update(Ordering::Relaxed, Ordering::Relaxed, |n| n.checked_add(1))
            .map_err(|_| IndexError::new("DiskANN operation token exhausted"))?;
        let context = OperationContext {
            token,
            thread: thread::current().id(),
            config: config.clone(),
            physical_degree,
            state: Arc::new(Mutex::new(OperationState {
                bytes: reserved_bytes,
                ..OperationState::default()
            })),
        };
        ACTIVE.with(|active| {
            if active.get().is_some() {
                return Err(IndexError::new("nested DiskANN operation is not supported"));
            }
            active.set(Some(ActiveStore {
                token,
                pointer: NonNull::from(slot).cast(),
                busy: false,
            }));
            Ok(())
        })?;
        Ok(Self {
            context,
            _slot: PhantomData,
            _local: PhantomData,
        })
    }
}
impl Drop for StoreScope<'_> {
    fn drop(&mut self) {
        ACTIVE.with(|active| {
            if active.get().is_some_and(|a| a.token == self.context.token) {
                active.set(None);
            }
        });
    }
}
struct BusyScope(u64);
impl Drop for BusyScope {
    fn drop(&mut self) {
        ACTIVE.with(|active| {
            if let Some(mut a) = active.get().filter(|a| a.token == self.0) {
                a.busy = false;
                active.set(Some(a));
            }
        });
    }
}
fn with_store<T>(
    context: &OperationContext,
    f: impl FnOnce(&mut dyn GraphStore) -> StoreResult<T>,
) -> StoreResult<T> {
    context.check()?;
    let pointer = ACTIVE
        .with(|active| {
            let mut frame = active
                .get()
                .filter(|a| a.token == context.token)
                .ok_or_else(|| IndexError::new("expired or mismatched DiskANN operation token"))?;
            if frame.busy {
                return Err(IndexError::new("reentrant DiskANN store access"));
            }
            frame.busy = true;
            active.set(Some(frame));
            Ok(frame.pointer)
        })
        .map_err(|e| context.fail(e))?;
    let _busy = BusyScope(context.token);
    // SAFETY: StoreScope borrows the live stack slot exclusively and prevents
    // movement until TLS removal. Exact token and callback thread were checked;
    // busy excludes recursive mutable aliases. No other code touches slot/store
    // during this closure, and no borrowed data can escape the closure bound.
    let slot = unsafe { &mut *pointer.cast::<StoreSlot<'_>>().as_ptr() };
    f(slot.store).map_err(|e| context.fail(e))
}
fn drive<F: Future>(future: F) -> StoreResult<F::Output> {
    let mut context = TaskContext::from_waker(Waker::noop());
    let mut future = std::pin::pin!(future);
    match future.as_mut().poll(&mut context) {
        Poll::Ready(value) => Ok(value),
        Poll::Pending => Err(IndexError::new(
            "DiskANN single-operation future unexpectedly suspended",
        )),
    }
}
fn operation<T>(
    store: &mut dyn GraphStore,
    config: &GraphConfig,
    f: impl FnOnce(&DiskANNIndex<Provider>, &OperationContext) -> StoreResult<T>,
) -> StoreResult<T> {
    let core_config = config.core_config()?;
    let physical_degree = core_config.max_degree().get();
    let mut slot = StoreSlot { store };
    let scope = StoreScope::enter(&mut slot, config, physical_degree)?;
    let index = DiskANNIndex::new(core_config, Provider, None);
    let result = f(&index, &scope.context);
    drop(index);
    finish_operation(&scope.context, result)
}
fn finish_operation<T>(context: &OperationContext, result: StoreResult<T>) -> StoreResult<T> {
    let state = context.lock();
    if let Some(error) = state.fatal.clone() {
        return Err(error);
    }
    let result = result?;
    if state.incomplete_insertion {
        return Err(IndexError::new(
            "DiskANN insertion did not complete; rollback required",
        ));
    }
    Ok(result)
}
fn ann(error: IndexError) -> ANNError {
    ANNError::message(error.to_string())
}
fn index_error(error: ANNError) -> IndexError {
    IndexError::new(error.to_string())
}
struct Provider;
struct InsertGuard {
    context: OperationContext,
    id: u64,
    complete: bool,
}
impl Drop for InsertGuard {
    fn drop(&mut self) {
        if thread::current().id() != self.context.thread {
            self.context.fail(IndexError::new(
                "DiskANN guard destroyed on the wrong thread",
            ));
        }
        {
            let mut state = self.context.lock();
            state.guards = state.guards.saturating_sub(1);
        }
        if !self.complete {
            // Defer this fallback until the real algorithm/SQL error is known.
            // Guard destruction must not mask the first pure upstream failure.
            self.context.lock().incomplete_insertion = true;
        }
    }
}
impl provider::Guard for InsertGuard {
    type Id = u64;
    fn id(&self) -> u64 {
        self.id
    }
    fn complete(mut self) -> impl Future<Output = ()> + Send {
        // Completion cannot return errors in the upstream trait; keep scope
        // violations fatal in the shared operation state instead.
        let _ = self.context.check();
        self.complete = true;
        ready(())
    }
}
impl DataProvider for Provider {
    type Context = OperationContext;
    type InternalId = u64;
    type ExternalId = u64;
    type Error = ANNError;
    type Guard = InsertGuard;
    fn to_internal_id(&self, context: &OperationContext, id: &u64) -> ANNResult<u64> {
        with_store(context, |store| store.internal_id(*id)).map_err(ann)
    }
    fn to_external_id(&self, context: &OperationContext, id: u64) -> ANNResult<u64> {
        with_store(context, |store| store.rowid(id))
            .map_err(ann)?
            .ok_or_else(|| ANNError::message("node has no live rowid"))
    }
}
impl provider::SetElement<&[f32]> for Provider {
    type SetError = ANNError;
    fn set_element(
        &self,
        context: &OperationContext,
        rowid: &u64,
        vector: &[f32],
    ) -> impl Future<Output = ANNResult<InsertGuard>> + Send {
        ready(
            with_store(context, |store| store.allocate(*rowid, vector))
                .map(|id| {
                    context.lock().guards += 1;
                    InsertGuard {
                        context: context.clone(),
                        id,
                        complete: false,
                    }
                })
                .map_err(ann),
        )
    }
}
impl provider::Delete for Provider {
    fn delete(
        &self,
        context: &OperationContext,
        rowid: &u64,
    ) -> impl Future<Output = ANNResult<()>> + Send {
        ready(with_store(context, |store| store.mark_delete(*rowid)).map_err(ann))
    }
    fn release(
        &self,
        context: &OperationContext,
        _: u64,
    ) -> impl Future<Output = ANNResult<()>> + Send {
        ready(context.check().map_err(ann))
    }
    fn status_by_internal_id(
        &self,
        context: &OperationContext,
        id: u64,
    ) -> impl Future<Output = ANNResult<ElementStatus>> + Send {
        ready(
            with_store(context, |store| store.state(id))
                .map(|state| match state {
                    NodeState::Deleted => ElementStatus::Deleted,
                    NodeState::Live | NodeState::Frozen => ElementStatus::Valid,
                })
                .map_err(ann),
        )
    }
    fn status_by_external_id(
        &self,
        context: &OperationContext,
        rowid: &u64,
    ) -> impl Future<Output = ANNResult<ElementStatus>> + Send {
        ready(
            with_store(context, |store| {
                let id = store.internal_id(*rowid)?;
                store.state(id)
            })
            .map(|state| {
                if state == NodeState::Deleted {
                    ElementStatus::Deleted
                } else {
                    ElementStatus::Valid
                }
            })
            .map_err(ann),
        )
    }
}
fn pure_distance(distance: DistanceType, a: &[f32], b: &[f32]) -> StoreResult<f32> {
    let value = match distance {
        DistanceType::L2 => ops::l2_sq_f32(a, b),
        DistanceType::Cosine | DistanceType::InnerProduct => ops::ip_dist_f32(a, b),
    };
    if value.is_finite() {
        Ok(value)
    } else {
        Err(IndexError::new("non-finite DiskANN distance"))
    }
}

#[cfg(test)]
#[derive(Clone)]
struct Computer(OperationContext);
#[cfg(test)]
impl DistanceFunction<&[f32], &[f32], f32> for Computer {
    fn evaluate_similarity(&self, a: &[f32], b: &[f32]) -> f32 {
        if self.0.check().is_err() {
            return f32::MAX;
        }
        match pure_distance(self.0.config.distance, a, b) {
            Ok(distance) => distance,
            Err(error) => {
                self.0.fail(error);
                // The trait cannot fail. Keep numerics defined and abort via latch.
                f32::MAX
            }
        }
    }
}
const SEARCH_CACHE_ENTRIES: usize = 31;
#[derive(Clone, Copy, Default)]
struct DistanceEntry {
    id: u64,
    distance: f32,
}
#[derive(Clone, Default)]
struct DistanceCache {
    entries: [DistanceEntry; SEARCH_CACHE_ENTRIES],
    len: usize,
    stamp: Option<u64>,
}
impl DistanceCache {
    fn synchronize(&mut self, stamp: Option<u64>) {
        if stamp.is_none() || self.stamp != stamp {
            self.len = 0;
        }
        self.stamp = stamp;
    }
    fn get(&self, id: u64) -> Option<f32> {
        self.entries[..self.len]
            .iter()
            .find(|entry| entry.id == id)
            .map(|entry| entry.distance)
    }
    fn insert(&mut self, id: u64, distance: f32, cap: usize) {
        if self.stamp.is_none() || cap == 0 {
            self.len = 0;
            return;
        }
        if self.len >= cap.min(SEARCH_CACHE_ENTRIES) {
            self.len = 0;
        }
        self.entries[self.len] = DistanceEntry { id, distance };
        self.len += 1;
    }
}

/// Shared width of one expansion batch. The core's stack staging arrays and the
/// published query adapter's stack `hints` must not disagree about the widest
/// batch, so the bound is defined once and imported rather than repeated.
pub(crate) const EXPAND_BATCH_MAX: usize = 32;
struct Accessor<'a> {
    context: OperationContext,
    query: OwnedVector,
    starts: Vec<u64>,
    filter: Option<&'a RowidSet>,
    cache: DistanceCache,
}
impl<'a> Accessor<'a> {
    fn new(
        context: &OperationContext,
        query: &[f32],
        filter: Option<&'a RowidSet>,
    ) -> ANNResult<Self> {
        let starts = with_store(context, |store| store.start_points()).map_err(ann)?;
        if starts.len() > 1 {
            return Err(ann(
                context.fail(IndexError::new("invalid frozen DiskANN entry point"))
            ));
        }
        if let Some(&root) = starts.first() {
            let state = with_store(context, |store| store.state(root)).map_err(ann)?;
            if state != NodeState::Frozen {
                return Err(ann(
                    context.fail(IndexError::new("invalid frozen DiskANN entry point"))
                ));
            }
        }
        let query = context.copy_vector(query).map_err(ann)?;
        Ok(Self {
            context: context.clone(),
            query,
            starts,
            filter,
            cache: DistanceCache::default(),
        })
    }
    fn cache_cap(&self) -> usize {
        self.context
            .config
            .limits
            .max_cached_vectors
            .min(32)
            .saturating_sub(1)
    }
    fn classify(&self, id: u64, rowid: Option<u64>) -> glue::Decision<u64> {
        if rowid.is_some_and(|rowid| self.filter.is_none_or(|filter| filter.contains(&rowid))) {
            glue::Decision::accept(id)
        } else {
            glue::Decision::reject(id)
        }
    }
    fn distance(&mut self, id: u64) -> ANNResult<f32> {
        let stamp = with_store(&self.context, |store| Ok(store.mutation_stamp())).map_err(ann)?;
        self.cache.synchronize(stamp);
        if let Some(distance) = self.cache.get(id) {
            self.context.check().map_err(ann)?;
            return Ok(distance);
        }
        let cap = self.cache_cap();
        self.context.visit().map_err(ann)?;
        let _lease = self.context.reserve_vector().map_err(ann)?;
        let mut outcome = None;
        with_store(&self.context, |store| {
            store.with_vector(id, &mut |vector| {
                // Stage pure math outcome until SQL statement cleanup finishes.
                outcome = Some(self.context.config.validate_stored_vector(vector).and_then(
                    |vector| pure_distance(self.context.config.distance, &self.query.data, vector),
                ));
                Ok(())
            })
        })
        .map_err(ann)?;
        self.context.check().map_err(ann)?;
        let distance = outcome
            .ok_or_else(|| IndexError::new("DiskANN vector callback did not run"))
            .and_then(|value| value)
            .map_err(|error| ann(self.context.fail(error)))?;
        self.cache.insert(id, distance, cap);
        Ok(distance)
    }
    /// Asks the store to score one candidate for the `max_width <= 1` path.
    ///
    /// `Ok(Some((rowid, distance)))` means the store answered in caller order;
    /// the caller charges the single fetch visit itself so accounted visits stay
    /// identical to the FP32 path. `Ok(None)` keeps the unchanged FP32 read, and
    /// a non-finite or missing score fails closed through the operation latch.
    fn score_one(&mut self, id: u64, need_rowid: bool) -> ANNResult<Option<(Option<u64>, f32)>> {
        let mut slot = None;
        let handled = with_store(&self.context, |store| {
            store.score_vectors_batch(&[id], need_rowid, &mut |_, _, rowid, distance| {
                slot = Some((rowid, distance));
                Ok(())
            })
        })
        .map_err(ann)?;
        if !handled {
            return Ok(None);
        }
        let (rowid, distance) = slot.ok_or_else(|| {
            ann(self
                .context
                .fail(IndexError::new("DiskANN scalar score callback did not run")))
        })?;
        if !distance.is_finite() {
            return Err(ann(self
                .context
                .fail(IndexError::new("DiskANN non-finite query distance"))));
        }
        Ok(Some((rowid, distance)))
    }
    /// Scores one frozen start point through the store's optional hook.
    ///
    /// A store-answered score charges exactly the one fetch visit `distance()`
    /// charges for a cache miss and fills the cache identically, so start-point
    /// visit accounting cannot drift. `Ok(None)` keeps the unchanged FP32 read,
    /// including its own cache consult and visit charge.
    fn start_distance(&mut self, id: u64) -> ANNResult<f32> {
        let stamp = with_store(&self.context, |store| Ok(store.mutation_stamp())).map_err(ann)?;
        self.cache.synchronize(stamp);
        if let Some(distance) = self.cache.get(id) {
            self.context.check().map_err(ann)?;
            return Ok(distance);
        }
        let scored =
            with_store(&self.context, |store| store.start_point_distance(id)).map_err(ann)?;
        let Some(distance) = scored else {
            return self.distance(id);
        };
        if !distance.is_finite() {
            return Err(ann(self
                .context
                .fail(IndexError::new("DiskANN non-finite query distance"))));
        }
        self.context.check().map_err(ann)?;
        // The single fetch visit `distance()` charges for this cache miss.
        self.context.visit().map_err(ann)?;
        let cap = self.cache_cap();
        self.cache.insert(id, distance, cap);
        Ok(distance)
    }
    fn decision(&self, id: u64) -> ANNResult<glue::Decision<u64>> {
        let rowid = with_store(&self.context, |store| store.rowid(id)).map_err(ann)?;
        Ok(self.classify(id, rowid))
    }
    fn expand_neighbors<P, F>(
        &mut self,
        neighbors: &[u64],
        need_rowid: bool,
        mut predicate: P,
        mut callback: F,
    ) -> ANNResult<()>
    where
        P: FnMut(u64) -> bool,
        F: FnMut(u64, Option<u64>, f32),
    {
        let mut cursor = 0;
        while cursor < neighbors.len() {
            // Bound batch width so core visit charges (2 per miss: 1 expand + 1 fetch)
            // and owner vector-visit charges never overshoot a tight max_visits
            // boundary before reporting SQLITE_TOOBIG.
            let (max_width, stamp) = with_store(&self.context, |store| {
                let core_pairs = self.context.remaining_visits() / 2;
                let owner = store.remaining_vector_visits();
                Ok((
                    core_pairs.min(owner).min(EXPAND_BATCH_MAX),
                    store.mutation_stamp(),
                ))
            })
            .map_err(ann)?;
            self.cache.synchronize(stamp);
            let cap = self.cache_cap();

            if max_width <= 1 {
                let neighbor = neighbors[cursor];
                cursor += 1;
                if predicate(neighbor) {
                    // One expansion visit per candidate, exactly like the batch
                    // path. A cache hit then costs no fetch visit, matching
                    // `distance()` on a cached id; a store-answered score costs
                    // exactly the one fetch visit `distance()` charges.
                    self.context.visit().map_err(ann)?;
                    if let Some(distance) = self.cache.get(neighbor) {
                        let rowid = if need_rowid {
                            with_store(&self.context, |store| store.rowid(neighbor)).map_err(ann)?
                        } else {
                            None
                        };
                        callback(neighbor, rowid, distance);
                        continue;
                    }
                    if let Some((rowid, distance)) = self.score_one(neighbor, need_rowid)? {
                        self.context.visit().map_err(ann)?;
                        self.cache.insert(neighbor, distance, cap);
                        callback(neighbor, rowid, distance);
                        continue;
                    }
                    // The store cannot score this candidate, so `distance()`
                    // charges its own fetch visit and fills the cache exactly as
                    // before: no visit is charged twice on this path.
                    let rowid = if need_rowid {
                        with_store(&self.context, |store| store.rowid(neighbor)).map_err(ann)?
                    } else {
                        None
                    };
                    let distance = self.distance(neighbor)?;
                    callback(neighbor, rowid, distance);
                }
                continue;
            }

            let mut candidate_ids = [0u64; EXPAND_BATCH_MAX];
            let mut cached_hit = [None; EXPAND_BATCH_MAX];
            let mut miss_ids = [0u64; EXPAND_BATCH_MAX];
            let mut cand_count = 0usize;
            let mut miss_count = 0usize;
            // Simulate exact sequential DistanceCache state (including clear-on-full
            // boundaries) across this batch so cache hits, fetch visit charges, and
            // post-batch cache contents match sequential scalar evaluation 1-for-1.
            //
            // An inert cache needs no simulation: `synchronize(None)` has just
            // cleared it and `insert` early-returns, so the clone could never
            // report a hit — sequential evaluation would treat every candidate as a
            // miss too. Skipping both the clone and the per-candidate scan is
            // therefore exactly the all-miss batch below, and every concrete
            // `self.cache.insert` after scoring is the same no-op it is today.
            let mut sim_cache = if stamp.is_some() {
                Some(self.cache.clone())
            } else {
                None
            };

            while cursor < neighbors.len() && cand_count < max_width {
                let neighbor = neighbors[cursor];
                cursor += 1;
                if predicate(neighbor) {
                    candidate_ids[cand_count] = neighbor;
                    let simulated = match sim_cache.as_mut() {
                        Some(sim_cache) => {
                            if let Some(dist) = sim_cache.get(neighbor) {
                                // Negative NaN sentinel marks an intra-batch hit on an
                                // earlier miss in this same batch (distance not yet
                                // computed, but still a sequential cache hit charging
                                // 0 fetch visits).
                                if dist.is_nan() {
                                    cached_hit[cand_count] = Some(f32::NAN);
                                } else {
                                    cached_hit[cand_count] = Some(dist);
                                }
                                true
                            } else {
                                sim_cache.insert(neighbor, f32::NAN, cap);
                                false
                            }
                        }
                        None => false,
                    };
                    if !simulated {
                        miss_ids[miss_count] = neighbor;
                        miss_count += 1;
                    }
                    cand_count += 1;
                }
            }
            if cand_count == 0 {
                break;
            }

            // Every candidate charges 1 expansion visit; each sequential cache
            // miss additionally charges 1 fetch visit. Charged as one batch under
            // a single lock: `max_width` bounds the batch at
            // `remaining_visits() / 2` pairs, so it always fits.
            let total_visits = cand_count + miss_count;
            self.context.visit_n(total_visits).map_err(ann)?;

            let mut staged: [Option<(Option<u64>, StoreResult<f32>)>; EXPAND_BATCH_MAX] =
                std::array::from_fn(|_| None);
            if miss_count > 0 {
                // A store with its own scorer answers the whole batch without
                // lending vectors, so it is charged by its own owner budget and
                // takes no core vector lease. `Ok(false)` runs the unchanged FP32
                // batch path below, lease included.
                let handled = with_store(&self.context, |store| {
                    store.score_vectors_batch(
                        &miss_ids[..miss_count],
                        need_rowid,
                        &mut |index, _id, rowid, distance| {
                            // Stage the accepted distance per slot; a non-finite
                            // score can then never reach the frontier.
                            staged[index] = Some((
                                rowid,
                                if distance.is_finite() {
                                    Ok(distance)
                                } else {
                                    Err(IndexError::new("DiskANN non-finite query distance"))
                                },
                            ));
                            Ok(())
                        },
                    )
                })
                .map_err(ann)?;
                if !handled {
                    let _lease = self.context.reserve_vector().map_err(ann)?;
                    with_store(&self.context, |store| {
                        store.with_vectors_batch(
                            &miss_ids[..miss_count],
                            need_rowid,
                            &mut |index, _id, rowid, vector| {
                                let res =
                                    self.context.config.validate_stored_vector(vector).and_then(
                                        |vector| {
                                            pure_distance(
                                                self.context.config.distance,
                                                &self.query.data,
                                                vector,
                                            )
                                        },
                                    );
                                staged[index] = Some((rowid, res));
                                Ok(())
                            },
                        )
                    })
                    .map_err(ann)?;
                }
            }
            self.context.check().map_err(ann)?;

            let mut miss_cursor = 0usize;
            for c in 0..cand_count {
                let neighbor = candidate_ids[c];
                if let Some(hit_dist) = cached_hit[c] {
                    let distance = if hit_dist.is_nan() {
                        self.cache.get(neighbor).ok_or_else(|| {
                            ann(self.context.fail(IndexError::new(
                                "DiskANN simulated intra-batch distance hit missing",
                            )))
                        })?
                    } else {
                        hit_dist
                    };
                    let rowid = if need_rowid {
                        with_store(&self.context, |store| store.rowid(neighbor)).map_err(ann)?
                    } else {
                        None
                    };
                    callback(neighbor, rowid, distance);
                } else {
                    let m = miss_cursor;
                    miss_cursor += 1;
                    let (rowid, res) = staged[m].take().ok_or_else(|| {
                        ann(self
                            .context
                            .fail(IndexError::new("DiskANN batch vector callback missed slot")))
                    })?;
                    let distance = res.map_err(|error| ann(self.context.fail(error)))?;
                    self.cache.insert(miss_ids[m], distance, cap);
                    callback(neighbor, rowid, distance);
                }
            }
        }
        Ok(())
    }
    fn expand<I, P, F>(&mut self, ids: I, mut predicate: P, mut callback: F) -> ANNResult<()>
    where
        I: Iterator<Item = u64>,
        P: HybridPredicate<u64>,
        F: FnMut(u64, f32),
    {
        for id in ids {
            let neighbors = self.context.neighbors(id).map_err(ann)?;
            self.expand_neighbors(
                &neighbors,
                false,
                |neighbor| predicate.eval_mut(&neighbor),
                |neighbor, _, distance| callback(neighbor, distance),
            )?;
        }
        Ok(())
    }
}
impl HasId for Accessor<'_> {
    type Id = u64;
}
impl SearchAccessor for Accessor<'_> {
    fn starting_points(&self) -> impl Future<Output = ANNResult<Vec<u64>>> + Send {
        ready(Ok(self.starts.clone()))
    }
    fn start_point_distances<F>(
        &mut self,
        mut callback: F,
    ) -> impl Future<Output = ANNResult<()>> + Send
    where
        F: FnMut(u64, f32) + Send,
    {
        ready((|| {
            for id in self.starts.clone() {
                self.context.visit().map_err(ann)?;
                callback(id, self.start_distance(id)?);
            }
            Ok(())
        })())
    }
    fn expand_beam<I, P, F>(
        &mut self,
        ids: I,
        predicate: P,
        callback: F,
    ) -> impl Future<Output = ANNResult<()>> + Send
    where
        I: Iterator<Item = u64> + Send,
        P: HybridPredicate<u64> + Send + Sync,
        F: FnMut(u64, f32) + Send,
    {
        ready(self.expand(ids, predicate, callback))
    }
}
impl FilteredAccessor for Accessor<'_> {
    fn start_point_distances<F>(
        &mut self,
        mut callback: F,
    ) -> impl Future<Output = ANNResult<()>> + Send
    where
        F: FnMut(glue::Decision<u64>, f32) + Send,
    {
        ready((|| {
            for id in self.starts.clone() {
                self.context.visit().map_err(ann)?;
                callback(self.decision(id)?, self.start_distance(id)?);
            }
            Ok(())
        })())
    }
    fn num_starting_points(&self) -> impl Future<Output = ANNResult<usize>> + Send {
        ready(Ok(self.starts.len()))
    }
    fn expand_beam_filtered<I, P, F>(
        &mut self,
        ids: I,
        mut predicate: P,
        mut callback: F,
    ) -> impl Future<Output = ANNResult<()>> + Send
    where
        I: Iterator<Item = u64> + Send,
        P: HybridPredicate<u64> + Send + Sync,
        F: FnMut(glue::Decision<u64>, f32) + Send,
    {
        ready((|| {
            for id in ids {
                let neighbors = self.context.neighbors(id).map_err(ann)?;
                let filter = self.filter;
                self.expand_neighbors(
                    &neighbors,
                    true,
                    |neighbor| predicate.eval_mut(&neighbor),
                    |neighbor, rowid, distance| {
                        let decision = if rowid
                            .is_some_and(|rowid| filter.is_none_or(|set| set.contains(&rowid)))
                        {
                            glue::Decision::accept(neighbor)
                        } else {
                            glue::Decision::reject(neighbor)
                        };
                        callback(decision, distance);
                    },
                )?;
            }
            Ok(())
        })())
    }
    fn expand_beam_accept_only<I, P, F>(
        &mut self,
        ids: I,
        mut predicate: P,
        mut callback: F,
    ) -> impl Future<Output = ANNResult<()>> + Send
    where
        I: Iterator<Item = u64> + Send,
        P: glue::Predicate<u64> + glue::PredicateMut<glue::Accept<u64>> + Send + Sync,
        F: FnMut(glue::Accept<u64>, f32) + Send,
    {
        ready((|| {
            for id in ids {
                for neighbor in self.context.neighbors(id).map_err(ann)? {
                    if predicate.eval(&neighbor) {
                        if let glue::Decision::Accept(accept) = self.decision(neighbor)? {
                            if predicate.eval_mut(&accept) {
                                self.context.visit().map_err(ann)?;
                                callback(accept, self.distance(neighbor)?);
                            }
                        }
                    }
                }
            }
            Ok(())
        })())
    }
}
#[cfg(test)]
struct RecentNeighbors {
    id: u64,
    stamp: Option<u64>,
    raw: Vec<u64>,
}
#[cfg(test)]
struct PruneAccessor {
    context: OperationContext,
    vectors: HashMap<u64, OwnedVector>,
    recent: Option<RecentNeighbors>,
}
#[cfg(test)]
struct VectorView<'a>(&'a HashMap<u64, OwnedVector>);
#[cfg(test)]
impl workingset::View<u64> for VectorView<'_> {
    type ElementRef<'a> = &'a [f32];
    type Element<'a>
        = &'a [f32]
    where
        Self: 'a;
    fn get(&self, id: u64) -> Option<Self::Element<'_>> {
        self.0.get(&id).map(|v| v.data.as_slice())
    }
}
#[cfg(test)]
impl HasId for PruneAccessor {
    type Id = u64;
}
#[cfg(test)]
impl NeighborAccessor for PruneAccessor {
    fn get_neighbors(
        &mut self,
        id: u64,
        neighbors: &mut AdjacencyList<u64>,
    ) -> impl Future<Output = ANNResult<()>> + Send {
        ready(
            (|| {
                self.recent = None;
                let raw = self.context.neighbors(id)?;
                // Preserve raw storage order for a subsequent `append_vector`
                // while still sorting the generic `AdjacencyList` output.
                neighbors.overwrite_trusted(&raw);
                neighbors.sort();
                let stamp = with_store(&self.context, |store| Ok(store.mutation_stamp()))?;
                self.recent = Some(RecentNeighbors { id, stamp, raw });
                Ok(())
            })()
            .map_err(ann),
        )
    }
}
#[cfg(test)]
impl NeighborAccessorMut for PruneAccessor {
    fn set_neighbors(
        &mut self,
        id: u64,
        neighbors: &[u64],
    ) -> impl Future<Output = ANNResult<()>> + Send {
        self.recent = None;
        let result = if neighbors.len() > self.context.physical_degree {
            Err(self
                .context
                .fail(limit("DiskANN adjacency exceeds physical degree")))
        } else {
            with_store(&self.context, |store| store.set_neighbors(id, neighbors))
        };
        ready(result.map_err(ann))
    }
    fn append_vector(
        &mut self,
        id: u64,
        neighbors: &[u64],
    ) -> impl Future<Output = ANNResult<()>> + Send {
        ready(
            (|| {
                let stamp = with_store(&self.context, |store| Ok(store.mutation_stamp()))?;
                let mut current = match self.recent.take() {
                    Some(recent) if stamp.is_some() && recent.id == id && recent.stamp == stamp => {
                        recent.raw
                    }
                    _ => self.context.neighbors(id)?,
                };
                for neighbor in neighbors {
                    if !current.contains(neighbor) {
                        if current.len() == self.context.physical_degree {
                            return Err(self
                                .context
                                .fail(limit("DiskANN append exceeds physical degree")));
                        }
                        current
                            .try_reserve(1)
                            .map_err(|_| self.context.fail(allocation_error()))?;
                        current.push(*neighbor);
                    }
                }
                with_store(&self.context, |store| store.set_neighbors(id, &current))
            })()
            .map_err(ann),
        )
    }
}
#[cfg(test)]
const PRUNE_BATCH_MAX: usize = 32;
#[cfg(test)]
impl PruneAccessor {
    fn fill_batch<I>(&mut self, mut ids: I) -> StoreResult<()>
    where
        I: ExactSizeIterator<Item = u64> + Clone,
    {
        // Do not retain empty buckets after dropping payload/metadata leases.
        self.vectors = HashMap::new();
        loop {
            let max_width = with_store(&self.context, |store| {
                Ok(self
                    .context
                    .remaining_visits()
                    .min(store.remaining_vector_visits())
                    .clamp(1, PRUNE_BATCH_MAX))
            })?;
            let mut batch_ids = [0u64; PRUNE_BATCH_MAX];
            let mut count = 0;
            while count < max_width {
                let Some(id) = ids.next() else {
                    break;
                };
                if !self.vectors.contains_key(&id) && !batch_ids[..count].contains(&id) {
                    batch_ids[count] = id;
                    count += 1;
                }
            }
            if count == 0 {
                break;
            }
            if count == 1 {
                let id = batch_ids[0];
                let value = self.context.fetch_vector(id)?;
                self.vectors
                    .try_reserve(1)
                    .map_err(|_| self.context.fail(allocation_error()))?;
                self.vectors.insert(id, value);
                continue;
            }
            let mut slots: [Option<OwnedVector>; PRUNE_BATCH_MAX] = std::array::from_fn(|_| None);
            for slot in slots.iter_mut().take(count) {
                self.context.visit()?;
                let lease = self.context.reserve_vector()?;
                let mut data = Vec::new();
                data.try_reserve_exact(self.context.config.dimension)
                    .map_err(|_| self.context.fail(allocation_error()))?;
                *slot = Some(OwnedVector {
                    data,
                    _lease: lease,
                });
            }
            self.vectors
                .try_reserve(count)
                .map_err(|_| self.context.fail(allocation_error()))?;
            let mut staged_error: Option<IndexError> = None;
            with_store(&self.context, |store| {
                store.with_vectors_batch(
                    &batch_ids[..count],
                    false,
                    &mut |index, _id, _rowid, vector| {
                        let vector = match self.context.config.validate_stored_vector(vector) {
                            Ok(vector) => vector,
                            Err(error) => {
                                if staged_error.is_none() {
                                    staged_error = Some(error);
                                }
                                return Ok(());
                            }
                        };
                        if let Some(slot) = &mut slots[index] {
                            slot.data.clear();
                            slot.data.extend_from_slice(vector);
                        }
                        Ok(())
                    },
                )
            })?;
            self.context.check()?;
            if let Some(error) = staged_error {
                return Err(self.context.fail(error));
            }
            for index in 0..count {
                let vector = slots[index].take().ok_or_else(|| {
                    self.context
                        .fail(IndexError::new("DiskANN prune batch vector slot missing"))
                })?;
                if vector.data.len() != self.context.config.dimension {
                    return Err(self
                        .context
                        .fail(IndexError::new("DiskANN prune batch callback missed slot")));
                }
                self.vectors.insert(batch_ids[index], vector);
            }
        }
        Ok(())
    }
}
#[cfg(test)]
impl glue::PruneAccessor for PruneAccessor {
    type Neighbors<'a> = provider::Neighbors<'a, Self>;
    type ElementRef<'a> = &'a [f32];
    type View<'a> = VectorView<'a>;
    type Distance<'a> = Computer;
    fn neighbors(&mut self) -> Self::Neighbors<'_> {
        provider::Neighbors(self)
    }
    fn fill<I>(
        &mut self,
        ids: I,
    ) -> impl Future<Output = ANNResult<(Self::View<'_>, Self::Distance<'_>)>> + Send
    where
        I: ExactSizeIterator<Item = u64> + Clone + Send + Sync,
    {
        self.recent = None;
        if let Err(error) = self.fill_batch(ids) {
            return ready(Err(ann(error)));
        }
        ready(Ok((
            VectorView(&self.vectors),
            Computer(self.context.clone()),
        )))
    }
}
#[cfg(test)]
#[derive(Clone, Copy)]
struct Strategy;
#[derive(Clone, Copy)]
struct QueryStrategy<'a> {
    filter: Option<&'a RowidSet>,
}
#[cfg(test)]
impl<'a> glue::SearchStrategy<'a, Provider, &'a [f32]> for Strategy {
    type SearchAccessorError = ANNError;
    type SearchAccessor = Accessor<'a>;
    fn search_accessor(
        &'a self,
        _: &'a Provider,
        context: &'a OperationContext,
        query: &'a [f32],
    ) -> ANNResult<Accessor<'a>> {
        Accessor::new(context, query, None)
    }
}
impl<'a, 'filter> glue::SearchStrategy<'a, Provider, &'a [f32]> for QueryStrategy<'filter> {
    type SearchAccessorError = ANNError;
    type SearchAccessor = Accessor<'filter>;
    fn search_accessor(
        &'a self,
        _: &'a Provider,
        context: &'a OperationContext,
        query: &'a [f32],
    ) -> ANNResult<Accessor<'filter>> {
        Accessor::new(context, query, self.filter)
    }
}
#[cfg(test)]
impl glue::PruneStrategy<Provider> for Strategy {
    type PruneAccessor<'a> = PruneAccessor;
    type PruneAccessorError = ANNError;
    fn prune_accessor<'a>(
        &'a self,
        _: &'a Provider,
        context: &'a OperationContext,
        _: usize,
    ) -> ANNResult<PruneAccessor> {
        Ok(PruneAccessor {
            context: context.clone(),
            vectors: HashMap::new(),
            recent: None,
        })
    }
}
#[cfg(test)]
impl<'a> glue::InsertStrategy<'a, Provider, &'a [f32]> for Strategy {
    type SearchAccessorError = ANNError;
    type SearchAccessor = Accessor<'a>;
    type PruneStrategy = Self;
    fn insert_search_accessor(
        &'a self,
        _: &'a Provider,
        context: &'a OperationContext,
        query: &'a [f32],
    ) -> ANNResult<Accessor<'a>> {
        Accessor::new(context, query, None)
    }
    fn prune_strategy(&self) -> Self {
        *self
    }
}
struct Output;
impl glue::SearchPostProcess<Accessor<'_>, &[f32]> for Output {
    type Error = ANNError;
    fn post_process<I, B>(
        &self,
        accessor: &mut Accessor<'_>,
        _: &[f32],
        candidates: I,
        output: &mut B,
    ) -> impl Future<Output = ANNResult<usize>> + Send
    where
        I: Iterator<Item = Neighbor<u64>> + Send,
        B: diskann::graph::SearchOutputBuffer<u64> + Send + ?Sized,
    {
        ready((|| {
            // Mark the phase so Debug instrumentation can attribute these
            // `rowid()` resolutions to post-processing. The boundary calls are
            // charge-free and default to no-ops on stores without counters.
            with_store(&accessor.context, |store| {
                store.begin_post_process();
                Ok(())
            })
            .map_err(ann)?;
            let before = output.current_len();
            let outcome = (|| -> ANNResult<usize> {
                for neighbor in candidates {
                    if output.size_hint() == Some(0) {
                        break;
                    }
                    if let glue::Decision::Accept(_) = accessor.decision(*neighbor.id())? {
                        if output.push(neighbor).is_full() {
                            break;
                        }
                    }
                }
                Ok(output.current_len() - before)
            })();
            with_store(&accessor.context, |store| {
                store.end_post_process();
                Ok(())
            })
            .map_err(ann)?;
            outcome
        })())
    }
}
/// Inputs are already encoded/normalized by extension policy.
#[cfg(test)]
fn insert(
    store: &mut dyn GraphStore,
    config: &GraphConfig,
    rowid: u64,
    vector: &[f32],
) -> StoreResult<()> {
    config.validate_vector(vector)?;
    if rowid > i64::MAX as u64 {
        return Err(IndexError::new(
            "DiskANN rowid exceeds SQLite INTEGER range",
        ));
    }
    operation(store, config, |index, context| {
        drive(index.insert(&Strategy, context, &rowid, vector))?.map_err(index_error)
    })
}
#[cfg(test)]
fn delete(store: &mut dyn GraphStore, config: &GraphConfig, rowid: u64) -> StoreResult<()> {
    if rowid > i64::MAX as u64 {
        return Err(IndexError::new(
            "DiskANN rowid exceeds SQLite INTEGER range",
        ));
    }
    // A directed graph may have incoming edges that OneHop repair cannot find.
    // Clearing a retired node's outgoing topology can disconnect live nodes from
    // the frozen entrypoint. Keep the vector AND adjacency as navigation bridges
    // until the SQLite owner transactionally rebuilds the live graph.
    operation(store, config, |_index, context| {
        with_store(context, |store| store.mark_delete(rowid))
    })
}
/// Shared `InlineFilterSearch` traversal used by `search` and
/// `search_candidates`.
///
/// Returns the accepted candidates in the pinned search order (at most the
/// effective list `l`), leaving `output` to decide whether they are resolved to
/// public rowids or handed back as `local_id`s. `search` keeps its exact
/// `.take(k)` + `rowid()` loop; `search_candidates` returns the raw candidates so
/// a quantized caller can merge and rerank them without a top-`k` rowid loop.
fn traverse<T>(
    store: &mut dyn GraphStore,
    config: &GraphConfig,
    query: &[f32],
    k: usize,
    search_l: Option<usize>,
    filter: Option<&RowidSet>,
    output: impl FnOnce(&OperationContext, Vec<Neighbor<u64>>) -> StoreResult<T>,
) -> StoreResult<T> {
    let l = search_l.unwrap_or(config.search_l).max(k);
    if l > config.limits.max_visits {
        return Err(limit("DiskANN search exceeds visit limit"));
    }
    let mut admitted = config.clone();
    admitted.search_l = l;
    operation(store, &admitted, |index, context| {
        let strategy = QueryStrategy { filter };
        let mut neighbors: Vec<Neighbor<u64>> = Vec::new();
        let capacity = l
            .checked_add(1)
            .ok_or_else(|| limit("DiskANN result capacity overflow"))?;
        neighbors
            .try_reserve_exact(capacity)
            .map_err(|_| context.fail(allocation_error()))?;
        let knn = Knn::new(l, None).map_err(|e| IndexError::new(e.to_string()))?;
        // Retained tombstones and frozen nodes navigate but never consume the
        // live-result stream, even when there is no explicit SQL rowid filter.
        // Filtering only a completed global best-L list could hide every live
        // candidate behind nearby retired embeddings after sustained updates.
        drive(index.search_with(
            InlineFilterSearch::new(knn, None),
            &strategy,
            Output,
            context,
            query,
            &mut neighbors,
        ))?
        .map_err(index_error)?;
        output(context, neighbors)
    })
}
pub(crate) fn search(
    store: &mut dyn GraphStore,
    config: &GraphConfig,
    query: &[f32],
    k: usize,
    search_l: Option<usize>,
    filter: Option<&RowidSet>,
) -> StoreResult<Vec<SearchResult>> {
    config.validate_vector(query)?;
    if k == 0 {
        return Ok(Vec::new());
    }
    traverse(
        store,
        config,
        query,
        k,
        search_l,
        filter,
        |context, neighbors| {
            let mut results = Vec::new();
            results
                .try_reserve_exact(k.min(neighbors.len()))
                .map_err(|_| context.fail(allocation_error()))?;
            for neighbor in neighbors.into_iter().take(k) {
                let rowid = with_store(context, |store| store.rowid(*neighbor.id()))?
                    .ok_or_else(|| IndexError::new("DiskANN result lost its live rowid"))?;
                results.push(SearchResult::new(*neighbor.distance(), rowid));
            }
            Ok(results)
        },
    )
}
/// Runs the same traversal as `search` but returns the accepted candidates
/// themselves (native `local_id`s, at most the effective list `l`).
///
/// No public rowid is resolved here: a quantized caller merges these candidates
/// into its bounded top-`R` collector and reranks the survivors against exact
/// canonical vectors, so the Format-5 top-`k` rowid loop would be wasted work.
/// Resolution, filtering and ordering stay identical to `search` because the
/// traversal, strategy and `Output` post-processor are the same values.
pub(crate) fn search_candidates(
    store: &mut dyn GraphStore,
    config: &GraphConfig,
    query: &[f32],
    k: usize,
    search_l: Option<usize>,
    filter: Option<&RowidSet>,
) -> StoreResult<Vec<Neighbor<u64>>> {
    config.validate_vector(query)?;
    if k == 0 {
        return Ok(Vec::new());
    }
    traverse(store, config, query, k, search_l, filter, |_, neighbors| {
        Ok(neighbors)
    })
}
#[cfg(test)]
#[path = "diskann_core/tests.rs"]
mod tests;

#[cfg(test)]
mod workspace_floor_tests {
    use super::*;

    fn fixture_config() -> GraphConfig {
        GraphConfig {
            dimension: 2,
            distance: DistanceType::L2,
            max_degree: 8,
            construction_l: 32,
            search_l: 32,
            alpha: 1.2,
            limits: ResourceLimits::default(),
        }
    }

    fn physical_degree(config: &GraphConfig) -> usize {
        config.core_config().unwrap().max_degree().get()
    }

    fn minimum_vector(config: &GraphConfig) -> usize {
        (config.dimension * 4 + vector_metadata_bytes()) * 2
    }

    #[test]
    fn floor_is_the_existing_scratch_threshold_for_the_effective_list() {
        let config = fixture_config();
        let physical = physical_degree(&config);
        let minimum = minimum_vector(&config);
        assert_eq!(
            config.workspace_floor(config.search_l).unwrap(),
            config.scratch_bytes(physical).unwrap() + minimum
        );
        // The effective list replaces search_l exactly as core's admitted search
        // config does, including the construction-list clamp.
        let mut admitted = config.clone();
        admitted.search_l = 100;
        assert_eq!(
            config.workspace_floor(100).unwrap(),
            admitted.scratch_bytes(physical_degree(&admitted)).unwrap() + minimum
        );
        assert!(
            config.workspace_floor(100).unwrap() > config.workspace_floor(config.search_l).unwrap()
        );
        assert_eq!(
            config.workspace_floor(1).unwrap(),
            config.workspace_floor(config.construction_l).unwrap()
        );
    }

    #[test]
    fn admission_accepts_at_the_floor_and_rejects_below_it() {
        let mut config = fixture_config();
        let physical = physical_degree(&config);
        let scratch = config.scratch_bytes(physical).unwrap();
        let floor = config.workspace_floor(config.search_l).unwrap();
        assert_eq!(floor, scratch + minimum_vector(&config));
        config.limits.max_vector_bytes = floor - 1;
        let error = config.scratch_bytes(physical).unwrap_err();
        assert_eq!(error.code, crate::ffi::SQLITE_TOOBIG as i32);
        assert!(error.message.contains("scratch"));
        config.limits.max_vector_bytes = floor;
        assert_eq!(config.scratch_bytes(physical).unwrap(), scratch);
        // The existing tight-budget outcome is preserved: 4096 bytes never admits
        // the 32-deep estimate, and a 50,000-wide effective list still exceeds the
        // 16 MiB budget used by the existing limits test.
        let mut tight = fixture_config();
        tight.limits.max_vector_bytes = 4096;
        assert_eq!(
            tight
                .scratch_bytes(physical_degree(&tight))
                .unwrap_err()
                .code,
            crate::ffi::SQLITE_TOOBIG as i32
        );
        assert!(tight.workspace_floor(50_000).unwrap() > 16 * 1024 * 1024);
    }

    #[test]
    fn floor_matches_the_recorded_construction_budget_boundaries() {
        // The construction/query fixtures at vectorlite/tests/test_diskann.py
        // (cache_bytes 4096, 24576, 32768) and test_diskann_deferred_query.py
        // (131072) keep their behaviour only if the helper returns the same
        // threshold the previous admission formula produced at every one of those
        // budgets.
        for budget in [4096usize, 24_576, 32_768, 131_072] {
            let mut config = fixture_config();
            config.max_degree = 4;
            config.construction_l = 8;
            config.search_l = 8;
            config.limits.max_visits = 128;
            config.limits.max_vector_bytes = budget;
            let mut ample = config.clone();
            ample.limits.max_vector_bytes = 64 * 1024 * 1024;
            assert_eq!(
                config.workspace_floor(config.search_l).unwrap(),
                ample.scratch_bytes(physical_degree(&ample)).unwrap() + minimum_vector(&ample)
            );
            // The floor is independent of the current allowance: it is a value the
            // caller subtracts, never a clamped admission result.
            assert_eq!(
                config.workspace_floor(config.search_l).unwrap(),
                ample.workspace_floor(ample.search_l).unwrap()
            );
        }
    }
}

/// Batched visit charging (`visit_n`) boundary behaviour.
///
/// The production caller caps a batch at `remaining_visits() / 2` pairs, so
/// these cells are the safety net: `visit_n` must stay observationally
/// identical to the scalar `visit()` loop it replaced, including at and past
/// the limit.
#[cfg(test)]
mod batched_visit_tests {
    use super::*;

    /// A visit-only operation frame.
    ///
    /// `visit_n` never calls `with_store`, so the registered slot pointer is
    /// only ever compared as a token; it is never dereferenced. The box keeps
    /// that pointer's address stable for the frame's lifetime.
    struct VisitScope {
        context: OperationContext,
        _pointer: Box<u8>,
    }

    impl VisitScope {
        fn enter(visits: usize, max_visits: usize) -> Self {
            let token = NEXT_TOKEN.fetch_add(1, Ordering::Relaxed);
            let mut pointer = Box::new(0u8);
            ACTIVE.with(|active| {
                assert!(active.get().is_none(), "a test frame leaked");
                active.set(Some(ActiveStore {
                    token,
                    pointer: NonNull::from(&mut *pointer).cast(),
                    busy: false,
                }));
            });
            Self {
                context: OperationContext {
                    token,
                    thread: thread::current().id(),
                    config: GraphConfig {
                        dimension: 2,
                        distance: DistanceType::L2,
                        max_degree: 8,
                        construction_l: 8,
                        search_l: 8,
                        alpha: 1.2,
                        limits: ResourceLimits {
                            max_visits,
                            ..ResourceLimits::default()
                        },
                    },
                    physical_degree: 8,
                    state: Arc::new(Mutex::new(OperationState {
                        visits,
                        ..OperationState::default()
                    })),
                },
                _pointer: pointer,
            }
        }
    }

    impl Drop for VisitScope {
        fn drop(&mut self) {
            ACTIVE.with(|active| {
                if active.get().is_some_and(|a| a.token == self.context.token) {
                    active.set(None);
                }
            });
        }
    }

    /// Runs `count` scalar `visit()` calls, stopping at the first error.
    fn scalar(visits: usize, max_visits: usize, count: usize) -> (usize, Option<IndexError>) {
        let scope = VisitScope::enter(visits, max_visits);
        let mut error = None;
        for _ in 0..count {
            if let Err(failure) = scope.context.visit() {
                error = Some(failure);
                break;
            }
        }
        let visits = scope.context.lock().visits;
        (visits, error)
    }

    /// Runs one `visit_n` call.
    fn batched(visits: usize, max_visits: usize, count: usize) -> (usize, Option<IndexError>) {
        let scope = VisitScope::enter(visits, max_visits);
        let error = scope.context.visit_n(count).err();
        let visits = scope.context.lock().visits;
        (visits, error)
    }

    #[test]
    fn batched_charge_matches_the_scalar_loop_at_every_boundary() {
        for max_visits in [1usize, 2, 5, 100] {
            for visits in 0..=max_visits {
                for count in 0..=max_visits + 3 {
                    assert_eq!(
                        batched(visits, max_visits, count),
                        scalar(visits, max_visits, count),
                        "visits={visits} max_visits={max_visits} count={count}"
                    );
                }
            }
        }
    }

    #[test]
    fn oversized_batch_charges_the_headroom_and_latches_like_visit() {
        let scope = VisitScope::enter(95, 100);
        let error = scope.context.visit_n(6).unwrap_err();
        assert_eq!(error.code, crate::ffi::SQLITE_TOOBIG as i32);
        assert_eq!(error.message, "DiskANN visit limit exceeded");
        // Exactly the headroom the scalar loop charges before its failing call.
        assert_eq!(scope.context.lock().visits, 100);
        // The limit failure is latched exactly as `visit()` latches it.
        assert_eq!(scope.context.lock().fatal.as_ref(), Some(&error));
        assert_eq!(scope.context.visit_n(1).unwrap_err(), error);
        assert_eq!(scope.context.visit().unwrap_err(), error);
        assert_eq!(scope.context.lock().visits, 100);
    }

    #[test]
    fn batched_charge_keeps_check_error_precedence() {
        {
            // A latched fatal wins over the limit, exactly as `check()` returns it.
            let scope = VisitScope::enter(100, 100);
            let latched = scope
                .context
                .fail(IndexError::new("DiskANN latched failure"));
            assert_eq!(scope.context.visit_n(1).unwrap_err(), latched);
            assert_eq!(scope.context.lock().visits, 100);
        }
        {
            // Incomplete insertion beats the token check and is never latched.
            let scope = VisitScope::enter(100, 100);
            scope.context.lock().incomplete_insertion = true;
            assert_eq!(
                scope.context.visit_n(1).unwrap_err().message,
                "DiskANN insertion did not complete; rollback required"
            );
            assert!(scope.context.lock().fatal.is_none());
            assert_eq!(scope.context.lock().visits, 100);
        }
        {
            // A retired frame reports `check()`'s token error and latches it.
            let scope = VisitScope::enter(100, 100);
            ACTIVE.with(|active| active.set(None));
            let error = scope.context.visit_n(1).unwrap_err();
            assert_eq!(
                error.message,
                "expired or mismatched DiskANN operation token"
            );
            assert_eq!(scope.context.lock().fatal.as_ref(), Some(&error));
            assert_eq!(scope.context.lock().visits, 100);
        }
        {
            // The thread check precedes every other validation.
            let scope = VisitScope::enter(0, 100);
            let moved = scope.context.clone();
            let error = thread::spawn(move || moved.visit_n(1).unwrap_err())
                .join()
                .unwrap();
            assert_eq!(error.message, "DiskANN operation used on the wrong thread");
            assert_eq!(scope.context.visit_n(1).unwrap_err(), error);
            assert_eq!(scope.context.lock().visits, 0);
        }
        {
            // A zero-width batch stays the scalar loop's no-op, so not even the
            // token is validated.
            let scope = VisitScope::enter(0, 1);
            ACTIVE.with(|active| active.set(None));
            assert!(scope.context.visit_n(0).is_ok());
            assert_eq!(scope.context.lock().visits, 0);
            assert!(scope.context.lock().fatal.is_none());
        }
    }
}
