#![forbid(unsafe_code)]
//! Bounded, connection-local, strictly non-authoritative DiskANN navigation cache.
//!
//! One cache entry pins the navigation inputs of exactly one published generation:
//! the parsed quantizer parameters (including the frozen root encoding) plus, once
//! they are touched, the raw packed code slabs and compact four-byte adjacency
//! lists. Everything here is pure owned Rust memory: no SQLite handle, statement,
//! incremental BLOB or connection is ever stored, so a lease can never keep a
//! SQLite resource alive across a query boundary.
//!
//! Byte accounting is deliberately conservative. Every admitted slab or adjacency
//! list is charged its exact payload length plus a fixed per-entry overhead, and
//! the hash-table and insertion-order slack is charged separately, so
//! [`NavCache::retained_bytes`] tracks the real heap footprint closely enough to
//! be a hard budget rather than an estimate. Admission is admit-until-full: a miss
//! is admitted while it fits and declined (served from the operation-local read
//! path) once the budget is spent. Nothing is ever zero-filled upfront, which
//! matters because a generation may be far larger than the budget that admits it.
//!
//! Shrinking is deterministic and non-panicking. The most recently inserted
//! adjacency list is released first, then the most recently inserted code slab, so
//! the medoid-adjacent upper-graph hubs and the early slabs every traversal starts
//! from survive a budget reduction. No `shrink_to_fit` is ever called; bucket
//! memory is released by dropping an emptied map, or by a fallible rebuild into a
//! minimal map, and the whole cache is dropped (never grown or retried) when even
//! that cannot fit.

use std::collections::HashMap;
use std::hash::{BuildHasher, Hasher};
use std::mem::size_of;

use crate::diskann_build::{BuildError, BuildResult};
use crate::diskann_quant::{CachedQuantParams, CodeHeader};

/// Charged bytes beyond one slab payload: the map entry, the order slot and the
/// boxed-slice bookkeeping, plus a fixed reserve for allocator rounding and for
/// the bucket slack the map grows by. Never smaller than the real footprint of a
/// slab of that length, so the budget can only be over- rather than under-spent.
pub(crate) const SLAB_ENTRY_OVERHEAD: usize =
    size_of::<(u32, Box<[u8]>)>() * 2 + size_of::<u32>() + 32;

/// Charged bytes beyond one node's neighbour ids: the map entry, the order slot
/// and the boxed-slice bookkeeping, plus the same fixed reserve. The payload is
/// charged as `degree * size_of::<u32>()` bytes.
pub(crate) const ADJ_ENTRY_OVERHEAD: usize =
    size_of::<(u32, Box<[u32]>)>() * 2 + size_of::<u32>() + 32;

/// A one-multiply mixer for the dense u32 ids both stores key on.
///
/// The default SipHash spends four rounds on a key that is already a small,
/// validated local id or slab index, and both maps are consulted several times
/// per visited node. This hasher replaces that with one wrapping multiply, which
/// is a bijection on the zero-extended u32 and therefore collision-free for
/// distinct keys, and folds the halves once in [Hasher::finish] so the bucket
/// index and the control byte both see mixed bits. It is used only for these two
/// internal id-to-payload maps: nothing is ever derived from the hash value and
/// no hostile-input resistance is claimed or needed.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct U32Hasher {
    state: u64,
}

impl Hasher for U32Hasher {
    fn write_u32(&mut self, value: u32) {
        // Golden-ratio odd multiplier: bijective on u64 and therefore injective
        // on the zero-extended u32 keys, so no two keys can share a state word.
        self.state = u64::from(value).wrapping_mul(0x9e37_79b9_7f4a_7c15);
    }

    fn write_u64(&mut self, value: u64) {
        self.state = value.wrapping_mul(0x9e37_79b9_7f4a_7c15);
    }

    /// Fallback for byte-slice keys: FNV-1a, folded into the current state.
    ///
    /// Both stores key on u32 only, so this exists to keep the [Hasher] contract
    /// complete rather than to be a hot path.
    fn write(&mut self, bytes: &[u8]) {
        let mut hash = 0xcbf2_9ce4_8422_2325u64;
        for &byte in bytes {
            hash ^= u64::from(byte);
            hash = hash.wrapping_mul(0x0100_0000_01b3);
        }
        self.state = self.state.rotate_left(31) ^ hash;
    }

    fn finish(&self) -> u64 {
        // Fold the high half down so both halves of the state reach the bucket
        // index instead of only the low bits the multiply already mixed in.
        self.state ^ (self.state >> 32)
    }
}

/// The stateless [BuildHasher] for [U32Hasher].
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct U32BuildHasher;

impl BuildHasher for U32BuildHasher {
    type Hasher = U32Hasher;

    fn build_hasher(&self) -> U32Hasher {
        U32Hasher::default()
    }
}

/// The canonical mutation stamp of one generation's ten shadow tables.
///
/// `tables` counts the shadow-table names that exist and `rootpage_sum` sums
/// their root pages, so a rename, drop, CTAS, rootpage-reusing `DROP+CREATE`,
/// compact `VACUUM` or rootpage-preserving swap moves at least one component.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct ShadowStamp {
    pub(crate) tables: u64,
    pub(crate) rootpage_sum: u64,
}

/// Per-generation code-slab geometry, identical to the builder packing.
///
/// This is the same arithmetic Format 6's operation-local reader uses, kept here
/// so the cache and the uncached read path can never disagree about which slab
/// holds a local id or how many bytes that slab must store.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct CodeSlabs {
    pub(crate) stride: usize,
    pub(crate) per_slab: usize,
    pub(crate) population: usize,
    pub(crate) code_slabs: u32,
}

impl CodeSlabs {
    /// The local id range one slab stores, or `None` for an out-of-range index.
    pub(crate) fn local_range(&self, slab: u32) -> Option<(usize, usize)> {
        if self.per_slab == 0 || slab >= self.code_slabs {
            return None;
        }
        let first = (slab as usize).checked_mul(self.per_slab)?;
        if first >= self.population {
            return None;
        }
        Some((
            first,
            first.saturating_add(self.per_slab).min(self.population),
        ))
    }

    /// The exact stored payload length of one slab: raw packed codes only.
    ///
    /// The tagless layout stores exactly `slab_vec_count * stride` bytes with no
    /// per-slab checksum tag, so this length is the only query-time structural
    /// invariant a cached slab carries.
    pub(crate) fn stored_len(&self, slab: u32) -> Option<usize> {
        let (first, end) = self.local_range(slab)?;
        (end - first).checked_mul(self.stride)
    }

    /// The code slab holding one local id.
    pub(crate) fn slab_of(&self, local: u64) -> Option<u32> {
        if self.per_slab == 0 {
            return None;
        }
        let local = usize::try_from(local).ok()?;
        if local >= self.population {
            return None;
        }
        u32::try_from(local / self.per_slab).ok()
    }
}

/// Everything a cached generation must still agree with to be reused.
///
/// The key is built from canonical metadata alone and compared by value, so a
/// single moved component - a new instance, generation, source revision, source
/// hash, configuration, population, root, same-connection mutation counter,
/// shadow-table stamp, cross-connection data version, schema version or retired
/// count - forces a miss. Equality here is the only reuse test; a cached
/// navigation hint is never merged with a different generation's metadata.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct CacheKey {
    pub(crate) instance_id: [u8; 16],
    pub(crate) generation_id: u64,
    pub(crate) source_revision: u64,
    pub(crate) source_hash: [u8; 32],
    pub(crate) config_hash: [u8; 32],
    pub(crate) total_count: u64,
    pub(crate) root_local_id: u64,
    /// `sqlite3_total_changes64` captured before the shadow stamp is stepped.
    pub(crate) total_changes: i64,
    /// The ten-shadow-table stamp read in the same canonical metadata read.
    pub(crate) shadow_stamp: ShadowStamp,
    /// `PRAGMA <quoted_schema>.data_version`: cross-connection commits.
    pub(crate) data_version: i64,
    /// `PRAGMA <quoted_schema>.schema_version`: same-connection schema changes.
    pub(crate) schema_version: i64,
    /// The indexed `generation_retired` population validated with this entry.
    pub(crate) retired_count: u64,
}

/// Dense `N/8`-byte retirement bitmap, independent of the reader allowance.
///
/// One bit per published native local id. The loader admits it against a byte
/// budget decoupled from `MAX_READER_BYTES`, so a generation with more than
/// ~20.5k retired rows no longer falls back to the three-table query path. A
/// duplicate native id is detected in O(1) by [`RetiredBitmap::insert`], which
/// replaces the previous sorted-`Vec` duplicate scan.
#[derive(Debug)]
pub(crate) struct RetiredBitmap {
    words: Box<[u64]>,
    total_count: u32,
    count: u64,
}

impl RetiredBitmap {
    /// Conservative retained bytes of the bitmap for one population.
    pub(crate) fn estimated_bytes(total_count: u64) -> BuildResult<usize> {
        let word_count = total_count
            .checked_add(63)
            .ok_or_else(|| BuildError::Limit("DiskANN retired bitmap size overflow".into()))?
            / 64;
        let word_count = usize::try_from(word_count)
            .map_err(|_| BuildError::Limit("DiskANN retired bitmap size overflow".into()))?;
        word_count
            .checked_mul(size_of::<u64>())
            .and_then(|bytes| bytes.checked_add(size_of::<Self>()))
            .ok_or_else(|| BuildError::Limit("DiskANN retired bitmap size overflow".into()))
    }

    /// Allocates a zeroed bitmap without aborting on OOM.
    pub(crate) fn try_new(total_count: u32) -> BuildResult<Self> {
        let word_count = usize::try_from(
            u64::from(total_count)
                .checked_add(63)
                .ok_or_else(|| BuildError::Limit("DiskANN retired bitmap size overflow".into()))?
                / 64,
        )
        .map_err(|_| BuildError::Limit("DiskANN retired bitmap size overflow".into()))?;
        let mut words = Vec::new();
        words
            .try_reserve_exact(word_count)
            .map_err(|_| BuildError::Limit("cannot allocate DiskANN retired bitmap".into()))?;
        words.resize(word_count, 0);
        Ok(Self {
            words: words.into_boxed_slice(),
            total_count,
            count: 0,
        })
    }

    /// Sets one native local id. Returns `false` when it is out of range or was
    /// already retired, so a duplicate mapping fails the load closed.
    pub(crate) fn insert(&mut self, native: u32) -> bool {
        if native >= self.total_count {
            return false;
        }
        let word = native as usize >> 6;
        let bit = 1u64 << (native & 63);
        if self.words[word] & bit != 0 {
            return false;
        }
        self.words[word] |= bit;
        self.count = self.count.saturating_add(1);
        true
    }

    pub(crate) fn contains_native(&self, native: u32) -> bool {
        if native >= self.total_count {
            return false;
        }
        self.words[native as usize >> 6] & (1u64 << (native & 63)) != 0
    }

    pub(crate) fn count(&self) -> u64 {
        self.count
    }

    pub(crate) fn retained_bytes(&self) -> usize {
        self.words
            .len()
            .saturating_mul(size_of::<u64>())
            .saturating_add(size_of::<Self>())
    }
}

/// Dense native-local-id to public-rowid navigation hint (`8 B * N`).
///
/// Strictly non-authoritative: every candidate that survives to the top-`R`
/// rerank is re-read through the canonical three-table `RerankPoint` shape, so a
/// stale or tampered map can never return a non-matching rowid, a retired row or
/// an approximate distance.
#[derive(Debug)]
pub(crate) struct RowidMap {
    rowids: Box<[u64]>,
}

impl RowidMap {
    /// Conservative retained bytes of one map for a population.
    pub(crate) fn estimated_bytes(total_count: u64) -> BuildResult<usize> {
        let count = usize::try_from(total_count)
            .map_err(|_| BuildError::Limit("DiskANN rowid map size overflow".into()))?;
        count
            .checked_mul(size_of::<u64>())
            .and_then(|bytes| bytes.checked_add(size_of::<Self>()))
            .ok_or_else(|| BuildError::Limit("DiskANN rowid map size overflow".into()))
    }

    /// Moves an exactly sized rowid vector into the map.
    pub(crate) fn try_from_vec(rowids: Vec<u64>) -> BuildResult<Self> {
        if rowids.len() != rowids.capacity() {
            return Err(BuildError::Limit(
                "DiskANN rowid map capacity is not exact".into(),
            ));
        }
        Ok(Self {
            rowids: rowids.into_boxed_slice(),
        })
    }

    pub(crate) fn get(&self, local: u32) -> Option<u64> {
        self.rowids.get(local as usize).copied()
    }

    pub(crate) fn len(&self) -> usize {
        self.rowids.len()
    }

    pub(crate) fn retained_bytes(&self) -> usize {
        self.rowids
            .len()
            .saturating_mul(size_of::<u64>())
            .saturating_add(size_of::<Self>())
    }
}

/// Admit-until-full store of raw packed code slabs, keyed by slab id.
///
/// Both the map and the insertion order start empty and grow only when a slab is
/// actually touched, so a generation that is never fully traversed never pays for
/// the slabs it does not use.
pub(crate) struct SlabCache {
    entries: HashMap<u32, Box<[u8]>, U32BuildHasher>,
    /// Insertion order, oldest first: `pop_latest` is the deterministic victim.
    order: Vec<u32>,
    /// Sum of `entry_bytes` over every admitted slab.
    bytes: usize,
}

impl SlabCache {
    /// An empty cache: no map buckets and no order slots are allocated yet.
    pub(crate) fn new() -> Self {
        Self {
            entries: Self::empty_entries(),
            order: Vec::new(),
            bytes: 0,
        }
    }

    /// A map with the fast u32 hasher and no buckets reserved.
    fn empty_entries() -> HashMap<u32, Box<[u8]>, U32BuildHasher> {
        HashMap::with_hasher(U32BuildHasher)
    }

    /// Charged bytes for one slab whose payload is `len` bytes.
    pub(crate) fn entry_bytes(len: usize) -> usize {
        len.saturating_add(SLAB_ENTRY_OVERHEAD)
    }

    pub(crate) fn get(&self, slab: u32) -> Option<&[u8]> {
        self.entries.get(&slab).map(|payload| &**payload)
    }

    // Retained inspection surface: the query path reads entries directly,
    // so these accessors only exist for the cache contract assertions.
    #[allow(dead_code)]
    pub(crate) fn contains(&self, slab: u32) -> bool {
        self.entries.contains_key(&slab)
    }

    // Retained inspection surface: the query path reads entries directly,
    // so these accessors only exist for the cache contract assertions.
    #[allow(dead_code)]
    pub(crate) fn len(&self) -> usize {
        self.entries.len()
    }

    #[allow(dead_code)]
    pub(crate) fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Charged payload bytes of every admitted slab, overheads included.
    pub(crate) fn bytes(&self) -> usize {
        self.bytes
    }

    /// Bucket and order-slot memory reserved but not currently holding an entry.
    ///
    /// A `HashMap` keeps the buckets it grew into, and an insertion order keeps
    /// its spare slots, so this slack is real retained heap and is charged as such.
    pub(crate) fn map_slack(&self) -> usize {
        let map_slack = self
            .entries
            .capacity()
            .saturating_sub(self.entries.len())
            .saturating_mul(size_of::<(u32, Box<[u8]>)>());
        let order_slack = self
            .order
            .capacity()
            .saturating_sub(self.order.len())
            .saturating_mul(size_of::<u32>());
        map_slack.saturating_add(order_slack)
    }

    /// Admits one slab when `entry_bytes(len) <= remaining_budget`.
    ///
    /// Every allocation is fallible and a failed reservation is a clean decline:
    /// it never disturbs the cache and never fails the query, which simply keeps
    /// reading that slab from the operation-local path.
    pub(crate) fn try_insert(
        &mut self,
        slab: u32,
        payload: &[u8],
        remaining_budget: usize,
    ) -> bool {
        if self.entries.contains_key(&slab) {
            // A generation is immutable, so an already admitted slab already holds
            // exactly these bytes: re-inserting would only duplicate the charge.
            return true;
        }
        let charge = Self::entry_bytes(payload.len());
        if charge > remaining_budget {
            return false;
        }
        let mut buf = Vec::new();
        if buf.try_reserve_exact(payload.len()).is_err() {
            return false;
        }
        buf.extend_from_slice(payload);
        if self.entries.try_reserve(1).is_err() {
            return false;
        }
        if self.order.try_reserve(1).is_err() {
            return false;
        }
        // `buf` was reserved to exactly `payload.len()` and filled to it, so this
        // conversion never reallocates and therefore never aborts on OOM.
        self.entries.insert(slab, buf.into_boxed_slice());
        self.order.push(slab);
        self.bytes = self.bytes.saturating_add(charge);
        true
    }

    /// Admits one already-boxed slab by moving it, so the bytes that were just
    /// read are the exact bytes the cache retains.
    ///
    /// The same admission test and charge as [Self::try_insert] apply. On `Err`
    /// the box is handed straight back: the caller still owns the only copy of
    /// those bytes and scores from it, so a declined admission costs no re-read
    /// and no copy.
    pub(crate) fn try_insert_boxed(
        &mut self,
        slab: u32,
        payload: Box<[u8]>,
        remaining_budget: usize,
    ) -> core::result::Result<(), Box<[u8]>> {
        if self.entries.contains_key(&slab) {
            // The generation is immutable, so the resident bytes already are
            // these bytes: keep the resident entry and drop the duplicate.
            return Ok(());
        }
        let charge = Self::entry_bytes(payload.len());
        if charge > remaining_budget {
            return Err(payload);
        }
        if self.entries.try_reserve(1).is_err() {
            return Err(payload);
        }
        if self.order.try_reserve(1).is_err() {
            return Err(payload);
        }
        self.entries.insert(slab, payload);
        self.order.push(slab);
        self.bytes = self.bytes.saturating_add(charge);
        Ok(())
    }

    /// Removes one admitted slab, returning its bytes and releasing its charge.
    ///
    /// Used only by [NavCache::try_insert_slab_boxed] when bucket or order growth
    /// overshoots the budget: the caller keeps scoring from these exact bytes and
    /// the cache stays inside its cap.
    pub(crate) fn take(&mut self, slab: u32) -> Option<Box<[u8]>> {
        let payload = self.entries.remove(&slab)?;
        self.bytes = self.bytes.saturating_sub(Self::entry_bytes(payload.len()));
        if self.order.last() == Some(&slab) {
            self.order.pop();
        } else if let Some(position) = self.order.iter().position(|&cached| cached == slab) {
            self.order.remove(position);
        }
        if self.entries.is_empty() {
            // Replacing the containers - never `shrink_to_fit` - releases every
            // bucket and order slot without a fallible or aborting reallocation.
            self.entries = Self::empty_entries();
            self.order = Vec::new();
            self.bytes = 0;
        }
        Some(payload)
    }

    /// Drops the most recently inserted slab; `false` when there is none left.
    pub(crate) fn pop_latest(&mut self) -> bool {
        let Some(slab) = self.order.pop() else {
            return false;
        };
        if let Some(removed) = self.entries.remove(&slab) {
            self.bytes = self.bytes.saturating_sub(Self::entry_bytes(removed.len()));
        }
        if self.entries.is_empty() {
            // Replacing the containers - never `shrink_to_fit` - releases every
            // bucket and order slot without a fallible or aborting reallocation.
            self.entries = Self::empty_entries();
            self.order = Vec::new();
            self.bytes = 0;
        }
        true
    }

    /// Replaces this cache's containers with minimally reserved, exactly sized
    /// ones, so bucket slack stops counting against the budget.
    ///
    /// The rebuild is fallible in every step and leaves `self` untouched on
    /// failure, which lets the caller drop the whole cache instead of growing it.
    fn rebuild_shrunk(&mut self) -> bool {
        if self.entries.is_empty() {
            self.entries = Self::empty_entries();
            self.order = Vec::new();
            self.bytes = 0;
            return true;
        }
        let mut entries: HashMap<u32, Box<[u8]>, U32BuildHasher> =
            HashMap::with_hasher(U32BuildHasher);
        if entries.try_reserve(self.entries.len()).is_err() {
            return false;
        }
        let mut order: Vec<u32> = Vec::new();
        if order.try_reserve_exact(self.order.len()).is_err() {
            return false;
        }
        for slab in self.order.drain(..) {
            if let Some(payload) = self.entries.remove(&slab) {
                entries.insert(slab, payload);
                order.push(slab);
            }
        }
        self.entries = entries;
        self.order = order;
        true
    }
}

/// Admit-until-full store of compact four-byte adjacency lists, keyed by node id.
///
/// The design mirrors [`SlabCache`] exactly: no upfront allocation, one charged
/// entry per node, the same deterministic most-recently-inserted eviction and the
/// same fallible, non-panicking growth.
pub(crate) struct AdjCache {
    entries: HashMap<u32, Box<[u32]>, U32BuildHasher>,
    order: Vec<u32>,
    bytes: usize,
}

impl AdjCache {
    /// An empty cache: no map buckets and no order slots are allocated yet.
    pub(crate) fn new() -> Self {
        Self {
            entries: Self::empty_entries(),
            order: Vec::new(),
            bytes: 0,
        }
    }

    /// A map with the fast u32 hasher and no buckets reserved.
    fn empty_entries() -> HashMap<u32, Box<[u32]>, U32BuildHasher> {
        HashMap::with_hasher(U32BuildHasher)
    }

    /// Charged bytes for one node storing `degree` neighbour ids.
    pub(crate) fn entry_bytes(degree: usize) -> usize {
        degree
            .saturating_mul(size_of::<u32>())
            .saturating_add(ADJ_ENTRY_OVERHEAD)
    }

    pub(crate) fn get(&self, node: u32) -> Option<&[u32]> {
        self.entries.get(&node).map(|neighbors| &**neighbors)
    }

    pub(crate) fn contains(&self, node: u32) -> bool {
        self.entries.contains_key(&node)
    }

    // Retained inspection surface: the query path reads entries directly,
    // so these accessors only exist for the cache contract assertions.
    #[allow(dead_code)]
    pub(crate) fn len(&self) -> usize {
        self.entries.len()
    }

    #[allow(dead_code)]
    pub(crate) fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Charged payload bytes of every admitted node, overheads included.
    pub(crate) fn bytes(&self) -> usize {
        self.bytes
    }

    /// Bucket and order-slot memory reserved but not currently holding an entry.
    pub(crate) fn map_slack(&self) -> usize {
        let map_slack = self
            .entries
            .capacity()
            .saturating_sub(self.entries.len())
            .saturating_mul(size_of::<(u32, Box<[u32]>)>());
        let order_slack = self
            .order
            .capacity()
            .saturating_sub(self.order.len())
            .saturating_mul(size_of::<u32>());
        map_slack.saturating_add(order_slack)
    }

    /// Admits one node's neighbour ids when their charge fits the budget.
    pub(crate) fn try_insert(
        &mut self,
        node: u32,
        neighbors: &[u32],
        remaining_budget: usize,
    ) -> bool {
        if self.entries.contains_key(&node) {
            // The published generation is immutable, so an admitted node's
            // adjacency list is already this exact list.
            return true;
        }
        let charge = Self::entry_bytes(neighbors.len());
        if charge > remaining_budget {
            return false;
        }
        let mut buf = Vec::new();
        if buf.try_reserve_exact(neighbors.len()).is_err() {
            return false;
        }
        buf.extend_from_slice(neighbors);
        if self.entries.try_reserve(1).is_err() {
            return false;
        }
        if self.order.try_reserve(1).is_err() {
            return false;
        }
        self.entries.insert(node, buf.into_boxed_slice());
        self.order.push(node);
        self.bytes = self.bytes.saturating_add(charge);
        true
    }

    /// Drops the most recently inserted node's list; `false` when none is left.
    pub(crate) fn pop_latest(&mut self) -> bool {
        let Some(node) = self.order.pop() else {
            return false;
        };
        if let Some(removed) = self.entries.remove(&node) {
            self.bytes = self.bytes.saturating_sub(Self::entry_bytes(removed.len()));
        }
        if self.entries.is_empty() {
            self.entries = Self::empty_entries();
            self.order = Vec::new();
            self.bytes = 0;
        }
        true
    }

    /// Replaces the containers with minimally reserved, exactly sized ones.
    fn rebuild_shrunk(&mut self) -> bool {
        if self.entries.is_empty() {
            self.entries = Self::empty_entries();
            self.order = Vec::new();
            self.bytes = 0;
            return true;
        }
        let mut entries: HashMap<u32, Box<[u32]>, U32BuildHasher> =
            HashMap::with_hasher(U32BuildHasher);
        if entries.try_reserve(self.entries.len()).is_err() {
            return false;
        }
        let mut order: Vec<u32> = Vec::new();
        if order.try_reserve_exact(self.order.len()).is_err() {
            return false;
        }
        for node in self.order.drain(..) {
            if let Some(neighbors) = self.entries.remove(&node) {
                entries.insert(node, neighbors);
                order.push(node);
            }
        }
        self.entries = entries;
        self.order = order;
        true
    }
}

/// Which navigation inputs this cache entry actually retains.
// Exactly one cache exists per connection-local table, so the larger variant's
// inline size is a few hundred bytes paid once - not worth an allocation and an
// indirection on every cached read.
#[allow(clippy::large_enum_variant)]
pub(crate) enum CachedQuantState {
    /// `quantization=none`: only adjacency lists are cached; codes do not exist.
    Unquantized,
    /// A quantized generation: parsed parameters, the frozen root encoding and
    /// lazily admitted raw code slabs.
    Quantized {
        header: CodeHeader,
        /// Slab id of local id zero, so `layout` alone addresses every slab.
        first_code_slab: u32,
        layout: CodeSlabs,
        params: CachedQuantParams,
        slabs: SlabCache,
    },
}

/// One published generation's bounded, non-authoritative navigation cache.
///
/// The cache is never authoritative: every rowid, liveness decision and exact
/// FP32 distance still comes from a fresh canonical SQLite read. It only saves
/// re-reading navigation inputs that are already proven to belong to the keyed
/// generation.
pub(crate) struct NavCache {
    key: CacheKey,
    quant: CachedQuantState,
    adj: AdjCache,
    /// Validated retirement bitmap for this generation, leased out during one
    /// traversal so the slab/adjacency stores can never evict it mid-query.
    retired: Option<RetiredBitmap>,
    /// Lazy dense rowid navigation hint for filtered quantized traversals.
    rowid_map: Option<RowidMap>,
    /// True while a filtered traversal is consuming `rowid_map`; shrink_to and
    /// slab bucket-growth repair then evict adjacency and slabs around it.
    pin_rowid_map: bool,
}

impl NavCache {
    /// A cache for a `quantization=none` generation: adjacency only.
    pub(crate) fn new_unquantized(key: CacheKey) -> Self {
        Self {
            key,
            quant: CachedQuantState::Unquantized,
            adj: AdjCache::new(),
            retired: None,
            rowid_map: None,
            pin_rowid_map: false,
        }
    }

    /// A cache for a quantized generation with no slab admitted yet.
    pub(crate) fn new_quantized(
        key: CacheKey,
        header: CodeHeader,
        first_code_slab: u32,
        layout: CodeSlabs,
        params: CachedQuantParams,
    ) -> Self {
        Self {
            key,
            quant: CachedQuantState::Quantized {
                header,
                first_code_slab,
                layout,
                params,
                slabs: SlabCache::new(),
            },
            adj: AdjCache::new(),
            retired: None,
            rowid_map: None,
            pin_rowid_map: false,
        }
    }

    /// Base bytes of an unquantized cache, known before any read is issued.
    pub(crate) fn estimated_unquantized_base_bytes() -> usize {
        size_of::<Self>()
    }

    /// Base bytes of a quantized cache, computed from the header alone.
    ///
    /// This is the admission test's bound: it is available before the parameter
    /// block is read, so declining a cold cache never needs the read it declines.
    pub(crate) fn estimated_quantized_base_bytes(header: &CodeHeader) -> BuildResult<usize> {
        let params = CachedQuantParams::estimated_base_bytes(header)?;
        size_of::<Self>().checked_add(params).ok_or_else(|| {
            BuildError::Limit("DiskANN navigation cache byte accounting overflow".into())
        })
    }

    /// Retained bytes that exist even when no slab or neighbour list is cached.
    pub(crate) fn base_bytes(&self) -> usize {
        let params = match &self.quant {
            CachedQuantState::Unquantized => 0,
            CachedQuantState::Quantized { params, .. } => params.retained_bytes(),
        };
        size_of::<Self>().saturating_add(params)
    }

    /// Charged code-slab payload bytes.
    fn slabs_bytes(&self) -> usize {
        match &self.quant {
            CachedQuantState::Unquantized => 0,
            CachedQuantState::Quantized { slabs, .. } => slabs.bytes(),
        }
    }

    /// Charged adjacency payload bytes.
    fn adj_bytes(&self) -> usize {
        self.adj.bytes()
    }

    /// Bucket and order-slot memory reserved by both stores but not in use.
    pub(crate) fn map_slack(&self) -> usize {
        let slabs = match &self.quant {
            CachedQuantState::Unquantized => 0,
            CachedQuantState::Quantized { slabs, .. } => slabs.map_slack(),
        };
        slabs.saturating_add(self.adj.map_slack())
    }

    /// Conservative total retained heap: base plus payloads plus map slack.
    ///
    /// Slack is charged so a cache that is "within budget" by payload alone can
    /// never silently exceed `cap` through leftover bucket capacity.
    pub(crate) fn retained_bytes(&self) -> usize {
        self.base_bytes()
            .saturating_add(self.slabs_bytes())
            .saturating_add(self.adj_bytes())
            .saturating_add(self.map_slack())
            .saturating_add(self.retired_bytes())
            .saturating_add(self.rowid_map_bytes())
    }

    pub(crate) fn key(&self) -> &CacheKey {
        &self.key
    }

    /// Retained bytes of the cached retirement bitmap, zero when absent.
    pub(crate) fn retired_bytes(&self) -> usize {
        self.retired
            .as_ref()
            .map_or(0, RetiredBitmap::retained_bytes)
    }

    /// Takes the retirement bitmap out for one traversal (zero double counting).
    pub(crate) fn take_retired(&mut self) -> Option<RetiredBitmap> {
        self.retired.take()
    }

    /// Restores the bitmap that [`Self::take_retired`] leased out.
    pub(crate) fn put_retired(&mut self, bitmap: RetiredBitmap) {
        self.retired = Some(bitmap);
    }

    pub(crate) fn rowid_map(&self) -> Option<&RowidMap> {
        self.rowid_map.as_ref()
    }

    /// Installs a validated rowid map; the caller already admitted its bytes.
    pub(crate) fn set_rowid_map(&mut self, map: RowidMap) {
        self.rowid_map = Some(map);
    }

    /// Pins the rowid map across slab bucket growth for one filtered traversal.
    pub(crate) fn set_pin_rowid_map(&mut self, pin: bool) {
        self.pin_rowid_map = pin;
    }

    /// Test-only view of the filtered-traversal pin, so the commit path can be
    /// proved to never hand a pinned entry to the next operation.
    #[cfg(test)]
    pub(crate) fn is_rowid_map_pinned(&self) -> bool {
        self.pin_rowid_map
    }

    /// Retained bytes of the cached rowid map, zero when absent.
    fn rowid_map_bytes(&self) -> usize {
        self.rowid_map.as_ref().map_or(0, RowidMap::retained_bytes)
    }

    pub(crate) fn is_quantized(&self) -> bool {
        matches!(self.quant, CachedQuantState::Quantized { .. })
    }

    /// The quantized header, first slab id, layout and parameters, if any.
    pub(crate) fn quant_params(&self) -> Option<(&CodeHeader, u32, CodeSlabs, &CachedQuantParams)> {
        match &self.quant {
            CachedQuantState::Unquantized => None,
            CachedQuantState::Quantized {
                header,
                first_code_slab,
                layout,
                params,
                ..
            } => Some((header, *first_code_slab, *layout, params)),
        }
    }

    /// The parameters and the slab store together, so a warm traversal can score
    /// from the cached parameters and admit misses into the same generation's
    /// slabs without borrowing the cache twice.
    // Retained inspection surface: the query path reads entries directly,
    // so these accessors only exist for the cache contract assertions.
    #[allow(dead_code)]
    pub(crate) fn quant_and_slabs_mut(
        &mut self,
    ) -> Option<(
        &CodeHeader,
        u32,
        CodeSlabs,
        &mut CachedQuantParams,
        &mut SlabCache,
    )> {
        match &mut self.quant {
            CachedQuantState::Unquantized => None,
            CachedQuantState::Quantized {
                header,
                first_code_slab,
                layout,
                params,
                slabs,
            } => Some((header, *first_code_slab, *layout, params, slabs)),
        }
    }

    pub(crate) fn get_slab(&self, slab: u32) -> Option<&[u8]> {
        match &self.quant {
            CachedQuantState::Unquantized => None,
            CachedQuantState::Quantized { slabs, .. } => slabs.get(slab),
        }
    }

    /// Admits one code slab while it fits `cap`, and restores the hard cap if the
    /// bucket growth of an attempted admission - successful or declined - would
    /// otherwise overshoot it.
    pub(crate) fn try_insert_slab(&mut self, slab: u32, payload: &[u8], cap: usize) -> bool {
        if self.retained_bytes() > cap && !self.shrink_to(cap) {
            return false;
        }
        let remaining = cap.saturating_sub(self.retained_bytes());
        let admitted = match &mut self.quant {
            CachedQuantState::Unquantized => false,
            CachedQuantState::Quantized { slabs, .. } => slabs.try_insert(slab, payload, remaining),
        };
        if !admitted {
            // A failed reservation can still have grown the map buckets, so the
            // decline re-establishes the cap instead of returning over budget.
            // This mirrors try_insert_slab_boxed's post-failure guard.
            if self.retained_bytes() > cap {
                let _ = self.shrink_to(cap);
            }
            return false;
        }
        if self.retained_bytes() <= cap {
            return true;
        }
        // A map or order growth can reserve more than the per-entry overhead
        // already charges, so re-establish the cap deterministically.
        self.shrink_to(cap) && self.get_slab(slab).is_some()
    }

    /// Whether a slab of `payload_len` bytes could still be admitted under `cap`.
    ///
    /// This is the copy-free fast path's pre-check: a `true` answer lets the
    /// caller read one missed slab directly into the box it hands over, with no
    /// intermediate buffer. It deliberately ignores the bucket growth a
    /// successful admission may cause, which [Self::try_insert_slab_boxed]
    /// re-checks after the move; a `true` answer therefore never risks the cap
    /// invariant, and a `false` answer only sends the caller to its own reusable
    /// scratch buffer.
    pub(crate) fn can_admit_slab(&self, payload_len: usize, cap: usize) -> bool {
        if !self.is_quantized() {
            return false;
        }
        self.retained_bytes()
            .saturating_add(SlabCache::entry_bytes(payload_len))
            <= cap
    }

    /// Admits one code slab by moving its box into the store.
    ///
    /// The caller reads the slab straight into that box, so an admitted miss costs
    /// exactly one copy (SQLite's own read into the caller's buffer) instead of the
    /// two a read-then-insert sequence produces. `Err` hands the box straight
    /// back: the caller scores from the same bytes, and the cap has already been
    /// re-established, so a declined admission can never leave the cache over
    /// budget and never forces a re-read.
    pub(crate) fn try_insert_slab_boxed(
        &mut self,
        slab: u32,
        payload: Box<[u8]>,
        cap: usize,
    ) -> core::result::Result<(), Box<[u8]>> {
        if self.get_slab(slab).is_some() {
            // The generation is immutable, so the resident bytes already are
            // these bytes: keep them and drop the duplicate.
            return Ok(());
        }
        if self.retained_bytes() > cap && !self.shrink_to(cap) {
            return Err(payload);
        }
        let remaining = cap.saturating_sub(self.retained_bytes());
        let admitted = match &mut self.quant {
            CachedQuantState::Unquantized => return Err(payload),
            CachedQuantState::Quantized { slabs, .. } => {
                slabs.try_insert_boxed(slab, payload, remaining)
            }
        };
        if let Err(payload) = admitted {
            // A failed reservation can still have grown the map buckets, so the
            // decline re-establishes the cap instead of returning over budget.
            if self.retained_bytes() > cap {
                let _ = self.shrink_to(cap);
            }
            return Err(payload);
        }
        if self.retained_bytes() <= cap {
            return Ok(());
        }
        // Bucket or order growth can reserve more than the per-entry overhead
        // already charges. Take the just-admitted bytes back out, re-establish the
        // cap deterministically (the base fits it, so this cannot fail) and hand
        // them back, exactly as a declined admission would.
        match self.take_slab(slab) {
            Some(payload) => {
                let _ = self.shrink_to(cap);
                Err(payload)
            }
            // Defensive: the store cannot hold a slab without retaining it, so this
            // arm only fires if an invariant broke. Reachable or not, the caller
            // must not receive bytes the cache has already released.
            None => {
                let _ = self.shrink_to(cap);
                Ok(())
            }
        }
    }

    /// Removes one resident slab and returns its bytes, releasing its charge.
    fn take_slab(&mut self, slab: u32) -> Option<Box<[u8]>> {
        match &mut self.quant {
            CachedQuantState::Unquantized => None,
            CachedQuantState::Quantized { slabs, .. } => slabs.take(slab),
        }
    }

    pub(crate) fn get_adj(&self, node: u32) -> Option<&[u32]> {
        self.adj.get(node)
    }

    // Retained inspection surface: the query path reads entries directly,
    // so these accessors only exist for the cache contract assertions.
    #[allow(dead_code)]
    pub(crate) fn adj_len(&self) -> usize {
        self.adj.len()
    }

    /// Admits one node's compact neighbour ids while they fit `cap`, and restores
    /// the hard cap if a failed admission grew the map buckets anyway.
    pub(crate) fn try_insert_adj(&mut self, node: u32, neighbors: &[u32], cap: usize) -> bool {
        if self.retained_bytes() > cap && !self.shrink_to(cap) {
            return false;
        }
        let remaining = cap.saturating_sub(self.retained_bytes());
        if !self.adj.try_insert(node, neighbors, remaining) {
            // A failed reservation can still have grown the map buckets, so the
            // decline re-establishes the cap instead of returning over budget.
            // This mirrors try_insert_slab_boxed's post-failure guard.
            if self.retained_bytes() > cap {
                let _ = self.shrink_to(cap);
            }
            return false;
        }
        if self.retained_bytes() <= cap {
            return true;
        }
        self.shrink_to(cap) && self.adj.contains(node)
    }

    /// Drops the most recently inserted code slab; `false` when none is left.
    fn pop_latest_slab(&mut self) -> bool {
        match &mut self.quant {
            CachedQuantState::Unquantized => false,
            CachedQuantState::Quantized { slabs, .. } => slabs.pop_latest(),
        }
    }

    /// Fallibly rebuilds the surviving stores into minimally sized containers.
    fn rebuild_shrunk_maps(&mut self) -> bool {
        match &mut self.quant {
            CachedQuantState::Unquantized => {}
            CachedQuantState::Quantized { slabs, .. } => {
                if !slabs.rebuild_shrunk() {
                    return false;
                }
            }
        }
        self.adj.rebuild_shrunk()
    }

    /// Deterministically shrinks this cache until `retained_bytes() <= cap`.
    ///
    /// `false` means the cache cannot represent this budget at all; the caller
    /// then drops it instead of serving from a cache that exceeds `cache_bytes`.
    /// Adjacency lists go first, then the unpinned rowid map, then code slabs,
    /// always most-recently-inserted first, so the medoid-adjacent upper-graph
    /// hubs every traversal starts from are the last thing released. The
    /// retirement bitmap is never dropped: it is the authority-free liveness
    /// input every graph route needs.
    pub(crate) fn shrink_to(&mut self, cap: usize) -> bool {
        let keep_rowid_map = self.pin_rowid_map;
        self.shrink_to_inner(cap, keep_rowid_map)
    }

    fn shrink_to_inner(&mut self, cap: usize, keep_rowid_map: bool) -> bool {
        if self
            .base_bytes()
            .saturating_add(self.retired_bytes())
            .saturating_add(self.rowid_map_bytes())
            > cap
            && keep_rowid_map
        {
            return false;
        }
        if self.base_bytes().saturating_add(self.retired_bytes()) > cap {
            return false;
        }
        loop {
            if self.retained_bytes() <= cap {
                return true;
            }
            if self.adj.pop_latest() {
                continue;
            }
            if !keep_rowid_map && self.rowid_map.take().is_some() {
                continue;
            }
            if self.pop_latest_slab() {
                continue;
            }
            // No entry can be released: the bytes left are the base, the retired
            // bitmap and bucket slack, which an emptied store has already
            // returned. Rebuild the survivors into minimal containers (fallibly)
            // so slack stops counting, and decline - never overspend - if that
            // fails or is not enough.
            if !self.rebuild_shrunk_maps() {
                return false;
            }
            return self.retained_bytes() <= cap;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::diskann_build::BuildMetric;
    use crate::diskann_quant::EffectiveQuantizer;

    fn key() -> CacheKey {
        CacheKey {
            instance_id: [0x11; 16],
            generation_id: 7,
            source_revision: 3,
            source_hash: [0x22; 32],
            config_hash: [0x33; 32],
            total_count: 1_000,
            root_local_id: 42,
            total_changes: 9,
            shadow_stamp: ShadowStamp {
                tables: 10,
                rootpage_sum: 4_242,
            },
            data_version: 5,
            schema_version: 6,
            retired_count: 12,
        }
    }

    fn header() -> CodeHeader {
        CodeHeader {
            effective_kind: EffectiveQuantizer::Pq,
            metric: BuildMetric::L2Squared,
            dim: 8,
            population: 16,
            code_stride: 8,
            vectors_per_slab: 8,
            param_chunks: 1,
            code_slabs: 2,
            pq_chunks_m: 2,
            pq_centers_k: 8,
            param_total_bytes: 64,
            params_hash64: 0,
            codes_hash64: 0,
        }
    }

    fn layout() -> CodeSlabs {
        CodeSlabs {
            stride: 8,
            per_slab: 8,
            population: 16,
            code_slabs: 2,
        }
    }

    /// A parameter block consistent with [`header`]: two PQ chunks over eight
    /// dimensions with eight centers, so the header-only estimate really is an
    /// upper bound on what is retained.
    fn params() -> CachedQuantParams {
        CachedQuantParams::Pq {
            header: header(),
            metric: BuildMetric::L2Squared,
            offsets: vec![0, 4],
            pivots: vec![0.0; 8 * 8],
            root_code: vec![0u8; 2],
        }
    }

    fn quantized() -> NavCache {
        NavCache::new_quantized(key(), header(), 0, layout(), params())
    }

    #[test]
    fn cache_key_matches_only_when_every_field_matches() {
        assert_eq!(key(), key());
        let mut variants: Vec<(&str, CacheKey)> = Vec::new();
        let mut changed = key();
        changed.instance_id = [0x12; 16];
        variants.push(("instance_id", changed));
        let mut changed = key();
        changed.generation_id += 1;
        variants.push(("generation_id", changed));
        let mut changed = key();
        changed.source_revision += 1;
        variants.push(("source_revision", changed));
        let mut changed = key();
        changed.source_hash = [0x23; 32];
        variants.push(("source_hash", changed));
        let mut changed = key();
        changed.config_hash = [0x34; 32];
        variants.push(("config_hash", changed));
        let mut changed = key();
        changed.total_count += 1;
        variants.push(("total_count", changed));
        let mut changed = key();
        changed.root_local_id += 1;
        variants.push(("root_local_id", changed));
        let mut changed = key();
        changed.total_changes += 1;
        variants.push(("total_changes", changed));
        let mut changed = key();
        changed.shadow_stamp = ShadowStamp {
            tables: 9,
            rootpage_sum: 4_242,
        };
        variants.push(("shadow_stamp.tables", changed));
        let mut changed = key();
        changed.shadow_stamp = ShadowStamp {
            tables: 10,
            rootpage_sum: 4_243,
        };
        variants.push(("shadow_stamp.rootpage_sum", changed));
        let mut changed = key();
        changed.data_version += 1;
        variants.push(("data_version", changed));
        let mut changed = key();
        changed.schema_version += 1;
        variants.push(("schema_version", changed));
        let mut changed = key();
        changed.retired_count += 1;
        variants.push(("retired_count", changed));
        // All twelve fields (with both shadow-stamp components) participate, so
        // no variant may compare equal to the key it was derived from.
        assert_eq!(variants.len(), 13);
        for (field, variant) in variants {
            assert_ne!(key(), variant, "{field} must invalidate the cache");
        }
        // Zero is a real value, not a "missing" sentinel.
        let mut zeroed = key();
        zeroed.total_changes = 0;
        zeroed.data_version = 0;
        zeroed.schema_version = 0;
        let mut moved = zeroed;
        moved.total_changes = 1;
        moved.data_version = 1;
        moved.schema_version = 1;
        assert_ne!(zeroed, moved);
        assert_ne!(zeroed, key());
    }

    #[test]
    fn code_slabs_geometry_matches_the_format_6_packing() {
        let packed = layout();
        assert_eq!(packed.local_range(0), Some((0, 8)));
        assert_eq!(packed.local_range(1), Some((8, 16)));
        assert_eq!(packed.local_range(2), None);
        assert_eq!(packed.stored_len(1), Some(8 * 8));
        assert_eq!(packed.stored_len(2), None);
        assert_eq!(packed.slab_of(0), Some(0));
        assert_eq!(packed.slab_of(7), Some(0));
        assert_eq!(packed.slab_of(8), Some(1));
        assert_eq!(packed.slab_of(16), None);
        assert_eq!(packed.slab_of(u64::MAX), None);
        // A trailing partial slab reports only the rows it stores.
        let partial = CodeSlabs {
            stride: 12,
            per_slab: 8,
            population: 20,
            code_slabs: 3,
        };
        assert_eq!(partial.local_range(2), Some((16, 20)));
        assert_eq!(partial.stored_len(2), Some(4 * 12));
        assert_eq!(partial.stored_len(3), None);
        assert_eq!(partial.slab_of(19), Some(2));
        assert_eq!(partial.slab_of(20), None);
        // A degenerate geometry declines instead of panicking or dividing by zero.
        let degenerate = CodeSlabs {
            stride: 4,
            per_slab: 0,
            population: 4,
            code_slabs: 2,
        };
        assert_eq!(degenerate.local_range(0), None);
        assert_eq!(degenerate.stored_len(0), None);
        assert_eq!(degenerate.slab_of(0), None);
    }

    #[test]
    fn an_untouched_cache_allocates_nothing_and_reports_its_base() {
        let unquantized = NavCache::new_unquantized(key());
        assert!(!unquantized.is_quantized());
        assert_eq!(
            unquantized.base_bytes(),
            NavCache::estimated_unquantized_base_bytes()
        );
        assert_eq!(unquantized.retained_bytes(), unquantized.base_bytes());
        assert_eq!(unquantized.map_slack(), 0);
        assert_eq!(unquantized.adj_len(), 0);
        assert!(unquantized.quant_params().is_none());
        assert!(unquantized.get_slab(0).is_none());
        assert!(unquantized.get_adj(0).is_none());

        let cached = quantized();
        assert!(cached.is_quantized());
        assert!(cached.quant_params().is_some());
        assert_eq!(cached.map_slack(), 0);
        assert_eq!(cached.adj_len(), 0);
        assert_eq!(cached.retained_bytes(), cached.base_bytes());
        // The header-only estimate is an upper bound on the real retained base.
        let estimate = NavCache::estimated_quantized_base_bytes(&header()).unwrap();
        assert!(estimate >= cached.base_bytes());
        assert!(estimate >= size_of::<NavCache>());
        // A header that stores no quantizer has no cached parameters at all.
        let mut no_quantizer = header();
        no_quantizer.effective_kind = EffectiveQuantizer::None;
        assert!(NavCache::estimated_quantized_base_bytes(&no_quantizer).is_err());
        // Both stores start with no bytes, no bucket capacity and no order slots.
        let empty_slabs = SlabCache::new();
        assert_eq!(empty_slabs.len(), 0);
        assert!(empty_slabs.is_empty());
        assert_eq!(empty_slabs.bytes(), 0);
        assert_eq!(empty_slabs.map_slack(), 0);
        assert!(empty_slabs.get(0).is_none());
        let empty_adj = AdjCache::new();
        assert_eq!(empty_adj.len(), 0);
        assert!(empty_adj.is_empty());
        assert_eq!(empty_adj.bytes(), 0);
        assert_eq!(empty_adj.map_slack(), 0);
    }

    #[test]
    fn quantized_accessors_expose_the_cached_generation() {
        let mut cached = NavCache::new_quantized(key(), header(), 3, layout(), params());
        let retained = cached.base_bytes();
        {
            let (cached_header, first_code_slab, cached_layout, cached_params) =
                cached.quant_params().expect("quantized cache");
            assert_eq!(*cached_header, header());
            assert_eq!(first_code_slab, 3);
            assert_eq!(cached_layout, layout());
            assert_eq!(cached_params.retained_bytes(), params().retained_bytes());
        }
        let (cached_header, first_code_slab, cached_layout, cached_params, slabs) = cached
            .quant_and_slabs_mut()
            .expect("a quantized cache exposes its parameters and slab store");
        assert_eq!(*cached_header, header());
        assert_eq!(first_code_slab, 3);
        assert_eq!(cached_layout, layout());
        assert_eq!(cached_params.retained_bytes(), params().retained_bytes());
        assert!(slabs.is_empty());
        assert_eq!(cached.retained_bytes(), retained);
        assert!(cached.try_insert_slab(0, b"codes", usize::MAX));
        assert_eq!(cached.get_slab(0), Some(&b"codes"[..]));
    }

    #[test]
    fn slab_admission_never_exceeds_the_cap() {
        let payload = [0xABu8; 400];
        let charge = SlabCache::entry_bytes(payload.len());
        assert!(charge >= payload.len());
        let cap = quantized().base_bytes() + charge * 3;
        let mut cached = quantized();
        let mut admitted = 0;
        let mut declined = false;
        for slab in 0..40u32 {
            let inserted = cached.try_insert_slab(slab, &payload, cap);
            assert!(
                cached.retained_bytes() <= cap,
                "retained {} exceeds cap {cap} after slab {slab}",
                cached.retained_bytes()
            );
            if inserted {
                assert!(!declined, "an admit-until-full cache never re-opens");
                admitted += 1;
                assert_eq!(cached.get_slab(slab), Some(&payload[..]));
            } else {
                declined = true;
                assert!(cached.get_slab(slab).is_none());
            }
        }
        assert!(admitted >= 2, "the cap admits a few slabs, got {admitted}");
        assert!(admitted < 40, "the cap is spent before every slab fits");
        assert!(cached.get_slab(0).is_some(), "the first slab is retained");
    }

    #[test]
    fn adjacency_admission_never_exceeds_the_cap() {
        let neighbors: Vec<u32> = (0..8).collect();
        let charge = AdjCache::entry_bytes(neighbors.len());
        let cap = NavCache::new_unquantized(key()).base_bytes() + charge * 4;
        let mut cached = NavCache::new_unquantized(key());
        let mut admitted = 0;
        let mut declined = false;
        for node in 0..40u32 {
            let inserted = cached.try_insert_adj(node, &neighbors, cap);
            assert!(
                cached.retained_bytes() <= cap,
                "retained {} exceeds cap {cap} after node {node}",
                cached.retained_bytes()
            );
            if inserted {
                assert!(!declined, "an admit-until-full cache never re-opens");
                admitted += 1;
                assert_eq!(cached.get_adj(node), Some(&neighbors[..]));
            } else {
                declined = true;
                assert!(cached.get_adj(node).is_none());
            }
        }
        assert!(admitted >= 3, "the cap admits a few nodes, got {admitted}");
        assert!(admitted < 40);
        assert!(cached.get_adj(0).is_some(), "the medoid list is retained");
    }

    #[test]
    fn mixed_admission_never_exceeds_the_cap() {
        let payload = [0x5Au8; 200];
        let neighbors: Vec<u32> = (0..4).collect();
        let cap = quantized().base_bytes() + 2_000;
        let mut cached = quantized();
        for step in 0..60u32 {
            if step % 2 == 0 {
                cached.try_insert_slab(step, &payload, cap);
            } else {
                cached.try_insert_adj(step, &neighbors, cap);
            }
            assert!(
                cached.retained_bytes() <= cap,
                "retained {} exceeds cap {cap} at step {step}",
                cached.retained_bytes()
            );
        }
        assert!(cached.adj_len() > 0 && cached.get_slab(0).is_some());
    }

    #[test]
    fn shrink_to_declines_a_cap_below_the_base() {
        let mut cached = quantized();
        let base = cached.base_bytes();
        assert!(base > 0);
        assert!(!cached.shrink_to(base - 1));
        // The refusal leaves the cache exactly as it was: the caller drops it.
        assert_eq!(cached.base_bytes(), base);
        assert!(cached.shrink_to(base));
    }

    #[test]
    fn shrink_to_drops_most_recent_first_and_keeps_early_hubs() {
        let mut cached = quantized();
        let cap = cached.base_bytes() + 6_000;
        for node in 0..8u32 {
            assert!(cached.try_insert_adj(node, &[1, 2, 3, 4], cap));
        }
        for slab in 0..8u32 {
            assert!(cached.try_insert_slab(slab, &[0xC3u8; 400], cap));
        }
        assert_eq!(cached.adj_len(), 8);
        assert!(cached.retained_bytes() <= cap);
        let target = cached.base_bytes() + 1_500;
        assert!(cached.shrink_to(target));
        assert!(cached.retained_bytes() <= target);
        // Adjacency lists go before slabs, always most recent first, so the
        // medoid-adjacent early entries are the last thing released.
        assert_eq!(cached.adj_len(), 0);
        assert!(cached.get_adj(0).is_none());
        assert!(cached.get_adj(7).is_none());
        assert!(cached.get_slab(0).is_some(), "the first slab survives");
        assert!(
            cached.get_slab(7).is_none(),
            "the most recently inserted slab is dropped"
        );
        let survivors: Vec<u32> = (0..8u32)
            .filter(|slab| cached.get_slab(*slab).is_some())
            .collect();
        assert_eq!(
            survivors,
            (0..survivors.len() as u32).collect::<Vec<u32>>(),
            "only the earliest slabs survive"
        );
    }

    #[test]
    fn shrink_to_charges_bucket_slack_instead_of_overspending() {
        let mut cached = quantized();
        let payload = [0u8; 400];
        assert!(cached.try_insert_slab(0, &payload, usize::MAX));
        // Slack is real retained heap: the map buckets and the spare order slots
        // are charged even though no entry uses them.
        assert!(cached.map_slack() > 0);
        assert_eq!(
            cached.retained_bytes(),
            cached.base_bytes() + SlabCache::entry_bytes(payload.len()) + cached.map_slack()
        );
        let payload_only = cached.base_bytes() + SlabCache::entry_bytes(payload.len());
        assert!(cached.retained_bytes() > payload_only);
        // A cap that only fits the payload cannot keep the slab: the slack would
        // silently exceed it, so the deterministic shrink releases the slab.
        assert!(cached.shrink_to(payload_only));
        assert!(cached.retained_bytes() <= payload_only);
        assert!(cached.get_slab(0).is_none());
        assert_eq!(
            cached.map_slack(),
            0,
            "an emptied store releases its buckets"
        );
    }

    #[test]
    fn pop_latest_releases_only_the_newest_entry() {
        let mut slabs = SlabCache::new();
        assert!(slabs.try_insert(1, b"one", usize::MAX));
        assert!(slabs.try_insert(2, b"two", usize::MAX));
        assert_eq!(slabs.len(), 2);
        let bytes = slabs.bytes();
        // The newest insertion is always the victim.
        assert!(slabs.pop_latest());
        assert_eq!(slabs.get(1), Some(&b"one"[..]));
        assert!(slabs.get(2).is_none());
        assert_eq!(slabs.len(), 1);
        assert!(slabs.bytes() < bytes);
        // The last pop returns the containers to their empty, slack-free state.
        assert!(slabs.pop_latest());
        assert!(!slabs.pop_latest(), "an empty store reports no victim");
        assert_eq!(slabs.len(), 0);
        assert_eq!(slabs.bytes(), 0);
        assert_eq!(slabs.map_slack(), 0);
        // The same ordering holds for adjacency lists.
        let mut adj = AdjCache::new();
        assert!(adj.try_insert(1, &[7, 8], usize::MAX));
        assert!(adj.try_insert(2, &[9], usize::MAX));
        assert!(adj.pop_latest());
        assert_eq!(adj.get(1), Some(&[7, 8][..]));
        assert!(adj.get(2).is_none());
        assert!(adj.pop_latest());
        assert_eq!(adj.map_slack(), 0);
        assert_eq!(adj.bytes(), 0);
    }

    #[test]
    fn rebuilt_containers_keep_every_entry_in_order() {
        let mut slabs = SlabCache::new();
        for slab in 0..20u32 {
            assert!(slabs.try_insert(slab, &[slab as u8; 16], usize::MAX));
        }
        let bytes = slabs.bytes();
        let slack = slabs.map_slack();
        assert!(slack > 0);
        assert!(slabs.rebuild_shrunk());
        assert_eq!(slabs.len(), 20);
        assert_eq!(slabs.bytes(), bytes);
        assert!(slabs.map_slack() <= slack);
        for slab in 0..20u32 {
            assert_eq!(slabs.get(slab), Some(&[slab as u8; 16][..]));
        }
        // An already minimal store rebuilds cleanly, and an empty one frees all.
        assert!(slabs.rebuild_shrunk());
        while slabs.pop_latest() {}
        assert_eq!(slabs.len(), 0);
        assert_eq!(slabs.bytes(), 0);
        assert_eq!(slabs.map_slack(), 0);
        assert!(slabs.rebuild_shrunk());
        assert_eq!(slabs.map_slack(), 0);
    }

    #[test]
    fn reinserting_a_cached_slab_is_a_no_op_hit() {
        let mut cached = quantized();
        assert!(cached.try_insert_slab(0, b"first", usize::MAX));
        let retained = cached.retained_bytes();
        assert!(cached.try_insert_slab(0, b"first", usize::MAX));
        assert_eq!(cached.retained_bytes(), retained);
        assert_eq!(cached.get_slab(0), Some(&b"first"[..]));
        // An unquantized cache has no slab store at all.
        let mut unquantized = NavCache::new_unquantized(key());
        assert!(!unquantized.try_insert_slab(0, b"codes", usize::MAX));
        assert!(unquantized.get_slab(0).is_none());
    }

    #[test]
    fn can_admit_slab_tracks_the_remaining_budget_and_needs_a_quantized_store() {
        let payload = [0x4Du8; 256];
        let charge = SlabCache::entry_bytes(payload.len());
        let mut cached = quantized();
        let roomy = cached.base_bytes() + charge * 3;
        // Room for the charge is exactly what the pre-check reports.
        assert!(cached.can_admit_slab(payload.len(), roomy));
        assert!(!cached.can_admit_slab(payload.len(), cached.base_bytes()));
        assert!(cached.try_insert_slab(0, &payload, roomy));
        assert_eq!(cached.get_slab(0), Some(&payload[..]));
        assert!(cached.retained_bytes() <= roomy);
        // Once the budget is spent the pre-check declines the next slab.
        assert!(!cached.can_admit_slab(payload.len(), cached.retained_bytes()));
        // An adjacency-only cache has no slab store, so it can never admit one.
        let unquantized = NavCache::new_unquantized(key());
        assert!(!unquantized.can_admit_slab(payload.len(), usize::MAX));
    }

    #[test]
    fn boxed_admission_moves_the_bytes_and_hands_a_declined_box_back() {
        let payload = [0x77u8; 200];
        let mut cached = quantized();
        let cap = cached.base_bytes() + SlabCache::entry_bytes(payload.len()) * 3;
        assert!(cached.can_admit_slab(payload.len(), cap));
        assert!(cached
            .try_insert_slab_boxed(0, payload.to_vec().into_boxed_slice(), cap)
            .is_ok());
        // The admitted bytes are the caller's bytes, not a second copy of them.
        assert_eq!(cached.get_slab(0), Some(&payload[..]));
        let retained = cached.retained_bytes();
        assert!(retained <= cap);
        // A repeat box for an admitted slab is a no-op hit, never a double charge.
        assert!(cached
            .try_insert_slab_boxed(0, payload.to_vec().into_boxed_slice(), cap)
            .is_ok());
        assert_eq!(cached.retained_bytes(), retained);
        // A spent budget declines and returns the exact bytes for the caller to
        // score from, leaving the cache inside its cap.
        let spent = cached.retained_bytes();
        assert!(!cached.can_admit_slab(payload.len(), spent));
        let handed_back = cached
            .try_insert_slab_boxed(1, payload.to_vec().into_boxed_slice(), spent)
            .expect_err("a spent budget declines the slab");
        assert_eq!(&*handed_back, &payload[..]);
        assert!(cached.get_slab(1).is_none());
        assert!(cached.retained_bytes() <= spent);
        // An adjacency-only cache never takes a box, and gives it back intact.
        let mut unquantized = NavCache::new_unquantized(key());
        let handed_back = unquantized
            .try_insert_slab_boxed(0, payload.to_vec().into_boxed_slice(), usize::MAX)
            .expect_err("an unquantized cache has no slab store");
        assert_eq!(&*handed_back, &payload[..]);
        assert!(unquantized.get_slab(0).is_none());
    }

    #[test]
    fn boxed_admission_never_exceeds_the_cap() {
        let payload = [0x3Bu8; 400];
        let charge = SlabCache::entry_bytes(payload.len());
        let cap = quantized().base_bytes() + charge * 3;
        let mut cached = quantized();
        let mut declines = 0;
        for slab in 0..40u32 {
            let handed_back = cached
                .try_insert_slab_boxed(slab, payload.to_vec().into_boxed_slice(), cap)
                .err();
            assert!(
                cached.retained_bytes() <= cap,
                "retained {} exceeds cap {cap} after slab {slab}",
                cached.retained_bytes()
            );
            match handed_back {
                Some(boxed) => {
                    declines += 1;
                    assert_eq!(&*boxed, &payload[..]);
                    assert!(cached.get_slab(slab).is_none());
                }
                None => assert_eq!(cached.get_slab(slab), Some(&payload[..])),
            }
        }
        assert!(declines > 0, "the cap is spent before every slab fits");
        assert!(cached.get_slab(0).is_some(), "the first slab is retained");
    }

    #[test]
    fn boxed_admission_hands_the_bytes_back_when_bucket_growth_overshoots() {
        let payload = [0x91u8; 96];
        let mut cached = quantized();
        // Room for the entry charge plus ten bytes: the map and order growth of a
        // successful admission always reserves more than that, so the admission has
        // to take its own bytes back instead of overspending the cap.
        let cap = cached.base_bytes() + SlabCache::entry_bytes(payload.len()) + 10;
        assert!(cached.can_admit_slab(payload.len(), cap));
        let handed_back = cached
            .try_insert_slab_boxed(0, payload.to_vec().into_boxed_slice(), cap)
            .expect_err("the growth of the map slack overshoots the cap");
        assert_eq!(&*handed_back, &payload[..]);
        assert!(cached.get_slab(0).is_none());
        assert!(cached.retained_bytes() <= cap);
        // The same cache still admits nothing else at that cap, and never grows.
        assert!(cached
            .try_insert_slab_boxed(1, payload.to_vec().into_boxed_slice(), cap)
            .is_err());
        assert!(cached.retained_bytes() <= cap);
    }

    #[test]
    fn taking_a_slab_releases_its_charge_and_its_order_slot() {
        let mut slabs = SlabCache::new();
        assert!(slabs.try_insert(1, b"one", usize::MAX));
        assert!(slabs.try_insert(2, b"two", usize::MAX));
        let bytes = slabs.bytes();
        let taken = slabs.take(1).expect("the first slab is resident");
        assert_eq!(&*taken, b"one");
        assert_eq!(slabs.len(), 1);
        assert!(slabs.bytes() < bytes);
        assert!(slabs.get(2).is_some());
        assert!(
            slabs.take(1).is_none(),
            "a released slab cannot be taken twice"
        );
        // Taking the last entry returns the store to its slack-free state.
        assert!(slabs.take(2).is_some());
        assert_eq!(slabs.bytes(), 0);
        assert_eq!(slabs.map_slack(), 0);
        // A boxed admission at a cap the box alone exactly fills keeps working.
        let mut cached = quantized();
        assert!(cached
            .try_insert_slab_boxed(3, b"codes".to_vec().into_boxed_slice(), usize::MAX)
            .is_ok());
        assert_eq!(cached.get_slab(3), Some(&b"codes"[..]));
    }

    #[test]
    fn retired_bitmap_boundaries_duplicates_and_bytes() {
        for total in [0u32, 1, 63, 64, 65, 500_000] {
            let mut bitmap = RetiredBitmap::try_new(total).expect("bitmap");
            assert_eq!(bitmap.count(), 0);
            assert!(
                bitmap.retained_bytes()
                    >= RetiredBitmap::estimated_bytes(u64::from(total)).unwrap()
            );
            assert!(!bitmap.contains_native(total));
            assert!(!bitmap.insert(total), "an out-of-range id is rejected");
            if total > 0 {
                assert!(bitmap.insert(0));
                assert!(!bitmap.insert(0), "a duplicate id is rejected");
                assert!(bitmap.contains_native(0));
                assert_eq!(bitmap.count(), 1);
            }
            if total > 1 {
                assert!(bitmap.insert(total - 1));
                assert!(bitmap.contains_native(total - 1));
                assert_eq!(bitmap.count(), 2);
            }
        }
        // Every boundary word carries independent bits.
        let mut bitmap = RetiredBitmap::try_new(130).unwrap();
        for native in [0u32, 1, 63, 64, 65, 127, 128, 129] {
            assert!(bitmap.insert(native));
        }
        for native in [0u32, 1, 63, 64, 65, 127, 128, 129] {
            assert!(bitmap.contains_native(native), "{native}");
        }
        for native in [2u32, 62, 66, 126, 130, u32::MAX] {
            assert!(!bitmap.contains_native(native), "{native}");
        }
        assert_eq!(bitmap.count(), 8);
        // The estimated bytes are constant in churn percentage and exact at the
        // defined populations.
        assert_eq!(
            RetiredBitmap::estimated_bytes(100_000).unwrap(),
            (100_000usize.div_ceil(64)) * 8 + size_of::<RetiredBitmap>()
        );
        assert_eq!(
            RetiredBitmap::estimated_bytes(500_000).unwrap(),
            (500_000usize.div_ceil(64)) * 8 + size_of::<RetiredBitmap>()
        );
        assert_eq!(
            RetiredBitmap::estimated_bytes(1_000_000).unwrap(),
            (1_000_000usize.div_ceil(64)) * 8 + size_of::<RetiredBitmap>()
        );
    }

    #[test]
    fn rowid_map_bounds_and_byte_accounting() {
        let map = RowidMap::try_from_vec(vec![7, 9, 11]).unwrap();
        assert_eq!(map.len(), 3);
        assert_eq!(map.get(0), Some(7));
        assert_eq!(map.get(2), Some(11));
        assert_eq!(map.get(3), None);
        assert_eq!(map.get(u32::MAX), None);
        assert_eq!(map.retained_bytes(), 3 * 8 + size_of::<RowidMap>());
        assert_eq!(RowidMap::estimated_bytes(3).unwrap(), map.retained_bytes());
        // A non-exact capacity is rejected rather than silently over-charging.
        let mut slack = Vec::with_capacity(8);
        slack.push(1u64);
        assert!(RowidMap::try_from_vec(slack).is_err());
        assert_eq!(RowidMap::estimated_bytes(0).unwrap(), size_of::<RowidMap>());
    }

    #[test]
    fn shrink_drops_rowid_map_before_slabs_and_never_when_pinned() {
        let payload = [0xABu8; 400];
        let mut cached = quantized();
        let map = RowidMap::try_from_vec(vec![0; 16]).unwrap();
        let map_bytes = map.retained_bytes();
        cached.set_rowid_map(map);
        let cap = cached.base_bytes() + map_bytes + 6_000;
        for node in 0..4u32 {
            assert!(cached.try_insert_adj(node, &[1, 2], cap));
        }
        for slab in 0..4u32 {
            assert!(cached.try_insert_slab(slab, &payload, cap));
        }
        // Unpinned shrink releases adjacency, then the rowid map, then slabs.
        assert!(cached.shrink_to(cached.base_bytes() + 1_000));
        assert!(cached.rowid_map().is_none());
        assert!(cached.get_slab(0).is_some());

        // A pinned map survives adjacency and slab eviction until it alone no
        // longer fits.
        let mut cached = quantized();
        let map = RowidMap::try_from_vec(vec![0; 16]).unwrap();
        let map_bytes = map.retained_bytes();
        cached.set_rowid_map(map);
        cached.set_pin_rowid_map(true);
        let cap = cached.base_bytes() + map_bytes + 6_000;
        for node in 0..4u32 {
            assert!(cached.try_insert_adj(node, &[1, 2], cap));
        }
        for slab in 0..4u32 {
            assert!(cached.try_insert_slab(slab, &payload, cap));
        }
        // Force bucket-growth repair by inserting one more slab at a cap that
        // the new entry no longer fits: it declines without dropping the map.
        assert!(!cached.can_admit_slab(400, cached.retained_bytes() + 8));
        let _ = cached.try_insert_slab(9, &payload, cached.retained_bytes() + 8);
        assert!(cached.rowid_map().is_some());
        assert!(cached.shrink_to(cached.base_bytes() + map_bytes));
        assert!(cached.rowid_map().is_some());
        assert_eq!(cached.adj_len(), 0);
        assert_eq!(
            cached.retained_bytes(),
            cached.base_bytes() + map_bytes,
            "only the pinned map and base survive"
        );
        assert!(!cached.shrink_to(cached.base_bytes()));
    }

    #[test]
    fn leased_retired_bitmap_is_excluded_then_restored() {
        let mut cached = quantized();
        let mut bitmap = RetiredBitmap::try_new(16).unwrap();
        assert!(bitmap.insert(3));
        let bytes = bitmap.retained_bytes();
        cached.put_retired(bitmap);
        assert_eq!(cached.retired_bytes(), bytes);
        let taken = cached.take_retired().expect("retired bitmap");
        assert_eq!(cached.retired_bytes(), 0);
        assert!(taken.contains_native(3));
        cached.put_retired(taken);
        assert_eq!(cached.retired_bytes(), bytes);
        // A retired bitmap is never the victim of a shrink.
        assert!(cached.shrink_to(cached.base_bytes() + bytes));
        assert_eq!(cached.retired_bytes(), bytes);
    }
}
