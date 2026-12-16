//! Off-by-default, allocator-level live-requested-bytes accounting.
//!
//! This module is compiled only with the `memtrace` cargo feature. The counting
//! allocator is intentionally process-global: the build allocates on the SQLite
//! callback thread, the coordinator thread and the private runtime's worker thread,
//! and the trace must attribute every one of those allocations. The counter tracks
//! requested bytes, not allocator-internal physical residency or RSS.
#![cfg(feature = "memtrace")]

use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicUsize, Ordering};

use serde::Serialize;

/// Build phases in the order the plan names them. The phase tag is a global
/// atomic because allocations may occur on any of the build's threads.
pub(crate) const PHASE_MATERIALIZE: usize = 0;
pub(crate) const PHASE_MEDOID: usize = 1;
pub(crate) const PHASE_INSERT: usize = 2;
pub(crate) const PHASE_PRUNE: usize = 3;
pub(crate) const PHASE_EXTRACT: usize = 4;
pub(crate) const PHASE_RELABEL: usize = 5;
pub(crate) const PHASE_QUANTIZE: usize = 6;
pub(crate) const PHASE_HANDOFF: usize = 7;

const PHASE_NAMES: [&str; 8] = [
    "materialize",
    "medoid",
    "insert",
    "prune",
    "extract",
    "relabel",
    "quantize",
    "handoff",
];

/// One phase's allocator high-water mark. `peak_requested_bytes` is reset to the
/// live total when the phase is entered, so retained buffers are carried across a
/// phase boundary instead of being counted twice.
#[derive(Debug, Clone, Serialize)]
pub(crate) struct PhaseTrace {
    pub(crate) phase: &'static str,
    pub(crate) live_at_entry_bytes: usize,
    pub(crate) peak_requested_bytes: usize,
}

/// A whole-build allocator census. All values are requested bytes.
#[derive(Debug, Clone, Serialize)]
pub(crate) struct Trace {
    pub(crate) baseline_requested_bytes: usize,
    pub(crate) live_requested_bytes: usize,
    pub(crate) peak_requested_bytes: usize,
    pub(crate) phases: Vec<PhaseTrace>,
}

/// A reusable counter, separated from the process-global instance so unit tests
/// can exercise realloc/phase transitions without racing unrelated test threads.
#[derive(Debug)]
struct Counter {
    live: AtomicUsize,
    peak: AtomicUsize,
    baseline: AtomicUsize,
    active_phase: AtomicUsize,
    phases: [AtomicUsize; PHASE_NAMES.len()],
    entries: [AtomicUsize; PHASE_NAMES.len()],
}

impl Counter {
    const fn new() -> Self {
        #[allow(clippy::declare_interior_mutable_const)]
        const ZERO: AtomicUsize = AtomicUsize::new(0);
        Self {
            live: AtomicUsize::new(0),
            peak: AtomicUsize::new(0),
            baseline: AtomicUsize::new(0),
            active_phase: AtomicUsize::new(0),
            phases: [ZERO; PHASE_NAMES.len()],
            entries: [ZERO; PHASE_NAMES.len()],
        }
    }

    fn bump(&self, value: usize) {
        let mut current = self.peak.load(Ordering::Relaxed);
        while value > current {
            match self.peak.compare_exchange_weak(
                current,
                value,
                Ordering::Relaxed,
                Ordering::Relaxed,
            ) {
                Ok(_) => break,
                Err(observed) => current = observed,
            }
        }
    }

    fn bump_phase(&self, phase: usize, value: usize) {
        let slot = &self.phases[phase];
        let mut current = slot.load(Ordering::Relaxed);
        while value > current {
            match slot.compare_exchange_weak(current, value, Ordering::Relaxed, Ordering::Relaxed) {
                Ok(_) => break,
                Err(observed) => current = observed,
            }
        }
    }

    fn add(&self, bytes: usize) {
        if bytes == 0 {
            return;
        }
        let live = self.live.fetch_add(bytes, Ordering::Relaxed) + bytes;
        self.bump(live);
        let phase = self.active_phase.load(Ordering::Relaxed);
        if phase < PHASE_NAMES.len() {
            self.bump_phase(phase, live);
        }
    }

    fn sub(&self, bytes: usize) {
        if bytes == 0 {
            return;
        }
        // Every deallocation is paired with an earlier successful allocation in
        // the same process, so this cannot underflow. A saturating subtraction
        // would hide an allocator-accounting defect instead of failing loudly.
        let previous = self.live.fetch_sub(bytes, Ordering::Relaxed);
        debug_assert!(previous >= bytes, "memtrace live counter underflow");
    }

    fn resize(&self, old: usize, new: usize) {
        if new >= old {
            self.add(new - old);
        } else {
            self.sub(old - new);
        }
    }

    fn enter(&self, phase: usize) {
        assert!(phase < PHASE_NAMES.len(), "memtrace phase out of range");
        let live = self.live.load(Ordering::Relaxed);
        self.active_phase.store(phase, Ordering::Relaxed);
        self.entries[phase].store(live, Ordering::Relaxed);
        // A phase boundary starts a fresh high-water mark at the current live total;
        // a previous, larger peak for this phase must not survive a re-entry.
        self.phases[phase].store(live, Ordering::Relaxed);
    }

    fn begin(&self) {
        let live = self.live.load(Ordering::Relaxed);
        self.baseline.store(live, Ordering::Relaxed);
        // Every build is a new census: a prior build's global and per-phase peaks must
        // not leak into this one even when the same process runs both.
        self.peak.store(live, Ordering::Relaxed);
        for (peak, entry) in self.phases.iter().zip(self.entries.iter()) {
            peak.store(0, Ordering::Relaxed);
            entry.store(0, Ordering::Relaxed);
        }
        self.enter(PHASE_MATERIALIZE);
    }

    fn snapshot(&self) -> Trace {
        let phases = PHASE_NAMES
            .iter()
            .zip(self.phases.iter())
            .zip(self.entries.iter())
            .map(|((name, peak), entry)| PhaseTrace {
                phase: name,
                live_at_entry_bytes: entry.load(Ordering::Relaxed),
                peak_requested_bytes: peak.load(Ordering::Relaxed),
            })
            .collect();
        Trace {
            baseline_requested_bytes: self.baseline.load(Ordering::Relaxed),
            live_requested_bytes: self.live.load(Ordering::Relaxed),
            peak_requested_bytes: self.peak.load(Ordering::Relaxed),
            phases,
        }
    }
}

static COUNTER: Counter = Counter::new();

/// Mark the start of a build and the initial (materialize) phase. The baseline
/// records pre-build live bytes so a dedicated process can separate them.
pub(crate) fn begin() {
    COUNTER.begin();
}

/// Set the global phase tag and reset that phase's high-water mark to the current
/// live requested bytes.
pub(crate) fn enter(phase: usize) {
    COUNTER.enter(phase);
}

/// Take the whole-build census. Called only after the coordinator is joined.
pub(crate) fn snapshot() -> Trace {
    COUNTER.snapshot()
}

/// Counting global allocator backed by the platform allocator.
struct CountingAllocator;

// SAFETY: every method forwards its caller's valid layout/pointer contract to
// `System` and only observes a successful allocation resizing the live counter.
unsafe impl GlobalAlloc for CountingAllocator {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        // SAFETY: forwarding the caller's valid layout to the system allocator.
        let pointer = unsafe { System.alloc(layout) };
        if !pointer.is_null() {
            COUNTER.add(layout.size());
        }
        pointer
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        // SAFETY: forwarding the caller's valid layout to the system allocator.
        let pointer = unsafe { System.alloc_zeroed(layout) };
        if !pointer.is_null() {
            COUNTER.add(layout.size());
        }
        pointer
    }

    unsafe fn dealloc(&self, pointer: *mut u8, layout: Layout) {
        COUNTER.sub(layout.size());
        // SAFETY: `pointer` was allocated by `System` with this exact layout.
        unsafe { System.dealloc(pointer, layout) }
    }

    unsafe fn realloc(&self, pointer: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        // SAFETY: forwarding the caller's valid pointer/layout/new size pair.
        let resized = unsafe { System.realloc(pointer, layout, new_size) };
        if !resized.is_null() {
            COUNTER.resize(layout.size(), new_size);
        }
        resized
    }
}

#[global_allocator]
static GLOBAL: CountingAllocator = CountingAllocator;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn buffer_spans_phase_handoff_and_zero_sized_allocation_is_neutral() {
        let counter = Counter::new();
        counter.begin();
        counter.enter(PHASE_MATERIALIZE);
        counter.add(4096);
        counter.enter(PHASE_MEDOID);
        // The same buffer is still live across the handoff.
        assert_eq!(
            counter.snapshot().phases[PHASE_MEDOID].peak_requested_bytes,
            4096
        );
        counter.add(1024);
        counter.sub(1024);
        counter.add(0);
        counter.sub(0);
        counter.enter(PHASE_INSERT);
        counter.sub(4096);
        let trace = counter.snapshot();
        assert_eq!(trace.live_requested_bytes, 0);
        assert_eq!(trace.peak_requested_bytes, 5120);
        assert_eq!(trace.phases[PHASE_MATERIALIZE].peak_requested_bytes, 4096);
        assert_eq!(trace.phases[PHASE_MEDOID].peak_requested_bytes, 5120);
        assert_eq!(trace.phases[PHASE_INSERT].peak_requested_bytes, 4096);
    }

    #[test]
    fn successful_and_failed_realloc_preserve_the_exact_live_total() {
        let counter = Counter::new();
        counter.begin();
        counter.add(100);
        counter.resize(100, 250);
        assert_eq!(counter.snapshot().live_requested_bytes, 250);
        counter.resize(250, 64);
        assert_eq!(counter.snapshot().live_requested_bytes, 64);
        // A failed realloc leaves the original allocation live and unchanged.
        counter.resize(64, 64);
        assert_eq!(counter.snapshot().live_requested_bytes, 64);
        assert_eq!(counter.snapshot().peak_requested_bytes, 250);
    }

    #[test]
    fn phase_hwm_resets_to_current_live_and_never_undercounts() {
        let counter = Counter::new();
        counter.begin();
        counter.add(10);
        counter.enter(PHASE_EXTRACT);
        counter.add(5);
        counter.sub(12);
        counter.enter(PHASE_QUANTIZE);
        counter.add(20);
        let trace = counter.snapshot();
        assert_eq!(trace.baseline_requested_bytes, 0);
        assert_eq!(trace.phases[PHASE_EXTRACT].peak_requested_bytes, 15);
        assert_eq!(trace.phases[PHASE_QUANTIZE].peak_requested_bytes, 23);
        assert_eq!(trace.peak_requested_bytes, 23);
    }

    #[test]
    fn begin_resets_every_counter_between_two_consecutive_builds() {
        let counter = Counter::new();
        counter.begin();
        counter.enter(PHASE_INSERT);
        counter.add(8192);
        let first = counter.snapshot();
        assert_eq!(first.peak_requested_bytes, 8192);
        assert_eq!(first.phases[PHASE_INSERT].peak_requested_bytes, 8192);
        counter.sub(8192);
        counter.begin();
        let second = counter.snapshot();
        assert_eq!(second.baseline_requested_bytes, 0);
        assert_eq!(second.live_requested_bytes, 0);
        assert_eq!(second.peak_requested_bytes, 0);
        for phase in &second.phases {
            assert_eq!(phase.peak_requested_bytes, 0, "{}", phase.phase);
            assert_eq!(phase.live_at_entry_bytes, 0, "{}", phase.phase);
        }
    }

    #[test]
    fn allocation_before_begin_does_not_leak_into_later_phase_peaks() {
        let counter = Counter::new();
        counter.add(1 << 20);
        counter.begin();
        let started = counter.snapshot();
        assert_eq!(started.baseline_requested_bytes, 1 << 20);
        // begin() seeds the global peak with the current live total, so the peak is
        // never below the live total even when the build allocates nothing.
        assert_eq!(started.peak_requested_bytes, 1 << 20);
        assert_eq!(
            started.phases[PHASE_MATERIALIZE].peak_requested_bytes,
            1 << 20
        );
        counter.enter(PHASE_EXTRACT);
        counter.add(4096);
        let trace = counter.snapshot();
        assert_eq!(trace.phases[PHASE_EXTRACT].live_at_entry_bytes, 1 << 20);
        assert_eq!(
            trace.phases[PHASE_EXTRACT].peak_requested_bytes,
            (1 << 20) + 4096
        );
        assert_eq!(trace.peak_requested_bytes, (1 << 20) + 4096);
    }

    #[test]
    fn entering_a_phase_resets_that_phase_high_water_to_the_current_live_total() {
        let counter = Counter::new();
        counter.begin();
        counter.enter(PHASE_EXTRACT);
        counter.add(1000);
        counter.enter(PHASE_INSERT);
        counter.sub(900);
        counter.enter(PHASE_EXTRACT);
        let trace = counter.snapshot();
        assert_eq!(trace.live_requested_bytes, 100);
        assert_eq!(trace.phases[PHASE_EXTRACT].live_at_entry_bytes, 100);
        assert_eq!(trace.phases[PHASE_EXTRACT].peak_requested_bytes, 100);
        assert_eq!(trace.phases[PHASE_INSERT].peak_requested_bytes, 1000);
    }

    #[test]
    fn worker_thread_allocation_marker_is_attributed_to_the_active_phase() {
        let counter = Counter::new();
        counter.begin();
        counter.enter(PHASE_INSERT);
        std::thread::scope(|scope| {
            scope.spawn(|| {
                // Simulate an allocator callback on the private runtime worker while
                // the coordinator has globally tagged the insert phase.
                counter.add(4096);
            });
        });
        let trace = counter.snapshot();
        assert_eq!(trace.phases[PHASE_INSERT].peak_requested_bytes, 4096);
        assert_eq!(trace.peak_requested_bytes, 4096);
    }
}
