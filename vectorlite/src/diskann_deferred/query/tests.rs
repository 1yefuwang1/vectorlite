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

// --- Format-7 adjacency, code slabs and top-R collector (D6, D10) -------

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
    assert!(decode_u32_ids(&bytes[..bytes.len() - 1], physical, None, physical as u32).is_err());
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
        build: DiskAnnBuildParams::from_options(&crate::index_options::DiskAnnOptions::default()),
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
        let error = assert_corrupt(fast_retirement_state(3, retired, false, SNAPSHOT, REVISION));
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

/// Format 7 addresses every point read by the packed `node_key` and keeps the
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
    // Format 7 neighbours are four-byte slots: a physical degree of 41 caps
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
    assert!(stream.contains("WHERE n.node_key BETWEEN ?1 AND ?2 AND n.state=0 ORDER BY n.node_key"));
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

/// Format 7 binds all ten shadow tables in one prepared stamp statement.
#[test]
fn shadow_stamp_sql_binds_the_ten_shadow_tables_once() {
    let names = test_storage_names();
    let bases = names.shadow_bases();
    assert_eq!(bases.len(), 10, "Format 7 has ten shadow tables");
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
    // A Format-5 guard matched nine tables; Format 7 must match ten.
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
    let source = concat!(
        include_str!("mod.rs"),
        include_str!("counters.rs"),
        include_str!("pool.rs"),
        include_str!("shapes.rs"),
        include_str!("exact.rs"),
        include_str!("navigation.rs"),
        include_str!("eligibility.rs"),
        include_str!("knn.rs"),
        include_str!("projection.rs"),
    );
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
        build: DiskAnnBuildParams::from_options(&crate::index_options::DiskAnnOptions::default()),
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
    assert_eq!(commit_stage(QSLOT_RERANK_CHUNK), CommitStage::TierB);
    assert_eq!(commit_stage(QSLOT_EXACT_IN_CHUNK), CommitStage::TierB);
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
    let table = crate::diskann_store::test_table(crate::index_options::DiskAnnOptions::default());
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
    let table = crate::diskann_store::test_table(crate::index_options::DiskAnnOptions::default());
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
    let table = crate::diskann_store::test_table(crate::index_options::DiskAnnOptions::default());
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
    crate::sqlite::host_fixture::script_next(Some(envelope.cold_room() + 1), 0, frozen_root_rows());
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
    let table = crate::diskann_store::test_table(crate::index_options::DiskAnnOptions::default());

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
    let source = concat!(
        include_str!("mod.rs"),
        include_str!("counters.rs"),
        include_str!("pool.rs"),
        include_str!("shapes.rs"),
        include_str!("exact.rs"),
        include_str!("navigation.rs"),
        include_str!("eligibility.rs"),
        include_str!("knn.rs"),
        include_str!("projection.rs"),
    );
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
    let table = crate::diskann_store::test_table(crate::index_options::DiskAnnOptions::default());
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
    let table = crate::diskann_store::test_table(crate::index_options::DiskAnnOptions::default());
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
    let table = crate::diskann_store::test_table(crate::index_options::DiskAnnOptions::default());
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
    assert_eq!(QSLOT_RERANK_CHUNK, QSLOT_ROOT_NODE + 1);
    assert_eq!(QSLOT_EXACT_IN_CHUNK, QSLOT_RERANK_CHUNK + 1);
    assert_eq!(QUERY_SLOTS, QSLOT_EXACT_IN_CHUNK + 1);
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
    let table = crate::diskann_store::test_table(crate::index_options::DiskAnnOptions::default());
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
        adj_scratch: Vec::new(),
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
    let table = crate::diskann_store::test_table(crate::index_options::DiskAnnOptions::default());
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
