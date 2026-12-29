use super::*;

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
            // D6.1: the empty route keeps Format 7's frozen-root validation (a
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
            adj_scratch: Vec::new(),
            #[cfg(debug_assertions)]
            phase: Phase::Setup,
        };
        let outcome = (|| -> Result<QueryOutcome> {
            let mut results = if exact_route {
                // No core admission: the exact route only has to keep the owner,
                // the exact/shared readers and the headroom inside cache_bytes.
                // There is no core call and no final top-k loop, so no carry.
                // D6.1 keeps Format 7's frozen-root read for validation only.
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
                    // D6.1: the three-table route keeps Format 7's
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
