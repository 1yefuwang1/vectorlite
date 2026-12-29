use super::*;

/// The one `Generation` identity a lazy projection re-validates per row.
///
/// Only the immutable fields `exact_identity` proves are carried: the projection
/// stores no SQLite handle and no borrowed state.
pub(super) fn lazy_generation(lazy: &LazyProjection) -> Generation {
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
pub(super) fn evict_lazy_state(table: &DiskAnnTable) {
    table.evict_query_statements();
    table.evict_nav_cache();
}

/// Admits one finished cold reader into its slot inside the disjoint cap.
///
/// A refused admission finalizes the statement, so a lazy reader can never grow
/// the pool past `admitted_cap` and never encroaches on `NavCache`.
pub(super) fn admit_lazy_slot(table: &DiskAnnTable, slot: usize, statement: Statement<'static>) {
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
pub(super) fn read_lazy_schema_version(table: &DiskAnnTable) -> Result<Option<i64>> {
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
pub(super) fn lazy_shadow_stamp(table: &DiskAnnTable, lazy: &LazyProjection) -> Result<()> {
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
pub(super) fn lazy_fast_path_clears(stamp: Option<i64>, observed: Option<i64>) -> bool {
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
pub(super) fn lazy_mutation_guard(table: &DiskAnnTable, lazy: &LazyProjection) -> Result<()> {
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
pub(super) fn lazy_exact_point(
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
pub(super) fn project_lazy_row_inner<'a>(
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
