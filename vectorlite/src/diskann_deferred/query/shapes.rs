use super::*;

// --- statement shapes -------------------------------------------------------
//
// Format 5 makes the published node row self-contained, so every graph-route
// read is a single-table point lookup. The exact routes keep an indexed
// two-table plan and the D3 fallback keeps HEAD's three-table join shape with
// Format-5 role semantics.

/// Single-table identity columns carried by every node-row reader shape.
pub(super) const NODE_IDENTITY_COLUMNS: &str = "entry_id,public_rowid,state";

/// NodeIdentity: identity columns only, the smallest prefix read.
pub(super) fn node_identity_sql(table: &DiskAnnTable) -> String {
    node_identity_sql_for(table.names())
}

/// Shape-preserving builder for `node_identity_sql`, shared with the unit test.
pub(super) fn node_identity_sql_for(names: &StorageNames) -> String {
    format!(
        "SELECT {NODE_IDENTITY_COLUMNS} FROM {} WHERE node_key=?1",
        names.graph_nodes
    )
}

/// Column positions of the one point reader slot (Slot 1).
///
/// Slot 1 depends on the PUBLISHED generation's quantization but is never a new
/// reader shape (READER_SHAPES = 5): a `quantization=none` generation prepares
/// the nine-column two-table NodeScore shape (no current join), and every other
/// generation prepares the ten-column three-table RerankPoint shape.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct PointColumns {
    /// Column carrying `c.entry_id`, present only on the three-table shape.
    pub(super) current: Option<usize>,
    /// Column carrying the canonical vector byte length.
    pub(super) length: usize,
    /// Column carrying the canonical vector payload.
    pub(super) payload: usize,
}

/// NodeScore (quantization=none): nine columns, two tables, no current join.
pub(super) const NODE_SCORE_COLUMNS: PointColumns = PointColumns {
    current: None,
    length: 7,
    payload: 8,
};

/// RerankPoint (quantized): ten columns, three tables, current entry at 7.
pub(super) const RERANK_POINT_COLUMNS: PointColumns = PointColumns {
    current: Some(7),
    length: 8,
    payload: 9,
};

/// The point-column layout Slot 1 prepares for one generation's quantization.
///
/// The shape follows the published generation, never the table declaration: a
/// maintenance override may have built the serving graph with a different
/// `quantization` than `CREATE VIRTUAL TABLE` declared.
pub(super) fn point_columns(quantization: QuantizationMode) -> PointColumns {
    if quantization == QuantizationMode::None {
        NODE_SCORE_COLUMNS
    } else {
        RERANK_POINT_COLUMNS
    }
}

/// The point-reader SQL Slot 1 prepares for one generation's quantization.
pub(super) fn point_sql(table: &DiskAnnTable, quantization: QuantizationMode) -> String {
    point_sql_for(table.names(), table.vector_bytes(), quantization)
}

/// Shape-preserving builder for `point_sql`, shared with the unit test.
pub(super) fn point_sql_for(
    names: &StorageNames,
    vector_bytes: usize,
    quantization: QuantizationMode,
) -> String {
    if quantization == QuantizationMode::None {
        node_score_sql_for(names, vector_bytes)
    } else {
        rerank_point_sql_for(names, vector_bytes)
    }
}

/// NodeScore: one node-key seek plus the canonical entries row and its vector.
///
/// This is Slot 1 for `quantization=none`: eligibility is the retire-maintained
/// set exactly as Format 5, so scoring never needs the `current` join at all. It
/// keeps the same seven identity/interval columns as RerankPoint and appends the
/// vector length and payload at columns 7 and 8.
///
/// Shape-preserving builder for this Slot 1 form, shared with `point_sql_for`
/// and the unit test.
pub(super) fn node_score_sql_for(names: &StorageNames, vector_bytes: usize) -> String {
    let vector = blob_projection("e.vector", vector_bytes, true);
    format!(
        "SELECT n.entry_id,n.public_rowid,n.state,e.entry_id,e.public_rowid,e.created_revision,e.retired_revision,{vector} FROM {} n LEFT JOIN {} e ON e.entry_id=n.entry_id WHERE n.node_key=?1",
        names.graph_nodes, names.entries
    )
}

/// RerankPoint: one node-key seek plus the canonical entries row and the
/// `current` row that public rowid serves.
///
/// Format 7 keeps the node row payload-free, so a scored candidate's vector is
/// read from `diskann_entries` by the entry id the published node froze at
/// import. The row also carries the creation/retirement interval columns (D10 row
/// 4: interval bounds first, then exact agreement between `retired_revision` and
/// the retire-maintained set) and the `current` entry id for this public rowid.
/// A quantized route requires `c.entry_id == n.entry_id` on every reranked
/// candidate, and a retained RerankPoint is reused with `require_current = false`
/// when a quantized generation declines quantization or stores a kind-0 fallback
/// header, which keeps exactly Format-5's projection-time semantics.
///
/// Shape-preserving builder for this Slot 1 form, shared with `point_sql_for`
/// and the unit test.
pub(super) fn rerank_point_sql_for(names: &StorageNames, vector_bytes: usize) -> String {
    let vector = blob_projection("e.vector", vector_bytes, true);
    format!(
        "SELECT n.entry_id,n.public_rowid,n.state,e.entry_id,e.public_rowid,e.created_revision,e.retired_revision,c.entry_id,{vector} FROM {} n LEFT JOIN {} e ON e.entry_id=n.entry_id LEFT JOIN {} c ON c.public_rowid=n.public_rowid WHERE n.node_key=?1",
        names.graph_nodes, names.entries, names.current
    )
}

/// RootScore: the frozen root's identity columns and inline vector.
///
/// Only the explicit start point still carries a payload on its node row; every
/// other native id is scored from the canonical entries table.
pub(super) fn root_score_sql(table: &DiskAnnTable) -> String {
    root_score_sql_for(table.names(), table.vector_bytes())
}

/// Shape-preserving builder for `root_score_sql`, shared with the unit test.
pub(super) fn root_score_sql_for(names: &StorageNames, vector_bytes: usize) -> String {
    let vector = blob_projection("vector", vector_bytes, true);
    format!(
        "SELECT {NODE_IDENTITY_COLUMNS},{vector} FROM {} WHERE node_key=?1",
        names.graph_nodes
    )
}

/// NodeExpand: identity columns and the adjacency, never the vector payload.
///
/// Format 7 neighbours are four-byte `native_local_id` slots, so the whole-row
/// adjacency bound is `physical_degree * 4` bytes for the GENERATION being
/// read: the bound is an argument because a published override may have built
/// the graph with a different degree than the table declaration.
pub(super) fn node_expand_sql(table: &DiskAnnTable, physical_degree: usize) -> Option<String> {
    node_expand_sql_for(table.names(), physical_degree)
}

/// Shape-preserving builder for `node_expand_sql`, shared with the unit test.
pub(super) fn node_expand_sql_for(names: &StorageNames, physical_degree: usize) -> Option<String> {
    let adjacency = checked_product(physical_degree, 4, "query adjacency").ok()?;
    let neighbors = blob_projection("neighbors", adjacency, false);
    Some(format!(
        "SELECT {NODE_IDENTITY_COLUMNS},{neighbors} FROM {} WHERE node_key=?1",
        names.graph_nodes
    ))
}

/// Three-table fallback with HEAD's join shape. Current membership still decides
/// eligibility because the fallback runs precisely when the retire-maintained set
/// could not be admitted, and the vector payload reverts to the canonical
/// `e.vector` (Format-4 semantics). The row projects the entries interval columns
/// so the restored retirement-consistency checks run on this route too (D10 row
/// 4), and the `n.vector IS NULL` flag reports the root-only node payload shape so
/// role validation can reject a mis-shaped row.
pub(super) fn fallback_sql(table: &DiskAnnTable, vector: bool) -> String {
    fallback_sql_for(table.names(), table.vector_bytes(), vector)
}

/// Shape-preserving builder for `fallback_sql`, shared with the unit test that
/// pins the restored retirement columns (D10 row 4).
pub(super) fn fallback_sql_for(names: &StorageNames, vector_bytes: usize, vector: bool) -> String {
    let payload = if vector {
        // Exactly HEAD's role-dependent payload: the frozen root has no entries
        // row, so its node-row copy is the only source; every live node reverts
        // to the canonical entries vector.
        format!(
            ",{}",
            blob_projection(
                "CASE WHEN n.state=2 THEN n.vector ELSE e.vector END",
                vector_bytes,
                true
            )
        )
    } else {
        String::new()
    };
    format!(
        "SELECT n.entry_id,n.state,n.public_rowid,e.public_rowid,e.created_revision,e.retired_revision,c.entry_id,(n.vector IS NULL){payload} FROM {} n LEFT JOIN {} e ON e.entry_id=n.entry_id LEFT JOIN {} c ON c.public_rowid=e.public_rowid WHERE n.node_key=?1",
        names.graph_nodes, names.entries, names.current
    )
}

/// Indexed exact plan: current's primary key plus the existing
/// UNIQUE(generation_id, entry_id) index on the published nodes. Eligibility is
/// current membership exactly as HEAD, with HEAD's `eligible_sql` interval columns
/// restored: the published rowid, `e.created_revision`, `e.retired_revision` and
/// the current rowid are projected on both shapes, and the vector payload reverts
/// to the canonical entries row (Format-4 semantics), joined by the same entry id.
///
/// The `entries` LEFT JOIN is unconditional — even for `internal_id`'s
/// `vector = false` shape — so the validation column indices are identical on
/// both shapes and a missing entries row is corruption, never a silently shorter
/// row.
pub(super) fn exact_sql(table: &DiskAnnTable, point: bool, vector: bool) -> String {
    exact_sql_for(table.names(), table.vector_bytes(), point, vector)
}

/// Shape-preserving builder for `exact_sql`, shared with the unit test that pins
/// the unconditional entries join and the restored retirement columns.
pub(super) fn exact_sql_for(
    names: &StorageNames,
    vector_bytes: usize,
    point: bool,
    vector: bool,
) -> String {
    let payload = if vector {
        format!(",{}", blob_projection("e.vector", vector_bytes, true))
    } else {
        String::new()
    };
    // The unfiltered stream binds the whole packed generation range
    // (`gen_key_bounds`): one INTEGER PRIMARY KEY range seek with zero
    // `TEMP B-TREE FOR ORDER BY`, and a forged `state=0` row above
    // `total_count` still reaches `exact_identity`, which rejects it.
    let selection = if point {
        "n.generation_id=?1 AND n.state=0 AND c.public_rowid=?2"
    } else {
        "n.node_key BETWEEN ?1 AND ?2 AND n.state=0 ORDER BY n.node_key"
    };
    format!(
        "SELECT n.native_local_id,n.entry_id,n.public_rowid,e.created_revision,e.retired_revision,c.public_rowid{payload} FROM {} n JOIN {} c ON c.entry_id=n.entry_id LEFT JOIN {} e ON e.entry_id=n.entry_id WHERE {selection}",
        names.graph_nodes, names.current, names.entries
    )
}

/// Moves a retained reader through one reuse cycle: reset only.
///
/// Every retained query shape binds all of its parameters unconditionally before
/// it steps (`NodeExpand`/`RerankPoint`/`NodeIdentity` bind the packed `?1`;
/// `ExactUnfiltered` binds the packed `?1`/`?2` range; `ExactPoint` binds the
/// generation id and rowid), so a stale
/// value can never survive into a read. SQLite keeps bindings across `reset()`,
/// so clearing them would re-copy ten strings per read and buy nothing; the
/// write-loop carrier (`LoopStatement::begin`/`resume_writer`) keeps its own
/// `clear_bindings` because its bindings are conditional.
pub(super) fn reset_reader(statement: &mut Statement<'static>) -> Result<()> {
    statement.reset()
}

/// Binds one published node by its packed `node_key`.
///
/// Format 7 addresses a node with one `INTEGER PRIMARY KEY` seek, so the point
/// shapes bind exactly one parameter. `total_count` also bounds the frozen root
/// (`root_local_id = total_count`), and the schema CHECK keeps
/// `native_local_id` inside `u32`, so the cast is the same one import used.
pub(super) fn bind_chunk_node(
    generation: &Generation,
    statement: &mut Statement<'static>,
    slot: usize,
    id: u64,
) -> Result<()> {
    if generation.total_count == 0 || id > generation.total_count {
        return Err(corrupt("DiskANN query local ID exceeds generation"));
    }
    let local =
        u32::try_from(id).map_err(|_| corrupt("DiskANN query local ID exceeds generation"))?;
    statement.bind_i64(slot, pack_gen_key(generation.generation_id, local)?)
}

pub(super) fn exact_chunk_sql(table: &DiskAnnTable, width: usize) -> String {
    let payload = format!(
        ",{}",
        blob_projection("e.vector", table.vector_bytes(), true)
    );
    let placeholders = (0..width)
        .map(|i| format!("?{}", i + 2))
        .collect::<Vec<_>>()
        .join(",");
    format!(
        "SELECT n.native_local_id,n.entry_id,n.public_rowid,e.created_revision,e.retired_revision,c.public_rowid{payload} FROM {} n JOIN {} c ON c.entry_id=n.entry_id LEFT JOIN {} e ON e.entry_id=n.entry_id WHERE n.generation_id=?1 AND n.state=0 AND c.public_rowid IN ({placeholders})",
        table.names().graph_nodes,
        table.names().current,
        table.names().entries
    )
}

pub(super) fn rerank_chunk_sql(
    table: &DiskAnnTable,
    quantization: QuantizationMode,
    width: usize,
) -> String {
    let placeholders = (0..width)
        .map(|i| format!("?{}", i + 1))
        .collect::<Vec<_>>()
        .join(",");
    let names = table.names();
    let vector = blob_projection("e.vector", table.vector_bytes(), true);
    if quantization == QuantizationMode::None {
        format!(
            "SELECT n.entry_id,n.public_rowid,n.state,e.entry_id,e.public_rowid,e.created_revision,e.retired_revision,{vector},n.node_key FROM {} n LEFT JOIN {} e ON e.entry_id=n.entry_id WHERE n.node_key IN ({placeholders})",
            names.graph_nodes, names.entries
        )
    } else {
        format!(
            "SELECT n.entry_id,n.public_rowid,n.state,e.entry_id,e.public_rowid,e.created_revision,e.retired_revision,c.entry_id,{vector},n.node_key FROM {} n LEFT JOIN {} e ON e.entry_id=n.entry_id LEFT JOIN {} c ON c.public_rowid=n.public_rowid WHERE n.node_key IN ({placeholders})",
            names.graph_nodes, names.entries, names.current
        )
    }
}

pub(super) fn bind_node(
    generation: &Generation,
    statement: &mut Statement<'static>,
    id: u64,
) -> Result<()> {
    if generation.total_count == 0 || id > generation.total_count {
        return Err(corrupt("DiskANN query local ID exceeds generation"));
    }
    let local =
        u32::try_from(id).map_err(|_| corrupt("DiskANN query local ID exceeds generation"))?;
    statement.bind_i64(1, pack_gen_key(generation.generation_id, local)?)
}

pub(super) fn optional_id(
    statement: &Statement<'_>,
    column: usize,
    name: &str,
) -> Result<Option<u64>> {
    if statement.column_is_null(column)? {
        Ok(None)
    } else {
        Ok(Some(nonnegative(statement, column, name)?))
    }
}

/// Role/identity validation shared by the single-table node shapes.
///
/// Eligibility is retire-maintained membership, never a per-read join. The entry
/// id is returned alongside the class because the lean layout scores a live
/// candidate from the canonical entries row instead of an inline payload.
pub(super) fn node_identity_of(
    generation: &Generation,
    retired: &Retired,
    statement: &Statement<'_>,
    id: u64,
) -> Result<(NodeState, Option<u64>, Option<u64>)> {
    let state = nonnegative(statement, 2, "query node state")?;
    let entry = optional_id(statement, 0, "query node entry ID")?;
    let rowid = optional_id(statement, 1, "query node rowid")?;
    if Some(id) == generation.root_local_id {
        if state != 2 || entry.is_some() || rowid.is_some() {
            return Err(corrupt("DiskANN explicit frozen root role invalid"));
        }
        return Ok((NodeState::Frozen, None, None));
    }
    if state != 0
        || id >= generation.total_count
        || entry.is_none_or(|value| value == 0)
        || rowid.is_none()
    {
        return Err(corrupt("DiskANN query node role/version invalid"));
    }
    let entry = entry.ok_or_else(|| corrupt("DiskANN query node entry ID missing"))?;
    let rowid = rowid.ok_or_else(|| corrupt("DiskANN query node rowid missing"))?;
    let native =
        u32::try_from(id).map_err(|_| corrupt("DiskANN query local ID exceeds generation"))?;
    if retired.contains_native(native) {
        Ok((NodeState::Deleted, None, Some(entry)))
    } else {
        Ok((NodeState::Live, Some(rowid), Some(entry)))
    }
}

/// Vector payload guard plus decode for a node-row reader positioned on its row.
pub(super) fn node_vector_of(
    table: &DiskAnnTable,
    statement: &mut Statement<'_>,
    length: usize,
    payload: usize,
    decode: &mut Vec<f32>,
    action: &mut dyn FnMut(StoredVector<'_>) -> Result<()>,
) -> Result<()> {
    check_blob(
        statement,
        length,
        payload,
        table.vector_bytes(),
        "query vector",
    )?;
    statement.with_column_blob(payload, |bytes| {
        with_decoded_vector(bytes, table.space().dim, decode, action)
    })?;
    Ok(())
}

/// Four-byte adjacency decode for a NodeExpand row.
///
/// The row also carries identity columns, so the node role is validated first: a
/// missing/dangling or role-shifted node is corruption, never EOF. Every valid
/// target is emitted unchanged and in slot order; retired bridges and the frozen
/// root are never filtered. The only transient buffers are the copied slot blob
/// (4 B per slot), the decoded u32 ids (4 B per slot) and the traversal ids (8 B
/// per slot), which stays inside the unchanged 24 B-per-slot owner term.
pub(super) fn node_expand_of(
    generation: &Generation,
    retired: &Retired,
    statement: &Statement<'_>,
    id: u64,
    ids: &mut Vec<u64>,
) -> Result<()> {
    // The row also carries identity columns; validate the node role so a
    // missing/dangling or role-shifted node is corruption, never EOF.
    node_identity_of(generation, retired, statement, id)?;
    let physical = generation.build.physical_degree();
    let adjacency = checked_product(physical, 4, "query adjacency")?;
    let bytes = bounded_blob(statement, 3, 4, adjacency, false, "neighbors")?;
    let local =
        u32::try_from(id).map_err(|_| corrupt("DiskANN query local ID exceeds generation"))?;
    let root = u32::try_from(generation.total_count)
        .map_err(|_| corrupt("DiskANN generation root exceeds the local ID range"))?;
    // Four-byte `native_local_id` slots: the decoder validates the degree bound,
    // the whole-slot envelope, the frozen-root sentinel, self edges and duplicates
    // in one pass, exactly like the Format-5 pair stream.
    let neighbors = decode_u32_ids(&bytes, physical, Some(local), root)?;
    ids.clear();
    reserve(ids, neighbors.len())?;
    ids.extend(neighbors.into_iter().map(u64::from));
    Ok(())
}

/// Fallback-route classification: HEAD's `classify` asymmetry, kept exactly.
///
/// The fallback runs when the retire-maintained set could not be admitted, so it
/// decides eligibility from `current` and validates the interval columns instead
/// of set membership (D10 row 4):
/// - creation lies inside the frozen snapshot;
/// - when a retirement revision is present it must follow creation and must not
///   exceed the anchored metadata revision;
/// - a still-current entry carrying ANY retirement revision is corruption (HEAD's
///   original rule; the retire-direction tamper is query-visible here too);
/// - a non-current entry is a `Deleted` bridge WITHOUT requiring a revision: a
///   shadow-deleted `current` row is excluded, not corrupt (D10 row 3), which is
///   exactly HEAD's asymmetry.
pub(super) fn fallback_retirement_state(
    created: u64,
    retired_revision: Option<u64>,
    current: bool,
    snapshot_revision: u64,
    revision: u64,
) -> Result<NodeState> {
    if created == 0 || created > snapshot_revision {
        return Err(corrupt("DiskANN graph entry lies outside frozen snapshot"));
    }
    if let Some(retired) = retired_revision {
        if retired <= created || retired > revision {
            return Err(corrupt("DiskANN query immutable interval invalid"));
        }
        if current {
            return Err(corrupt("DiskANN current graph entry is retired"));
        }
    }
    Ok(if current {
        NodeState::Live
    } else {
        NodeState::Deleted
    })
}

/// Format-5 role classification for the three-table fallback. The published
/// columns decide the rowid and role; `current` membership plus HEAD's classify
/// asymmetry decide eligibility, with the retirement interval validated on every
/// scored row.
pub(super) fn fallback_identity_of(
    generation: &Generation,
    revision: u64,
    statement: &Statement<'_>,
    id: u64,
) -> Result<(NodeState, Option<u64>)> {
    let state = nonnegative(statement, 1, "query node state")?;
    let entry = optional_id(statement, 0, "query node entry ID")?;
    let rowid = optional_id(statement, 2, "query node rowid")?;
    // Lean layout: only the frozen root carries an inline vector, so the node's
    // own vector IS NULL flag must be one for a live node and zero for the root.
    let vector_null = nonnegative(statement, 7, "query vector NULL flag")?;
    if Some(id) == generation.root_local_id {
        if state != 2 || entry.is_some() || rowid.is_some() || vector_null != 0 {
            return Err(corrupt("DiskANN explicit frozen root role invalid"));
        }
        return Ok((NodeState::Frozen, None));
    }
    if state != 0
        || id >= generation.total_count
        || entry.is_none_or(|value| value == 0)
        || rowid.is_none()
        || vector_null != 1
    {
        return Err(corrupt("DiskANN query node role/version invalid"));
    }
    // The entries row stays a validation-only join, exactly as HEAD reads it.
    if optional_id(statement, 3, "query original rowid")?.is_none() {
        return Err(corrupt("DiskANN graph entry is missing"));
    }
    let created = nonnegative(statement, 4, "query creation revision")?;
    let retired_revision = optional_id(statement, 5, "query retirement revision")?;
    let current = optional_id(statement, 6, "query current entry ID")?;
    if current == Some(0) {
        return Err(corrupt("DiskANN query current entry is zero"));
    }
    match fallback_retirement_state(
        created,
        retired_revision,
        current == entry,
        generation.source_revision,
        revision,
    )? {
        NodeState::Live => Ok((NodeState::Live, rowid)),
        _ => Ok((NodeState::Deleted, None)),
    }
}

/// HEAD's `eligible_identity` interval rule, restored for the exact and
/// projection routes (T6'/D10 row 4): creation lies inside the frozen snapshot and
/// the entry carries no retirement revision, because an eligible published row can
/// never be retired while a `current` row still points at it.
pub(super) fn eligible_entry_interval(
    created: u64,
    retired_is_null: bool,
    snapshot_revision: u64,
) -> bool {
    created != 0 && created <= snapshot_revision && retired_is_null
}

/// Identity validation for the indexed exact shapes, with HEAD's interval checks
/// restored. The published rowid stays the result label; it must agree with the
/// row `current` serves for this entry, exactly as HEAD compared its entries and
/// current rowids.
pub(super) fn exact_identity(
    generation: &Generation,
    statement: &Statement<'_>,
) -> Result<(u64, u64)> {
    let id = nonnegative(statement, 0, "eligible local ID")?;
    let entry = nonnegative(statement, 1, "eligible entry ID")?;
    let rowid = nonnegative(statement, 2, "eligible original rowid")?;
    let created = nonnegative(statement, 3, "eligible creation revision")?;
    if id >= generation.total_count
        || entry == 0
        || !eligible_entry_interval(
            created,
            statement.column_is_null(4)?,
            generation.source_revision,
        )
        || rowid != nonnegative(statement, 5, "eligible current rowid")?
    {
        return Err(corrupt(
            "DiskANN eligible graph/current/entry identity invalid",
        ));
    }
    Ok((id, rowid))
}

/// One scalar single-table node read: prepare, bind, consume exactly one row,
/// and drain to DONE. Used only when the retained reader for the shape is absent.
pub(super) fn scalar_node_row<T>(
    table: &DiskAnnTable,
    sql: &str,
    generation: &Generation,
    id: u64,
    missing: &'static str,
    not_unique: &'static str,
    action: impl FnOnce(&mut Statement<'static>) -> Result<T>,
) -> Result<T> {
    let mut statement = table.connection().prepare(sql)?;
    let outcome = (|| {
        bind_node(generation, &mut statement, id)?;
        if statement.step()? != Step::Row {
            return Err(corrupt(missing));
        }
        let value = action(&mut statement)?;
        if statement.step()? != Step::Done {
            return Err(corrupt(not_unique));
        }
        Ok(value)
    })();
    finish(statement, outcome)
}

pub(super) fn node_identity_scalar(
    table: &DiskAnnTable,
    generation: &Generation,
    retired: &Retired,
    id: u64,
) -> Result<(NodeState, Option<u64>, Option<u64>)> {
    let sql = node_identity_sql(table);
    scalar_node_row(
        table,
        &sql,
        generation,
        id,
        "DiskANN referenced query node is missing",
        "DiskANN query node identity not unique",
        |statement| node_identity_of(generation, retired, statement, id),
    )
}

/// One retained NodeIdentity-reader execution. Charges nothing: the caller owns
/// the visit accounting.
pub(super) fn node_identity_read(
    generation: &Generation,
    retired: &Retired,
    statement: &mut Statement<'static>,
    id: u64,
) -> Result<(NodeState, Option<u64>, Option<u64>)> {
    reset_reader(statement)?;
    bind_node(generation, statement, id)?;
    if statement.step()? != Step::Row {
        return Err(corrupt("DiskANN referenced query node is missing"));
    }
    let identity = node_identity_of(generation, retired, statement, id)?;
    if statement.step()? != Step::Done {
        return Err(corrupt("DiskANN query node identity not unique"));
    }
    Ok(identity)
}

/// The frozen root is the only node whose vector is still read from its node
/// row: it has no canonical entries row and no adjacency slot identity.
///
/// One `root_score_sql` execution: reset, bind the packed `node_key`, prove the
/// root's role/identity and hand its node-row vector to `action`. It charges
/// nothing (the caller owns the scored-candidate visit) and drains to `DONE`, so
/// a reused `QSLOT_ROOT_SCORE` statement always goes back resettable.
pub(super) fn root_score_read(
    table: &DiskAnnTable,
    generation: &Generation,
    retired: &Retired,
    statement: &mut Statement<'static>,
    id: u64,
    decode: &mut Vec<f32>,
    action: &mut dyn FnMut(StoredVector<'_>) -> Result<()>,
) -> Result<()> {
    reset_reader(statement)?;
    bind_node(generation, statement, id)?;
    if statement.step()? != Step::Row {
        return Err(corrupt("DiskANN referenced root node is missing"));
    }
    node_identity_of(generation, retired, statement, id)?;
    node_vector_of(table, statement, 3, 4, decode, action)?;
    if statement.step()? != Step::Done {
        return Err(corrupt("DiskANN root node not unique"));
    }
    Ok(())
}

/// Fast-route scored-row classification: interval bounds first, then exact
/// agreement between `entries.retired_revision` and the retire-maintained set.
///
/// D10 row 4 / C1(ii), both directions: a retirement revision present while the
/// entry is not in the retire-maintained set is corruption (one rule subsuming
/// both the `<= source_revision` and the `> source_revision` bookkeeping-bypassing
/// shadow edits), and a set member whose revision is NULL is corruption (the
/// symmetric un-retire rule). A set member carrying a validated revision is a
/// `Deleted` navigation bridge: `neighbors()` still returns it, but a search can
/// never return it. Intervals are validated before membership, so a malformed
/// interval on a set member is corruption too.
pub(super) fn fast_retirement_state(
    created: u64,
    retired_revision: Option<u64>,
    in_retired_set: bool,
    snapshot_revision: u64,
    revision: u64,
) -> Result<NodeState> {
    if created == 0 || created > snapshot_revision {
        return Err(corrupt("DiskANN graph entry lies outside frozen snapshot"));
    }
    if retired_revision.is_some_and(|value| value <= created || value > revision) {
        return Err(corrupt("DiskANN query immutable interval invalid"));
    }
    match (retired_revision, in_retired_set) {
        (Some(_), true) => Ok(NodeState::Deleted),
        (None, false) => Ok(NodeState::Live),
        _ => Err(corrupt("DiskANN query retirement bookkeeping disagreement")),
    }
}

/// Validates one positioned RerankPoint row and delivers its class, public
/// rowid, frozen entries identity and canonical FP32 vector to `action`.
///
/// One node-key seek supplies the published identity, one entries primary-key
/// seek supplies the interval columns and the canonical vector, and one
/// `current` primary-key seek supplies the entry that serves this public rowid.
/// `require_current` is true only inside the quantized post-traversal exact
/// rerank, whose contract validates every top-R runner-up before truncation to
/// `k`; `quantization=none` keeps Format-5 projection-time semantics and ignores
/// that column while scoring.
#[allow(clippy::too_many_arguments)]
pub(super) fn rerank_point_of(
    table: &DiskAnnTable,
    generation: &Generation,
    retired: &Retired,
    revision: u64,
    statement: &mut Statement<'_>,
    id: u64,
    columns: PointColumns,
    require_current: bool,
    decode: &mut Vec<f32>,
    action: &mut dyn FnMut(NodeState, u64, u64, StoredVector<'_>) -> Result<()>,
) -> Result<()> {
    let raw_state = nonnegative(statement, 2, "query node state")?;
    let entry = optional_id(statement, 0, "query node entry ID")?;
    let rowid = optional_id(statement, 1, "query node rowid")?;
    // The frozen root has no canonical entries row, so it never takes this shape.
    if Some(id) == generation.root_local_id
        || raw_state != 0
        || id >= generation.total_count
        || entry.is_none_or(|value| value == 0)
        || rowid.is_none()
    {
        return Err(corrupt("DiskANN query node role/version invalid"));
    }
    let entry = entry.ok_or_else(|| corrupt("DiskANN query node entry ID missing"))?;
    let rowid = rowid.ok_or_else(|| corrupt("DiskANN query node rowid missing"))?;
    // The entries row is a validation-only join for identity: it must serve the
    // same entry and the same public rowid the published node froze.
    if optional_id(statement, 3, "query entry ID")? != Some(entry)
        || optional_id(statement, 4, "query original rowid")? != Some(rowid)
    {
        return Err(corrupt("DiskANN query entry identity/rowid mismatch"));
    }
    let created = nonnegative(statement, 5, "query creation revision")?;
    let retired_revision = optional_id(statement, 6, "query retirement revision")?;
    let native =
        u32::try_from(id).map_err(|_| corrupt("DiskANN query local ID exceeds generation"))?;
    // Intervals first, then exact agreement with the retire-maintained set, so a
    // retired navigation bridge stays readable but is never returned.
    let state = fast_retirement_state(
        created,
        retired_revision,
        retired.contains_native(native),
        generation.source_revision,
        revision,
    )?;
    if require_current {
        // Only the three-table RerankPoint shape carries the current entry id;
        // requiring it on the two-table NodeScore shape is a contract violation.
        let Some(current) = columns.current else {
            return Err(corrupt(
                "DiskANN quantized rerank requires the current mapping column",
            ));
        };
        if optional_id(statement, current, "query current entry ID")? != Some(entry) {
            return Err(corrupt(
                "DiskANN current/graph entry disagreement on a reranked candidate",
            ));
        }
    }
    check_blob(
        statement,
        columns.length,
        columns.payload,
        table.vector_bytes(),
        "query vector",
    )?;
    let dimension = table.space().dim;
    statement.with_column_blob(columns.payload, |bytes| {
        with_decoded_vector(bytes, dimension, decode, &mut |vector| {
            action(state, rowid, entry, vector)
        })
    })?;
    Ok(())
}

/// One scalar RerankPoint read. Used only when the retained reader is absent.
#[allow(clippy::too_many_arguments)]
pub(super) fn rerank_point_scalar(
    table: &DiskAnnTable,
    generation: &Generation,
    retired: &Retired,
    revision: u64,
    id: u64,
    columns: PointColumns,
    require_current: bool,
    decode: &mut Vec<f32>,
    action: &mut dyn FnMut(NodeState, u64, u64, StoredVector<'_>) -> Result<()>,
) -> Result<()> {
    let sql = point_sql(table, generation.build.quantization);
    scalar_node_row(
        table,
        &sql,
        generation,
        id,
        "DiskANN referenced query node/entry is missing",
        "DiskANN query node identity not unique",
        move |statement| {
            rerank_point_of(
                table,
                generation,
                retired,
                revision,
                statement,
                id,
                columns,
                require_current,
                decode,
                action,
            )
        },
    )
}

/// One retained RerankPoint-reader execution. Charges nothing: the caller owns
/// the visit accounting.
#[allow(clippy::too_many_arguments)]
pub(super) fn rerank_point_read(
    table: &DiskAnnTable,
    generation: &Generation,
    retired: &Retired,
    revision: u64,
    statement: &mut Statement<'static>,
    id: u64,
    columns: PointColumns,
    require_current: bool,
    decode: &mut Vec<f32>,
    action: &mut dyn FnMut(NodeState, u64, u64, StoredVector<'_>) -> Result<()>,
) -> Result<()> {
    reset_reader(statement)?;
    bind_node(generation, statement, id)?;
    if statement.step()? != Step::Row {
        return Err(corrupt("DiskANN referenced query node/entry is missing"));
    }
    rerank_point_of(
        table,
        generation,
        retired,
        revision,
        statement,
        id,
        columns,
        require_current,
        decode,
        action,
    )?;
    if statement.step()? != Step::Done {
        return Err(corrupt("DiskANN query node identity not unique"));
    }
    Ok(())
}

pub(super) fn node_expand_scalar(
    table: &DiskAnnTable,
    generation: &Generation,
    retired: &Retired,
    id: u64,
    ids: &mut Vec<u64>,
) -> Result<()> {
    let Some(sql) = node_expand_sql(table, generation.build.physical_degree()) else {
        return Err(too_big("DiskANN query adjacency size overflow"));
    };
    scalar_node_row(
        table,
        &sql,
        generation,
        id,
        "DiskANN referenced graph node is missing",
        "DiskANN graph node is not unique",
        |statement| node_expand_of(generation, retired, statement, id, ids),
    )
}

/// One retained NodeExpand-reader execution. Charges nothing: neighbors() owns
/// the single expansion visit.
pub(super) fn node_expand_read(
    generation: &Generation,
    retired: &Retired,
    statement: &mut Statement<'static>,
    id: u64,
    ids: &mut Vec<u64>,
) -> Result<()> {
    reset_reader(statement)?;
    bind_node(generation, statement, id)?;
    if statement.step()? != Step::Row {
        return Err(corrupt("DiskANN referenced graph node is missing"));
    }
    node_expand_of(generation, retired, statement, id, ids)?;
    if statement.step()? != Step::Done {
        return Err(corrupt("DiskANN graph node is not unique"));
    }
    Ok(())
}

pub(super) fn fallback_identity_scalar(
    table: &DiskAnnTable,
    generation: &Generation,
    revision: u64,
    id: u64,
) -> Result<(NodeState, Option<u64>)> {
    let sql = fallback_sql(table, false);
    scalar_node_row(
        table,
        &sql,
        generation,
        id,
        "DiskANN referenced query node/entry missing",
        "DiskANN query node identity not unique",
        |statement| fallback_identity_of(generation, revision, statement, id),
    )
}

pub(super) fn fallback_vector_scalar(
    table: &DiskAnnTable,
    generation: &Generation,
    revision: u64,
    id: u64,
    decode: &mut Vec<f32>,
    action: &mut dyn FnMut(StoredVector<'_>) -> Result<()>,
) -> Result<()> {
    let sql = fallback_sql(table, true);
    scalar_node_row(
        table,
        &sql,
        generation,
        id,
        "DiskANN referenced vector node/entry missing",
        "DiskANN query vector node not unique",
        move |statement| {
            fallback_identity_of(generation, revision, statement, id)?;
            node_vector_of(table, statement, 8, 9, decode, action)
        },
    )
}

/// Proves one projected BLOB column carries exactly the expected byte count.
///
/// The projection exposes the typeof/length guard in its first column and the
/// payload in its second, so both the exact length and the BLOB storage type are
/// checked before any bytes are lent or copied. The sqlite3_column_bytes typed
/// accessor is the last word, so a length that changed mid-row still fails closed.
pub(super) fn check_blob(
    statement: &Statement<'_>,
    length: usize,
    payload: usize,
    expected: usize,
    name: &str,
) -> Result<()> {
    if nonnegative(statement, length, name)? != expected as u64
        || statement.column_type(payload)? != ffi::SQLITE_BLOB as i32
    {
        return Err(corrupt(format!(
            "DiskANN {name} has an invalid byte length/type"
        )));
    }
    Ok(())
}
pub(super) fn score(metric: DistanceType, query: &[f32], vector: &[f32]) -> Result<f32> {
    // Dimension/finite proof precedes these unchecked native SIMD operations.
    let distance = match metric {
        DistanceType::L2 => ops::l2_sq_f32(query, vector),
        DistanceType::Cosine => ops::ip_dist_f32(query, vector),
        DistanceType::InnerProduct => {
            return Err(IndexError::new("DiskANN does not support inner product"))
        }
    };
    if distance.is_finite() {
        Ok(distance)
    } else {
        Err(corrupt("DiskANN non-finite query distance"))
    }
}
pub(super) fn insert_best(results: &mut Vec<SearchResult>, result: SearchResult, k: usize) {
    let position = results
        .binary_search_by(|other| {
            other
                .distance
                .total_cmp(&result.distance)
                .then(other.rowid.cmp(&result.rowid))
        })
        .unwrap_or_else(|p| p);
    if position < k {
        if results.len() == k {
            results.pop();
        }
        results.insert(position, result);
    }
}

/// Delivers one combined-reader vector to a batch action slot with exactly the
/// rowid semantics of diskann_core's default loop: the resolved identity rowid is
/// passed only in need_rowid mode and None is passed in vector-only mode.
pub(super) fn deliver_batch_vector(
    action: &mut VectorBatchAction<'_>,
    index: usize,
    id: u64,
    need_rowid: bool,
    identity_rowid: Option<u64>,
    vector: StoredVector<'_>,
) -> Result<()> {
    let rowid = if need_rowid { identity_rowid } else { None };
    action(index, id, rowid, vector)
}

/// One successful graph route: the sorted results and their lazy projection.
pub(super) type QueryOutcome = (Vec<SearchResult>, QueryProjection);
