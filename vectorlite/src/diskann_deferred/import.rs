//! Immutable candidate chunk import and progressive SQL validation.
//! Prefetch candidate copies BEFORE entering the caller's SQL carrier.
use super::jobs::{self, BuildBinding, StepOptions, BUILDING, COMPLETED, VALIDATED, VALIDATING};
use super::*;
use crate::diskann_build::{BuildError, BuildMetric};
use crate::diskann_quant::{
    resolve_quantizer_plan, EffectiveQuantizer, QuantizerPlan, SLAB_MAX_BYTES,
};
use crate::diskann_worker::{
    CandidateHandle, CandidateManifest, CandidateSessions, CodeChunk, Format6CandidateChunk,
    Format6ChunkNode, WorkerError, WorkerErrorKind,
};
use crate::index_options::{physical_degree, QuantizationMode};

fn worker_error(e: WorkerError) -> IndexError {
    let message = e.to_string();
    match e.kind() {
        WorkerErrorKind::Allocation => IndexError::with_code(ffi::SQLITE_NOMEM as i32, message),
        WorkerErrorKind::BudgetExceeded
        | WorkerErrorKind::CapacityExhausted
        | WorkerErrorKind::TooManyIndexes => too_big(message),
        _ => jobs::stale(&message),
    }
}
/// A code chunk that cannot hold even one slab must fail closed as a budget error;
/// returning an empty chunk would leave the durable import cursor stuck.
fn code_chunk_error(e: WorkerError) -> IndexError {
    if e.kind() == WorkerErrorKind::BudgetExceeded {
        too_big("candidate code chunk budget below one slab")
    } else {
        worker_error(e)
    }
}
fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}
/// Graph node units for one population: every live node plus the frozen root.
fn node_units(population: u64) -> Result<u64> {
    if population == 0 {
        return Ok(0);
    }
    population
        .checked_add(1)
        .ok_or_else(|| too_big("DiskANN candidate node units"))
}
/// The single shared quantizer plan, mapped onto this module's SQL error surface.
///
/// The quantization mode is the job's own resolved parameter, not the table
/// declaration: a maintenance override may change it per generation.
fn quantizer_plan(
    table: &DiskAnnTable,
    quantization: QuantizationMode,
    population: u64,
) -> Result<QuantizerPlan> {
    resolve_quantizer_plan(
        quantization,
        table.space().dim,
        match table.space().distance_type {
            DistanceType::Cosine => BuildMetric::CosineNormalized,
            _ => BuildMetric::L2Squared,
        },
        population,
    )
    .map_err(|error| match error {
        BuildError::Allocation => IndexError::with_code(
            ffi::SQLITE_NOMEM as i32,
            "DiskANN candidate quantizer plan allocation",
        ),
        BuildError::Limit(_) => too_big("DiskANN candidate quantizer plan limit"),
        _ => corrupt("DiskANN candidate quantizer plan"),
    })
}
/// The trusted upper bound on imported units for one candidate population.
///
/// 'job_row' and 'publish' both re-derive this bound through the one shared
/// resolver, so neither a durable cursor nor a candidate-provided unit count can
/// exceed what the resolver can actually store.
pub(crate) fn max_units_for(
    table: &DiskAnnTable,
    quantization: QuantizationMode,
    population: u64,
) -> Result<u64> {
    let plan = quantizer_plan(table, quantization, population)?;
    node_units(population)?
        .checked_add(u64::from(plan.max_code_row_count))
        .ok_or_else(|| too_big("DiskANN candidate unit bound"))
}
/// Only this constructor admits an immutable candidate; graph records are private.
pub(crate) struct CandidateInput {
    binding: BuildBinding,
    manifest: CandidateManifest,
    payload: CandidatePayload,
    root: Vec<u8>,
}
/// One bounded candidate copy: graph nodes first, then code rows, then nothing.
enum CandidatePayload {
    /// No unit remains at this cursor: a complete or zero-unit generation.
    Empty,
    Nodes(Format6CandidateChunk),
    Codes(CodeChunk),
}
/// The explicit unit routing for one trusted cursor.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum CopyPlan {
    Empty,
    Nodes { start: u32, limit: u32 },
    Codes { start_slab: u32 },
}
/// Route a trusted cursor to the one copy shape that can advance it.
///
/// A zero-unit generation and the final cursor of a complete import both map to
/// [CopyPlan::Empty], so neither step ever asks the worker for a slab that does
/// not exist and both transitions close cleanly.
fn plan_copy(manifest: &CandidateManifest, cursor: u64, opts: StepOptions) -> Result<CopyPlan> {
    let total = manifest.total_units();
    if cursor > total {
        return Err(corrupt("DiskANN candidate cursor exceeds its unit count"));
    }
    if cursor == total {
        return Ok(CopyPlan::Empty);
    }
    let nodes = u64::from(manifest.node_count);
    if cursor < nodes {
        let degree = manifest.max_degree as usize;
        let dimension = manifest.dimension as usize;
        // A step budget must also fit one maximal code slab, otherwise the import
        // could never advance through 'diskann_generation_codes' at all.
        if opts.max_bytes < candidate_step_bytes(degree, dimension)? {
            return Err(too_big("candidate chunk budget below one node"));
        }
        let per = candidate_record_bytes(degree, dimension)?;
        return Ok(CopyPlan::Nodes {
            start: u32::try_from(cursor).map_err(|_| too_big("candidate cursor"))?,
            limit: (opts.max_records as usize).min(opts.max_bytes / per) as u32,
        });
    }
    Ok(CopyPlan::Codes {
        start_slab: u32::try_from(cursor - nodes).map_err(|_| too_big("candidate slab cursor"))?,
    })
}
impl CandidateInput {
    /// Call outside atomic_write. Identity is rooted in the private worker session,
    /// not SQL caller-supplied graph data or token text alone.
    pub(crate) fn copy(
        sessions: &CandidateSessions,
        handle: &CandidateHandle,
        binding: &BuildBinding,
        raw_digest: [u8; 32],
        cursor: u64,
        opts: StepOptions,
    ) -> Result<Self> {
        let identity = handle.identity();
        if identity.connection() != sessions.connection()
            || identity.connection().as_str() != format!("conn:{}", hex(&binding.owner_nonce))
            || identity.binding().index().as_str() != format!("idx:{}", hex(&binding.instance_id))
            || identity.job().as_str() != format!("job:{}", binding.job_id)
            || identity.fence().as_str() != format!("fence:{}", binding.fence)
            || identity.input_digest().as_bytes() != &raw_digest
            || identity.config_digest().as_bytes() != &binding.config_hash
        {
            return Err(jobs::stale("candidate session identity mismatch"));
        }
        let manifest = sessions.manifest(handle).map_err(worker_error)?;
        if manifest.input_digest.as_bytes() != &raw_digest
            || manifest.config_digest.as_bytes() != &binding.config_hash
        {
            return Err(jobs::stale("native candidate digest mismatch"));
        }
        let mut root = Vec::new();
        let payload = match plan_copy(&manifest, cursor, opts)? {
            CopyPlan::Empty => CandidatePayload::Empty,
            CopyPlan::Nodes { start, limit } => {
                let chunk = sessions
                    .copy_node_chunk(handle, start, limit)
                    .map_err(worker_error)?;
                // The frozen root is the only row that carries a payload vector, so it
                // is fetched only for a chunk that actually contains it.
                if chunk
                    .nodes
                    .iter()
                    .any(|node| Some(node.local_id) == manifest.root)
                {
                    let floats = sessions.root_vector(handle).map_err(worker_error)?;
                    reserve(&mut root, floats.len() * 4)?;
                    for value in floats {
                        if !value.is_finite() {
                            return Err(corrupt("DiskANN candidate frozen vector"));
                        }
                        root.extend_from_slice(&value.to_le_bytes());
                    }
                }
                CandidatePayload::Nodes(chunk)
            }
            CopyPlan::Codes { start_slab } => CandidatePayload::Codes(
                sessions
                    .copy_code_chunk(handle, start_slab, opts.max_records, opts.max_bytes)
                    .map_err(code_chunk_error)?,
            ),
        };
        Ok(Self {
            binding: binding.clone(),
            manifest,
            payload,
            root,
        })
    }

    /// The durable unit cursor this bounded copy starts at.
    fn cursor(&self) -> u64 {
        match &self.payload {
            CandidatePayload::Empty => self.manifest.total_units(),
            CandidatePayload::Nodes(chunk) => u64::from(chunk.start),
            CandidatePayload::Codes(chunk) => {
                u64::from(self.manifest.node_count) + u64::from(chunk.start_slab)
            }
        }
    }

    fn is_empty(&self) -> bool {
        match &self.payload {
            CandidatePayload::Empty => true,
            CandidatePayload::Nodes(chunk) => chunk.nodes.is_empty(),
            CandidatePayload::Codes(chunk) => chunk.rows.is_empty(),
        }
    }
}
/// An empty copy before the final unit is early exhaustion, never a bounded stall.
fn early_exhaustion(input: &CandidateInput) -> bool {
    input.is_empty() && input.cursor() < input.manifest.total_units()
}
fn candidate_record_bytes(degree: usize, dimension: usize) -> Result<usize> {
    // Format 7 adjacency is four bytes per 'native_local_id' slot, and the
    // physical degree has exactly ONE shared definition in 'index_options'.
    checked_product(physical_degree(degree), 4, "candidate adjacency")?
        .checked_add(checked_product(dimension, 4, "candidate vector")?)
        .and_then(|n| n.checked_add(96))
        .ok_or_else(|| too_big("candidate chunk bytes"))
}
/// The smallest byte budget that can advance any candidate step.
///
/// One graph node may be smaller than one maximal code slab, so the budget gate
/// covers both shapes; otherwise a valid import would stall on its first slab.
fn candidate_step_bytes(degree: usize, dimension: usize) -> Result<usize> {
    let slab = SLAB_MAX_BYTES
        .checked_add(96)
        .ok_or_else(|| too_big("candidate chunk bytes"))?;
    Ok(candidate_record_bytes(degree, dimension)?.max(slab))
}
/// Stored code rows must match the one shared plan, except for the explicit 1-row
/// overflow fallback that keeps a valid but unquantized generation.
fn code_rows_fit_the_plan(plan: &QuantizerPlan, manifest: &CandidateManifest) -> bool {
    let none = EffectiveQuantizer::None.tag();
    if !plan.is_quantized() {
        return manifest.effective_quantizer == none && manifest.code_row_count == 0;
    }
    if manifest.effective_quantizer == none {
        return manifest.code_row_count == 1;
    }
    manifest.effective_quantizer == plan.effective.tag()
        && manifest.code_row_count == plan.max_code_row_count
}
fn verify(table: &DiskAnnTable, input: &CandidateInput) -> Result<Job> {
    let j = jobs::bound(table, &input.binding)?;
    let m = &input.manifest;
    let nodes = node_units(j.expected_count)?;
    let config = jobs::build_config_for(table, &j.build);
    let plan = quantizer_plan(table, j.build.quantization, j.expected_count)?;
    if u64::from(m.population) != j.expected_count
        || u64::from(m.node_count) != nodes
        || m.root.map(u64::from)
            != (if j.expected_count == 0 {
                None
            } else {
                Some(j.expected_count)
            })
        || m.dimension as usize != table.space().dim
        || m.metric != config.metric
        || m.max_degree as usize != config.max_degree
        || m.construction_l as usize != config.construction_l
        || !code_rows_fit_the_plan(&plan, m)
    {
        return Err(jobs::stale("candidate population/config/units"));
    }
    if j.candidate_hash
        .is_some_and(|h| &h != m.topology_digest.as_bytes())
    {
        return Err(jobs::stale("another native topology already bound"));
    }
    if early_exhaustion(input) {
        return Err(corrupt("DiskANN early candidate chunk exhaustion"));
    }
    Ok(j)
}
/// The two graph-node row shapes. Each kind has its own statement so the column
/// that must stay NULL for that kind is SQL text and never an unbound parameter:
/// sqlite3_reset keeps the previous iteration's bindings, so a shared statement
/// would let the frozen root inherit the live node's entry_id and violate the
/// (state, entry_id) CHECK. Every parameter below is bound on every iteration.
#[derive(Clone, Copy)]
enum NodeKind {
    Live,
    FrozenRoot,
}
impl NodeKind {
    fn sql(self, names: &StorageNames) -> String {
        match self {
            // Lean layout: live rows carry no payload, so the vector column is
            // SQL NULL for a live node and only the frozen root owns a blob.
            Self::Live => format!(
                "INSERT INTO {} VALUES(?1,?2,?3,?4,?5,0,?6,NULL)",
                names.graph_nodes
            ),
            Self::FrozenRoot => {
                format!(
                    "INSERT INTO {} VALUES(?1,?2,?3,NULL,NULL,2,?4,?5)",
                    names.graph_nodes
                )
            }
        }
    }
}
fn map_sql(names: &StorageNames) -> String {
    format!(
        "SELECT entry_id,public_rowid FROM {} WHERE job_id=?1 AND ordinal=?2",
        names.snapshot_map
    )
}
/// Lean layout: a live row must store SQL NULL in the vector column; the frozen
/// root alone must store the exact candidate root payload. The entries-side
/// snapshot identity is checked by 'map_node', so the live row is never compared
/// byte-wise against the canonical vector. The lookup is the packed node key.
fn node_validate_sql(names: &StorageNames, max_adj: usize, vector_bytes: usize) -> String {
    format!(
        "SELECT entry_id,public_rowid,state,{},vector IS NULL,{} FROM {} WHERE node_key=?1",
        blob_projection("neighbors", max_adj, false),
        blob_projection("vector", vector_bytes, true),
        names.graph_nodes
    )
}
/// A stored code row is compared byte-for-byte against the immutable candidate.
fn code_validate_sql(names: &StorageNames) -> String {
    format!(
        "SELECT {} FROM {} WHERE slab_key=?1",
        blob_projection("payload", SLAB_MAX_BYTES, false),
        names.generation_codes
    )
}
fn retired_sql(names: &StorageNames) -> String {
    format!("INSERT INTO {} VALUES(?1,?2,?3)", names.generation_retired)
}
fn code_insert_sql(names: &StorageNames) -> String {
    format!("INSERT INTO {} VALUES(?1,?2,?3,?4)", names.generation_codes)
}
/// Verify the stored map and immutable source version against the trusted candidate.
///
/// The lookup is keyed by the node's ORIGINAL snapshot ordinal: breadth-first
/// relabeling changes the local id, never the snapshot identity a node was
/// captured from.
fn map_node(
    table: &DiskAnnTable,
    j: &Job,
    node: &Format6ChunkNode,
    mapped: &mut jobs::LoopStatement,
) -> Result<Option<(u64, u64)>> {
    let Some(source) = node.source_ordinal else {
        // The frozen root is the ordinary local id 'population', never a snapshot row.
        if j.expected_count == 0
            || u64::from(node.local_id) != j.expected_count
            || node.entry.is_some()
        {
            return Err(corrupt("DiskANN frozen node source mapping"));
        }
        return Ok(None);
    };
    if u64::from(node.local_id) >= j.expected_count || u64::from(source) >= j.expected_count {
        return Err(corrupt("DiskANN native ordinal range"));
    }
    let entry = node
        .entry
        .ok_or_else(|| corrupt("DiskANN live node missing snapshot identity"))?;
    let s = mapped.begin(table.connection())?;
    s.bind_i64(1, checked_id(j.job_id)?)?;
    s.bind_i64(2, i64::from(source))?;
    if s.step()? != Step::Row {
        return Err(corrupt("DiskANN imported snapshot map missing"));
    }
    let mapped_entry = nonnegative(s, 0, "mapped entry")?;
    let rowid = nonnegative(s, 1, "mapped rowid")?;
    if s.step()? != Step::Done {
        return Err(corrupt("DiskANN snapshot ordinal not unique"));
    }
    let e = table.read_entry(mapped_entry)?;
    if entry.entry != mapped_entry
        || entry.version != e.created_revision
        || rowid != e.public_rowid
        || mapped_entry > j.cutoff_entry_id
        || e.created_revision > j.cutoff_revision
        || e.retired_revision.is_some_and(|r| r <= j.cutoff_revision)
    {
        return Err(corrupt("DiskANN candidate/source map mismatch"));
    }
    Ok(Some((mapped_entry, rowid)))
}
/// Encode one validated neighbor list as four-byte 'native_local_id' slots.
fn encode_adjacency(node: &Format6ChunkNode, maximum: usize, root: u32) -> Result<Vec<u8>> {
    if node.offset_end.checked_sub(node.offset_start) != Some(node.neighbors.len() as u64) {
        return Err(corrupt("DiskANN candidate CSR offsets"));
    }
    encode_u32_ids(&node.neighbors, maximum, Some(node.local_id), root)
}
/// Encodes one node's adjacency under THIS job's physical degree.
fn adjacency(j: &Job, node: &Format6ChunkNode) -> Result<Vec<u8>> {
    let root = u32::try_from(j.expected_count)
        .map_err(|_| corrupt("DiskANN generation root exceeds the local ID range"))?;
    encode_adjacency(node, j.build.physical_degree(), root)
}
fn advance(
    table: &DiskAnnTable,
    j: &Job,
    input: &CandidateInput,
    next: u64,
    validation: bool,
) -> Result<()> {
    let total = input.manifest.total_units();
    if next > total {
        return Err(corrupt("DiskANN chunk exceeds the candidate unit count"));
    }
    let column = if validation {
        "validation_cursor"
    } else {
        "import_cursor"
    };
    let old = if validation {
        j.validation_cursor
    } else {
        j.import_cursor
    };
    let phase = if next == total {
        if validation {
            VALIDATED
        } else {
            VALIDATING
        }
    } else {
        j.phase
    };
    let mut s=table.connection().prepare(&format!("UPDATE {} SET {column}=?1,phase=?2,candidate_hash=?3 WHERE job_id=?4 AND fence=?5 AND owner_nonce=?6 AND {column}=?7 AND phase=?8",table.names().jobs))?;
    s.bind_i64(1, checked_id(next)?)?;
    s.bind_i64(2, phase as i64)?;
    s.bind_blob(3, input.manifest.topology_digest.as_bytes())?;
    s.bind_i64(4, checked_id(j.job_id)?)?;
    s.bind_i64(5, checked_id(j.fence)?)?;
    s.bind_blob(6, &input.binding.owner_nonce)?;
    s.bind_i64(7, checked_id(old)?)?;
    s.bind_i64(8, j.phase as i64)?;
    done(s)?;
    jobs::changed(table, "candidate progress")
}
pub(crate) fn import_step(table: &DiskAnnTable, input: &CandidateInput) -> Result<Job> {
    let j = verify(table, input)?;
    if j.phase != BUILDING || j.import_cursor != input.cursor() {
        return Err(jobs::stale("import phase/cursor"));
    }
    let nodes = u64::from(input.manifest.node_count);
    let mut eligible = 0;
    let mut next = j.import_cursor;
    // One statement per row kind for the whole bounded chunk. Each is prepared at
    // most once per step call, on the first row of its kind, and every iteration
    // starts with reset + clear_bindings inside this step call.
    let mut mapped = jobs::LoopStatement::new(map_sql(table.names()));
    let mut live = jobs::LoopStatement::new(NodeKind::Live.sql(table.names()));
    let mut frozen = jobs::LoopStatement::new(NodeKind::FrozenRoot.sql(table.names()));
    let mut retired = jobs::LoopStatement::new(retired_sql(table.names()));
    let mut codes = jobs::LoopStatement::new(code_insert_sql(table.names()));
    match &input.payload {
        CandidatePayload::Empty => {}
        CandidatePayload::Nodes(chunk) => {
            for node in &chunk.nodes {
                if u64::from(node.local_id) != next {
                    return Err(corrupt("DiskANN import order"));
                }
                let mapped_row = map_node(table, &j, node, &mut mapped)?;
                let adj = adjacency(&j, node)?;
                if let Some((entry, rowid)) = mapped_row {
                    let statement = live.begin(table.connection())?;
                    statement.bind_i64(1, pack_gen_key(j.generation_id, node.local_id)?)?;
                    statement.bind_i64(2, checked_id(j.generation_id)?)?;
                    statement.bind_i64(3, i64::from(node.local_id))?;
                    statement.bind_i64(4, checked_id(entry)?)?;
                    statement.bind_i64(5, checked_id(rowid)?)?;
                    statement.bind_blob(6, &adj)?;
                    // The live-id probe runs before the row is written, in the order the
                    // per-row statement it replaces had.
                    let eligible_now = table.lookup_live_id(rowid)? == Some(entry);
                    jobs::drain(statement)?;
                    jobs::changed(table, "candidate node insert")?;
                    if eligible_now {
                        eligible += 1;
                    } else {
                        let statement = retired.begin(table.connection())?;
                        statement.bind_i64(1, checked_id(j.generation_id)?)?;
                        statement.bind_i64(2, checked_id(entry)?)?;
                        statement.bind_i64(3, i64::from(node.local_id))?;
                        jobs::drain(statement)?;
                        jobs::changed(table, "candidate retired insert")?;
                    }
                } else {
                    if input.root.len() != table.vector_bytes() {
                        return Err(corrupt("DiskANN frozen root length"));
                    }
                    let statement = frozen.begin(table.connection())?;
                    statement.bind_i64(1, pack_gen_key(j.generation_id, node.local_id)?)?;
                    statement.bind_i64(2, checked_id(j.generation_id)?)?;
                    statement.bind_i64(3, i64::from(node.local_id))?;
                    statement.bind_blob(4, &adj)?;
                    statement.bind_blob(5, &input.root)?;
                    jobs::drain(statement)?;
                    jobs::changed(table, "candidate node insert")?;
                }
                next += 1;
            }
        }
        CandidatePayload::Codes(chunk) => {
            for row in &chunk.rows {
                if u64::from(row.slab_id) + nodes != next {
                    return Err(corrupt("DiskANN code row import order"));
                }
                let statement = codes.begin(table.connection())?;
                statement.bind_i64(1, pack_gen_key(j.generation_id, row.slab_id)?)?;
                statement.bind_i64(2, checked_id(j.generation_id)?)?;
                statement.bind_i64(3, i64::from(row.slab_id))?;
                statement.bind_blob(4, &row.payload)?;
                jobs::drain(statement)?;
                jobs::changed(table, "candidate code insert")?;
                next += 1;
            }
        }
    }
    mapped.finish()?;
    live.finish()?;
    frozen.finish()?;
    retired.finish()?;
    codes.finish()?;
    if eligible > 0 {
        let mut s=table.connection().prepare(&format!("UPDATE {} SET eligible_count=eligible_count+?1 WHERE generation_id=?2 AND state=0 AND eligible_count+?1<=total_count",table.names().generations))?;
        s.bind_i64(1, eligible)?;
        s.bind_i64(2, checked_id(j.generation_id)?)?;
        done(s)?;
        jobs::changed(table, "candidate eligible increment")?;
    }
    advance(table, &j, input, next, false)?;
    table.read_job(j.job_id)
}
pub(crate) fn validate_step(table: &DiskAnnTable, input: &CandidateInput) -> Result<Job> {
    let j = verify(table, input)?;
    let total = input.manifest.total_units();
    if j.phase != VALIDATING || j.validation_cursor != input.cursor() || j.import_cursor != total {
        return Err(jobs::stale("validation phase/cursor"));
    }
    assert_retired_count(table, j.generation_id)?;
    let mut next = j.validation_cursor;
    // One statement for the whole bounded chunk, prepared at most once per call.
    let mut mapped_statement = jobs::LoopStatement::new(map_sql(table.names()));
    let max_adj = checked_product(j.build.physical_degree(), 4, "validation adjacency")?;
    let mut rows = jobs::LoopStatement::new(node_validate_sql(
        table.names(),
        max_adj,
        table.vector_bytes(),
    ));
    let mut codes = jobs::LoopStatement::new(code_validate_sql(table.names()));
    match &input.payload {
        CandidatePayload::Empty => {}
        CandidatePayload::Nodes(chunk) => {
            for node in &chunk.nodes {
                if u64::from(node.local_id) != next {
                    return Err(corrupt("DiskANN validation order"));
                }
                let mapped = map_node(table, &j, node, &mut mapped_statement)?;
                let expected = adjacency(&j, node)?;
                let s = rows.begin(table.connection())?;
                s.bind_i64(1, pack_gen_key(j.generation_id, node.local_id)?)?;
                if s.step()? != Step::Row {
                    return Err(corrupt("DiskANN imported graph node missing"));
                }
                let entry = optional_id(s, 0, "graph entry")?;
                let rowid = optional_id(s, 1, "graph rowid")?;
                let state = nonnegative(s, 2, "graph state")?;
                let actual = bounded_blob(s, 3, 4, max_adj, false, "neighbors")?;
                let vector_null = nonnegative(s, 5, "graph vector NULL flag")?;
                let valid_vector = match &mapped {
                    Some(_) => vector_null == 1,
                    None => {
                        vector_null == 0
                            && bounded_blob(s, 6, 7, table.vector_bytes(), true, "graph vector")?
                                == input.root
                    }
                };
                let (expected_entry, expected_rowid, expected_state) = match &mapped {
                    Some((entry, rowid)) => (Some(*entry), Some(*rowid), 0),
                    None => (None, None, 2),
                };
                if entry != expected_entry
                    || rowid != expected_rowid
                    || state != expected_state
                    || actual != expected
                    || !valid_vector
                    || s.step()? != Step::Done
                {
                    return Err(corrupt(
                        "DiskANN stored topology differs from immutable candidate",
                    ));
                }
                next += 1;
            }
        }
        CandidatePayload::Codes(chunk) => {
            let nodes = u64::from(input.manifest.node_count);
            for row in &chunk.rows {
                if u64::from(row.slab_id) + nodes != next {
                    return Err(corrupt("DiskANN code row validation order"));
                }
                let s = codes.begin(table.connection())?;
                s.bind_i64(1, pack_gen_key(j.generation_id, row.slab_id)?)?;
                if s.step()? != Step::Row {
                    return Err(corrupt("DiskANN imported code row missing"));
                }
                let stored = bounded_blob(s, 0, 1, SLAB_MAX_BYTES, false, "code payload")?;
                if stored != row.payload || s.step()? != Step::Done {
                    return Err(corrupt(
                        "DiskANN stored code slab differs from immutable candidate",
                    ));
                }
                next += 1;
            }
        }
    }
    mapped_statement.finish()?;
    rows.finish()?;
    codes.finish()?;
    if next == total {
        assert_no_extra_units(table, &j, &input.manifest)?;
    }
    advance(table, &j, input, next, true)?;
    table.read_job(j.job_id)
}
/// One packed-range probe per generation data table: every indexed row.
fn extra_nodes_sql(names: &StorageNames) -> String {
    format!(
        "SELECT 1 FROM {} WHERE node_key BETWEEN ?1 AND ?2 LIMIT 1",
        names.graph_nodes
    )
}
fn extra_codes_sql(names: &StorageNames) -> String {
    format!(
        "SELECT 1 FROM {} WHERE slab_key BETWEEN ?1 AND ?2 LIMIT 1",
        names.generation_codes
    )
}
fn extra_snapshot_sql(names: &StorageNames) -> String {
    format!(
        "SELECT 1 FROM {} WHERE job_id=?1 AND ordinal>=?2 LIMIT 1",
        names.snapshot_map
    )
}
/// Indexed packed-range seeks detect extra corrupt rows without COUNT or a scan.
fn assert_no_extra_units(
    table: &DiskAnnTable,
    j: &Job,
    manifest: &CandidateManifest,
) -> Result<()> {
    let (_, generation_high) = gen_key_bounds(j.generation_id)?;
    if let Ok(after) = u32::try_from(u64::from(manifest.node_count)) {
        let mut s = table
            .connection()
            .prepare(&extra_nodes_sql(table.names()))?;
        s.bind_i64(1, pack_gen_key(j.generation_id, after)?)?;
        s.bind_i64(2, generation_high)?;
        let extra = s.step()? != Step::Done;
        s.finish()?;
        if extra {
            return Err(corrupt("DiskANN extra topology rows"));
        }
    }
    if let Ok(after) = u32::try_from(u64::from(manifest.code_row_count)) {
        let mut s = table
            .connection()
            .prepare(&extra_codes_sql(table.names()))?;
        s.bind_i64(1, pack_gen_key(j.generation_id, after)?)?;
        s.bind_i64(2, generation_high)?;
        let extra = s.step()? != Step::Done;
        s.finish()?;
        if extra {
            return Err(corrupt("DiskANN extra code slab rows"));
        }
    }
    let mut s = table
        .connection()
        .prepare(&extra_snapshot_sql(table.names()))?;
    s.bind_i64(1, checked_id(j.job_id)?)?;
    s.bind_i64(2, checked_id(j.expected_count)?)?;
    let extra = s.step()? != Step::Done;
    s.finish()?;
    if extra {
        return Err(corrupt("DiskANN extra snapshot rows"));
    }
    Ok(())
}
fn assert_retired_count(table: &DiskAnnTable, generation: u64) -> Result<()> {
    let g = table.read_generation(generation)?;
    let mut s = table.connection().prepare(&format!(
        "SELECT count(*) FROM {} WHERE generation_id=?1",
        table.names().generation_retired
    ))?;
    s.bind_i64(1, checked_id(generation)?)?;
    if s.step()? != Step::Row
        || nonnegative(&s, 0, "retired count")? != g.total_count - g.eligible_count
        || s.step()? != Step::Done
    {
        return Err(corrupt("DiskANN generation retired count mismatch"));
    }
    s.finish()
}
/// Publication requires exactly the validated unit count under the trusted bound.
fn publish_ready(j: &Job, candidate_hash: [u8; 32], total_units: u64, bound: u64) -> bool {
    j.phase == VALIDATED
        && j.captured_count == j.expected_count
        && j.import_cursor == total_units
        && j.validation_cursor == total_units
        && node_units(j.expected_count).is_ok_and(|nodes| total_units >= nodes)
        && total_units <= bound
        && j.candidate_hash == Some(candidate_hash)
}
/// Short fenced metadata transition. Success inside BEGIN is NOT a COMMIT.
/// Root may release RAM only after this helper returns, never as a SQL effect.
pub(crate) fn publish(
    table: &DiskAnnTable,
    b: &BuildBinding,
    candidate_hash: [u8; 32],
    total_units: u64,
) -> Result<Job> {
    let j = jobs::bound(table, b)?;
    let bound = max_units_for(table, j.build.quantization, j.expected_count)?;
    if !publish_ready(&j, candidate_hash, total_units, bound) {
        return Err(jobs::stale(
            "publication requires fully validated candidate",
        ));
    }
    // Defense in depth before ANY state mutation: a job that was prepared when
    // the budget admitted it may still be unservable if the runtime cache_bytes
    // shrank. Failing here preserves the prior serving publication intact.
    crate::diskann_query::admit_override_query_budget(table, &j.build)?;
    assert_retired_count(table, j.generation_id)?;
    if let Some(old) = j.parent_generation {
        let mut s = table.connection().prepare(&format!(
            "UPDATE {} SET state=2 WHERE generation_id=?1 AND state=1",
            table.names().generations
        ))?;
        s.bind_i64(1, checked_id(old)?)?;
        done(s)?;
        jobs::changed(table, "parent generation transition")?;
    }
    let mut s=table.connection().prepare(&format!("UPDATE {} SET state=1 WHERE generation_id=?1 AND job_id=?2 AND state=0 AND source_hash=?3 AND config_hash=?4",table.names().generations))?;
    s.bind_i64(1, checked_id(j.generation_id)?)?;
    s.bind_i64(2, checked_id(j.job_id)?)?;
    s.bind_blob(3, &b.source_hash)?;
    s.bind_blob(4, &b.config_hash)?;
    done(s)?;
    jobs::changed(table, "publish candidate")?;
    let mut s=table.connection().prepare(&format!("UPDATE {} SET phase=5 WHERE job_id=?1 AND fence=?2 AND owner_nonce=?3 AND phase=4 AND candidate_hash=?4",table.names().jobs))?;
    s.bind_i64(1, checked_id(j.job_id)?)?;
    s.bind_i64(2, checked_id(j.fence)?)?;
    s.bind_blob(3, &b.owner_nonce)?;
    s.bind_blob(4, &candidate_hash)?;
    done(s)?;
    jobs::changed(table, "complete job")?;
    let mut s=table.connection().prepare(&format!("UPDATE {} SET published_generation=?1,candidate_generation=NULL,active_job=NULL WHERE singleton=1 AND active_job=?2 AND candidate_generation=?1 AND published_generation IS ?3",table.names().meta))?;
    s.bind_i64(1, checked_id(j.generation_id)?)?;
    s.bind_i64(2, checked_id(j.job_id)?)?;
    if let Some(p) = j.parent_generation {
        s.bind_i64(3, checked_id(p)?)?;
    } else {
        /* Fresh prepared parameters default to SQL NULL; statement is never reused. */
    }
    done(s)?;
    jobs::changed(table, "publication metadata fence")?;
    let complete = table.read_job(j.job_id)?;
    debug_assert_eq!(complete.phase, COMPLETED);
    Ok(complete)
}
#[cfg(test)]
mod tests {
    use super::*;
    use crate::diskann_worker::{Digest32, RebuildCause};
    use crate::index_options::{DiskAnnBuildParams, DiskAnnOptions, QuantizationMode};

    /// Renders one 'VALUES' row the way SQLite sees it: '?N' takes the parameter
    /// bound for this iteration, 'NULL' is SQL NULL and an integer stays literal.
    /// Every declared slot must be bound and no parameter may be left over, which
    /// is what makes an iteration independent of the previous one.
    fn modeled_row(sql: &str, parameters: &[Option<&str>]) -> Vec<Option<String>> {
        let marker = " VALUES(";
        let start = sql.find(marker).expect("statement writes a VALUES row") + marker.len();
        let list = sql[start..sql.len() - 1].trim();
        let tokens: Vec<&str> = list.split(',').map(str::trim).collect();
        let mut bound = 0usize;
        let row = tokens
            .iter()
            .map(|token| match token.strip_prefix('?') {
                Some(index) => {
                    let index: usize = index.parse().expect("numeric SQLite parameter index");
                    bound = bound.max(index);
                    parameters
                        .get(index - 1)
                        .copied()
                        .flatten()
                        .map(str::to_string)
                }
                None if *token == "NULL" => None,
                None => Some((*token).to_string()),
            })
            .collect();
        assert_eq!(bound, parameters.len(), "every slot is bound exactly once");
        row
    }
    fn rendered(row: &[Option<String>]) -> Vec<Option<&str>> {
        row.iter().map(|cell| cell.as_deref()).collect()
    }
    fn manifest_fixture(
        node_count: u32,
        code_row_count: u32,
        effective_quantizer: u8,
    ) -> CandidateManifest {
        CandidateManifest {
            population: node_count.saturating_sub(1),
            node_count,
            root: node_count.checked_sub(1).filter(|_| node_count > 0),
            medoid_ordinal: None,
            dimension: 8,
            metric: BuildMetric::L2Squared,
            max_degree: 32,
            construction_l: 100,
            edge_count: 0,
            input_digest: Digest32::from_bytes([1; 32]),
            config_digest: Digest32::from_bytes([2; 32]),
            topology_digest: Digest32::from_bytes([3; 32]),
            retained_bytes: 0,
            code_row_count,
            effective_quantizer,
        }
    }
    fn binding_fixture() -> BuildBinding {
        BuildBinding {
            instance_id: [4; 16],
            job_id: 7,
            generation_id: 9,
            fence: 11,
            owner_nonce: [5; 16],
            source_hash: [6; 32],
            config_hash: [2; 32],
        }
    }
    fn empty_input(manifest: CandidateManifest) -> CandidateInput {
        CandidateInput {
            binding: binding_fixture(),
            manifest,
            payload: CandidatePayload::Empty,
            root: Vec::new(),
        }
    }
    #[test]
    fn live_node_then_frozen_root_inside_one_reuse_cycle_keeps_entry_id_null() {
        let names = StorageNames::new("main", "v").unwrap();
        let columns: Vec<&str> = super::super::schema::LAYOUTS
            .iter()
            .find(|layout| layout.suffix == "diskann_graph_nodes")
            .unwrap()
            .columns
            .iter()
            .map(|column| column.0)
            .collect();
        assert_eq!(
            columns,
            [
                "node_key",
                "generation_id",
                "native_local_id",
                "entry_id",
                "public_rowid",
                "state",
                "neighbors",
                "vector"
            ]
        );
        let live = modeled_row(
            &NodeKind::Live.sql(&names),
            &[
                Some("4294967305"),
                Some("9"),
                Some("0"),
                Some("11"),
                Some("42"),
                Some("adj"),
            ],
        );
        // A live node stores no payload: the vector slot must stay SQL NULL so
        // the row remains page-local, and its packed key carries the local id.
        assert_eq!(
            rendered(&live),
            [
                Some("4294967305"),
                Some("9"),
                Some("0"),
                Some("11"),
                Some("42"),
                Some("0"),
                Some("adj"),
                None
            ]
        );
        let root = modeled_row(
            &NodeKind::FrozenRoot.sql(&names),
            &[
                Some("4294967305"),
                Some("9"),
                Some("1"),
                Some("adj"),
                Some("root"),
            ],
        );
        assert_eq!(
            rendered(&root),
            [
                Some("4294967305"),
                Some("9"),
                Some("1"),
                None,
                None,
                Some("2"),
                Some("adj"),
                Some("root")
            ]
        );
    }
    #[test]
    fn graph_node_statements_have_one_shape_per_kind() {
        let names = StorageNames::new("main", "v").unwrap();
        assert_eq!(
            NodeKind::Live.sql(&names),
            "INSERT INTO \"main\".\"v_diskann_graph_nodes\" VALUES(?1,?2,?3,?4,?5,0,?6,NULL)"
        );
        assert_eq!(
            NodeKind::FrozenRoot.sql(&names),
            "INSERT INTO \"main\".\"v_diskann_graph_nodes\" VALUES(?1,?2,?3,NULL,NULL,2,?4,?5)"
        );
        assert_eq!(map_sql(&names), "SELECT entry_id,public_rowid FROM \"main\".\"v_diskann_snapshot_map\" WHERE job_id=?1 AND ordinal=?2");
        assert_eq!(
            retired_sql(&names),
            "INSERT INTO \"main\".\"v_diskann_generation_retired\" VALUES(?1,?2,?3)"
        );
        assert_eq!(
            code_insert_sql(&names),
            "INSERT INTO \"main\".\"v_diskann_generation_codes\" VALUES(?1,?2,?3,?4)"
        );
    }

    #[test]
    fn validation_statements_bind_only_packed_keys() {
        let names = StorageNames::new("main", "v").unwrap();
        // Node validation: one INTEGER PRIMARY KEY seek plus both bounded payloads.
        let node = node_validate_sql(&names, 164, 512);
        assert!(node.ends_with("FROM \"main\".\"v_diskann_graph_nodes\" WHERE node_key=?1"));
        assert!(node.contains("length(neighbors)<=164"));
        assert!(node.contains("length(vector)=512"));
        assert!(!node.contains("generation_id"));
        // Code validation: exact byte equality through the bounded payload seek.
        let code = code_validate_sql(&names);
        assert_eq!(
            code,
            "SELECT CASE WHEN typeof(payload)='blob' THEN length(payload) ELSE -1 END,CASE WHEN typeof(payload)='blob' AND length(payload)<=3840 THEN payload ELSE NULL END FROM \"main\".\"v_diskann_generation_codes\" WHERE slab_key=?1"
        );
        // Extra-row probes are indexed packed-range seeks, never full scans.
        assert_eq!(
            extra_nodes_sql(&names),
            "SELECT 1 FROM \"main\".\"v_diskann_graph_nodes\" WHERE node_key BETWEEN ?1 AND ?2 LIMIT 1"
        );
        assert_eq!(
            extra_codes_sql(&names),
            "SELECT 1 FROM \"main\".\"v_diskann_generation_codes\" WHERE slab_key BETWEEN ?1 AND ?2 LIMIT 1"
        );
        assert_eq!(
            extra_snapshot_sql(&names),
            "SELECT 1 FROM \"main\".\"v_diskann_snapshot_map\" WHERE job_id=?1 AND ordinal>=?2 LIMIT 1"
        );
    }

    #[test]
    fn candidate_chunk_budget_uses_four_byte_slots() {
        let per = candidate_record_bytes(1_000, 2).unwrap();
        assert_eq!(per, 1_300 * 4 + 8 + 96);
        assert_eq!(65_536 / per, 12);
        assert!(candidate_record_bytes(20_000, 2).unwrap() > 65_536);
        assert!(candidate_record_bytes(usize::MAX, 2).is_err());
        // A small graph row is still gated by one maximal code slab, so a valid
        // import can never stall before it reaches its first code row.
        let narrow = candidate_record_bytes(0, 768).unwrap();
        assert_eq!(narrow, 768 * 4 + 96);
        assert!(narrow < SLAB_MAX_BYTES);
        assert_eq!(candidate_step_bytes(0, 768).unwrap(), SLAB_MAX_BYTES + 96);
        assert_eq!(
            candidate_step_bytes(1_000, 2).unwrap(),
            candidate_record_bytes(1_000, 2).unwrap()
        );
        assert!(candidate_step_bytes(usize::MAX, 2).is_err());
    }

    #[test]
    fn unit_routing_covers_empty_node_and_code_ranges() {
        let opts = StepOptions::new(64, 65_536).unwrap();
        // A zero-unit generation maps to the explicit empty payload at cursor 0.
        let empty = manifest_fixture(0, 0, 0);
        assert_eq!(empty.total_units(), 0);
        assert_eq!(plan_copy(&empty, 0, opts).unwrap(), CopyPlan::Empty);
        assert!(plan_copy(&empty, 1, opts).is_err());

        // Four graph nodes then three code rows: nodes first, slabs second, empty last.
        let manifest = manifest_fixture(4, 3, 1);
        assert_eq!(manifest.total_units(), 7);
        let nodes = plan_copy(&manifest, 0, opts).unwrap();
        assert!(matches!(nodes, CopyPlan::Nodes { start: 0, limit } if limit > 0));
        assert_eq!(
            plan_copy(&manifest, 3, opts).unwrap(),
            CopyPlan::Nodes {
                start: 3,
                limit: 64
            }
        );
        assert_eq!(
            plan_copy(&manifest, 4, opts).unwrap(),
            CopyPlan::Codes { start_slab: 0 }
        );
        assert_eq!(
            plan_copy(&manifest, 6, opts).unwrap(),
            CopyPlan::Codes { start_slab: 2 }
        );
        assert_eq!(plan_copy(&manifest, 7, opts).unwrap(), CopyPlan::Empty);
        assert_eq!(
            plan_copy(&manifest, 8, opts).unwrap_err().code,
            ffi::SQLITE_CORRUPT as i32
        );
        // A byte budget below one node fails closed before any copy is attempted.
        let tight = StepOptions::new(64, 100).unwrap();
        assert_eq!(
            plan_copy(&manifest, 0, tight).unwrap_err().code,
            ffi::SQLITE_TOOBIG as i32
        );
        // Code rows never consult the node record budget: one slab fits 65,536 B.
        assert_eq!(
            plan_copy(&manifest, 5, tight).unwrap(),
            CopyPlan::Codes { start_slab: 1 }
        );
        // A budget that fits one graph node but not one code slab still fails
        // closed, because the generation could never import its codes with it.
        let node_only = StepOptions::new(64, 3_000).unwrap();
        assert!(candidate_record_bytes(manifest.max_degree as usize, 8).unwrap() < 3_000);
        assert_eq!(
            plan_copy(&manifest, 0, node_only).unwrap_err().code,
            ffi::SQLITE_TOOBIG as i32
        );
    }

    #[test]
    fn byte_limited_code_chunk_is_too_big_and_never_stalls() {
        let error = code_chunk_error(WorkerError::BudgetExceeded {
            requested: 3_840,
            limit: 100,
        });
        assert_eq!(error.code, ffi::SQLITE_TOOBIG as i32);
        assert_eq!(error.message, "candidate code chunk budget below one slab");
        assert_eq!(
            code_chunk_error(WorkerError::Allocation {
                what: "candidate code row payload"
            })
            .code,
            ffi::SQLITE_NOMEM as i32
        );
        assert_eq!(
            code_chunk_error(WorkerError::RebuildNeeded {
                cause: RebuildCause::LostCandidate
            })
            .code,
            ffi::SQLITE_BUSY as i32
        );
    }

    #[test]
    fn empty_and_stalled_copies_are_distinguished() {
        // An empty generation legitimately completes both transitions at cursor 0.
        let empty = empty_input(manifest_fixture(0, 0, 0));
        assert_eq!(empty.cursor(), 0);
        assert!(empty.is_empty());
        assert!(!early_exhaustion(&empty));

        // An empty node chunk before the final unit is early exhaustion.
        let stalled = CandidateInput {
            binding: binding_fixture(),
            manifest: manifest_fixture(4, 3, 1),
            payload: CandidatePayload::Nodes(Format6CandidateChunk {
                start: 2,
                nodes: Vec::new(),
                next: None,
            }),
            root: Vec::new(),
        };
        assert_eq!(stalled.cursor(), 2);
        assert!(early_exhaustion(&stalled));
        // The final code cursor is a clean end, never a stall.
        let done = CandidateInput {
            binding: binding_fixture(),
            manifest: manifest_fixture(4, 3, 1),
            payload: CandidatePayload::Codes(CodeChunk {
                start_slab: 3,
                rows: Vec::new(),
                next: None,
            }),
            root: Vec::new(),
        };
        assert_eq!(done.cursor(), 7);
        assert!(!early_exhaustion(&done));
    }

    #[test]
    fn code_rows_must_match_the_shared_quantizer_plan() {
        let none =
            resolve_quantizer_plan(QuantizationMode::None, 8, BuildMetric::L2Squared, 3).unwrap();
        assert!(!none.is_quantized());
        assert!(code_rows_fit_the_plan(&none, &manifest_fixture(4, 0, 0)));
        assert!(!code_rows_fit_the_plan(&none, &manifest_fixture(4, 1, 0)));
        assert!(!code_rows_fit_the_plan(&none, &manifest_fixture(4, 0, 1)));

        // 3 x 8D SQ8 L2: header + one parameter chunk + one code slab.
        let sq8 =
            resolve_quantizer_plan(QuantizationMode::Auto, 8, BuildMetric::L2Squared, 3).unwrap();
        assert_eq!(sq8.effective.tag(), 1);
        assert_eq!(sq8.max_code_row_count, 3);
        assert!(code_rows_fit_the_plan(&sq8, &manifest_fixture(4, 3, 1)));
        assert!(!code_rows_fit_the_plan(&sq8, &manifest_fixture(4, 2, 1)));
        assert!(!code_rows_fit_the_plan(&sq8, &manifest_fixture(4, 3, 2)));
        // The explicit 1-row overflow fallback keeps a valid unquantized generation.
        assert!(code_rows_fit_the_plan(&sq8, &manifest_fixture(4, 1, 0)));
        assert!(!code_rows_fit_the_plan(&sq8, &manifest_fixture(4, 3, 0)));

        // An empty population stores no rows under any mode.
        let empty =
            resolve_quantizer_plan(QuantizationMode::Auto, 8, BuildMetric::L2Squared, 0).unwrap();
        assert!(!empty.is_quantized());
        assert!(code_rows_fit_the_plan(&empty, &manifest_fixture(0, 0, 0)));
    }

    #[test]
    fn trusted_unit_bound_matches_the_built_generation_shape() {
        assert_eq!(node_units(0).unwrap(), 0);
        assert_eq!(node_units(3).unwrap(), 4);
        assert_eq!(
            node_units(u32::MAX as u64).unwrap(),
            u64::from(u32::MAX) + 1
        );
        // The 3 x 2D SQ8 toy generation the worker tests build is 4 nodes + 3 rows.
        let plan =
            resolve_quantizer_plan(QuantizationMode::Auto, 2, BuildMetric::L2Squared, 3).unwrap();
        assert_eq!(plan.max_code_row_count, 3);
        assert_eq!(
            node_units(3).unwrap() + u64::from(plan.max_code_row_count),
            7
        );
        // The 1-row fallback consumes less than the bound, never more.
        assert!(1 <= plan.max_code_row_count);
    }

    #[test]
    fn adjacency_encoding_uses_four_byte_local_ids_and_the_root_bound() {
        let node = Format6ChunkNode {
            local_id: 1,
            source_ordinal: Some(0),
            entry: None,
            offset_start: 0,
            offset_end: 3,
            neighbors: vec![0, 2, 3],
        };
        let bytes = encode_adjacency(&node, 8, 3).unwrap();
        assert_eq!(bytes.len(), 12);
        assert_eq!(&bytes[..4], &0u32.to_le_bytes());
        assert_eq!(&bytes[4..8], &2u32.to_le_bytes());
        assert_eq!(&bytes[8..12], &3u32.to_le_bytes());
        // A self edge, a duplicate and an id past the frozen root all fail closed.
        for neighbors in [vec![0, 1], vec![0, 0], vec![0, 4]] {
            let bad = Format6ChunkNode {
                neighbors,
                ..node.clone()
            };
            assert_eq!(
                encode_adjacency(&bad, 8, 3).unwrap_err().code,
                ffi::SQLITE_CORRUPT as i32
            );
        }
        // The CSR offset pair must describe exactly the delivered list.
        let skewed = Format6ChunkNode {
            offset_end: 2,
            ..node
        };
        assert!(encode_adjacency(&skewed, 8, 3).is_err());
        assert!(encode_adjacency(&skewed, 2, 3).is_err());
    }

    #[test]
    fn publication_requires_the_validated_unit_count_under_the_trusted_bound() {
        let hash = [3; 32];
        let job = |phase: u64, import: u64, validation: u64, candidate: Option<[u8; 32]>| Job {
            job_id: 7,
            generation_id: 9,
            parent_generation: None,
            cutoff_revision: 5,
            cutoff_entry_id: 12,
            snapshot_chain: [0; 32],
            fence: 11,
            owner_nonce: Some([5; 16]),
            phase,
            expected_count: 3,
            scan_entry_id: 12,
            captured_count: 3,
            import_cursor: import,
            validation_cursor: validation,
            cleanup_cursor: 0,
            source_hash: Some([6; 32]),
            config_hash: [2; 32],
            candidate_hash: candidate,
            failure_code: None,
            build: DiskAnnBuildParams::from_options(&DiskAnnOptions::default()),
        };
        // 4 graph nodes + 3 code rows is the exact validated count, and 4 + 3 <= 7.
        assert!(publish_ready(&job(VALIDATED, 7, 7, Some(hash)), hash, 7, 7));
        // A short, long or mismatched candidate never publishes.
        assert!(!publish_ready(
            &job(VALIDATED, 6, 7, Some(hash)),
            hash,
            6,
            7
        ));
        assert!(!publish_ready(
            &job(VALIDATED, 8, 8, Some(hash)),
            hash,
            8,
            7
        ));
        assert!(!publish_ready(
            &job(VALIDATED, 7, 6, Some(hash)),
            hash,
            7,
            7
        ));
        assert!(!publish_ready(
            &job(VALIDATED, 7, 7, Some([8; 32])),
            hash,
            7,
            7
        ));
        assert!(!publish_ready(&job(VALIDATED, 7, 7, None), hash, 7, 7));
        assert!(!publish_ready(
            &job(VALIDATING, 7, 7, Some(hash)),
            hash,
            7,
            7
        ));
        // A unit count below the graph nodes alone is never a complete candidate.
        assert!(!publish_ready(
            &job(VALIDATED, 3, 3, Some(hash)),
            hash,
            3,
            7
        ));
        // An empty generation validates at zero units and zero bound.
        let empty = Job {
            expected_count: 0,
            captured_count: 0,
            import_cursor: 0,
            validation_cursor: 0,
            ..job(VALIDATED, 0, 0, Some(hash))
        };
        assert!(publish_ready(&empty, hash, 0, 0));
    }
}
