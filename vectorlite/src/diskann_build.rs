//! Owned-RAM, full-precision native DiskANN OneShot construction.
//!
//! This module has no database, callback, registry, or filesystem dependency. The SQL
//! owner must finish its readers and qualify its connection *before* calling `build`.
//! Only checked owned input enters the coordinator; only immutable owned topology
//! leaves it. Durable identities/fencing and retention are the caller's responsibility.
//!
//! The orchestration uses public, unmodified DiskANN 0.60.0 APIs. Scalar insertion
//! and final pruning do not spawn tasks in that version. An independent, joined
//! coordinator owns a private current-thread Tokio runtime, so an ambient host runtime
//! is never entered or nested. Native allocations/panics may still abort the process;
//! memory admission is an estimate, not an allocator or process-RSS guarantee.
#![deny(unsafe_op_in_unsafe_fn)]

use std::{
    collections::HashSet,
    fmt,
    mem::size_of,
    num::NonZeroUsize,
    sync::{
        atomic::{AtomicBool, Ordering},
        Arc, RwLock,
    },
    time::{Duration, Instant},
};

use diskann::neighbor::Neighbor;
use diskann::{
    graph::{
        config::{Builder, MaxDegree, PruneKind},
        glue::{InsertStrategy, PruneStrategy},
        AdjacencyList, DiskANNIndex,
    },
    provider::DefaultContext,
};
use diskann_providers::utils::{create_rnd_from_optional_seed, MAX_MEDOID_SAMPLE_SIZE};
use diskann_vector::{
    distance::{Metric, SquaredL2},
    PureDistanceFunction,
};
use rand::distr::Distribution;
use rand_distr::StandardUniform;
use sha2::{Digest, Sha256};

#[cfg(feature = "memtrace")]
#[path = "diskann_build/memtrace.rs"]
mod memtrace;
#[cfg(not(feature = "memtrace"))]
mod memtrace {
    pub(crate) const PHASE_MEDOID: usize = 1;
    pub(crate) const PHASE_INSERT: usize = 2;
    pub(crate) const PHASE_PRUNE: usize = 3;
    pub(crate) const PHASE_EXTRACT: usize = 4;
    pub(crate) const PHASE_RELABEL: usize = 5;
    pub(crate) const PHASE_QUANTIZE: usize = 6;
    pub(crate) const PHASE_HANDOFF: usize = 7;
    pub(crate) fn enter(_phase: usize) {}
}

/// Start the process-wide allocator census before any build-side SQL materialization.
/// The control frontend owns this boundary; the native coordinator must not reset a
/// trace that already contains the materialize phase.
#[cfg(feature = "memtrace")]
pub(crate) fn memtrace_begin() {
    memtrace::begin();
}

#[path = "diskann_build/owned_provider.rs"]
mod owned_provider;
use owned_provider::{OwnedFullPrecision, OwnedProvider};

use crate::{
    diskann_quant::{
        resolve_quantizer_plan, train_and_encode, EffectiveQuantizer, QuantizedArtifact,
    },
    index_options::QuantizationMode,
};

pub type BuildResult<T> = Result<T, BuildError>;
/// Requested stack for the independent native coordinator; admission includes it.
pub const COORDINATOR_STACK_BYTES: usize = 2 * 1024 * 1024;
type NativeProvider = OwnedProvider;

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum BuildError {
    InvalidInput(String),
    InvalidConfig(String),
    Limit(String),
    Allocation,
    Native {
        stage: &'static str,
        message: String,
    },
    InvalidTopology(String),
    Cancelled,
    Coordinator(String),
    NativePanic,
    Teardown,
}

impl fmt::Display for BuildError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidInput(s)
            | Self::InvalidConfig(s)
            | Self::Limit(s)
            | Self::InvalidTopology(s)
            | Self::Coordinator(s) => f.write_str(s),
            Self::Native { stage, message } => write!(f, "DiskANN {stage}: {message}"),
            Self::Allocation => f.write_str("DiskANN owned build allocation failed"),
            Self::Cancelled => f.write_str("DiskANN owned build cancelled"),
            Self::NativePanic => {
                f.write_str("DiskANN native coordinator panicked; no candidate returned")
            }
            Self::Teardown => {
                f.write_str("DiskANN native runtime still had live tasks; no candidate returned")
            }
        }
    }
}
impl std::error::Error for BuildError {}

fn native_error(stage: &'static str, error: impl fmt::Display) -> BuildError {
    BuildError::Native {
        stage,
        message: error.to_string(),
    }
}
fn overflow() -> BuildError {
    BuildError::Limit("DiskANN owned build size/ID arithmetic overflow".into())
}
fn add(a: usize, b: usize) -> BuildResult<usize> {
    a.checked_add(b).ok_or_else(overflow)
}
fn mul(a: usize, b: usize) -> BuildResult<usize> {
    a.checked_mul(b)
        .filter(|&n| n <= isize::MAX as usize)
        .ok_or_else(overflow)
}
fn aligned_bytes(bytes: usize) -> BuildResult<usize> {
    mul(add(bytes, 63)? / 64, 64)
}
fn reserved_vec<T>(capacity: usize) -> BuildResult<Vec<T>> {
    mul(capacity, size_of::<T>())?;
    let mut result = Vec::new();
    result
        .try_reserve_exact(capacity)
        .map_err(|_| BuildError::Allocation)?;
    Ok(result)
}

/// There is deliberately no inner-product variant. Cosine input is already encoded
/// by canonical extension policy, including its finite zero-vector representation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BuildMetric {
    L2Squared,
    CosineNormalized,
}
impl BuildMetric {
    fn native(self) -> Metric {
        match self {
            Self::L2Squared => Metric::L2,
            Self::CosineNormalized => Metric::CosineNormalized,
        }
    }
    pub(crate) fn tag(self) -> u8 {
        match self {
            Self::L2Squared => 0,
            Self::CosineNormalized => 1,
        }
    }
    pub(crate) fn from_tag(tag: u8) -> Option<Self> {
        match tag {
            0 => Some(Self::L2Squared),
            1 => Some(Self::CosineNormalized),
            _ => None,
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct BuildConfig {
    pub dimension: usize,
    pub metric: BuildMetric,
    pub max_degree: usize,
    pub construction_l: usize,
    pub alpha: f32,
    pub seed: u64,
    /// Exactly one is supported. Zero/auto and parallel construction are rejected.
    pub workers: usize,
    /// Navigation-code policy resolved once by the shared quantizer plan.
    pub quantization: QuantizationMode,
}
impl BuildConfig {
    fn native_config(&self) -> BuildResult<diskann::graph::Config> {
        if self.dimension == 0 || self.dimension > u32::MAX as usize {
            return Err(BuildError::InvalidConfig(
                "invalid DiskANN build dimension".into(),
            ));
        }
        mul(self.dimension, size_of::<f32>())?;
        if !(2..=10_000).contains(&self.max_degree) {
            return Err(BuildError::InvalidConfig(
                "DiskANN degree must be between 2 and 10000".into(),
            ));
        }
        if self.construction_l == 0 || self.construction_l > u32::MAX as usize {
            return Err(BuildError::InvalidConfig(
                "DiskANN build list size must be positive and at most u32::MAX".into(),
            ));
        }
        if !self.alpha.is_finite() || self.alpha < 1.0 {
            return Err(BuildError::InvalidConfig(
                "DiskANN alpha must be finite and at least 1".into(),
            ));
        }
        if self.workers != 1 {
            return Err(BuildError::InvalidConfig(
                "DiskANN owned build requires exactly one native worker".into(),
            ));
        }
        // SQ8 and SQ4 codes have one fixed stride each, so a dimension above the
        // tagless slab payload bound can only be declared by Auto/PQ. Fail here,
        // before any native allocation.
        if let Some(maximum) = self
            .quantization
            .max_dim(self.metric == BuildMetric::CosineNormalized)
        {
            if self.dimension > maximum {
                return Err(BuildError::InvalidConfig(format!(
                    "DiskANN quantization={} supports at most {maximum} dimensions on this metric; this build requests {}",
                    self.quantization.as_str(),
                    self.dimension
                )));
            }
        }
        if !cfg!(target_endian = "little") {
            return Err(BuildError::InvalidConfig(
                "native DiskANN build requires a little-endian platform".into(),
            ));
        }
        // Full-precision OneShot uses saturation after pruning. Both approved
        // metrics map to native TriangleInequality, via the public metric mapping.
        Builder::new_with(
            self.max_degree,
            MaxDegree::default_slack(),
            self.construction_l,
            PruneKind::from_metric(self.metric.native()),
            |b| {
                b.alpha(self.alpha);
                b.max_minibatch_par(1);
                b.saturate_after_prune(true);
            },
        )
        .build()
        .map_err(|e| native_error("configuration", e))
    }
    pub fn digest(&self) -> [u8; 32] {
        let mut hash = Sha256::new();
        hash.update(b"vectorlite/native-oneshot/0.60.0/config/v2");
        hash.update((self.dimension as u64).to_le_bytes());
        hash.update([self.metric.tag()]);
        hash.update(b"quantization=");
        hash.update(self.quantization.as_str().as_bytes());
        hash.update((self.max_degree as u64).to_le_bytes());
        hash.update((self.construction_l as u64).to_le_bytes());
        hash.update(self.alpha.to_bits().to_le_bytes());
        hash.update(self.seed.to_le_bytes());
        hash.update((self.workers as u64).to_le_bytes());
        // Fixed OneShot protocol: saturation, native default slack, occlusion
        // cap750, full backedges, one frozen point, native default prefetch.
        hash.update(b"saturate=true/slack=1.3/occlusion=750/backedges=R/frozen=1/prefetch=default");
        hash.finalize().into()
    }
}

/// Budget shared with operation-local SQL buffers and other retained candidates.
/// The caller supplies those coexistence bytes explicitly; this module never reads
/// query/cache limits or treats this admission as a hard memory/RSS cap.
#[derive(Debug, Clone, Copy)]
pub struct BuildLimits {
    pub memory_budget_bytes: usize,
    pub external_reservation_bytes: usize,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MemoryAdmission {
    pub input_bytes: usize,
    pub provider_vector_bytes: usize,
    pub provider_graph_bytes: usize,
    /// Phase-member bound for insert-time search/prune scratch.
    pub insert_workspace_bytes: usize,
    /// Phase-member bound for extraction/relabel scratch (CSR setup excluded) plus
    /// the retained pooled search scratch, which stays live until `compute` returns.
    pub extract_workspace_bytes: usize,
    /// Phase-member bound for quantizer encode scratch plus the retained pooled search
    /// scratch and the BFS old-to-new remap table, both live until after encoding.
    pub encode_workspace_bytes: usize,
    /// Retained code-artifact upper bound, also a member of the encode phase.
    pub artifact_upper_bytes: usize,
    pub native_workspace_bytes: usize,
    pub retained_upper_bytes: usize,
    pub medoid_reader_bytes: usize,
    pub native_coordinator_stack_bytes: usize,
    pub runtime_and_allocator_allowance_bytes: usize,
    pub external_reservation_bytes: usize,
    /// Maximum of the documented phase members, not the sum of all fields.
    pub peak_estimate_bytes: usize,
}

fn next_power_of_two(value: usize) -> BuildResult<usize> {
    let mut result = 1usize;
    while result < value {
        result = result.checked_mul(2).ok_or_else(overflow)?;
    }
    Ok(result)
}

/// The pinned scalar construction allocates two differently-sized visited
/// structures per insert. The pooled `HashSet<u32>` is hinted with
/// `ceil(1.1 * physical_degree * 1.3 * (L + frozen))` entries; the per-insert
/// `Vec<Neighbor<u32, f32>>` uses the pruned degree. Charging twice each covers
/// allocate-new-before-free-old growth in both containers.
///
/// The two charges are reported separately because they have different lifetimes:
/// `DiskANNIndex` owns the pooled `HashSet` through its private `SearchScratch`, while
/// the pruned record `Vec` is a local inside the pinned insert call.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct VisitedWorkspace {
    pooled_hash_bytes: usize,
    per_insert_record_bytes: usize,
}

impl VisitedWorkspace {
    fn total(self) -> BuildResult<usize> {
        add(self.pooled_hash_bytes, self.per_insert_record_bytes)
    }
}

fn visited_workspace_bytes(
    native: &diskann::graph::Config,
    config: &BuildConfig,
    nodes: usize,
) -> BuildResult<VisitedWorkspace> {
    const MARGIN_FACTOR: f64 = 1.1;
    const GRAPH_SLACK_FACTOR: f64 = 1.3;
    let l_with_frozen = add(config.construction_l, 1)?;
    let entries = |degree: usize| -> BuildResult<usize> {
        let estimate =
            (MARGIN_FACTOR * degree as f64 * GRAPH_SLACK_FACTOR * l_with_frozen as f64).ceil();
        if !estimate.is_finite() || estimate > usize::MAX as f64 {
            return Err(overflow());
        }
        Ok((estimate as usize).max(nodes))
    };
    let hash_entries = entries(native.max_degree().get())?;
    let bucket_entries = mul(hash_entries, 8)?;
    let buckets = next_power_of_two(bucket_entries.div_ceil(7))?;
    let hash_bytes = mul(buckets, 5)?;
    let record_entries = entries(native.pruned_degree().get())?;
    let record_bytes = mul(next_power_of_two(record_entries)?, 8)?;
    Ok(VisitedWorkspace {
        pooled_hash_bytes: mul(hash_bytes, 2)?,
        per_insert_record_bytes: mul(record_bytes, 2)?,
    })
}

fn extracted_metadata_bytes(
    population: usize,
    config: &BuildConfig,
    nodes: usize,
) -> BuildResult<usize> {
    let vector_bytes = mul(config.dimension, 4)?;
    let mut total = size_of::<OwnedTopology>();
    total = add(total, mul(add(nodes, 1)?, 8)?)?;
    total = add(total, mul(mul(nodes, config.max_degree)?, 4)?)?;
    total = add(total, mul(population, size_of::<u32>())?)?;
    if nodes != 0 {
        total = add(total, vector_bytes)?;
    }
    Ok(total)
}

fn add_peak(parts: &[usize]) -> BuildResult<usize> {
    let mut total = 0;
    for &bytes in parts {
        total = add(total, bytes)?;
    }
    Ok(total)
}

/// Check N, the frozen node N, and the native exclusive end N+1 before allocation.
/// The provider's neighbor implementation allocates an additional unused row;
/// that N+2 allocation is separately admitted (it is not an extra native node).
fn checked_population(population: usize) -> BuildResult<(u32, u32)> {
    let n = u32::try_from(population).map_err(|_| overflow())?;
    let end = if n == 0 {
        0
    } else {
        n.checked_add(1).ok_or_else(overflow)?
    };
    add(population, 2)?;
    Ok((n, end))
}

/// Admission before materialization, assuming an exact-size owned input Vec.
/// `build` rechecks the actual Vec capacity, so spare capacity cannot bypass it.
pub fn admit(
    population: usize,
    config: &BuildConfig,
    limits: BuildLimits,
) -> BuildResult<MemoryAdmission> {
    let native = config.native_config()?;
    checked_population(population)?;
    let input_bytes = mul(mul(population, config.dimension)?, size_of::<f32>())?;
    admit_capacity(population, config, limits, input_bytes, &native)
}
fn admit_capacity(
    population: usize,
    config: &BuildConfig,
    limits: BuildLimits,
    input_bytes: usize,
    native: &diskann::graph::Config,
) -> BuildResult<MemoryAdmission> {
    if limits.memory_budget_bytes == 0 || limits.memory_budget_bytes > isize::MAX as usize {
        return Err(BuildError::Limit(
            "DiskANN build memory budget must be positive and at most isize::MAX".into(),
        ));
    }
    let (_, end) = checked_population(population)?;
    let nodes = end as usize;
    let vector_bytes = mul(config.dimension, 4)?;
    // One plan resolution feeds both the retained bound and the encode workspace, so
    // the quantized artifact is charged exactly once and never double counted later.
    let plan = resolve_quantizer_plan(
        config.quantization,
        config.dimension,
        config.metric,
        population as u64,
    )?;
    let metadata_upper_bytes = extracted_metadata_bytes(population, config, nodes)?;
    let artifact_upper_bytes = plan.artifact_retained_upper_bytes()?;
    let retained_upper_bytes = add(metadata_upper_bytes, artifact_upper_bytes)?;
    // T5's provider owns the checked snapshot and serves it by direct slice, so the
    // build no longer allocates a second population-sized vector store. The stock
    // neighbour store's aligned rows and locks remain a real allocation.
    let provider_vector_bytes = 0;
    let provider_graph_bytes = if nodes == 0 {
        0
    } else {
        let graph_rows = add(nodes, 1)?;
        let physical_degree = native.max_degree().get();
        add(
            add(
                mul(
                    graph_rows,
                    aligned_bytes(mul(add(physical_degree, 1)?, 4)?)?,
                )?,
                60,
            )?,
            add(mul(graph_rows, size_of::<RwLock<()>>())?, 1024)?,
        )?
    };
    let stack_bytes = if nodes == 0 {
        0
    } else {
        COORDINATOR_STACK_BYTES
    };
    let runtime_bytes = if nodes == 0 { 0 } else { 6 * 1024 * 1024 };
    let external = limits.external_reservation_bytes;
    if nodes == 0 {
        let peak = add_peak(&[input_bytes, retained_upper_bytes, external])?;
        if peak > isize::MAX as usize || peak > limits.memory_budget_bytes {
            return Err(BuildError::Limit(format!("DiskANN owned build admission requires {peak} bytes; budget is {} bytes (estimate, not RSS cap)", limits.memory_budget_bytes)));
        }
        return Ok(MemoryAdmission {
            input_bytes,
            provider_vector_bytes: 0,
            provider_graph_bytes: 0,
            insert_workspace_bytes: 0,
            extract_workspace_bytes: 0,
            encode_workspace_bytes: 0,
            artifact_upper_bytes,
            native_workspace_bytes: 0,
            retained_upper_bytes,
            medoid_reader_bytes: 0,
            native_coordinator_stack_bytes: 0,
            runtime_and_allocator_allowance_bytes: 0,
            external_reservation_bytes: external,
            peak_estimate_bytes: peak,
        });
    }
    let visited = visited_workspace_bytes(native, config, nodes)?;
    // Search queue, prune state, adjacency scratch and the bounded BFS/relabel helpers.
    let insert_workspace = add_peak(&[
        visited.total()?,
        mul(add(config.construction_l, 2)?, size_of::<Neighbor<u32>>())?,
        mul(native.max_degree().get(), 8)?,
        mul(native.max_occlusion_size().get(), 8)?,
    ])?;
    // Extraction writes the final CSR/metadata (charged in retained_upper) while the
    // native provider is alive. T3 emits that CSR directly in BFS order and permutes
    // the snapshot in place, so relabeling keeps only one inverse permutation, the
    // BFS queue/seen and one row of scratch. `seen` is a `Vec<bool>` (one byte per
    // live row), not a bitset; the separate `population.div_ceil(8)` charge is the
    // cycle-permutation bitset, and both are live at different points in the phase.
    let relabel_bytes = add_peak(&[
        mul(population, size_of::<u32>())?,
        mul(population, 4)?,
        population,
        population.div_ceil(8),
        vector_bytes,
        mul(config.max_degree, 8)?,
    ])?;
    // The extraction only moves `index.data_provider` out of the index. The remaining
    // fields, including the pooled `SearchScratch` (and its growth-inclusive HashSet),
    // live until `compute` returns, so that retained charge is a member of extraction.
    // The per-insert pruned record Vec is a local inside the pinned insert call and is
    // already gone. Both lifetimes follow from the pinned types.
    let extract_workspace = add_peak(&[relabel_bytes, visited.pooled_hash_bytes])?;
    // Encode runs while the BFS old-to-new table is still live (it is dropped only
    // after the remap that follows encoding) and while the partially moved index still
    // owns the pooled search scratch.
    let encode_workspace = add_peak(&[
        plan.encode_workspace_bytes()?,
        mul(population, size_of::<u32>())?,
        visited.pooled_hash_bytes,
    ])?;
    // Row-sized buffers coexist with the snapshot in each phase: the eagerly
    // allocated frozen root, the f32 centroid and the copied medoid vector in the
    // medoid phase; the root, the rotated last-row side copy and the accessor's
    // owned query buffer (`VectorRepr::query_distance` boxes the query) in
    // insert/prune; the last-row side copy in extract, where the root row is
    // already part of the metadata upper bound.
    let medoid_rows = mul(vector_bytes, 3)?;
    let insert_rows = mul(vector_bytes, 3)?;
    let extract_rows = vector_bytes;
    let insert_phase = add_peak(&[
        input_bytes,
        provider_vector_bytes,
        provider_graph_bytes,
        insert_workspace,
        insert_rows,
        stack_bytes,
        runtime_bytes,
        external,
    ])?;
    // T2 computes the sampled medoid directly over the owned snapshot; the pinned
    // dense reader no longer exists on any shape.
    let medoid_reader_bytes = 0;
    let medoid_phase = add_peak(&[
        input_bytes,
        provider_vector_bytes,
        provider_graph_bytes,
        medoid_reader_bytes,
        medoid_rows,
        stack_bytes,
        runtime_bytes,
        external,
    ])?;
    let extract_phase = add_peak(&[
        input_bytes,
        provider_vector_bytes,
        provider_graph_bytes,
        metadata_upper_bytes,
        extract_workspace,
        extract_rows,
        stack_bytes,
        runtime_bytes,
        external,
    ])?;
    let encode_phase = add_peak(&[
        input_bytes,
        retained_upper_bytes,
        encode_workspace,
        stack_bytes,
        runtime_bytes,
        external,
    ])?;
    let handoff_phase = add_peak(&[retained_upper_bytes, runtime_bytes, external])?;
    let peak = *[
        input_bytes,
        medoid_phase,
        insert_phase,
        extract_phase,
        encode_phase,
        handoff_phase,
    ]
    .iter()
    .max()
    .ok_or_else(overflow)?;
    if peak > isize::MAX as usize || peak > limits.memory_budget_bytes {
        return Err(BuildError::Limit(format!("DiskANN owned build admission requires {peak} bytes; budget is {} bytes (estimate, not RSS cap)", limits.memory_budget_bytes)));
    }
    Ok(MemoryAdmission {
        input_bytes,
        provider_vector_bytes,
        provider_graph_bytes,
        insert_workspace_bytes: insert_workspace,
        extract_workspace_bytes: extract_workspace,
        encode_workspace_bytes: encode_workspace,
        artifact_upper_bytes,
        native_workspace_bytes: insert_workspace
            .max(extract_workspace)
            .max(encode_workspace),
        retained_upper_bytes,
        medoid_reader_bytes,
        native_coordinator_stack_bytes: stack_bytes,
        runtime_and_allocator_allowance_bytes: runtime_bytes,
        external_reservation_bytes: external,
        peak_estimate_bytes: peak,
    })
}

/// Checked *canonical* float32 snapshot, densely ordered as native IDs 0..N-1.
/// This constructor does not normalize again. The caller must have applied the
/// existing canonical cosine encoder exactly once, including its zero policy.
/// Revalidation preserves the existing metric-specific finite/norm restrictions;
/// it deliberately does not invent a new unit-norm tolerance or numeric policy.
#[derive(Debug)]
pub struct CheckedSnapshot {
    population: usize,
    dimension: usize,
    metric: BuildMetric,
    values: Vec<f32>,
    digest: [u8; 32],
}
impl CheckedSnapshot {
    pub fn new(
        population: usize,
        dimension: usize,
        metric: BuildMetric,
        values: Vec<f32>,
    ) -> BuildResult<Self> {
        checked_population(population)?;
        if dimension == 0 || dimension > u32::MAX as usize {
            return Err(BuildError::InvalidInput(
                "invalid DiskANN snapshot dimension".into(),
            ));
        }
        let length = mul(population, dimension)?;
        mul(length, 4)?;
        if values.len() != length {
            return Err(BuildError::InvalidInput(
                "DiskANN snapshot length does not match its declared population/dimension".into(),
            ));
        }
        let mut hash = Sha256::new();
        hash.update(b"vectorlite/native-oneshot/0.60.0/snapshot/v1");
        hash.update((population as u64).to_le_bytes());
        hash.update((dimension as u64).to_le_bytes());
        hash.update([metric.tag()]);
        for vector in values.chunks_exact(dimension) {
            validate_numeric(vector, metric)?;
            for value in vector {
                hash.update(value.to_bits().to_le_bytes());
            }
        }
        Ok(Self {
            population,
            dimension,
            metric,
            values,
            digest: hash.finalize().into(),
        })
    }
    pub fn population(&self) -> usize {
        self.population
    }
    pub fn digest(&self) -> [u8; 32] {
        self.digest
    }
}
fn validate_numeric(vector: &[f32], metric: BuildMetric) -> BuildResult<()> {
    if vector.iter().any(|v| !v.is_finite()) {
        return Err(BuildError::InvalidInput(
            "DiskANN snapshot contains a non-finite float32 value".into(),
        ));
    }
    let norm: f64 = vector.iter().map(|&v| f64::from(v).powi(2)).sum();
    let maximum = match metric {
        BuildMetric::L2Squared => f64::from(f32::MAX) / 4.0,
        BuildMetric::CosineNormalized => f64::from(f32::MAX),
    };
    if !norm.is_finite() || norm > maximum {
        return Err(BuildError::InvalidInput(match metric {
            BuildMetric::L2Squared => "DiskANN squared L2 requires squared norm <= f32::MAX/4 to avoid distance overflow",
            BuildMetric::CosineNormalized => "DiskANN cosine norm would overflow float32",
        }.into()));
    }
    Ok(())
}

#[derive(Debug, Clone, Copy, Default)]
struct MedoidStats {
    read_bytes: u64,
    full_scan_vectors: usize,
    readers_closed: usize,
}

/// Reproduce the pinned sampled-medoid helper directly over the owned snapshot.
///
/// Pass 1 draws the same deterministic Bernoulli sample from the seeded `StdRng`
/// and accumulates an **f32** centroid of the sampled rows only (no norm pass).
/// Pass 2 evaluates `SquaredL2` between that centroid and every original row in
/// ordinal order, keeping the first strict minimum. This is exactly the pinned
/// two-pass contract; a sample-only scan or an f64 centroid changes the graph.
fn find_medoid_sampled(
    values: &[f32],
    population: usize,
    dimension: usize,
    seed: u64,
    cancellation: &Cancellation,
) -> BuildResult<(Vec<f32>, usize, MedoidStats)> {
    find_medoid_sampled_with(values, population, dimension, seed, || cancellation.check())
}

fn find_medoid_sampled_with<F>(
    values: &[f32],
    population: usize,
    dimension: usize,
    seed: u64,
    mut check: F,
) -> BuildResult<(Vec<f32>, usize, MedoidStats)>
where
    F: FnMut() -> BuildResult<()>,
{
    let length = mul(population, dimension)?;
    if values.len() != length || population == 0 || dimension == 0 {
        return Err(BuildError::InvalidInput(
            "invalid native medoid snapshot shape".into(),
        ));
    }
    let sampling_rate = if MAX_MEDOID_SAMPLE_SIZE >= population {
        1.0
    } else {
        MAX_MEDOID_SAMPLE_SIZE as f64 / population as f64
    };
    let mut rng = create_rnd_from_optional_seed(Some(seed));
    let distribution = StandardUniform;
    let mut centroid = reserved_vec::<f32>(dimension)?;
    centroid.resize(dimension, 0.0);
    let mut sampled = 0usize;
    let mut read_bytes = 0u64;
    for ordinal in 0..population {
        let draw: f64 = distribution.sample(&mut rng);
        if draw < sampling_rate {
            check()?;
            let start = ordinal * dimension;
            for (target, &value) in centroid.iter_mut().zip(&values[start..start + dimension]) {
                *target += value;
            }
            sampled += 1;
            read_bytes = read_bytes
                .checked_add((dimension * 4) as u64)
                .ok_or_else(overflow)?;
        }
    }
    if sampled == 0 {
        return Err(native_error(
            "medoid",
            "Trying to compute centroid on zero vectors",
        ));
    }
    let divisor = sampled as f32;
    for value in &mut centroid {
        *value /= divisor;
    }
    let mut best = f32::MAX;
    let mut best_id = None;
    for ordinal in 0..population {
        check()?;
        let start = ordinal * dimension;
        let distance = SquaredL2::evaluate(centroid.as_slice(), &values[start..start + dimension]);
        if distance < best {
            best = distance;
            best_id = Some(ordinal);
        }
        read_bytes = read_bytes
            .checked_add((dimension * 4) as u64)
            .ok_or_else(overflow)?;
    }
    let best_id = best_id.ok_or_else(|| native_error("medoid", "medoid not found"))?;
    let start = best_id * dimension;
    let mut medoid = reserved_vec::<f32>(dimension)?;
    medoid.extend_from_slice(&values[start..start + dimension]);
    Ok((
        medoid,
        best_id,
        MedoidStats {
            read_bytes,
            full_scan_vectors: population,
            readers_closed: 0,
        },
    ))
}

/// Cooperative cancellation only; it cannot preempt an arbitrary native operation.
#[derive(Debug, Clone, Default)]
pub struct Cancellation(Arc<AtomicBool>);
impl Cancellation {
    pub fn cancel(&self) {
        self.0.store(true, Ordering::Release);
    }
    pub fn is_cancelled(&self) -> bool {
        self.0.load(Ordering::Acquire)
    }
    pub(crate) fn check(&self) -> BuildResult<()> {
        if self.is_cancelled() {
            Err(BuildError::Cancelled)
        } else {
            Ok(())
        }
    }
    /// The shared flag, for the pinned upstream cancellation adapters.
    pub(crate) fn as_atomic(&self) -> &AtomicBool {
        &self.0
    }
}

#[derive(Debug, Default, Clone)]
pub struct BuildStats {
    pub native_workers: usize,
    pub native_coordinator_threads: usize,
    pub inserted_vectors: u32,
    pub pruned_nodes: u32,
    pub extracted_nodes: u32,
    pub reachable_nodes: u32,
    pub edge_count: usize,
    pub min_degree: usize,
    pub max_degree: usize,
    pub medoid_read_bytes: u64,
    pub medoid_full_scan_vectors: usize,
    pub medoid_readers_closed: usize,
    /// Diagnostic: owned snapshot base address modulo 64 bytes.
    pub snapshot_base_alignment: usize,
    pub native_alive_tasks_at_teardown: usize,
    pub coordinator_joined: bool,
    pub retained_bytes: usize,
    pub medoid_time: Duration,
    pub insert_time: Duration,
    pub prune_time: Duration,
    pub extract_time: Duration,
    pub total_time: Duration,
    #[cfg(feature = "memtrace")]
    pub memory_trace: Option<memtrace::Trace>,
}
impl BuildStats {
    /// Statistics JSON extension for `memtrace`; absent unless the feature was
    /// enabled at compile time, so the normal control JSON shape is unchanged.
    pub fn memory_trace_json(&self) -> Option<serde_json::Value> {
        #[cfg(feature = "memtrace")]
        {
            self.memory_trace
                .as_ref()
                .map(|trace| serde_json::to_value(trace).expect("memtrace JSON serialization"))
        }
        #[cfg(not(feature = "memtrace"))]
        {
            None
        }
    }
}

/// Immutable CSR in native order, including frozen root N for nonempty inputs.
/// Ordinary vectors stay in the caller's durable snapshot; only the frozen vector
/// is retained here. No provider, runtime, task, input Vec or borrowed pointer escapes.
#[derive(Debug)]
pub struct OwnedTopology {
    config: BuildConfig,
    population: u32,
    root: Option<u32>,
    medoid_ordinal: Option<u32>,
    root_vector: Vec<f32>,
    offsets: Vec<u64>,
    neighbors: Vec<u32>,
    /// Breadth-first permutation: new local id -> original snapshot ordinal.
    source_ordinals: Vec<u32>,
    /// Navigation codes in the same breadth-first order, when the policy wrote any.
    quantized: Option<QuantizedArtifact>,
    snapshot_digest: [u8; 32],
    config_digest: [u8; 32],
    topology_digest: [u8; 32],
    admission: MemoryAdmission,
    stats: BuildStats,
}
impl OwnedTopology {
    pub fn config(&self) -> &BuildConfig {
        &self.config
    }
    pub fn population(&self) -> u32 {
        self.population
    }
    pub fn node_count(&self) -> usize {
        self.offsets.len() - 1
    }
    pub fn root(&self) -> Option<u32> {
        self.root
    }
    pub fn medoid_ordinal(&self) -> Option<u32> {
        self.medoid_ordinal
    }
    pub fn root_vector(&self) -> &[f32] {
        &self.root_vector
    }
    pub fn offsets(&self) -> &[u64] {
        &self.offsets
    }
    pub fn adjacency(&self) -> &[u32] {
        &self.neighbors
    }
    /// Original snapshot ordinal for one breadth-first local id. The frozen root has
    /// no source ordinal and reports None.
    pub fn source_ordinal(&self, local_id: u32) -> Option<u32> {
        if local_id >= self.population {
            return None;
        }
        self.source_ordinals.get(local_id as usize).copied()
    }
    pub fn source_ordinals(&self) -> &[u32] {
        &self.source_ordinals
    }
    pub fn quantized(&self) -> Option<&QuantizedArtifact> {
        self.quantized.as_ref()
    }
    pub fn code_row_count(&self) -> usize {
        self.quantized
            .as_ref()
            .map_or(0, QuantizedArtifact::code_row_count)
    }
    pub fn effective_quantizer(&self) -> EffectiveQuantizer {
        self.quantized
            .as_ref()
            .map_or(EffectiveQuantizer::None, |artifact| {
                artifact.header().effective_quantizer()
            })
    }
    pub fn neighbors(&self, id: u32) -> Option<&[u32]> {
        let id = id as usize;
        let start = usize::try_from(*self.offsets.get(id)?).ok()?;
        let end = usize::try_from(*self.offsets.get(id.checked_add(1)?)?).ok()?;
        self.neighbors.get(start..end)
    }
    pub fn snapshot_digest(&self) -> [u8; 32] {
        self.snapshot_digest
    }
    pub fn config_digest(&self) -> [u8; 32] {
        self.config_digest
    }
    pub fn topology_digest(&self) -> [u8; 32] {
        self.topology_digest
    }
    pub fn admission(&self) -> MemoryAdmission {
        self.admission
    }
    pub fn stats(&self) -> &BuildStats {
        &self.stats
    }

    /// Full, fallible shape/hash validation for qualification and bounded-import
    /// owners. Production publication must not hide this O(N+E) scan in a short lock.
    pub fn validate(&self) -> BuildResult<()> {
        let (_, end) = checked_population(self.population as usize)?;
        let nodes = end as usize;
        if self.offsets.len() != add(nodes, 1)?
            || self.offsets.first() != Some(&0)
            || self.offsets.last().copied() != Some(self.neighbors.len() as u64)
        {
            return Err(BuildError::InvalidTopology(
                "invalid DiskANN CSR shape".into(),
            ));
        }
        if nodes == 0 {
            if self.root.is_some()
                || self.medoid_ordinal.is_some()
                || !self.root_vector.is_empty()
                || !self.neighbors.is_empty()
                || !self.source_ordinals.is_empty()
                || self.quantized.is_some()
            {
                return Err(BuildError::InvalidTopology(
                    "invalid empty DiskANN topology".into(),
                ));
            }
        } else {
            if self.root != Some(self.population)
                || self.medoid_ordinal.is_none_or(|id| id >= self.population)
                || self.root_vector.len() != self.config.dimension
            {
                return Err(BuildError::InvalidTopology(
                    "invalid native DiskANN root/medoid".into(),
                ));
            }
            validate_numeric(&self.root_vector, self.config.metric)?;
        }
        if nodes != 0 {
            let mut unique = HashSet::new();
            unique
                .try_reserve(self.config.max_degree)
                .map_err(|_| BuildError::Allocation)?;
            for id in 0..end {
                let list = self.neighbors(id).ok_or_else(|| {
                    BuildError::InvalidTopology("invalid DiskANN CSR offsets".into())
                })?;
                validate_neighbors(id, end, self.config.max_degree, list, &mut unique)?;
            }
        }
        self.validate_relabeling()?;
        if self.config_digest != self.config.digest()
            || self.topology_digest != self.calculate_topology_digest()
        {
            return Err(BuildError::InvalidTopology(
                "DiskANN topology/config digest mismatch".into(),
            ));
        }
        Ok(())
    }

    /// The breadth-first permutation must be a bijection on the live ordinals and the
    /// stored codes must match the one shared plan for this generation.
    fn validate_relabeling(&self) -> BuildResult<()> {
        let population = self.population as usize;
        if self.source_ordinals.len() != population {
            return Err(BuildError::InvalidTopology(
                "DiskANN source ordinal permutation length mismatch".into(),
            ));
        }
        let mut seen = reserved_vec::<bool>(population)?;
        seen.resize(population, false);
        for &ordinal in self.source_ordinals() {
            let index = ordinal as usize;
            if index >= population || std::mem::replace(&mut seen[index], true) {
                return Err(BuildError::InvalidTopology(
                    "DiskANN source ordinals are not a permutation".into(),
                ));
            }
        }
        let plan = resolve_quantizer_plan(
            self.config.quantization,
            self.config.dimension,
            self.config.metric,
            self.population as u64,
        )?;
        let expected = population > 0 && plan.is_quantized();
        match (&self.quantized, expected) {
            (None, false) => Ok(()),
            (Some(artifact), true) => {
                artifact.validate()?;
                let header = artifact.header();
                if header.dim as usize != self.config.dimension
                    || header.population != self.population
                    || header.metric != self.config.metric
                {
                    return Err(BuildError::InvalidTopology(
                        "DiskANN code header disagrees with this generation".into(),
                    ));
                }
                if header.effective_kind == EffectiveQuantizer::None {
                    // The explicit 1-row overflow fallback is valid for any quantized
                    // plan: the generation is valid but transparently unquantized.
                    if artifact.code_row_count() != 1 {
                        return Err(BuildError::InvalidTopology(
                            "DiskANN overflow fallback artifact is not a single row".into(),
                        ));
                    }
                    return Ok(());
                }
                if header.effective_kind != plan.effective
                    || header.code_stride != plan.code_stride
                    || header.vectors_per_slab != plan.vectors_per_slab
                    || artifact.code_row_count() != plan.max_code_row_count as usize
                {
                    return Err(BuildError::InvalidTopology(
                        "DiskANN code header disagrees with the shared quantizer plan".into(),
                    ));
                }
                Ok(())
            }
            _ => Err(BuildError::InvalidTopology(
                "DiskANN quantized artifact presence disagrees with the plan".into(),
            )),
        }
    }
    fn calculate_topology_digest(&self) -> [u8; 32] {
        let mut hash = Sha256::new();
        hash.update(b"vectorlite/native-oneshot/0.60.0/topology/v2");
        hash.update(self.snapshot_digest);
        hash.update(self.config_digest);
        hash.update(self.population.to_le_bytes());
        hash.update([u8::from(self.root.is_some())]);
        if let Some(root) = self.root {
            hash.update(root.to_le_bytes());
        }
        if let Some(medoid) = self.medoid_ordinal {
            hash.update(medoid.to_le_bytes());
        }
        for value in &self.root_vector {
            hash.update(value.to_bits().to_le_bytes());
        }
        for offset in &self.offsets {
            hash.update(offset.to_le_bytes());
        }
        for neighbor in &self.neighbors {
            hash.update(neighbor.to_le_bytes());
        }
        // Commit to the breadth-first permutation and to every stored code row, so a
        // reordered graph or a reordered code slab is a different topology.
        for ordinal in self.source_ordinals() {
            hash.update(ordinal.to_le_bytes());
        }
        match &self.quantized {
            None => hash.update([0u8]),
            Some(artifact) => {
                hash.update([1u8]);
                hash.update(artifact.header().encode());
                for row in artifact.param_rows() {
                    hash.update(row);
                }
                for slab in artifact.code_slabs() {
                    hash.update(slab);
                }
            }
        }
        hash.finalize().into()
    }
    fn retained_bytes(&self) -> BuildResult<usize> {
        let mut total = size_of::<Self>();
        total = add(total, mul(self.root_vector.capacity(), 4)?)?;
        total = add(total, mul(self.offsets.capacity(), 8)?)?;
        total = add(total, mul(self.neighbors.capacity(), 4)?)?;
        total = add(total, mul(self.source_ordinals.capacity(), 4)?)?;
        if let Some(artifact) = &self.quantized {
            total = add(total, artifact.retained_bytes()?)?;
        }
        Ok(total)
    }
}
fn validate_neighbors(
    id: u32,
    end: u32,
    max_degree: usize,
    list: &[u32],
    unique: &mut HashSet<u32>,
) -> BuildResult<()> {
    if list.len() > max_degree {
        return Err(BuildError::InvalidTopology(
            "DiskANN native degree exceeds final pruned degree".into(),
        ));
    }
    unique.clear();
    for &neighbor in list {
        if neighbor >= end || neighbor == id || !unique.insert(neighbor) {
            return Err(BuildError::InvalidTopology(
                "DiskANN native adjacency contains an out-of-range/self/duplicate edge".into(),
            ));
        }
    }
    Ok(())
}
#[allow(clippy::too_many_arguments)]
fn emit_native_row<F, G>(
    old_id: u32,
    end: u32,
    max_degree: usize,
    offsets: &mut Vec<u64>,
    neighbors: &mut Vec<u32>,
    list: &mut AdjacencyList<u32>,
    unique: &mut HashSet<u32>,
    min_degree: &mut usize,
    max_degree_seen: &mut usize,
    cancellation: &Cancellation,
    neighbors_of: &mut F,
    check_vector: &mut G,
) -> BuildResult<()>
where
    F: FnMut(u32, &mut AdjacencyList<u32>) -> BuildResult<()>,
    G: FnMut(u32) -> BuildResult<()>,
{
    cancellation.check()?;
    neighbors_of(old_id, list)?;
    validate_neighbors(old_id, end, max_degree, list, unique)?;
    check_vector(old_id)?;
    neighbors.extend_from_slice(list);
    offsets.push(u64::try_from(neighbors.len()).map_err(|_| overflow())?);
    *min_degree = (*min_degree).min(list.len());
    *max_degree_seen = (*max_degree_seen).max(list.len());
    Ok(())
}

struct BfsEmission {
    source_ordinals: Vec<u32>,
    old_to_new: Vec<u32>,
    offsets: Vec<u64>,
    neighbors: Vec<u32>,
    min_degree: usize,
    max_degree: usize,
    edge_count: usize,
}

/// Emit the reference breadth-first CSR directly in BFS row order, while the
/// neighbour lists are still served by the native provider. Rows are ordered
/// exactly as the previous extraction-then-relabel flow: FIFO from the medoid,
/// stored neighbour order, `index < population` traversal guard, unreachable live
/// nodes ascending, then the frozen root as the final row. Edge ids stay native
/// until the single in-place remap after encoding.
fn bfs_emit_native_graph<F, G>(
    population: u32,
    medoid: u32,
    end: u32,
    max_degree: usize,
    cancellation: &Cancellation,
    mut neighbors_of: F,
    mut check_vector: G,
) -> BuildResult<BfsEmission>
where
    F: FnMut(u32, &mut AdjacencyList<u32>) -> BuildResult<()>,
    G: FnMut(u32) -> BuildResult<()>,
{
    let live = population as usize;
    if medoid >= population {
        return Err(BuildError::InvalidTopology(
            "DiskANN medoid ordinal is outside the live population".into(),
        ));
    }
    let nodes = add(live, 1)?;
    let mut offsets = reserved_vec::<u64>(add(nodes, 1)?)?;
    offsets.push(0);
    let mut neighbors = reserved_vec::<u32>(mul(nodes, max_degree)?)?;
    let mut source_ordinals = reserved_vec::<u32>(live)?;
    let mut old_to_new = reserved_vec::<u32>(live)?;
    old_to_new.resize(live, u32::MAX);
    let mut seen = reserved_vec::<bool>(live)?;
    seen.resize(live, false);
    let mut queue = reserved_vec::<u32>(live)?;
    let mut list = AdjacencyList::with_capacity(max_degree);
    let mut unique = HashSet::new();
    unique
        .try_reserve(max_degree)
        .map_err(|_| BuildError::Allocation)?;
    let mut min_degree = max_degree;
    let mut max_degree_seen = 0usize;
    if live > 0 {
        seen[medoid as usize] = true;
        queue.push(medoid);
        let mut cursor = 0usize;
        while cursor < queue.len() {
            let node = queue[cursor];
            emit_native_row(
                node,
                end,
                max_degree,
                &mut offsets,
                &mut neighbors,
                &mut list,
                &mut unique,
                &mut min_degree,
                &mut max_degree_seen,
                cancellation,
                &mut neighbors_of,
                &mut check_vector,
            )?;
            old_to_new[node as usize] = u32::try_from(cursor).map_err(|_| overflow())?;
            source_ordinals.push(node);
            for &neighbor in list.iter() {
                let index = neighbor as usize;
                if index < live && !seen[index] {
                    seen[index] = true;
                    queue.push(neighbor);
                }
            }
            cursor += 1;
        }
        for ordinal in 0..live {
            if !seen[ordinal] {
                let old = u32::try_from(ordinal).map_err(|_| overflow())?;
                emit_native_row(
                    old,
                    end,
                    max_degree,
                    &mut offsets,
                    &mut neighbors,
                    &mut list,
                    &mut unique,
                    &mut min_degree,
                    &mut max_degree_seen,
                    cancellation,
                    &mut neighbors_of,
                    &mut check_vector,
                )?;
                let new = source_ordinals.len();
                old_to_new[ordinal] = u32::try_from(new).map_err(|_| overflow())?;
                source_ordinals.push(old);
            }
        }
        // The frozen root keeps ordinal population and is emitted as the final row.
        emit_native_row(
            population,
            end,
            max_degree,
            &mut offsets,
            &mut neighbors,
            &mut list,
            &mut unique,
            &mut min_degree,
            &mut max_degree_seen,
            cancellation,
            &mut neighbors_of,
            &mut check_vector,
        )?;
    }
    if source_ordinals.len() != live
        || offsets.len() != add(nodes, 1)?
        || old_to_new.contains(&u32::MAX)
    {
        return Err(BuildError::InvalidTopology(
            "DiskANN breadth-first order is not a live-node bijection".into(),
        ));
    }
    Ok(BfsEmission {
        source_ordinals,
        old_to_new,
        offsets,
        edge_count: neighbors.len(),
        neighbors,
        min_degree,
        max_degree: max_degree_seen,
    })
}

/// Cycle-permute the snapshot in place so row `new` holds original ordinal
/// `source_ordinals[new]`. The content is byte-identical to the previous gather,
/// but no population-sized second copy is allocated.
fn permute_rows_in_place(
    values: &mut [f32],
    source_ordinals: &[u32],
    dimension: usize,
) -> BuildResult<()> {
    let population = source_ordinals.len();
    if values.len() != mul(population, dimension)? {
        return Err(BuildError::InvalidInput(
            "DiskANN snapshot permutation length mismatch".into(),
        ));
    }
    let words = population.div_ceil(64);
    let mut done = reserved_vec::<u64>(words)?;
    done.resize(words, 0);
    let mut scratch = reserved_vec::<f32>(dimension)?;
    scratch.resize(dimension, 0.0);
    let mut visited = 0usize;
    for start in 0..population {
        if done[start / 64] & (1u64 << (start % 64)) != 0 {
            continue;
        }
        let first = source_ordinals[start] as usize;
        done[start / 64] |= 1u64 << (start % 64);
        visited += 1;
        if first == start {
            continue;
        }
        scratch.copy_from_slice(&values[start * dimension..(start + 1) * dimension]);
        let mut current = start;
        loop {
            let next = source_ordinals[current] as usize;
            if next >= population {
                return Err(BuildError::InvalidTopology(
                    "DiskANN breadth-first order contains an outside ordinal".into(),
                ));
            }
            if next == start {
                values[current * dimension..(current + 1) * dimension].copy_from_slice(&scratch);
                break;
            }
            if done[next / 64] & (1u64 << (next % 64)) != 0 {
                return Err(BuildError::InvalidTopology(
                    "DiskANN breadth-first order repeats a live node".into(),
                ));
            }
            done[next / 64] |= 1u64 << (next % 64);
            visited += 1;
            values.copy_within(
                next * dimension..(next + 1) * dimension,
                current * dimension,
            );
            current = next;
        }
    }
    if visited != population {
        return Err(BuildError::InvalidTopology(
            "DiskANN breadth-first order is not a live-node bijection".into(),
        ));
    }
    Ok(())
}

/// Remap the sole CSR's native ids to BFS-local ids in one in-place pass.
fn remap_edges_in_place(
    neighbors: &mut [u32],
    old_to_new: &[u32],
    population: u32,
) -> BuildResult<()> {
    for target in neighbors {
        if *target == population {
            continue;
        }
        let mapped = old_to_new.get(*target as usize).copied().ok_or_else(|| {
            BuildError::InvalidTopology("DiskANN adjacency target is outside live".into())
        })?;
        if mapped == u32::MAX {
            return Err(BuildError::InvalidTopology(
                "DiskANN adjacency target was not relabeled".into(),
            ));
        }
        *target = mapped;
    }
    Ok(())
}

fn reachable(topology: &OwnedTopology) -> BuildResult<u32> {
    let Some(root) = topology.root else {
        return Ok(0);
    };
    let mut seen = reserved_vec::<bool>(topology.node_count())?;
    seen.resize(topology.node_count(), false);
    let mut queue = reserved_vec::<u32>(topology.node_count())?;
    seen[root as usize] = true;
    queue.push(root);
    let mut cursor = 0;
    while cursor < queue.len() {
        for &neighbor in topology
            .neighbors(queue[cursor])
            .ok_or_else(|| BuildError::InvalidTopology("invalid reachability input".into()))?
        {
            if !seen[neighbor as usize] {
                seen[neighbor as usize] = true;
                queue.push(neighbor);
            }
        }
        cursor += 1;
    }
    u32::try_from(queue.len()).map_err(|_| overflow())
}

/// Construct one global native OneShot graph. The call is synchronous but safe to
/// invoke from an ambient Tokio runtime: computation and runtime destruction happen
/// on an independent coordinator, which is always joined before any return.
pub fn build(
    snapshot: CheckedSnapshot,
    config: BuildConfig,
    limits: BuildLimits,
    cancellation: Cancellation,
) -> BuildResult<OwnedTopology> {
    build_with_strategy(snapshot, config, limits, cancellation, OwnedFullPrecision)
}
fn build_with_strategy<S>(
    snapshot: CheckedSnapshot,
    config: BuildConfig,
    limits: BuildLimits,
    cancellation: Cancellation,
    strategy: S,
) -> BuildResult<OwnedTopology>
where
    S: for<'a> InsertStrategy<'a, NativeProvider, &'a [f32]> + PruneStrategy<NativeProvider>,
{
    let started = Instant::now();
    // The census is started by the control frontend before SQL materialization.
    // Resetting it here would erase the materialize phase from the trace.
    let native_config = config.native_config()?;
    if snapshot.dimension != config.dimension || snapshot.metric != config.metric {
        return Err(BuildError::InvalidInput(
            "DiskANN snapshot/configuration mismatch".into(),
        ));
    }
    let actual_input_bytes = mul(snapshot.values.capacity(), 4)?;
    let admission = admit_capacity(
        snapshot.population,
        &config,
        limits,
        actual_input_bytes,
        &native_config,
    )?;
    cancellation.check()?;
    // No runtime is created for empty input. It is an explicit empty generation,
    // not a fabricated native medoid or a call to a constructor with max_points=0.
    if snapshot.population == 0 {
        let mut offsets = reserved_vec(1)?;
        offsets.push(0);
        let mut result = OwnedTopology {
            config_digest: config.digest(),
            config,
            population: 0,
            root: None,
            medoid_ordinal: None,
            root_vector: Vec::new(),
            offsets,
            neighbors: Vec::new(),
            source_ordinals: Vec::new(),
            quantized: None,
            snapshot_digest: snapshot.digest,
            topology_digest: [0; 32],
            admission,
            stats: BuildStats::default(),
        };
        result.topology_digest = result.calculate_topology_digest();
        result.stats.retained_bytes = result.retained_bytes()?;
        result.stats.total_time = started.elapsed();
        #[cfg(feature = "memtrace")]
        {
            result.stats.memory_trace = Some(memtrace::snapshot());
        }
        result.validate()?;
        return Ok(result);
    }
    let thread = std::thread::Builder::new()
        .name("vectorlite-diskann-build".into())
        .stack_size(COORDINATOR_STACK_BYTES)
        .spawn(move || {
            let runtime = tokio::runtime::Builder::new_current_thread()
                .build()
                .map_err(|e| {
                    BuildError::Coordinator(format!("DiskANN private runtime creation failed: {e}"))
                })?;
            let mut result = runtime.block_on(compute(
                snapshot,
                config,
                native_config,
                admission,
                cancellation,
                strategy,
            ));
            let live = runtime.metrics().num_alive_tasks();
            // Scalar insert/prune (unmodified 0.60.0) spawn no tasks. Never accept
            // escaped tasks if that pinned contract changes or a test violates it.
            drop(runtime);
            if live != 0 {
                return Err(BuildError::Teardown);
            }
            if let Ok(topology) = &mut result {
                topology.stats.native_alive_tasks_at_teardown = live;
            }
            result
        })
        .map_err(|e| {
            BuildError::Coordinator(format!("DiskANN coordinator creation failed: {e}"))
        })?;
    let mut result = thread.join().map_err(|_| BuildError::NativePanic)??;
    result.stats.coordinator_joined = true;
    result.stats.total_time = started.elapsed();
    #[cfg(feature = "memtrace")]
    {
        result.stats.memory_trace = Some(memtrace::snapshot());
    }
    Ok(result)
}
async fn compute<S>(
    snapshot: CheckedSnapshot,
    config: BuildConfig,
    native_config: diskann::graph::Config,
    admission: MemoryAdmission,
    cancellation: Cancellation,
    strategy: S,
) -> BuildResult<OwnedTopology>
where
    S: for<'a> InsertStrategy<'a, NativeProvider, &'a [f32]> + PruneStrategy<NativeProvider>,
{
    let population_usize = snapshot.population;
    let snapshot_digest = snapshot.digest;
    let (population, end) = checked_population(population_usize)?;
    cancellation.check()?;
    // Provider construction happens before the medoid scan but belongs to the medoid
    // phase: the frontend starts the trace in the materialize phase, and the provider
    // is not part of SQL materialization.
    memtrace::enter(memtrace::PHASE_MEDOID);
    let mut provider = OwnedProvider::new(
        snapshot.values,
        population_usize,
        config.dimension,
        config.metric.native(),
        native_config.max_degree_u32().get(),
    )?;
    if provider.capacity() != population_usize
        || provider.total_points() != end as usize
        || provider.num_start_points() != 1
        || provider
            .starting_points()
            .map_err(|e| native_error("root", e))?
            != [population]
    {
        return Err(BuildError::InvalidTopology(
            "native DiskANN population/frozen endpoints mismatch".into(),
        ));
    }
    let context = DefaultContext;
    let medoid_start = Instant::now();
    cancellation.check()?;
    let (medoid, medoid_id, medoid_stats) = find_medoid_sampled(
        provider.snapshot(),
        population as usize,
        config.dimension,
        config.seed,
        &cancellation,
    )?;
    cancellation.check()?;
    if medoid_id >= population as usize || medoid.len() != config.dimension {
        return Err(BuildError::InvalidTopology(
            "native DiskANN medoid cardinality/dimension mismatch".into(),
        ));
    }
    if !same_bits(
        &medoid,
        provider
            .row(medoid_id as u32)
            .map_err(|e| native_error("medoid", e))?,
    ) {
        return Err(BuildError::InvalidTopology(
            "native DiskANN medoid is not the declared snapshot vector".into(),
        ));
    }
    provider.align_rows()?;
    provider.set_start_point(&medoid)?;
    let index = DiskANNIndex::new(native_config, provider, NonZeroUsize::new(1));
    let mut stats = BuildStats {
        native_workers: 1,
        native_coordinator_threads: 1,
        medoid_time: medoid_start.elapsed(),
        medoid_read_bytes: medoid_stats.read_bytes,
        medoid_full_scan_vectors: medoid_stats.full_scan_vectors,
        medoid_readers_closed: medoid_stats.readers_closed,
        snapshot_base_alignment: index.provider().snapshot_base_alignment(),
        ..BuildStats::default()
    };
    drop(medoid);

    let insert_start = Instant::now();
    memtrace::enter(memtrace::PHASE_INSERT);
    for id in 0..population {
        cancellation.check()?;
        let vector = index
            .provider()
            .row(id)
            .map_err(|e| native_error("scalar-insert", e))?;
        index
            .insert(&strategy, &context, &id, vector)
            .await
            .map_err(|e| native_error("scalar-insert", e))?;
        stats.inserted_vectors = stats.inserted_vectors.checked_add(1).ok_or_else(overflow)?;
    }
    stats.insert_time = insert_start.elapsed();
    if stats.inserted_vectors != population {
        return Err(BuildError::InvalidTopology(
            "native DiskANN inserted population mismatch".into(),
        ));
    }
    cancellation.check()?;
    let prune_start = Instant::now();
    memtrace::enter(memtrace::PHASE_PRUNE);
    index
        .prune_range(&strategy, &context, 0..end)
        .await
        .map_err(|e| native_error("final-prune", e))?;
    stats.prune_time = prune_start.elapsed();
    stats.pruned_nodes = end;
    cancellation.check()?;

    let extract_start = Instant::now();
    memtrace::enter(memtrace::PHASE_EXTRACT);
    let medoid_ordinal = u32::try_from(medoid_id).map_err(|_| overflow())?;
    let emitted = {
        let provider = index.provider();
        bfs_emit_native_graph(
            population,
            medoid_ordinal,
            end,
            config.max_degree,
            &cancellation,
            |id, list| {
                provider
                    .neighbors()
                    .get_neighbors_sync(id as usize, list)
                    .map_err(|e| native_error("neighbor-extraction", e))
            },
            |_| Ok(()),
        )?
    };
    stats.min_degree = emitted.min_degree;
    stats.max_degree = emitted.max_degree;
    stats.edge_count = emitted.edge_count;
    stats.extracted_nodes = end;
    // Recover the owned snapshot from the public `data_provider` field. This is only a
    // partial move: the stock neighbour store dies with the recovered provider, while
    // the index's remaining fields, including its private pooled `SearchScratch`, live
    // until `compute` returns. The admission charges that retained hash pool in both
    // the extract and encode phases for exactly this reason.
    let recovered = index.data_provider;
    let (mut input, root_vector) = recovered.into_snapshot_and_root();
    let BfsEmission {
        source_ordinals,
        old_to_new,
        offsets,
        mut neighbors,
        ..
    } = emitted;
    memtrace::enter(memtrace::PHASE_RELABEL);
    permute_rows_in_place(&mut input, &source_ordinals, config.dimension)?;
    let quantized = {
        memtrace::enter(memtrace::PHASE_QUANTIZE);
        train_and_encode(
            &input,
            population as usize,
            config.dimension,
            config.metric,
            config.quantization,
            config.seed,
            &cancellation,
        )?
    };
    drop(input);
    remap_edges_in_place(&mut neighbors, &old_to_new, population)?;
    drop(old_to_new);
    memtrace::enter(memtrace::PHASE_HANDOFF);
    let mut result = OwnedTopology {
        config_digest: config.digest(),
        config,
        population,
        root: Some(population),
        medoid_ordinal: Some(medoid_ordinal),
        root_vector,
        offsets,
        neighbors,
        source_ordinals,
        quantized,
        snapshot_digest,
        topology_digest: [0; 32],
        admission,
        stats,
    };
    result.topology_digest = result.calculate_topology_digest();
    result.validate()?;
    result.stats.reachable_nodes = reachable(&result)?;
    result.stats.retained_bytes = result.retained_bytes()?;
    if result.stats.retained_bytes > admission.retained_upper_bytes {
        return Err(BuildError::Limit(
            "DiskANN retained allocation exceeded admitted output estimate".into(),
        ));
    }
    result.stats.extract_time = extract_start.elapsed();
    cancellation.check()?;
    Ok(result)
}
fn same_bits(a: &[f32], b: &[f32]) -> bool {
    a.len() == b.len() && a.iter().zip(b).all(|(a, b)| a.to_bits() == b.to_bits())
}

#[cfg(test)]
#[path = "diskann_build/tests.rs"]
mod tests;
