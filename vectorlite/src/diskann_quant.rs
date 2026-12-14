//! Format-6 quantized navigation codes for the SQLite-backed deferred DiskANN index.
//!
//! This module owns the normative on-disk layout and every quantizer computation:
//! the fixed 64-byte generation header, the single shared quantizer-plan resolver,
//! owned-RAM SQ8/PQ training plus page-local code-slab packing, and the query-side
//! scorers. It is pure safe Rust over owned buffers: no SQLite handle, statement,
//! value, callback context or file is touched, and no build policy is re-read here.
//!
//! Quantized codes are navigation hints only. Exact FP32 rerank of the retained
//! candidates stays authoritative, so a code slab can never fabricate a row, a
//! distance or a returned identity.
#![forbid(unsafe_code)]

use std::{fmt, mem::size_of, num::NonZeroUsize};

use diskann_quantization::{
    bits::{BitSlice, MutBitSlice, Representation, Unsigned},
    cancel::AtomicCancelation,
    distances::{self, MathematicalResult},
    product::{
        train::{LightPQTrainingParameters, TrainQuantizer},
        TransposedTable,
    },
    random::StdRngBuilder,
    scalar::{
        train::ScalarQuantizationParameters, CompensatedIP, CompensatedVectorRef, Compensation,
        MutCompensatedVectorRef, ScalarQuantizer,
    },
    views::ChunkOffsets,
    CompressInto, Parallelism,
};
use diskann_utils::views::rowmajor;
use diskann_vector::{DistanceFunction, PureDistanceFunction};

use crate::{
    diskann_build::{BuildError, BuildMetric, BuildResult, Cancellation},
    index_options::{
        QuantizationMode, SQ4_MAX_DIM_COSINE, SQ4_MAX_DIM_L2, SQ8_MAX_DIM_COSINE, SQ8_MAX_DIM_L2,
    },
};

/// Re-exported slab geometry: one row never spills to a 4 KiB overflow page.
pub(crate) use crate::index_options::{SLAB_DATA_MAX, SLAB_MAX_BYTES};

/// The fixed header row stored at slab id 0.
pub(crate) const CODE_HEADER_BYTES: usize = 64;
/// Only one header layout exists; anything else is corruption.
///
/// Version 2 is the v2-tagless layout: code slabs store raw packed codes with no
/// per-slab checksum tag, and `codes_hash64` is a reserved zero on every kind.
pub(crate) const CODE_HEADER_VERSION: u8 = 2;
/// Rows trained for PQ are deterministically subsampled down to this many.
pub(crate) const PQ_TRAIN_SAMPLE_LIMIT: usize = 4_096;
/// Lloyd iterations per PQ chunk, exactly as pinned by the delivery plan.
pub(crate) const PQ_LLOYDS_REPS: usize = 10;
/// One code byte can address at most this many PQ centers.
pub(crate) const PQ_MAX_CENTERS: usize = 256;
/// One contiguous compressor matrix holds at most this many rows.
const PQ_BATCH_ROWS: usize = 256;
/// Temporary SQL allowance charged by the query-side setup peak estimate.
pub(crate) const QUANT_SETUP_STMT_OVERHEAD: usize = 16 * 1024;

#[cfg(test)]
thread_local! {
    /// Last PQ compressor batch allocation length observed on this test thread.
    static LAST_PQ_BATCH_BYTES: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

#[cfg(test)]
fn last_pq_batch_bytes() -> usize {
    LAST_PQ_BATCH_BYTES.with(std::cell::Cell::get)
}

const CODE_MAGIC: [u8; 4] = *b"VLQ6";
const HDR_DOMAIN: &[u8; 8] = b"VLQ6HDR0";
const PARAM_DOMAIN: &[u8; 8] = b"VLQ6PARM";

const SEED: u64 = 0x9E37_79B9_7F4A_7C15;
const PRIME: u64 = 0xBF58_476D_1CE4_E5B9;
const MIX2: u64 = 0x94D0_49BB_1331_11EB;

fn splitmix64(mut x: u64) -> u64 {
    x = (x ^ (x >> 30)).wrapping_mul(PRIME);
    x = (x ^ (x >> 27)).wrapping_mul(MIX2);
    x ^ (x >> 31)
}

/// The normative 64-bit domain-separated wire checksum for Format-6 code payloads.
///
/// This is a fast tamper detector for query-time slab reads, not a signature: full
/// SHA-256 integrity of the same bytes is enforced at build/import/validation time by
/// the owned topology digest. The sub-id is the slab index for code slabs so a valid
/// slab can never be replayed into another slab position, and every domain tag keeps
/// parameters, tags, code bytes and headers mutually incomparable.
pub(crate) fn vlq6_hash64(domain: &[u8; 8], sub_id: u32, data: &[u8]) -> u64 {
    let mut h = splitmix64(SEED ^ u64::from_le_bytes(*domain));
    h = splitmix64(h ^ ((u64::from(sub_id) << 32) ^ (data.len() as u64)));
    let (chunks, remainder) = data.as_chunks::<8>();
    for chunk in chunks {
        let w = u64::from_le_bytes(*chunk);
        h = (h ^ w).wrapping_mul(PRIME).rotate_left(27);
    }
    if !remainder.is_empty() {
        let mut tail = [0u8; 8];
        tail[..remainder.len()].copy_from_slice(remainder);
        h = (h ^ u64::from_le_bytes(tail))
            .wrapping_mul(PRIME)
            .rotate_left(27);
    }
    splitmix64(h ^ (data.len() as u64))
}

/// The generation's single 64-bit parameter checksum (`params_hash64`).
pub(crate) fn param_hash64(param_bytes: &[u8]) -> u64 {
    vlq6_hash64(PARAM_DOMAIN, 0, param_bytes)
}

/// A stored-code inconsistency. Every instance is a fail-closed SQLITE_CORRUPT at the
/// SQL boundary; the payload is the exact diagnostic text.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct QuantCorrupt(String);

impl QuantCorrupt {
    pub(crate) fn new(message: impl Into<String>) -> Self {
        Self(message.into())
    }
    pub(crate) fn message(&self) -> &str {
        &self.0
    }
}

impl fmt::Display for QuantCorrupt {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(&self.0)
    }
}
impl std::error::Error for QuantCorrupt {}
impl From<QuantCorrupt> for BuildError {
    fn from(value: QuantCorrupt) -> Self {
        BuildError::InvalidTopology(value.0)
    }
}
impl From<BuildError> for QuantCorrupt {
    fn from(value: BuildError) -> Self {
        QuantCorrupt(value.to_string())
    }
}

type QuantResult<T> = Result<T, QuantCorrupt>;

fn corrupt<T>(message: impl Into<String>) -> QuantResult<T> {
    Err(QuantCorrupt::new(message))
}

fn limit(message: impl Into<String>) -> BuildError {
    BuildError::Limit(message.into())
}

fn quant_mul(a: usize, b: usize) -> BuildResult<usize> {
    a.checked_mul(b)
        .filter(|&n| n <= isize::MAX as usize)
        .ok_or_else(|| limit("DiskANN quantization size arithmetic overflow"))
}
fn quant_add(a: usize, b: usize) -> BuildResult<usize> {
    a.checked_add(b)
        .ok_or_else(|| limit("DiskANN quantization size arithmetic overflow"))
}
fn checked<T>(result: BuildResult<T>) -> Result<T, String> {
    result.map_err(|error| error.to_string())
}

fn quant_reserve<T>(capacity: usize) -> BuildResult<Vec<T>> {
    quant_mul(capacity, size_of::<T>())?;
    let mut result = Vec::new();
    result
        .try_reserve_exact(capacity)
        .map_err(|_| BuildError::Allocation)?;
    Ok(result)
}

/// How one generation's navigation codes are actually stored.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum EffectiveQuantizer {
    /// No codes at all, or the 1-row overflow fallback header.
    None,
    /// One 8-bit code per dimension plus a cosine compensation coefficient.
    Sq8,
    /// One 8-bit product-quantization chunk index per chunk.
    Pq,
    /// One 4-bit code per dimension plus a cosine compensation coefficient.
    Sq4,
}

impl EffectiveQuantizer {
    pub(crate) const fn tag(self) -> u8 {
        match self {
            Self::None => 0,
            Self::Sq8 => 1,
            Self::Pq => 2,
            Self::Sq4 => 3,
        }
    }
    pub(crate) const fn from_tag(tag: u8) -> Option<Self> {
        match tag {
            0 => Some(Self::None),
            1 => Some(Self::Sq8),
            2 => Some(Self::Pq),
            3 => Some(Self::Sq4),
            _ => None,
        }
    }
    pub(crate) const fn is_quantized(self) -> bool {
        !matches!(self, Self::None)
    }
    /// The scalar code stride this kind stores for one dimension count.
    const fn scalar_stride(self, dim: usize, cosine: bool) -> usize {
        match self {
            Self::Sq8 => dim + if cosine { 4 } else { 0 },
            Self::Sq4 => dim.div_ceil(2) + if cosine { 4 } else { 0 },
            _ => 0,
        }
    }
}

/// The fixed 64-byte row at slab id 0 (all fields little-endian).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct CodeHeader {
    pub effective_kind: EffectiveQuantizer,
    pub metric: BuildMetric,
    pub dim: u32,
    pub population: u32,
    pub code_stride: u32,
    pub vectors_per_slab: u32,
    pub param_chunks: u32,
    pub code_slabs: u32,
    pub pq_chunks_m: u16,
    pub pq_centers_k: u16,
    pub param_total_bytes: u32,
    pub params_hash64: u64,
    pub codes_hash64: u64,
}

fn read_u32(bytes: &[u8], at: usize) -> u32 {
    u32::from_le_bytes(bytes[at..at + 4].try_into().expect("four bytes"))
}
fn read_u16(bytes: &[u8], at: usize) -> u16 {
    u16::from_le_bytes(bytes[at..at + 2].try_into().expect("two bytes"))
}
fn read_u64(bytes: &[u8], at: usize) -> u64 {
    u64::from_le_bytes(bytes[at..at + 8].try_into().expect("eight bytes"))
}

impl CodeHeader {
    /// Serializes the header and stamps header_hash64 over the first 56 bytes.
    pub(crate) fn encode(&self) -> [u8; CODE_HEADER_BYTES] {
        let mut out = [0u8; CODE_HEADER_BYTES];
        out[0..4].copy_from_slice(&CODE_MAGIC);
        out[4] = CODE_HEADER_VERSION;
        out[5] = self.effective_kind.tag();
        out[6] = self.metric.tag();
        out[7] = 0;
        out[8..12].copy_from_slice(&self.dim.to_le_bytes());
        out[12..16].copy_from_slice(&self.population.to_le_bytes());
        out[16..20].copy_from_slice(&self.code_stride.to_le_bytes());
        out[20..24].copy_from_slice(&self.vectors_per_slab.to_le_bytes());
        out[24..28].copy_from_slice(&self.param_chunks.to_le_bytes());
        out[28..32].copy_from_slice(&self.code_slabs.to_le_bytes());
        out[32..34].copy_from_slice(&self.pq_chunks_m.to_le_bytes());
        out[34..36].copy_from_slice(&self.pq_centers_k.to_le_bytes());
        out[36..40].copy_from_slice(&self.param_total_bytes.to_le_bytes());
        out[40..48].copy_from_slice(&self.params_hash64.to_le_bytes());
        out[48..56].copy_from_slice(&self.codes_hash64.to_le_bytes());
        let hash = vlq6_hash64(HDR_DOMAIN, 0, &out[..56]);
        out[56..64].copy_from_slice(&hash.to_le_bytes());
        out
    }

    /// Decodes one stored header, verifying the magic, version, reserved byte, the
    /// 64-bit header checksum and every structural field invariant.
    pub(crate) fn decode(bytes: &[u8]) -> QuantResult<Self> {
        if bytes.len() != CODE_HEADER_BYTES {
            return corrupt(format!(
                "DiskANN code header is {} bytes; expected {CODE_HEADER_BYTES}",
                bytes.len()
            ));
        }
        if bytes[0..4] != CODE_MAGIC {
            return corrupt("DiskANN code header magic is not VLQ6");
        }
        if bytes[4] != CODE_HEADER_VERSION {
            return corrupt(format!(
                "DiskANN code header version {} is not {CODE_HEADER_VERSION}",
                bytes[4]
            ));
        }
        if bytes[7] != 0 {
            return corrupt("DiskANN code header reserved byte is non-zero");
        }
        let effective_kind = match EffectiveQuantizer::from_tag(bytes[5]) {
            Some(kind) => kind,
            None => return corrupt("DiskANN code header quantizer tag is unknown"),
        };
        let metric = match BuildMetric::from_tag(bytes[6]) {
            Some(metric) => metric,
            None => return corrupt("DiskANN code header metric tag is unknown"),
        };
        if read_u64(bytes, 56) != vlq6_hash64(HDR_DOMAIN, 0, &bytes[..56]) {
            return corrupt("DiskANN code header checksum mismatch");
        }
        let header = Self {
            effective_kind,
            metric,
            dim: read_u32(bytes, 8),
            population: read_u32(bytes, 12),
            code_stride: read_u32(bytes, 16),
            vectors_per_slab: read_u32(bytes, 20),
            param_chunks: read_u32(bytes, 24),
            code_slabs: read_u32(bytes, 28),
            pq_chunks_m: read_u16(bytes, 32),
            pq_centers_k: read_u16(bytes, 34),
            param_total_bytes: read_u32(bytes, 36),
            params_hash64: read_u64(bytes, 40),
            codes_hash64: read_u64(bytes, 48),
        };
        header.check().map_err(QuantCorrupt::new)?;
        Ok(header)
    }

    /// Every structural invariant a stored header must satisfy.
    fn check(&self) -> Result<(), String> {
        if self.dim == 0 {
            return Err("DiskANN code header dimension is zero".into());
        }
        if self.population == 0 {
            return Err("DiskANN code header population is zero".into());
        }
        // v2-tagless: raw code slabs carry no query-time hash at all, so the
        // aggregate code checksum is a reserved zero on every kind.
        if self.codes_hash64 != 0 {
            return Err("DiskANN code header declares a reserved code checksum".into());
        }
        let dim = self.dim as usize;
        match self.effective_kind {
            EffectiveQuantizer::None => {
                if self.code_stride != 0
                    || self.vectors_per_slab != 0
                    || self.param_chunks != 0
                    || self.code_slabs != 0
                    || self.pq_chunks_m != 0
                    || self.pq_centers_k != 0
                    || self.param_total_bytes != 0
                    || self.params_hash64 != 0
                {
                    return Err(
                        "DiskANN code header declares no quantizer but carries code state".into(),
                    );
                }
                Ok(())
            }
            EffectiveQuantizer::Sq8 | EffectiveQuantizer::Sq4 => {
                let label = if self.effective_kind == EffectiveQuantizer::Sq8 {
                    "SQ8"
                } else {
                    "SQ4"
                };
                let compensation = match self.metric {
                    BuildMetric::L2Squared => 0,
                    BuildMetric::CosineNormalized => 4,
                };
                let expected_stride = if self.effective_kind == EffectiveQuantizer::Sq8 {
                    dim + compensation
                } else {
                    dim.div_ceil(2) + compensation
                };
                if self.code_stride as usize != expected_stride {
                    return Err(format!(
                        "DiskANN {label} code stride does not match the dimension"
                    ));
                }
                if self.pq_chunks_m != 0 || self.pq_centers_k != 0 {
                    return Err(format!("DiskANN {label} code header carries PQ geometry"));
                }
                let expected = checked(quant_add(8, checked(quant_mul(4, dim))?))?;
                if self.param_total_bytes as usize != expected {
                    return Err(format!("DiskANN {label} parameter length mismatch"));
                }
                self.check_common()
            }
            EffectiveQuantizer::Pq => {
                let m = self.code_stride as usize;
                if m == 0 || m > SLAB_DATA_MAX || m > dim {
                    return Err("DiskANN PQ code stride is outside the slab payload bound".into());
                }
                if usize::from(self.pq_chunks_m) != m {
                    return Err("DiskANN PQ chunk count does not match the code stride".into());
                }
                let k = usize::from(self.pq_centers_k);
                if !(1..=PQ_MAX_CENTERS).contains(&k) {
                    return Err("DiskANN PQ center count is outside 1..=256".into());
                }
                let mut expected = checked(quant_mul(4, checked(quant_add(m, 1))?))?;
                expected = checked(quant_add(
                    expected,
                    checked(quant_mul(checked(quant_mul(4, k))?, dim))?,
                ))?;
                if self.param_total_bytes as usize != expected {
                    return Err("DiskANN PQ parameter length mismatch".into());
                }
                self.check_common()
            }
        }
    }

    fn check_common(&self) -> Result<(), String> {
        let stride = self.code_stride as usize;
        if stride == 0 || stride > SLAB_DATA_MAX {
            return Err("DiskANN code stride is outside the slab payload bound".into());
        }
        let per_slab = SLAB_DATA_MAX / stride;
        if self.vectors_per_slab as usize != per_slab {
            return Err("DiskANN vectors-per-slab does not follow the code stride".into());
        }
        let params = self.param_total_bytes as usize;
        if params == 0 || self.param_chunks as usize != params.div_ceil(SLAB_MAX_BYTES) {
            return Err("DiskANN parameter chunk count mismatch".into());
        }
        if (self.population as usize).div_ceil(per_slab) != self.code_slabs as usize {
            return Err("DiskANN code slab count mismatch".into());
        }
        Ok(())
    }

    /// Total stored rows for this generation: the header plus every param chunk and
    /// every code slab.
    pub(crate) const fn code_row_count(&self) -> usize {
        1 + self.param_chunks as usize + self.code_slabs as usize
    }

    pub(crate) const fn effective_quantizer(&self) -> EffectiveQuantizer {
        self.effective_kind
    }
}

/// The one deterministic quantization decision shared by build, admission, job
/// accounting, publication and query.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct QuantizerPlan {
    pub effective: EffectiveQuantizer,
    pub metric: BuildMetric,
    pub dim: u32,
    pub population: u32,
    pub code_stride: u32,
    pub vectors_per_slab: u32,
    pub param_total_bytes: u32,
    pub param_chunks: u32,
    pub code_slabs: u32,
    pub pq_chunks_m: u16,
    pub pq_centers_k: u16,
    /// Header row plus every parameter chunk plus every code slab row.
    pub max_code_row_count: u32,
}

impl QuantizerPlan {
    const fn empty(dim: u32, population: u32, metric: BuildMetric) -> Self {
        Self {
            effective: EffectiveQuantizer::None,
            metric,
            dim,
            population,
            code_stride: 0,
            vectors_per_slab: 0,
            param_total_bytes: 0,
            param_chunks: 0,
            code_slabs: 0,
            pq_chunks_m: 0,
            pq_centers_k: 0,
            max_code_row_count: 0,
        }
    }

    pub(crate) const fn is_quantized(&self) -> bool {
        self.effective.is_quantized()
    }

    /// Retained upper bound for one built artifact of this plan.
    ///
    /// Every stored row is bounded by one slab payload plus its Vec bookkeeping, so a
    /// built artifact can never retain more than the admission charged.
    pub(crate) fn artifact_retained_upper_bytes(&self) -> BuildResult<usize> {
        if !self.is_quantized() {
            return Ok(0);
        }
        let row = quant_add(SLAB_MAX_BYTES, size_of::<Vec<u8>>())?;
        quant_add(
            size_of::<QuantizedArtifact>(),
            quant_mul(self.max_code_row_count as usize, row)?,
        )
    }

    /// Temporary owned-RAM peak for one build-side encode of this plan.
    ///
    /// T4 writes each row directly into its final slab, so the scalar paths keep
    /// only the parameter/shift scratch. PQ keeps one bounded compressor batch of
    /// `min(256, population)` rows plus its deterministic training sample, pivots,
    /// transposed pivot blocks, ADC scratch and parameters.
    pub(crate) fn encode_workspace_bytes(&self) -> BuildResult<usize> {
        if !self.is_quantized() {
            return Ok(0);
        }
        let population = self.population as usize;
        let dim = self.dim as usize;
        let mut total = self.param_total_bytes as usize;
        match self.effective {
            EffectiveQuantizer::None => Ok(0),
            EffectiveQuantizer::Sq8 | EffectiveQuantizer::Sq4 => {
                quant_add(total, quant_mul(dim, 4)?)
            }
            EffectiveQuantizer::Pq => {
                let m = self.pq_chunks_m as usize;
                let k = self.pq_centers_k as usize;
                let padded = k.div_ceil(16) * 16;
                let sample = quant_mul(population.min(PQ_TRAIN_SAMPLE_LIMIT), dim)?;
                total = quant_add(total, pq_batch_bytes(self)?)?;
                total = quant_add(total, quant_mul(sample, 4)?)?;
                total = quant_add(total, quant_mul(quant_mul(k, dim)?, 4)?)?;
                total = quant_add(total, quant_mul(quant_mul(dim, padded)?, 4)?)?;
                total = quant_add(total, quant_mul(quant_mul(m, k)?, 4)?)?;
                total = quant_add(total, quant_mul(m, PQ_BATCH_ROWS)?)?;
                quant_add(total, quant_mul(quant_add(m, 1)?, size_of::<usize>())?)
            }
        }
    }
}

/// The exact PQ compressor batch allocation for this plan: one contiguous matrix of
/// `min(PQ_BATCH_ROWS, population)` rows, `m` code bytes each.
fn pq_batch_bytes(plan: &QuantizerPlan) -> BuildResult<usize> {
    quant_mul(
        PQ_BATCH_ROWS.min(plan.population as usize),
        plan.pq_chunks_m as usize,
    )
}

/// The single shared quantizer-plan resolver (D5).
///
/// It is pure: the same four arguments always produce the identical plan, so build,
/// admission, import accounting, publication and query can never disagree.
pub(crate) fn resolve_quantizer_plan(
    mode: QuantizationMode,
    dim: usize,
    metric: BuildMetric,
    population: u64,
) -> BuildResult<QuantizerPlan> {
    if dim == 0 || dim > u32::MAX as usize {
        return Err(BuildError::InvalidConfig(
            "invalid DiskANN quantization dimension".into(),
        ));
    }
    let population = u32::try_from(population)
        .map_err(|_| limit("DiskANN quantization population does not fit u32"))?;
    let dim32 = dim as u32;
    if mode == QuantizationMode::None || population == 0 {
        return Ok(QuantizerPlan::empty(dim32, population, metric));
    }
    let cosine = metric == BuildMetric::CosineNormalized;
    let sq8_stride = EffectiveQuantizer::Sq8.scalar_stride(dim, cosine);
    let sq8_fits = sq8_stride <= SLAB_DATA_MAX;
    let sq4_stride = EffectiveQuantizer::Sq4.scalar_stride(dim, cosine);
    let sq4_fits = sq4_stride <= SLAB_DATA_MAX;
    // The one normative mode decision (D5). Auto keeps SQ8 for narrow
    // dimensions, moves to SQ4 as soon as one slab still holds a whole vector,
    // and only falls back to PQ above the SQ4 ceiling.
    let (effective, stride, m, k) = match mode {
        QuantizationMode::Sq8 => {
            if !sq8_fits {
                return Err(BuildError::InvalidConfig(format!(
                    "DiskANN quantization=sq8 supports at most {} dimensions on this metric; this build requests {dim}",
                    if cosine {
                        SQ8_MAX_DIM_COSINE
                    } else {
                        SQ8_MAX_DIM_L2
                    }
                )));
            }
            (EffectiveQuantizer::Sq8, sq8_stride, 0, 0)
        }
        QuantizationMode::Sq4 => {
            if !sq4_fits {
                return Err(BuildError::InvalidConfig(format!(
                    "DiskANN quantization=sq4 supports at most {} dimensions on this metric; this build requests {dim}",
                    if cosine {
                        SQ4_MAX_DIM_COSINE
                    } else {
                        SQ4_MAX_DIM_L2
                    }
                )));
            }
            (EffectiveQuantizer::Sq4, sq4_stride, 0, 0)
        }
        QuantizationMode::Auto if dim <= 256 => (EffectiveQuantizer::Sq8, sq8_stride, 0, 0),
        QuantizationMode::Auto if sq4_fits => (EffectiveQuantizer::Sq4, sq4_stride, 0, 0),
        QuantizationMode::Auto | QuantizationMode::Pq => {
            let m = dim.div_ceil(4).min(SLAB_DATA_MAX).min(dim);
            if population >= PQ_MAX_CENTERS as u32 && dim >= 4 {
                (EffectiveQuantizer::Pq, m, m, PQ_MAX_CENTERS)
            } else if sq8_fits && mode == QuantizationMode::Pq {
                (EffectiveQuantizer::Sq8, sq8_stride, 0, 0)
            } else if sq4_fits && mode == QuantizationMode::Pq {
                (EffectiveQuantizer::Sq4, sq4_stride, 0, 0)
            } else {
                // Small population and/or a dimension above every scalar slab:
                // one center per population row, clamped to the u8 code space.
                let k = (population as usize).clamp(1, PQ_MAX_CENTERS);
                (EffectiveQuantizer::Pq, m, m, k)
            }
        }
        QuantizationMode::None => (EffectiveQuantizer::None, 0, 0, 0),
    };
    let param_total_bytes = match effective {
        EffectiveQuantizer::Sq8 | EffectiveQuantizer::Sq4 => quant_add(8, quant_mul(4, dim)?)?,
        EffectiveQuantizer::Pq => quant_add(
            quant_mul(4, quant_add(m, 1)?)?,
            quant_mul(quant_mul(4, k)?, dim)?,
        )?,
        EffectiveQuantizer::None => 0,
    };
    let vectors_per_slab = SLAB_DATA_MAX / stride;
    let param_chunks = param_total_bytes.div_ceil(SLAB_MAX_BYTES);
    let code_slabs = (population as usize).div_ceil(vectors_per_slab);
    let max_code_row_count = quant_add(1, quant_add(param_chunks, code_slabs)?)?;
    let narrow = |value: usize, what: &'static str| {
        u32::try_from(value)
            .map_err(|_| limit(format!("DiskANN quantization {what} does not fit u32")))
    };
    let plan = QuantizerPlan {
        effective,
        metric,
        dim: dim32,
        population,
        code_stride: narrow(stride, "code stride")?,
        vectors_per_slab: narrow(vectors_per_slab, "vectors per slab")?,
        param_total_bytes: narrow(param_total_bytes, "parameter bytes")?,
        param_chunks: narrow(param_chunks, "parameter chunks")?,
        code_slabs: narrow(code_slabs, "code slabs")?,
        pq_chunks_m: u16::try_from(m)
            .map_err(|_| BuildError::InvalidConfig("DiskANN PQ chunk count overflow".into()))?,
        pq_centers_k: u16::try_from(k)
            .map_err(|_| BuildError::InvalidConfig("DiskANN PQ center count overflow".into()))?,
        max_code_row_count: u32::try_from(max_code_row_count)
            .map_err(|_| limit("DiskANN quantization row count does not fit u32"))?,
    };
    // A plan that cannot satisfy its own header invariants is a programming error and
    // must never reach a generation.
    plan.header(0, 0).check().map_err(|message| {
        BuildError::InvalidConfig(format!("DiskANN quantizer plan rejected: {message}"))
    })?;
    Ok(plan)
}

impl QuantizerPlan {
    /// The exact header this plan stores once its hashes are known.
    pub(crate) fn header(&self, params_hash64: u64, codes_hash64: u64) -> CodeHeader {
        CodeHeader {
            effective_kind: self.effective,
            metric: self.metric,
            dim: self.dim,
            population: self.population,
            code_stride: self.code_stride,
            vectors_per_slab: self.vectors_per_slab,
            param_chunks: self.param_chunks,
            code_slabs: self.code_slabs,
            pq_chunks_m: self.pq_chunks_m,
            pq_centers_k: self.pq_centers_k,
            param_total_bytes: self.param_total_bytes,
            params_hash64,
            codes_hash64,
        }
    }
}

/// One built, immutable generation of navigation codes.
///
/// Rows are stored exactly as they are imported: row 0 is the 64-byte header, rows
/// 1..=param_chunks are consecutive parameter chunks of at most one slab payload,
/// and every later row is one raw tagless code slab of exactly
/// slab_vec_count * code_stride packed code bytes.
#[derive(Debug)]
pub(crate) struct QuantizedArtifact {
    header: CodeHeader,
    rows: Vec<Vec<u8>>,
}

impl QuantizedArtifact {
    fn new(header: CodeHeader, rows: Vec<Vec<u8>>) -> Self {
        Self { header, rows }
    }

    /// The one-row overflow fallback: no parameters and no code slabs, so a valid but
    /// unencodable snapshot is distinguishable from a deleted or tampered header.
    pub(crate) fn overflow_fallback(dim: u32, population: u32, metric: BuildMetric) -> Self {
        let header = CodeHeader {
            effective_kind: EffectiveQuantizer::None,
            metric,
            dim,
            population,
            code_stride: 0,
            vectors_per_slab: 0,
            param_chunks: 0,
            code_slabs: 0,
            pq_chunks_m: 0,
            pq_centers_k: 0,
            param_total_bytes: 0,
            params_hash64: 0,
            // v2-tagless: the reserved aggregate code checksum stays zero.
            codes_hash64: 0,
        };
        Self::new(header, vec![header.encode().to_vec()])
    }

    pub(crate) fn header(&self) -> &CodeHeader {
        &self.header
    }

    pub(crate) fn code_row_count(&self) -> usize {
        self.rows.len()
    }

    /// One stored row by slab id, in the exact wire layout that is imported.
    pub(crate) fn code_row(&self, slab_id: u32) -> Option<&[u8]> {
        self.rows.get(slab_id as usize).map(|row| row.as_slice())
    }

    /// Concatenated serialized quantizer parameters, exactly as the param slabs hold
    /// them. Only the query-side setup needs this, and it is dropped immediately.
    pub(crate) fn param_bytes(&self) -> BuildResult<Vec<u8>> {
        let first = 1;
        let last = 1 + self.header.param_chunks as usize;
        let rows = self.rows.get(first..last).unwrap_or(&[]);
        concat_rows(rows)
    }

    /// Number of parameter chunk rows.
    pub(crate) fn param_rows(&self) -> &[Vec<u8>] {
        let last = 1 + self.header.param_chunks as usize;
        self.rows.get(1..last).unwrap_or(&[])
    }

    /// The code slab rows only (no header, no parameters).
    pub(crate) fn code_slabs(&self) -> &[Vec<u8>] {
        let first = 1 + self.header.param_chunks as usize;
        self.rows.get(first..).unwrap_or(&[])
    }

    /// Actual retained bytes of this artifact, always at or below the admitted bound.
    pub(crate) fn retained_bytes(&self) -> BuildResult<usize> {
        let mut total = size_of::<Self>();
        total = quant_add(
            total,
            quant_mul(self.rows.capacity(), size_of::<Vec<u8>>())?,
        )?;
        for row in &self.rows {
            total = quant_add(total, row.capacity())?;
        }
        Ok(total)
    }

    /// Full structural validation: header invariants, exact raw row lengths, and
    /// the parameter checksum. Code bytes themselves are authenticated by the
    /// SHA-256 topology digest at build/import/validate time.
    pub(crate) fn validate(&self) -> BuildResult<()> {
        self.header.check().map_err(BuildError::InvalidTopology)?;
        if self.rows.len() != self.header.code_row_count() {
            return Err(BuildError::InvalidTopology(
                "DiskANN code artifact row count mismatch".into(),
            ));
        }
        if self.rows.first().map(Vec::as_slice) != Some(self.header.encode().as_slice()) {
            return Err(BuildError::InvalidTopology(
                "DiskANN code artifact header row mismatch".into(),
            ));
        }
        if self.header.effective_kind == EffectiveQuantizer::None {
            // The explicit 1-row overflow fallback carries no parameters and no codes;
            // check() already forced every aggregate field to its all-zero value.
            if self.rows.len() != 1 {
                return Err(BuildError::InvalidTopology(
                    "DiskANN overflow fallback artifact carries extra rows".into(),
                ));
            }
            return Ok(());
        }
        let params = self.param_bytes()?;
        if params.len() != self.header.param_total_bytes as usize
            || vlq6_hash64(PARAM_DOMAIN, 0, &params) != self.header.params_hash64
        {
            return Err(BuildError::InvalidTopology(
                "DiskANN code artifact parameter checksum mismatch".into(),
            ));
        }
        let stride = self.header.code_stride as usize;
        let per_slab = self.header.vectors_per_slab as usize;
        let population = self.header.population as usize;
        for (index, slab) in self.code_slabs().iter().enumerate() {
            let first = index * per_slab;
            let count = population.saturating_sub(first).min(per_slab);
            // v2-tagless: the exact raw length is the only per-slab structural
            // invariant; every byte is authenticated by the SHA-256 topology
            // digest and by the staged byte-for-byte validation walk.
            let expected = quant_mul(count, stride)?;
            if slab.len() != expected {
                return Err(BuildError::InvalidTopology(
                    "DiskANN code slab length mismatch".into(),
                ));
            }
        }
        Ok(())
    }
}

fn concat_rows(rows: &[Vec<u8>]) -> BuildResult<Vec<u8>> {
    let mut total = 0usize;
    for row in rows {
        total = quant_add(total, row.len())?;
    }
    let mut output = quant_reserve::<u8>(total)?;
    for row in rows {
        output.extend_from_slice(row);
    }
    Ok(output)
}

/// Allocate one empty raw tagless row per code slab, in final wire order.
///
/// SQ8/SQ4 and the bounded PQ batch writer fill these rows directly, so no
/// population-sized flat code buffer is allocated during a build.
fn allocate_code_slabs(
    plan: &QuantizerPlan,
    stride: usize,
    rows: &mut Vec<Vec<u8>>,
) -> BuildResult<()> {
    let population = plan.population as usize;
    let vectors_per_slab = plan.vectors_per_slab as usize;
    if vectors_per_slab == 0 || stride == 0 {
        return Err(BuildError::InvalidInput(
            "DiskANN code-slab geometry is empty".into(),
        ));
    }
    let slab_count = population.div_ceil(vectors_per_slab);
    for slab_index in 0..slab_count {
        let first = slab_index * vectors_per_slab;
        let count = (population - first).min(vectors_per_slab);
        let len = quant_mul(count, stride)?;
        let mut row = quant_reserve::<u8>(len)?;
        row.resize(len, 0);
        rows.push(row);
    }
    Ok(())
}

/// Split serialized parameters into consecutive slab-sized rows.
fn split_param_rows(params: &[u8]) -> BuildResult<Vec<Vec<u8>>> {
    let chunks = params.len().div_ceil(SLAB_MAX_BYTES);
    let mut rows = quant_reserve::<Vec<u8>>(chunks)?;
    for index in 0..chunks {
        let start = index * SLAB_MAX_BYTES;
        let end = (start + SLAB_MAX_BYTES).min(params.len());
        let mut row = quant_reserve::<u8>(end - start)?;
        row.extend_from_slice(&params[start..end]);
        rows.push(row);
    }
    Ok(rows)
}

/// Deterministically choose the PQ training ordinals: every row when the population
/// already fits the limit, otherwise a seeded, order-independent sample of exactly
/// the limit. The result is sorted, so it never depends on hash-map iteration.
fn training_sample(population: usize, sample_limit: usize, seed: u64) -> BuildResult<Vec<u32>> {
    let count = population.min(sample_limit);
    let mut chosen = quant_reserve::<u32>(count)?;
    if count == population {
        for ordinal in 0..population {
            chosen.push(
                u32::try_from(ordinal)
                    .map_err(|_| limit("DiskANN training ordinal does not fit u32"))?,
            );
        }
        return Ok(chosen);
    }
    let mut seen = std::collections::HashSet::new();
    seen.try_reserve(count)
        .map_err(|_| BuildError::Allocation)?;
    let bound = population as u64;
    let mut state = splitmix64(seed ^ SEED);
    while chosen.len() < count {
        state = state.wrapping_add(SEED);
        let ordinal = (splitmix64(state) % bound) as usize;
        if seen.insert(ordinal) {
            chosen.push(
                u32::try_from(ordinal)
                    .map_err(|_| limit("DiskANN training ordinal does not fit u32"))?,
            );
        }
    }
    chosen.sort_unstable();
    Ok(chosen)
}

/// Train and encode one generation's navigation codes in owned RAM.
///
/// Returns None when the policy writes no codes at all and Some otherwise. Every
/// numeric fallback (zero measurable variance, an extreme-norm envelope, a
/// non-canceled PQ training failure, a non-finite pivot or compression overflow)
/// yields the explicit 1-row effective_kind = 0 artifact instead of failing a valid
/// snapshot or emitting a NaN distance. Cancellation is always terminal.
pub(crate) fn train_and_encode(
    vectors: &[f32],
    population: usize,
    dim: usize,
    metric: BuildMetric,
    mode: QuantizationMode,
    seed: u64,
    cancellation: &Cancellation,
) -> BuildResult<Option<QuantizedArtifact>> {
    let plan = resolve_quantizer_plan(mode, dim, metric, population as u64)?;
    if !plan.is_quantized() {
        return Ok(None);
    }
    let length = quant_mul(population, dim)?;
    if vectors.len() != length || population != plan.population as usize {
        return Err(BuildError::InvalidInput(
            "DiskANN quantization input length does not match its population/dimension".into(),
        ));
    }
    cancellation.check()?;
    let encoded = match plan.effective {
        EffectiveQuantizer::Sq8 => encode_sq8(&plan, vectors, cancellation)?,
        EffectiveQuantizer::Sq4 => encode_sq4(&plan, vectors, cancellation)?,
        EffectiveQuantizer::Pq => encode_pq(&plan, vectors, seed, cancellation)?,
        EffectiveQuantizer::None => None,
    };
    let artifact = match encoded {
        Some(artifact) => artifact,
        None => QuantizedArtifact::overflow_fallback(plan.dim, plan.population, metric),
    };
    artifact.validate()?;
    if artifact.retained_bytes()? > plan.artifact_retained_upper_bytes()? {
        return Err(limit(
            "DiskANN quantized artifact exceeded its admitted retained estimate",
        ));
    }
    Ok(Some(artifact))
}

/// The exact per-bit-width reciprocal bound of one unsigned scalar encoding.
const fn scalar_bit_max(nbits: u8) -> f32 {
    if nbits == 8 {
        255.0
    } else {
        15.0
    }
}

/// The scalar numeric envelope (D6), unified across bit widths.
///
/// Anything outside it would produce a NaN or infinite quantized distance, so the
/// caller transparently falls back to exact FP32. The reciprocal bound is the one
/// exact per-bit-width policy: `255.0 / scale` for SQ8 and `15.0 / scale` for SQ4.
fn scalar_envelope(quantizer: &ScalarQuantizer, dim: usize, nbits: u8) -> bool {
    let bit_max = scalar_bit_max(nbits);
    let scale = quantizer.scale();
    let shift_square_norm = quantizer.shift_square_norm();
    if !scale.is_finite()
        || scale < 0.0
        || !(bit_max / scale).is_finite()
        || !shift_square_norm.is_finite()
        || quantizer.shift().iter().any(|value| !value.is_finite())
        || !(scale * scale).is_finite()
        || quantizer.shift().len() != dim
    {
        return false;
    }
    (scale as f64).powi(2) * (dim as f64) <= (f32::MAX as f64) * 0.25
}

fn scalar_parameters(quantizer: &ScalarQuantizer) -> BuildResult<Vec<u8>> {
    let dim = quantizer.dim();
    let mut params = quant_reserve::<u8>(quant_add(8, quant_mul(4, dim)?)?)?;
    params.extend_from_slice(&quantizer.scale().to_le_bytes());
    params.extend_from_slice(&quantizer.shift_square_norm().to_le_bytes());
    for value in quantizer.shift() {
        params.extend_from_slice(&value.to_le_bytes());
    }
    Ok(params)
}

fn encode_sq8(
    plan: &QuantizerPlan,
    vectors: &[f32],
    cancellation: &Cancellation,
) -> BuildResult<Option<QuantizedArtifact>> {
    encode_scalar::<8>(plan, vectors, cancellation)
}

fn encode_sq4(
    plan: &QuantizerPlan,
    vectors: &[f32],
    cancellation: &Cancellation,
) -> BuildResult<Option<QuantizedArtifact>> {
    encode_scalar::<4>(plan, vectors, cancellation)
}

/// One unsigned scalar encode for either bit width.
///
/// SQ8 (`NBITS = 8`) and SQ4 (`NBITS = 4`) share every policy: the 2-sigma
/// trainer, the zero-variance guard, the numeric envelope, the raw tagless slab
/// packing, and `param_chunks` (scale f32, shift_square_norm f32, shift[dim] f32).
fn encode_scalar<const NBITS: usize>(
    plan: &QuantizerPlan,
    vectors: &[f32],
    cancellation: &Cancellation,
) -> BuildResult<Option<QuantizedArtifact>>
where
    Unsigned: Representation<NBITS>,
    ScalarQuantizer: for<'a, 'b> CompressInto<&'a [f32], MutBitSlice<'b, NBITS, Unsigned>>
        + for<'a, 'b> CompressInto<&'a [f32], MutCompensatedVectorRef<'b, NBITS>>,
{
    let population = plan.population as usize;
    let dim = plan.dim as usize;
    let stride = plan.code_stride as usize;
    let metric = plan.metric;
    let nbits = u8::try_from(NBITS).unwrap_or(8);
    let code_bytes = if NBITS == 8 { dim } else { dim.div_ceil(2) };
    let compensation_bytes = match metric {
        BuildMetric::L2Squared => 0,
        BuildMetric::CosineNormalized => 4,
    };
    if code_bytes + compensation_bytes != stride {
        return Err(BuildError::InvalidInput(
            "DiskANN scalar code stride does not match the bit width".into(),
        ));
    }
    let view = rowmajor::Ref::try_from_data(vectors, population, dim)
        .map_err(|_| BuildError::InvalidInput("invalid DiskANN SQ training view".into()))?;
    let trained = ScalarQuantizationParameters::default().train(view);
    // All-identical input has zero measurable variance: every value encodes to code 0
    // and exact FP32 rerank resolves the ties, so scale 1.0 is the honest substitute.
    let quantizer = if trained.scale() == 0.0 {
        ScalarQuantizer::new(1.0, trained.shift().to_vec(), None)
    } else {
        trained
    };
    if !scalar_envelope(&quantizer, dim, nbits) {
        return Ok(None);
    }
    let params = scalar_parameters(&quantizer)?;
    if params.len() != plan.param_total_bytes as usize {
        return Err(BuildError::InvalidInput(
            "DiskANN scalar parameter length does not match the plan".into(),
        ));
    }
    let params_hash64 = vlq6_hash64(PARAM_DOMAIN, 0, &params);
    // v2-tagless: the aggregate code checksum field is a reserved zero.
    let header = plan.header(params_hash64, 0);
    let mut rows = quant_reserve::<Vec<u8>>(plan.max_code_row_count as usize)?;
    let mut header_row = quant_reserve::<u8>(CODE_HEADER_BYTES)?;
    header_row.extend_from_slice(&header.encode());
    rows.push(header_row);
    rows.extend(split_param_rows(&params)?);
    let first_slab = rows.len();
    allocate_code_slabs(plan, stride, &mut rows)?;
    let vectors_per_slab = plan.vectors_per_slab as usize;
    for (index, vector) in vectors.chunks_exact(dim).enumerate() {
        if index % 256 == 0 {
            cancellation.check()?;
        }
        let slab = index / vectors_per_slab;
        let within = index % vectors_per_slab;
        let row = &mut rows[first_slab + slab][within * stride..(within + 1) * stride];
        match metric {
            BuildMetric::L2Squared => {
                let slice = match MutBitSlice::<NBITS, Unsigned>::new(&mut row[..code_bytes], dim) {
                    Ok(slice) => slice,
                    Err(_) => return Ok(None),
                };
                if quantizer.compress_into(vector, slice).is_err() {
                    return Ok(None);
                }
            }
            BuildMetric::CosineNormalized => {
                // The compensation is computed inside its own scope so the row
                // borrow ends before the coefficient is appended.
                let written = {
                    let mut compensation = Compensation(0.0);
                    let failed = {
                        let slice = match MutBitSlice::<NBITS, Unsigned>::new(
                            &mut row[..code_bytes],
                            dim,
                        ) {
                            Ok(slice) => slice,
                            Err(_) => return Ok(None),
                        };
                        let into = MutCompensatedVectorRef::<NBITS>::new(slice, &mut compensation);
                        quantizer.compress_into(vector, into).is_err()
                    };
                    if failed {
                        return Ok(None);
                    }
                    compensation.0
                };
                if !written.is_finite() {
                    return Ok(None);
                }
                row[code_bytes..code_bytes + 4].copy_from_slice(&written.to_le_bytes());
            }
        }
    }
    cancellation.check()?;
    Ok(Some(QuantizedArtifact::new(header, rows)))
}

fn encode_pq(
    plan: &QuantizerPlan,
    vectors: &[f32],
    seed: u64,
    cancellation: &Cancellation,
) -> BuildResult<Option<QuantizedArtifact>> {
    let population = plan.population as usize;
    let dim = plan.dim as usize;
    let m = plan.pq_chunks_m as usize;
    let k = plan.pq_centers_k as usize;
    let offsets = ChunkOffsets::partition(
        NonZeroUsize::new(dim)
            .ok_or_else(|| BuildError::InvalidConfig("DiskANN PQ dimension is zero".into()))?,
        NonZeroUsize::new(m)
            .ok_or_else(|| BuildError::InvalidConfig("DiskANN PQ chunk count is zero".into()))?,
    )
    .map_err(|error| BuildError::InvalidConfig(format!("DiskANN PQ offsets: {error}")))?;
    let ordinals = training_sample(population, PQ_TRAIN_SAMPLE_LIMIT, seed)?;
    let sample_len = ordinals.len();
    let mut sample = quant_reserve::<f32>(quant_mul(sample_len, dim)?)?;
    for &ordinal in &ordinals {
        let start = ordinal as usize * dim;
        sample.extend_from_slice(&vectors[start..start + dim]);
    }
    cancellation.check()?;
    let trained = {
        let training_view = rowmajor::Ref::try_from_data(&sample, sample_len, dim)
            .map_err(|_| BuildError::InvalidInput("invalid DiskANN PQ training view".into()))?;
        LightPQTrainingParameters::new(k, PQ_LLOYDS_REPS).train(
            training_view,
            offsets.as_view(),
            Parallelism::Sequential,
            &StdRngBuilder::new(seed),
            &AtomicCancelation::new(cancellation.as_atomic()),
        )
    };
    let trained = match trained {
        Ok(trained) => trained,
        Err(error) => {
            if error.was_canceled() {
                return Err(BuildError::Cancelled);
            }
            return Ok(None);
        }
    };
    drop(sample);
    cancellation.check()?;
    let pivots = trained.flatten();
    if pivots.len() != quant_mul(k, dim)? || pivots.iter().any(|value| !value.is_finite()) {
        return Ok(None);
    }
    let mut params = quant_reserve::<u8>(plan.param_total_bytes as usize)?;
    for index in 0..m {
        let start = offsets.at(index).start;
        let start =
            u32::try_from(start).map_err(|_| limit("DiskANN PQ chunk offset does not fit u32"))?;
        params.extend_from_slice(&start.to_le_bytes());
    }
    params.extend_from_slice(&plan.dim.to_le_bytes());
    for value in &pivots {
        params.extend_from_slice(&value.to_le_bytes());
    }
    if params.len() != plan.param_total_bytes as usize {
        return Ok(None);
    }
    let pivot_view = rowmajor::Ref::try_from_data(&pivots, k, dim)
        .map_err(|_| BuildError::InvalidInput("invalid DiskANN PQ pivot view".into()))?;
    let table = match TransposedTable::from_parts(pivot_view, offsets) {
        Ok(table) => table,
        Err(_) => return Ok(None),
    };
    if table.ncenters() != k || table.nchunks() != m || table.dim() != dim {
        return Ok(None);
    }
    let params_hash64 = vlq6_hash64(PARAM_DOMAIN, 0, &params);
    // v2-tagless: the aggregate code checksum field is a reserved zero.
    let header = plan.header(params_hash64, 0);
    let mut rows = quant_reserve::<Vec<u8>>(plan.max_code_row_count as usize)?;
    let mut header_row = quant_reserve::<u8>(CODE_HEADER_BYTES)?;
    header_row.extend_from_slice(&header.encode());
    rows.push(header_row);
    rows.extend(split_param_rows(&params)?);
    let first_slab = rows.len();
    allocate_code_slabs(plan, m, &mut rows)?;
    let vectors_per_slab = plan.vectors_per_slab as usize;
    // The pinned compressor writes one contiguous matrix per batch of at most 256
    // rows; keep exactly that bounded batch and scatter each row into its final slab.
    // The allocation is sized to the real population (not the 256-row ceiling), and
    // `pq_batch_bytes` is the same expression `encode_workspace_bytes` admits.
    let batch_bytes = pq_batch_bytes(plan)?;
    let mut batch = quant_reserve::<u8>(batch_bytes)?;
    batch.resize(batch_bytes, 0);
    #[cfg(test)]
    LAST_PQ_BATCH_BYTES.with(|bytes| bytes.set(batch.len()));
    let mut start = 0;
    while start < population {
        cancellation.check()?;
        let end = (start + PQ_BATCH_ROWS).min(population);
        let batch_rows = end - start;
        let from =
            match rowmajor::Ref::try_from_data(&vectors[start * dim..end * dim], batch_rows, dim) {
                Ok(from) => from,
                Err(_) => return Ok(None),
            };
        let to = match rowmajor::Mut::try_from_data(&mut batch[..batch_rows * m], batch_rows, m) {
            Ok(to) => to,
            Err(_) => return Ok(None),
        };
        if table.compress_into(from, to).is_err() {
            return Ok(None);
        }
        for row in 0..batch_rows {
            let ordinal = start + row;
            let slab = ordinal / vectors_per_slab;
            let within = ordinal % vectors_per_slab;
            rows[first_slab + slab][within * m..(within + 1) * m]
                .copy_from_slice(&batch[row * m..(row + 1) * m]);
        }
        start = end;
    }
    cancellation.check()?;
    drop(table);
    drop(pivots);
    Ok(Some(QuantizedArtifact::new(header, rows)))
}

/// Query-side SQ scorer: one encoded query, two scaling scalars and the cached
/// root distance.
///
/// Both Sq8Scorer and Sq4Scorer are thin newtypes over this core, which is what
/// lets the two bit widths share one exact policy while keeping distinct
/// constructors. from_params builds a temporary ScalarQuantizer, encodes the
/// normalized query, scores the frozen root through the same code space, and then
/// **drops the quantizer and its dim * 4 shift vector** before returning: only
/// query_codes (one code stride), query_compensation, scale_squared,
/// shift_square_norm, root_distance and dim stay live during traversal.
pub(crate) struct ScalarScorer {
    metric: BuildMetric,
    dim: usize,
    nbits: u8,
    /// dim for SQ8, dim.div_ceil(2) for SQ4.
    code_bytes: usize,
    scale_squared: f32,
    shift_square_norm: f32,
    l2_scale: f32,
    query_codes: Vec<u8>,
    query_compensation: Compensation,
    root_distance: f32,
}

/// The validated scalar geometry, scale facts and encode/score steps shared by
/// `ScalarScorer::from_params` and `ScalarScorer::from_cached`.
///
/// Both constructors run through this one type, so the reciprocal guard, the code
/// geometry and the encode/score sequence cannot drift apart.
struct ScalarLayout {
    metric: BuildMetric,
    dim: usize,
    nbits: u8,
    /// dim for SQ8, dim.div_ceil(2) for SQ4.
    code_bytes: usize,
    /// code_bytes plus the four cosine compensation bytes, when applicable.
    stride: usize,
    scale_squared: f32,
    shift_square_norm: f32,
    l2_scale: f32,
}

impl ScalarLayout {
    const fn compensated(&self) -> bool {
        matches!(self.metric, BuildMetric::CosineNormalized)
    }

    /// Encodes one FP32 vector into its packed codes, leaving the trailing cosine
    /// compensation bytes zero. `encode_compensated` stamps them for a stored code.
    fn encode_vector(
        &self,
        quantizer: &ScalarQuantizer,
        vector: &[f32],
    ) -> QuantResult<(Vec<u8>, Compensation)> {
        let mut codes = quant_reserve::<u8>(self.stride).map_err(QuantCorrupt::from)?;
        codes.resize(self.stride, 0);
        let mut compensation = Compensation(0.0);
        if self.nbits == 8 {
            compress_scalar::<8>(
                quantizer,
                vector,
                &mut codes[..self.code_bytes],
                self.dim,
                8,
                self.compensated(),
                &mut compensation,
            )?;
        } else {
            compress_scalar::<4>(
                quantizer,
                vector,
                &mut codes[..self.code_bytes],
                self.dim,
                4,
                self.compensated(),
                &mut compensation,
            )?;
        }
        Ok((codes, compensation))
    }

    /// Encodes one FP32 vector into its stored code stride. The cosine layout keeps
    /// each vector's compensation f32 right after its packed codes, so the stored
    /// code must carry its own coefficient.
    fn encode_compensated(
        &self,
        quantizer: &ScalarQuantizer,
        vector: &[f32],
    ) -> QuantResult<Vec<u8>> {
        let (mut codes, compensation) = self.encode_vector(quantizer, vector)?;
        if self.compensated() {
            codes[self.code_bytes..self.code_bytes + 4]
                .copy_from_slice(&compensation.0.to_le_bytes());
        }
        Ok(codes)
    }

    /// Builds the traversal scorer and evaluates the frozen root's code in exactly
    /// the same code space as every candidate.
    fn into_scorer(
        self,
        query_codes: Vec<u8>,
        query_compensation: Compensation,
        root_codes: &[u8],
    ) -> QuantResult<ScalarScorer> {
        let mut scorer = ScalarScorer {
            metric: self.metric,
            dim: self.dim,
            nbits: self.nbits,
            code_bytes: self.code_bytes,
            scale_squared: self.scale_squared,
            shift_square_norm: self.shift_square_norm,
            l2_scale: self.l2_scale,
            query_codes,
            query_compensation,
            root_distance: 0.0,
        };
        scorer.root_distance = scorer.score_code(root_codes)?;
        Ok(scorer)
    }
}

impl ScalarScorer {
    /// Decodes one stored scalar parameter block and quantizes the query and the
    /// frozen root once, then drops the quantizer and its dim * 4 shift vector.
    fn from_params(
        header: &CodeHeader,
        param_bytes: &[u8],
        query: &[f32],
        metric: BuildMetric,
        root_vec: &[f32],
        nbits: u8,
    ) -> QuantResult<Self> {
        let dim = scalar_header_matches(header, metric, nbits)?;
        if query.len() != dim || root_vec.len() != dim {
            return corrupt("DiskANN SQ query dimension does not match the code header");
        }
        if query.iter().any(|value| !value.is_finite()) {
            return corrupt("DiskANN SQ query contains a non-finite value");
        }
        if root_vec.iter().any(|value| !value.is_finite()) {
            return corrupt("DiskANN SQ root vector contains a non-finite value");
        }
        let (layout, quantizer) = scalar_layout(header, param_bytes, metric, nbits)?;
        let (query_codes, query_compensation) = layout.encode_vector(&quantizer, query)?;
        let root_codes = layout.encode_compensated(&quantizer, root_vec)?;
        // The quantizer (with its shift vector) and the encoded root are dropped
        // right here; only the two scalars, the query code and the root distance
        // survive.
        drop(quantizer);
        layout.into_scorer(query_codes, query_compensation, &root_codes)
    }

    /// Builds the per-query scorer from already-parsed cached parameters.
    ///
    /// Only the query is quantized: the cached quantizer reuses its shift vector in
    /// place, and the frozen root is scored from its cached code instead of being
    /// re-encoded. The shared `ScalarLayout` steps keep this bit-identical to
    /// `from_params` for the same header, parameters, root and query.
    fn from_cached(
        cached: &CachedQuantParams,
        query: &[f32],
        nbits: u8,
    ) -> QuantResult<(Self, f32)> {
        let CachedQuantParams::Sq {
            header,
            metric,
            nbits: cached_nbits,
            code_bytes,
            scale_squared,
            shift_square_norm,
            l2_scale,
            quantizer,
            root_codes,
        } = cached
        else {
            return corrupt("DiskANN SQ scorer was given non-scalar cached parameters");
        };
        if *cached_nbits != nbits {
            return corrupt("DiskANN SQ scorer was given a mismatched code header");
        }
        let dim = header.dim as usize;
        if query.len() != dim {
            return corrupt("DiskANN SQ query dimension does not match the code header");
        }
        if query.iter().any(|value| !value.is_finite()) {
            return corrupt("DiskANN SQ query contains a non-finite value");
        }
        let layout = ScalarLayout {
            metric: *metric,
            dim,
            nbits: *cached_nbits,
            code_bytes: *code_bytes,
            stride: header.code_stride as usize,
            scale_squared: *scale_squared,
            shift_square_norm: *shift_square_norm,
            l2_scale: *l2_scale,
        };
        let (query_codes, query_compensation) = layout.encode_vector(quantizer, query)?;
        let scorer = layout.into_scorer(query_codes, query_compensation, root_codes)?;
        let root_distance = scorer.root_distance;
        Ok((scorer, root_distance))
    }

    /// Approximate distance of one stored code in the same units as exact FP32.
    fn score_code(&self, code: &[u8]) -> QuantResult<f32> {
        match self.nbits {
            8 => self.score_bits::<8>(code),
            _ => self.score_bits::<4>(code),
        }
    }

    fn score_bits<const NBITS: usize>(&self, code: &[u8]) -> QuantResult<f32>
    where
        Unsigned: Representation<NBITS>,
        distances::SquaredL2: for<'a, 'b> PureDistanceFunction<
            BitSlice<'a, NBITS, Unsigned>,
            BitSlice<'b, NBITS, Unsigned>,
            MathematicalResult<u32>,
        >,
        distances::InnerProduct: for<'a, 'b> PureDistanceFunction<
            BitSlice<'a, NBITS, Unsigned>,
            BitSlice<'b, NBITS, Unsigned>,
            MathematicalResult<u32>,
        >,
    {
        let stride = self.code_bytes
            + match self.metric {
                BuildMetric::L2Squared => 0,
                BuildMetric::CosineNormalized => 4,
            };
        if code.len() != stride {
            return corrupt("DiskANN SQ code length does not match the code header");
        }
        match self.metric {
            BuildMetric::L2Squared => {
                let query_code = BitSlice::<NBITS, Unsigned>::new(
                    &self.query_codes[..self.code_bytes],
                    self.dim,
                )
                .map_err(|_| QuantCorrupt::new("DiskANN SQ query code length mismatch"))?;
                let candidate_code =
                    BitSlice::<NBITS, Unsigned>::new(&code[..self.code_bytes], self.dim)
                        .map_err(|_| QuantCorrupt::new("DiskANN SQ code length mismatch"))?;
                let squared = distances::SquaredL2::evaluate(query_code, candidate_code)
                    .map_err(|_| QuantCorrupt::new("DiskANN SQ bit distance failed"))?
                    .into_inner() as f32;
                let distance = squared * self.l2_scale;
                if !distance.is_finite() {
                    return corrupt("DiskANN SQ distance is not finite");
                }
                Ok(distance)
            }
            BuildMetric::CosineNormalized => {
                let compensation = Compensation(f32::from_le_bytes(
                    code[self.code_bytes..self.code_bytes + 4]
                        .try_into()
                        .expect("four compensation bytes"),
                ));
                if !compensation.0.is_finite() {
                    return corrupt("DiskANN SQ compensation is not finite");
                }
                let query = CompensatedVectorRef::<NBITS>::new(
                    BitSlice::<NBITS, Unsigned>::new(
                        &self.query_codes[..self.code_bytes],
                        self.dim,
                    )
                    .map_err(|_| QuantCorrupt::new("DiskANN SQ query code length mismatch"))?,
                    &self.query_compensation,
                );
                let candidate = CompensatedVectorRef::<NBITS>::new(
                    BitSlice::<NBITS, Unsigned>::new(&code[..self.code_bytes], self.dim)
                        .map_err(|_| QuantCorrupt::new("DiskANN SQ code length mismatch"))?,
                    &compensation,
                );
                let ip = CompensatedIP::new(self.scale_squared, self.shift_square_norm);
                // CRITICAL SIGN RULE (diskann-quantization/src/scalar/vectors.rs):
                // CompensatedIP::evaluate_similarity returns -dot_est, so the
                // distance is 1.0 + neg_dot.
                let neg_dot: distances::Result<f32> = ip.evaluate_similarity(query, candidate);
                let neg_dot =
                    neg_dot.map_err(|_| QuantCorrupt::new("DiskANN SQ cosine distance failed"))?;
                let distance = 1.0 + neg_dot;
                if !distance.is_finite() {
                    return corrupt("DiskANN SQ cosine distance is not finite");
                }
                Ok(distance)
            }
        }
    }

    /// The frozen root's score, in exactly the same units as every candidate.
    ///
    /// It was computed once in from_params while the quantizer was still alive,
    /// which is what lets the shift vector be dropped before traversal.
    fn score_fp32_root(&self, root_vec: &[f32]) -> QuantResult<f32> {
        if root_vec.len() != self.dim {
            return corrupt("DiskANN SQ root vector dimension mismatch");
        }
        if root_vec.iter().any(|value| !value.is_finite()) {
            return corrupt("DiskANN SQ root vector contains a non-finite value");
        }
        Ok(self.root_distance)
    }
}

/// The effective kind one scalar bit width stores.
const fn matching_quantizer(nbits: u8) -> EffectiveQuantizer {
    if nbits == 8 {
        EffectiveQuantizer::Sq8
    } else {
        EffectiveQuantizer::Sq4
    }
}

/// Query-side SQ8 scorer (effective_kind = 1, NBITS = 8).
pub(crate) struct Sq8Scorer(ScalarScorer);

/// Query-side SQ4 scorer (effective_kind = 3, NBITS = 4).
pub(crate) struct Sq4Scorer(ScalarScorer);

macro_rules! scalar_scorer_impl {
    ($name:ident, $nbits:literal) => {
        impl $name {
            pub(crate) fn from_params(
                header: &CodeHeader,
                param_bytes: &[u8],
                query: &[f32],
                metric: BuildMetric,
                root_vec: &[f32],
            ) -> QuantResult<Self> {
                ScalarScorer::from_params(header, param_bytes, query, metric, root_vec, $nbits)
                    .map(Self)
            }

            pub(crate) fn score_code(&self, code: &[u8]) -> QuantResult<f32> {
                self.0.score_code(code)
            }

            pub(crate) fn score_fp32_root(&self, root_vec: &[f32]) -> QuantResult<f32> {
                self.0.score_fp32_root(root_vec)
            }
        }
    };
}

scalar_scorer_impl!(Sq8Scorer, 8);
scalar_scorer_impl!(Sq4Scorer, 4);

/// Decodes one stored scalar parameter block: [scale | shift_square_norm | shift].
fn scalar_param_bytes(
    header: &CodeHeader,
    param_bytes: &[u8],
) -> QuantResult<(f32, f32, Vec<f32>)> {
    if !matches!(
        header.effective_kind,
        EffectiveQuantizer::Sq8 | EffectiveQuantizer::Sq4
    ) {
        return corrupt("DiskANN SQ scorer was given a non-scalar code header");
    }
    let dim = header.dim as usize;
    let expected = 8 + 4 * dim;
    if param_bytes.len() != expected {
        return corrupt(format!(
            "DiskANN SQ parameters are {} bytes; expected {expected}",
            param_bytes.len()
        ));
    }
    let scale = f32::from_le_bytes(param_bytes[0..4].try_into().expect("four parameter bytes"));
    let shift_square_norm =
        f32::from_le_bytes(param_bytes[4..8].try_into().expect("four parameter bytes"));
    let mut shift = quant_reserve::<f32>(dim).map_err(QuantCorrupt::from)?;
    for chunk in param_bytes[8..].as_chunks::<4>().0 {
        shift.push(f32::from_le_bytes(*chunk));
    }
    if !scale.is_finite()
        || !shift_square_norm.is_finite()
        || shift.iter().any(|value| !value.is_finite())
    {
        return corrupt("DiskANN SQ parameters are outside the float32 numeric envelope");
    }
    Ok((scale, shift_square_norm, shift))
}

/// The header checks shared by every SQ constructor.
fn scalar_header_matches(
    header: &CodeHeader,
    metric: BuildMetric,
    nbits: u8,
) -> QuantResult<usize> {
    if header.metric != metric {
        return corrupt("DiskANN SQ code header metric does not match the table metric");
    }
    if header.effective_kind != matching_quantizer(nbits) {
        return corrupt("DiskANN SQ scorer was given a mismatched code header");
    }
    Ok(header.dim as usize)
}

/// Decodes one stored scalar parameter block, applies the per-bit-width reciprocal
/// guard and pins the code geometry.
///
/// The quantizer is returned live so the caller can encode the query (and, on the
/// uncached path, the root) before dropping it and its `dim * 4` shift vector.
fn scalar_layout(
    header: &CodeHeader,
    param_bytes: &[u8],
    metric: BuildMetric,
    nbits: u8,
) -> QuantResult<(ScalarLayout, ScalarQuantizer)> {
    let (scale, shift_square_norm, shift) = scalar_param_bytes(header, param_bytes)?;
    // The unified per-bit-width reciprocal guard (D6): a tampered scale that
    // makes bit_max / scale or scale * scale non-finite is corruption, so the
    // stored artifact can never emit an infinite or NaN navigation score.
    let bit_max = scalar_bit_max(nbits);
    if !(bit_max / scale).is_finite()
        || !(scale * scale).is_finite()
        || !shift_square_norm.is_finite()
    {
        return corrupt("DiskANN SQ parameters are outside the float32 numeric envelope");
    }
    let dim = header.dim as usize;
    let code_bytes = if nbits == 8 { dim } else { dim.div_ceil(2) };
    let stride = header.code_stride as usize;
    let expected_stride = code_bytes
        + match metric {
            BuildMetric::L2Squared => 0,
            BuildMetric::CosineNormalized => 4,
        };
    if stride != expected_stride {
        return corrupt("DiskANN SQ code stride does not match the code header");
    }
    let layout = ScalarLayout {
        metric,
        dim,
        nbits,
        code_bytes,
        stride,
        scale_squared: scale * scale,
        shift_square_norm,
        l2_scale: (scale / bit_max) * (scale / bit_max),
    };
    Ok((layout, ScalarQuantizer::new(scale, shift, None)))
}

/// Encodes one FP32 vector into codes at the requested bit width.
///
/// nbits selects the compile-time MutBitSlice/MutCompensatedVectorRef
/// instantiation; compensated selects the cosine form.
fn compress_scalar<const NBITS: usize>(
    quantizer: &ScalarQuantizer,
    vector: &[f32],
    codes: &mut [u8],
    dim: usize,
    nbits: u8,
    compensated: bool,
    compensation: &mut Compensation,
) -> QuantResult<()>
where
    Unsigned: Representation<NBITS>,
    ScalarQuantizer: for<'a, 'b> CompressInto<&'a [f32], MutBitSlice<'b, NBITS, Unsigned>>
        + for<'a, 'b> CompressInto<&'a [f32], MutCompensatedVectorRef<'b, NBITS>>,
{
    if NBITS != usize::from(nbits) {
        return corrupt("DiskANN SQ scorer bit width does not match the code header");
    }
    if compensated {
        let written = {
            let mut written = Compensation(0.0);
            let failed = {
                let slice = MutBitSlice::<NBITS, Unsigned>::new(codes, dim)
                    .map_err(|_| QuantCorrupt::new("DiskANN SQ query code length mismatch"))?;
                let into = MutCompensatedVectorRef::<NBITS>::new(slice, &mut written);
                quantizer.compress_into(vector, into).is_err()
            };
            if failed {
                return corrupt("DiskANN SQ query compression failed");
            }
            written.0
        };
        if !written.is_finite() {
            return corrupt("DiskANN SQ query compensation is not finite");
        }
        *compensation = Compensation(written);
        return Ok(());
    }
    let slice = MutBitSlice::<NBITS, Unsigned>::new(codes, dim)
        .map_err(|_| QuantCorrupt::new("DiskANN SQ query code length mismatch"))?;
    if quantizer.compress_into(vector, slice).is_err() {
        return corrupt("DiskANN SQ query compression failed");
    }
    Ok(())
}

/// Query-side PQ ADC scorer: one LUT plus the frozen root code.
pub(crate) struct PqScorer {
    metric: BuildMetric,
    dim: usize,
    m: usize,
    k: usize,
    lut: Vec<f32>,
    root_distance: f32,
}

fn pq_param_bytes(header: &CodeHeader, param_bytes: &[u8]) -> QuantResult<(Vec<usize>, Vec<f32>)> {
    if header.effective_kind != EffectiveQuantizer::Pq {
        return corrupt("DiskANN PQ scorer was given a non-PQ code header");
    }
    let m = header.pq_chunks_m as usize;
    let k = header.pq_centers_k as usize;
    let dim = header.dim as usize;
    let expected = 4 * (m + 1) + 4 * k * dim;
    if param_bytes.len() != expected {
        return corrupt(format!(
            "DiskANN PQ parameters are {} bytes; expected {expected}",
            param_bytes.len()
        ));
    }
    let mut offsets = quant_reserve::<usize>(m + 1).map_err(QuantCorrupt::from)?;
    for chunk in param_bytes[..4 * (m + 1)].as_chunks::<4>().0 {
        offsets.push(u32::from_le_bytes(*chunk) as usize);
    }
    if offsets.first() != Some(&0) || offsets.last() != Some(&dim) {
        return corrupt("DiskANN PQ chunk offsets do not span the dimension");
    }
    for window in offsets.windows(2) {
        if window[0] >= window[1] {
            return corrupt("DiskANN PQ chunk offsets are not strictly monotonic");
        }
    }
    let mut pivots = quant_reserve::<f32>(
        k.checked_mul(dim)
            .ok_or_else(|| QuantCorrupt::new("DiskANN PQ pivot length overflow"))?,
    )
    .map_err(QuantCorrupt::from)?;
    for chunk in param_bytes[4 * (m + 1)..].as_chunks::<4>().0 {
        let value = f32::from_le_bytes(*chunk);
        if !value.is_finite() {
            return corrupt("DiskANN PQ pivot table contains a non-finite value");
        }
        pivots.push(value);
    }
    if pivots.len() != k * dim {
        return corrupt("DiskANN PQ pivot table length mismatch");
    }
    Ok((offsets, pivots))
}

/// The header checks shared by every PQ constructor.
fn pq_geometry(header: &CodeHeader, metric: BuildMetric) -> QuantResult<(usize, usize, usize)> {
    if header.effective_kind != EffectiveQuantizer::Pq {
        return corrupt("DiskANN PQ scorer was given a non-PQ code header");
    }
    if header.metric != metric {
        return corrupt("DiskANN PQ code header metric does not match the table metric");
    }
    Ok((
        header.dim as usize,
        header.pq_chunks_m as usize,
        header.pq_centers_k as usize,
    ))
}

/// The M * K ADC lookup table for one query, filled straight from the flat pivot
/// block with no query-time transpose or per-center norm pass.
fn pq_lut(
    offsets: &[usize],
    pivots: &[f32],
    query: &[f32],
    dim: usize,
    m: usize,
    k: usize,
    metric: BuildMetric,
) -> QuantResult<Vec<f32>> {
    let mut lut = quant_reserve::<f32>(
        m.checked_mul(k)
            .ok_or_else(|| QuantCorrupt::new("DiskANN PQ lookup table length overflow"))?,
    )
    .map_err(QuantCorrupt::from)?;
    lut.resize(m * k, 0.0);
    for chunk in 0..m {
        let start = offsets[chunk];
        let end = offsets[chunk + 1];
        let query_chunk = &query[start..end];
        for center in 0..k {
            let pivot_chunk = &pivots[center * dim + start..center * dim + end];
            let value: f32 = match metric {
                BuildMetric::L2Squared => {
                    diskann_vector::distance::SquaredL2::evaluate(query_chunk, pivot_chunk)
                }
                // InnerProduct::evaluate returns -dot, which is exactly the
                // cosine LUT entry: score_code adds the leading 1.0.
                BuildMetric::CosineNormalized => {
                    diskann_vector::distance::InnerProduct::evaluate(query_chunk, pivot_chunk)
                }
            };
            if !value.is_finite() {
                return corrupt("DiskANN PQ lookup table entry is not finite");
            }
            lut[chunk * k + center] = value;
        }
    }
    Ok(lut)
}

/// The frozen root's PQ code: nearest squared-L2 centroid per chunk for BOTH
/// metrics, exactly what build-time `Chunk::find_closest` records.
fn pq_root_code(
    offsets: &[usize],
    pivots: &[f32],
    root_vec: &[f32],
    dim: usize,
    m: usize,
    k: usize,
) -> QuantResult<Vec<u8>> {
    let mut root_code = quant_reserve::<u8>(m).map_err(QuantCorrupt::from)?;
    root_code.resize(m, 0);
    for chunk in 0..m {
        let start = offsets[chunk];
        let end = offsets[chunk + 1];
        let root_chunk = &root_vec[start..end];
        let mut best = f32::INFINITY;
        let mut best_center = 0usize;
        for center in 0..k {
            let pivot_chunk = &pivots[center * dim + start..center * dim + end];
            let squared: f32 =
                diskann_vector::distance::SquaredL2::evaluate(root_chunk, pivot_chunk);
            if !squared.is_finite() {
                return corrupt("DiskANN PQ root encoding distance is not finite");
            }
            if squared < best {
                best = squared;
                best_center = center;
            }
        }
        if !best.is_finite() {
            return corrupt("DiskANN PQ root encoding is not finite");
        }
        root_code[chunk] = u8::try_from(best_center)
            .map_err(|_| QuantCorrupt::new("DiskANN PQ root center index exceeds u8"))?;
    }
    Ok(root_code)
}

impl PqScorer {
    /// Validates the stored offsets and pivots, computes the ADC lookup table and
    /// the root's PQ code directly, then drops the pivots and the raw parameter
    /// bytes so only the M * K LUT and one scalar root distance stay live.
    ///
    /// root_vec must be the frozen FP32 root of this generation; it is encoded into
    /// a PQ code while the pivot block is still live.
    pub(crate) fn from_params(
        header: &CodeHeader,
        param_bytes: &[u8],
        query: &[f32],
        metric: BuildMetric,
        root_vec: &[f32],
    ) -> QuantResult<Self> {
        let (dim, m, k) = pq_geometry(header, metric)?;
        if query.len() != dim || root_vec.len() != dim {
            return corrupt("DiskANN PQ query dimension does not match the code header");
        }
        if query.iter().any(|value| !value.is_finite())
            || root_vec.iter().any(|value| !value.is_finite())
        {
            return corrupt("DiskANN PQ query contains a non-finite value");
        }
        let (offsets, pivots) = pq_param_bytes(header, param_bytes)?;
        let lut = pq_lut(&offsets, &pivots, query, dim, m, k, metric)?;
        let root_code = pq_root_code(&offsets, &pivots, root_vec, dim, m, k)?;
        // Only the LUT and the scalar root distance survive: the decoded pivot
        // block, the raw parameter bytes and the root code are dropped right here.
        drop(pivots);
        Self::from_parts(metric, dim, m, k, lut, &root_code)
    }

    /// Builds the per-query scorer from already-parsed cached parameters.
    ///
    /// Only the M * K query LUT is computed: the cached pivot block replaces the
    /// stored parameter bytes and the frozen root is scored from its cached code
    /// instead of being re-encoded. The shared `pq_lut`/`from_parts` steps keep
    /// this bit-identical to `from_params` for the same header, parameters, root
    /// and query.
    fn from_cached(cached: &CachedQuantParams, query: &[f32]) -> QuantResult<(Self, f32)> {
        let CachedQuantParams::Pq {
            header,
            metric,
            offsets,
            pivots,
            root_code,
        } = cached
        else {
            return corrupt("DiskANN PQ scorer was given non-PQ cached parameters");
        };
        let dim = header.dim as usize;
        let m = header.pq_chunks_m as usize;
        let k = header.pq_centers_k as usize;
        if query.len() != dim {
            return corrupt("DiskANN PQ query dimension does not match the code header");
        }
        if query.iter().any(|value| !value.is_finite()) {
            return corrupt("DiskANN PQ query contains a non-finite value");
        }
        let lut = pq_lut(offsets, pivots, query, dim, m, k, *metric)?;
        let scorer = Self::from_parts(*metric, dim, m, k, lut, root_code)?;
        let root_distance = scorer.root_distance;
        Ok((scorer, root_distance))
    }

    fn from_parts(
        metric: BuildMetric,
        dim: usize,
        m: usize,
        k: usize,
        lut: Vec<f32>,
        root_code: &[u8],
    ) -> QuantResult<Self> {
        let mut scorer = Self {
            metric,
            dim,
            m,
            k,
            lut,
            root_distance: 0.0,
        };
        scorer.root_distance = scorer.score_code(root_code)?;
        Ok(scorer)
    }

    /// Approximate distance of one stored PQ code: sum of per-chunk lookup entries.
    pub(crate) fn score_code(&self, code: &[u8]) -> QuantResult<f32> {
        if code.len() != self.m {
            return corrupt("DiskANN PQ code length does not match the code header");
        }
        if self.k < PQ_MAX_CENTERS {
            for &value in code {
                if usize::from(value) >= self.k {
                    return corrupt("DiskANN PQ code addresses a missing center");
                }
            }
        }
        let mut sum = 0.0f32;
        for (chunk, &value) in code.iter().enumerate() {
            sum += self.lut[chunk * self.k + usize::from(value)];
        }
        let distance = match self.metric {
            BuildMetric::L2Squared => sum,
            BuildMetric::CosineNormalized => 1.0 + sum,
        };
        if !distance.is_finite() {
            return corrupt("DiskANN PQ distance is not finite");
        }
        Ok(distance)
    }

    /// The frozen root's score, expressed in exactly the same units as every candidate.
    ///
    /// Computing it needs the pivot table, which is deliberately dropped before
    /// traversal, so it is computed once in from_params from the root's own PQ code.
    /// The argument must be that same frozen root; its shape is revalidated here and
    /// a non-finite vector is rejected.
    pub(crate) fn score_fp32_root(&self, root_vec: &[f32]) -> QuantResult<f32> {
        if root_vec.len() != self.dim {
            return corrupt("DiskANN PQ root vector dimension mismatch");
        }
        Ok(self.root_distance)
    }
}

/// One scorer for whichever quantizer the generation actually stored.
pub(crate) enum QuantScorer {
    Sq8(Sq8Scorer),
    Sq4(Sq4Scorer),
    Pq(PqScorer),
}

impl QuantScorer {
    /// Build the scorer for one decoded header and its concatenated parameter bytes.
    pub(crate) fn from_params(
        header: &CodeHeader,
        param_bytes: &[u8],
        query: &[f32],
        metric: BuildMetric,
        root_vec: &[f32],
    ) -> QuantResult<Self> {
        match header.effective_kind {
            EffectiveQuantizer::Sq8 => Ok(Self::Sq8(Sq8Scorer::from_params(
                header,
                param_bytes,
                query,
                metric,
                root_vec,
            )?)),
            EffectiveQuantizer::Sq4 => Ok(Self::Sq4(Sq4Scorer::from_params(
                header,
                param_bytes,
                query,
                metric,
                root_vec,
            )?)),
            EffectiveQuantizer::Pq => Ok(Self::Pq(PqScorer::from_params(
                header,
                param_bytes,
                query,
                metric,
                root_vec,
            )?)),
            EffectiveQuantizer::None => corrupt("DiskANN code header declares no quantizer"),
        }
    }

    /// Builds the per-query scorer from cached generation parameters and returns it
    /// with the frozen root's cached distance.
    ///
    /// A warm query therefore never reads `generation_codes`, re-decodes the stored
    /// parameters or re-encodes the root: only the query is quantized (SQ) or turned
    /// into its M * K LUT (PQ).
    pub(crate) fn from_cached(
        cached: &CachedQuantParams,
        query: &[f32],
    ) -> QuantResult<(Self, f32)> {
        match cached.header().effective_kind {
            EffectiveQuantizer::Sq8 => {
                let (scorer, root_distance) = ScalarScorer::from_cached(cached, query, 8)?;
                Ok((Self::Sq8(Sq8Scorer(scorer)), root_distance))
            }
            EffectiveQuantizer::Sq4 => {
                let (scorer, root_distance) = ScalarScorer::from_cached(cached, query, 4)?;
                Ok((Self::Sq4(Sq4Scorer(scorer)), root_distance))
            }
            EffectiveQuantizer::Pq => {
                let (scorer, root_distance) = PqScorer::from_cached(cached, query)?;
                Ok((Self::Pq(scorer), root_distance))
            }
            EffectiveQuantizer::None => corrupt("DiskANN code header declares no quantizer"),
        }
    }

    pub(crate) fn score_code(&self, code: &[u8]) -> QuantResult<f32> {
        match self {
            Self::Sq8(scorer) => scorer.score_code(code),
            Self::Sq4(scorer) => scorer.score_code(code),
            Self::Pq(scorer) => scorer.score_code(code),
        }
    }

    pub(crate) fn score_fp32_root(&self, root_vec: &[f32]) -> QuantResult<f32> {
        match self {
            Self::Sq8(scorer) => scorer.score_fp32_root(root_vec),
            Self::Sq4(scorer) => scorer.score_fp32_root(root_vec),
            Self::Pq(scorer) => scorer.score_fp32_root(root_vec),
        }
    }
}

/// The immutable per-generation quantizer state a navigation cache retains.
///
/// It is parsed and validated exactly once from the stored header, the
/// concatenated parameter block and the frozen root; every warm query then builds
/// its per-query `QuantScorer` from these owned buffers instead of re-reading
/// `generation_codes`, re-decoding the parameters or re-encoding the root.
pub(crate) enum CachedQuantParams {
    Sq {
        header: CodeHeader,
        metric: BuildMetric,
        nbits: u8,
        code_bytes: usize,
        scale_squared: f32,
        shift_square_norm: f32,
        l2_scale: f32,
        quantizer: ScalarQuantizer,
        root_codes: Vec<u8>,
    },
    Pq {
        header: CodeHeader,
        metric: BuildMetric,
        offsets: Vec<usize>,
        pivots: Vec<f32>,
        root_code: Vec<u8>,
    },
}

/// Per-buffer slack kept in `estimated_base_bytes` so its bound stays conservative
/// even on an allocator that reports a slightly larger capacity than requested.
#[allow(dead_code)]
const CACHED_VEC_SLACK: usize = 64;

impl CachedQuantParams {
    /// Parses and validates one generation's parameter block and pre-encodes the
    /// frozen root, using the exact same validation, reciprocal guard and encoding
    /// steps as `QuantScorer::from_params`.
    pub(crate) fn from_params(
        header: &CodeHeader,
        param_bytes: &[u8],
        metric: BuildMetric,
        root_vec: &[f32],
    ) -> QuantResult<Self> {
        match header.effective_kind {
            EffectiveQuantizer::None => corrupt("DiskANN code header declares no quantizer"),
            EffectiveQuantizer::Sq8 => {
                Self::scalar_from_params(header, param_bytes, metric, root_vec, 8)
            }
            EffectiveQuantizer::Sq4 => {
                Self::scalar_from_params(header, param_bytes, metric, root_vec, 4)
            }
            EffectiveQuantizer::Pq => Self::pq_from_params(header, param_bytes, metric, root_vec),
        }
    }

    fn scalar_from_params(
        header: &CodeHeader,
        param_bytes: &[u8],
        metric: BuildMetric,
        root_vec: &[f32],
        nbits: u8,
    ) -> QuantResult<Self> {
        let dim = scalar_header_matches(header, metric, nbits)?;
        if root_vec.len() != dim {
            return corrupt("DiskANN SQ root vector dimension does not match the code header");
        }
        if root_vec.iter().any(|value| !value.is_finite()) {
            return corrupt("DiskANN SQ root vector contains a non-finite value");
        }
        let (layout, quantizer) = scalar_layout(header, param_bytes, metric, nbits)?;
        let root_codes = layout.encode_compensated(&quantizer, root_vec)?;
        Ok(Self::Sq {
            header: *header,
            metric,
            nbits,
            code_bytes: layout.code_bytes,
            scale_squared: layout.scale_squared,
            shift_square_norm: layout.shift_square_norm,
            l2_scale: layout.l2_scale,
            quantizer,
            root_codes,
        })
    }

    fn pq_from_params(
        header: &CodeHeader,
        param_bytes: &[u8],
        metric: BuildMetric,
        root_vec: &[f32],
    ) -> QuantResult<Self> {
        let (dim, m, k) = pq_geometry(header, metric)?;
        if root_vec.len() != dim {
            return corrupt("DiskANN PQ root vector dimension does not match the code header");
        }
        if root_vec.iter().any(|value| !value.is_finite()) {
            return corrupt("DiskANN PQ root vector contains a non-finite value");
        }
        let (offsets, pivots) = pq_param_bytes(header, param_bytes)?;
        let root_code = pq_root_code(&offsets, &pivots, root_vec, dim, m, k)?;
        Ok(Self::Pq {
            header: *header,
            metric,
            offsets,
            pivots,
            root_code,
        })
    }

    pub(crate) fn header(&self) -> &CodeHeader {
        match self {
            Self::Sq { header, .. } | Self::Pq { header, .. } => header,
        }
    }

    /// Conservative retained byte footprint of the parsed parameters.
    ///
    /// This is the inline enum size (which already covers `ScalarQuantizer`'s own
    /// `scale`, `shift_square_norm`, `mean_norm` and the `Vec` header) plus every
    /// owned heap buffer's reported capacity, plus a fixed 64-byte allowance. The
    /// `ScalarQuantizer`'s only heap buffer is its `shift: Vec<f32>` of `dim`
    /// elements, i.e. `dim * size_of::<f32>()` bytes beyond `size_of::<Self>()`.
    pub(crate) fn retained_bytes(&self) -> usize {
        let heap = match self {
            Self::Sq {
                quantizer,
                root_codes,
                ..
            } => quantizer
                .shift()
                .len()
                .saturating_mul(size_of::<f32>())
                .saturating_add(root_codes.capacity()),
            Self::Pq {
                offsets,
                pivots,
                root_code,
                ..
            } => offsets
                .capacity()
                .saturating_mul(size_of::<usize>())
                .saturating_add(pivots.capacity().saturating_mul(size_of::<f32>()))
                .saturating_add(root_code.capacity()),
        };
        size_of::<Self>().saturating_add(heap).saturating_add(64)
    }

    /// A conservative upper bound on `retained_bytes()` computed from `header`
    /// alone, before any parameter bytes are read.
    ///
    /// Every cached buffer is filled to exactly the length an exact-size
    /// `quant_reserve` reserved, so its reported capacity equals that length; the
    /// per-buffer `CACHED_VEC_SLACK` keeps the bound valid even if an allocator ever
    /// reports more. A header that stores no quantizer has no cached parameters, so
    /// it is rejected rather than estimated.
    pub(crate) fn estimated_base_bytes(header: &CodeHeader) -> BuildResult<usize> {
        let mut total = size_of::<Self>();
        match header.effective_kind {
            EffectiveQuantizer::None => return Err(limit(
                "DiskANN cached quantization parameters were requested for a no-quantizer header",
            )),
            EffectiveQuantizer::Sq8 | EffectiveQuantizer::Sq4 => {
                // The quantizer's retained shift vector and the frozen root codes.
                total = quant_add(total, quant_mul(header.dim as usize, size_of::<f32>())?)?;
                total = quant_add(total, header.code_stride as usize)?;
                total = quant_add(total, quant_mul(CACHED_VEC_SLACK, 2)?)?;
            }
            EffectiveQuantizer::Pq => {
                // The chunk offsets, the flat pivot block and the frozen root code.
                let m = header.pq_chunks_m as usize;
                let k = header.pq_centers_k as usize;
                total = quant_add(total, quant_mul(quant_add(m, 1)?, size_of::<usize>())?)?;
                total = quant_add(
                    total,
                    quant_mul(quant_mul(k, header.dim as usize)?, size_of::<f32>())?,
                )?;
                total = quant_add(total, m)?;
                total = quant_add(total, quant_mul(CACHED_VEC_SLACK, 3)?)?;
            }
        }
        quant_add(total, 64)
    }

    /// The cold-build peak for one generation: Format-6's exact query-side setup
    /// peak plus the cached root code the navigation cache keeps alive.
    ///
    /// Bounding admission by this value guarantees a cold build fits inside
    /// `quant_surplus` even while the cache retains its own root encoding.
    pub(crate) fn build_peak_bytes(header: &CodeHeader, r_cap: usize) -> BuildResult<usize> {
        let setup = setup_peak_bytes(header, r_cap)?;
        if header.effective_kind == EffectiveQuantizer::None {
            // No quantizer means no build-side quantization peak at all.
            return Ok(setup);
        }
        let root_bytes = match header.effective_kind {
            EffectiveQuantizer::None => 0,
            EffectiveQuantizer::Sq8 | EffectiveQuantizer::Sq4 => header.code_stride as usize,
            EffectiveQuantizer::Pq => header.pq_chunks_m as usize,
        };
        let slack = quant_add(root_bytes, CACHED_VEC_SLACK)?;
        quant_add(setup, slack)
    }
}

/// Exact query-side setup peak for one scalar generation (D10 paragraph 2).
///
/// Covers the concatenated parameter chunks, the decoded shift vector, the
/// temporary decoded/encoded root vector (root_scratch_bytes), and the exact
/// retained scorer bytes after the ScalarQuantizer and its shift are dropped
/// (lut_bytes = code_stride + 64).
pub(crate) fn sq_setup_peak_bytes(header: &CodeHeader, r_cap: usize) -> BuildResult<usize> {
    let dim = header.dim as usize;
    let stride = header.code_stride as usize;
    let top_r = quant_mul(quant_add(r_cap, 1)?, 2 * size_of::<(f32, u32)>())?;
    let decoded_shift = quant_mul(dim, 4)?;
    let root_scratch = quant_add(decoded_shift, stride)?;
    let lut_bytes = quant_add(stride, 64)?;
    let mut total = header.param_total_bytes as usize;
    total = quant_add(total, decoded_shift)?;
    total = quant_add(total, root_scratch)?;
    total = quant_add(total, lut_bytes)?;
    total = quant_add(total, top_r)?;
    quant_add(total, QUANT_SETUP_STMT_OVERHEAD)
}

/// Exact query-side setup peak for one PQ generation (D10 paragraph 2).
///
/// v5/v6 has no query-time TransposedTable: the peak covers the raw parameter
/// chunks, the decoded pivot block, the decoded usize offsets, the temporary
/// decoded/encoded root vector, the retained M * K LUT and the bounded top-R
/// collector.
pub(crate) fn pq_setup_peak_bytes(header: &CodeHeader, r_cap: usize) -> BuildResult<usize> {
    let dim = header.dim as usize;
    let m = header.pq_chunks_m as usize;
    let k = header.pq_centers_k as usize;
    let stride = header.code_stride as usize;
    let top_r = quant_mul(quant_add(r_cap, 1)?, 2 * size_of::<(f32, u32)>())?;
    let decoded_pivots = quant_mul(quant_mul(k, dim)?, 4)?;
    let offsets_bytes = quant_mul(quant_add(m, 1)?, size_of::<usize>())?;
    let root_scratch = quant_add(quant_mul(dim, 4)?, stride)?;
    let lut_bytes = quant_add(quant_mul(quant_mul(m, k)?, 4)?, 64)?;
    let mut total = header.param_total_bytes as usize;
    total = quant_add(total, decoded_pivots)?;
    total = quant_add(total, offsets_bytes)?;
    total = quant_add(total, root_scratch)?;
    total = quant_add(total, lut_bytes)?;
    total = quant_add(total, top_r)?;
    quant_add(total, QUANT_SETUP_STMT_OVERHEAD)
}

/// The setup peak of whichever quantizer the header declares.
pub(crate) fn setup_peak_bytes(header: &CodeHeader, r_cap: usize) -> BuildResult<usize> {
    match header.effective_kind {
        EffectiveQuantizer::Sq8 | EffectiveQuantizer::Sq4 => sq_setup_peak_bytes(header, r_cap),
        EffectiveQuantizer::Pq => pq_setup_peak_bytes(header, r_cap),
        EffectiveQuantizer::None => Ok(usize::MAX),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ops;

    // Known-answer values computed independently from the normative algorithm text in
    // phase2.md D3. Any divergence here is a wire-format break.
    const HASH_EMPTY_HEADER: u64 = 0x5e01_25e0_685f_dac1;
    const HASH_ABC_PARAMS: u64 = 0xc75e_e7ad_746f_f0c0;
    const HASH_SLAB7_RANGE40: u64 = 0xd011_19d1_a87f_e88d;
    const HASH_CODE_16_ZERO: u64 = 0xb7ec_ed46_a6f8_cf86;
    const HASH_SLAB_MAX_U32_9: u64 = 0x0506_261c_e12c_b289;
    const HASH_HEADER_56_ZERO: u64 = 0x055a_8a75_8f5e_94ef;

    #[test]
    fn vlq6_hash64_matches_the_normative_known_answers() {
        assert_eq!(vlq6_hash64(b"VLQ6HDR0", 0, &[]), HASH_EMPTY_HEADER);
        assert_eq!(vlq6_hash64(b"VLQ6PARM", 0, b"abc"), HASH_ABC_PARAMS);
        let range: Vec<u8> = (0..40).collect();
        assert_eq!(vlq6_hash64(b"VLQ6SLAB", 7, &range), HASH_SLAB7_RANGE40);
        assert_eq!(vlq6_hash64(b"VLQ6CODE", 0, &[0u8; 16]), HASH_CODE_16_ZERO);
        let nine: Vec<u8> = (0..9).collect();
        assert_eq!(
            vlq6_hash64(b"VLQ6SLAB", u32::MAX, &nine),
            HASH_SLAB_MAX_U32_9
        );
        assert_eq!(vlq6_hash64(b"VLQ6HDR0", 0, &[0u8; 56]), HASH_HEADER_56_ZERO);
        // Domain, sub-id and length are all folded in: no two of these collide.
        let data = [0x11u8; 12];
        let base = vlq6_hash64(b"VLQ6SLAB", 0, &data);
        assert_ne!(base, vlq6_hash64(b"VLQ6CODE", 0, &data));
        assert_ne!(base, vlq6_hash64(b"VLQ6SLAB", 1, &data));
        assert_ne!(base, vlq6_hash64(b"VLQ6SLAB", 0, &data[..11]));
        // The zero-padded remainder must not alias a longer zero tail.
        assert_ne!(
            vlq6_hash64(b"VLQ6SLAB", 0, &[0x11u8; 9]),
            vlq6_hash64(b"VLQ6SLAB", 0, &[0x11u8; 17])
        );
        // Single-byte tamper anywhere is always detected.
        for index in 0..data.len() {
            let mut changed = data;
            changed[index] ^= 0x01;
            assert_ne!(base, vlq6_hash64(b"VLQ6SLAB", 0, &changed), "byte {index}");
        }
    }

    fn plan(
        mode: QuantizationMode,
        dim: usize,
        metric: BuildMetric,
        population: u64,
    ) -> QuantizerPlan {
        resolve_quantizer_plan(mode, dim, metric, population).expect("resolved plan")
    }

    #[test]
    fn shared_quantizer_plan_matches_the_normative_geometry() {
        let none = plan(QuantizationMode::None, 768, BuildMetric::L2Squared, 10_000);
        assert_eq!(none.effective, EffectiveQuantizer::None);
        assert_eq!(none.max_code_row_count, 0);
        assert!(!none.is_quantized());
        assert_eq!(
            plan(QuantizationMode::Auto, 768, BuildMetric::L2Squared, 0).effective,
            EffectiveQuantizer::None
        );

        // Auto: SQ8 up to dim 256, then SQ4 while one tagless slab holds a whole
        // vector, and PQ only above the SQ4 ceiling.
        let sq8 = plan(QuantizationMode::Auto, 128, BuildMetric::L2Squared, 10_000);
        assert_eq!(sq8.effective, EffectiveQuantizer::Sq8);
        assert_eq!((sq8.code_stride, sq8.vectors_per_slab), (128, 30));
        assert_eq!((sq8.param_total_bytes, sq8.param_chunks), (520, 1));
        assert_eq!((sq8.code_slabs, sq8.max_code_row_count), (334, 336));
        let cosine = plan(
            QuantizationMode::Auto,
            128,
            BuildMetric::CosineNormalized,
            10_000,
        );
        assert_eq!((cosine.code_stride, cosine.code_slabs), (132, 345));

        let auto = plan(QuantizationMode::Auto, 768, BuildMetric::L2Squared, 10_000);
        assert_eq!(auto.effective, EffectiveQuantizer::Sq4);
        assert_eq!((auto.code_stride, auto.vectors_per_slab), (384, 10));
        assert_eq!((auto.param_total_bytes, auto.param_chunks), (3_080, 1));
        assert_eq!((auto.code_slabs, auto.max_code_row_count), (1_000, 1_002));
        let auto_cosine = plan(
            QuantizationMode::Auto,
            768,
            BuildMetric::CosineNormalized,
            10_000,
        );
        assert_eq!(auto_cosine.code_stride, 388);
        assert_eq!(auto_cosine.vectors_per_slab, 9);
        assert_eq!(auto_cosine.code_slabs, 1_112);

        let pq = plan(QuantizationMode::Pq, 768, BuildMetric::L2Squared, 10_000);
        assert_eq!(pq.effective, EffectiveQuantizer::Pq);
        assert_eq!((pq.pq_chunks_m, pq.pq_centers_k), (192, 256));
        assert_eq!((pq.code_stride, pq.vectors_per_slab), (192, 20));
        assert_eq!((pq.param_total_bytes, pq.param_chunks), (787_204, 206));
        assert_eq!((pq.code_slabs, pq.max_code_row_count), (500, 707));

        // Tiny fixtures never run degenerate k-means on an explicit pq request.
        assert_eq!(
            plan(QuantizationMode::Pq, 768, BuildMetric::L2Squared, 100).effective,
            EffectiveQuantizer::Sq8
        );
        assert_eq!(
            plan(QuantizationMode::Auto, 384, BuildMetric::L2Squared, 100).effective,
            EffectiveQuantizer::Sq4
        );
        assert_eq!(
            plan(QuantizationMode::Auto, 383, BuildMetric::L2Squared, 10_000).effective,
            EffectiveQuantizer::Sq4
        );
        assert_eq!(
            plan(QuantizationMode::Auto, 256, BuildMetric::L2Squared, 10).effective,
            EffectiveQuantizer::Sq8
        );
        assert_eq!(
            plan(QuantizationMode::Auto, 257, BuildMetric::L2Squared, 10).effective,
            EffectiveQuantizer::Sq4
        );
        // Above the SQ4 ceiling only PQ fits; a population below 256 centers
        // reduces K to the population.
        let wide = plan(QuantizationMode::Pq, 7_681, BuildMetric::L2Squared, 2);
        assert_eq!(wide.effective, EffectiveQuantizer::Pq);
        assert_eq!((wide.pq_chunks_m, wide.pq_centers_k), (1_921, 2));
        assert_eq!((wide.code_stride, wide.vectors_per_slab), (1_921, 1));
        assert_eq!((wide.param_total_bytes, wide.param_chunks), (69_136, 19));
        assert_eq!((wide.code_slabs, wide.max_code_row_count), (2, 22));
        let auto_wide = plan(QuantizationMode::Auto, 7_681, BuildMetric::L2Squared, 300);
        assert_eq!(auto_wide.effective, EffectiveQuantizer::Pq);
        assert_eq!(
            (auto_wide.pq_chunks_m, auto_wide.pq_centers_k),
            (1_921, 256)
        );

        // Explicit mode caps: one dimension past either ceiling is rejected, and
        // the boundary dimensions still resolve with a full slab stride.
        for (mode, dim, metric, maximum) in [
            (
                QuantizationMode::Sq8,
                SQ8_MAX_DIM_L2,
                BuildMetric::L2Squared,
                SQ8_MAX_DIM_L2,
            ),
            (
                QuantizationMode::Sq8,
                SQ8_MAX_DIM_COSINE,
                BuildMetric::CosineNormalized,
                SQ8_MAX_DIM_COSINE,
            ),
            (
                QuantizationMode::Sq4,
                SQ4_MAX_DIM_L2,
                BuildMetric::L2Squared,
                SQ4_MAX_DIM_L2,
            ),
            (
                QuantizationMode::Sq4,
                SQ4_MAX_DIM_COSINE,
                BuildMetric::CosineNormalized,
                SQ4_MAX_DIM_COSINE,
            ),
        ] {
            let boundary = plan(mode, dim, metric, 10);
            assert_eq!(boundary.code_stride as usize, SLAB_DATA_MAX, "{dim}");
            assert_eq!(
                boundary.effective,
                if mode == QuantizationMode::Sq8 {
                    EffectiveQuantizer::Sq8
                } else {
                    EffectiveQuantizer::Sq4
                }
            );
            assert!(matches!(
                resolve_quantizer_plan(mode, maximum + 1, metric, 10),
                Err(BuildError::InvalidConfig(_))
            ));
        }
        assert!(matches!(
            resolve_quantizer_plan(QuantizationMode::Auto, 0, BuildMetric::L2Squared, 1),
            Err(BuildError::InvalidConfig(_))
        ));
    }

    fn header_for(
        mode: QuantizationMode,
        dim: usize,
        metric: BuildMetric,
        population: u64,
    ) -> CodeHeader {
        plan(mode, dim, metric, population).header(0, 0)
    }

    #[test]
    fn code_header_round_trips_and_rejects_every_single_byte_flip() {
        for header in [
            header_for(QuantizationMode::Auto, 128, BuildMetric::L2Squared, 10),
            header_for(
                QuantizationMode::Auto,
                128,
                BuildMetric::CosineNormalized,
                10,
            ),
            header_for(QuantizationMode::Pq, 768, BuildMetric::L2Squared, 300),
        ] {
            let encoded = header.encode();
            assert_eq!(encoded.len(), CODE_HEADER_BYTES);
            assert_eq!(&encoded[0..4], b"VLQ6");
            assert_eq!(encoded[4], CODE_HEADER_VERSION);
            assert_eq!(encoded[7], 0);
            assert_eq!(CodeHeader::decode(&encoded).unwrap(), header);
            for index in 0..CODE_HEADER_BYTES {
                let mut tampered = encoded;
                tampered[index] ^= 0x01;
                assert!(
                    CodeHeader::decode(&tampered).is_err(),
                    "header byte {index} flip must fail closed"
                );
            }
            assert!(CodeHeader::decode(&encoded[..63]).is_err());
            let mut longer = encoded.to_vec();
            longer.push(0);
            assert!(CodeHeader::decode(&longer).is_err());
        }
        // The explicit 1-row overflow fallback is a valid, self-describing header.
        let fallback = QuantizedArtifact::overflow_fallback(2, 3, BuildMetric::L2Squared);
        let encoded = fallback.header().encode();
        let decoded = CodeHeader::decode(&encoded).unwrap();
        assert_eq!(decoded.effective_kind, EffectiveQuantizer::None);
        assert_eq!(decoded.code_row_count(), 1);
        assert_eq!(decoded.code_slabs, 0);
        fallback.validate().unwrap();
        // v2-tagless is the only supported layout: the unreleased v1 tagged-slab
        // header is rejected as corruption even with a valid checksum.
        assert_eq!(CODE_HEADER_VERSION, 2);
        assert_eq!(encoded[4], 2);
        let mut bad = encoded;
        bad[4] = 1;
        let error = CodeHeader::decode(&bad).expect_err("v1 must fail closed");
        assert!(error.message().contains("version"), "{error}");
        bad[4] = 3;
        assert!(CodeHeader::decode(&bad).is_err());
        // The reserved code checksum is a hard zero on every kind, so a non-zero
        // value fails closed even when the header checksum is recomputed.
        let mut forged = encoded;
        forged[48] = 1;
        let hash = vlq6_hash64(b"VLQ6HDR0", 0, &forged[..56]);
        forged[56..64].copy_from_slice(&hash.to_le_bytes());
        let error = CodeHeader::decode(&forged).expect_err("non-zero codes_hash64 must fail");
        assert!(
            error.message().contains("reserved code checksum"),
            "{error}"
        );
    }

    fn sq8_params(scale: f32, shift: &[f32]) -> Vec<u8> {
        let norm = ScalarQuantizer::new(scale, shift.to_vec(), None).shift_square_norm();
        let mut params = Vec::new();
        params.extend_from_slice(&scale.to_le_bytes());
        params.extend_from_slice(&norm.to_le_bytes());
        for value in shift {
            params.extend_from_slice(&value.to_le_bytes());
        }
        params
    }

    #[test]
    fn sq8_sign_and_units_match_exact_fp32_distances() {
        // scale 255 makes scale / 255 == 1, so every integer offset from an integer
        // shift is exactly representable. That isolates the sign/unit convention from
        // the training error: only float32 rounding in the compensation remains.
        let dim = 4;
        let shift = [-1.0_f32; 4];
        let representable = |codes: [u8; 4]| -> Vec<f32> {
            codes
                .iter()
                .map(|&code| shift[0] + f32::from(code))
                .collect()
        };
        let query = representable([4, 3, 2, 1]);
        let parallel = representable([4, 3, 2, 1]);
        let opposite = representable([0, 0, 0, 0]);
        let orthogonal = representable([2, 0, 0, 0]);
        let mixed = representable([2, 0, 4, 1]);
        let zero_vector = representable([1, 1, 1, 1]);
        assert_eq!(zero_vector, vec![0.0; 4]);
        assert_eq!(ops::ip_dist_f32(&query, &orthogonal), 1.0);

        let params = sq8_params(255.0, &shift);
        for metric in [BuildMetric::L2Squared, BuildMetric::CosineNormalized] {
            let header = header_for(QuantizationMode::Sq8, dim, metric, 1);
            assert_eq!(
                header.code_stride as usize,
                dim + usize::from(metric != BuildMetric::L2Squared) * 4
            );
            for candidate in [&parallel, &opposite, &orthogonal, &mixed, &zero_vector] {
                // The root is encoded inside from_params, which is what lets the
                // quantizer be dropped before traversal.
                let scorer =
                    Sq8Scorer::from_params(&header, &params, &query, metric, candidate).unwrap();
                let scored = scorer.score_fp32_root(candidate).unwrap();
                let exact = match metric {
                    BuildMetric::L2Squared => ops::l2_sq_f32(&query, candidate),
                    BuildMetric::CosineNormalized => ops::ip_dist_f32(&query, candidate),
                };
                // Exactly representable codes: only the float32 compensation rounding
                // remains, so the units and the sign must agree to a tiny tolerance.
                assert!(
                    (scored - exact).abs() <= 1e-4,
                    "{metric:?}: quantized {scored} != exact {exact}"
                );
            }
            // A zero query makes every inner product exactly zero: distance 1.0.
            let zero_scorer =
                Sq8Scorer::from_params(&header, &params, &zero_vector, metric, &mixed).unwrap();
            let scored = zero_scorer.score_fp32_root(&mixed).unwrap();
            let exact = match metric {
                BuildMetric::L2Squared => ops::l2_sq_f32(&zero_vector, &mixed),
                BuildMetric::CosineNormalized => ops::ip_dist_f32(&zero_vector, &mixed),
            };
            assert!((scored - exact).abs() <= 1e-4);
        }
    }

    #[test]
    fn sq8_zero_variance_and_numeric_envelope_use_the_explicit_fallback() {
        let cancellation = Cancellation::default();
        // Identical rows have zero measurable variance: scale 1.0, every code 0.
        let identical = vec![0.5_f32, -0.25, 0.5, -0.25];
        let artifact = train_and_encode(
            &identical,
            2,
            2,
            BuildMetric::L2Squared,
            QuantizationMode::Auto,
            7,
            &cancellation,
        )
        .unwrap()
        .expect("quantized generation");
        assert_eq!(artifact.header().effective_kind, EffectiveQuantizer::Sq8);
        let params = artifact.param_bytes().unwrap();
        assert_eq!(
            f32::from_le_bytes(params[0..4].try_into().unwrap()),
            1.0,
            "zero-variance guard substitutes scale 1.0"
        );
        for slab in artifact.code_slabs() {
            assert!(slab.iter().all(|&byte| byte == 0));
        }

        // Tiny positive cosine variance makes 255 / scale infinite.
        let tiny = vec![1.0_f32, 0.0, 1.0, 1.0e-37];
        let artifact = train_and_encode(
            &tiny,
            2,
            2,
            BuildMetric::CosineNormalized,
            QuantizationMode::Auto,
            7,
            &cancellation,
        )
        .unwrap()
        .expect("explicit fallback generation");
        assert_eq!(artifact.header().effective_kind, EffectiveQuantizer::None);
        assert_eq!(artifact.code_row_count(), 1);
        assert_eq!(artifact.header().code_slabs, 0);
        assert_eq!(artifact.header().params_hash64, 0);

        // Extreme L2 magnitude overflows the float32 scale square.
        let extreme = vec![6.0e18_f32, 0.0, -6.0e18, 0.0];
        let artifact = train_and_encode(
            &extreme,
            2,
            2,
            BuildMetric::L2Squared,
            QuantizationMode::Auto,
            7,
            &cancellation,
        )
        .unwrap()
        .expect("explicit fallback generation");
        assert_eq!(artifact.header().effective_kind, EffectiveQuantizer::None);
        assert_eq!(artifact.code_row_count(), 1);
        artifact.validate().unwrap();
        // The fallback header must still decode and be distinguishable from a deleted
        // or truncated header.
        assert_eq!(
            CodeHeader::decode(artifact.code_row(0).unwrap())
                .unwrap()
                .effective_kind,
            EffectiveQuantizer::None
        );
    }

    fn dataset(population: usize, dim: usize, scale: f32) -> Vec<f32> {
        (0..population * dim)
            .map(|index| (((index * 37 + 11) % 1009) as f32 / 1009.0 - 0.5) * scale)
            .collect()
    }

    fn artifact_code(artifact: &QuantizedArtifact, index: usize) -> &[u8] {
        let header = artifact.header();
        let per_slab = header.vectors_per_slab as usize;
        let stride = header.code_stride as usize;
        let slab = artifact.code_slabs()[index / per_slab].as_slice();
        let within = index % per_slab;
        &slab[within * stride..(within + 1) * stride]
    }

    /// Reference encode into one contiguous flat code buffer, then pack that buffer
    /// into slab rows. It exercises the same pinned compressor but never writes into
    /// the artifact's slab rows, so it can detect a wrong row offset or seam copy.
    fn reference_flat_slabs(
        artifact: &QuantizedArtifact,
        vectors: &[f32],
        population: usize,
        dim: usize,
    ) -> Vec<Vec<u8>> {
        let header = artifact.header();
        let params = artifact.param_bytes().unwrap();
        let stride = header.code_stride as usize;
        let per_slab = header.vectors_per_slab as usize;
        let mut flat = vec![0u8; population * stride];
        match header.effective_kind {
            EffectiveQuantizer::Sq8 | EffectiveQuantizer::Sq4 => {
                let nbits = if header.effective_kind == EffectiveQuantizer::Sq8 {
                    8
                } else {
                    4
                };
                let (layout, quantizer) =
                    scalar_layout(header, &params, header.metric, nbits).unwrap();
                for (index, vector) in vectors.chunks_exact(dim).enumerate() {
                    let codes = layout.encode_compensated(&quantizer, vector).unwrap();
                    assert_eq!(codes.len(), stride);
                    flat[index * stride..(index + 1) * stride].copy_from_slice(&codes);
                }
            }
            EffectiveQuantizer::Pq => {
                let m = header.pq_chunks_m as usize;
                let k = header.pq_centers_k as usize;
                let (offsets, pivots) = pq_param_bytes(header, &params).unwrap();
                let partition = ChunkOffsets::partition(
                    NonZeroUsize::new(dim).unwrap(),
                    NonZeroUsize::new(m).unwrap(),
                )
                .unwrap();
                assert_eq!(offsets.as_slice(), partition.as_slice());
                let pivot_view = rowmajor::Ref::try_from_data(&pivots, k, dim).unwrap();
                let table = TransposedTable::from_parts(pivot_view, partition).unwrap();
                let mut start = 0;
                while start < population {
                    let end = (start + PQ_BATCH_ROWS).min(population);
                    let rows = end - start;
                    let from =
                        rowmajor::Ref::try_from_data(&vectors[start * dim..end * dim], rows, dim)
                            .unwrap();
                    let to = rowmajor::Mut::try_from_data(&mut flat[start * m..end * m], rows, m)
                        .unwrap();
                    table.compress_into(from, to).unwrap();
                    start = end;
                }
            }
            EffectiveQuantizer::None => panic!("reference encoding requires a quantized artifact"),
        }
        let mut slabs = Vec::new();
        for slab_index in 0..population.div_ceil(per_slab) {
            let first = slab_index * per_slab;
            let count = (population - first).min(per_slab);
            slabs.push(flat[first * stride..(first + count) * stride].to_vec());
        }
        slabs
    }

    fn pearson(pairs: &[(f32, f32)]) -> f32 {
        let count = pairs.len() as f32;
        let mean_x = pairs.iter().map(|pair| pair.0).sum::<f32>() / count;
        let mean_y = pairs.iter().map(|pair| pair.1).sum::<f32>() / count;
        let mut covariance = 0.0f64;
        let mut variance_x = 0.0f64;
        let mut variance_y = 0.0f64;
        for (x, y) in pairs {
            let dx = f64::from(*x) - f64::from(mean_x);
            let dy = f64::from(*y) - f64::from(mean_y);
            covariance += dx * dy;
            variance_x += dx * dx;
            variance_y += dy * dy;
        }
        (covariance / (variance_x.sqrt() * variance_y.sqrt())) as f32
    }

    #[test]
    fn trained_sq8_artifact_is_self_consistent_and_scorable() {
        let (population, dim) = (300usize, 8usize);
        let vectors = dataset(population, dim, 2.0);
        let artifact = train_and_encode(
            &vectors,
            population,
            dim,
            BuildMetric::L2Squared,
            QuantizationMode::Auto,
            9,
            &Cancellation::default(),
        )
        .unwrap()
        .expect("quantized generation");
        artifact.validate().unwrap();
        let header = artifact.header();
        assert_eq!(header.effective_kind, EffectiveQuantizer::Sq8);
        assert_eq!(header.population as usize, population);
        assert_eq!(artifact.code_row_count(), 3);
        assert_eq!(artifact.code_row(0).unwrap(), header.encode());
        assert_eq!(artifact.param_rows().len(), 1);
        let params = artifact.param_bytes().unwrap();
        assert_eq!(params.len(), 8 + 4 * dim);
        // Re-deriving every code from the stored parameters must reproduce the slab
        // bytes exactly.
        let scale = f32::from_le_bytes(params[0..4].try_into().unwrap());
        let shift: Vec<f32> = params[8..]
            .as_chunks::<4>()
            .0
            .iter()
            .map(|chunk| f32::from_le_bytes(*chunk))
            .collect();
        let quantizer = ScalarQuantizer::new(scale, shift, None);
        let mut expected = vec![0u8; dim];
        for (index, vector) in vectors.chunks_exact(dim).enumerate() {
            let slice = MutBitSlice::<8, Unsigned>::new(expected.as_mut_slice(), dim).unwrap();
            quantizer.compress_into(vector, slice).unwrap();
            assert_eq!(artifact_code(&artifact, index), expected.as_slice());
        }
        // Scoring stays in exact FP32 units within the quantization error.
        let query = &vectors[dim..2 * dim];
        let root = &vectors[..dim];
        let scorer =
            Sq8Scorer::from_params(header, &params, query, BuildMetric::L2Squared, root).unwrap();
        let pairs: Vec<(f32, f32)> = (0..population)
            .map(|index| {
                let exact = ops::l2_sq_f32(query, &vectors[index * dim..(index + 1) * dim]);
                (
                    scorer.score_code(artifact_code(&artifact, index)).unwrap(),
                    exact,
                )
            })
            .collect();
        assert!(pearson(&pairs) > 0.99, "SQ8 ADC must track exact L2");
        let nearest = pairs[1].1;
        assert!(pairs[1].0 <= nearest * 2.0 + 1e-3);
        let root = scorer.score_fp32_root(root).unwrap();
        assert!(root.is_finite());
        assert_eq!(
            root, pairs[0].0,
            "the cached root distance equals the frozen root row's own code score"
        );
    }

    fn nearest_and_farthest(pairs: &[(f32, f32)]) -> (usize, usize) {
        let mut nearest = 0;
        let mut farthest = 0;
        for (index, pair) in pairs.iter().enumerate() {
            if pair.1 < pairs[nearest].1 {
                nearest = index;
            }
            if pair.1 > pairs[farthest].1 {
                farthest = index;
            }
        }
        (nearest, farthest)
    }

    #[test]
    fn trained_pq_artifact_and_scorer_preserve_distance_order() {
        let (population, dim) = (320usize, 12usize);
        let vectors = dataset(population, dim, 2.0);
        let artifact = train_and_encode(
            &vectors,
            population,
            dim,
            BuildMetric::L2Squared,
            QuantizationMode::Pq,
            11,
            &Cancellation::default(),
        )
        .unwrap()
        .expect("quantized generation");
        artifact.validate().unwrap();
        let header = artifact.header();
        assert_eq!(header.effective_kind, EffectiveQuantizer::Pq);
        assert_eq!((header.pq_chunks_m, header.pq_centers_k), (3, 256));
        let params = artifact.param_bytes().unwrap();
        assert_eq!(params.len(), 4 * 4 + 4 * 256 * 12);
        assert_eq!(
            artifact.param_rows().len(),
            params.len().div_ceil(SLAB_MAX_BYTES)
        );
        assert_eq!(header.param_chunks as usize, artifact.param_rows().len());
        let offsets: Vec<usize> = params[..16]
            .as_chunks::<4>()
            .0
            .iter()
            .map(|chunk| u32::from_le_bytes(*chunk) as usize)
            .collect();
        assert_eq!(offsets, vec![0, 4, 8, 12]);

        let query = &vectors[dim..2 * dim];
        let root = &vectors[..dim];
        let scorer =
            PqScorer::from_params(header, &params, query, BuildMetric::L2Squared, root).unwrap();
        assert_eq!(scorer.m, 3);
        let pairs: Vec<(f32, f32)> = (0..population)
            .map(|index| {
                let exact = ops::l2_sq_f32(query, &vectors[index * dim..(index + 1) * dim]);
                (
                    scorer.score_code(artifact_code(&artifact, index)).unwrap(),
                    exact,
                )
            })
            .collect();
        assert!(pairs.iter().all(|pair| pair.0.is_finite()));
        assert!(pearson(&pairs) > 0.95, "PQ ADC must track exact L2");
        let (nearest, farthest) = nearest_and_farthest(&pairs);
        assert!(
            pairs[nearest].0 < pairs[farthest].0,
            "ADC keeps the nearest below the farthest"
        );
        // The frozen root is scored through its own PQ code, so the units are identical.
        let root_scored = scorer.score_fp32_root(root).unwrap();
        assert_eq!(
            root_scored,
            scorer.score_code(artifact_code(&artifact, 0)).unwrap()
        );
        // The frozen root is row 0, so its cached distance equals that row's code
        // score, never the query row's own score.
        assert_eq!(root_scored, pairs[0].0);
        assert!(matches!(
            scorer.score_code(&[0u8; 2]),
            Err(QuantCorrupt { .. })
        ));
    }

    #[test]
    fn trained_pq_cosine_scores_match_the_cosine_convention() {
        let (population, dim) = (320usize, 16usize);
        let mut vectors = dataset(population, dim, 2.0);
        for vector in vectors.chunks_exact_mut(dim) {
            ops::normalize_f32(vector);
        }
        let artifact = train_and_encode(
            &vectors,
            population,
            dim,
            BuildMetric::CosineNormalized,
            QuantizationMode::Pq,
            13,
            &Cancellation::default(),
        )
        .unwrap()
        .expect("quantized generation");
        artifact.validate().unwrap();
        let params = artifact.param_bytes().unwrap();
        let query = &vectors[dim..2 * dim];
        let scorer = PqScorer::from_params(
            artifact.header(),
            &params,
            query,
            BuildMetric::CosineNormalized,
            &vectors[..dim],
        )
        .unwrap();
        let pairs: Vec<(f32, f32)> = (0..population)
            .map(|index| {
                let exact = ops::ip_dist_f32(query, &vectors[index * dim..(index + 1) * dim]);
                (
                    scorer.score_code(artifact_code(&artifact, index)).unwrap(),
                    exact,
                )
            })
            .collect();
        assert!(pairs.iter().all(|pair| pair.0.is_finite()));
        assert!(
            pearson(&pairs) > 0.9,
            "cosine ADC must track the exact 1 - dot convention, got {}",
            pearson(&pairs)
        );
        let (nearest, farthest) = nearest_and_farthest(&pairs);
        assert!(pairs[nearest].0 < pairs[farthest].0);
        assert!(
            pairs[nearest].0 < 0.5,
            "cosine ADC keeps the nearest close to 0, got {}",
            pairs[nearest].0
        );
    }

    #[test]
    fn reduced_center_pq_rejects_out_of_range_code_bytes() {
        // 7,681D is above both scalar ceilings, so even an explicit pq request
        // resolves to M = 1,921 and a reduced K = population = 2.
        let (population, dim) = (2usize, 7_681usize);
        let vectors = dataset(population, dim, 0.5);
        let artifact = train_and_encode(
            &vectors,
            population,
            dim,
            BuildMetric::L2Squared,
            QuantizationMode::Pq,
            5,
            &Cancellation::default(),
        )
        .unwrap()
        .expect("reduced center generation");
        artifact.validate().unwrap();
        let header = artifact.header();
        assert_eq!(header.effective_kind, EffectiveQuantizer::Pq);
        assert_eq!((header.pq_chunks_m, header.pq_centers_k), (1_921, 2));
        assert_eq!(header.code_stride, 1_921);
        // 1,921-byte codes are wider than half a slab, so one slab holds one row.
        assert_eq!(header.vectors_per_slab, 1);
        assert_eq!(header.code_slabs, 2);
        assert_eq!(artifact.param_rows().len(), 19);
        let params = artifact.param_bytes().unwrap();
        let query = &vectors[..dim];
        let scorer =
            PqScorer::from_params(header, &params, query, BuildMetric::L2Squared, query).unwrap();
        let code = artifact_code(&artifact, 0);
        assert!(scorer.score_code(code).unwrap().is_finite());
        let mut forged = code.to_vec();
        forged[0] = 2;
        assert!(
            scorer.score_code(&forged).is_err(),
            "a code byte outside 0..K must fail closed when K < 256"
        );
        assert!(scorer.score_code(&code[..1_920]).is_err());
        // The direct LUT scores the frozen root through its own PQ code, in the
        // same units as every candidate.
        assert_eq!(
            scorer.score_fp32_root(query).unwrap(),
            scorer.score_code(artifact_code(&artifact, 0)).unwrap()
        );
    }

    /// SQ4 parity: with scale 15 every integer offset from an integer shift is
    /// exactly representable in 4 bits, so only the float32 compensation rounding
    /// remains and the sign/unit convention is isolated from the training error.
    #[test]
    fn sq4_sign_and_units_match_exact_fp32_distances() {
        let dim = 4;
        let shift = [-1.0_f32; 4];
        let representable = |codes: [u8; 4]| -> Vec<f32> {
            codes
                .iter()
                .map(|&code| shift[0] + f32::from(code))
                .collect()
        };
        let query = representable([14, 13, 12, 11]);
        let parallel = representable([14, 13, 12, 11]);
        let opposite = representable([0, 0, 0, 0]);
        let orthogonal = representable([11, 0, 0, 0]);
        let mixed = representable([2, 0, 14, 1]);
        let params = sq8_params(15.0, &shift);
        for metric in [BuildMetric::L2Squared, BuildMetric::CosineNormalized] {
            let header = header_for(QuantizationMode::Sq4, dim, metric, 1);
            assert_eq!(header.effective_kind, EffectiveQuantizer::Sq4);
            assert_eq!(
                header.code_stride as usize,
                dim.div_ceil(2) + usize::from(metric != BuildMetric::L2Squared) * 4
            );
            for (candidate, tolerance) in [
                (&parallel, 1e-4_f32),
                (&opposite, 1e-4),
                (&orthogonal, 1e-4),
                (&mixed, 1e-4),
            ] {
                let scorer =
                    Sq4Scorer::from_params(&header, &params, &query, metric, candidate).unwrap();
                let scored = scorer.score_fp32_root(candidate).unwrap();
                let exact = match metric {
                    BuildMetric::L2Squared => ops::l2_sq_f32(&query, candidate),
                    BuildMetric::CosineNormalized => ops::ip_dist_f32(&query, candidate),
                };
                assert!(
                    (scored - exact).abs() <= tolerance,
                    "{metric:?}: quantized {scored} != exact {exact}"
                );
            }
        }
        // The SQ4 scorer keeps the exact stored stride and rejects any other length.
        let header = header_for(QuantizationMode::Sq4, dim, BuildMetric::L2Squared, 1);
        let scorer =
            Sq4Scorer::from_params(&header, &params, &query, BuildMetric::L2Squared, &query)
                .unwrap();
        // Code 0 decodes to -1 on every axis, so scale / 15 == 1 leaves the exact
        // squared L2 distance 14^2 + 13^2 + 12^2 + 11^2.
        assert_eq!(scorer.score_code(&[0u8; 2]).unwrap(), 630.0);
        assert!(scorer.score_code(&[0u8; 3]).is_err());
        // A tampered scale outside the per-bit-width envelope fails closed.
        for scale in [0.0_f32, f32::INFINITY, f32::NAN, 1.0e-40] {
            let params = sq8_params(scale, &shift);
            let error =
                Sq4Scorer::from_params(&header, &params, &query, BuildMetric::L2Squared, &query)
                    .err()
                    .expect("an out-of-envelope scale must fail closed");
            assert!(
                error.message().contains("float32 numeric envelope"),
                "{error}"
            );
        }
    }

    #[test]
    fn sq4_zero_variance_and_numeric_envelope_use_the_explicit_fallback() {
        let cancellation = Cancellation::default();
        // Identical rows have zero measurable variance: scale 1.0, every code 0.
        let identical = vec![0.5_f32, -0.25, 0.5, -0.25];
        let artifact = train_and_encode(
            &identical,
            2,
            2,
            BuildMetric::L2Squared,
            QuantizationMode::Sq4,
            7,
            &cancellation,
        )
        .unwrap()
        .expect("quantized generation");
        assert_eq!(artifact.header().effective_kind, EffectiveQuantizer::Sq4);
        let params = artifact.param_bytes().unwrap();
        assert_eq!(f32::from_le_bytes(params[0..4].try_into().unwrap()), 1.0);
        for slab in artifact.code_slabs() {
            assert!(slab.iter().all(|&byte| byte == 0));
        }
        // Tiny positive cosine variance makes 15 / scale infinite. SQ4's
        // reciprocal bound is 17x smaller than SQ8's, so the cosine variance has to
        // be an order of magnitude smaller to leave the float32 envelope.
        let tiny = vec![1.0_f32, 0.0, 1.0, 1.0e-39];
        let artifact = train_and_encode(
            &tiny,
            2,
            2,
            BuildMetric::CosineNormalized,
            QuantizationMode::Sq4,
            7,
            &cancellation,
        )
        .unwrap()
        .expect("explicit fallback generation");
        assert_eq!(artifact.header().effective_kind, EffectiveQuantizer::None);
        assert_eq!(artifact.code_row_count(), 1);
        assert_eq!(artifact.header().code_slabs, 0);
        // Extreme L2 magnitude overflows the float32 scale square.
        let extreme = vec![6.0e18_f32, 0.0, -6.0e18, 0.0];
        let artifact = train_and_encode(
            &extreme,
            2,
            2,
            BuildMetric::L2Squared,
            QuantizationMode::Sq4,
            7,
            &cancellation,
        )
        .unwrap()
        .expect("explicit fallback generation");
        assert_eq!(artifact.header().effective_kind, EffectiveQuantizer::None);
        assert_eq!(artifact.code_row_count(), 1);
        artifact.validate().unwrap();
    }

    /// The direct PQ LUT is bit-identical to a from-scratch evaluation of the
    /// stored pivots, and the root is encoded by nearest squared-L2 centroid for
    /// BOTH metrics (matching build-time Chunk::find_closest).
    #[test]
    fn direct_pq_lut_and_root_encoding_match_a_manual_evaluation() {
        let (population, dim) = (300usize, 16usize);
        for metric in [BuildMetric::L2Squared, BuildMetric::CosineNormalized] {
            let mut vectors = dataset(population, dim, 2.0);
            if metric == BuildMetric::CosineNormalized {
                for vector in vectors.chunks_exact_mut(dim) {
                    ops::normalize_f32(vector);
                }
            }
            let artifact = train_and_encode(
                &vectors,
                population,
                dim,
                metric,
                QuantizationMode::Pq,
                31,
                &Cancellation::default(),
            )
            .unwrap()
            .expect("pq generation");
            let header = artifact.header();
            let params = artifact.param_bytes().unwrap();
            let (offsets, pivots) = pq_param_bytes(header, &params).unwrap();
            let m = header.pq_chunks_m as usize;
            let k = header.pq_centers_k as usize;
            let query = &vectors[dim..2 * dim];
            let root = &vectors[..dim];
            let scorer = PqScorer::from_params(header, &params, query, metric, root).unwrap();
            for chunk in 0..m {
                let (start, end) = (offsets[chunk], offsets[chunk + 1]);
                for center in 0..k {
                    let pivot = &pivots[center * dim + start..center * dim + end];
                    let expected: f32 = match metric {
                        BuildMetric::L2Squared => {
                            diskann_vector::distance::SquaredL2::evaluate(&query[start..end], pivot)
                        }
                        BuildMetric::CosineNormalized => {
                            diskann_vector::distance::InnerProduct::evaluate(
                                &query[start..end],
                                pivot,
                            )
                        }
                    };
                    assert_eq!(
                        scorer.lut[chunk * k + center].to_bits(),
                        expected.to_bits(),
                        "{metric:?} chunk {chunk} center {center}"
                    );
                }
            }
            // Nearest squared-L2 centroid root encoding, recomputed by hand.
            let mut root_code = vec![0u8; m];
            for chunk in 0..m {
                let (start, end) = (offsets[chunk], offsets[chunk + 1]);
                let mut best = f32::INFINITY;
                let mut best_center = 0usize;
                for center in 0..k {
                    let pivot = &pivots[center * dim + start..center * dim + end];
                    let squared =
                        diskann_vector::distance::SquaredL2::evaluate(&root[start..end], pivot);
                    if squared < best {
                        best = squared;
                        best_center = center;
                    }
                }
                root_code[chunk] = u8::try_from(best_center).unwrap();
            }
            assert_eq!(
                scorer.score_fp32_root(root).unwrap(),
                scorer.score_code(&root_code).unwrap()
            );
        }
    }

    #[test]
    fn cancellation_is_terminal_before_any_quantizer_work() {
        for mode in [QuantizationMode::Auto, QuantizationMode::Pq] {
            let cancellation = Cancellation::default();
            cancellation.cancel();
            let vectors = dataset(4, 8, 1.0);
            assert!(matches!(
                train_and_encode(
                    &vectors,
                    4,
                    8,
                    BuildMetric::L2Squared,
                    mode,
                    3,
                    &cancellation
                ),
                Err(BuildError::Cancelled)
            ));
        }
        // A policy that writes no codes never touches the quantizer at all.
        let cancelled = Cancellation::default();
        cancelled.cancel();
        assert!(train_and_encode(
            &dataset(4, 8, 1.0),
            4,
            8,
            BuildMetric::L2Squared,
            QuantizationMode::None,
            3,
            &cancelled
        )
        .unwrap()
        .is_none());
        // A mismatched input length is rejected before training.
        assert!(matches!(
            train_and_encode(
                &dataset(4, 8, 1.0),
                3,
                8,
                BuildMetric::L2Squared,
                QuantizationMode::Auto,
                3,
                &Cancellation::default()
            ),
            Err(BuildError::InvalidInput(_))
        ));
    }

    #[test]
    fn quantizer_bounds_and_setup_peaks_are_consistent() {
        let pq = plan(QuantizationMode::Pq, 768, BuildMetric::L2Squared, 10_000);
        assert_eq!(pq.effective, EffectiveQuantizer::Pq);
        let header = pq.header(0, 0);
        let retained = pq.artifact_retained_upper_bytes().unwrap();
        assert!(retained >= pq.max_code_row_count as usize * SLAB_MAX_BYTES);
        let peak = pq_setup_peak_bytes(&header, 100).unwrap();
        // v5/v6 direct LUT: param chunks + decoded pivots + decoded offsets +
        // root scratch (dim*4 + code_stride) + M*K LUT + 64 + top-R + 16 KiB.
        let expected = 787_204
            + 4 * 768 * 256
            + 193 * size_of::<usize>()
            + (4 * 768 + 192)
            + (4 * 192 * 256 + 64)
            + 101 * 2 * size_of::<(f32, u32)>()
            + 16 * 1024;
        assert_eq!(peak, expected);
        assert!(peak > 787_204 + 4 * 768 * 256);
        // The build-side workspace covers every temporary of the same plan.
        let workspace = pq.encode_workspace_bytes().unwrap();
        assert!(workspace > 256 * 192 + 787_204);
        assert!(workspace < 32 * 1024 * 1024);

        let sq8 = plan(QuantizationMode::Auto, 128, BuildMetric::L2Squared, 10_000);
        let sq8_header = sq8.header(0, 0);
        let sq8_peak = sq_setup_peak_bytes(&sq8_header, 100).unwrap();
        // param chunks + decoded shift (dim*4) + root scratch (dim*4 + stride) +
        // retained scorer (stride + 64) + top-R + 16 KiB.
        assert_eq!(
            sq8_peak,
            520 + 512 + (512 + 128) + (128 + 64) + 101 * 2 * size_of::<(f32, u32)>() + 16 * 1024
        );
        assert_eq!(
            sq_setup_peak_bytes(&sq8_header, 100),
            setup_peak_bytes(&sq8_header, 100)
        );
        // SQ4 retains one packed code per two dimensions, so its peak is smaller.
        let sq4 = plan(QuantizationMode::Sq4, 768, BuildMetric::L2Squared, 10_000);
        let sq4_header = sq4.header(0, 0);
        assert_eq!((sq4.code_stride, sq4.vectors_per_slab), (384, 10));
        assert_eq!((sq4.param_total_bytes, sq4.param_chunks), (3_080, 1));
        assert_eq!(
            sq_setup_peak_bytes(&sq4_header, 30).unwrap(),
            3_080 + 3_072 + (3_072 + 384) + (384 + 64) + 31 * 2 * 8 + 16 * 1024
        );
        assert!(sq8.encode_workspace_bytes().unwrap() < 4 * 1024 * 1024);
        assert_eq!(
            plan(QuantizationMode::None, 768, BuildMetric::L2Squared, 10)
                .artifact_retained_upper_bytes()
                .unwrap(),
            0
        );
        assert_eq!(
            plan(QuantizationMode::None, 768, BuildMetric::L2Squared, 10)
                .encode_workspace_bytes()
                .unwrap(),
            0
        );
    }

    #[test]
    fn artifact_validation_rejects_parameter_slab_and_row_tampering() {
        let (population, dim) = (64usize, 5usize);
        let vectors = dataset(population, dim, 1.5);
        let build = || {
            train_and_encode(
                &vectors,
                population,
                dim,
                BuildMetric::L2Squared,
                QuantizationMode::Auto,
                17,
                &Cancellation::default(),
            )
            .unwrap()
            .expect("quantized generation")
        };
        let good = build();
        good.validate().unwrap();
        assert_eq!(good.rows.len(), 3);

        let mut parameter_flip = build();
        parameter_flip.rows[1][0] ^= 0x01;
        assert!(matches!(
            parameter_flip.validate(),
            Err(BuildError::InvalidTopology(message)) if message.contains("parameter")
        ));

        // A same-length code rewrite inside a structurally valid slab is a
        // recall-only edit under D10: the tagless layout has no per-slab checksum,
        // so only the SHA-256 topology digest (build/import/validate) catches it.
        // The local structural validation therefore still accepts the artifact.
        let mut slab_flip = build();
        slab_flip.rows[2][1] ^= 0x01;
        slab_flip.validate().unwrap();

        let mut header_flip = build();
        header_flip.rows[0][6] ^= 0x01;
        assert!(header_flip.validate().is_err());

        let mut missing_slab = build();
        missing_slab.rows.pop();
        assert!(missing_slab.validate().is_err());

        let mut forged_length = build();
        forged_length.rows[2].pop();
        assert!(forged_length.validate().is_err());

        // Slabs are addressed by slab_id, so swapping two equal-length rows is a
        // structurally valid (recall-only) edit at this layer; a swap that changes
        // any row's length still fails the exact-length check.
        let mut swapped = build();
        if swapped.rows.len() > 3 {
            swapped.rows.swap(2, 3);
            assert!(swapped.validate().is_ok());
        }
    }

    #[test]
    fn auto_policy_trains_pq_above_the_dimension_threshold() {
        // Auto keeps SQ8 up to 256 dimensions and switches to SQ4 above it.
        let (population, dim) = (300usize, 400usize);
        let vectors = dataset(population, dim, 2.0);
        let auto = train_and_encode(
            &vectors,
            population,
            dim,
            BuildMetric::L2Squared,
            QuantizationMode::Auto,
            21,
            &Cancellation::default(),
        )
        .unwrap()
        .expect("auto sq4 generation");
        auto.validate().unwrap();
        assert_eq!(auto.header().effective_kind, EffectiveQuantizer::Sq4);
        assert_eq!(auto.header().code_stride, 200);
        let artifact = train_and_encode(
            &vectors,
            population,
            dim,
            BuildMetric::L2Squared,
            QuantizationMode::Pq,
            21,
            &Cancellation::default(),
        )
        .unwrap()
        .expect("explicit pq generation");
        artifact.validate().unwrap();
        let header = artifact.header();
        assert_eq!(header.effective_kind, EffectiveQuantizer::Pq);
        assert_eq!((header.pq_chunks_m, header.pq_centers_k), (100, 256));
        assert_eq!((header.vectors_per_slab, header.code_slabs), (38, 8));
        assert_eq!(
            (header.param_total_bytes, header.param_chunks),
            (410_004, 107)
        );
        assert_eq!(artifact.code_row_count(), 1 + 107 + 8);
        assert_eq!(artifact.param_rows().len(), 107);
        let params = artifact.param_bytes().unwrap();
        let query = &vectors[..dim];
        let scorer =
            PqScorer::from_params(header, &params, query, BuildMetric::L2Squared, query).unwrap();
        assert!(scorer
            .score_code(artifact_code(&artifact, 0))
            .unwrap()
            .is_finite());
        assert!(scorer.score_fp32_root(query).unwrap().is_finite());
    }

    // ---------------------------------------------------------------------------
    // Phase 3 T1: CachedQuantParams and QuantScorer::from_cached
    // ---------------------------------------------------------------------------

    /// One fabricated, structurally valid PQ parameter block: m + 1 chunk offsets
    /// that span the dimension, then the flat k * dim pivot table.
    fn pq_params(dim: usize, m: usize, k: usize, pivot_scale: f32) -> Vec<u8> {
        assert_eq!(dim % m, 0, "the test fixture needs evenly sized PQ chunks");
        let mut params = Vec::new();
        for chunk in 0..=m {
            let offset = u32::try_from(chunk * dim / m).unwrap();
            params.extend_from_slice(&offset.to_le_bytes());
        }
        for center in 0..k {
            for index in 0..dim {
                let unit = ((center * 37 + index * 11) % 97) as f32 / 97.0 - 0.5;
                params.extend_from_slice(&(unit * pivot_scale).to_le_bytes());
            }
        }
        params
    }

    /// Structurally valid stored codes for one header: arbitrary packed offsets plus
    /// a finite cosine compensation wherever the layout carries one.
    fn candidate_codes(header: &CodeHeader) -> Vec<Vec<u8>> {
        let stride = header.code_stride as usize;
        let code_bytes = match header.effective_kind {
            EffectiveQuantizer::Sq8 => header.dim as usize,
            EffectiveQuantizer::Sq4 => (header.dim as usize).div_ceil(2),
            EffectiveQuantizer::Pq => header.pq_chunks_m as usize,
            EffectiveQuantizer::None => 0,
        };
        let mut codes = Vec::new();
        for seed in [0u8, 1, 17, 200] {
            let mut code = vec![0u8; stride];
            for (index, byte) in code[..code_bytes].iter_mut().enumerate() {
                *byte = seed
                    .wrapping_add(index as u8)
                    .wrapping_mul(29)
                    .wrapping_add(3);
            }
            if stride > code_bytes {
                code[code_bytes..code_bytes + 4]
                    .copy_from_slice(&(0.375_f32 + f32::from(seed) * 0.01).to_le_bytes());
            }
            codes.push(code);
        }
        codes
    }

    /// The cached-parameter route must be bit-identical to the stored-parameter
    /// route for the frozen root and for every candidate code.
    fn assert_cached_matches(
        header: &CodeHeader,
        params: &[u8],
        metric: BuildMetric,
        root: &[f32],
        query: &[f32],
    ) {
        let stored = QuantScorer::from_params(header, params, query, metric, root).unwrap();
        let cached = CachedQuantParams::from_params(header, params, metric, root).unwrap();
        assert_eq!(cached.header(), header);
        let (from_cached, root_distance) = QuantScorer::from_cached(&cached, query).unwrap();
        let stored_root = stored.score_fp32_root(root).unwrap();
        assert_eq!(
            root_distance.to_bits(),
            stored_root.to_bits(),
            "{:?} {metric:?}: cached root distance diverged",
            header.effective_kind
        );
        assert_eq!(
            from_cached.score_fp32_root(root).unwrap().to_bits(),
            stored_root.to_bits()
        );
        for code in candidate_codes(header) {
            assert_eq!(
                from_cached.score_code(&code).unwrap().to_bits(),
                stored.score_code(&code).unwrap().to_bits(),
                "{:?} {metric:?}: cached score diverged",
                header.effective_kind
            );
        }
    }

    #[test]
    fn cached_params_match_from_params_bit_for_bit() {
        for metric in [BuildMetric::L2Squared, BuildMetric::CosineNormalized] {
            // SQ8 and SQ4 share one parameter block layout, so one fixture builder
            // exercises both bit widths.
            for (mode, dim) in [
                (QuantizationMode::Sq8, 16usize),
                (QuantizationMode::Sq4, 12usize),
            ] {
                let shift: Vec<f32> = (0..dim).map(|index| (index as f32 - 7.0) * 0.125).collect();
                let params = sq8_params(7.5, &shift);
                let header = header_for(mode, dim, metric, 1);
                let root: Vec<f32> = (0..dim)
                    .map(|index| ((index * 13) % 19) as f32 / 19.0 - 0.5)
                    .collect();
                let query: Vec<f32> = (0..dim)
                    .map(|index| ((index * 7) % 23) as f32 / 23.0 - 0.5)
                    .collect();
                assert_cached_matches(&header, &params, metric, &root, &query);
            }

            let dim = 16usize;
            let header = header_for(QuantizationMode::Pq, dim, metric, 300);
            assert_eq!(header.effective_kind, EffectiveQuantizer::Pq);
            let params = pq_params(
                dim,
                header.pq_chunks_m as usize,
                header.pq_centers_k as usize,
                1.5,
            );
            let root: Vec<f32> = (0..dim)
                .map(|index| ((index * 5) % 17) as f32 / 17.0 - 0.5)
                .collect();
            let query: Vec<f32> = (0..dim)
                .map(|index| ((index * 11) % 13) as f32 / 13.0 - 0.5)
                .collect();
            assert_cached_matches(&header, &params, metric, &root, &query);
        }
    }

    #[test]
    fn cached_param_byte_accounting_is_conservative() {
        for metric in [BuildMetric::L2Squared, BuildMetric::CosineNormalized] {
            let mut cases: Vec<(CodeHeader, Vec<u8>, Vec<f32>)> = Vec::new();

            let dim = 16usize;
            let shift: Vec<f32> = (0..dim).map(|index| (index as f32 - 7.0) * 0.25).collect();
            let root: Vec<f32> = (0..dim).map(|index| index as f32 * 0.25).collect();
            cases.push((
                header_for(QuantizationMode::Sq8, dim, metric, 1),
                sq8_params(6.0, &shift),
                root.clone(),
            ));

            let sq4_dim = 12usize;
            let shift4: Vec<f32> = (0..sq4_dim)
                .map(|index| (index as f32 - 5.0) * 0.25)
                .collect();
            let root4: Vec<f32> = (0..sq4_dim).map(|index| index as f32 * 0.25).collect();
            cases.push((
                header_for(QuantizationMode::Sq4, sq4_dim, metric, 1),
                sq8_params(6.0, &shift4),
                root4,
            ));

            let pq_header = header_for(QuantizationMode::Pq, dim, metric, 300);
            cases.push((
                pq_header,
                pq_params(
                    dim,
                    pq_header.pq_chunks_m as usize,
                    pq_header.pq_centers_k as usize,
                    1.25,
                ),
                root,
            ));

            for (header, params, root) in cases {
                let cached =
                    CachedQuantParams::from_params(&header, &params, metric, &root).unwrap();
                let estimate = CachedQuantParams::estimated_base_bytes(&header).unwrap();
                let retained = cached.retained_bytes();
                assert!(
                    estimate >= retained,
                    "{:?} {metric:?}: estimate {estimate} < retained {retained}",
                    header.effective_kind
                );
                assert!(retained >= size_of::<CachedQuantParams>());
                for r_cap in [1usize, 10, 100] {
                    let peak = CachedQuantParams::build_peak_bytes(&header, r_cap).unwrap();
                    let setup = setup_peak_bytes(&header, r_cap).unwrap();
                    assert!(
                        peak >= setup,
                        "{:?}: build peak {peak} < setup peak {setup}",
                        header.effective_kind
                    );
                }
            }
        }

        // A header that stores no quantizer has no cached parameters and no build
        // peak beyond Format 6's own.
        let none = *QuantizedArtifact::overflow_fallback(2, 3, BuildMetric::L2Squared).header();
        assert!(CachedQuantParams::estimated_base_bytes(&none).is_err());
        assert_eq!(setup_peak_bytes(&none, 10).unwrap(), usize::MAX);
        assert_eq!(
            CachedQuantParams::build_peak_bytes(&none, 10).unwrap(),
            usize::MAX
        );
    }

    #[test]
    fn cached_params_reject_corrupt_parameters_and_bad_roots() {
        let dim = 16usize;
        let metric = BuildMetric::L2Squared;
        let shift = vec![0.0f32; dim];
        let params = sq8_params(4.0, &shift);
        let root = vec![0.25f32; dim];
        let header = header_for(QuantizationMode::Sq8, dim, metric, 1);
        CachedQuantParams::from_params(&header, &params, metric, &root).unwrap();

        // No quantizer at all: there are no cached parameters to build.
        let none = *QuantizedArtifact::overflow_fallback(2, 3, metric).header();
        assert!(CachedQuantParams::from_params(&none, &params, metric, &root).is_err());

        // Header metric versus table metric.
        assert!(CachedQuantParams::from_params(
            &header,
            &params,
            BuildMetric::CosineNormalized,
            &root
        )
        .is_err());

        // Root dimension, NaN root and infinite root.
        assert!(
            CachedQuantParams::from_params(&header, &params, metric, &root[..dim - 1]).is_err()
        );
        let mut non_finite = root.clone();
        non_finite[0] = f32::NAN;
        assert!(CachedQuantParams::from_params(&header, &params, metric, &non_finite).is_err());
        non_finite[0] = f32::INFINITY;
        assert!(CachedQuantParams::from_params(&header, &params, metric, &non_finite).is_err());

        // Truncated and extended parameter blocks.
        assert!(CachedQuantParams::from_params(
            &header,
            &params[..params.len() - 4],
            metric,
            &root
        )
        .is_err());
        let mut extended = params.clone();
        extended.push(0);
        assert!(CachedQuantParams::from_params(&header, &extended, metric, &root).is_err());

        // A non-finite stored shift coefficient.
        let mut nan_shift = params.clone();
        nan_shift[8..12].copy_from_slice(&f32::NAN.to_le_bytes());
        assert!(CachedQuantParams::from_params(&header, &nan_shift, metric, &root).is_err());

        // The per-bit-width reciprocal guard: both a vanishing and a huge scale.
        for scale in [1.0e-40_f32, 1.0e30_f32] {
            let guarded = sq8_params(scale, &shift);
            assert!(
                CachedQuantParams::from_params(&header, &guarded, metric, &root).is_err(),
                "scale {scale} must be rejected"
            );
        }

        // A tampered code stride no longer matches the header geometry.
        let mut bad_stride = header;
        bad_stride.code_stride += 1;
        assert!(CachedQuantParams::from_params(&bad_stride, &params, metric, &root).is_err());

        // PQ parameter corruption.
        let pq_header = header_for(QuantizationMode::Pq, dim, metric, 300);
        let (m, k) = (
            pq_header.pq_chunks_m as usize,
            pq_header.pq_centers_k as usize,
        );
        let pq = pq_params(dim, m, k, 1.5);
        let pq_root = vec![0.5f32; dim];
        CachedQuantParams::from_params(&pq_header, &pq, metric, &pq_root).unwrap();
        assert!(
            CachedQuantParams::from_params(&pq_header, &pq[..pq.len() - 4], metric, &pq_root)
                .is_err()
        );
        let mut nan_pivot = pq.clone();
        let first_pivot = 4 * (m + 1);
        nan_pivot[first_pivot..first_pivot + 4].copy_from_slice(&f32::NAN.to_le_bytes());
        assert!(CachedQuantParams::from_params(&pq_header, &nan_pivot, metric, &pq_root).is_err());
        let mut shifted_offsets = pq.clone();
        shifted_offsets[0..4].copy_from_slice(&1u32.to_le_bytes());
        assert!(
            CachedQuantParams::from_params(&pq_header, &shifted_offsets, metric, &pq_root).is_err()
        );
        let mut flat_offsets = pq.clone();
        flat_offsets[4..8].copy_from_slice(&0u32.to_le_bytes());
        assert!(
            CachedQuantParams::from_params(&pq_header, &flat_offsets, metric, &pq_root).is_err()
        );
        assert!(CachedQuantParams::from_params(
            &pq_header,
            &pq,
            BuildMetric::CosineNormalized,
            &pq_root
        )
        .is_err());
        // A PQ root of the wrong dimension.
        assert!(
            CachedQuantParams::from_params(&pq_header, &pq, metric, &pq_root[..dim - 1]).is_err()
        );
    }

    #[test]
    fn cached_scorer_rejects_invalid_queries_and_mismatched_params() {
        let dim = 16usize;
        let metric = BuildMetric::L2Squared;
        let shift = vec![0.0f32; dim];
        let params = sq8_params(4.0, &shift);
        let root = vec![0.25f32; dim];
        let query = vec![0.5f32; dim];
        let header = header_for(QuantizationMode::Sq8, dim, metric, 1);
        let cached = CachedQuantParams::from_params(&header, &params, metric, &root).unwrap();
        QuantScorer::from_cached(&cached, &query).unwrap();

        // Query dimension and finiteness.
        assert!(QuantScorer::from_cached(&cached, &query[..dim - 1]).is_err());
        let mut bad_query = query.clone();
        bad_query[2] = f32::NAN;
        assert!(QuantScorer::from_cached(&cached, &bad_query).is_err());
        bad_query[2] = f32::INFINITY;
        assert!(QuantScorer::from_cached(&cached, &bad_query).is_err());

        // A scalar scorer cannot be built from the other bit width or the PQ layout.
        assert!(ScalarScorer::from_cached(&cached, &query, 4).is_err());
        let pq_header = header_for(QuantizationMode::Pq, dim, metric, 300);
        let pq = pq_params(
            dim,
            pq_header.pq_chunks_m as usize,
            pq_header.pq_centers_k as usize,
            1.5,
        );
        let pq_cached = CachedQuantParams::from_params(&pq_header, &pq, metric, &root).unwrap();
        assert!(ScalarScorer::from_cached(&pq_cached, &query, 8).is_err());
        assert!(PqScorer::from_cached(&cached, &query).is_err());

        // Corrupt cached payloads fail closed when the per-query scorer is built.
        let CachedQuantParams::Pq {
            header: pq_header,
            metric: pq_metric,
            offsets,
            pivots,
            root_code,
        } = pq_cached
        else {
            panic!("expected cached PQ parameters");
        };
        let mut short_root = root_code.clone();
        short_root.pop();
        let broken = CachedQuantParams::Pq {
            header: pq_header,
            metric: pq_metric,
            offsets: offsets.clone(),
            pivots: pivots.clone(),
            root_code: short_root,
        };
        assert!(QuantScorer::from_cached(&broken, &query).is_err());

        let mut nan_pivots = pivots;
        nan_pivots[0] = f32::NAN;
        let broken = CachedQuantParams::Pq {
            header: pq_header,
            metric: pq_metric,
            offsets,
            pivots: nan_pivots,
            root_code,
        };
        assert!(QuantScorer::from_cached(&broken, &query).is_err());

        // A stored cosine compensation that is not finite is corruption.
        let cosine_header =
            header_for(QuantizationMode::Sq8, dim, BuildMetric::CosineNormalized, 1);
        let cosine_cached = CachedQuantParams::from_params(
            &cosine_header,
            &params,
            BuildMetric::CosineNormalized,
            &root,
        )
        .unwrap();
        QuantScorer::from_cached(&cosine_cached, &query).unwrap();
        let CachedQuantParams::Sq {
            header: sq_header,
            metric: sq_metric,
            nbits,
            code_bytes,
            scale_squared,
            shift_square_norm,
            l2_scale,
            quantizer,
            root_codes,
        } = cosine_cached
        else {
            panic!("expected cached SQ parameters");
        };
        let mut non_finite_roots = root_codes;
        non_finite_roots[code_bytes..code_bytes + 4].copy_from_slice(&f32::NAN.to_le_bytes());
        let broken = CachedQuantParams::Sq {
            header: sq_header,
            metric: sq_metric,
            nbits,
            code_bytes,
            scale_squared,
            shift_square_norm,
            l2_scale,
            quantizer,
            root_codes: non_finite_roots,
        };
        assert!(QuantScorer::from_cached(&broken, &query).is_err());
    }

    #[test]
    fn slab_direct_encoding_is_byte_identical_to_a_flat_buffer_across_a_seam() {
        // dim 24 gives PQ m=6 and 640 rows per slab; batches of 256 therefore cross
        // the 640-row seam (512..767) instead of ending exactly on it. SQ8/SQ4 use
        // the same dimension and also have a non-multiple seam (160 and 320 rows).
        let population = 1_100usize;
        let dim = 24usize;
        let vectors = dataset(population, dim, 1.0);
        for mode in [
            QuantizationMode::Sq8,
            QuantizationMode::Sq4,
            QuantizationMode::Pq,
        ] {
            let artifact = train_and_encode(
                &vectors,
                population,
                dim,
                BuildMetric::L2Squared,
                mode,
                23,
                &Cancellation::default(),
            )
            .unwrap()
            .expect("quantized generation");
            let header = artifact.header();
            let stride = header.code_stride as usize;
            let per_slab = header.vectors_per_slab as usize;
            let expected_slabs = population.div_ceil(per_slab);
            assert_ne!(per_slab % PQ_BATCH_ROWS, 0, "{mode:?}");
            assert!(per_slab < population, "{mode:?}");
            assert_eq!(artifact.code_slabs().len(), expected_slabs, "{mode:?}");
            for (index, slab) in artifact.code_slabs().iter().enumerate() {
                let first = index * per_slab;
                let count = (population - first).min(per_slab);
                assert_eq!(slab.len(), count * stride, "{mode:?} slab {index}");
                assert!(slab.len() <= SLAB_DATA_MAX, "{mode:?} slab {index}");
            }
            let last_count = population - (expected_slabs - 1) * per_slab;
            assert_eq!(
                artifact.code_slabs().last().unwrap().len(),
                last_count * stride,
                "{mode:?} partial final slab"
            );
            let reference = reference_flat_slabs(&artifact, &vectors, population, dim);
            assert_eq!(
                artifact.code_slabs(),
                reference.as_slice(),
                "{mode:?} slab payloads differ from the flat-buffer reference"
            );
            artifact.validate().unwrap();
        }
    }

    #[test]
    fn small_n_pq_batch_allocation_equals_the_admitted_encode_charge() {
        let population = 3usize;
        let dim = 8_000usize;
        let pq = plan(
            QuantizationMode::Auto,
            dim,
            BuildMetric::L2Squared,
            population as u64,
        );
        assert_eq!(pq.effective, EffectiveQuantizer::Pq);
        let m = pq.pq_chunks_m as usize;
        let batch = pq_batch_bytes(&pq).unwrap();
        assert_eq!(batch, population * m);
        assert!(batch < PQ_BATCH_ROWS * m);
        // The admitted workspace charges this exact batch once, alongside the other
        // documented members (parameter block, sample, pivots, transposed blocks, ADC
        // scratch, offsets).
        let expected = pq.param_total_bytes as usize
            + batch
            + population * dim * 4
            + pq.pq_centers_k as usize * dim * 4
            + dim * 16 * 4
            + m * pq.pq_centers_k as usize * 4
            + m * PQ_BATCH_ROWS
            + (m + 1) * size_of::<usize>();
        assert_eq!(pq.encode_workspace_bytes().unwrap(), expected);
        let vectors = dataset(population, dim, 1.0);
        let artifact = train_and_encode(
            &vectors,
            population,
            dim,
            BuildMetric::L2Squared,
            QuantizationMode::Auto,
            17,
            &Cancellation::default(),
        )
        .unwrap()
        .expect("quantized generation");
        artifact.validate().unwrap();
        assert_eq!(artifact.header().effective_kind, EffectiveQuantizer::Pq);
        assert_eq!(last_pq_batch_bytes(), batch);
    }
}
