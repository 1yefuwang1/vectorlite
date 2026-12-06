//! Parsing of the HNSW index-options string, e.g.
//! `hnsw(max_elements=1000, M=16)`.

#[derive(Clone, Debug)]
pub struct IndexOptions {
    pub max_elements: usize,
    pub m: usize,
    pub ef_construction: usize,
    pub random_seed: usize,
    pub allow_replace_deleted: bool,
}

impl Default for IndexOptions {
    fn default() -> Self {
        IndexOptions {
            max_elements: 0,
            m: 16,
            ef_construction: 200,
            random_seed: 100,
            allow_replace_deleted: true,
        }
    }
}

/// Backend selection preserves the original HNSW parser and configuration.
#[derive(Clone, Debug)]
pub enum BackendOptions {
    Hnsw(IndexOptions),
    Diskann(DiskAnnOptions),
}

impl BackendOptions {
    pub fn parse(input: &str) -> Result<Self, String> {
        if input.trim().starts_with("diskann(") {
            DiskAnnOptions::parse(input).map(Self::Diskann)
        } else {
            IndexOptions::parse(input).map(Self::Hnsw)
        }
    }
}

/// Largest quantized payload one `diskann_generation_codes` slab row carries.
///
/// 3,840 B never spills to overflow pages on a 4 KiB SQLite page and always fits
/// one `StepOptions { max_bytes: 65_536 }` import/validation step.
pub const SLAB_MAX_BYTES: usize = 3840;

/// The per-slab checksum tag stored ahead of each code slab's bytes.
///
/// The v2-tagless layout stores raw packed codes only: full cryptographic
/// integrity of every code byte is enforced by the SHA-256 topology digest at
/// build/import/validation time, and query-time reads verify the exact expected
/// slab length instead of a per-slab tag.
pub const SLAB_TAG_BYTES: usize = 0;

/// Maximum SQ8/SQ4/PQ code bytes in one slab.
pub const SLAB_DATA_MAX: usize = SLAB_MAX_BYTES - SLAB_TAG_BYTES;

/// SQ8/SQ4 cosine codes append one `f32` distance-compensation value per vector.
pub const SQ8_COSINE_COMPENSATION_BYTES: usize = 4;

/// Largest vector dimension an SQ8 L2 code payload can hold.
pub const SQ8_MAX_DIM_L2: usize = SLAB_DATA_MAX;

/// Largest vector dimension an SQ8 cosine code payload can hold.
pub const SQ8_MAX_DIM_COSINE: usize = SLAB_DATA_MAX - SQ8_COSINE_COMPENSATION_BYTES;

/// Largest vector dimension an SQ4 L2 code payload can hold.
///
/// SQ4 stores two dimensions per byte, so one slab carries twice the SQ8 range.
pub const SQ4_MAX_DIM_L2: usize = SLAB_DATA_MAX * 2;

/// Largest vector dimension an SQ4 cosine code payload can hold.
pub const SQ4_MAX_DIM_COSINE: usize = (SLAB_DATA_MAX - SQ8_COSINE_COMPENSATION_BYTES) * 2;

/// Smallest logical degree `diskann(degree=...)` accepts.
pub const MIN_DEGREE: usize = 2;

/// Largest logical degree `diskann(degree=...)` accepts.
pub const MAX_DEGREE: usize = 10_000;

/// Bit pattern of the smallest accepted `alpha` (`1.0f32`).
///
/// Persisted build parameters keep `alpha` as its raw `u32` bit pattern, so a
/// persisted value is range-checked against these exact inclusive bounds
/// instead of going through a lossy decimal round-trip.
pub const MIN_ALPHA_BITS: u32 = 1.0f32.to_bits();

/// Bit pattern of the largest accepted `alpha` (`f32::MAX`).
pub const MAX_ALPHA_BITS: u32 = f32::MAX.to_bits();

/// Physical adjacency slots DiskANN reserves for one logical degree.
///
/// Pruning keeps up to `1.3 * degree` neighbours per node, so every persisted
/// adjacency blob and every query-side length bound is sized by this value
/// rather than by `degree` itself.
pub fn physical_degree(degree: usize) -> usize {
    (degree as f32 * 1.3) as usize
}

/// Largest adjacency blob one `diskann_graph_nodes` row may hold.
///
/// Exactly `physical_degree(MAX_DEGREE) * 4` (`13_000 * 4`), which is also the
/// DDL `CHECK` cap; per-generation bounds are enforced separately in Rust.
pub const MAX_ADJACENCY_BYTES: usize = 52_000;

/// Quantized navigation-code policy for one DiskANN index.
///
/// `Auto` keeps exact FP32 rerank authoritative for every returned row while
/// shrinking the traversal payload; `None` traverses with exact canonical FP32
/// vectors and writes no code slabs at all.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum QuantizationMode {
    #[default]
    Auto,
    None,
    Sq8,
    Sq4,
    Pq,
}

impl QuantizationMode {
    /// The spelling accepted by `diskann(..., quantization=...)` and reported by
    /// `codec::descriptor`.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::None => "none",
            Self::Sq8 => "sq8",
            Self::Sq4 => "sq4",
            Self::Pq => "pq",
        }
    }

    /// Parses exactly the five canonical spellings; no aliases are accepted.
    pub fn parse(value: &str) -> Option<Self> {
        match value {
            "auto" => Some(Self::Auto),
            "none" => Some(Self::None),
            "sq8" => Some(Self::Sq8),
            "sq4" => Some(Self::Sq4),
            "pq" => Some(Self::Pq),
            _ => None,
        }
    }

    /// The persisted build-config tag for this mode.
    ///
    /// `Auto=0 ..= Pq=4` is the domain stored in the Format-7 build-parameter
    /// column of `diskann_generations` and `diskann_jobs`. It is **not**
    /// `diskann_quant::EffectiveQuantizer::tag`, which numbers the *resolved*
    /// code layout as `None=0, Sq8=1, Pq=2, Sq4=3`. The two domains overlap
    /// numerically and must never be converted into one another implicitly:
    /// a persisted config tag records what the user asked for, while an
    /// effective tag records what a particular generation actually stored.
    pub fn tag(self) -> u8 {
        match self {
            Self::Auto => 0,
            Self::None => 1,
            Self::Sq8 => 2,
            Self::Sq4 => 3,
            Self::Pq => 4,
        }
    }

    /// Resolves a persisted build-config tag; `None` for any unknown value.
    ///
    /// See [`Self::tag`] for why this domain is separate from
    /// `diskann_quant::EffectiveQuantizer::tag`.
    pub fn from_tag(tag: u8) -> Option<Self> {
        match tag {
            0 => Some(Self::Auto),
            1 => Some(Self::None),
            2 => Some(Self::Sq8),
            3 => Some(Self::Sq4),
            4 => Some(Self::Pq),
            _ => None,
        }
    }

    /// Largest dimension this mode accepts a fixed-stride scalar code payload for.
    ///
    /// Only `Sq8` and `Sq4` have a fixed code stride (`dim`/`dim + 4` and
    /// `dim.div_ceil(2)`/`dim.div_ceil(2) + 4` because of the compensation
    /// `f32`); `Auto`/`Pq` choose their geometry from the population, and
    /// `None` writes no codes.
    pub fn max_dim(self, cosine: bool) -> Option<usize> {
        match self {
            Self::Sq8 => Some(if cosine {
                SQ8_MAX_DIM_COSINE
            } else {
                SQ8_MAX_DIM_L2
            }),
            Self::Sq4 => Some(if cosine {
                SQ4_MAX_DIM_COSINE
            } else {
                SQ4_MAX_DIM_L2
            }),
            Self::Auto | Self::None | Self::Pq => None,
        }
    }
}

/// DiskANN settings bound working memory independently of the stored row count.
#[derive(Clone, Debug, PartialEq)]
pub struct DiskAnnOptions {
    pub degree: usize,
    pub build_list_size: usize,
    pub search_list_size: usize,
    pub alpha: f32,
    pub cache_bytes: usize,
    pub max_visits: usize,
    pub quantization: QuantizationMode,
}

impl Default for DiskAnnOptions {
    fn default() -> Self {
        Self {
            degree: 32,
            build_list_size: 100,
            search_list_size: 64,
            alpha: 1.2,
            cache_bytes: 64 * 1024 * 1024,
            max_visits: 65_536,
            quantization: QuantizationMode::Auto,
        }
    }
}

impl DiskAnnOptions {
    pub fn parse(input: &str) -> Result<Self, String> {
        let inner = input
            .trim()
            .strip_prefix("diskann(")
            .and_then(|s| s.strip_suffix(')'))
            .ok_or_else(|| {
                "Invalid DiskANN options; expected diskann(key=value, ...)".to_owned()
            })?;
        let mut options = Self::default();
        let mut seen = std::collections::HashSet::new();
        if !inner.trim().is_empty() {
            for pair in inner.split(',') {
                let (key, value) = pair
                    .trim()
                    .split_once('=')
                    .ok_or_else(|| "DiskANN options require key=value pairs".to_owned())?;
                let (key, value) = (key.trim(), value.trim());
                if !seen.insert(key) {
                    return Err(format!("Duplicate DiskANN option: {key}"));
                }
                let parse_size = || {
                    value
                        .parse::<usize>()
                        .map_err(|_| format!("Cannot parse DiskANN {key}: {value}"))
                };
                match key {
                    "degree" => options.degree = parse_size()?,
                    "build_list_size" => options.build_list_size = parse_size()?,
                    "search_list_size" => options.search_list_size = parse_size()?,
                    "cache_bytes" => options.cache_bytes = parse_size()?,
                    "max_visits" => options.max_visits = parse_size()?,
                    "quantization" => {
                        options.quantization = QuantizationMode::parse(value).ok_or_else(|| {
                            format!(
                                "Cannot parse DiskANN quantization: {value} \
                                 (expected auto, none, sq8, sq4 or pq)"
                            )
                        })?;
                    }
                    "alpha" => {
                        options.alpha = value
                            .parse()
                            .map_err(|_| format!("Cannot parse DiskANN alpha: {value}"))?;
                    }
                    _ => return Err(format!("Invalid DiskANN option: {key}")),
                }
            }
        }
        options.validate()?;
        Ok(options)
    }

    pub fn validate(&self) -> Result<(), String> {
        if !(MIN_DEGREE..=MAX_DEGREE).contains(&self.degree) {
            return Err("DiskANN degree must be between 2 and 10000".into());
        }
        if self.build_list_size == 0
            || self.search_list_size == 0
            || self.max_visits == 0
            || self.max_visits > u32::MAX as usize
            || self.build_list_size > self.max_visits
            || self.search_list_size > self.max_visits
        {
            return Err("DiskANN list sizes must be positive and no greater than max_visits (at most u32::MAX)".into());
        }
        if !self.alpha.is_finite() || self.alpha < 1.0 {
            return Err("DiskANN alpha must be finite and at least 1".into());
        }
        if self.cache_bytes < 4096 || self.cache_bytes > isize::MAX as usize {
            return Err("DiskANN cache_bytes must be between 4096 and isize::MAX".into());
        }
        Ok(())
    }

    pub fn physical_degree(&self) -> usize {
        physical_degree(self.degree)
    }
}

/// The build-side parameters one persisted DiskANN generation was created with.
///
/// A generation records the degree, build list size, alpha and quantization it
/// was built with, so maintenance may tune them without being limited to the
/// table's declared defaults. These are exactly the four values Format 7 keeps
/// in its `INTEGER` build-parameter columns.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DiskAnnBuildParams {
    pub degree: usize,
    pub build_list_size: usize,
    pub alpha: f32,
    pub quantization: QuantizationMode,
}

impl DiskAnnBuildParams {
    /// The build parameters implied by a table's declared options.
    pub fn from_options(options: &DiskAnnOptions) -> Self {
        Self {
            degree: options.degree,
            build_list_size: options.build_list_size,
            alpha: options.alpha,
            quantization: options.quantization,
        }
    }

    /// Enforces exactly the bounds `DiskAnnOptions::validate` and
    /// `DiskAnnTable::open` apply, for one generation's persisted parameters.
    ///
    /// `max_visits` and the vector space's metric are table-level facts, so they
    /// stay arguments instead of becoming persisted per-generation fields.
    pub fn validate(&self, max_visits: usize, dim: usize, cosine: bool) -> Result<(), String> {
        if !(MIN_DEGREE..=MAX_DEGREE).contains(&self.degree) {
            return Err("DiskANN degree must be between 2 and 10000".into());
        }
        if self.build_list_size == 0
            || self.build_list_size > max_visits
            || self.build_list_size > u32::MAX as usize
        {
            return Err("DiskANN build_list_size must be positive and no greater than max_visits (at most u32::MAX)".into());
        }
        if !self.alpha.is_finite() || self.alpha < 1.0 {
            return Err("DiskANN alpha must be finite and at least 1".into());
        }
        if let Some(maximum) = self.quantization.max_dim(cosine) {
            if dim > maximum {
                return Err(format!(
                    "DiskANN quantization={} supports at most {maximum} dimensions on this metric; this table requests {dim}",
                    self.quantization.as_str()
                ));
            }
        }
        Ok(())
    }

    /// The adjacency slots this generation's graph rows were sized for.
    pub fn physical_degree(&self) -> usize {
        physical_degree(self.degree)
    }

    /// Bit-exact equality: `alpha` compares by its `f32` bit pattern, so a
    /// persisted `alpha_bits` column and a freshly parsed token match only when
    /// they encode the same value (`0.0`/`-0.0` and NaN payloads stay distinct).
    pub fn same_bits(&self, other: &Self) -> bool {
        self.degree == other.degree
            && self.build_list_size == other.build_list_size
            && self.alpha.to_bits() == other.alpha.to_bits()
            && self.quantization == other.quantization
    }
}

fn is_word(s: &str) -> bool {
    !s.is_empty() && s.chars().all(|c| c.is_ascii_alphanumeric() || c == '_')
}

/// Accepts common boolean spellings case-insensitively.
fn parse_bool(s: &str) -> Option<bool> {
    match s.to_ascii_lowercase().as_str() {
        "true" | "t" | "yes" | "y" | "on" | "1" => Some(true),
        "false" | "f" | "no" | "n" | "off" | "0" => Some(false),
        _ => None,
    }
}

impl IndexOptions {
    pub fn parse(input: &str) -> Result<IndexOptions, String> {
        let trimmed = input.trim();
        let inner = trimmed
            .strip_prefix("hnsw(")
            .and_then(|s| s.strip_suffix(')'))
            .ok_or_else(|| "Invalid index option. Only hnsw is supported".to_string())?;

        let mut options = IndexOptions::default();
        let mut has_max_elements = false;

        let body = inner.trim();
        if !body.is_empty() {
            for pair in body.split(',') {
                let pair = pair.trim();
                let (key, value) = pair.split_once('=').ok_or_else(|| {
                    format!(
                        "Invalid index option. Expected comma-separated key=value pairs, got: {inner}"
                    )
                })?;
                let key = key.trim();
                let value = value.trim();
                if !is_word(key) || !is_word(value) {
                    return Err(format!(
                        "Invalid index option. Expected comma-separated key=value pairs, got: {inner}"
                    ));
                }
                match key {
                    "max_elements" => {
                        options.max_elements = value
                            .parse()
                            .map_err(|_| format!("Cannot parse max_elements: {value}"))?;
                        has_max_elements = true;
                    }
                    "M" => {
                        options.m = value
                            .parse()
                            .map_err(|_| format!("Cannot parse M: {value}"))?;
                    }
                    "ef_construction" => {
                        options.ef_construction = value
                            .parse()
                            .map_err(|_| format!("Cannot parse ef_construction: {value}"))?;
                    }
                    "random_seed" => {
                        options.random_seed = value
                            .parse()
                            .map_err(|_| format!("Cannot parse random_seed: {value}"))?;
                    }
                    "allow_replace_deleted" => {
                        options.allow_replace_deleted = parse_bool(value).ok_or_else(|| {
                            format!("Cannot parse allow_replace_deleted: {value}")
                        })?;
                    }
                    other => {
                        return Err(format!("Invalid index option: {other}"));
                    }
                }
            }
        }

        if !has_max_elements {
            return Err("max_elements is required but not provided".to_string());
        }
        Ok(options)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_all_options() {
        let o = IndexOptions::parse(
            "hnsw(max_elements=1000, M=32, ef_construction=100, random_seed=7, allow_replace_deleted=false)",
        )
        .unwrap();
        assert_eq!(o.max_elements, 1000);
        assert_eq!(o.m, 32);
        assert_eq!(o.ef_construction, 100);
        assert_eq!(o.random_seed, 7);
        assert!(!o.allow_replace_deleted);
    }

    #[test]
    fn applies_defaults_for_unspecified_options() {
        let o = IndexOptions::parse("hnsw(max_elements=10)").unwrap();
        assert_eq!(o.max_elements, 10);
        assert_eq!(o.m, 16);
        assert_eq!(o.ef_construction, 200);
        assert_eq!(o.random_seed, 100);
        assert!(o.allow_replace_deleted);
    }

    #[test]
    fn requires_max_elements() {
        assert!(IndexOptions::parse("hnsw(M=16)").is_err());
        assert!(IndexOptions::parse("hnsw()").is_err());
    }

    #[test]
    fn rejects_non_hnsw_and_malformed() {
        assert!(IndexOptions::parse("flat(max_elements=1)").is_err());
        assert!(IndexOptions::parse("hnsw(max_elements)").is_err());
        assert!(IndexOptions::parse("hnsw(max_elements=1, bogus=2)").is_err());
        assert!(IndexOptions::parse("hnsw(max_elements=notanumber)").is_err());
    }

    #[test]
    fn accepts_arbitrary_option_order() {
        let options = IndexOptions::parse(
            "hnsw(random_seed=7, M=8, allow_replace_deleted=false, max_elements=100, ef_construction=50)",
        )
        .unwrap();
        assert_eq!(options.max_elements, 100);
        assert_eq!(options.m, 8);
        assert_eq!(options.ef_construction, 50);
        assert_eq!(options.random_seed, 7);
        assert!(!options.allow_replace_deleted);
    }

    #[test]
    fn rejects_integer_overflow_and_missing_separators() {
        assert!(IndexOptions::parse("hnsw(max_elements=99999999999999999999999999999)").is_err());
        assert!(IndexOptions::parse("hnsw(max_elements=10 M=16)").is_err());
        assert!(IndexOptions::parse("hnsw(max_elements=10,)").is_err());
    }

    #[test]
    fn bool_spellings() {
        assert_eq!(parse_bool("Yes"), Some(true));
        assert_eq!(parse_bool("0"), Some(false));
        assert_eq!(parse_bool("OFF"), Some(false));
        assert_eq!(parse_bool("maybe"), None);
    }

    #[test]
    fn quantization_mode_defaults_to_auto_and_parses_exact_spellings() {
        assert_eq!(
            DiskAnnOptions::default().quantization,
            QuantizationMode::Auto
        );
        assert_eq!(QuantizationMode::default(), QuantizationMode::Auto);
        for mode in [
            QuantizationMode::Auto,
            QuantizationMode::None,
            QuantizationMode::Sq8,
            QuantizationMode::Sq4,
            QuantizationMode::Pq,
        ] {
            let options =
                DiskAnnOptions::parse(&format!("diskann(quantization={})", mode.as_str())).unwrap();
            assert_eq!(options.quantization, mode);
            assert_eq!(QuantizationMode::parse(mode.as_str()), Some(mode));
        }
        // Unspecified options keep the documented auto default.
        assert_eq!(
            DiskAnnOptions::parse("diskann(degree=8)")
                .unwrap()
                .quantization,
            QuantizationMode::Auto
        );
        // No aliases, no case folding, no duplicate keys.
        for bad in ["SQ8", "SQ4", "sq_8", "sq4x", "no", "8", ""] {
            let error = DiskAnnOptions::parse(&format!("diskann(quantization={bad})")).unwrap_err();
            assert!(error.contains("quantization"), "{error}");
        }
        assert!(DiskAnnOptions::parse("diskann(quantization=sq8, quantization=pq)").is_err());
    }

    #[test]
    fn scalar_dimension_caps_match_the_tagless_slab_payload_bound() {
        assert_eq!(SLAB_MAX_BYTES, 3840);
        // v2-tagless: code slabs carry raw packed codes with no per-slab tag.
        assert_eq!(SLAB_TAG_BYTES, 0);
        assert_eq!(SLAB_DATA_MAX, 3840);
        assert_eq!(SQ8_MAX_DIM_L2, 3840);
        assert_eq!(SQ8_MAX_DIM_COSINE, 3836);
        assert_eq!(SQ4_MAX_DIM_L2, 7680);
        assert_eq!(SQ4_MAX_DIM_COSINE, 7672);
        // L2 codes are `dim` (SQ8) or `dim.div_ceil(2)` (SQ4) bytes; cosine
        // codes add the compensation f32.
        assert_eq!(SQ8_MAX_DIM_L2, SLAB_DATA_MAX);
        assert_eq!(
            SQ8_MAX_DIM_COSINE + SQ8_COSINE_COMPENSATION_BYTES,
            SLAB_DATA_MAX
        );
        assert_eq!(SQ4_MAX_DIM_L2.div_ceil(2), SLAB_DATA_MAX);
        assert_eq!(
            SQ4_MAX_DIM_COSINE.div_ceil(2) + SQ8_COSINE_COMPENSATION_BYTES,
            SLAB_DATA_MAX
        );
        // One dimension past the cap of the metric actually being declared
        // overflows the tagless slab payload.
        let over_sq8_l2 = SQ8_MAX_DIM_L2 + 1;
        let over_sq8_cosine = SQ8_MAX_DIM_COSINE + 1 + SQ8_COSINE_COMPENSATION_BYTES;
        let over_sq4_l2 = (SQ4_MAX_DIM_L2 + 1).div_ceil(2);
        let over_sq4_cosine = (SQ4_MAX_DIM_COSINE + 1).div_ceil(2) + SQ8_COSINE_COMPENSATION_BYTES;
        for (stride, metric) in [
            (over_sq8_l2, "sq8 l2"),
            (over_sq8_cosine, "sq8 cosine"),
            (over_sq4_l2, "sq4 l2"),
            (over_sq4_cosine, "sq4 cosine"),
        ] {
            assert!(
                stride > SLAB_DATA_MAX,
                "{metric} stride {stride} must overflow the slab"
            );
        }
        assert_eq!(QuantizationMode::Sq8.max_dim(false), Some(3840));
        assert_eq!(QuantizationMode::Sq8.max_dim(true), Some(3836));
        assert_eq!(QuantizationMode::Sq4.max_dim(false), Some(7680));
        assert_eq!(QuantizationMode::Sq4.max_dim(true), Some(7672));
        for mode in [
            QuantizationMode::Auto,
            QuantizationMode::None,
            QuantizationMode::Pq,
        ] {
            assert_eq!(mode.max_dim(false), None);
            assert_eq!(mode.max_dim(true), None);
        }
    }

    #[test]
    fn adjacency_cap_matches_the_largest_physical_degree() {
        assert_eq!(MIN_DEGREE, 2);
        assert_eq!(MAX_DEGREE, 10_000);
        // Pruning keeps up to 1.3x the logical degree.
        assert_eq!(physical_degree(32), 41);
        assert_eq!(physical_degree(1_000), 1_300);
        assert_eq!(physical_degree(MAX_DEGREE), 13_000);
        assert_eq!(physical_degree(MAX_DEGREE) * 4, MAX_ADJACENCY_BYTES);
        assert_eq!(MAX_ADJACENCY_BYTES, 52_000);
        // The table-level helper delegates to the same free function.
        assert_eq!(
            DiskAnnOptions::default().physical_degree(),
            physical_degree(32)
        );
        // The DDL cap leaves room for every degree the option parser accepts.
        for degree in [MIN_DEGREE, 32, 1_000, MAX_DEGREE] {
            assert!(physical_degree(degree) * 4 <= MAX_ADJACENCY_BYTES);
        }
    }

    #[test]
    fn alpha_bit_bounds_are_exact() {
        assert_eq!(MIN_ALPHA_BITS, 1.0f32.to_bits());
        assert_eq!(MIN_ALPHA_BITS, 1_065_353_216);
        assert_eq!(MAX_ALPHA_BITS, f32::MAX.to_bits());
        assert_eq!(MAX_ALPHA_BITS, 2_139_095_039);
        const _: () = assert!(MIN_ALPHA_BITS < MAX_ALPHA_BITS);
        // One ULP below the floor is already below 1.0 and therefore rejected.
        assert!(f32::from_bits(MIN_ALPHA_BITS - 1) < 1.0);
        assert_eq!(f32::from_bits(MIN_ALPHA_BITS), 1.0);
        // One ULP above the ceiling is already positive infinity.
        assert!(!f32::from_bits(MAX_ALPHA_BITS + 1).is_finite());
        assert_eq!(f32::from_bits(MAX_ALPHA_BITS), f32::MAX);
        // Both bounds themselves are accepted, and neither neighbour is.
        let base = DiskAnnBuildParams::from_options(&DiskAnnOptions::default());
        for (alpha, accepted) in [
            (f32::from_bits(MIN_ALPHA_BITS), true),
            (f32::from_bits(MAX_ALPHA_BITS), true),
            (f32::from_bits(MIN_ALPHA_BITS - 1), false),
            (f32::from_bits(MAX_ALPHA_BITS + 1), false),
        ] {
            let params = DiskAnnBuildParams { alpha, ..base };
            assert_eq!(
                params.validate(1_024, 8, false).is_ok(),
                accepted,
                "alpha {alpha}"
            );
        }
    }

    #[test]
    fn quantization_tags_are_the_format_seven_config_domain() {
        for (mode, tag) in [
            (QuantizationMode::Auto, 0u8),
            (QuantizationMode::None, 1),
            (QuantizationMode::Sq8, 2),
            (QuantizationMode::Sq4, 3),
            (QuantizationMode::Pq, 4),
        ] {
            assert_eq!(mode.tag(), tag);
            assert_eq!(QuantizationMode::from_tag(tag), Some(mode));
        }
        for tag in 5u8..=255 {
            assert_eq!(QuantizationMode::from_tag(tag), None, "tag {tag}");
        }
        // The persisted config tags are a separate domain from the resolved
        // code-layout tags: every quantized variant is numbered differently.
        assert_eq!(
            crate::diskann_quant::EffectiveQuantizer::Sq8.tag(),
            1,
            "effective quantizer tags must not be reused as config tags"
        );
        assert_eq!(QuantizationMode::Sq8.tag(), 2);
        assert_eq!(QuantizationMode::Sq4.tag(), 3);
        assert_eq!(QuantizationMode::Pq.tag(), 4);
    }

    #[test]
    fn build_params_from_options_mirror_the_declared_values() {
        let options = DiskAnnOptions::parse(
            "diskann(degree=64, build_list_size=200, alpha=1.4, quantization=sq4)",
        )
        .unwrap();
        let params = DiskAnnBuildParams::from_options(&options);
        assert_eq!(params.degree, 64);
        assert_eq!(params.build_list_size, 200);
        assert_eq!(params.alpha, 1.4);
        assert_eq!(params.quantization, QuantizationMode::Sq4);
        assert_eq!(params, DiskAnnBuildParams::from_options(&options));
        // `search_list_size`, `cache_bytes` and `max_visits` stay table-level.
        let defaults = DiskAnnBuildParams::from_options(&DiskAnnOptions::default());
        assert_eq!(defaults.degree, 32);
        assert_eq!(defaults.build_list_size, 100);
        assert_eq!(defaults.alpha, 1.2);
        assert_eq!(defaults.quantization, QuantizationMode::Auto);
        assert!(defaults
            .validate(DiskAnnOptions::default().max_visits, 8, false)
            .is_ok());
    }

    #[test]
    fn build_params_validate_enforces_option_bounds() {
        let base = DiskAnnBuildParams::from_options(&DiskAnnOptions::default());
        // Inclusive degree boundaries.
        for degree in [MIN_DEGREE, 32, MAX_DEGREE] {
            let params = DiskAnnBuildParams { degree, ..base };
            assert!(params.validate(1_024, 8, false).is_ok(), "degree {degree}");
        }
        for degree in [0, MIN_DEGREE - 1, MAX_DEGREE + 1, usize::MAX] {
            let params = DiskAnnBuildParams { degree, ..base };
            assert_eq!(
                params.validate(1_024, 8, false).unwrap_err(),
                "DiskANN degree must be between 2 and 10000",
                "degree {degree}"
            );
        }
        // `build_list_size` is bounded by zero, by `max_visits` and by u32::MAX.
        for build_list_size in [0, 1_025] {
            let params = DiskAnnBuildParams {
                build_list_size,
                ..base
            };
            assert!(
                params.validate(1_024, 8, false).is_err(),
                "build_list_size {build_list_size}"
            );
        }
        assert!(DiskAnnBuildParams {
            build_list_size: 1_024,
            ..base
        }
        .validate(1_024, 8, false)
        .is_ok());
        assert_eq!(
            DiskAnnBuildParams {
                build_list_size: u32::MAX as usize + 1,
                ..base
            }
            .validate(usize::MAX, 8, false)
            .unwrap_err(),
            "DiskANN build_list_size must be positive and no greater than max_visits (at most u32::MAX)"
        );
        assert!(DiskAnnBuildParams {
            build_list_size: u32::MAX as usize,
            ..base
        }
        .validate(u32::MAX as usize, 8, false)
        .is_ok());
        // `alpha` must be finite and at least 1.0.
        for alpha in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY, 0.99999, 0.5] {
            let params = DiskAnnBuildParams { alpha, ..base };
            assert_eq!(
                params.validate(1_024, 8, false).unwrap_err(),
                "DiskANN alpha must be finite and at least 1",
                "alpha {alpha}"
            );
        }
        for alpha in [1.0, 1.000_000_1, 1.2, 2.0] {
            let params = DiskAnnBuildParams { alpha, ..base };
            assert!(params.validate(1_024, 8, false).is_ok(), "alpha {alpha}");
        }
        // The shared rules keep the exact `DiskAnnOptions::validate` wording.
        for broken in [
            DiskAnnOptions {
                degree: 1,
                ..DiskAnnOptions::default()
            },
            DiskAnnOptions {
                alpha: f32::NAN,
                ..DiskAnnOptions::default()
            },
        ] {
            assert_eq!(
                DiskAnnBuildParams::from_options(&broken)
                    .validate(broken.max_visits, 8, false)
                    .unwrap_err(),
                broken.validate().unwrap_err()
            );
        }
    }

    #[test]
    fn build_params_validate_enforces_metric_dependent_dimension_caps() {
        let base = DiskAnnBuildParams::from_options(&DiskAnnOptions::default());
        for (quantization, cosine, maximum) in [
            (QuantizationMode::Sq8, false, SQ8_MAX_DIM_L2),
            (QuantizationMode::Sq8, true, SQ8_MAX_DIM_COSINE),
            (QuantizationMode::Sq4, false, SQ4_MAX_DIM_L2),
            (QuantizationMode::Sq4, true, SQ4_MAX_DIM_COSINE),
        ] {
            let params = DiskAnnBuildParams {
                quantization,
                ..base
            };
            assert!(
                params.validate(1_024, maximum, cosine).is_ok(),
                "{} cosine={cosine} at cap {maximum}",
                quantization.as_str()
            );
            assert_eq!(
                params.validate(1_024, maximum + 1, cosine).unwrap_err(),
                format!(
                    "DiskANN quantization={} supports at most {maximum} dimensions on this metric; this table requests {}",
                    quantization.as_str(),
                    maximum + 1
                ),
                "{} cosine={cosine}",
                quantization.as_str()
            );
        }
        // The metric selects the cap: an SQ8 L2-sized dimension is already too
        // wide for the cosine compensation payload.
        let sq8 = DiskAnnBuildParams {
            quantization: QuantizationMode::Sq8,
            ..base
        };
        assert!(sq8.validate(1_024, SQ8_MAX_DIM_L2, false).is_ok());
        assert!(sq8.validate(1_024, SQ8_MAX_DIM_L2, true).is_err());
        // Auto/None/Pq have no fixed code stride and accept any dimension.
        for quantization in [
            QuantizationMode::Auto,
            QuantizationMode::None,
            QuantizationMode::Pq,
        ] {
            let params = DiskAnnBuildParams {
                quantization,
                ..base
            };
            for cosine in [false, true] {
                assert!(
                    params.validate(1_024, SLAB_DATA_MAX * 4, cosine).is_ok(),
                    "{} cosine={cosine}",
                    quantization.as_str()
                );
            }
        }
    }

    #[test]
    fn build_params_physical_degree_tracks_degree() {
        let base = DiskAnnBuildParams::from_options(&DiskAnnOptions::default());
        for degree in [MIN_DEGREE, 32, 1_000, MAX_DEGREE] {
            let params = DiskAnnBuildParams { degree, ..base };
            assert_eq!(params.physical_degree(), physical_degree(degree));
        }
        let largest = DiskAnnBuildParams {
            degree: MAX_DEGREE,
            ..base
        };
        assert_eq!(largest.physical_degree() * 4, MAX_ADJACENCY_BYTES);
    }

    #[test]
    fn build_params_same_bits_is_exact() {
        let base = DiskAnnBuildParams {
            degree: 32,
            build_list_size: 100,
            alpha: 1.2,
            quantization: QuantizationMode::Auto,
        };
        assert!(base.same_bits(&base));
        assert!(base.same_bits(&DiskAnnBuildParams { ..base }));
        assert!(!base.same_bits(&DiskAnnBuildParams { degree: 33, ..base }));
        assert!(!base.same_bits(&DiskAnnBuildParams {
            build_list_size: 101,
            ..base
        }));
        assert!(!base.same_bits(&DiskAnnBuildParams {
            quantization: QuantizationMode::Pq,
            ..base
        }));
        // One ULP of `alpha` is a different persisted parameter.
        let next = f32::from_bits(base.alpha.to_bits() + 1);
        assert_ne!(next, base.alpha);
        assert!(!base.same_bits(&DiskAnnBuildParams {
            alpha: next,
            ..base
        }));
        // Signed zeroes compare equal as floats but not as persisted bits.
        let zero = DiskAnnBuildParams { alpha: 0.0, ..base };
        let negative_zero = DiskAnnBuildParams {
            alpha: -0.0,
            ..base
        };
        assert_eq!(zero.alpha, negative_zero.alpha);
        assert_eq!(zero, negative_zero);
        assert!(!zero.same_bits(&negative_zero));
    }
}
