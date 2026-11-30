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
        if !(2..=10_000).contains(&self.degree) {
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
        (self.degree as f32 * 1.3) as usize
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
}
