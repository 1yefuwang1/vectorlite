//! Callback-local evidence for one exact stored-vector slice.
//!
//! Only `ValidatedVector::new` can create the proof. A provider may instead
//! lend an unvalidated slice; core checks it without letting a validation error
//! short-circuit the provider's statement cleanup. Neither variant owns data.

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum VectorValidationError {
    Dimension,
    NonFinite,
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct ValidatedVector<'a> {
    values: &'a [f32],
}

impl<'a> ValidatedVector<'a> {
    pub(crate) fn new(values: &'a [f32], dimension: usize) -> Result<Self, VectorValidationError> {
        if values.len() != dimension {
            return Err(VectorValidationError::Dimension);
        }
        if any_non_finite(values) {
            return Err(VectorValidationError::NonFinite);
        }
        Ok(Self { values })
    }
}

/// IEEE-754 binary32 exponent field.
///
/// A value is `±Infinity` or a `NaN` exactly when every exponent bit is set;
/// `±0.0`, subnormals and normals all leave at least one exponent bit clear.
/// The check is therefore one bitwise AND per lane, with no floating-point
/// comparison (so no signaling-`NaN` trap and no comparison subtleties).
const EXP_MASK: u32 = 0x7f80_0000;

/// One lane predicate as a bit, so eight lanes OR together without branches.
#[inline]
fn lane_is_non_finite(value: f32) -> u8 {
    u8::from(value.to_bits() & EXP_MASK == EXP_MASK)
}

/// Fold the eight lane predicates of one chunk into a single byte mask.
#[inline]
fn chunk_is_non_finite(chunk: &[f32]) -> u8 {
    let [a, b, c, d, e, f, g, h] = chunk else {
        return chunk
            .iter()
            .fold(0u8, |lanes, value| lanes | lane_is_non_finite(*value));
    };
    lane_is_non_finite(*a)
        | (lane_is_non_finite(*b) << 1)
        | (lane_is_non_finite(*c) << 2)
        | (lane_is_non_finite(*d) << 3)
        | (lane_is_non_finite(*e) << 4)
        | (lane_is_non_finite(*f) << 5)
        | (lane_is_non_finite(*g) << 6)
        | (lane_is_non_finite(*h) << 7)
}

/// Branchless 8-wide scan: one mask test and one branch per chunk, then the
/// `chunks_exact` remainder. Safe Rust only; no `unsafe`, no FFI.
///
/// `chunks_exact(8) + remainder()` is the plan-pinned shape (D4/T1) and is
/// semantically identical to `as_chunks::<8>()`, so the newer advisory lint is
/// allowed here rather than reshaping the reviewed algorithm.
#[allow(clippy::chunks_exact_to_as_chunks)]
#[inline]
fn any_non_finite(values: &[f32]) -> bool {
    let mut chunks = values.chunks_exact(8);
    for chunk in chunks.by_ref() {
        if chunk_is_non_finite(chunk) != 0 {
            return true;
        }
    }
    chunks
        .remainder()
        .iter()
        .fold(0u8, |lanes, value| lanes | lane_is_non_finite(*value))
        != 0
}

#[derive(Clone, Copy, Debug)]
pub(crate) enum StoredVector<'a> {
    Unvalidated(&'a [f32]),
    Validated(ValidatedVector<'a>),
}

impl<'a> StoredVector<'a> {
    /// A finite proof can have been checked for a different provider dimension.
    /// Always match the current GraphConfig before any distance kernel or copy.
    pub(crate) fn validate(self, dimension: usize) -> Result<&'a [f32], VectorValidationError> {
        let validated = match self {
            Self::Unvalidated(values) => ValidatedVector::new(values, dimension)?,
            Self::Validated(validated) => {
                if validated.values.len() != dimension {
                    return Err(VectorValidationError::Dimension);
                }
                validated
            }
        };
        Ok(validated.values)
    }

    /// Access for the decoder's already-checked copy path, not a validation step.
    pub(crate) fn as_slice(self) -> &'a [f32] {
        match self {
            Self::Unvalidated(values) => values,
            Self::Validated(validated) => validated.values,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn proof_checks_exact_dimension_and_all_nonfinite_values() {
        let values = [1.25, -2.5, 0.0];
        let proof = ValidatedVector::new(&values, values.len()).unwrap();
        let view = StoredVector::Validated(proof);
        assert_eq!(view.validate(3).unwrap(), values);
        assert_eq!(view.as_slice().as_ptr(), values.as_ptr());
        assert_eq!(view.validate(2), Err(VectorValidationError::Dimension));
        assert!(matches!(
            ValidatedVector::new(&values, 2),
            Err(VectorValidationError::Dimension)
        ));
        for value in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            let values = [0.0, value];
            assert!(matches!(
                ValidatedVector::new(&values, 2),
                Err(VectorValidationError::NonFinite)
            ));
            assert_eq!(
                StoredVector::Unvalidated(&values).validate(2),
                Err(VectorValidationError::NonFinite)
            );
        }
        assert_eq!(
            StoredVector::Unvalidated(&values).validate(4),
            Err(VectorValidationError::Dimension)
        );
    }

    /// `+0.0`, `-0.0`, three subnormals, the smallest normal and both normal
    /// extremes. None may set the exponent field to all ones.
    const FINITE_EDGE_VALUES: [f32; 8] = [
        0.0,
        -0.0,
        f32::from_bits(1),
        f32::from_bits(0x8000_0001),
        f32::from_bits(0x007f_ffff),
        f32::MIN_POSITIVE,
        f32::MAX,
        f32::MIN,
    ];

    /// Both infinities plus quiet and signaling `NaN` in both signs.
    const NON_FINITE_EDGE_VALUES: [f32; 7] = [
        f32::INFINITY,
        f32::NEG_INFINITY,
        f32::NAN,
        f32::from_bits(0x7fc0_0000),
        f32::from_bits(0xffc0_0001),
        f32::from_bits(0x7f80_0001),
        f32::from_bits(0xff80_0001),
    ];

    #[test]
    fn named_edge_values_are_classified_like_is_finite() {
        for value in FINITE_EDGE_VALUES {
            assert!(value.is_finite(), "{value:?} must be finite");
            assert!(!any_non_finite(&[value]));
            assert_eq!(lane_is_non_finite(value), 0);
            assert_eq!(chunk_is_non_finite(&[value]), 0);
        }
        for value in NON_FINITE_EDGE_VALUES {
            assert!(!value.is_finite(), "{value:?} must be non-finite");
            assert!(any_non_finite(&[value]));
            assert_eq!(lane_is_non_finite(value), 1);
            assert_ne!(chunk_is_non_finite(&[value]), 0);
        }
    }

    /// Exhaustive over the exponent field: all 256 exponents, both signs and
    /// mantissas at the subnormal/normal/quiet/signaling boundaries.
    #[test]
    fn exponent_mask_agrees_with_is_finite_for_every_exponent_field() {
        const MANTISSAS: [u32; 4] = [0, 1, 0x0040_0000, 0x007f_ffff];
        for exponent in 0..=0xffu32 {
            for mantissa in MANTISSAS {
                for sign in [0u32, 0x8000_0000] {
                    let bits = sign | (exponent << 23) | mantissa;
                    let value = f32::from_bits(bits);
                    assert_eq!(
                        bits & EXP_MASK == EXP_MASK,
                        !value.is_finite(),
                        "bits {bits:#010x} (exponent {exponent:#04x})"
                    );
                    assert_eq!(any_non_finite(&[value]), !value.is_finite());
                }
            }
        }
    }

    /// The chunked scan must equal the scalar reference for arbitrary bits,
    /// spanning empty, sub-chunk, exactly-one-chunk and multi-chunk lengths.
    #[test]
    fn chunked_scan_matches_scalar_reference_on_arbitrary_bits() {
        let mut state = 0x9e37_79b9u32;
        for length in 0..=40usize {
            for _ in 0..32 {
                let mut values = Vec::with_capacity(length);
                for _ in 0..length {
                    state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                    values.push(f32::from_bits(state));
                }
                assert_eq!(
                    any_non_finite(&values),
                    values.iter().any(|value| !value.is_finite()),
                    "length {length}, bits {values:?}"
                );
            }
        }
    }

    /// Every length `0..=19` and every position accepts a finite edge value,
    /// including positions in chunks and in the remainder.
    #[test]
    fn every_length_accepts_finite_values_at_every_position() {
        for length in 0..=19usize {
            let all_finite = vec![1.5f32; length];
            let proof = ValidatedVector::new(&all_finite, length).unwrap();
            assert_eq!(proof.values.len(), length);
            for position in 0..length {
                for value in FINITE_EDGE_VALUES {
                    let mut values = vec![1.5f32; length];
                    values[position] = value;
                    let proof = ValidatedVector::new(&values, length).unwrap_or_else(|error| {
                        panic!("length {length}, position {position}, value {value:?}: {error:?}")
                    });
                    assert_eq!(proof.values[position].to_bits(), value.to_bits());
                    assert_eq!(
                        StoredVector::Unvalidated(&values).validate(length),
                        Ok(&values[..])
                    );
                }
            }
        }
    }

    /// Every length `0..=19` and every position rejects each non-finite edge
    /// value, so neither a full chunk nor the remainder can hide one.
    #[test]
    fn every_length_rejects_non_finite_values_at_every_position() {
        for length in 1..=19usize {
            for position in 0..length {
                for value in NON_FINITE_EDGE_VALUES {
                    let mut values = vec![1.5f32; length];
                    values[position] = value;
                    assert_eq!(
                        ValidatedVector::new(&values, length).err(),
                        Some(VectorValidationError::NonFinite),
                        "length {length}, position {position}, value {value:?}"
                    );
                    assert_eq!(
                        StoredVector::Unvalidated(&values).validate(length),
                        Err(VectorValidationError::NonFinite),
                        "length {length}, position {position}, value {value:?}"
                    );
                }
            }
        }
    }

    #[test]
    fn empty_slice_is_accepted_and_scanned_as_finite() {
        let proof = ValidatedVector::new(&[], 0).unwrap();
        assert!(proof.values.is_empty());
        assert!(!any_non_finite(&[]));
        assert_eq!(chunk_is_non_finite(&[]), 0);
    }
}
