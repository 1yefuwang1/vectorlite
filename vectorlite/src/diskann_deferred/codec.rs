//! Checked Format5 little-endian payload and numeric policies.
use super::*;
pub(crate) fn corrupt(message: impl Into<String>) -> IndexError {
    IndexError::with_code(ffi::SQLITE_CORRUPT as i32, message)
}

pub(crate) fn too_big(message: impl Into<String>) -> IndexError {
    IndexError::with_code(ffi::SQLITE_TOOBIG as i32, message)
}

pub(crate) fn no_memory() -> IndexError {
    IndexError::with_code(
        ffi::SQLITE_NOMEM as i32,
        "cannot allocate DiskANN workspace",
    )
}

pub(crate) fn reserve<T>(values: &mut Vec<T>, count: usize) -> Result<()> {
    values.try_reserve_exact(count).map_err(|_| no_memory())
}

pub(crate) fn checked_id(id: u64) -> Result<i64> {
    i64::try_from(id).map_err(|_| {
        IndexError::with_code(
            ffi::SQLITE_RANGE as i32,
            "DiskANN row/node ID exceeds i64::MAX",
        )
    })
}

pub(crate) fn nonnegative(statement: &Statement<'_>, column: usize, name: &str) -> Result<u64> {
    // Type errors in an on-disk format are corruption, not user coercions.
    if statement.column_type(column)? != ffi::SQLITE_INTEGER as i32 {
        return Err(corrupt(format!("DiskANN {name} is not an INTEGER")));
    }
    u64::try_from(statement.column_i64(column)?)
        .map_err(|_| corrupt(format!("DiskANN {name} is negative")))
}

pub(crate) fn checked_increment(value: u64, name: &str) -> Result<u64> {
    value
        .checked_add(1)
        .filter(|&value| value <= MAX_ID)
        .ok_or_else(|| too_big(format!("DiskANN {name} exhausted")))
}

pub(crate) fn checked_product(a: usize, b: usize, name: &str) -> Result<usize> {
    a.checked_mul(b)
        .filter(|&bytes| bytes <= isize::MAX as usize)
        .ok_or_else(|| too_big(format!("DiskANN {name} size overflow")))
}

pub(crate) fn blob_projection(column: &str, maximum: usize, exact: bool) -> String {
    // Identifiers here are fixed implementation column names, never user input.
    // SQLite's length(BLOB)/typeof opcodes read only record header metadata;
    // CASE prevents its payload Column opcode from copying oversized corrupt
    // BLOBs or TEXT before the Rust wrapper can inspect the length field.
    let comparison = if exact { "=" } else { "<=" };
    format!(
        "CASE WHEN typeof({column})='blob' THEN length({column}) ELSE -1 END,CASE WHEN typeof({column})='blob' AND length({column}){comparison}{maximum} THEN {column} ELSE NULL END"
    )
}

/// Pre-copy projection for one persisted INTEGER build-parameter column.
///
/// SQLite's typeof/CASE pair is the same shape `blob_projection` uses: on an
/// INTEGER-affinity column the Column opcode carries OPFLAG_TYPEOFARG (P5=128),
/// so a tampered oversized TEXT/BLOB payload projects as SQL NULL without ever
/// being copied. `nonnegative` then fails closed with SQLITE_CORRUPT instead of
/// SQLite materializing the value (SQLITE_TOOBIG).
pub(crate) fn int_projection(column: &str) -> String {
    // Identifiers here are fixed implementation column names, never user input.
    format!("CASE WHEN typeof({column})='integer' THEN {column} ELSE NULL END")
}

pub(crate) fn bounded_blob(
    statement: &Statement<'_>,
    length_column: usize,
    blob_column: usize,
    maximum: usize,
    exact: bool,
    name: &str,
) -> Result<Vec<u8>> {
    let length = nonnegative(statement, length_column, name)?;
    if length > maximum as u64 || (exact && length != maximum as u64) {
        return Err(corrupt(format!(
            "DiskANN {name} has an invalid byte length"
        )));
    }
    if statement.column_type(blob_column)? != ffi::SQLITE_BLOB as i32 {
        return Err(corrupt(format!("DiskANN {name} is not a BLOB")));
    }
    // SQL length() is checked BEFORE the wrapper copies any BLOB bytes.
    let bytes = statement.column_blob_owned(blob_column)?;
    if bytes.len() as u64 != length {
        return Err(corrupt(format!("DiskANN {name} byte length changed")));
    }
    Ok(bytes)
}

/// Largest generation id a packed `node_key`/`slab_key` may carry.
///
/// `pack_gen_key` shifts the generation id into the high 32 bits, so the id must
/// stay within the positive `i64` range the INTEGER PRIMARY KEY seeks use.
pub(crate) const MAX_GENERATION_ID: u64 = i32::MAX as u64;

/// Packs `(generation_id, sub_id)` into one positive `i64` key.
///
/// The result is always in `4_294_967_296..=i64::MAX`, so it is exact integer
/// arithmetic with no REAL promotion and never collides with a bare rowid.
pub(crate) fn pack_gen_key(generation_id: u64, sub_id: u32) -> Result<i64> {
    if !(1..=MAX_GENERATION_ID).contains(&generation_id) {
        return Err(corrupt(
            "DiskANN generation ID for a packed node/slab key is out of range",
        ));
    }
    Ok(((generation_id << 32) | u64::from(sub_id)) as i64)
}

/// The inclusive packed range covering every sub id of one generation.
pub(crate) fn gen_key_bounds(generation_id: u64) -> Result<(i64, i64)> {
    Ok((
        pack_gen_key(generation_id, 0)?,
        pack_gen_key(generation_id, u32::MAX)?,
    ))
}

/// Packs four-byte little-endian `native_local_id` neighbor slots.
///
/// The frozen-root sentinel is an ordinary id: `root` is the owner's
/// `total_count`, so the root slot is legal exactly once and only for the root
/// itself. `owner` is the row's own id, which may never appear in its list.
pub(crate) fn encode_u32_ids(
    ids: &[u32],
    maximum: usize,
    owner: Option<u32>,
    root: u32,
) -> Result<Vec<u8>> {
    if ids.len() > maximum {
        return Err(corrupt("DiskANN adjacency exceeds physical degree"));
    }
    let mut output = Vec::new();
    reserve(&mut output, checked_product(ids.len(), 4, "adjacency")?)?;
    for (index, &id) in ids.iter().enumerate() {
        if id > root || owner == Some(id) || ids[..index].contains(&id) {
            return Err(corrupt(
                "DiskANN adjacency contains an invalid, duplicate, or self ID",
            ));
        }
        output.extend_from_slice(&id.to_le_bytes());
    }
    Ok(output)
}

/// Validates one four-byte slot blob and returns its `native_local_id`s.
pub(crate) fn decode_u32_ids(
    bytes: &[u8],
    maximum: usize,
    owner: Option<u32>,
    root: u32,
) -> Result<Vec<u32>> {
    if !bytes.len().is_multiple_of(4) || bytes.len() / 4 > maximum {
        return Err(corrupt("DiskANN adjacency has an invalid byte length"));
    }
    let mut output = Vec::new();
    reserve(&mut output, bytes.len() / 4)?;
    for chunk in bytes.as_chunks::<4>().0 {
        let id = u32::from_le_bytes(*chunk);
        if id > root || owner == Some(id) || output.contains(&id) {
            return Err(corrupt(
                "DiskANN adjacency contains an invalid, duplicate, or self ID",
            ));
        }
        output.push(id);
    }
    Ok(output)
}

pub(crate) fn encode_vector(vector: &[f32]) -> Result<Vec<u8>> {
    let mut bytes = Vec::new();
    reserve(&mut bytes, checked_product(vector.len(), 4, "vector")?)?;
    for &value in vector {
        bytes.extend_from_slice(&value.to_le_bytes());
    }
    Ok(bytes)
}

#[cfg(test)]
pub(crate) fn decode_vector(bytes: &[u8], dimension: usize) -> Result<Vec<f32>> {
    let mut vector = Vec::new();
    decode_vector_into(bytes, dimension, &mut vector)?;
    Ok(vector)
}

pub(crate) fn decode_vector_into(
    bytes: &[u8],
    dimension: usize,
    vector: &mut Vec<f32>,
) -> Result<()> {
    if bytes.len() != checked_product(dimension, 4, "vector")? {
        return Err(corrupt("DiskANN vector has an invalid byte length"));
    }
    vector.clear();
    reserve(vector, dimension)?;
    for chunk in bytes.as_chunks::<4>().0 {
        let value = f32::from_le_bytes(*chunk);
        if !value.is_finite() {
            return Err(corrupt("DiskANN stored vector contains a non-finite value"));
        }
        vector.push(value);
    }
    Ok(())
}

pub(crate) fn with_decoded_vector(
    bytes: &[u8],
    dimension: usize,
    decode_buffer: &mut Vec<f32>,
    action: &mut dyn FnMut(StoredVector<'_>) -> Result<()>,
) -> Result<()> {
    // Preserve the checked dimension arithmetic even on a borrowed projection.
    checked_product(dimension, 4, "vector")?;
    if cfg!(target_endian = "little") {
        if let Ok(vector) = bytemuck::try_cast_slice::<u8, f32>(bytes) {
            // The sole authoritative length/finite check for this exact borrowed
            // slice. Core still matches its own GraphConfig dimension, but does
            // not rescan the proof before scoring or copying.
            let vector = ValidatedVector::new(vector, dimension).map_err(|error| match error {
                VectorValidationError::Dimension => {
                    corrupt("DiskANN vector has an invalid byte length")
                }
                VectorValidationError::NonFinite => {
                    corrupt("DiskANN stored vector contains a non-finite value")
                }
            })?;
            return action(StoredVector::Validated(vector));
        }
    }
    // Misaligned/big-endian values keep the checked LE decoder and its errors.
    // It does not manufacture a proof; core may recheck this uncommon copy path.
    decode_vector_into(bytes, dimension, decode_buffer)?;
    action(StoredVector::Unvalidated(decode_buffer))
}

pub(crate) fn validate_numeric_range(vector: &[f32], metric: DistanceType) -> Result<f64> {
    if vector.iter().any(|value| !value.is_finite()) {
        return Err(IndexError::new(
            "DiskANN vector contains a non-finite value",
        ));
    }
    let squared_norm: f64 = vector.iter().map(|&value| f64::from(value).powi(2)).sum();
    let (maximum, message) = match metric {
        // The triangle inequality gives ||a-b||² <= 4 * max(||a||²,||b||²).
        // This DiskANN-only restriction makes *all* accepted L2 pairs safe before
        // graph writes, rather than discovering overflow after allocation.
        DistanceType::L2 => (
            f64::from(f32::MAX) / 4.0,
            "DiskANN squared L2 requires squared norm <= f32::MAX/4 to avoid distance overflow",
        ),
        DistanceType::Cosine => (
            f64::from(f32::MAX),
            "DiskANN cosine norm would overflow float32",
        ),
        DistanceType::InnerProduct => {
            return Err(IndexError::new("DiskANN does not support inner product"))
        }
    };
    if !squared_norm.is_finite() || squared_norm > maximum {
        return Err(IndexError::new(message));
    }
    Ok(squared_norm)
}

pub(crate) fn normalize_input(
    vector: &mut [f32],
    dimension: usize,
    metric: DistanceType,
) -> Result<()> {
    if vector.len() != dimension {
        return Err(IndexError::new(format!(
            "dimension mismatch: expected {dimension}, got {}",
            vector.len()
        )));
    }
    let squared_norm = validate_numeric_range(vector, metric)?;
    if metric == DistanceType::Cosine {
        if !ops::ip_dist_f32(vector, vector).is_finite() {
            return Err(IndexError::new(
                "DiskANN cosine norm would overflow float32",
            ));
        }
        ops::normalize_f32(vector);
        if vector.iter().any(|value| !value.is_finite())
            || (squared_norm != 0.0 && vector.iter().all(|&value| value == 0.0))
        {
            return Err(IndexError::new(
                "DiskANN cosine normalization overflowed float32",
            ));
        }
    }
    Ok(())
}

pub(crate) fn validate_journal_mode(mode: &str) -> Result<()> {
    match mode {
        "delete" | "truncate" | "persist" | "memory" | "wal" => Ok(()),
        "off" => Err(IndexError::new(
            "DiskANN mutations require rollback journaling; journal_mode=OFF is not supported",
        )),
        _ => Err(corrupt(
            "DiskANN encountered an unsupported SQLite journal_mode",
        )),
    }
}

/// The wire layout discriminator stored in every descriptor.
///
/// The v2 layout stores tagless code slabs (raw packed codes, no per-slab
/// checksum tag). The unreleased v1 tagged-slab development format carries no
/// `quantization_layout` key at all, so it is rejected fail-closed when
/// `DiskAnnTable::open` compares the stored descriptor before any mutation.
pub(crate) const QUANTIZATION_LAYOUT: &str = "v2-tagless";

pub(crate) fn descriptor(space: &NamedVectorSpace, options: &DiskAnnOptions) -> serde_json::Value {
    serde_json::json!({
        "format_version": FORMAT_VERSION,
        "backend": "diskann",
        "quantization_layout": QUANTIZATION_LAYOUT,
        "dimension": space.dim,
        "vector_type": "float32",
        "metric": if space.distance_type == DistanceType::Cosine { "cosine" } else { "l2_squared" },
        "normalize": space.distance_type == DistanceType::Cosine,
        "adapter_version": "0.60",
        "atomic_write_protocol": "guard-two-row-v1",
        "deletion_policy": "immutable-versions-v1",
        "maintenance": "deferred-oneshot-v1",
        "options": {
            "degree": options.degree,
            "build_list_size": options.build_list_size,
            "search_list_size": options.search_list_size,
            "alpha": options.alpha,
            "cache_bytes": options.cache_bytes,
            "max_visits": options.max_visits,
            "quantization": options.quantization.as_str(),
        }
    })
}

/// Validates a stored descriptor against the virtual-table declaration.
///
/// `canonical` is the retained canonical serialization of `expected` (P3b),
/// produced once when the table was opened. A byte-equal stored descriptor
/// returns before the JSON parse. The `MAX_DESCRIPTOR_BYTES` bound is checked
/// first, so the "too large" error class never depends on the equality test, and
/// any length or byte difference falls through to the unchanged value
/// comparison below - a valid but differently-serialized descriptor is still
/// accepted, and every existing mismatch diagnostic is preserved.
pub(crate) fn validate_descriptor(
    bytes: &[u8],
    expected: &serde_json::Value,
    canonical: Option<&[u8]>,
) -> Result<()> {
    if bytes.len() > MAX_DESCRIPTOR_BYTES {
        return Err(corrupt("DiskANN descriptor is too large"));
    }
    if canonical == Some(bytes) {
        return Ok(());
    }
    let actual: serde_json::Value =
        serde_json::from_slice(bytes).map_err(|_| corrupt("DiskANN descriptor is invalid JSON"))?;
    if &actual != expected {
        // A descriptor written by the unreleased tagged-slab development format
        // has no quantization_layout key: reject it with its own diagnostic so a
        // stale database can never be read or mutated under the v2 wire layout.
        if actual.get("quantization_layout") != expected.get("quantization_layout") {
            return Err(corrupt(
                "DiskANN on-disk quantization layout is unsupported; this unreleased tagged-slab format never shipped, so the index must be recreated (drop the table and rebuild it)",
            ));
        }
        return Err(corrupt(
            "DiskANN descriptor does not match the virtual-table declaration",
        ));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::index_options::QuantizationMode;
    fn space(metric: DistanceType) -> NamedVectorSpace {
        NamedVectorSpace {
            vector_name: "embedding".into(),
            dim: 3,
            distance_type: metric,
            vector_type: VectorType::Float32,
        }
    }

    #[test]
    fn payload_projection_rejects_wrong_types_and_bounds_before_copying() {
        let vector = blob_projection("vector", 12, true);
        assert!(vector.contains("THEN length(vector) ELSE -1 END"));
        assert!(vector.contains("typeof(vector)='blob' AND length(vector)=12"));
        assert!(vector.ends_with("THEN vector ELSE NULL END"));
        let neighbors = blob_projection("neighbors", 328, false);
        assert!(neighbors.contains("length(neighbors)<=328"));
        assert!(neighbors.ends_with("THEN neighbors ELSE NULL END"));
        // A build-parameter column keeps SQLite on the typeof-only path (P5=128)
        // so a corrupt payload is never copied: it projects as SQL NULL.
        for column in ["degree", "build_list_size", "alpha_bits", "quantization"] {
            let projection = int_projection(column);
            assert_eq!(
                projection,
                format!("CASE WHEN typeof({column})='integer' THEN {column} ELSE NULL END")
            );
        }
    }

    #[test]
    fn vector_codec_is_little_endian_and_finite() {
        let vector = [1.25, -2.5, 0.0];
        let bytes = encode_vector(&vector).unwrap();
        assert_eq!(&bytes[..4], &1.25f32.to_le_bytes());
        assert_eq!(decode_vector(&bytes, 3).unwrap(), vector);
        assert!(decode_vector(&bytes[..11], 3).is_err());
        assert!(decode_vector(&f32::NAN.to_le_bytes(), 1).is_err());
        assert!(decode_vector(&f32::INFINITY.to_le_bytes(), 1).is_err());
    }

    #[test]
    fn borrowed_vector_decoder_lends_a_checked_proof_for_the_exact_slice() {
        if !cfg!(target_endian = "little") {
            return;
        }
        let values = [1.25f32, -2.5, -0.0];
        let bytes = bytemuck::cast_slice::<f32, u8>(&values);
        let mut buffer = Vec::new();
        let mut calls = 0;
        with_decoded_vector(bytes, 3, &mut buffer, &mut |vector| {
            calls += 1;
            assert!(matches!(vector, StoredVector::Validated(_)));
            let slice = vector.validate(3).unwrap();
            assert_eq!(slice.as_ptr(), values.as_ptr());
            assert_eq!(slice[2].to_bits(), (-0.0f32).to_bits());
            Ok(())
        })
        .unwrap();
        assert_eq!(calls, 1);
        assert_eq!(
            buffer.capacity(),
            0,
            "borrowed proof must not allocate a decode buffer"
        );
        let error = with_decoded_vector(bytes, 2, &mut buffer, &mut |_| {
            panic!("wrong-length value must not reach the callback");
        })
        .unwrap_err();
        assert_eq!(error.code, ffi::SQLITE_CORRUPT as i32);
        assert!(error.message.contains("invalid byte length"));
    }

    #[test]
    fn decoded_vector_copy_fallback_preserves_le_values_and_callback_errors() {
        let values = [1.25, -2.5, -0.0];
        let encoded = encode_vector(&values).unwrap();
        // u32 storage guarantees a four-byte-aligned base; offset one forces
        // the checked copy fallback even on a little-endian test host.
        let mut storage = [0u32; 4];
        let bytes = bytemuck::cast_slice_mut::<u32, u8>(&mut storage);
        bytes[1..13].copy_from_slice(&encoded);
        let mut buffer = Vec::new();
        with_decoded_vector(&bytes[1..13], 3, &mut buffer, &mut |vector| {
            assert!(matches!(vector, StoredVector::Unvalidated(_)));
            let slice = vector.validate(3).unwrap();
            assert_eq!(slice, values);
            assert_eq!(slice[2].to_bits(), (-0.0f32).to_bits());
            Ok(())
        })
        .unwrap();
        assert_eq!(buffer.len(), 3);
        let callback_error = IndexError::with_code(779, "original callback error");
        for offset in [0, 1] {
            bytes[offset..offset + 12].copy_from_slice(&encoded);
            let error =
                with_decoded_vector(&bytes[offset..offset + 12], 3, &mut buffer, &mut |_| {
                    Err(callback_error.clone())
                })
                .unwrap_err();
            assert_eq!(error, callback_error);
        }
    }

    #[test]
    fn decoded_vector_rejects_nonfinite_and_bad_lengths_before_callbacks() {
        let mut storage = [0u32; 3];
        let bytes = bytemuck::cast_slice_mut::<u32, u8>(&mut storage);
        let mut buffer = Vec::new();
        for offset in [0, 1] {
            for value in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
                let encoded = encode_vector(&[0.0, value]).unwrap();
                bytes[offset..offset + 8].copy_from_slice(&encoded);
                let error =
                    with_decoded_vector(&bytes[offset..offset + 8], 2, &mut buffer, &mut |_| {
                        panic!("non-finite value must not reach the callback")
                    })
                    .unwrap_err();
                assert_eq!(error.code, ffi::SQLITE_CORRUPT as i32);
                assert!(error
                    .message
                    .contains("stored vector contains a non-finite"));
            }
            for length in [0, 1, 4, 7, 9] {
                let error = with_decoded_vector(
                    &bytes[offset..offset + length],
                    2,
                    &mut buffer,
                    &mut |_| panic!("invalid length must not reach the callback"),
                )
                .unwrap_err();
                assert_eq!(error.code, ffi::SQLITE_CORRUPT as i32);
                assert!(error.message.contains("invalid byte length"));
            }
        }
    }

    #[test]
    fn maximum_adjacency_term_is_four_bytes_per_slot() {
        let options = DiskAnnOptions {
            degree: 10_000,
            ..DiskAnnOptions::default()
        };
        let physical = options.physical_degree();
        assert_eq!(physical, 13_000);
        // Format 6 adjacency is four bytes per slot, so the owner adjacency term
        // is a quarter of the Format-5 pair encoding.
        assert_eq!(physical * 4, 52_000);
        assert!(physical * 4 > 8 * 1024);
    }

    #[test]
    fn generation_keys_pack_into_the_positive_integer_primary_key_range() {
        assert_eq!(MAX_GENERATION_ID, 2_147_483_647);
        assert_eq!(MAX_GENERATION_ID, i32::MAX as u64);
        assert_eq!(pack_gen_key(1, 0).unwrap(), 4_294_967_296);
        assert_eq!(pack_gen_key(1, u32::MAX).unwrap(), 8_589_934_591);
        assert_eq!(pack_gen_key(2, 7).unwrap(), (2i64 << 32) + 7);
        assert_eq!(pack_gen_key(MAX_GENERATION_ID, u32::MAX).unwrap(), i64::MAX);
        assert_eq!(gen_key_bounds(1).unwrap(), (4_294_967_296, 8_589_934_591));
        let (low, high) = gen_key_bounds(MAX_GENERATION_ID).unwrap();
        assert_eq!(low, (MAX_GENERATION_ID << 32) as i64);
        assert_eq!(high, i64::MAX);
        assert!(low < high);
        // Zero, negative-as-unsigned and anything past the i32 bound fail closed.
        for bad in [0u64, MAX_GENERATION_ID + 1, u64::MAX] {
            let error = pack_gen_key(bad, 0).unwrap_err();
            assert_eq!(error.code, ffi::SQLITE_CORRUPT as i32);
            assert!(error.message.contains("out of range"));
            assert!(gen_key_bounds(bad).is_err());
        }
        // A packed key is never mistaken for an ordinary rowid or slab id.
        assert!(pack_gen_key(1, 0).unwrap() >= 4_294_967_296);
    }

    #[test]
    fn four_byte_adjacency_round_trips_and_rejects_unsafe_ids() {
        let ids = [0u32, 17, 20];
        let bytes = encode_u32_ids(&ids, 3, Some(2), 20).unwrap();
        assert_eq!(bytes.len(), 12);
        assert_eq!(&bytes[..4], &0u32.to_le_bytes());
        assert_eq!(&bytes[4..8], &17u32.to_le_bytes());
        assert_eq!(&bytes[8..12], &20u32.to_le_bytes());
        assert_eq!(decode_u32_ids(&bytes, 3, Some(2), 20).unwrap(), ids);
        // Envelope: whole four-byte slots, never past the physical degree.
        assert!(decode_u32_ids(&bytes, 2, None, 20).is_err());
        assert!(decode_u32_ids(&bytes[..11], 3, None, 20).is_err());
        assert_eq!(
            decode_u32_ids(&bytes[..0], 3, None, 20).unwrap(),
            Vec::<u32>::new()
        );
        // Duplicate, out-of-range, self/owner and over-degree lists all fail.
        for bad in [&[1u32, 1][..], &[21], &[2], &[0, 2]] {
            assert!(encode_u32_ids(bad, 3, Some(2), 20).is_err());
        }
        assert!(encode_u32_ids(&[0, 1, 2, 3], 3, None, 20).is_err());
        // Any single tampered slot fails closed at the decoder too.
        let mut swapped = bytes.clone();
        swapped[4..8].copy_from_slice(&21u32.to_le_bytes());
        assert!(decode_u32_ids(&swapped, 3, None, 20).is_err());
        swapped = bytes.clone();
        swapped[0..4].copy_from_slice(&2u32.to_le_bytes());
        assert!(decode_u32_ids(&swapped, 3, Some(2), 20).is_err());
        swapped = bytes.clone();
        swapped[4..8].copy_from_slice(&0u32.to_le_bytes());
        assert!(decode_u32_ids(&swapped, 3, None, 20).is_err());
    }

    #[test]
    fn descriptor_is_owned_versioned_and_options_sensitive() {
        let options = DiskAnnOptions::default();
        let expected = descriptor(&space(DistanceType::Cosine), &options);
        let bytes = serde_json::to_vec(&expected).unwrap();
        validate_descriptor(&bytes, &expected, None).unwrap();
        assert!(validate_descriptor(
            &bytes,
            &descriptor(&space(DistanceType::L2), &options),
            None
        )
        .is_err());
        let mut changed = options.clone();
        changed.cache_bytes *= 2;
        assert!(validate_descriptor(
            &bytes,
            &descriptor(&space(DistanceType::Cosine), &changed),
            None
        )
        .is_err());
        assert!(validate_descriptor(b"not-json", &expected, None).is_err());
        assert!(
            validate_descriptor(&vec![b' '; MAX_DESCRIPTOR_BYTES + 1], &expected, None).is_err()
        );
        assert_eq!(expected["adapter_version"], "0.60");
        assert_eq!(FORMAT_VERSION, 7);
        assert_eq!(expected["format_version"], 7);
        assert_eq!(expected["quantization_layout"], "v2-tagless");
        assert_eq!(expected["options"]["quantization"], "auto");
        // The quantization policy is descriptor-authoritative: a table declared
        // for one policy never accepts a database written for another.
        let mut sq8 = options.clone();
        sq8.quantization = QuantizationMode::Sq8;
        assert_eq!(
            descriptor(&space(DistanceType::Cosine), &sq8)["options"]["quantization"],
            "sq8"
        );
        assert!(validate_descriptor(
            &bytes,
            &descriptor(&space(DistanceType::Cosine), &sq8),
            None
        )
        .is_err());
        for mode in [
            QuantizationMode::Auto,
            QuantizationMode::None,
            QuantizationMode::Sq8,
            QuantizationMode::Sq4,
            QuantizationMode::Pq,
        ] {
            let mut changed = options.clone();
            changed.quantization = mode;
            assert_eq!(
                descriptor(&space(DistanceType::L2), &changed)["options"]["quantization"],
                mode.as_str()
            );
        }
        assert_eq!(expected["atomic_write_protocol"], "guard-two-row-v1");
        assert_eq!(expected["deletion_policy"], "immutable-versions-v1");
        assert_eq!(expected["maintenance"], "deferred-oneshot-v1");
        assert_eq!(expected["normalize"], true);
        let mut obsolete = expected.clone();
        obsolete["format_version"] = serde_json::json!(1);
        assert!(
            validate_descriptor(&serde_json::to_vec(&obsolete).unwrap(), &expected, None).is_err()
        );
        obsolete = expected.clone();
        obsolete["format_version"] = serde_json::json!(2);
        assert!(
            validate_descriptor(&serde_json::to_vec(&obsolete).unwrap(), &expected, None).is_err()
        );
        // The unreleased Format 6 layout is rejected fail-closed: its descriptor
        // carries format_version 6 and no per-generation build parameters.
        for version in [5, 6] {
            obsolete = expected.clone();
            obsolete["format_version"] = serde_json::json!(version);
            let error =
                validate_descriptor(&serde_json::to_vec(&obsolete).unwrap(), &expected, None)
                    .expect_err("an older layout version must fail closed");
            assert_eq!(error.code, ffi::SQLITE_CORRUPT as i32);
        }
        obsolete = expected.clone();
        obsolete["maintenance"] = serde_json::json!("drop-deleted-neighbors");
        assert!(
            validate_descriptor(&serde_json::to_vec(&obsolete).unwrap(), &expected, None).is_err()
        );
        obsolete = expected.clone();
        obsolete["atomic_write_protocol"] = serde_json::json!("guard-v1");
        assert!(
            validate_descriptor(&serde_json::to_vec(&obsolete).unwrap(), &expected, None).is_err()
        );
        // The unreleased v1 tagged-slab descriptor carries no layout key and is
        // rejected with its own fail-closed diagnostic.
        let mut tagged = expected.clone();
        tagged
            .as_object_mut()
            .expect("descriptor object")
            .remove("quantization_layout");
        let error = validate_descriptor(&serde_json::to_vec(&tagged).unwrap(), &expected, None)
            .expect_err("a tagged-slab descriptor must fail closed");
        assert!(error.message.contains("quantization layout"), "{error}");
        let mut wrong = expected.clone();
        wrong["quantization_layout"] = serde_json::json!("v1-tagged");
        let error = validate_descriptor(&serde_json::to_vec(&wrong).unwrap(), &expected, None)
            .expect_err("an unknown quantization layout must fail closed");
        assert!(error.message.contains("quantization layout"), "{error}");
    }

    /// P3b: retained canonical bytes short-circuit the parse on exact equality.
    #[test]
    fn canonical_descriptor_bytes_short_circuit_without_changing_the_validator() {
        let options = DiskAnnOptions::default();
        let expected = descriptor(&space(DistanceType::Cosine), &options);
        let canonical = serde_json::to_vec(&expected).unwrap();
        // 1. Byte-identical. The deliberately unrelated `expected` proves the
        // equality branch returns before parsing: the full validator would
        // reject this pair, so a parse here would fail the assertion.
        validate_descriptor(
            &canonical,
            &serde_json::json!({"unrelated": true}),
            Some(&canonical),
        )
        .unwrap();
        validate_descriptor(&canonical, &expected, Some(&canonical)).unwrap();
        // 2. A valid descriptor serialized differently (pretty-printed, same
        // value) is still accepted: the byte comparison misses and the existing
        // parse path decides.
        let pretty = serde_json::to_vec_pretty(&expected).unwrap();
        assert_ne!(pretty, canonical);
        validate_descriptor(&pretty, &expected, Some(&canonical)).unwrap();
        // 3. Invalid JSON still fails with the unchanged error class and message.
        let error = validate_descriptor(b"not-json", &expected, Some(&canonical))
            .expect_err("invalid JSON must fail even with retained canonical bytes");
        assert_eq!(error.code, ffi::SQLITE_CORRUPT as i32);
        assert_eq!(error.message, "DiskANN descriptor is invalid JSON");
        // The length bound runs before the byte comparison, so an oversized
        // payload keeps its own "too large" class.
        let oversized = vec![b' '; MAX_DESCRIPTOR_BYTES + 1];
        let error = validate_descriptor(&oversized, &expected, Some(&canonical))
            .expect_err("an oversized descriptor must fail before any comparison");
        assert_eq!(error.code, ffi::SQLITE_CORRUPT as i32);
        assert_eq!(error.message, "DiskANN descriptor is too large");
        // A valid but different descriptor still hits the mismatch diagnostic,
        // so the fast path never masks a real change.
        let other = serde_json::to_vec(&descriptor(&space(DistanceType::L2), &options)).unwrap();
        let error = validate_descriptor(&other, &expected, Some(&canonical))
            .expect_err("a different declared descriptor must still be rejected");
        assert_eq!(error.code, ffi::SQLITE_CORRUPT as i32);
        assert_eq!(
            error.message,
            "DiskANN descriptor does not match the virtual-table declaration"
        );
    }

    #[test]
    fn prewrite_numeric_ranges_are_finite_and_metric_specific() {
        assert_eq!(
            validate_numeric_range(&[0.0, 0.0], DistanceType::Cosine).unwrap(),
            0.0
        );
        assert!(validate_numeric_range(&[f32::NAN], DistanceType::L2).is_err());
        assert!(validate_numeric_range(&[f32::INFINITY], DistanceType::Cosine).is_err());
        assert!(validate_numeric_range(&[f32::MAX], DistanceType::Cosine).is_err());
        let large = [1.0e19f32];
        assert!(validate_numeric_range(&large, DistanceType::Cosine).is_ok());
        let error = validate_numeric_range(&large, DistanceType::L2).unwrap_err();
        assert!(error.message.contains("squared norm <= f32::MAX/4"));
        assert!(validate_numeric_range(&[8.0e18f32], DistanceType::L2).is_ok());
        assert!(validate_numeric_range(&[1.0], DistanceType::InnerProduct).is_err());
    }

    #[test]
    fn journal_policy_requires_rollback_without_changing_settings() {
        for mode in ["delete", "truncate", "persist", "memory", "wal"] {
            validate_journal_mode(mode).unwrap();
        }
        let error = validate_journal_mode("off").unwrap_err();
        assert!(error.message.contains("journal_mode=OFF"));
        assert!(validate_journal_mode("unknown").is_err());
    }
    #[test]
    fn input_normalization_matches_single_and_keeps_zero_finite() {
        let mut l2 = [1.0, 2.0, 3.0];
        normalize_input(&mut l2, 3, DistanceType::L2).unwrap();
        assert_eq!(l2, [1.0, 2.0, 3.0]);
        let mut cosine = [3.0, 4.0, 0.0];
        let mut expected = cosine;
        ops::normalize_f32(&mut expected);
        normalize_input(&mut cosine, 3, DistanceType::Cosine).unwrap();
        assert_eq!(cosine, expected);
        let mut zero = [0.0; 3];
        normalize_input(&mut zero, 3, DistanceType::Cosine).unwrap();
        assert!(zero.iter().all(|value| value.is_finite()));
        assert!(normalize_input(&mut l2, 2, DistanceType::L2).is_err());
        assert!(normalize_input(&mut [f32::NAN], 1, DistanceType::L2).is_err());
        assert!(normalize_input(&mut [f32::MAX], 1, DistanceType::Cosine).is_err());
    }

    #[test]
    fn checked_size_and_id_boundaries() {
        assert_eq!(checked_id(MAX_ID).unwrap(), i64::MAX);
        assert!(checked_id(MAX_ID + 1).is_err());
        assert!(checked_increment(MAX_ID, "ID").is_err());
        assert!(checked_product(usize::MAX, 4, "vector").is_err());
        assert_eq!(checked_increment(0, "revision").unwrap(), 1);
    }
}
