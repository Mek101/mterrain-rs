//! Heightmap body pipeline shared by the MResource payload
//! (`encode_heightmap` / `decode`) and tiled records: min/max scan, optional
//! FLATTEN plane removal, QTQ quantization, or raw f32 samples.
//!
//! The body excludes any outer header and file compression.

use std::borrow::Cow;

use crate::flatten;
use crate::format::{
    FLAG_COMPRESSION_QTQ, FLAG_FLATTEN_OLS, FLAG_PARENT_RESIDUAL, FLATTEN_MIN_HEIGHT_DIFF,
    FLATTEN_SECTION_HEADER_SIZE, FLATTEN_SECTION_WIDTH,
};
use crate::qtq;
use crate::{Error, Result};

/// Smallest width FLATTEN can be applied to: it needs at least 2x2 sections
/// of `FLATTEN_SECTION_WIDTH` pixels (a single section encodes as
/// `devision_log2 = 0`, which the format reserves as invalid).
const MIN_FLATTEN_WIDTH: u32 = FLATTEN_SECTION_WIDTH * 2;

/// Smallest width QTQ can encode.
const MIN_QTQ_WIDTH: u32 = 2;

/// An encoded heightmap body and the values for its surrounding header.
pub(crate) struct EncodedBody {
    /// `FLAG_COMPRESSION_QTQ`, `FLAG_FLATTEN_OLS` and/or
    /// `FLAG_PARENT_RESIDUAL`.
    pub flags: u16,
    pub body: Vec<u8>,
    /// Non-hole minimum, or NaN if every sample is a hole.
    pub min: f32,
    /// Non-hole maximum, or NaN if every sample is a hole.
    pub max: f32,
}

/// Non-hole min/max of `floats`, rejecting infinities. Both are NaN if every
/// sample is a hole.
fn find_min_max(floats: &[f32]) -> Result<(f32, f32)> {
    let mut min = f32::NAN;
    let mut max = f32::NAN;

    for &v in floats {
        if v.is_infinite() {
            return Err(Error::NonFiniteHeight(
                "heightmap contains an infinite sample".into(),
            ));
        }

        // f32::min/max ignore a NaN operand, so holes are skipped and the
        // NaN seed is replaced by the first real sample.
        min = min.min(v);
        max = max.max(v);
    }

    Ok((min, max))
}

/// Encode a `width x width` heightmap body.
pub(crate) fn encode_body(
    floats: &[f32],
    width: u32,
    accuracy: f32,
    compress_qtq: bool,
) -> Result<EncodedBody> {
    encode_body_with_parent(floats, width, accuracy, compress_qtq, None)
}

/// [`encode_body`] that may also encode QTQ leaves against `prediction`
/// (ignored in lossless mode).
pub(crate) fn encode_body_with_parent(
    floats: &[f32],
    width: u32,
    accuracy: f32,
    compress_qtq: bool,
    prediction: Option<&[f32]>,
) -> Result<EncodedBody> {
    qtq::validate_accuracy(accuracy)?;
    let expected = (width as usize)
        .checked_mul(width as usize)
        .ok_or(Error::BadWidth(width))?;

    if floats.len() != expected {
        return Err(Error::BadDataLength {
            expected,
            got: floats.len(),
        });
    }
    let (min, max) = find_min_max(floats)?;

    let mut flags = 0u16;
    let mut body = Vec::new();
    // QTQ needs at least 2x2 samples; a 1x1 map is stored raw.
    if compress_qtq && width >= MIN_QTQ_WIDTH {
        let mut working: Cow<[f32]> = Cow::Borrowed(floats);
        let mut qtq_accuracy = accuracy;

        // NaN (all holes) fails the comparison and skips FLATTEN. Lossless
        // mode skips it too: rounding the residuals to f32 is not exact.
        if accuracy > 0.0 && width >= MIN_FLATTEN_WIDTH && max - min > FLATTEN_MIN_HEIGHT_DIFF {
            let mut flat = floats.to_vec();
            let devision = flatten::devision_for_width(width)?;
            let (header, rounding_error) = flatten::flatten_ols(&mut flat, width, devision)?;

            // Residual rounding eats into the accuracy budget; if it uses
            // it all up, FLATTEN cannot honour the requested accuracy.
            let budget = f64::from(accuracy) - rounding_error;
            if budget > 0.0 {
                let mut a = budget as f32;
                if f64::from(a) > budget {
                    a = f32::from_bits(a.to_bits() - 1);
                }
                if a > 0.0 {
                    qtq_accuracy = a;
                    body = header;
                    flags |= FLAG_FLATTEN_OLS;
                    working = Cow::Owned(flat);
                }
            }
        }

        flags |= FLAG_COMPRESSION_QTQ;
        let parent = prediction
            .filter(|_| accuracy > 0.0)
            .map(|prediction| qtq::ParentRef {
                original: floats,
                prediction,
                accuracy,
            });
        let (tree, used_parent) =
            qtq::compress_qtq_with_parent(&working, width, qtq_accuracy, parent.as_ref())?;
        if used_parent {
            flags |= FLAG_PARENT_RESIDUAL;
        }
        body.extend_from_slice(&tree);
    } else {
        body.reserve_exact(floats.len() * 4);
        for v in floats {
            body.extend_from_slice(&v.to_le_bytes());
        }
    }

    Ok(EncodedBody {
        flags,
        body,
        min,
        max,
    })
}

/// Decode a `width x width` heightmap body. Only `FLAG_COMPRESSION_QTQ` and
/// `FLAG_FLATTEN_OLS` in `flags` are interpreted; the body must be consumed
/// exactly. `prediction` is required by bodies with Parent leaves.
pub(crate) fn decode_body(
    body: &[u8],
    width: u32,
    flags: u16,
    prediction: Option<&[f32]>,
) -> Result<Vec<f32>> {
    let decompress = |tree: &[u8]| match prediction {
        Some(prediction) => qtq::decompress_qtq_with_parent(tree, width, prediction),
        None => qtq::decompress_qtq(tree, width).map(|floats| (floats, Vec::new())),
    };
    let pixels = (width as usize)
        .checked_mul(width as usize)
        .ok_or(Error::BadWidth(width))?;

    if flags & FLAG_COMPRESSION_QTQ == 0 {
        if flags & FLAG_FLATTEN_OLS != 0 {
            return Err(Error::BadFlags("FLATTEN requires QTQ".into()));
        }

        let expected = pixels.checked_mul(4).ok_or(Error::BadWidth(width))?;
        if body.len() != expected {
            return Err(Error::BadDataLength {
                expected,
                got: body.len(),
            });
        }

        return Ok(body
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| f32::from_le_bytes(*c))
            .collect());
    }

    if flags & FLAG_FLATTEN_OLS == 0 {
        return Ok(decompress(body)?.0);
    }

    // FLATTEN header: devision_log2 then devision^2 section headers. The
    // division is fully determined by the width, so validate it before
    // decoding the QTQ tree.
    let devision_log2 = *body
        .first()
        .ok_or_else(|| Error::BadFlatten("empty FLATTEN data".into()))?;
    let expected_log2 = flatten::devision_for_width(width)?.trailing_zeros();
    if u32::from(devision_log2) != expected_log2 {
        return Err(Error::BadFlatten(format!(
            "devision_log2 {devision_log2} does not match width {width} (expected {expected_log2})"
        )));
    }

    let devision = 1usize << devision_log2;
    let flatten_size = devision
        .checked_mul(devision)
        .and_then(|n| n.checked_mul(FLATTEN_SECTION_HEADER_SIZE))
        .and_then(|n| n.checked_add(1))
        .ok_or_else(|| Error::BadFlatten("FLATTEN header size overflow".into()))?;
    if body.len() < flatten_size {
        return Err(Error::BadFlatten("FLATTEN header too short".into()));
    }

    let (header, qtq_data) = body.split_at(flatten_size);
    let (mut floats, parent_samples) = decompress(qtq_data)?;
    flatten::unflatten_ols(&mut floats, width, header)?;
    for (i, v) in parent_samples {
        floats[i] = v;
    }
    Ok(floats)
}

/// Serialize f32 samples as little-endian bytes.
pub(crate) fn to_le_bytes(floats: &[f32]) -> Vec<u8> {
    floats.iter().flat_map(|v| v.to_le_bytes()).collect()
}

/// Parse little-endian f32 bytes; `data.len()` must be a multiple of 4.
pub(crate) fn from_le_bytes(data: &[u8]) -> Result<Vec<f32>> {
    if !data.len().is_multiple_of(4) {
        return Err(Error::BadDataLength {
            expected: data.len() / 4 * 4,
            got: data.len(),
        });
    }

    Ok(data
        .as_chunks::<4>()
        .0
        .iter()
        .map(|c| f32::from_le_bytes(*c))
        .collect())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn small_widths_with_large_range_skip_flatten() {
        for width in [2u32, 4, 8] {
            let floats: Vec<f32> = (0..width * width).map(|i| i as f32 * 5.0).collect();
            let enc = encode_body(&floats, width, 0.01, true).unwrap();
            assert_eq!(enc.flags & FLAG_FLATTEN_OLS, 0, "width {width}");

            let dec = decode_body(&enc.body, width, enc.flags, None).unwrap();
            for (a, b) in floats.iter().zip(&dec) {
                assert!((a - b).abs() <= 0.01 + 1e-4, "width {width}: {a} vs {b}");
            }
        }
    }

    #[test]
    fn flatten_used_from_width_16() {
        let width = 16u32;
        let floats: Vec<f32> = (0..width * width).map(|i| i as f32).collect();
        let enc = encode_body(&floats, width, 0.01, true).unwrap();
        assert_ne!(enc.flags & FLAG_FLATTEN_OLS, 0);
    }

    #[test]
    fn invalid_accuracy_rejected() {
        let floats = vec![0.0f32; 16];
        for acc in [f32::NAN, -1.0, f32::INFINITY] {
            assert!(matches!(
                encode_body(&floats, 4, acc, true),
                Err(Error::InvalidArgument(_))
            ));
        }
    }
}
