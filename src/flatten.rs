//! FLATTEN OLS (Ordinary Least Squares) plane removal for heightmaps.
//!
//! Direct port of `MResource::flatten_ols` / `unflatten_ols` and helpers.

use crate::format::{FLATTEN_SECTION_HEADER_SIZE, FLATTEN_SECTION_WIDTH};
use crate::half::{float_to_half, half_to_float};
use crate::header::read_u16;
use crate::{Error, Result};

/// A 3x3 matrix stored in row-major order.
#[derive(Debug, Clone, Copy)]
struct Mat3 {
    m: [[f64; 3]; 3],
}

impl Mat3 {
    fn new(rows: [[f64; 3]; 3]) -> Self {
        Self { m: rows }
    }

    fn inverse(&self) -> Self {
        let m = &self.m;
        let det = m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1])
            - m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0])
            + m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0]);
        let inv_det = 1.0 / det;
        let mut out = [[0.0; 3]; 3];
        out[0][0] = (m[1][1] * m[2][2] - m[1][2] * m[2][1]) * inv_det;
        out[0][1] = (m[0][2] * m[2][1] - m[0][1] * m[2][2]) * inv_det;
        out[0][2] = (m[0][1] * m[1][2] - m[0][2] * m[1][1]) * inv_det;
        out[1][0] = (m[1][2] * m[2][0] - m[1][0] * m[2][2]) * inv_det;
        out[1][1] = (m[0][0] * m[2][2] - m[0][2] * m[2][0]) * inv_det;
        out[1][2] = (m[0][2] * m[1][0] - m[0][0] * m[1][2]) * inv_det;
        out[2][0] = (m[1][0] * m[2][1] - m[1][1] * m[2][0]) * inv_det;
        out[2][1] = (m[0][1] * m[2][0] - m[0][0] * m[2][1]) * inv_det;
        out[2][2] = (m[0][0] * m[1][1] - m[0][1] * m[1][0]) * inv_det;
        Self { m: out }
    }

    fn xform(&self, v: [f64; 3]) -> [f64; 3] {
        let m = &self.m;
        [
            m[0][0] * v[0] + m[0][1] * v[1] + m[0][2] * v[2],
            m[1][0] * v[0] + m[1][1] * v[1] + m[1][2] * v[2],
            m[2][0] * v[0] + m[2][1] * v[1] + m[2][2] * v[2],
        ]
    }
}

fn get_sumx(n: u64) -> u64 {
    let n = n - 1;
    (n * (n + 1) / 2) * (n + 1)
}

/// Sum of `i * j` over `0..n x 0..n`: `(n(n-1)/2)^2`.
fn get_sumxy(n: u64) -> u64 {
    let s = n * (n - 1) / 2;
    s * s
}

fn get_sumx2(n: u64) -> u64 {
    let mut sum = 0u64;
    for i in 0..n {
        sum += i * i;
    }
    sum * n
}

/// Inclusive pixel region.
#[derive(Debug, Clone, Copy)]
struct Region {
    left: u32,
    right: u32,
    top: u32,
    bottom: u32,
}

/// Subtract a least-squares plane from each 8x8 section. Returns the FLATTEN
/// payload: 1 byte `devision_log2` followed by `devision^2` 4-byte section
/// headers (two half-float coefficients each).
///
/// Also returns the largest error introduced by rounding the residuals
/// (`sample - plane`) to `f32`. A caller that needs a bounded reconstruction
/// error must budget for it. Sections whose plane does not fit in half
/// floats are stored with zero coefficients (left unflattened).
pub fn flatten_ols(data: &mut [f32], width: u32, devision: u16) -> Result<(Vec<u8>, f64)> {
    if devision == 0 || (devision & (devision - 1)) != 0 {
        return Err(Error::BadFlatten(format!(
            "devision {devision} is not a power of two"
        )));
    }
    let section_width = width / devision as u32;
    if section_width == 0 {
        return Err(Error::BadFlatten("section width is zero".into()));
    }
    let n = section_width as u64;
    let sumx = get_sumx(n) as f64;
    let sumx2 = get_sumx2(n) as f64;
    let sumxy = get_sumxy(n) as f64;
    let matrix_a_inv = Mat3::new([
        [sumx2, sumxy, sumx],
        [sumxy, sumx2, sumx],
        [sumx, sumx, (section_width * section_width) as f64],
    ])
    .inverse();

    let mut out = Vec::with_capacity(
        1 + (devision as usize) * (devision as usize) * FLATTEN_SECTION_HEADER_SIZE,
    );
    let devision_log2 = devision.trailing_zeros() as u8;
    if devision_log2 == 0 || devision_log2 > 15 {
        return Err(Error::BadFlatten(format!(
            "devision_log2 {devision_log2} out of range"
        )));
    }
    out.push(devision_log2);

    let mut max_rounding_error = 0.0f64;
    for dy in 0..devision as u32 {
        for dx in 0..devision as u32 {
            let region = Region {
                left: dx * section_width,
                right: (dx + 1) * section_width - 1,
                top: dy * section_width,
                bottom: (dy + 1) * section_width - 1,
            };
            let (header, err) = flatten_section(data, region, width, &matrix_a_inv);
            max_rounding_error = max_rounding_error.max(err);
            out.extend_from_slice(&header.to_le_bytes());
        }
    }

    Ok((out, max_rounding_error))
}

/// Returns the section header and the largest residual rounding error.
fn flatten_section(data: &mut [f32], region: Region, window_width: u32, inv: &Mat3) -> (u32, f64) {
    // If any pixel is a hole, emit a NaN sentinel header and skip the section.
    // Note: the upstream C++ code has a bug here (uses an uninitialized
    // variable); we implement the intended behavior.
    for gy in region.top..=region.bottom {
        for gx in region.left..=region.right {
            let idx = (gx + gy * window_width) as usize;
            if data[idx].is_nan() {
                let nan_half = float_to_half(f32::NAN);
                return ((nan_half as u32) | ((nan_half as u32) << 16), 0.0);
            }
        }
    }

    let mut sumxz = 0.0f64;
    let mut sumyz = 0.0f64;
    let mut sumz = 0.0f64;
    for gy in region.top..=region.bottom {
        for gx in region.left..=region.right {
            let idx = (gx + gy * window_width) as usize;
            let x = (gx - region.left) as f64;
            let y = (gy - region.top) as f64;
            let z = data[idx] as f64;
            sumxz += z * x;
            sumyz += z * y;
            sumz += z;
        }
    }
    let b = inv.xform([sumxz, sumyz, sumz]);
    let b1_half = float_to_half(b[0] as f32);
    let b2_half = float_to_half(b[1] as f32);
    // Convert back so encode/decode use the same values.
    let b1 = half_to_float(b1_half);
    let b2 = half_to_float(b2_half);
    // A slope beyond half-float range becomes infinite and would destroy the
    // samples; leave the section unflattened (zero plane).
    if !b1.is_finite() || !b2.is_finite() {
        return (0, 0.0);
    }

    let mut max_err = 0.0f64;
    for gy in region.top..=region.bottom {
        for gx in region.left..=region.right {
            let idx = (gx + gy * window_width) as usize;
            let x = (gx - region.left) as f32;
            let y = (gy - region.top) as f32;
            let plane = b1 * x + b2 * y;
            let original = data[idx];
            let residual = original - plane;
            // Exact residual vs the f32 residual QTQ will actually see.
            let err = (f64::from(residual) - (f64::from(original) - f64::from(plane))).abs();
            // `max` would drop a NaN (e.g. an infinite residual); keep it.
            max_err = if err.is_nan() {
                f64::INFINITY
            } else {
                max_err.max(err)
            };
            data[idx] = residual;
        }
    }

    ((b1_half as u32) | ((b2_half as u32) << 16), max_err)
}

/// Add back the least-squares plane to each section. `headers` is the FLATTEN
/// payload produced by `flatten_ols` (including the leading `devision_log2`
/// byte).
pub fn unflatten_ols(data: &mut [f32], width: u32, headers: &[u8]) -> Result<()> {
    if headers.is_empty() {
        return Err(Error::BadFlatten("empty FLATTEN header".into()));
    }

    let expected_data = (width as usize)
        .checked_mul(width as usize)
        .ok_or_else(|| Error::BadFlatten("width squared overflow".into()))?;
    if data.len() != expected_data {
        return Err(Error::BadFlatten(format!(
            "expected {expected_data} height samples, got {}",
            data.len()
        )));
    }

    let devision_log2 = headers[0];
    if devision_log2 == 0 || devision_log2 > 15 {
        return Err(Error::BadFlatten(format!(
            "devision_log2 {devision_log2} out of range"
        )));
    }

    let devision = 1u32 << devision_log2;
    let expected_devision = devision_for_width(width)? as u32;
    if devision != expected_devision {
        return Err(Error::BadFlatten(format!(
            "devision {devision} does not match width {width} (expected {expected_devision})"
        )));
    }

    let section_width = width / devision;
    if section_width == 0 || section_width != FLATTEN_SECTION_WIDTH {
        return Err(Error::BadFlatten("invalid FLATTEN section width".into()));
    }

    let expected = 1 + (devision as usize) * (devision as usize) * FLATTEN_SECTION_HEADER_SIZE;
    if headers.len() < expected {
        return Err(Error::BadFlatten(format!(
            "FLATTEN header too short: expected {expected}, got {}",
            headers.len()
        )));
    }

    let mut hi = 1;
    for dy in 0..devision {
        for dx in 0..devision {
            let region = Region {
                left: dx * section_width,
                right: (dx + 1) * section_width - 1,
                top: dy * section_width,
                bottom: (dy + 1) * section_width - 1,
            };
            let b1_half = read_u16(headers, hi);
            let b2_half = read_u16(headers, hi + 2);
            hi += FLATTEN_SECTION_HEADER_SIZE;
            unflatten_section(data, region, width, b1_half, b2_half);
        }
    }

    Ok(())
}

fn unflatten_section(
    data: &mut [f32],
    region: Region,
    window_width: u32,
    b1_half: u16,
    b2_half: u16,
) {
    let b1 = half_to_float(b1_half);
    let b2 = half_to_float(b2_half);
    if b1.is_nan() || b2.is_nan() {
        return; // hole section
    }

    for gy in region.top..=region.bottom {
        for gx in region.left..=region.right {
            let idx = (gx + gy * window_width) as usize;
            let x = (gx - region.left) as f32;
            let y = (gy - region.top) as f32;
            data[idx] += b1 * x + b2 * y;
        }
    }
}

/// Compute the devision value for a given width, matching the upstream logic.
pub fn devision_for_width(width: u32) -> Result<u16> {
    let devision = width / FLATTEN_SECTION_WIDTH;
    if devision == 0 || (devision & (devision - 1)) != 0 {
        return Err(Error::BadFlatten(format!(
            "width {width} does not yield a power-of-two devision"
        )));
    }

    Ok(devision as u16)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn flatten_roundtrip_plane() {
        let width = 16u32;
        let devision = devision_for_width(width).unwrap();
        let mut data = Vec::new();
        for y in 0..width {
            for x in 0..width {
                data.push(2.0 * x as f32 + 3.0 * y as f32);
            }
        }
        let original = data.clone();
        let (headers, _) = flatten_ols(&mut data, width, devision).unwrap();
        // The plane model drops the b3 intercept, so each section retains its
        // constant offset after flattening. The round-trip must still restore
        // the original values.
        unflatten_ols(&mut data, width, &headers).unwrap();
        for (a, b) in original.iter().zip(data.iter()) {
            assert!((a - b).abs() < 0.1, "expected {a}, got {b}");
        }
    }

    #[test]
    fn flatten_skips_hole_sections() {
        let width = 16u32;
        let devision = devision_for_width(width).unwrap();
        let mut data = vec![1.0f32; (width * width) as usize];
        data[0] = f32::NAN; // hole in first section
        let (headers, _) = flatten_ols(&mut data, width, devision).unwrap();
        // First section header should be NaN sentinel.
        let b1 = read_u16(&headers, 1);
        assert!(half_to_float(b1).is_nan());
        // Unflatten should not modify the hole section.
        let before = data.clone();
        unflatten_ols(&mut data, width, &headers).unwrap();
        assert!(data[0].is_nan());
        assert_eq!(data[1], before[1]);
    }

    #[test]
    fn flatten_skips_overflowing_slope() {
        let width = 16u32;
        let devision = devision_for_width(width).unwrap();
        let mut data: Vec<f32> = (0..width * width)
            .map(|i| 100_000.0 * (i % width) as f32)
            .collect();
        let original = data.clone();
        let (headers, _) = flatten_ols(&mut data, width, devision).unwrap();
        assert!(data.iter().all(|v| v.is_finite()));
        unflatten_ols(&mut data, width, &headers).unwrap();
        assert_eq!(data, original);
    }
}
