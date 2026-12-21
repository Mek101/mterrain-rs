//! Helpers for producing the per-level tiles of a LOD tape.
//!
//! Level `k` of a tiled tape is a box-filter resample of the level-0 map to
//! the level's target grid size (`count_x * logical_k` per axis), so the tile
//! count stays constant across levels. Stored tiles keep a power-of-two side
//! (`stored_side >> k`) and a constant halo border, leaving the unique logical
//! core `stored_side >> k - border`. Coarse samples no longer sit on the
//! level-0 lattice, so the consumer must stitch seams between LOD levels.

use crate::{Error, Result};

fn expected_len(width: u32, height: u32) -> Result<usize> {
    (width as usize)
        .checked_mul(height as usize)
        .and_then(|n| n.checked_mul(4))
        .ok_or_else(|| Error::BadMetadata("grid byte length overflow".into()))
}

/// Box (area-average) resample a little-endian f32 grid from
/// `src_width x src_height` to `dst_width x dst_height`.
///
/// Each destination sample is the coverage-weighted average of every source
/// sample under it; NaN holes are skipped, and a destination whose footprint
/// contains only holes is NaN. Pass the level-0 grid (already normalized, as
/// `TileWriter` does with `2^n + 1` inputs) so the source dimensions match the
/// tape metadata.
pub fn resample(
    data: &[u8],
    src_width: u32,
    src_height: u32,
    dst_width: u32,
    dst_height: u32,
) -> Result<Vec<u8>> {
    if src_width == 0 || src_height == 0 || dst_width == 0 || dst_height == 0 {
        return Err(Error::BadWidth(0));
    }
    let expected = expected_len(src_width, src_height)?;
    if data.len() != expected {
        return Err(Error::BadDataLength {
            expected,
            got: data.len(),
        });
    }

    let x_scale = src_width as f64 / dst_width as f64;
    let y_scale = src_height as f64 / dst_height as f64;
    let mut out = Vec::with_capacity(expected_len(dst_width, dst_height)?);

    for dy in 0..dst_height {
        let y0 = dy as f64 * y_scale;
        let y1 = (dy + 1) as f64 * y_scale;

        for dx in 0..dst_width {
            let x0 = dx as f64 * x_scale;
            let x1 = (dx + 1) as f64 * x_scale;
            let mut sum = 0.0f64;
            let mut weight = 0.0f64;
            let sx0 = x0.floor() as i64;
            let sx1 = (x1.ceil() as i64).min(src_width as i64);
            let sy0 = y0.floor() as i64;
            let sy1 = (y1.ceil() as i64).min(src_height as i64);

            for sy in sy0..sy1 {
                let wy = (y1.min((sy + 1) as f64) - y0.max(sy as f64)).max(0.0);

                for sx in sx0..sx1 {
                    let wx = (x1.min((sx + 1) as f64) - x0.max(sx as f64)).max(0.0);
                    if wx <= 0.0 || wy <= 0.0 {
                        continue;
                    }

                    let src = ((sy as usize) * (src_width as usize) + sx as usize) * 4;
                    let v = f32::from_le_bytes([
                        data[src],
                        data[src + 1],
                        data[src + 2],
                        data[src + 3],
                    ]);
                    if !v.is_nan() {
                        let w = wx * wy;
                        sum += v as f64 * w;
                        weight += w;
                    }
                }
            }
            let value = if weight > 0.0 {
                (sum / weight) as f32
            } else {
                f32::NAN
            };
            out.extend_from_slice(&value.to_le_bytes());
        }
    }
    Ok(out)
}

/// Cut stored tile `(tx, ty)` out of a level grid, ready for
/// `TileWriter::add_tile`.
///
/// The tile is `stored_side * stored_side` little-endian f32 values. Its
/// logical core starts at level pixel `(tx, ty) * (stored_side - border)`,
/// with `border / 2` (floor) halo pixels before it on each axis and the rest
/// after; when `border` is odd, the extra pixel goes after (right/bottom).
/// Samples outside the level grid are NaN.
pub fn extract_tile(
    level_data: &[u8],
    level_width: u32,
    level_height: u32,
    tx: u32,
    ty: u32,
    stored_side: u32,
    border: u8,
) -> Result<Vec<u8>> {
    if stored_side == 0 || border as u32 >= stored_side {
        return Err(Error::BadMetadata(format!(
            "border {border} must be smaller than stored size {stored_side}"
        )));
    }
    let expected = expected_len(level_width, level_height)?;
    if level_data.len() != expected {
        return Err(Error::BadDataLength {
            expected,
            got: level_data.len(),
        });
    }
    let logical = (stored_side - border as u32) as i64;
    let left = (border / 2) as i64;
    let x0 = tx as i64 * logical - left;
    let y0 = ty as i64 * logical - left;
    let side = stored_side as usize;
    let nan = f32::NAN.to_le_bytes();
    let mut out = Vec::with_capacity(expected_len(stored_side, stored_side)?);
    for sy in 0..side as i64 {
        let gy = y0 + sy;
        for sx in 0..side as i64 {
            let gx = x0 + sx;
            if gx >= 0 && gy >= 0 && gx < level_width as i64 && gy < level_height as i64 {
                let src = ((gy as usize) * (level_width as usize) + gx as usize) * 4;
                out.extend_from_slice(&level_data[src..src + 4]);
            } else {
                out.extend_from_slice(&nan);
            }
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn grid(w: u32, h: u32) -> Vec<u8> {
        (0..h)
            .flat_map(|y| (0..w).map(move |x| (y * 1000 + x) as f32))
            .flat_map(f32::to_le_bytes)
            .collect()
    }

    fn at(data: &[u8], w: u32, x: u32, y: u32) -> f32 {
        let i = ((y * w + x) * 4) as usize;
        f32::from_le_bytes(data[i..i + 4].try_into().unwrap())
    }

    #[test]
    fn resample_identity_copies_grid() {
        let (w, h) = (8, 6);
        let data = grid(w, h);
        let out = resample(&data, w, h, w, h).unwrap();
        assert_eq!(out, data);
    }

    #[test]
    fn resample_averages_a_block() {
        // 2x2 -> 1x1 averages all four samples.
        let data: Vec<u8> = [1.0f32, 2.0, 3.0, 4.0]
            .into_iter()
            .flat_map(f32::to_le_bytes)
            .collect();
        let out = resample(&data, 2, 2, 1, 1).unwrap();
        let v = f32::from_le_bytes(out[0..4].try_into().unwrap());
        assert_eq!(v, 2.5);
    }

    #[test]
    fn resample_skips_nan_holes() {
        let data: Vec<u8> = [f32::NAN, 2.0f32, 3.0, 4.0]
            .into_iter()
            .flat_map(f32::to_le_bytes)
            .collect();
        let out = resample(&data, 2, 2, 1, 1).unwrap();
        let v = f32::from_le_bytes(out[0..4].try_into().unwrap());
        assert_eq!(v, 3.0); // (2 + 3 + 4) / 3
    }

    #[test]
    fn resample_all_nan_stays_nan() {
        let data: Vec<u8> = [f32::NAN; 4]
            .into_iter()
            .flat_map(f32::to_le_bytes)
            .collect();
        let out = resample(&data, 2, 2, 1, 1).unwrap();
        let v = f32::from_le_bytes(out[0..4].try_into().unwrap());
        assert!(v.is_nan());
    }

    #[test]
    fn resample_constant_grid_stays_constant() {
        let (w, h) = (16u32, 16u32);
        let data: Vec<u8> = (0..w * h).flat_map(|_| 7.5f32.to_le_bytes()).collect();
        let out = resample(&data, w, h, 4, 4).unwrap();
        for i in (0..out.len()).step_by(4) {
            let v = f32::from_le_bytes(out[i..i + 4].try_into().unwrap());
            assert_eq!(v, 7.5);
        }
    }

    #[test]
    fn resample_rejects_bad_input() {
        assert!(resample(&grid(4, 4), 4, 5, 2, 2).is_err());
        assert!(resample(&[], 0, 4, 2, 2).is_err());
        assert!(resample(&grid(4, 4), 4, 4, 0, 2).is_err());
    }

    #[test]
    fn extract_tile_halo_and_padding() {
        let (w, h) = (20, 10);
        let data = grid(w, h);
        // stored 16, border 4 -> logical 12, 2 halo px before the core.
        let tile = extract_tile(&data, w, h, 1, 0, 16, 4).unwrap();
        assert_eq!(tile.len(), 16 * 16 * 4);
        // Stored (2, 2) is the core origin, level pixel (12, 0).
        assert_eq!(at(&tile, 16, 2, 2), at(&data, w, 12, 0));
        // Above the map (gy = -2) is NaN.
        assert!(at(&tile, 16, 2, 0).is_nan());
        // Right of the map (gx = 10 + 15 = 25 >= 20) is NaN.
        assert!(at(&tile, 16, 15, 5).is_nan());
        assert!(extract_tile(&data, w, h, 0, 0, 16, 16).is_err());
    }

    #[test]
    fn extract_tile_odd_border_puts_extra_pixel_after() {
        let (w, h) = (20, 20);
        let data = grid(w, h);
        // stored 16, border 3 -> logical 13, left = 1 halo pixel before the
        // core and border - left = 2 after; the extra odd pixel goes after.
        let tile = extract_tile(&data, w, h, 0, 0, 16, 3).unwrap();
        assert_eq!(tile.len(), 16 * 16 * 4);
        // Left halo (local 0, y=1) is one level pixel before x=0 -> NaN.
        assert!(at(&tile, 16, 0, 1).is_nan());
        // Top halo (x=1, local 0) is one level pixel before y=0 -> NaN.
        assert!(at(&tile, 16, 1, 0).is_nan());
        // Core origin (local 1, y=1) is level pixel (0, 0).
        assert_eq!(at(&tile, 16, 1, 1), at(&data, w, 0, 0));
        // Core spans 13 px: local 13 maps to level x = 12.
        assert_eq!(at(&tile, 16, 13, 1), at(&data, w, 12, 0));
        // Halo after starts at local 14: level x = 13 (extra odd pixel).
        assert_eq!(at(&tile, 16, 14, 1), at(&data, w, 13, 0));
        // Second halo pixel after: level x = 14.
        assert_eq!(at(&tile, 16, 15, 1), at(&data, w, 14, 0));
        // Same split on the y axis: the extra halo pixel goes to the bottom.
        assert_eq!(at(&tile, 16, 1, 14), at(&data, w, 0, 13));
        assert_eq!(at(&tile, 16, 1, 15), at(&data, w, 0, 14));
    }
}
