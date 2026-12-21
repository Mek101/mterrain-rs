//! Helpers for producing the per-level tiles of a LOD tape.
//!
//! Level `k` of a tiled tape is the level-0 map decimated by `2^k`
//! (`L_k[x, y] = L_0[x * 2^k, y * 2^k]`), re-tiled with the same stored tile
//! size and border. Decimation keeps coarse samples on the fine lattice, so
//! meshes at adjacent levels share vertices and do not crack (this matches
//! the runtime LOD of the upstream MTerrain plugin).

use crate::format::MAX_LOD;
use crate::{Error, Result};

fn expected_len(width: u32, height: u32) -> Result<usize> {
    (width as usize)
        .checked_mul(height as usize)
        .and_then(|n| n.checked_mul(4))
        .ok_or_else(|| Error::BadMetadata("grid byte length overflow".into()))
}

/// Decimate a little-endian f32 grid by `2^lod`, keeping the samples whose
/// coordinates are multiples of `2^lod`.
///
/// Returns the level grid bytes and its dimensions
/// `(ceil(width / 2^lod), ceil(height / 2^lod))`. NaN holes pass through.
/// Pass the level-0 grid (already normalized, as `TileWriter` does with
/// `2^n + 1` inputs) so the level dimensions match the tape metadata.
pub fn decimate(data: &[u8], width: u32, height: u32, lod: u8) -> Result<(Vec<u8>, u32, u32)> {
    if lod > MAX_LOD {
        return Err(Error::BadMetadata(format!(
            "lod {lod} exceeds the maximum {MAX_LOD}"
        )));
    }
    if width == 0 || height == 0 {
        return Err(Error::BadWidth(0));
    }
    let expected = expected_len(width, height)?;
    if data.len() != expected {
        return Err(Error::BadDataLength {
            expected,
            got: data.len(),
        });
    }
    let step = 1u32 << lod;
    let out_w = width.div_ceil(step);
    let out_h = height.div_ceil(step);
    let mut out = Vec::with_capacity(expected_len(out_w, out_h)?);
    for y in 0..out_h {
        let row = (y as usize) * (step as usize) * (width as usize);
        for x in 0..out_w {
            let src = (row + (x as usize) * (step as usize)) * 4;
            out.extend_from_slice(&data[src..src + 4]);
        }
    }
    Ok((out, out_w, out_h))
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
    fn decimate_picks_lattice_samples() {
        let (w, h) = (50, 30);
        let data = grid(w, h);
        for lod in 0..=6u8 {
            let (out, ow, oh) = decimate(&data, w, h, lod).unwrap();
            let step = 1u32 << lod;
            assert_eq!((ow, oh), (w.div_ceil(step), h.div_ceil(step)));
            for y in 0..oh {
                for x in 0..ow {
                    assert_eq!(at(&out, ow, x, y), at(&data, w, x * step, y * step));
                }
            }
        }
    }

    #[test]
    fn decimate_rejects_bad_input() {
        assert!(decimate(&grid(4, 4), 4, 4, MAX_LOD + 1).is_err());
        assert!(decimate(&grid(4, 4), 4, 5, 1).is_err());
        assert!(decimate(&[], 0, 4, 1).is_err());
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
