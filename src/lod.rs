//! Helpers for producing the per-level tiles of a LOD table.
//!
//! Level `k` of a tiled table is a box-filter resample of the level-0 map to
//! the level's target grid size (`count_x * logical_k` per axis), so the tile
//! count stays constant across levels. Level 0 is first padded (NaN, right and
//! bottom) to `count * logical0`, so a uniform resample keeps every tile's
//! boundary anchored to the same level-0 rectangle. Stored tiles keep a
//! power-of-two side (`stored_side >> k`) and a constant halo border, leaving
//! the unique logical core `stored_side >> k - border`. Coarse samples no
//! longer sit on the level-0 lattice, so the consumer must stitch seams
//! between LOD levels.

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
/// table metadata.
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

/// Pad a little-endian f32 grid on the right and bottom with NaN up to
/// `dst_width x dst_height`, so level 0 becomes `count * logical0` and a
/// uniform resample keeps tile boundaries aligned across LODs.
pub fn pad(
    data: &[u8],
    src_width: u32,
    src_height: u32,
    dst_width: u32,
    dst_height: u32,
) -> Result<Vec<u8>> {
    if src_width == 0 || src_height == 0 {
        return Err(Error::BadWidth(0));
    }
    if dst_width < src_width || dst_height < src_height {
        return Err(Error::BadMetadata(format!(
            "pad target {dst_width}x{dst_height} is smaller than source {src_width}x{src_height}"
        )));
    }
    let expected = expected_len(src_width, src_height)?;
    if data.len() != expected {
        return Err(Error::BadDataLength {
            expected,
            got: data.len(),
        });
    }
    let mut out = Vec::with_capacity(expected_len(dst_width, dst_height)?);
    let nan = f32::NAN.to_le_bytes();
    for y in 0..dst_height {
        for x in 0..dst_width {
            if x < src_width && y < src_height {
                let src = ((y * src_width + x) as usize) * 4;
                out.extend_from_slice(&data[src..src + 4]);
            } else {
                out.extend_from_slice(&nan);
            }
        }
    }
    Ok(out)
}

/// Shared per-tile geometry for the memory-bounded resample helpers.
struct TileWindow {
    stored: u32,
    /// Level-0 samples per level-`k` sample (`logical0 / logical_k`).
    s: f64,
    /// Level-0 coordinate of the stored tile's top-left sample (fractional).
    src_x0: f64,
    src_y0: f64,
}

fn tile_window_params(
    tx: u32,
    ty: u32,
    stored_side0: u32,
    border: u8,
    lod: u8,
) -> Result<TileWindow> {
    if stored_side0 == 0 || border as u32 >= stored_side0 {
        return Err(Error::BadMetadata(format!(
            "border {border} must be smaller than stored size {stored_side0}"
        )));
    }

    let stored = stored_side0 >> lod;
    if stored == 0 || border as u32 >= stored {
        return Err(Error::BadMetadata(format!(
            "lod {lod} leaves an empty tile (stored {stored} px, border {border})"
        )));
    }

    let logical0 = (stored_side0 - border as u32) as f64;
    let logical_k = (stored - border as u32) as f64;
    let s = logical0 / logical_k;
    let left = (border / 2) as f64;
    let src_x0 = tx as f64 * logical0 - left * s;
    let src_y0 = ty as f64 * logical0 - left * s;

    Ok(TileWindow {
        stored,
        s,
        src_x0,
        src_y0,
    })
}

/// Box-filter resample one stored tile, reading source heights through
/// `sample(x, y)` (level-0 integer coordinates; NaN = hole or out of bounds).
fn resample_tile_core(
    mut sample: impl FnMut(i64, i64) -> f32,
    tx: u32,
    ty: u32,
    stored_side0: u32,
    border: u8,
    lod: u8,
) -> Result<Vec<u8>> {
    let w = tile_window_params(tx, ty, stored_side0, border, lod)?;
    let side = w.stored as usize;
    let mut out = Vec::with_capacity(expected_len(w.stored, w.stored)?);

    for sy in 0..side {
        let gy0 = w.src_y0 + sy as f64 * w.s;
        let gy1 = w.src_y0 + (sy + 1) as f64 * w.s;

        for sx in 0..side {
            let gx0 = w.src_x0 + sx as f64 * w.s;
            let gx1 = w.src_x0 + (sx + 1) as f64 * w.s;
            let mut sum = 0.0f64;
            let mut weight = 0.0f64;
            let x0 = gx0.floor() as i64;
            let x1 = gx1.ceil() as i64;
            let y0 = gy0.floor() as i64;
            let y1 = gy1.ceil() as i64;

            for yy in y0..y1 {
                let wy = (gy1.min((yy + 1) as f64) - gy0.max(yy as f64)).max(0.0);
                for xx in x0..x1 {
                    let wx = (gx1.min((xx + 1) as f64) - gx0.max(xx as f64)).max(0.0);
                    if wx <= 0.0 || wy <= 0.0 {
                        continue;
                    }

                    let v = sample(xx, yy);
                    if !v.is_nan() {
                        let weight_part = wx * wy;
                        sum += v as f64 * weight_part;
                        weight += weight_part;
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

/// Resample a single stored tile from a per-sample height reader, without ever
/// materializing a full level-0 grid.
///
/// `sample(x, y)` is called only for in-bounds level-0 coordinates
/// (`0 <= x < level0_width`, `0 <= y < level0_height`) and returns the height
/// (NaN = hole). This is the most flexible, memory-bounded entry point: a
/// baker can decode its native source on the fly instead of building an f32
/// grid.
pub fn resample_tile_from(
    mut sample: impl FnMut(usize, usize) -> f32,
    level0_width: u32,
    level0_height: u32,
    tx: u32,
    ty: u32,
    stored_side0: u32,
    border: u8,
    lod: u8,
) -> Result<Vec<u8>> {
    if level0_width == 0 || level0_height == 0 {
        return Err(Error::BadWidth(0));
    }

    let w = level0_width as i64;
    let h = level0_height as i64;
    resample_tile_core(
        |x, y| {
            if x < 0 || y < 0 || x >= w || y >= h {
                f32::NAN
            } else {
                sample(x as usize, y as usize)
            }
        },
        tx,
        ty,
        stored_side0,
        border,
        lod,
    )
}

/// Resample a single stored tile from a contiguous little-endian f32 level-0
/// grid.
///
/// Equivalent to `extract_tile(resample(pad(level0), …), tx, ty,
/// stored_side0 >> lod, border)`. Prefer `resample_tile_from` or
/// `resample_tile_window` when the full level-0 grid is too large to keep in
/// memory.
pub fn resample_tile(
    data: &[u8],
    level0_width: u32,
    level0_height: u32,
    tx: u32,
    ty: u32,
    stored_side0: u32,
    border: u8,
    lod: u8,
) -> Result<Vec<u8>> {
    if level0_width == 0 || level0_height == 0 {
        return Err(Error::BadWidth(0));
    }

    let expected = expected_len(level0_width, level0_height)?;
    if data.len() != expected {
        return Err(Error::BadDataLength {
            expected,
            got: data.len(),
        });
    }

    let w = level0_width as i64;
    let h = level0_height as i64;
    let stride = level0_width as usize;
    resample_tile_core(
        |x, y| {
            if x < 0 || y < 0 || x >= w || y >= h {
                return f32::NAN;
            }
            let idx = (y as usize * stride + x as usize) * 4;
            f32::from_le_bytes([data[idx], data[idx + 1], data[idx + 2], data[idx + 3]])
        },
        tx,
        ty,
        stored_side0,
        border,
        lod,
    )
}

/// Integer level-0 source sample range `[x0, x1) x [y0, y1)` (unclipped) that
/// a tile's box filter reads, for extracting a minimal window before
/// `resample_tile_window`.
pub fn tile_source_bounds(
    tx: u32,
    ty: u32,
    stored_side0: u32,
    border: u8,
    lod: u8,
) -> Result<(i64, i64, i64, i64)> {
    let w = tile_window_params(tx, ty, stored_side0, border, lod)?;
    let side = w.stored as f64;

    Ok((
        w.src_x0.floor() as i64,
        (w.src_x0 + side * w.s).ceil() as i64,
        w.src_y0.floor() as i64,
        (w.src_y0 + side * w.s).ceil() as i64,
    ))
}

/// Resample a single stored tile from a caller-extracted window of the level-0
/// grid.
///
/// `window_x0` / `window_y0` are the level-0 coordinates of the window's
/// top-left sample (they may be negative for a halo beyond the map); the
/// window must cover the range returned by `tile_source_bounds`, with NaN in
/// the cells outside the map. Samples outside the window are treated as NaN.
pub fn resample_tile_window(
    window: &[u8],
    window_x0: i64,
    window_y0: i64,
    window_width: u32,
    window_height: u32,
    tx: u32,
    ty: u32,
    stored_side0: u32,
    border: u8,
    lod: u8,
) -> Result<Vec<u8>> {
    let expected = expected_len(window_width, window_height)?;
    if window.len() != expected {
        return Err(Error::BadDataLength {
            expected,
            got: window.len(),
        });
    }

    let ww = window_width as i64;
    let wh = window_height as i64;
    let stride = window_width as usize;
    resample_tile_core(
        |x, y| {
            let wx = x - window_x0;
            let wy = y - window_y0;
            if wx < 0 || wy < 0 || wx >= ww || wy >= wh {
                return f32::NAN;
            }
            let idx = (wy as usize * stride + wx as usize) * 4;
            f32::from_le_bytes([
                window[idx],
                window[idx + 1],
                window[idx + 2],
                window[idx + 3],
            ])
        },
        tx,
        ty,
        stored_side0,
        border,
        lod,
    )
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
    let mut out = Vec::with_capacity(expected_len(stored_side, stored_side)?);

    for sy in 0..side as i64 {
        let gy = y0 + sy;

        for sx in 0..side as i64 {
            let gx = x0 + sx;

            if gx >= 0 && gy >= 0 && gx < level_width as i64 && gy < level_height as i64 {
                let src = ((gy as usize) * (level_width as usize) + gx as usize) * 4;
                out.extend_from_slice(&level_data[src..src + 4]);
            } else {
                out.extend_from_slice(&f32::NAN.to_le_bytes());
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

    fn region(data: &[u8], w: u32, x0: u32, y0: u32, rw: u32, rh: u32) -> Vec<u8> {
        let mut out = Vec::with_capacity((rw * rh * 4) as usize);
        for y in y0..y0 + rh {
            for x in x0..x0 + rw {
                let src = ((y * w + x) as usize) * 4;
                out.extend_from_slice(&data[src..src + 4]);
            }
        }
        out
    }

    fn window_at(data: &[u8], w: u32, h: u32, x0: i64, y0: i64, x1: i64, y1: i64) -> Vec<u8> {
        let ww = (x1 - x0) as u32;
        let wh = (y1 - y0) as u32;
        let mut out = Vec::with_capacity((ww * wh * 4) as usize);
        let nan = f32::NAN.to_le_bytes();

        for y in y0..y1 {
            for x in x0..x1 {
                if x >= 0 && y >= 0 && (x as u32) < w && (y as u32) < h {
                    let src = ((y as u32 * w + x as u32) as usize) * 4;
                    out.extend_from_slice(&data[src..src + 4]);
                } else {
                    out.extend_from_slice(&nan);
                }
            }
        }
        out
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
    fn pad_fills_nan_and_copies() {
        let (w, h) = (2u32, 2u32);
        let data = grid(w, h);
        let out = pad(&data, w, h, 4, 3).unwrap();
        assert_eq!(out.len(), 4 * 3 * 4);
        assert_eq!(at(&out, 4, 0, 0), at(&data, w, 0, 0));
        assert_eq!(at(&out, 4, 1, 1), at(&data, w, 1, 1));
        assert!(at(&out, 4, 2, 0).is_nan());
        assert!(at(&out, 4, 0, 2).is_nan());
        assert!(at(&out, 4, 3, 2).is_nan());
    }

    #[test]
    fn pad_then_resample_anchors_tiles_to_level0_rectangles() {
        // gw0 = 1000 is not a multiple of logical0 = 60. Without padding the
        // global resample drifts per tile; with padding every LOD tile
        // resamples from its own level-0 rectangle [tx*60, (tx+1)*60).
        let (w, h) = (1000u32, 1000u32);
        let data = grid(w, h);
        let stored0 = 64u32;
        let border = 4u8;
        let logical0 = stored0 - border as u32; // 60
        let count = w.div_ceil(logical0); // 17
        let pad_w = count * logical0;
        let padded = pad(&data, w, h, pad_w, pad_w).unwrap();

        for lod in 1..=2u8 {
            let stored = stored0 >> lod;
            let logical = stored - border as u32;
            let gw = count * logical;
            let level = resample(&padded, pad_w, pad_w, gw, gw).unwrap();
            for tx in [0u32, 8, 16] {
                let src_region = region(&padded, pad_w, tx * logical0, 0, logical0, logical0);
                let expected = resample(&src_region, logical0, logical0, logical, logical).unwrap();
                let tile = extract_tile(&level, gw, gw, tx, 0, stored, border).unwrap();
                let left = (border / 2) as u32;
                for y in 0..logical {
                    for x in 0..logical {
                        let ti = (((y + left) * stored + (x + left)) * 4) as usize;
                        let ei = ((y * logical + x) * 4) as usize;
                        let a = f32::from_le_bytes(tile[ti..ti + 4].try_into().unwrap());
                        let b = f32::from_le_bytes(expected[ei..ei + 4].try_into().unwrap());
                        assert!(
                            (a.is_nan() && b.is_nan()) || (a - b).abs() < 1e-3,
                            "lod {lod} tile {tx} local ({x},{y}): got {a}, expected {b}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn resample_tile_matches_global_path() {
        let (w, h) = (100u32, 80u32);
        let data = grid(w, h);
        let stored0 = 64u32;
        let border = 4u8;
        let logical0 = stored0 - border as u32; // 60
        let count_x = w.div_ceil(logical0);
        let count_y = h.div_ceil(logical0);
        let pad_w = count_x * logical0;
        let pad_h = count_y * logical0;
        let padded = pad(&data, w, h, pad_w, pad_h).unwrap();

        for lod in 0..=2u8 {
            let stored = stored0 >> lod;
            let logical = stored - border as u32;
            let gw = count_x * logical;
            let gh = count_y * logical;
            let level = resample(&padded, pad_w, pad_h, gw, gh).unwrap();
            for ty in 0..count_y {
                for tx in 0..count_x {
                    let from_global = extract_tile(&level, gw, gh, tx, ty, stored, border).unwrap();
                    let from_tile =
                        resample_tile(&data, w, h, tx, ty, stored0, border, lod).unwrap();
                    assert_eq!(from_global.len(), from_tile.len());
                    for i in (0..from_global.len()).step_by(4) {
                        let a = f32::from_le_bytes(from_global[i..i + 4].try_into().unwrap());
                        let b = f32::from_le_bytes(from_tile[i..i + 4].try_into().unwrap());
                        assert!(
                            (a.is_nan() && b.is_nan()) || (a - b).abs() < 1e-3,
                            "lod {lod} tile ({tx},{ty}) pixel {}: got {a}, expected {b}",
                            i / 4
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn resample_tile_variants_are_identical() {
        let (w, h) = (100u32, 80u32);
        let data = grid(w, h);
        let stored0 = 64u32;
        let border = 4u8;
        let logical0 = stored0 - border as u32;
        let count_x = w.div_ceil(logical0);
        let count_y = h.div_ceil(logical0);

        for lod in 0..=2u8 {
            for ty in 0..count_y {
                for tx in 0..count_x {
                    let full = resample_tile(&data, w, h, tx, ty, stored0, border, lod).unwrap();
                    let from_closure = resample_tile_from(
                        |x, y| at(&data, w, x as u32, y as u32),
                        w,
                        h,
                        tx,
                        ty,
                        stored0,
                        border,
                        lod,
                    )
                    .unwrap();
                    let (x0, x1, y0, y1) =
                        tile_source_bounds(tx, ty, stored0, border, lod).unwrap();
                    let win = window_at(&data, w, h, x0, y0, x1, y1);
                    let from_window = resample_tile_window(
                        &win,
                        x0,
                        y0,
                        (x1 - x0) as u32,
                        (y1 - y0) as u32,
                        tx,
                        ty,
                        stored0,
                        border,
                        lod,
                    )
                    .unwrap();
                    assert_eq!(
                        full, from_closure,
                        "lod {lod} tile ({tx},{ty}) closure mismatch"
                    );
                    assert_eq!(
                        full, from_window,
                        "lod {lod} tile ({tx},{ty}) window mismatch"
                    );
                }
            }
        }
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
