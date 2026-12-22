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
//!
//! With a non-zero border the level-`k` scale `logical0 / logical_k` is not
//! exactly `2^k` (e.g. `60 / 28` for a 64-pixel tile with a 4-pixel border).
//!
//! The box filter skips NaN holes and a coarse sample is a hole only when its
//! whole footprint is, so holes shrink (and small ones vanish) at coarser
//! levels.
//!
//! [`TileGeometry`] resamples one tile at a time with bounded memory and
//! matches the `pad` → `resample` → `extract_tile` path up to floating-point
//! rounding.

use crate::metadata::Metadata;
use crate::{Error, Result};

fn expected_len(width: u32, height: u32) -> Result<usize> {
    (width as usize)
        .checked_mul(height as usize)
        .and_then(|n| n.checked_mul(4))
        .ok_or_else(|| Error::InvalidArgument("grid byte length overflow".into()))
}

/// Box (area-average) resample a little-endian f32 grid from
/// `src_width x src_height` to `dst_width x dst_height`.
///
/// Each destination sample is the coverage-weighted average of every source
/// sample under it; NaN holes are skipped, and a destination whose footprint
/// contains only holes is NaN. Pass the level-0 grid (already normalized, as
/// `TileWriter` does with `2^n + 1` inputs) so the source dimensions match the
/// table metadata.
///
/// Parallelism: levels are independent (each reads level 0), so separate
/// calls can run concurrently.
pub fn resample(
    data: &[u8],
    src_width: u32,
    src_height: u32,
    dst_width: u32,
    dst_height: u32,
) -> Result<Vec<u8>> {
    check_dimensions(src_width, src_height)?;
    check_dimensions(dst_width, dst_height)?;
    let expected = expected_len(src_width, src_height)?;
    if data.len() != expected {
        return Err(Error::BadDataLength {
            expected,
            got: data.len(),
        });
    }

    expected_len(dst_width, dst_height)?;
    let x_scale = src_width as f64 / dst_width as f64;
    let y_scale = src_height as f64 / dst_height as f64;
    let xs = AxisSpans::new(0.0, x_scale, dst_width as usize, 0, src_width as i64);
    let ys = AxisSpans::new(0.0, y_scale, dst_height as usize, 0, src_height as i64);
    let stride = src_width as usize;

    let out = separable_box(&xs, &ys, |y, x0, row| {
        let start = y as usize * stride + x0 as usize;
        decode_f32_le(&data[start * 4..(start + row.len()) * 4], row);
    });
    Ok(f32s_to_le_bytes(&out))
}

/// Per-axis box-filter footprints: for each output sample along one axis,
/// the first source index it covers and the coverage weight of each source
/// sample from there on.
///
/// The box filter is separable (the 2D coverage of a source cell is the
/// product of its per-axis coverages), and NaN masking is linear, so a 2D
/// resample is a horizontal pass followed by a vertical pass over these spans.
struct AxisSpans {
    /// Per output sample: first source index, offset into `weights`, length.
    spans: Vec<(i64, usize, usize)>,
    weights: Vec<f64>,
    /// Union of every span's source range (`lo >= hi` when all are empty).
    lo: i64,
    hi: i64,
}

impl AxisSpans {
    /// Output sample `i` covers the source interval
    /// `[origin + i * step, origin + (i + 1) * step)`; source cell `j` covers
    /// `[j, j + 1)`. Source cells outside `[clip_lo, clip_hi)` are dropped: the
    /// callers treat them as holes, which contribute nothing.
    fn new(origin: f64, step: f64, n: usize, clip_lo: i64, clip_hi: i64) -> Self {
        let mut spans = Vec::with_capacity(n);
        let mut weights = Vec::with_capacity(n * (step.ceil() as usize + 1));
        let (mut lo, mut hi) = (i64::MAX, i64::MIN);

        for i in 0..n {
            let g0 = origin + i as f64 * step;
            let g1 = origin + (i + 1) as f64 * step;
            let j0 = (g0.floor() as i64).max(clip_lo);
            let j1 = (g1.ceil() as i64).min(clip_hi);

            let offset = weights.len();
            let mut start = j0;
            for j in j0..j1 {
                let w = (g1.min((j + 1) as f64) - g0.max(j as f64)).max(0.0);
                if w > 0.0 {
                    if weights.len() == offset {
                        start = j;
                    }
                    weights.push(w);
                } else if weights.len() > offset {
                    // Coverage is contiguous: past the first zero after the
                    // run, every remaining weight is zero too.
                    break;
                }
            }

            let len = weights.len() - offset;
            if len > 0 {
                lo = lo.min(start);
                hi = hi.max(start + len as i64);
            }
            spans.push((start, offset, len));
        }

        Self {
            spans,
            weights,
            lo,
            hi,
        }
    }

    fn len(&self) -> usize {
        self.spans.len()
    }

    fn span(&self, i: usize) -> (i64, &[f64]) {
        let (start, offset, len) = self.spans[i];
        (start, &self.weights[offset..offset + len])
    }
}

/// One source row reduced horizontally: per output column, the coverage-
/// weighted sum of the non-NaN samples and the total weight of those samples.
struct HRow {
    y: i64,
    sum: Vec<f64>,
    weight: Vec<f64>,
}

/// NaN-aware separable box filter.
///
/// `fill_row(y, x0, row)` must write the source samples `x0 .. x0 + row.len()`
/// of source row `y` into `row` (NaN = hole); it is only asked for rows and
/// columns inside the spans, and each source row at most once.
///
/// Each output is `Σ wy·Σ wx·v / Σ wy·Σ wx` over the non-NaN samples of its
/// footprint, or NaN when the footprint has none: the same value as the
/// direct 2D coverage average, up to f64 summation order.
fn separable_box(
    xs: &AxisSpans,
    ys: &AxisSpans,
    mut fill_row: impl FnMut(i64, i64, &mut [f32]),
) -> Vec<f32> {
    let dst_w = xs.len();
    let mut out = vec![f32::NAN; dst_w * ys.len()];
    if xs.lo >= xs.hi || ys.lo >= ys.hi {
        return out;
    }

    let mut src = vec![0.0f32; (xs.hi - xs.lo) as usize];
    let mut values = vec![0.0f64; src.len()];
    let mut mask = vec![0.0f64; src.len()];

    // Consecutive output rows share at most two source rows (one when
    // downsampling, two when upsampling), so a two-row cache means every
    // source row is reduced exactly once.
    let mut cache: Vec<HRow> = Vec::with_capacity(2);
    let mut acc_sum = vec![0.0f64; dst_w];
    let mut acc_weight = vec![0.0f64; dst_w];

    for dy in 0..ys.len() {
        let (y0, wys) = ys.span(dy);
        acc_sum.fill(0.0);
        acc_weight.fill(0.0);

        for (k, &wy) in wys.iter().enumerate() {
            let y = y0 + k as i64;
            let slot = match cache.iter().position(|r| r.y == y) {
                Some(slot) => slot,
                None => {
                    fill_row(y, xs.lo, &mut src);
                    for ((v, m), &s) in values.iter_mut().zip(mask.iter_mut()).zip(&src) {
                        let hole = s.is_nan();
                        *v = if hole { 0.0 } else { s as f64 };
                        *m = if hole { 0.0 } else { 1.0 };
                    }

                    let mut row = if cache.len() == 2 {
                        cache.remove(0)
                    } else {
                        HRow {
                            y,
                            sum: vec![0.0; dst_w],
                            weight: vec![0.0; dst_w],
                        }
                    };
                    row.y = y;
                    for dx in 0..dst_w {
                        let (x0, wxs) = xs.span(dx);
                        if wxs.is_empty() {
                            row.sum[dx] = 0.0;
                            row.weight[dx] = 0.0;
                            continue;
                        }
                        let base = (x0 - xs.lo) as usize;
                        let vals = &values[base..base + wxs.len()];
                        let ms = &mask[base..base + wxs.len()];
                        let mut s = 0.0;
                        let mut w = 0.0;
                        for ((&wx, &v), &m) in wxs.iter().zip(vals).zip(ms) {
                            s += wx * v;
                            w += wx * m;
                        }
                        row.sum[dx] = s;
                        row.weight[dx] = w;
                    }
                    cache.push(row);
                    cache.len() - 1
                }
            };

            let row = &cache[slot];
            for dx in 0..dst_w {
                acc_sum[dx] += wy * row.sum[dx];
                acc_weight[dx] += wy * row.weight[dx];
            }
        }

        let out_row = &mut out[dy * dst_w..(dy + 1) * dst_w];
        for ((o, &s), &w) in out_row.iter_mut().zip(&acc_sum).zip(&acc_weight) {
            if w > 0.0 {
                *o = (s / w) as f32;
            }
        }
    }

    out
}

fn decode_f32_le(bytes: &[u8], out: &mut [f32]) {
    for (o, b) in out.iter_mut().zip(bytes.as_chunks::<4>().0) {
        *o = f32::from_le_bytes(*b);
    }
}

fn f32s_to_le_bytes(values: &[f32]) -> Vec<u8> {
    values.iter().flat_map(|v| v.to_le_bytes()).collect()
}

/// Pad a little-endian f32 grid on the right and bottom with NaN up to
/// `dst_width x dst_height`, so level 0 becomes `count * logical0` and a
/// uniform resample keeps tile boundaries aligned across LODs.
///
/// Parallelism: rows are independent.
pub fn pad(
    data: &[u8],
    src_width: u32,
    src_height: u32,
    dst_width: u32,
    dst_height: u32,
) -> Result<Vec<u8>> {
    check_dimensions(src_width, src_height)?;
    if dst_width < src_width || dst_height < src_height {
        return Err(Error::InvalidArgument(format!(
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
        return Err(Error::InvalidArgument(format!(
            "border {border} must be smaller than stored size {stored_side0}"
        )));
    }

    let stored = stored_side0 >> lod;
    if stored == 0 || border as u32 >= stored {
        return Err(Error::InvalidArgument(format!(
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

/// Level-0 source rectangle `[x_lo, x_hi) x [y_lo, y_hi)` a tile may read;
/// samples outside it are holes.
#[derive(Clone, Copy)]
struct SourceClip {
    x_lo: i64,
    x_hi: i64,
    y_lo: i64,
    y_hi: i64,
}

/// Box-filter resample one stored tile. `fill_row(y, x0, row)` writes the
/// level-0 samples `x0 .. x0 + row.len()` of row `y` (NaN = hole); it is only
/// asked for samples inside `clip`.
fn resample_tile_core(
    fill_row: impl FnMut(i64, i64, &mut [f32]),
    clip: SourceClip,
    tx: u32,
    ty: u32,
    stored_side0: u32,
    border: u8,
    lod: u8,
) -> Result<Vec<u8>> {
    let w = tile_window_params(tx, ty, stored_side0, border, lod)?;
    expected_len(w.stored, w.stored)?;
    let side = w.stored as usize;
    let xs = AxisSpans::new(w.src_x0, w.s, side, clip.x_lo, clip.x_hi);
    let ys = AxisSpans::new(w.src_y0, w.s, side, clip.y_lo, clip.y_hi);
    Ok(f32s_to_le_bytes(&separable_box(&xs, &ys, fill_row)))
}

/// Tile layout shared by every LOD level of a table: the level-0 stored tile
/// side and the constant halo border. Level `k` stores tiles of
/// `stored_side0 >> k` pixels with a logical core of
/// `(stored_side0 >> k) - border`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TileGeometry {
    /// Level-0 stored tile side, including the halo border.
    pub stored_side0: u32,
    /// Total halo border in pixels across each axis.
    pub border: u8,
}

/// A caller-extracted rectangle of the level-0 grid, as little-endian f32.
#[derive(Debug, Clone, Copy)]
pub struct GridWindow<'a> {
    /// `width * height * 4` bytes of little-endian f32 (NaN = hole).
    pub data: &'a [u8],
    /// Level-0 x of the window's top-left sample (may be negative for a halo
    /// beyond the map).
    pub x0: i64,
    /// Level-0 y of the window's top-left sample (may be negative).
    pub y0: i64,
    pub width: u32,
    pub height: u32,
}

impl TileGeometry {
    pub const fn new(stored_side0: u32, border: u8) -> Self {
        Self {
            stored_side0,
            border,
        }
    }

    /// The geometry recorded in a table's metadata.
    pub const fn from_metadata(metadata: &Metadata) -> Self {
        Self::new(metadata.stored_side, metadata.border)
    }

    /// Integer level-0 source sample range `[x0, x1) x [y0, y1)` (unclipped)
    /// that tile `(tx, ty)` of level `lod` reads, for extracting a minimal
    /// window before [`TileGeometry::resample_tile_window`].
    ///
    /// Parallelism: windows can be prefetched ahead of resampling; neighbouring
    /// windows overlap by the halo, so a shared cached source avoids re-reads.
    pub fn source_bounds(&self, tx: u32, ty: u32, lod: u8) -> Result<(i64, i64, i64, i64)> {
        let w = tile_window_params(tx, ty, self.stored_side0, self.border, lod)?;
        let side = f64::from(w.stored);

        Ok((
            w.src_x0.floor() as i64,
            (w.src_x0 + side * w.s).ceil() as i64,
            w.src_y0.floor() as i64,
            (w.src_y0 + side * w.s).ceil() as i64,
        ))
    }

    /// Resample stored tile `(tx, ty)` of level `lod` from a per-sample
    /// height reader, without ever materializing a full level-0 grid.
    ///
    /// `sample(x, y)` is called only for in-bounds level-0 coordinates
    /// (`0 <= x < level0_width`, `0 <= y < level0_height`) and returns the
    /// height (NaN = hole). This is the most flexible, memory-bounded entry
    /// point: a baker can decode its native source on the fly instead of
    /// building an f32 grid.
    ///
    /// Parallelism: tiles are independent, but `sample` is `FnMut`, so each
    /// thread needs its own sampler (or a shared `Fn + Sync` one it wraps).
    pub fn resample_tile_from(
        &self,
        mut sample: impl FnMut(usize, usize) -> f32,
        level0_width: u32,
        level0_height: u32,
        tx: u32,
        ty: u32,
        lod: u8,
    ) -> Result<Vec<u8>> {
        check_dimensions(level0_width, level0_height)?;
        resample_tile_core(
            |y, x0, row| {
                for (i, v) in row.iter_mut().enumerate() {
                    *v = sample(x0 as usize + i, y as usize);
                }
            },
            SourceClip {
                x_lo: 0,
                x_hi: i64::from(level0_width),
                y_lo: 0,
                y_hi: i64::from(level0_height),
            },
            tx,
            ty,
            self.stored_side0,
            self.border,
            lod,
        )
    }

    /// Resample stored tile `(tx, ty)` of level `lod` from a contiguous
    /// little-endian f32 level-0 grid.
    ///
    /// Equivalent to `extract_tile(resample(pad(level0), ...), ...)`. Prefer
    /// [`TileGeometry::resample_tile_from`] or
    /// [`TileGeometry::resample_tile_window`] when the full level-0 grid is
    /// too large to keep in memory.
    ///
    /// Parallelism: tiles (of any level) are independent and can be resampled
    /// concurrently from the shared `data`.
    pub fn resample_tile(
        &self,
        data: &[u8],
        level0_width: u32,
        level0_height: u32,
        tx: u32,
        ty: u32,
        lod: u8,
    ) -> Result<Vec<u8>> {
        check_dimensions(level0_width, level0_height)?;
        let expected = expected_len(level0_width, level0_height)?;
        if data.len() != expected {
            return Err(Error::BadDataLength {
                expected,
                got: data.len(),
            });
        }
        let stride = level0_width as usize;
        resample_tile_core(
            |y, x0, row| {
                let start = y as usize * stride + x0 as usize;
                decode_f32_le(&data[start * 4..(start + row.len()) * 4], row);
            },
            SourceClip {
                x_lo: 0,
                x_hi: i64::from(level0_width),
                y_lo: 0,
                y_hi: i64::from(level0_height),
            },
            tx,
            ty,
            self.stored_side0,
            self.border,
            lod,
        )
    }

    /// Resample stored tile `(tx, ty)` of level `lod` from a caller-extracted
    /// window of the level-0 grid.
    ///
    /// The window must cover the range returned by
    /// [`TileGeometry::source_bounds`], with NaN in the cells outside the
    /// map. Samples outside the window are treated as NaN.
    ///
    /// Parallelism: tiles are independent; extracting the next windows can
    /// overlap with resampling the current ones.
    pub fn resample_tile_window(
        &self,
        window: GridWindow<'_>,
        tx: u32,
        ty: u32,
        lod: u8,
    ) -> Result<Vec<u8>> {
        let expected = expected_len(window.width, window.height)?;
        if window.data.len() != expected {
            return Err(Error::BadDataLength {
                expected,
                got: window.data.len(),
            });
        }

        let stride = window.width as usize;
        resample_tile_core(
            |y, x0, row| {
                let start = (y - window.y0) as usize * stride + (x0 - window.x0) as usize;
                decode_f32_le(&window.data[start * 4..(start + row.len()) * 4], row);
            },
            SourceClip {
                x_lo: window.x0,
                x_hi: window.x0 + i64::from(window.width),
                y_lo: window.y0,
                y_hi: window.y0 + i64::from(window.height),
            },
            tx,
            ty,
            self.stored_side0,
            self.border,
            lod,
        )
    }

    /// Cut stored tile `(tx, ty)` of level `lod` out of that level's grid;
    /// see [`extract_tile`].
    pub fn extract_tile(
        &self,
        level_data: &[u8],
        level_width: u32,
        level_height: u32,
        tx: u32,
        ty: u32,
        lod: u8,
    ) -> Result<Vec<u8>> {
        let stored_side = self.stored_side0.checked_shr(u32::from(lod)).unwrap_or(0);
        extract_tile(
            level_data,
            level_width,
            level_height,
            tx,
            ty,
            stored_side,
            self.border,
        )
    }
}

fn check_dimensions(width: u32, height: u32) -> Result<()> {
    if width == 0 || height == 0 {
        return Err(Error::BadDimensions { width, height });
    }
    Ok(())
}

/// Deprecated: use [`TileGeometry::resample_tile_from`].
#[deprecated(since = "0.2.0", note = "use `TileGeometry::resample_tile_from`")]
#[allow(clippy::too_many_arguments)]
pub fn resample_tile_from(
    sample: impl FnMut(usize, usize) -> f32,
    level0_width: u32,
    level0_height: u32,
    tx: u32,
    ty: u32,
    stored_side0: u32,
    border: u8,
    lod: u8,
) -> Result<Vec<u8>> {
    TileGeometry::new(stored_side0, border).resample_tile_from(
        sample,
        level0_width,
        level0_height,
        tx,
        ty,
        lod,
    )
}

/// Deprecated: use [`TileGeometry::resample_tile`].
#[deprecated(since = "0.2.0", note = "use `TileGeometry::resample_tile`")]
#[allow(clippy::too_many_arguments)]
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
    TileGeometry::new(stored_side0, border).resample_tile(
        data,
        level0_width,
        level0_height,
        tx,
        ty,
        lod,
    )
}

/// Deprecated: use [`TileGeometry::source_bounds`].
#[deprecated(since = "0.2.0", note = "use `TileGeometry::source_bounds`")]
pub fn tile_source_bounds(
    tx: u32,
    ty: u32,
    stored_side0: u32,
    border: u8,
    lod: u8,
) -> Result<(i64, i64, i64, i64)> {
    TileGeometry::new(stored_side0, border).source_bounds(tx, ty, lod)
}

/// Deprecated: use [`TileGeometry::resample_tile_window`].
#[deprecated(since = "0.2.0", note = "use `TileGeometry::resample_tile_window`")]
#[allow(clippy::too_many_arguments)]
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
    TileGeometry::new(stored_side0, border).resample_tile_window(
        GridWindow {
            data: window,
            x0: window_x0,
            y0: window_y0,
            width: window_width,
            height: window_height,
        },
        tx,
        ty,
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
///
/// Parallelism: tiles are independent.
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
        return Err(Error::InvalidArgument(format!(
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

    /// The original direct 2D coverage average, kept as the reference the
    /// separable kernel must reproduce. `sample` returns NaN out of bounds.
    #[allow(clippy::too_many_arguments)]
    fn reference_box(
        sample: impl Fn(i64, i64) -> f32,
        origin_x: f64,
        origin_y: f64,
        step_x: f64,
        step_y: f64,
        dst_w: usize,
        dst_h: usize,
    ) -> Vec<f32> {
        let mut out = Vec::with_capacity(dst_w * dst_h);
        for dy in 0..dst_h {
            let y0 = origin_y + dy as f64 * step_y;
            let y1 = origin_y + (dy + 1) as f64 * step_y;
            for dx in 0..dst_w {
                let x0 = origin_x + dx as f64 * step_x;
                let x1 = origin_x + (dx + 1) as f64 * step_x;
                let (mut sum, mut weight) = (0.0f64, 0.0f64);
                for sy in y0.floor() as i64..y1.ceil() as i64 {
                    let wy = (y1.min((sy + 1) as f64) - y0.max(sy as f64)).max(0.0);
                    for sx in x0.floor() as i64..x1.ceil() as i64 {
                        let wx = (x1.min((sx + 1) as f64) - x0.max(sx as f64)).max(0.0);
                        if wx <= 0.0 || wy <= 0.0 {
                            continue;
                        }
                        let v = sample(sx, sy);
                        if !v.is_nan() {
                            sum += v as f64 * wx * wy;
                            weight += wx * wy;
                        }
                    }
                }
                out.push(if weight > 0.0 {
                    (sum / weight) as f32
                } else {
                    f32::NAN
                });
            }
        }
        out
    }

    /// Pseudo-random terrain-like grid with NaN holes (single pixels and
    /// blocks), deterministic per `seed`.
    fn noisy_grid(w: u32, h: u32, seed: u32) -> Vec<u8> {
        let mut state = seed.wrapping_mul(0x9E37_79B9) | 1;
        let mut next = move || {
            state ^= state << 13;
            state ^= state >> 17;
            state ^= state << 5;
            state
        };
        (0..h)
            .flat_map(|y| (0..w).map(move |x| (x, y)))
            .map(|(x, y)| {
                let r = next();
                if r % 23 == 0 || ((x / 7 + y / 5) % 11 == 0 && (x + y) % 3 != 0) {
                    f32::NAN
                } else {
                    (x as f32 * 0.37).sin() * 120.0 + y as f32 * 0.8 + (r % 1000) as f32 * 0.01
                }
            })
            .flat_map(f32::to_le_bytes)
            .collect()
    }

    fn assert_close(got: &[u8], want: &[f32], what: &str) {
        assert_eq!(got.len(), want.len() * 4, "{what}: length");
        for (i, &b) in want.iter().enumerate() {
            let a = f32::from_le_bytes(got[i * 4..i * 4 + 4].try_into().unwrap());
            assert_eq!(
                a.is_nan(),
                b.is_nan(),
                "{what}: hole mismatch at {i} ({a} vs {b})"
            );
            if !b.is_nan() {
                let tol = 1e-6 * b.abs().max(1.0);
                assert!((a - b).abs() <= tol, "{what}: sample {i} got {a}, want {b}");
            }
        }
    }

    #[test]
    fn separable_resample_matches_reference() {
        for (seed, (sw, sh, dw, dh)) in [
            (250, 120, 117, 53),
            (250, 120, 250, 120),
            (64, 64, 7, 3),
            (60, 60, 28, 28),
            (37, 41, 37 * 2, 41 * 3), // upsampling
            (100, 80, 1, 1),
            (9, 200, 4, 31),
        ]
        .into_iter()
        .enumerate()
        {
            let data = noisy_grid(sw, sh, seed as u32 + 1);
            let got = resample(&data, sw, sh, dw, dh).unwrap();
            let want = reference_box(
                |x, y| {
                    if x < 0 || y < 0 || x >= sw as i64 || y >= sh as i64 {
                        f32::NAN
                    } else {
                        at(&data, sw, x as u32, y as u32)
                    }
                },
                0.0,
                0.0,
                sw as f64 / dw as f64,
                sh as f64 / dh as f64,
                dw as usize,
                dh as usize,
            );
            assert_close(&got, &want, &format!("{sw}x{sh} -> {dw}x{dh}"));
        }
    }

    #[test]
    fn separable_tile_matches_reference() {
        let (w, h) = (230u32, 170u32);
        let data = noisy_grid(w, h, 99);
        let sample = |x: i64, y: i64| {
            if x < 0 || y < 0 || x >= w as i64 || y >= h as i64 {
                f32::NAN
            } else {
                at(&data, w, x as u32, y as u32)
            }
        };

        for (stored0, border) in [(64u32, 4u8), (64, 3), (32, 0), (64, 7)] {
            let geom = TileGeometry::new(stored0, border);
            let logical0 = stored0 - border as u32;
            for lod in 0..=3u8 {
                let Ok(p) = tile_window_params(0, 0, stored0, border, lod) else {
                    continue;
                };
                let side = p.stored as usize;
                for ty in 0..h.div_ceil(logical0) {
                    for tx in 0..w.div_ceil(logical0) {
                        let p = tile_window_params(tx, ty, stored0, border, lod).unwrap();
                        let want = reference_box(sample, p.src_x0, p.src_y0, p.s, p.s, side, side);
                        let got = geom.resample_tile(&data, w, h, tx, ty, lod).unwrap();
                        assert_close(
                            &got,
                            &want,
                            &format!("{stored0}/{border} lod {lod} tile ({tx},{ty})"),
                        );
                    }
                }
            }
        }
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
                    let from_tile = TileGeometry::new(stored0, border)
                        .resample_tile(&data, w, h, tx, ty, lod)
                        .unwrap();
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
        let geom = TileGeometry::new(stored0, border);

        for lod in 0..=2u8 {
            for ty in 0..count_y {
                for tx in 0..count_x {
                    let full = geom.resample_tile(&data, w, h, tx, ty, lod).unwrap();
                    let from_closure = geom
                        .resample_tile_from(
                            |x, y| at(&data, w, x as u32, y as u32),
                            w,
                            h,
                            tx,
                            ty,
                            lod,
                        )
                        .unwrap();
                    let (x0, x1, y0, y1) = geom.source_bounds(tx, ty, lod).unwrap();
                    let win = window_at(&data, w, h, x0, y0, x1, y1);
                    let window = GridWindow {
                        data: &win,
                        x0,
                        y0,
                        width: (x1 - x0) as u32,
                        height: (y1 - y0) as u32,
                    };
                    let from_window = geom.resample_tile_window(window, tx, ty, lod).unwrap();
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
    #[allow(deprecated)]
    fn deprecated_wrappers_match_tile_geometry() {
        let (w, h) = (100u32, 80u32);
        let data = grid(w, h);
        let geom = TileGeometry::new(64, 4);
        for lod in 0..=2u8 {
            let full = geom.resample_tile(&data, w, h, 1, 1, lod).unwrap();
            assert_eq!(resample_tile(&data, w, h, 1, 1, 64, 4, lod).unwrap(), full);
            let (x0, x1, y0, y1) = tile_source_bounds(1, 1, 64, 4, lod).unwrap();
            assert_eq!((x0, x1, y0, y1), geom.source_bounds(1, 1, lod).unwrap());
            let win = window_at(&data, w, h, x0, y0, x1, y1);
            let ww = (x1 - x0) as u32;
            let wh = (y1 - y0) as u32;
            assert_eq!(
                resample_tile_window(&win, x0, y0, ww, wh, 1, 1, 64, 4, lod).unwrap(),
                full
            );
            assert_eq!(
                resample_tile_from(
                    |x, y| at(&data, w, x as u32, y as u32),
                    w,
                    h,
                    1,
                    1,
                    64,
                    4,
                    lod
                )
                .unwrap(),
                full
            );
        }
    }

    #[test]
    fn geometry_extract_tile_matches_free_function() {
        let (w, h) = (40u32, 30u32);
        let data = grid(w, h);
        let geom = TileGeometry::new(32, 4);
        assert_eq!(
            geom.extract_tile(&data, w, h, 1, 0, 1).unwrap(),
            extract_tile(&data, w, h, 1, 0, 16, 4).unwrap()
        );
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
