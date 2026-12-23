//! Helpers for producing the per-level tiles of a LOD table.
//!
//! Level `k` samples the level-0 map on the vertex lattice of spacing `2^k`:
//! level-`k` vertex `i` sits exactly on level-0 vertex `i * 2^k`, so every
//! vertex of a coarse level is also a vertex of each finer level, as CDLOD
//! geomorphing needs. The value at a level-`k` vertex is the level-0 map
//! filtered with the vertex-centred tent `w(d) = (2^k - |d|) / 4^k`,
//! `|d| < 2^k`: the `[1 2 1] / 4` filter applied `k` times with the
//! decimation between steps, written directly in level-0 terms. Computing
//! every level straight from level 0 keeps tiles of any level independent.
//!
//! The filter skips NaN holes: a vertex is the weighted average of the
//! non-hole samples under its kernel, and a hole only when all of them are.
//! Holes therefore shrink (and small ones vanish) at coarser levels, and a
//! vertex just past the map's edge still gets a value when its kernel
//! reaches into the map. This direct definition differs slightly from
//! applying the hole-skipping `[1 2 1] / 4` level by level near holes and
//! edges; away from them the two are identical.
//!
//! See [`crate::Metadata`] for the tile layout of each level.
//! [`TileGeometry`] filters one tile at a time with bounded memory and
//! matches the [`downsample`] → [`extract_tile`] path up to floating-point
//! rounding.

use std::collections::VecDeque;

use crate::format::MAX_LOD;
use crate::metadata::{Metadata, level_extent};
use crate::{Error, Result};

fn expected_len(width: u32, height: u32) -> Result<usize> {
    (width as usize)
        .checked_mul(height as usize)
        .and_then(|n| n.checked_mul(4))
        .ok_or_else(|| Error::InvalidArgument("grid byte length overflow".into()))
}

fn check_lod(lod: u8) -> Result<()> {
    if lod > MAX_LOD {
        return Err(Error::InvalidArgument(format!(
            "lod {lod} exceeds the maximum {MAX_LOD}"
        )));
    }
    Ok(())
}

/// Filter a little-endian f32 level-0 grid onto the level-`lod` vertex
/// lattice. Returns the level grid and its `(width, height)`:
/// `ceil((extent - 1) / 2^lod) + 1` vertices per axis, matching
/// [`crate::LevelInfo`]'s `grid_width` / `grid_height`.
///
/// Level 0 is a copy. NaN holes are skipped; a vertex whose whole kernel is
/// holes is NaN.
///
/// Parallelism: levels are independent (each reads level 0), so separate
/// calls can run concurrently.
pub fn downsample(data: &[u8], width: u32, height: u32, lod: u8) -> Result<(Vec<u8>, u32, u32)> {
    check_dimensions(width, height)?;
    check_lod(lod)?;
    let expected = expected_len(width, height)?;
    if data.len() != expected {
        return Err(Error::BadDataLength {
            expected,
            got: data.len(),
        });
    }

    let dst_width = level_extent(width, lod);
    let dst_height = level_extent(height, lod);
    expected_len(dst_width, dst_height)?;
    let xs = AxisSpans::tent(0, lod, dst_width as usize, 0, i64::from(width));
    let ys = AxisSpans::tent(0, lod, dst_height as usize, 0, i64::from(height));
    let stride = width as usize;

    let out = separable_filter(&xs, &ys, |y, x0, row| {
        let start = y as usize * stride + x0 as usize;
        decode_f32_le(&data[start * 4..(start + row.len()) * 4], row);
    });
    Ok((f32s_to_le_bytes(&out), dst_width, dst_height))
}

/// Per-axis kernel footprints: for each output sample along one axis, the
/// first source index it covers and the weight of each source sample from
/// there on.
///
/// The filter is separable (a source sample's 2D weight is the product of its
/// per-axis weights) and NaN masking is linear, so a 2D filter is a
/// horizontal pass followed by a vertical pass over these spans.
struct AxisSpans {
    /// Per output sample: first source index, offset into `kernel`, length.
    spans: Vec<(i64, usize, usize)>,
    /// The shared kernel; every span is a (clipped) slice of it.
    kernel: Vec<f64>,
    /// Union of every span's source range (`lo >= hi` when all are empty).
    lo: i64,
    hi: i64,
}

/// Tent weight `(2^lod - |d|) / 4^lod` of a level-0 sample at signed
/// distance `d` from a level-`lod` vertex (zero for `|d| >= 2^lod`). Exact
/// in f64: every weight is dyadic.
fn tent_weight(lod: u8, d: i64) -> f64 {
    let step = 1i64 << lod;
    let w = (step - d.abs()).max(0);
    w as f64 / (step * step) as f64
}

impl AxisSpans {
    /// Output sample `i` is level-`lod` vertex `first + i`, centred on
    /// level-0 sample `(first + i) * 2^lod` with the tent of radius
    /// `2^lod - 1`. Source samples outside `[clip_lo, clip_hi)` are dropped:
    /// the callers treat them as holes, which contribute nothing.
    fn tent(first: i64, lod: u8, n: usize, clip_lo: i64, clip_hi: i64) -> Self {
        let step = 1i64 << lod;
        let radius = step - 1;
        let kernel: Vec<f64> = (-radius..=radius).map(|d| tent_weight(lod, d)).collect();

        let mut spans = Vec::with_capacity(n);
        let (mut lo, mut hi) = (i64::MAX, i64::MIN);
        for i in 0..n {
            let centre = (first + i as i64) * step;
            let j0 = (centre - radius).max(clip_lo);
            let j1 = (centre + radius + 1).min(clip_hi);
            if j0 < j1 {
                let offset = (j0 - (centre - radius)) as usize;
                spans.push((j0, offset, (j1 - j0) as usize));
                lo = lo.min(j0);
                hi = hi.max(j1);
            } else {
                spans.push((0, 0, 0));
            }
        }

        Self {
            spans,
            kernel,
            lo,
            hi,
        }
    }

    fn len(&self) -> usize {
        self.spans.len()
    }

    fn span(&self, i: usize) -> (i64, &[f64]) {
        let (start, offset, len) = self.spans[i];
        (start, &self.kernel[offset..offset + len])
    }
}

/// An output row being accumulated: per output column, the weighted sum of
/// the non-NaN samples and the total weight of those samples.
struct AccRow {
    dy: usize,
    sum: Vec<f64>,
    weight: Vec<f64>,
}

/// NaN-aware separable filter.
///
/// `fill_row(y, x0, row)` must write the source samples `x0 .. x0 + row.len()`
/// of source row `y` into `row` (NaN = hole); it is asked for every row in
/// the union of the vertical spans, in increasing order, each exactly once.
///
/// Each output is `Σ wy·Σ wx·v / Σ wy·Σ wx` over the non-NaN samples of its
/// footprint, or NaN when the footprint has none. Source rows are streamed:
/// each is reduced horizontally once and added to the (at most two, for a
/// tent) output rows whose footprint covers it, so memory stays
/// `O(source row + output row)` whatever the kernel size.
fn separable_filter(
    xs: &AxisSpans,
    ys: &AxisSpans,
    mut fill_row: impl FnMut(i64, i64, &mut [f32]),
) -> Vec<f32> {
    let dst_w = xs.len();
    let dst_h = ys.len();
    let mut out = vec![f32::NAN; dst_w * dst_h];
    if xs.lo >= xs.hi || ys.lo >= ys.hi {
        return out;
    }

    let mut src = vec![0.0f32; (xs.hi - xs.lo) as usize];
    let mut values = vec![0.0f64; src.len()];
    let mut mask = vec![0.0f64; src.len()];
    let mut row_sum = vec![0.0f64; dst_w];
    let mut row_weight = vec![0.0f64; dst_w];

    let mut active: VecDeque<AccRow> = VecDeque::with_capacity(2);
    let mut spare: Vec<AccRow> = Vec::new();
    let mut next_dy = 0usize;

    let finish = |row: &AccRow, out: &mut [f32]| {
        let out_row = &mut out[row.dy * dst_w..(row.dy + 1) * dst_w];
        for ((o, &s), &w) in out_row.iter_mut().zip(&row.sum).zip(&row.weight) {
            if w > 0.0 {
                *o = (s / w) as f32;
            }
        }
    };

    for y in ys.lo..ys.hi {
        // Retire output rows whose footprint ended above `y`.
        while let Some(front) = active.front() {
            let (start, wys) = ys.span(front.dy);
            if start + wys.len() as i64 > y {
                break;
            }
            let row = active.pop_front().expect("front exists");
            finish(&row, &mut out);
            spare.push(row);
        }
        // Activate output rows whose footprint starts at or above `y`.
        // Footprint starts are non-decreasing; empty spans are skipped.
        while next_dy < dst_h {
            let (start, wys) = ys.span(next_dy);
            if !wys.is_empty() && start > y {
                break;
            }
            if !wys.is_empty() {
                let mut row = spare.pop().unwrap_or_else(|| AccRow {
                    dy: 0,
                    sum: vec![0.0; dst_w],
                    weight: vec![0.0; dst_w],
                });
                row.dy = next_dy;
                row.sum.fill(0.0);
                row.weight.fill(0.0);
                active.push_back(row);
            }
            next_dy += 1;
        }

        fill_row(y, xs.lo, &mut src);
        for ((v, m), &s) in values.iter_mut().zip(mask.iter_mut()).zip(&src) {
            let hole = s.is_nan();
            *v = if hole { 0.0 } else { s as f64 };
            *m = if hole { 0.0 } else { 1.0 };
        }
        for dx in 0..dst_w {
            let (x0, wxs) = xs.span(dx);
            if wxs.is_empty() {
                row_sum[dx] = 0.0;
                row_weight[dx] = 0.0;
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
            row_sum[dx] = s;
            row_weight[dx] = w;
        }

        for acc in active.iter_mut() {
            let (start, wys) = ys.span(acc.dy);
            let Some(&wy) = wys.get((y - start) as usize) else {
                continue;
            };
            for dx in 0..dst_w {
                acc.sum[dx] += wy * row_sum[dx];
                acc.weight[dx] += wy * row_weight[dx];
            }
        }
    }

    for row in &active {
        finish(row, &mut out);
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

/// Level-`lod` vertex index of a stored tile's first sample, per axis.
fn tile_first_vertex(t: u32, stored_side: u32, border: u8, lod: u8) -> Result<i64> {
    if stored_side == 0 || border as u32 >= stored_side {
        return Err(Error::InvalidArgument(format!(
            "border {border} must be smaller than stored size {stored_side}"
        )));
    }
    check_lod(lod)?;
    let logical = i64::from(stored_side - border as u32);
    Ok(i64::from(t) * logical - i64::from(border / 2))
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

/// Tile layout shared by every LOD level of a table: the stored tile side
/// and the halo border, both constant across levels. Tile `(tx, ty)` of
/// level `lod` holds level-`lod` vertices starting at
/// `(tx, ty) * (stored_side - border) - border / 2`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TileGeometry {
    /// Stored tile side, including the halo border.
    pub stored_side: u32,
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
    pub const fn new(stored_side: u32, border: u8) -> Self {
        Self {
            stored_side,
            border,
        }
    }

    /// The geometry recorded in a table's metadata.
    pub const fn from_metadata(metadata: &Metadata) -> Self {
        Self::new(metadata.stored_side, metadata.border)
    }

    fn spans(&self, tx: u32, ty: u32, lod: u8, clip: SourceClip) -> Result<(AxisSpans, AxisSpans)> {
        let fx = tile_first_vertex(tx, self.stored_side, self.border, lod)?;
        let fy = tile_first_vertex(ty, self.stored_side, self.border, lod)?;
        expected_len(self.stored_side, self.stored_side)?;
        let side = self.stored_side as usize;
        Ok((
            AxisSpans::tent(fx, lod, side, clip.x_lo, clip.x_hi),
            AxisSpans::tent(fy, lod, side, clip.y_lo, clip.y_hi),
        ))
    }

    fn filter_tile(
        &self,
        fill_row: impl FnMut(i64, i64, &mut [f32]),
        clip: SourceClip,
        tx: u32,
        ty: u32,
        lod: u8,
    ) -> Result<Vec<u8>> {
        let (xs, ys) = self.spans(tx, ty, lod, clip)?;
        Ok(f32s_to_le_bytes(&separable_filter(&xs, &ys, fill_row)))
    }

    /// Integer level-0 source sample range `[x0, x1) x [y0, y1)` (unclipped)
    /// that tile `(tx, ty)` of level `lod` reads: its stored vertices'
    /// level-0 positions widened by the kernel radius `2^lod - 1`. Use it to
    /// extract a minimal window before [`TileGeometry::resample_tile_window`].
    ///
    /// Parallelism: windows can be prefetched ahead of filtering; neighbouring
    /// windows overlap by the halo and the kernel, so a shared cached source
    /// avoids re-reads.
    pub fn source_bounds(&self, tx: u32, ty: u32, lod: u8) -> Result<(i64, i64, i64, i64)> {
        let fx = tile_first_vertex(tx, self.stored_side, self.border, lod)?;
        let fy = tile_first_vertex(ty, self.stored_side, self.border, lod)?;
        let step = 1i64 << lod;
        let radius = step - 1;
        let last = i64::from(self.stored_side) - 1;

        Ok((
            fx * step - radius,
            (fx + last) * step + radius + 1,
            fy * step - radius,
            (fy + last) * step + radius + 1,
        ))
    }

    /// Filter stored tile `(tx, ty)` of level `lod` from a per-sample height
    /// reader, without ever materializing a full level-0 grid.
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
        self.filter_tile(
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
            lod,
        )
    }

    /// Filter stored tile `(tx, ty)` of level `lod` from a contiguous
    /// little-endian f32 level-0 grid.
    ///
    /// Equivalent to `extract_tile(downsample(level0, lod), ...)`. Prefer
    /// [`TileGeometry::resample_tile_from`] or
    /// [`TileGeometry::resample_tile_window`] when the full level-0 grid is
    /// too large to keep in memory.
    ///
    /// Parallelism: tiles (of any level) are independent and can be filtered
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
        self.filter_tile(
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
            lod,
        )
    }

    /// Filter stored tile `(tx, ty)` of level `lod` from a caller-extracted
    /// window of the level-0 grid.
    ///
    /// The window must cover the range returned by
    /// [`TileGeometry::source_bounds`], with NaN in the cells outside the
    /// map. Samples outside the window are treated as NaN.
    ///
    /// Parallelism: tiles are independent; extracting the next windows can
    /// overlap with filtering the current ones.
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
        self.filter_tile(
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
            lod,
        )
    }

    /// Cut stored tile `(tx, ty)` out of a level grid (any level: the stored
    /// side is constant); see [`extract_tile`].
    pub fn extract_tile(
        &self,
        level_data: &[u8],
        level_width: u32,
        level_height: u32,
        tx: u32,
        ty: u32,
    ) -> Result<Vec<u8>> {
        extract_tile(
            level_data,
            level_width,
            level_height,
            tx,
            ty,
            self.stored_side,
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

/// Cut stored tile `(tx, ty)` out of a level grid, ready for
/// `TileWriter::add_tile_at(lod, tx, ty, ..)`.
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

    /// Direct 2D reference: the tent of level `lod` centred on level-0
    /// vertex `(vx, vy) * 2^lod`, NaN-aware, over `sample` (NaN out of
    /// bounds).
    fn reference_vertex(sample: &impl Fn(i64, i64) -> f32, lod: u8, vx: i64, vy: i64) -> f32 {
        let step = 1i64 << lod;
        let (cx, cy) = (vx * step, vy * step);
        let (mut sum, mut weight) = (0.0f64, 0.0f64);
        for sy in cy - step + 1..cy + step {
            for sx in cx - step + 1..cx + step {
                let w = tent_weight(lod, sx - cx) * tent_weight(lod, sy - cy);
                let v = sample(sx, sy);
                if !v.is_nan() {
                    sum += v as f64 * w;
                    weight += w;
                }
            }
        }
        if weight > 0.0 {
            (sum / weight) as f32
        } else {
            f32::NAN
        }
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
                let tol = 1e-5 * b.abs().max(1.0);
                assert!((a - b).abs() <= tol, "{what}: sample {i} got {a}, want {b}");
            }
        }
    }

    fn sampler(data: &[u8], w: u32, h: u32) -> impl Fn(i64, i64) -> f32 + '_ {
        move |x, y| {
            if x < 0 || y < 0 || x >= w as i64 || y >= h as i64 {
                f32::NAN
            } else {
                at(data, w, x as u32, y as u32)
            }
        }
    }

    #[test]
    fn tent_equals_cascaded_binomial() {
        // [1 2 1] / 4 applied k times with decimation, expressed on level 0:
        // K_k(d) = sum_j h[j] K_{k-1}(d - j * 2^(k-1)).
        let mut kernel = vec![1.0f64]; // K_0, radius 0
        for lod in 1..=6u8 {
            let half = 1i64 << (lod - 1);
            let prev_r = half - 1;
            let r = 2 * half - 1;
            let prev_at = |d: i64| -> f64 {
                if d.abs() > prev_r {
                    0.0
                } else {
                    kernel[(d + prev_r) as usize]
                }
            };
            let next: Vec<f64> = (-r..=r)
                .map(|d| 0.25 * prev_at(d + half) + 0.5 * prev_at(d) + 0.25 * prev_at(d - half))
                .collect();
            for (i, &w) in next.iter().enumerate() {
                assert_eq!(w, tent_weight(lod, i as i64 - r), "lod {lod} offset {i}");
            }
            assert_eq!(next.iter().sum::<f64>(), 1.0);
            kernel = next;
        }
    }

    #[test]
    fn separable_downsample_matches_reference() {
        for (seed, (w, h)) in [
            (250u32, 120u32),
            (64, 64),
            (37, 41),
            (9, 200),
            (1, 1),
            (2, 3),
        ]
        .into_iter()
        .enumerate()
        {
            let data = noisy_grid(w, h, seed as u32 + 1);
            let sample = sampler(&data, w, h);
            for lod in 0..=4u8 {
                let (got, gw, gh) = downsample(&data, w, h, lod).unwrap();
                assert_eq!((gw, gh), (level_extent(w, lod), level_extent(h, lod)));
                let want: Vec<f32> = (0..gh as i64)
                    .flat_map(|vy| (0..gw as i64).map(move |vx| (vx, vy)))
                    .map(|(vx, vy)| reference_vertex(&sample, lod, vx, vy))
                    .collect();
                assert_close(&got, &want, &format!("{w}x{h} lod {lod}"));
            }
        }
    }

    #[test]
    fn separable_tile_matches_reference() {
        let (w, h) = (230u32, 170u32);
        let data = noisy_grid(w, h, 99);
        let sample = sampler(&data, w, h);

        for (stored, border) in [(32u32, 4u8), (16, 2), (64, 8)] {
            let geom = TileGeometry::new(stored, border);
            let logical = stored - border as u32;
            let left = i64::from(border / 2);
            for lod in 0..=3u8 {
                let count_x = w.div_ceil(logical).div_ceil(1 << lod);
                let count_y = h.div_ceil(logical).div_ceil(1 << lod);
                for ty in 0..count_y {
                    for tx in 0..count_x {
                        let fx = i64::from(tx * logical) - left;
                        let fy = i64::from(ty * logical) - left;
                        let want: Vec<f32> = (0..stored as i64)
                            .flat_map(|sy| (0..stored as i64).map(move |sx| (sx, sy)))
                            .map(|(sx, sy)| reference_vertex(&sample, lod, fx + sx, fy + sy))
                            .collect();
                        let got = geom.resample_tile(&data, w, h, tx, ty, lod).unwrap();
                        assert_close(
                            &got,
                            &want,
                            &format!("{stored}/{border} lod {lod} tile ({tx},{ty})"),
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn coarse_vertices_sit_on_the_fine_lattice() {
        // A symmetric kernel reproduces a linear ramp exactly away from the
        // edges, so a coarse vertex equals the level-0 sample it sits on.
        let (w, h) = (129u32, 97u32);
        let ramp = |x: u32, y: u32| 3.0 * x as f32 - 2.0 * y as f32 + 7.0;
        let data: Vec<u8> = (0..h)
            .flat_map(|y| (0..w).map(move |x| ramp(x, y)))
            .flat_map(f32::to_le_bytes)
            .collect();
        for lod in 1..=4u8 {
            let step = 1u32 << lod;
            let (level, gw, gh) = downsample(&data, w, h, lod).unwrap();
            for vy in 0..gh {
                for vx in 0..gw {
                    let (x0, y0) = (vx * step, vy * step);
                    if x0 < step || y0 < step || x0 + step > w || y0 + step > h {
                        continue; // kernel clipped by the map edge
                    }
                    let got = at(&level, gw, vx, vy);
                    assert!(
                        (got - ramp(x0, y0)).abs() < 1e-3,
                        "lod {lod} vertex ({vx},{vy}): got {got}, want {}",
                        ramp(x0, y0)
                    );
                }
            }
        }
    }

    #[test]
    fn last_vertex_reaches_the_map_edge() {
        // 100 samples: level 2 has ceil(99 / 4) + 1 = 26 vertices; the last
        // one sits at level-0 x = 100, past the edge, but its kernel reaches
        // samples 97..=99 so it carries data.
        let (w, h) = (100u32, 5u32);
        let data = grid(w, h);
        let (level, gw, gh) = downsample(&data, w, h, 2).unwrap();
        assert_eq!((gw, gh), (26, 2));
        for vy in 0..gh {
            assert!(!at(&level, gw, gw - 1, vy).is_nan());
        }
    }

    #[test]
    fn resample_tile_matches_global_path() {
        let (w, h) = (100u32, 80u32);
        let data = noisy_grid(w, h, 5);
        let geom = TileGeometry::new(32, 4);
        let logical = 28u32;

        for lod in 0..=3u8 {
            let (level, gw, gh) = downsample(&data, w, h, lod).unwrap();
            for ty in 0..h.div_ceil(logical).div_ceil(1 << lod) {
                for tx in 0..w.div_ceil(logical).div_ceil(1 << lod) {
                    let from_global = geom.extract_tile(&level, gw, gh, tx, ty).unwrap();
                    let from_tile = geom.resample_tile(&data, w, h, tx, ty, lod).unwrap();
                    assert_eq!(from_global.len(), from_tile.len());
                    for i in (0..from_global.len()).step_by(4) {
                        let a = f32::from_le_bytes(from_global[i..i + 4].try_into().unwrap());
                        let b = f32::from_le_bytes(from_tile[i..i + 4].try_into().unwrap());
                        // Vertices outside `level_extent` are NaN in the
                        // global path; their kernels miss the map entirely,
                        // so the tile path gives NaN there too.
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
        let data = noisy_grid(w, h, 11);
        let geom = TileGeometry::new(32, 4);
        let logical = 28u32;

        for lod in 0..=3u8 {
            for ty in 0..h.div_ceil(logical).div_ceil(1 << lod) {
                for tx in 0..w.div_ceil(logical).div_ceil(1 << lod) {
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
    fn level0_is_an_exact_copy() {
        let (w, h) = (8, 6);
        let data = noisy_grid(w, h, 3);
        let (out, gw, gh) = downsample(&data, w, h, 0).unwrap();
        assert_eq!((gw, gh), (w, h));
        for (a, b) in out.as_chunks::<4>().0.iter().zip(data.as_chunks::<4>().0) {
            let (a, b) = (f32::from_le_bytes(*a), f32::from_le_bytes(*b));
            assert!(a == b || (a.is_nan() && b.is_nan()));
        }
    }

    #[test]
    fn downsample_weights_a_vertex_and_its_neighbours() {
        // 3x3 -> level 1 vertex (0, 0) sees samples 0..=1 per axis with
        // weights (2, 1) / 4: (4*1 + 2*2 + 2*4 + 1*5) / 9 = 21 / 9.
        let data: Vec<u8> = [1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0]
            .into_iter()
            .flat_map(f32::to_le_bytes)
            .collect();
        let (out, gw, gh) = downsample(&data, 3, 3, 1).unwrap();
        assert_eq!((gw, gh), (2, 2));
        assert!((at(&out, 2, 0, 0) - 21.0 / 9.0).abs() < 1e-6);
        // Vertex (1, 1) sits on sample (2, 2) = 9 and sees 5, 6, 8 with
        // weights 1, 2, 2 against 4: (5 + 12 + 16 + 36) / 9.
        assert!((at(&out, 2, 1, 1) - 69.0 / 9.0).abs() < 1e-5);
    }

    #[test]
    fn downsample_skips_nan_holes() {
        let mut values = [5.0f32; 9];
        values[4] = f32::NAN; // the centre
        let data: Vec<u8> = values.into_iter().flat_map(f32::to_le_bytes).collect();
        let (out, _, _) = downsample(&data, 3, 3, 1).unwrap();
        // Vertex (1, 1) sits on sample (2, 2), not on the hole.
        assert_eq!(at(&out, 2, 1, 1), 5.0);
        // Vertex (0, 0) has the hole in its kernel but other samples too.
        assert_eq!(at(&out, 2, 0, 0), 5.0);
    }

    #[test]
    fn downsample_all_nan_stays_nan() {
        let data: Vec<u8> = [f32::NAN; 16]
            .into_iter()
            .flat_map(f32::to_le_bytes)
            .collect();
        let (out, _, _) = downsample(&data, 4, 4, 1).unwrap();
        assert!(
            out.as_chunks::<4>()
                .0
                .iter()
                .all(|c| f32::from_le_bytes(*c).is_nan())
        );
    }

    #[test]
    fn downsample_constant_grid_stays_constant() {
        let (w, h) = (17u32, 16u32);
        let data: Vec<u8> = (0..w * h).flat_map(|_| 7.5f32.to_le_bytes()).collect();
        for lod in 1..=3 {
            let (out, _, _) = downsample(&data, w, h, lod).unwrap();
            for c in out.as_chunks::<4>().0 {
                assert_eq!(f32::from_le_bytes(*c), 7.5);
            }
        }
    }

    #[test]
    fn downsample_rejects_bad_input() {
        assert!(downsample(&grid(4, 4), 4, 5, 1).is_err());
        assert!(downsample(&[], 0, 4, 1).is_err());
        assert!(downsample(&grid(4, 4), 4, 4, MAX_LOD + 1).is_err());
    }

    #[test]
    fn source_bounds_cover_the_kernel() {
        let geom = TileGeometry::new(16, 2);
        // Level 0, tile 0: vertices -1..15, no kernel widening.
        assert_eq!(geom.source_bounds(0, 0, 0).unwrap(), (-1, 15, -1, 15));
        // Level 2, tile 1: vertices 13..29 -> level-0 52..=112, radius 3.
        assert_eq!(geom.source_bounds(1, 1, 2).unwrap(), (49, 116, 49, 116));
    }

    #[test]
    fn geometry_extract_tile_matches_free_function() {
        let (w, h) = (40u32, 30u32);
        let data = grid(w, h);
        let geom = TileGeometry::new(16, 4);
        assert_eq!(
            geom.extract_tile(&data, w, h, 1, 0).unwrap(),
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
        assert!(at(&tile, 16, 0, 1).is_nan());
        assert!(at(&tile, 16, 1, 0).is_nan());
        assert_eq!(at(&tile, 16, 1, 1), at(&data, w, 0, 0));
        assert_eq!(at(&tile, 16, 13, 1), at(&data, w, 12, 0));
        assert_eq!(at(&tile, 16, 14, 1), at(&data, w, 13, 0));
        assert_eq!(at(&tile, 16, 15, 1), at(&data, w, 14, 0));
        assert_eq!(at(&tile, 16, 1, 14), at(&data, w, 0, 13));
        assert_eq!(at(&tile, 16, 1, 15), at(&data, w, 0, 14));
    }
}
