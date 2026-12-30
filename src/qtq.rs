//! QTQ (QuadTree Quantization) encoder and decoder for `FORMAT_RF` heightmaps.
//!
//! The bitstream is the one produced by `MResource::QuadTreeRF` in the
//! upstream plugin, and the decoder is a direct port of it. The encoder is
//! not a direct port: it writes the same format but quantizes against the
//! block range *as the decoder reconstructs it*, rounding to the nearest
//! level. That keeps every decoded sample within `accuracy` of its input
//! (up to f32 rounding) with no systematic bias, where the upstream encoder
//! truncates and can exceed `accuracy` while biasing heights downward.

use crate::format::{MIN_BLOCK_SIZE, QTQ_HEADER_SIZE};
use crate::half::{float_to_half, half_ceil, half_floor, half_to_float};
use crate::header::{read_f32, read_u16, write_f32};
use crate::{Error, Result};

// Data encodings (stored in meta bits 3..1).
const DATA_ENCODE_FLAT: u8 = 0;
const DATA_ENCODE_U2: u8 = 1;
const DATA_ENCODE_U4: u8 = 2;
const DATA_ENCODE_U8: u8 = 3;
const DATA_ENCODE_U16: u8 = 4;
const DATA_ENCODE_FLOAT: u8 = 5;
const DATA_ENCODE_ONLY_HOLE: u8 = 6;
/// A correction to the parent prediction. The meta byte is followed by a
/// sub-encoding byte (`FLAT`, `U2`, `U4`, `U8` or `U16`), the residual range
/// as half floats (one value for `FLAT`, else min then max) and the packed
/// residuals. Not part of the upstream format.
const DATA_ENCODE_PARENT: u8 = 7;

// Height encodings (how block min/max are quantized).
const H_ENCODE_U4: u8 = 0;
const H_ENCODE_U8: u8 = 1;
const H_ENCODE_U16: u8 = 2;
const H_ENCODE_FLOAT: u8 = 3;

const U2_MAX: u32 = 3;
const U4_MAX: u32 = 15;
const U8_MAX: u32 = 255;
const U16_MAX: u32 = 65535;

const HU2_MAX: u32 = 2;
const HU4_MAX: u32 = 14;
const HU8_MAX: u32 = 254;
const HU16_MAX: u32 = 65534;

/// Below this root height range the decoder ignores every block's min/max
/// header and decodes non-FLOAT blocks at the root minimum.
const DH_MAIN_COLLAPSE: f64 = 0.00001;

const FLOAT_HOLE: f32 = f32::NAN;

#[inline]
fn is_hole(v: f32) -> bool {
    v.is_nan()
}

/// Validate a QTQ accuracy (maximum absolute height error). `0` requests
/// lossless output.
pub(crate) fn validate_accuracy(accuracy: f32) -> Result<()> {
    if accuracy.is_finite() && accuracy >= 0.0 {
        Ok(())
    } else {
        Err(Error::InvalidArgument(format!(
            "accuracy must be finite and >= 0, got {accuracy}"
        )))
    }
}

/// Inclusive pixel region within the square window.
#[derive(Debug, Clone, Copy)]
struct PxRegion {
    left: u32,
    right: u32,
    top: u32,
    bottom: u32,
}

impl PxRegion {
    fn new(width: u32) -> Self {
        Self {
            left: 0,
            right: width - 1,
            top: 0,
            bottom: width - 1,
        }
    }

    fn width(&self) -> u32 {
        self.right - self.left + 1
    }

    fn pixel_amount(&self) -> u64 {
        u64::from(self.width()) * u64::from(self.width())
    }

    /// The four children in bitstream order (NE, NW, SE, SW in upstream
    /// naming), or `None` if the region is too small to split.
    fn quadrants(&self) -> Option<[PxRegion; 4]> {
        let bw = (self.right - self.left) / 2;
        if bw == 0 {
            return None;
        }
        let (l, r, t, b) = (self.left, self.right, self.top, self.bottom);
        Some([
            PxRegion {
                left: l,
                right: l + bw,
                top: t,
                bottom: t + bw,
            },
            PxRegion {
                left: l + bw + 1,
                right: r,
                top: t,
                bottom: t + bw,
            },
            PxRegion {
                left: l,
                right: l + bw,
                top: t + bw + 1,
                bottom: b,
            },
            PxRegion {
                left: l + bw + 1,
                right: r,
                top: t + bw + 1,
                bottom: b,
            },
        ])
    }
}

// ---------------------------------------------------------------------------
// Encoder
// ---------------------------------------------------------------------------

/// What Parent leaves are encoded against. Both grids are `width * width`.
pub(crate) struct ParentRef<'a> {
    /// The source heights (before FLATTEN).
    pub original: &'a [f32],
    /// The prediction from the decoded parent tile, NaN where there is none.
    pub prediction: &'a [f32],
    /// Maximum absolute error of a Parent leaf.
    pub accuracy: f32,
}

/// `(levels without holes, levels with holes)` of a packed data encoding.
fn levels_of(data_encoding: u8) -> Option<(u32, u32)> {
    match data_encoding {
        DATA_ENCODE_U2 => Some((U2_MAX, HU2_MAX)),
        DATA_ENCODE_U4 => Some((U4_MAX, HU4_MAX)),
        DATA_ENCODE_U8 => Some((U8_MAX, HU8_MAX)),
        DATA_ENCODE_U16 => Some((U16_MAX, HU16_MAX)),
        _ => None,
    }
}

/// Round-to-nearest level of `v`; NaN maps to the all-ones hole sentinel.
fn quantize(v: f32, min: f32, step: f64, full: u32, levels: u32) -> u32 {
    if is_hole(v) {
        full
    } else if step > 0.0 {
        ((f64::from(v) - f64::from(min)) / step)
            .round()
            .clamp(0.0, f64::from(levels)) as u32
    } else {
        0
    }
}

/// Pack quantized samples in little-endian bit order.
fn pack(data_encoding: u8, values: impl Iterator<Item = u32>, out: &mut Vec<u8>) {
    match data_encoding {
        DATA_ENCODE_U2 | DATA_ENCODE_U4 => {
            let bits = if data_encoding == DATA_ENCODE_U2 {
                2
            } else {
                4
            };
            let per_byte = 8 / bits;
            let mut byte = 0u8;
            let mut n = 0;
            for q in values {
                byte |= (q as u8) << (n * bits);
                n += 1;
                if n == per_byte {
                    out.push(byte);
                    byte = 0;
                    n = 0;
                }
            }
        }
        DATA_ENCODE_U8 => out.extend(values.map(|q| q as u8)),
        _ => {
            for q in values {
                out.extend_from_slice(&(q as u16).to_le_bytes());
            }
        }
    }
}

/// Encoder state shared by every node: the input, the root header the
/// decoder will see, and the accuracy target.
struct EncCtx<'a> {
    data: &'a [f32],
    window_width: u32,
    accuracy: f64,
    root_min: f32,
    h_encoding: u8,
    /// `root_max - root_min`, computed exactly as the decoder does.
    dh_main: f64,
    /// The root range is below `DH_MAIN_COLLAPSE` and within accuracy: every
    /// block decodes at the root minimum and its min/max byte is ignored.
    collapsed: bool,
    /// The root range is below `DH_MAIN_COLLAPSE` but above accuracy: the
    /// decoder cannot represent any quantized block, so only FLOAT and
    /// ONLY_HOLE leaves are emitted (lossless).
    float_only: bool,
    parent: Option<&'a ParentRef<'a>>,
}

impl EncCtx<'_> {
    fn indices(&self, r: PxRegion) -> impl Iterator<Item = usize> + '_ {
        let w = self.window_width;
        (r.top..=r.bottom).flat_map(move |y| (r.left..=r.right).map(move |x| (x + y * w) as usize))
    }

    fn pixels(&self, r: PxRegion) -> impl Iterator<Item = f32> + '_ {
        self.indices(r).map(|i| self.data[i])
    }

    /// The smallest Parent leaf under `limit` bytes whose every sample, as the
    /// decoder reconstructs it, is within the parent accuracy.
    fn plan_parent_leaf(&self, region: PxRegion, has_hole: bool, limit: u64) -> Option<Leaf> {
        let p = self.parent?;
        let (mut min, mut max) = (f32::NAN, f32::NAN);
        for i in self.indices(region) {
            let h = p.original[i];
            if is_hole(h) {
                continue;
            }
            let r = h - p.prediction[i];
            if !r.is_finite() {
                return None;
            }
            min = min.min(r);
            max = max.max(r);
        }
        if is_hole(min) {
            return None;
        }

        let accuracy = f64::from(p.accuracy);
        let fits = |decode: &dyn Fn(f32) -> f32| {
            self.indices(region).all(|i| {
                let h = p.original[i];
                let pred = p.prediction[i];
                is_hole(h) || (f64::from(pred + decode(h - pred)) - f64::from(h)).abs() <= accuracy
            })
        };
        let leaf = |sub_encoding, dec_min, dec_max, size| Leaf {
            data_encoding: DATA_ENCODE_PARENT,
            sub_encoding,
            qmin: 0,
            qmax: 0,
            dec_min,
            dec_max,
            size,
        };

        // Meta byte, sub-encoding byte, one half float.
        if !has_hole && limit > 4 {
            let mid = ((f64::from(min) + f64::from(max)) * 0.5) as f32;
            for half in [half_floor(mid), half_ceil(mid)].into_iter().flatten() {
                let v = half_to_float(half);
                if fits(&|_| v) {
                    return Some(leaf(DATA_ENCODE_FLAT, v, v, 4));
                }
            }
        }

        let dec_min = half_to_float(half_floor(min)?);
        let dec_max = half_to_float(half_ceil(max)?);
        let px = region.pixel_amount();
        for (encoding, num, den) in PACKED_SIZES {
            if !px.is_multiple_of(den) {
                continue;
            }
            // Meta byte, sub-encoding byte, two half floats.
            let size = 6 + px * num / den;
            if size >= limit {
                break;
            }
            let (full, holed) = levels_of(encoding)?;
            let levels = if has_hole { holed } else { full };
            let step = data_step(dec_min, dec_max, levels);
            let decode = |r: f32| {
                let q = quantize(r, dec_min, step, full, levels);
                (f64::from(dec_min) + f64::from(q) * step) as f32
            };
            if step * 0.5 <= accuracy && fits(&decode) {
                return Some(leaf(encoding, dec_min, dec_max, size));
            }
        }
        None
    }

    /// Number of levels of the root min/max grid for the current h_encoding.
    fn grid_max(&self) -> u32 {
        match self.h_encoding {
            H_ENCODE_U4 => U4_MAX,
            H_ENCODE_U8 => U8_MAX,
            H_ENCODE_U16 => U16_MAX,
            _ => unreachable!("grid_max on a FLOAT h_encoding"),
        }
    }

    /// Height of root-grid level `q`, bit-identical to the decoder.
    fn grid_value(&self, q: u32) -> f32 {
        let step = self.dh_main / f64::from(self.grid_max());
        (f64::from(self.root_min) + f64::from(q) * step) as f32
    }

    fn grid_position(&self, v: f32) -> f64 {
        let step = self.dh_main / f64::from(self.grid_max());
        (f64::from(v) - f64::from(self.root_min)) / step
    }

    /// Decoded block range `(qmin, qmax, min', max')` covering `[min, max]`.
    fn block_range(&self, min: f32, max: f32) -> (u32, u32, f32, f32) {
        if self.collapsed {
            return (0, 0, self.root_min, self.root_min);
        }
        if self.h_encoding == H_ENCODE_FLOAT {
            return (0, 0, min, max);
        }
        let m = self.grid_max();
        let clamp = |p: f64| p.clamp(0.0, f64::from(m)) as u32;
        let mut qmin = clamp(self.grid_position(min).floor());
        while qmin > 0 && self.grid_value(qmin) > min {
            qmin -= 1;
        }
        let mut qmax = clamp(self.grid_position(max).ceil()).max(qmin);
        while qmax < m && self.grid_value(qmax) < max {
            qmax += 1;
        }
        (qmin, qmax, self.grid_value(qmin), self.grid_value(qmax))
    }

    /// The single value a FLAT block decodes to, as `(header q, value)`.
    fn flat_value(&self, min: f32, max: f32) -> (u32, f32) {
        if self.collapsed {
            return (0, self.root_min);
        }
        let mid = (f64::from(min) + f64::from(max)) * 0.5;
        if self.h_encoding == H_ENCODE_FLOAT {
            return (0, mid as f32);
        }
        let m = self.grid_max();
        let step = self.dh_main / f64::from(m);
        let q = ((mid - f64::from(self.root_min)) / step)
            .round()
            .clamp(0.0, f64::from(m)) as u32;
        (q, self.grid_value(q))
    }
}

/// Data step for a block, bit-identical to the decoder.
fn data_step(dec_min: f32, dec_max: f32, levels: u32) -> f64 {
    f64::from((dec_max - dec_min) / levels as f32)
}

/// Packed data encodings as `(encoding, bytes per pixel num, den)`, smallest
/// first.
const PACKED_SIZES: [(u8, u64, u64); 4] = [
    (DATA_ENCODE_U2, 1, 4),
    (DATA_ENCODE_U4, 1, 2),
    (DATA_ENCODE_U8, 1, 1),
    (DATA_ENCODE_U16, 2, 1),
];

/// How a leaf block is stored.
#[derive(Debug, Clone, Copy)]
struct Leaf {
    data_encoding: u8,
    /// How a Parent leaf stores its residuals (Parent leaves only).
    sub_encoding: u8,
    /// Min/max header as root-grid levels (U4/U8/U16 h_encoding).
    qmin: u32,
    qmax: u32,
    /// Block min/max as the decoder reconstructs them.
    dec_min: f32,
    dec_max: f32,
    size: u64,
}

impl Leaf {
    fn simple(data_encoding: u8, size: u64) -> Self {
        Self {
            data_encoding,
            sub_encoding: 0,
            qmin: 0,
            qmax: 0,
            dec_min: 0.0,
            dec_max: 0.0,
            size,
        }
    }
}

/// A quadtree node used during encoding.
struct EncNode {
    region: PxRegion,
    depth: u8,
    /// Non-hole min/max (NaN if the region is all holes).
    min: f32,
    max: f32,
    has_hole: bool,
    leaf: Leaf,
    children: Option<Box<[EncNode; 4]>>,
}

impl EncNode {
    /// Build the full tree down to `MIN_BLOCK_SIZE` leaves, computing min/max
    /// bottom-up.
    fn build(ctx: &EncCtx, region: PxRegion, depth: u8) -> Self {
        let mut node = Self {
            region,
            depth,
            min: f32::NAN,
            max: f32::NAN,
            has_hole: false,
            leaf: Leaf::simple(DATA_ENCODE_ONLY_HOLE, 1),
            children: None,
        };
        let split = if region.width() > MIN_BLOCK_SIZE {
            region.quadrants()
        } else {
            None
        };
        if let Some(quads) = split {
            let children = Box::new(quads.map(|r| Self::build(ctx, r, depth + 1)));
            for c in children.iter() {
                // f32::min/max ignore a NaN operand.
                node.min = node.min.min(c.min);
                node.max = node.max.max(c.max);
                node.has_hole |= c.has_hole;
            }
            node.children = Some(children);
        } else {
            for v in ctx.pixels(region) {
                if is_hole(v) {
                    node.has_hole = true;
                } else {
                    node.min = node.min.min(v);
                    node.max = node.max.max(v);
                }
            }
        }
        node
    }

    fn flat_head_size(h_encoding: u8) -> u64 {
        1 + match h_encoding {
            H_ENCODE_U4 | H_ENCODE_U8 => 1,
            H_ENCODE_U16 => 2,
            H_ENCODE_FLOAT => 4,
            _ => unreachable!(),
        }
    }

    fn block_head_size(h_encoding: u8) -> u64 {
        1 + match h_encoding {
            H_ENCODE_U4 => 1,
            H_ENCODE_U8 => 2,
            H_ENCODE_U16 => 4,
            H_ENCODE_FLOAT => 8,
            _ => unreachable!(),
        }
    }

    /// Choose the smallest leaf encoding whose worst-case error is within
    /// accuracy.
    fn plan_leaf(&self, ctx: &EncCtx) -> Leaf {
        let px = self.region.pixel_amount();
        if is_hole(self.min) {
            return Leaf::simple(DATA_ENCODE_ONLY_HOLE, 1);
        }
        let float = Leaf::simple(DATA_ENCODE_FLOAT, 1 + px * 4);
        if ctx.float_only {
            return float;
        }

        let (min, max) = (self.min, self.max);
        if !self.has_hole {
            let (q, fv) = ctx.flat_value(min, max);
            let err = (f64::from(max) - f64::from(fv)).max(f64::from(fv) - f64::from(min));
            if err <= ctx.accuracy {
                return Leaf {
                    data_encoding: DATA_ENCODE_FLAT,
                    sub_encoding: 0,
                    qmin: q,
                    qmax: q,
                    dec_min: fv,
                    dec_max: fv,
                    size: Self::flat_head_size(ctx.h_encoding),
                };
            }
        }

        let (qmin, qmax, dec_min, dec_max) = ctx.block_range(min, max);
        let head = Self::block_head_size(ctx.h_encoding);
        for (encoding, num, den) in PACKED_SIZES {
            if !px.is_multiple_of(den) {
                continue;
            }
            let Some((full, holed)) = levels_of(encoding) else {
                continue;
            };
            let levels = if self.has_hole { holed } else { full };
            // Round-to-nearest: worst-case error is half a step.
            if data_step(dec_min, dec_max, levels) * 0.5 <= ctx.accuracy {
                return Leaf {
                    data_encoding: encoding,
                    sub_encoding: 0,
                    qmin,
                    qmax,
                    dec_min,
                    dec_max,
                    size: head + px * num / den,
                };
            }
        }
        float
    }

    /// Returns the optimal size, dividing children if that is smaller.
    fn optimal_size(&mut self, ctx: &EncCtx) -> u64 {
        self.leaf = self.plan_leaf(ctx);
        // The independent leaf wins ties.
        if let Some(parent) = ctx.plan_parent_leaf(self.region, self.has_hole, self.leaf.size) {
            self.leaf = parent;
        }
        if let Some(children) = &mut self.children {
            let div_size: u64 = children.iter_mut().map(|c| c.optimal_size(ctx)).sum();
            if div_size < self.leaf.size {
                return div_size;
            }
        }
        // Not dividing; drop children.
        self.children = None;
        self.leaf.size
    }

    /// Append the subtree and report whether it holds a Parent leaf.
    fn save(&self, ctx: &EncCtx, out: &mut Vec<u8>) -> bool {
        if let Some(children) = &self.children {
            let mut used_parent = false;
            for c in children.iter() {
                used_parent |= c.save(ctx, out);
            }
            return used_parent;
        }
        let leaf = self.leaf;
        let meta = (self.depth << 4) | (leaf.data_encoding << 1) | u8::from(self.has_hole);
        out.push(meta);
        if let (DATA_ENCODE_PARENT, Some(parent)) = (leaf.data_encoding, ctx.parent) {
            self.save_parent(ctx, parent, out);
            return true;
        }
        self.encode_min_max(ctx, out);
        match leaf.data_encoding {
            DATA_ENCODE_FLOAT => {
                for v in ctx.pixels(self.region) {
                    out.extend_from_slice(&v.to_le_bytes());
                }
            }
            encoding => {
                // FLAT and ONLY_HOLE have no samples.
                if let Some((full, holed)) = levels_of(encoding) {
                    let levels = if self.has_hole { holed } else { full };
                    let step = data_step(leaf.dec_min, leaf.dec_max, levels);
                    let values = ctx
                        .pixels(self.region)
                        .map(|v| quantize(v, leaf.dec_min, step, full, levels));
                    pack(encoding, values, out);
                }
            }
        }
        false
    }

    /// Everything of a Parent leaf after its meta byte.
    fn save_parent(&self, ctx: &EncCtx, parent: &ParentRef, out: &mut Vec<u8>) {
        let leaf = self.leaf;
        out.push(leaf.sub_encoding);
        // The range is already exactly representable as half floats.
        let mut push_half = |v: f32| out.extend_from_slice(&float_to_half(v).to_le_bytes());
        push_half(leaf.dec_min);
        let Some((full, holed)) = levels_of(leaf.sub_encoding) else {
            return; // FLAT
        };
        push_half(leaf.dec_max);
        let levels = if self.has_hole { holed } else { full };
        let step = data_step(leaf.dec_min, leaf.dec_max, levels);
        let values = ctx.indices(self.region).map(|i| {
            let r = parent.original[i] - parent.prediction[i];
            quantize(r, leaf.dec_min, step, full, levels)
        });
        pack(leaf.sub_encoding, values, out);
    }

    fn encode_min_max(&self, ctx: &EncCtx, out: &mut Vec<u8>) {
        let leaf = self.leaf;
        if leaf.data_encoding == DATA_ENCODE_FLOAT || leaf.data_encoding == DATA_ENCODE_ONLY_HOLE {
            return;
        }
        let flat = leaf.data_encoding == DATA_ENCODE_FLAT;
        match ctx.h_encoding {
            // Always one byte; for FLAT both nibbles hold the same level.
            H_ENCODE_U4 => out.push(leaf.qmin as u8 | ((leaf.qmax as u8) << 4)),
            H_ENCODE_U8 => {
                out.push(leaf.qmin as u8);
                if !flat {
                    out.push(leaf.qmax as u8);
                }
            }
            H_ENCODE_U16 => {
                out.extend_from_slice(&(leaf.qmin as u16).to_le_bytes());
                if !flat {
                    out.extend_from_slice(&(leaf.qmax as u16).to_le_bytes());
                }
            }
            H_ENCODE_FLOAT => {
                out.extend_from_slice(&leaf.dec_min.to_le_bytes());
                if !flat {
                    out.extend_from_slice(&leaf.dec_max.to_le_bytes());
                }
            }
            _ => unreachable!(),
        }
    }
}

/// Compress raw f32 heightmap data with QTQ. `data` must be `width*width`
/// floats. Returns the QTQ payload (9-byte header + quadtree bytes).
///
/// Every decoded non-hole sample is within `accuracy` of its input, up to
/// f32 rounding of the reconstruction; `accuracy = 0` is lossless.
#[cfg(test)]
pub fn compress_qtq(data: &[f32], width: u32, accuracy: f32) -> Result<Vec<u8>> {
    Ok(compress_qtq_with_parent(data, width, accuracy, None)?.0)
}

/// Compress `width * width` heights with QTQ, possibly with Parent leaves. The
/// flag is true if it emitted at least one, in which case decoding needs the
/// same prediction. See `compress_qtq` for the accuracy guarantee.
pub(crate) fn compress_qtq_with_parent(
    data: &[f32],
    width: u32,
    accuracy: f32,
    parent: Option<&ParentRef>,
) -> Result<(Vec<u8>, bool)> {
    validate_accuracy(accuracy)?;
    if width < 2 || !width.is_power_of_two() {
        return Err(Error::BadWidth(width));
    }
    let expected = (width as usize)
        .checked_mul(width as usize)
        .ok_or(Error::BadWidth(width))?;
    let parent_lengths = parent.map(|p| [p.original.len(), p.prediction.len()]);
    for got in [data.len()]
        .into_iter()
        .chain(parent_lengths.into_iter().flatten())
    {
        if got != expected {
            return Err(Error::BadDataLength { expected, got });
        }
    }
    let mut ctx = EncCtx {
        data,
        window_width: width,
        accuracy: f64::from(accuracy),
        root_min: 0.0,
        h_encoding: H_ENCODE_FLOAT,
        dh_main: 0.0,
        collapsed: false,
        float_only: false,
        parent,
    };
    let mut root = EncNode::build(&ctx, PxRegion::new(width), 0);
    let (root_min, root_max) = (root.min, root.max);
    // Mirror the decoder: it subtracts in f32 before widening.
    let dh_main = f64::from(root_max - root_min);
    let acc = ctx.accuracy;
    // NaN (all holes) fails every comparison and falls through to FLOAT.
    let (h_encoding, collapsed, float_only) = if dh_main < DH_MAIN_COLLAPSE {
        if dh_main <= acc {
            (H_ENCODE_U4, true, false)
        } else {
            (H_ENCODE_FLOAT, false, true)
        }
    } else if dh_main / f64::from(U4_MAX) <= acc {
        (H_ENCODE_U4, false, false)
    } else if dh_main / f64::from(U8_MAX) <= acc {
        (H_ENCODE_U8, false, false)
    } else if dh_main / f64::from(U16_MAX) <= acc {
        (H_ENCODE_U16, false, false)
    } else {
        (H_ENCODE_FLOAT, false, false)
    };
    ctx.root_min = root_min;
    ctx.h_encoding = h_encoding;
    ctx.dh_main = dh_main;
    ctx.collapsed = collapsed;
    ctx.float_only = float_only;

    let size = root.optimal_size(&ctx);
    let mut out = Vec::with_capacity(QTQ_HEADER_SIZE + size as usize);
    let mut buf = [0u8; 4];
    write_f32(&mut buf, 0, root_min);
    out.extend_from_slice(&buf);
    write_f32(&mut buf, 0, root_max);
    out.extend_from_slice(&buf);
    out.push(h_encoding);
    let used_parent = root.save(&ctx, &mut out);
    debug_assert_eq!(out.len() as u64, QTQ_HEADER_SIZE as u64 + size);
    Ok((out, used_parent))
}

// ---------------------------------------------------------------------------
// Decoder
// ---------------------------------------------------------------------------

/// Parent-leaf state of one decode.
struct DecParent<'a> {
    prediction: Option<&'a [f32]>,
    /// Reconstructed `(index, height)` of every Parent-leaf sample.
    samples: Vec<(usize, f32)>,
}

struct DecNode {
    region: PxRegion,
    depth: u8,
    h_encoding: u8,
    data_encoding: u8,
    has_hole: bool,
    min_height: f32,
    max_height: f32,
}

impl DecNode {
    fn new(region: PxRegion, depth: u8, h_encoding: u8) -> Self {
        Self {
            region,
            depth,
            h_encoding,
            data_encoding: 255,
            has_hole: false,
            min_height: 0.0,
            max_height: 0.0,
        }
    }

    fn load(
        &mut self,
        data: &mut [f32],
        window_width: u32,
        input: &[u8],
        pos: &mut usize,
        root: (f32, f32),
        parent: &mut DecParent,
    ) -> Result<()> {
        if *pos >= input.len() {
            return Err(Error::BadQtq("unexpected end of data".into()));
        }
        let meta = input[*pos];
        let cdepth = meta >> 4;
        self.data_encoding = (meta & 0xE) >> 1;
        if cdepth == self.depth {
            *pos += 1;
            self.has_hole = meta & 1 != 0;
            if self.data_encoding == DATA_ENCODE_PARENT {
                return self.decode_parent(data, window_width, input, pos, parent);
            }
            self.decode_min_max(input, pos, root.0, root.1)?;
            match self.data_encoding {
                DATA_ENCODE_FLAT => self.decode_flat(data, window_width),
                DATA_ENCODE_U2 => self.decode_u2(data, window_width, input, pos)?,
                DATA_ENCODE_U4 => self.decode_u4(data, window_width, input, pos)?,
                DATA_ENCODE_U8 => self.decode_u8(data, window_width, input, pos)?,
                DATA_ENCODE_U16 => self.decode_u16(data, window_width, input, pos)?,
                DATA_ENCODE_FLOAT => self.decode_float(data, window_width, input, pos)?,
                DATA_ENCODE_ONLY_HOLE => self.decode_only_hole(data, window_width),
                other => {
                    return Err(Error::BadQtq(format!("invalid data encoding {other}")));
                }
            }
            return Ok(());
        }
        // Divide.
        let regions = self
            .region
            .quadrants()
            .ok_or_else(|| Error::BadQtq("branch width is zero".into()))?;
        let d = self.depth + 1;
        let h = self.h_encoding;
        for reg in regions {
            let mut child = DecNode::new(reg, d, h);
            child.load(data, window_width, input, pos, root, parent)?;
        }
        Ok(())
    }

    fn decode_parent(
        &self,
        data: &mut [f32],
        w: u32,
        input: &[u8],
        pos: &mut usize,
        parent: &mut DecParent,
    ) -> Result<()> {
        let prediction = parent
            .prediction
            .ok_or_else(|| Error::BadQtq("Parent leaf without a parent prediction".into()))?;
        let mut take = |n: usize| {
            let bytes = input
                .get(*pos..*pos + n)
                .ok_or_else(|| Error::BadQtq("unexpected end in Parent leaf".into()))?;
            *pos += n;
            Ok::<_, Error>(bytes)
        };
        let sub_encoding = take(1)?[0];
        let packed = levels_of(sub_encoding);
        if packed.is_none() && sub_encoding != DATA_ENCODE_FLAT {
            return Err(Error::BadQtq(format!(
                "invalid Parent sub-encoding {sub_encoding}"
            )));
        }
        let mut half = || {
            let v = half_to_float(read_u16(take(2)?, 0));
            if v.is_finite() {
                Ok(v)
            } else {
                Err(Error::BadQtq("non-finite Parent residual range".into()))
            }
        };
        let min = half()?;
        let max = if packed.is_some() { half()? } else { min };

        let (bits, step, sentinel) = match packed {
            Some((full, holed)) => {
                let levels = if self.has_hole { holed } else { full };
                let sentinel = self.has_hole.then_some(full);
                (
                    (full + 1).trailing_zeros() as usize,
                    data_step(min, max, levels),
                    sentinel,
                )
            }
            None => (0, 0.0, None),
        };
        let values = take((self.region.pixel_amount() as usize * bits).div_ceil(8))?;

        let r = self.region;
        let indices =
            (r.top..=r.bottom).flat_map(|y| (r.left..=r.right).map(move |x| (x + y * w) as usize));
        for (n, i) in indices.enumerate() {
            let q = match bits {
                0 => 0,
                16 => u32::from(read_u16(values, n * 2)),
                _ => u32::from(values[n * bits / 8] >> (n * bits % 8)) & ((1 << bits) - 1),
            };
            let value = if sentinel == Some(q) {
                FLOAT_HOLE
            } else {
                let p = prediction[i];
                if !p.is_finite() {
                    return Err(Error::BadQtq("sample has no parent prediction".into()));
                }
                p + (f64::from(min) + f64::from(q) * step) as f32
            };
            data[i] = value;
            parent.samples.push((i, value));
        }
        Ok(())
    }

    fn decode_min_max(
        &mut self,
        input: &[u8],
        pos: &mut usize,
        root_min: f32,
        root_max: f32,
    ) -> Result<()> {
        if self.data_encoding == DATA_ENCODE_FLOAT || self.data_encoding == DATA_ENCODE_ONLY_HOLE {
            return Ok(());
        }
        let main_min = root_min as f64;
        let dh_main = (root_max - root_min) as f64;
        if dh_main < DH_MAIN_COLLAPSE {
            self.min_height = root_min;
            self.max_height = root_min;
            *pos += 1; // H_ENCODE_U4 single byte
            if self.h_encoding != H_ENCODE_U4 {
                return Err(Error::BadQtq(
                    "dh_main near zero but h_encoding is not U4".into(),
                ));
            }
            return Ok(());
        }
        match self.h_encoding {
            H_ENCODE_U4 => {
                let b = *input
                    .get(*pos)
                    .ok_or_else(|| Error::BadQtq("unexpected end in U4 min/max".into()))?;
                *pos += 1;
                let min4 = (b & 0xF) as f64;
                let max4 = ((b & 0xF0) >> 4) as f64;
                let step = dh_main / U4_MAX as f64;
                self.min_height = (main_min + min4 * step) as f32;
                self.max_height = (main_min + max4 * step) as f32;
            }
            H_ENCODE_U8 => {
                let step = dh_main / U8_MAX as f64;
                let min8 = *input
                    .get(*pos)
                    .ok_or_else(|| Error::BadQtq("unexpected end in U8 min".into()))?
                    as f64;
                *pos += 1;
                self.min_height = (main_min + min8 * step) as f32;
                if self.data_encoding == DATA_ENCODE_FLAT {
                    self.max_height = self.min_height;
                } else {
                    let max8 = *input
                        .get(*pos)
                        .ok_or_else(|| Error::BadQtq("unexpected end in U8 max".into()))?
                        as f64;
                    *pos += 1;
                    self.max_height = (main_min + max8 * step) as f32;
                }
            }
            H_ENCODE_U16 => {
                let step = dh_main / U16_MAX as f64;
                if *pos + 2 > input.len() {
                    return Err(Error::BadQtq("unexpected end in U16 min".into()));
                }
                let min16 = read_u16(input, *pos) as f64;
                *pos += 2;
                self.min_height = (main_min + min16 * step) as f32;
                if self.data_encoding == DATA_ENCODE_FLAT {
                    self.max_height = self.min_height;
                } else {
                    if *pos + 2 > input.len() {
                        return Err(Error::BadQtq("unexpected end in U16 max".into()));
                    }
                    let max16 = read_u16(input, *pos) as f64;
                    *pos += 2;
                    self.max_height = (main_min + max16 * step) as f32;
                }
            }
            H_ENCODE_FLOAT => {
                if *pos + 4 > input.len() {
                    return Err(Error::BadQtq("unexpected end in float min".into()));
                }
                self.min_height = read_f32(input, *pos);
                *pos += 4;
                if self.data_encoding == DATA_ENCODE_FLAT {
                    self.max_height = self.min_height;
                } else {
                    if *pos + 4 > input.len() {
                        return Err(Error::BadQtq("unexpected end in float max".into()));
                    }
                    self.max_height = read_f32(input, *pos);
                    *pos += 4;
                }
            }
            other => {
                return Err(Error::BadQtq(format!("invalid h_encoding {other}")));
            }
        }
        Ok(())
    }

    fn decode_flat(&self, data: &mut [f32], w: u32) {
        let r = self.region;
        for y in r.top..=r.bottom {
            for x in r.left..=r.right {
                data[(x + y * w) as usize] = self.min_height;
            }
        }
    }

    fn decode_only_hole(&self, data: &mut [f32], w: u32) {
        let r = self.region;
        for y in r.top..=r.bottom {
            for x in r.left..=r.right {
                data[(x + y * w) as usize] = FLOAT_HOLE;
            }
        }
    }

    fn decode_u2(&self, data: &mut [f32], w: u32, input: &[u8], pos: &mut usize) -> Result<()> {
        let dh = self.max_height - self.min_height;
        let step = if self.has_hole {
            dh / HU2_MAX as f32
        } else {
            dh / U2_MAX as f32
        } as f64;
        let r = self.region;
        let mut vals = [0u8; 4];
        let mut vi = 0;
        for y in r.top..=r.bottom {
            for x in r.left..=r.right {
                if vi == 0 {
                    let b = *input
                        .get(*pos)
                        .ok_or_else(|| Error::BadQtq("unexpected end in U2 data".into()))?;
                    *pos += 1;
                    vals[0] = b & 0x3;
                    vals[1] = (b & 0xC) >> 2;
                    vals[2] = (b & 0x30) >> 4;
                    vals[3] = (b & 0xC0) >> 6;
                }
                let idx = (x + y * w) as usize;
                if self.has_hole && vals[vi] == U2_MAX as u8 {
                    data[idx] = FLOAT_HOLE;
                } else {
                    data[idx] = (self.min_height as f64 + vals[vi] as f64 * step) as f32;
                }
                vi += 1;
                if vi == 4 {
                    vi = 0;
                }
            }
        }
        Ok(())
    }

    fn decode_u4(&self, data: &mut [f32], w: u32, input: &[u8], pos: &mut usize) -> Result<()> {
        let dh = self.max_height - self.min_height;
        let step = if self.has_hole {
            dh / HU4_MAX as f32
        } else {
            dh / U4_MAX as f32
        } as f64;
        let r = self.region;
        let mut vals = [0u8; 2];
        let mut vi = 0;
        for y in r.top..=r.bottom {
            for x in r.left..=r.right {
                if vi == 0 {
                    let b = *input
                        .get(*pos)
                        .ok_or_else(|| Error::BadQtq("unexpected end in U4 data".into()))?;
                    *pos += 1;
                    vals[0] = b & 0xF;
                    vals[1] = (b & 0xF0) >> 4;
                }
                let idx = (x + y * w) as usize;
                if self.has_hole && vals[vi] == U4_MAX as u8 {
                    data[idx] = FLOAT_HOLE;
                } else {
                    data[idx] = (self.min_height as f64 + vals[vi] as f64 * step) as f32;
                }
                vi += 1;
                if vi == 2 {
                    vi = 0;
                }
            }
        }
        Ok(())
    }

    fn decode_u8(&self, data: &mut [f32], w: u32, input: &[u8], pos: &mut usize) -> Result<()> {
        let dh = self.max_height - self.min_height;
        let step = if self.has_hole {
            dh / HU8_MAX as f32
        } else {
            dh / U8_MAX as f32
        } as f64;
        let r = self.region;
        for y in r.top..=r.bottom {
            for x in r.left..=r.right {
                let v = *input
                    .get(*pos)
                    .ok_or_else(|| Error::BadQtq("unexpected end in U8 data".into()))?;
                *pos += 1;
                let idx = (x + y * w) as usize;
                if self.has_hole && v == U8_MAX as u8 {
                    data[idx] = FLOAT_HOLE;
                } else {
                    data[idx] = (self.min_height as f64 + v as f64 * step) as f32;
                }
            }
        }
        Ok(())
    }

    fn decode_u16(&self, data: &mut [f32], w: u32, input: &[u8], pos: &mut usize) -> Result<()> {
        let dh = self.max_height - self.min_height;
        let step = if self.has_hole {
            dh / HU16_MAX as f32
        } else {
            dh / U16_MAX as f32
        } as f64;
        let r = self.region;
        for y in r.top..=r.bottom {
            for x in r.left..=r.right {
                if *pos + 2 > input.len() {
                    return Err(Error::BadQtq("unexpected end in U16 data".into()));
                }
                let v = read_u16(input, *pos);
                *pos += 2;
                let idx = (x + y * w) as usize;
                if self.has_hole && v == U16_MAX as u16 {
                    data[idx] = FLOAT_HOLE;
                } else {
                    data[idx] = (self.min_height as f64 + v as f64 * step) as f32;
                }
            }
        }
        Ok(())
    }

    fn decode_float(&self, data: &mut [f32], w: u32, input: &[u8], pos: &mut usize) -> Result<()> {
        let r = self.region;
        for y in r.top..=r.bottom {
            for x in r.left..=r.right {
                if *pos + 4 > input.len() {
                    return Err(Error::BadQtq("unexpected end in float data".into()));
                }
                data[(x + y * w) as usize] = read_f32(input, *pos);
                *pos += 4;
            }
        }
        Ok(())
    }
}

/// Decompress a QTQ payload into `width*width` f32 values.
///
/// The entire input must be consumed by the QTQ tree; trailing bytes are
/// rejected.
pub fn decompress_qtq(input: &[u8], width: u32) -> Result<Vec<f32>> {
    let (data, consumed) = decompress_qtq_counted(input, width)?;
    if consumed != input.len() {
        return Err(Error::BadQtq(format!(
            "trailing bytes after QTQ tree: consumed {consumed} of {}",
            input.len()
        )));
    }
    Ok(data)
}

/// Decompress QTQ and return the number of consumed input bytes. Used by the
/// tiled format to account for a preceding FLATTEN header.
pub(crate) fn decompress_qtq_counted(input: &[u8], width: u32) -> Result<(Vec<f32>, usize)> {
    let mut parent = DecParent {
        prediction: None,
        samples: Vec::new(),
    };
    decompress_qtq_inner(input, width, &mut parent)
}

/// Heights and the `(index, height)` of the Parent-leaf samples among them.
pub(crate) type ParentDecoded = (Vec<f32>, Vec<(usize, f32)>);

/// Decompress a QTQ payload that may hold Parent leaves, also returning the
/// `(index, height)` of their samples: whatever is added to the grid afterwards
/// (FLATTEN planes) must not apply to them. The whole input must be consumed.
pub(crate) fn decompress_qtq_with_parent(
    input: &[u8],
    width: u32,
    prediction: &[f32],
) -> Result<ParentDecoded> {
    if prediction.len() as u64 != u64::from(width) * u64::from(width) {
        return Err(Error::InvalidArgument(
            "parent prediction does not match the tile size".into(),
        ));
    }
    let mut parent = DecParent {
        prediction: Some(prediction),
        samples: Vec::new(),
    };
    let (data, consumed) = decompress_qtq_inner(input, width, &mut parent)?;
    if consumed != input.len() {
        return Err(Error::BadQtq(format!(
            "trailing bytes after QTQ tree: consumed {consumed} of {}",
            input.len()
        )));
    }
    Ok((data, parent.samples))
}

fn decompress_qtq_inner(
    input: &[u8],
    width: u32,
    parent: &mut DecParent,
) -> Result<(Vec<f32>, usize)> {
    if width < 2 || !width.is_power_of_two() {
        return Err(Error::BadWidth(width));
    }
    if input.len() < QTQ_HEADER_SIZE {
        return Err(Error::TooShort {
            needed: QTQ_HEADER_SIZE,
            got: input.len(),
        });
    }
    let expected = (width as usize)
        .checked_mul(width as usize)
        .ok_or(Error::BadWidth(width))?;
    let root_min = read_f32(input, 0);
    let root_max = read_f32(input, 4);
    let h_encoding = input[8];
    let mut pos = QTQ_HEADER_SIZE;
    let mut data = vec![0.0f32; expected];
    let region = PxRegion::new(width);
    let mut root = DecNode::new(region, 0, h_encoding);
    root.min_height = root_min;
    root.max_height = root_max;
    root.load(
        &mut data,
        width,
        input,
        &mut pos,
        (root_min, root_max),
        parent,
    )?;
    Ok((data, pos))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn qtq_roundtrip_flat() {
        let width = 8u32;
        let data = vec![5.0f32; (width * width) as usize];
        let compressed = compress_qtq(&data, width, 0.02).unwrap();
        let decompressed = decompress_qtq(&compressed, width).unwrap();
        for (a, b) in data.iter().zip(decompressed.iter()) {
            assert!((a - b).abs() < 0.02, "expected {a}, got {b}");
        }
    }

    #[test]
    fn qtq_roundtrip_gradient() {
        let width = 16u32;
        let mut data = Vec::new();
        for y in 0..width {
            for x in 0..width {
                data.push((x + y) as f32 * 0.5);
            }
        }
        let compressed = compress_qtq(&data, width, 0.02).unwrap();
        let decompressed = decompress_qtq(&compressed, width).unwrap();
        for (a, b) in data.iter().zip(decompressed.iter()) {
            assert!((a - b).abs() <= 0.02 + 1e-5, "expected {a}, got {b}");
        }
    }

    #[test]
    fn qtq_roundtrip_with_holes() {
        let width = 8u32;
        let mut data = vec![1.0f32; (width * width) as usize];
        data[0] = f32::NAN;
        data[10] = f32::NAN;
        let compressed = compress_qtq(&data, width, 0.02).unwrap();
        let decompressed = decompress_qtq(&compressed, width).unwrap();
        assert!(decompressed[0].is_nan());
        assert!(decompressed[10].is_nan());
        assert!((decompressed[1] - 1.0).abs() < 0.02);
    }

    #[test]
    fn qtq_rejects_trailing_bytes() {
        let width = 8u32;
        let data = vec![5.0f32; (width * width) as usize];
        let mut compressed = compress_qtq(&data, width, 0.02).unwrap();
        compressed.push(0xAA);
        assert!(decompress_qtq(&compressed, width).is_err());
    }

    #[test]
    fn qtq_roundtrip_large_range() {
        let width = 32u32;
        let mut data = Vec::new();
        for i in 0..(width * width) {
            data.push((i as f32) * 100.0);
        }
        let compressed = compress_qtq(&data, width, 0.5).unwrap();
        let decompressed = decompress_qtq(&compressed, width).unwrap();
        for (a, b) in data.iter().zip(decompressed.iter()) {
            assert!((a - b).abs() <= 0.5 + 0.1, "expected {a}, got {b}");
        }
    }
}
