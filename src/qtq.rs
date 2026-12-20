//! QTQ (QuadTree Quantization) encoder and decoder for `FORMAT_RF` heightmaps.
//!
//! Direct port of `MResource::QuadTreeRF` from the upstream plugin.

use crate::format::{MIN_BLOCK_SIZE, QTQ_HEADER_SIZE};
use crate::header::{read_f32, read_u16, write_f32, write_u16};
use crate::{Error, Result};

// Data encodings (stored in meta bits 3..1).
const DATA_ENCODE_FLAT: u8 = 0;
const DATA_ENCODE_U2: u8 = 1;
const DATA_ENCODE_U4: u8 = 2;
const DATA_ENCODE_U8: u8 = 3;
const DATA_ENCODE_U16: u8 = 4;
const DATA_ENCODE_FLOAT: u8 = 5;
const DATA_ENCODE_ONLY_HOLE: u8 = 6;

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

const FLOAT_HOLE: f32 = f32::NAN;

#[inline]
fn is_hole(v: f32) -> bool {
    v.is_nan()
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

    fn pixel_amount(&self) -> u32 {
        self.width() * self.width()
    }
}

/// A quadtree node used during encoding.
struct EncNode<'a> {
    region: PxRegion,
    data: &'a [f32],
    window_width: u32,
    depth: u8,
    h_encoding: u8,
    data_encoding: u8,
    accuracy: f32,
    min_height: f32,
    max_height: f32,
    has_hole: bool,
    children: Option<Box<[EncNode<'a>; 4]>>, // NE, NW, SE, SW
}

impl<'a> EncNode<'a> {
    fn new(
        region: PxRegion,
        data: &'a [f32],
        window_width: u32,
        accuracy: f32,
        depth: u8,
        h_encoding: u8,
    ) -> Self {
        let mut node = Self {
            region,
            data,
            window_width,
            depth,
            h_encoding,
            data_encoding: 255,
            accuracy,
            min_height: 0.0,
            max_height: 0.0,
            has_hole: false,
            children: None,
        };
        node.update_min_max();
        node
    }

    fn update_min_max(&mut self) {
        let r = self.region;
        let first = self.data[(r.left + r.top * self.window_width) as usize];
        self.min_height = first;
        self.max_height = first;
        for y in r.top..=r.bottom {
            for x in r.left..=r.right {
                let v = self.data[(x + y * self.window_width) as usize];
                if is_hole(v) {
                    self.has_hole = true;
                    continue;
                }
                if is_hole(self.max_height) || v > self.max_height {
                    self.max_height = v;
                }
                if is_hole(self.min_height) || v < self.min_height {
                    self.min_height = v;
                }
            }
        }
    }

    fn divide_upto_leaf(&mut self) {
        if self.region.width() <= MIN_BLOCK_SIZE {
            return;
        }
        let r = self.region;
        let bw = (r.right - r.left) / 2;
        let ne = PxRegion {
            left: r.left,
            right: r.left + bw,
            top: r.top,
            bottom: r.top + bw,
        };
        let nw = PxRegion {
            left: r.left + bw + 1,
            right: r.right,
            top: r.top,
            bottom: r.top + bw,
        };
        let se = PxRegion {
            left: r.left,
            right: r.left + bw,
            top: r.top + bw + 1,
            bottom: r.bottom,
        };
        let sw = PxRegion {
            left: r.left + bw + 1,
            right: r.right,
            top: r.top + bw + 1,
            bottom: r.bottom,
        };
        let d = self.depth + 1;
        let h = self.h_encoding;
        let w = self.window_width;
        let a = self.accuracy;
        let data = self.data;
        let mut children = Box::new([
            EncNode::new(ne, data, w, a, d, h),
            EncNode::new(nw, data, w, a, d, h),
            EncNode::new(se, data, w, a, d, h),
            EncNode::new(sw, data, w, a, d, h),
        ]);
        for c in children.iter_mut() {
            c.divide_upto_leaf();
        }
        self.children = Some(children);
    }

    fn flat_head_size(&self) -> u32 {
        1 + match self.h_encoding {
            H_ENCODE_U4 | H_ENCODE_U8 => 1,
            H_ENCODE_U16 => 2,
            H_ENCODE_FLOAT => 4,
            _ => unreachable!(),
        }
    }

    fn block_head_size(&self) -> u32 {
        1 + match self.h_encoding {
            H_ENCODE_U4 => 1,
            H_ENCODE_U8 => 2,
            H_ENCODE_U16 => 4,
            H_ENCODE_FLOAT => 8,
            _ => unreachable!(),
        }
    }

    /// Returns the optimal size for this node without dividing, and sets
    /// `data_encoding` accordingly.
    fn optimal_non_divide_size(&mut self) -> u32 {
        if is_hole(self.min_height) || is_hole(self.max_height) {
            self.data_encoding = DATA_ENCODE_ONLY_HOLE;
            return 1;
        }
        let dh = (self.max_height - self.min_height) as f64;
        if dh < self.accuracy as f64 && !self.has_hole {
            self.data_encoding = DATA_ENCODE_FLAT;
            return self.flat_head_size();
        }
        let mut size = self.block_head_size();
        let px = self.region.pixel_amount();
        let acc = self.accuracy as f64;
        if px.is_multiple_of(4) {
            let max = if self.has_hole { HU2_MAX } else { U2_MAX };
            if dh / max as f64 <= acc {
                self.data_encoding = DATA_ENCODE_U2;
                return size + px / 4;
            }
        }
        if px.is_multiple_of(2) {
            let max = if self.has_hole { HU4_MAX } else { U4_MAX };
            if dh / max as f64 <= acc {
                self.data_encoding = DATA_ENCODE_U4;
                return size + px / 2;
            }
        }
        let max = if self.has_hole { HU8_MAX } else { U8_MAX };
        if dh / max as f64 <= acc {
            self.data_encoding = DATA_ENCODE_U8;
            return size + px;
        }
        let max = if self.has_hole { HU16_MAX } else { U16_MAX };
        if dh / max as f64 <= acc {
            self.data_encoding = DATA_ENCODE_U16;
            return size + px * 2;
        }
        self.data_encoding = DATA_ENCODE_FLOAT;
        size = 1 + px * 4;
        size
    }

    /// Returns the optimal size, dividing children if that is smaller.
    fn optimal_size(&mut self) -> u32 {
        let size = self.optimal_non_divide_size();
        if let Some(children) = &mut self.children {
            let mut div_size = 0u32;
            for c in children.iter_mut() {
                div_size += c.optimal_size();
            }
            if div_size < size {
                return div_size;
            }
        }
        // Not dividing; drop children.
        self.children = None;
        size
    }

    fn save(&self, out: &mut Vec<u8>, root_min: f32, root_max: f32) {
        if let Some(children) = &self.children {
            for c in children.iter() {
                c.save(out, root_min, root_max);
            }
            return;
        }
        let meta = (self.depth << 4) | (self.data_encoding << 1) | (self.has_hole as u8);
        out.push(meta);
        self.encode_min_max(out, root_min, root_max);
        match self.data_encoding {
            DATA_ENCODE_FLOAT => self.encode_data_float(out),
            DATA_ENCODE_FLAT | DATA_ENCODE_ONLY_HOLE => {}
            DATA_ENCODE_U2 => self.encode_data_u2(out),
            DATA_ENCODE_U4 => self.encode_data_u4(out),
            DATA_ENCODE_U8 => self.encode_data_u8(out),
            DATA_ENCODE_U16 => self.encode_data_u16(out),
            _ => unreachable!(),
        }
    }

    fn encode_min_max(&self, out: &mut Vec<u8>, root_min: f32, root_max: f32) {
        if self.data_encoding == DATA_ENCODE_FLOAT || self.data_encoding == DATA_ENCODE_ONLY_HOLE {
            return;
        }
        let main_min = root_min as f64;
        let dh_main = (root_max - root_min) as f64;
        match self.h_encoding {
            H_ENCODE_U4 => {
                let (mut min4, mut max4) = (0u8, 0u8);
                if dh_main > 0.0000001 {
                    let step = dh_main / U4_MAX as f64;
                    let fmin = ((self.min_height as f64 - main_min) / step) as f32;
                    let fmax = ((self.max_height as f64 - main_min) / step) as f32;
                    min4 = fmin.min(U4_MAX as f32) as u8;
                    max4 = fmax.min(U4_MAX as f32) as u8;
                }
                out.push(min4 | (max4 << 4));
            }
            H_ENCODE_U8 => {
                let step = dh_main / U8_MAX as f64;
                let fmin = ((self.min_height as f64 - main_min) / step) as f32;
                let fmax = ((self.max_height as f64 - main_min) / step) as f32;
                out.push(fmin.min(U8_MAX as f32) as u8);
                if self.data_encoding != DATA_ENCODE_FLAT {
                    out.push(fmax.min(U8_MAX as f32) as u8);
                }
            }
            H_ENCODE_U16 => {
                let step = dh_main / U16_MAX as f64;
                let fmin = ((self.min_height as f64 - main_min) / step) as f32;
                let fmax = ((self.max_height as f64 - main_min) / step) as f32;
                let min16 = fmin.min(U16_MAX as f32) as u16;
                let max16 = fmax.min(U16_MAX as f32) as u16;
                let mut buf = [0u8; 2];
                write_u16(&mut buf, 0, min16);
                out.extend_from_slice(&buf);
                if self.data_encoding != DATA_ENCODE_FLAT {
                    write_u16(&mut buf, 0, max16);
                    out.extend_from_slice(&buf);
                }
            }
            H_ENCODE_FLOAT => {
                let mut buf = [0u8; 4];
                write_f32(&mut buf, 0, self.min_height);
                out.extend_from_slice(&buf);
                if self.data_encoding != DATA_ENCODE_FLAT {
                    write_f32(&mut buf, 0, self.max_height);
                    out.extend_from_slice(&buf);
                }
            }
            _ => unreachable!(),
        }
    }

    fn encode_data_u2(&self, out: &mut Vec<u8>) {
        let dh = (self.max_height - self.min_height) as f64;
        let maxu2 = if self.has_hole { HU2_MAX } else { U2_MAX };
        let step = dh / maxu2 as f64;
        let r = self.region;
        let mut vals = [0u8; 4];
        let mut vi = 0;
        for y in r.top..=r.bottom {
            for x in r.left..=r.right {
                let v = self.data[(x + y * self.window_width) as usize];
                let val = (v - self.min_height) as f64;
                vals[vi] = if is_hole(val as f32) {
                    U2_MAX as u8
                } else {
                    ((val / step) as u8).min(maxu2 as u8)
                };
                vi += 1;
                if vi == 4 {
                    vi = 0;
                    out.push(vals[0] | (vals[1] << 2) | (vals[2] << 4) | (vals[3] << 6));
                }
            }
        }
    }

    fn encode_data_u4(&self, out: &mut Vec<u8>) {
        let dh = (self.max_height - self.min_height) as f64;
        let maxu4 = if self.has_hole { HU4_MAX } else { U4_MAX };
        let step = dh / maxu4 as f64;
        let r = self.region;
        let mut vals = [0u8; 2];
        let mut vi = 0;
        for y in r.top..=r.bottom {
            for x in r.left..=r.right {
                let v = self.data[(x + y * self.window_width) as usize];
                let val = (v - self.min_height) as f64;
                vals[vi] = if is_hole(val as f32) {
                    U4_MAX as u8
                } else {
                    ((val / step) as u8).min(maxu4 as u8)
                };
                vi += 1;
                if vi == 2 {
                    vi = 0;
                    out.push(vals[0] | (vals[1] << 4));
                }
            }
        }
    }

    fn encode_data_u8(&self, out: &mut Vec<u8>) {
        let dh = (self.max_height - self.min_height) as f64;
        let maxu8 = if self.has_hole { HU8_MAX } else { U8_MAX } as f64;
        let step = dh / maxu8;
        let r = self.region;
        for y in r.top..=r.bottom {
            for x in r.left..=r.right {
                let v = self.data[(x + y * self.window_width) as usize];
                // Check for holes before min(): Rust's f64::min returns the
                // non-NaN operand, unlike C++ std::min which propagates NaN.
                let sval = if v.is_nan() {
                    u8::MAX
                } else {
                    let val = ((v - self.min_height) as f64 / step).min(maxu8);
                    (val as u8).min(U8_MAX as u8)
                };
                out.push(sval);
            }
        }
    }

    fn encode_data_u16(&self, out: &mut Vec<u8>) {
        let dh = (self.max_height - self.min_height) as f64;
        let maxu16 = if self.has_hole { HU16_MAX } else { U16_MAX } as f64;
        let step = dh / maxu16;
        let r = self.region;
        let mut buf = [0u8; 2];
        for y in r.top..=r.bottom {
            for x in r.left..=r.right {
                let v = self.data[(x + y * self.window_width) as usize];
                let sval = if v.is_nan() {
                    u16::MAX
                } else {
                    let val = ((v - self.min_height) as f64 / step).min(maxu16);
                    (val as u16).min(U16_MAX as u16)
                };
                write_u16(&mut buf, 0, sval);
                out.extend_from_slice(&buf);
            }
        }
    }

    fn encode_data_float(&self, out: &mut Vec<u8>) {
        let r = self.region;
        let mut buf = [0u8; 4];
        for y in r.top..=r.bottom {
            for x in r.left..=r.right {
                let v = self.data[(x + y * self.window_width) as usize];
                write_f32(&mut buf, 0, v);
                out.extend_from_slice(&buf);
            }
        }
    }
}

/// Compress raw f32 heightmap data with QTQ. `data` must be `width*width`
/// floats. Returns the QTQ payload (9-byte header + quadtree bytes).
pub fn compress_qtq(data: &[f32], width: u32, accuracy: f32) -> Result<Vec<u8>> {
    if width < 2 || !width.is_power_of_two() {
        return Err(Error::BadWidth(width));
    }
    let expected = (width as usize)
        .checked_mul(width as usize)
        .ok_or(Error::BadWidth(width))?;
    if data.len() != expected {
        return Err(Error::BadDataLength {
            expected,
            got: data.len(),
        });
    }
    let region = PxRegion::new(width);
    let mut root = EncNode::new(region, data, width, accuracy, 0, 255);
    // Choose h_encoding at the root.
    let dh = (root.max_height - root.min_height) as f64;
    root.h_encoding = if dh / U4_MAX as f64 <= accuracy as f64 {
        H_ENCODE_U4
    } else if dh / U8_MAX as f64 <= accuracy as f64 {
        H_ENCODE_U8
    } else if dh / U16_MAX as f64 <= accuracy as f64 {
        H_ENCODE_U16
    } else {
        H_ENCODE_FLOAT
    };
    let root_min = root.min_height;
    let root_max = root.max_height;

    let mut out = Vec::new();
    // QTQ header.
    let mut buf = [0u8; 4];
    write_f32(&mut buf, 0, root_min);
    out.extend_from_slice(&buf);
    write_f32(&mut buf, 0, root_max);
    out.extend_from_slice(&buf);
    out.push(root.h_encoding);

    root.divide_upto_leaf();
    let _size = root.optimal_size();
    root.save(&mut out, root_min, root_max);
    Ok(out)
}

// ---------------------------------------------------------------------------
// Decoder
// ---------------------------------------------------------------------------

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
        root_min: f32,
        root_max: f32,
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
            self.decode_min_max(input, pos, root_min, root_max)?;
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
        let r = self.region;
        let bw = (r.right - r.left) / 2;
        if bw == 0 {
            return Err(Error::BadQtq("branch width is zero".into()));
        }
        let regions = [
            PxRegion {
                left: r.left,
                right: r.left + bw,
                top: r.top,
                bottom: r.top + bw,
            },
            PxRegion {
                left: r.left + bw + 1,
                right: r.right,
                top: r.top,
                bottom: r.top + bw,
            },
            PxRegion {
                left: r.left,
                right: r.left + bw,
                top: r.top + bw + 1,
                bottom: r.bottom,
            },
            PxRegion {
                left: r.left + bw + 1,
                right: r.right,
                top: r.top + bw + 1,
                bottom: r.bottom,
            },
        ];
        let d = self.depth + 1;
        let h = self.h_encoding;
        for reg in regions {
            let mut child = DecNode::new(reg, d, h);
            child.load(data, window_width, input, pos, root_min, root_max)?;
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
        if dh_main < 0.00001 {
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
    root.load(&mut data, width, input, &mut pos, root_min, root_max)?;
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
            assert!((a - b).abs() < 0.1, "expected {a}, got {b}");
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
            assert!((a - b).abs() < 1.0, "expected {a}, got {b}");
        }
    }
}
