//! Node-bounds blob (blob 1 of a tiled table).
//!
//! One `(f32 min, f32 max)` pair per tile ("node"), little-endian, in tile
//! blob order: levels in increasing order, row-major within a level, so node
//! `i` is the tile stored in blob `i + 2`. Heights are raw stored values, in
//! the same units as the tile headers. An all-hole node is `(NaN, NaN)`.
//!
//! The bounds are conservative for CDLOD selection and culling. The bound of
//! a node at level `k` covers:
//! - its own stored samples over its mesh (core plus the closing edge
//!   vertex),
//! - its parent's samples over the same area (the geomorph target), and
//! - the bounds of all its children,
//!
//! so a parent's bound always contains its children's. With QTQ the bounds
//! are widened by the encoding accuracy (plus f32 rounding), so they also
//! hold the decoded heights.

use crate::format::BOUNDS_NODE_SIZE;
use crate::metadata::Metadata;
use crate::{Error, Result};

/// Decoded node bounds of a table, indexed like its tiles.
#[derive(Debug, Clone)]
pub struct NodeBounds {
    metadata: Metadata,
    nodes: Vec<(f32, f32)>,
}

impl NodeBounds {
    /// `(min, max)` height of node `(tx, ty)` of level `lod`, `(NaN, NaN)` if
    /// the node holds only holes, or `None` if the node is not in the table.
    pub fn get(&self, lod: u8, tx: u32, ty: u32) -> Option<(f32, f32)> {
        self.nodes
            .get(self.metadata.node_index(lod, tx, ty)?)
            .copied()
    }

    /// Every node's `(min, max)` in tile blob order.
    pub fn as_slice(&self) -> &[(f32, f32)] {
        &self.nodes
    }
}

/// Parse and validate a bounds blob against the table's metadata.
pub fn decode_bounds(bytes: &[u8], metadata: &Metadata) -> Result<NodeBounds> {
    crate::metadata::validate(metadata)?;
    let expected = metadata.bounds_blob_len();
    if bytes.len() != expected {
        return Err(Error::BadMetadata(format!(
            "bounds blob is {} bytes, expected {expected}",
            bytes.len()
        )));
    }

    let mut nodes = Vec::with_capacity(metadata.all_tile_count());
    for (i, chunk) in bytes.as_chunks::<BOUNDS_NODE_SIZE>().0.iter().enumerate() {
        let min = f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
        let max = f32::from_le_bytes([chunk[4], chunk[5], chunk[6], chunk[7]]);
        let hole = min.is_nan() && max.is_nan();
        if !hole && !(min.is_finite() && max.is_finite() && min <= max) {
            return Err(Error::BadMetadata(format!(
                "node {i} has invalid bounds ({min}, {max})"
            )));
        }
        nodes.push((min, max));
    }

    Ok(NodeBounds {
        metadata: *metadata,
        nodes,
    })
}

const EMPTY: (f32, f32) = (f32::NAN, f32::NAN);

/// NaN-aware union (`f32::min` / `max` ignore a NaN operand).
fn union(a: (f32, f32), b: (f32, f32)) -> (f32, f32) {
    (a.0.min(b.0), a.1.max(b.1))
}

/// Widen a non-hole height range by QTQ `accuracy` (plus f32 rounding), so it
/// covers the decoded samples. An all-hole range (`min` is NaN) is returned
/// unchanged; the result is clamped to the finite range.
pub(crate) fn widen_bounds(min: f32, max: f32, accuracy: f32) -> (f32, f32) {
    if min.is_nan() {
        return (min, max);
    }

    let margin = |v: f32| accuracy + 8.0 * f32::EPSILON * v.abs().max(1.0);
    // Clamp to the finite range: decoded heights are finite, and the reader
    // rejects non-finite bounds.
    (
        (min - margin(min)).max(-f32::MAX),
        (max + margin(max)).min(f32::MAX),
    )
}

/// Raw (unwidened) height statistics of one tile, computed from its samples
/// independently of the table so it can run on any thread.
#[derive(Debug, Clone, Copy)]
pub(crate) struct TileStats {
    own: (f32, f32),
    quads: [(f32, f32); 4],
}

impl TileStats {
    /// Min/max of the stored samples in the inclusive square
    /// `[x0, x0 + side] x [y0, y0 + side]`.
    fn region(data: &[f32], stored: usize, x0: usize, y0: usize, side: usize) -> (f32, f32) {
        let mut acc = EMPTY;
        for row in data[y0 * stored..].chunks_exact(stored).take(side + 1) {
            for &v in &row[x0..=x0 + side] {
                acc = union(acc, (v, v));
            }
        }
        acc
    }

    /// Statistics of a tile's samples (`stored^2`, row-major) with `border`
    /// total halo pixels per axis.
    pub(crate) fn compute(data: &[f32], stored: usize, border: u8) -> Self {
        let logical = stored - usize::from(border);
        let left = usize::from(border / 2);
        let half = logical / 2;

        let own = Self::region(data, stored, left, left, logical);
        let mut quads = [EMPTY; 4];
        for (q, slot) in quads.iter_mut().enumerate() {
            let (qx, qy) = (q & 1, q >> 1);
            *slot = Self::region(data, stored, left + qx * half, left + qy * half, half);
        }
        Self { own, quads }
    }
}

/// Collects per-tile statistics while a table is written and folds them
/// into the bounds blob once every tile is in.
#[derive(Debug)]
pub(crate) struct BoundsBuilder {
    metadata: Metadata,
    /// QTQ accuracy to widen by, or `None` for exact (raw) tiles.
    accuracy: Option<f32>,
    /// Per node: its own mesh samples.
    own: Vec<(f32, f32)>,
    /// Per node: its samples over each child's area, by quadrant
    /// `qx | qy << 1`.
    quads: Vec<[(f32, f32); 4]>,
}

impl BoundsBuilder {
    pub(crate) fn new(metadata: Metadata, accuracy: Option<f32>) -> Self {
        let n = metadata.all_tile_count();
        Self {
            metadata,
            accuracy,
            own: vec![EMPTY; n],
            quads: vec![[EMPTY; 4]; n],
        }
    }

    fn widen(&self, (min, max): (f32, f32)) -> (f32, f32) {
        match self.accuracy {
            Some(acc) => widen_bounds(min, max, acc),
            None => (min, max),
        }
    }

    /// Record a tile's precomputed statistics.
    pub(crate) fn record(&mut self, lod: u8, tx: u32, ty: u32, stats: &TileStats) {
        let Some(node) = self.metadata.node_index(lod, tx, ty) else {
            return;
        };
        self.own[node] = self.widen(stats.own);
        for q in 0..4 {
            self.quads[node][q] = self.widen(stats.quads[q]);
        }
    }

    /// Record a null tile: its node bound is `(NaN, NaN)` (no samples; empty
    /// `own` and quadrant statistics).
    pub(crate) fn record_null(&mut self, lod: u8, tx: u32, ty: u32) {
        let Some(node) = self.metadata.node_index(lod, tx, ty) else {
            return;
        };
        self.own[node] = EMPTY;
        self.quads[node] = [EMPTY; 4];
    }

    /// Fold the recorded statistics bottom-up and serialize the blob.
    pub(crate) fn finish(&self) -> Vec<u8> {
        let m = self.metadata;
        let mut bounds = self.own.clone();
        for level in m.levels() {
            for ty in 0..level.count_y {
                for tx in 0..level.count_x {
                    let node = m.node_index(level.lod, tx, ty).expect("node in range");
                    let mut b = bounds[node];
                    for (cx, cy) in m.children(level.lod, tx, ty) {
                        let child = m.node_index(level.lod - 1, cx, cy).expect("child in range");
                        b = union(b, bounds[child]);
                    }
                    if let Some((px, py)) = m.parent(level.lod, tx, ty) {
                        let parent = m
                            .node_index(level.lod + 1, px, py)
                            .expect("parent in range");
                        let q = ((tx & 1) | (ty & 1) << 1) as usize;
                        b = union(b, self.quads[parent][q]);
                    }
                    bounds[node] = b;
                }
            }
        }

        let mut out = Vec::with_capacity(bounds.len() * BOUNDS_NODE_SIZE);
        for (min, max) in bounds {
            out.extend_from_slice(&min.to_le_bytes());
            out.extend_from_slice(&max.to_le_bytes());
        }
        out
    }
}
