//! The prediction a child tile leaves are corrections relative to the decoded
//! parent tile, bilinearly upsampled onto the child's samples.
//! Encoder and decoder must compute it identically.

/// Predict all `stored * stored` samples of tile `(tile_x, tile_y)` of some
/// level from `parent`, the samples of tile `(tile_x / 2, tile_y / 2)` one
/// level up.
///
/// Child vertex `u` of the parent's local grid, in half-steps, is
/// `(tile_x % 2) * logical + x + border / 2`: even values sit on a parent
/// vertex, odd ones halfway between two. A sample is NaN if a parent vertex it
/// needs is a hole.
pub(crate) fn predict(
    parent: &[f32],
    stored: usize,
    border: u8,
    tile_x: u32,
    tile_y: u32,
) -> Vec<f32> {
    let logical = stored - usize::from(border);
    let halo = usize::from(border / 2);
    let origin_x = (tile_x & 1) as usize * logical + halo;
    let origin_y = (tile_y & 1) as usize * logical + halo;

    let at = |i: usize, j: usize| {
        if i < stored && j < stored {
            parent[j * stored + i]
        } else {
            f32::NAN
        }
    };

    let mut out = Vec::with_capacity(stored * stored);
    for y in 0..stored {
        let v = origin_y + y;
        let j = v / 2;
        let is_odd_y = v % 2 == 1;

        for x in 0..stored {
            let u = origin_x + x;
            let i = u / 2;
            let is_odd_x = u % 2 == 1;

            out.push(match (is_odd_x, is_odd_y) {
                (false, false) => at(i, j),
                (true, false) => (at(i, j) + at(i + 1, j)) * 0.5,
                (false, true) => (at(i, j) + at(i, j + 1)) * 0.5,
                (true, true) => (at(i, j) + at(i + 1, j) + at(i, j + 1) + at(i + 1, j + 1)) * 0.25,
            });
        }
    }

    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::lod::TileGeometry;

    /// On a plane the tent filter and the bilinear upsampling are both exact,
    /// which pins down the child-to-parent mapping.
    #[test]
    fn predicts_a_plane_exactly() {
        let (w, h) = (257u32, 257u32);
        let data: Vec<u8> = (0..h)
            .flat_map(|y| (0..w).map(move |x| (3 * x + 7 * y) as f32))
            .flat_map(f32::to_le_bytes)
            .collect();
        for border in [2u8, 4, 6, 8] {
            let geom = TileGeometry::new(32, border);
            let tile = |tx, ty, lod| -> Vec<f32> {
                geom.resample_tile(&data, w, h, tx, ty, lod)
                    .unwrap()
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .map(|c| f32::from_le_bytes(*c))
                    .collect()
            };
            // Interior tiles of every quadrant, away from the clipped edges.
            for (tx, ty) in [(2, 2), (3, 2), (2, 3), (3, 3)] {
                let child = tile(tx, ty, 0);
                let prediction = predict(&tile(tx / 2, ty / 2, 1), 32, border, tx, ty);
                assert_eq!(child, prediction, "border {border}, tile ({tx}, {ty})");
            }
        }
    }
}
