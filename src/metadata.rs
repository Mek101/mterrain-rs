//! Tiled-storage metadata blob (blob 0 of a blob-tape).

use crate::format::{
    MAX_TILE_SIZE, METADATA_MAGIC, METADATA_SIZE, METADATA_VERSION, MIN_TILE_SIZE,
    TILE_LAYOUT_ROW_MAJOR,
};
use crate::header::{read_f32, read_u32, write_f32, write_u32};
use crate::{Error, Result};

/// Shared metadata stored in blob 0 of a tiled blob-tape.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Metadata {
    pub count_x: u32,
    pub count_y: u32,
    /// Stored tile side length in pixels (power of two), including the halo border.
    pub stored_side: u32,
    /// Total tile halo border in pixels across each axis. The unique logical core
    /// of each tile is `stored_side - border` pixels.
    pub border: u8,
    /// Total map width in pixels, without tile borders.
    pub grid_width: u32,
    /// Total map height in pixels, without tile borders.
    pub grid_height: u32,
    /// World units per pixel vertically.
    pub vertical_scale: f32,
    /// World units per pixel horizontally.
    pub horizontal_scale: f32,
    /// Sea-level height in world units.
    pub height_offset: f32,
}

impl Metadata {
    /// Total number of tiles (and therefore of tile blobs after blob 0).
    pub fn tile_count(self) -> usize {
        (self.count_x as usize) * (self.count_y as usize)
    }

    /// Logical tile size: the unique (non-halo) core of each tile.
    pub fn logical_side(self) -> u32 {
        self.stored_side.saturating_sub(self.border as u32)
    }

    /// Blob index (0-based) of tile `(tx, ty)` in the row-major tape layout.
    pub fn blob_index(self, tx: u32, ty: u32) -> Option<usize> {
        if tx >= self.count_x || ty >= self.count_y {
            return None;
        }
        let index = 1u64 + (ty as u64) * (self.count_x as u64) + (tx as u64);
        usize::try_from(index).ok()
    }
}

/// Serialize `metadata` into the fixed 48-byte blob-0 payload.
pub fn write_metadata(metadata: &Metadata) -> Result<Vec<u8>> {
    validate(metadata)?;
    let mut out = vec![0u8; METADATA_SIZE];
    write_u32(&mut out, 0, METADATA_MAGIC);
    out[4] = METADATA_VERSION;
    out[5] = 0; // flags reserved
    write_u32(&mut out, 6, metadata.count_x);
    write_u32(&mut out, 10, metadata.count_y);
    write_u32(&mut out, 14, metadata.stored_side);
    write_u32(&mut out, 18, metadata.grid_width);
    write_u32(&mut out, 22, metadata.grid_height);
    write_f32(&mut out, 26, metadata.vertical_scale);
    out[30] = TILE_LAYOUT_ROW_MAJOR;
    out[31] = metadata.border;
    write_f32(&mut out, 32, metadata.horizontal_scale);
    write_f32(&mut out, 36, metadata.height_offset);
    // Bytes 40..48 are reserved and left zero.
    Ok(out)
}

/// Parse and validate a blob-0 metadata payload.
pub fn read_metadata(data: &[u8]) -> Result<Metadata> {
    if data.len() < METADATA_SIZE {
        return Err(Error::TooShort {
            needed: METADATA_SIZE,
            got: data.len(),
        });
    }
    if data.len() != METADATA_SIZE {
        return Err(Error::BadMetadata(format!(
            "metadata must be exactly {METADATA_SIZE} bytes, got {}",
            data.len()
        )));
    }
    if read_u32(data, 0) != METADATA_MAGIC {
        return Err(Error::BadMetadata("bad metadata magic".into()));
    }
    if data[4] != METADATA_VERSION {
        return Err(Error::BadMetadata(format!(
            "unsupported metadata version {}",
            data[4]
        )));
    }
    if data[5] != 0 {
        return Err(Error::BadMetadata(
            "reserved metadata flags must be 0".into(),
        ));
    }
    if data[30] != TILE_LAYOUT_ROW_MAJOR {
        return Err(Error::BadMetadata("unsupported tile layout".into()));
    }
    if data[40..METADATA_SIZE].iter().any(|&b| b != 0) {
        return Err(Error::BadMetadata(
            "reserved metadata bytes must be 0".into(),
        ));
    }

    let metadata = Metadata {
        count_x: read_u32(data, 6),
        count_y: read_u32(data, 10),
        stored_side: read_u32(data, 14),
        border: data[31],
        grid_width: read_u32(data, 18),
        grid_height: read_u32(data, 22),
        vertical_scale: read_f32(data, 26),
        horizontal_scale: read_f32(data, 32),
        height_offset: read_f32(data, 36),
    };
    validate(&metadata)?;
    Ok(metadata)
}

pub(crate) fn validate(metadata: &Metadata) -> Result<()> {
    if metadata.count_x == 0 || metadata.count_y == 0 {
        return Err(Error::BadMetadata("tile counts must be >= 1".into()));
    }
    let count = (metadata.count_x as u64)
        .checked_mul(metadata.count_y as u64)
        .ok_or_else(|| Error::BadMetadata("tile count overflow".into()))?;
    if count >= u32::MAX as u64 {
        return Err(Error::BadMetadata("too many tiles for a tape".into()));
    }
    usize::try_from(count).map_err(|_| Error::BadMetadata("tile count overflow".into()))?;
    if metadata.stored_side < MIN_TILE_SIZE
        || metadata.stored_side > MAX_TILE_SIZE
        || !metadata.stored_side.is_power_of_two()
    {
        return Err(Error::BadMetadata(format!(
            "stored tile size must be a power of two in {MIN_TILE_SIZE}..={MAX_TILE_SIZE}"
        )));
    }
    if metadata.border as u32 >= metadata.stored_side {
        return Err(Error::BadMetadata(format!(
            "border {} must leave at least one logical pixel (border < stored width {})",
            metadata.border, metadata.stored_side
        )));
    }
    if metadata.grid_width == 0 || metadata.grid_height == 0 {
        return Err(Error::BadMetadata("grid dimensions must be >= 1".into()));
    }
    if !(metadata.vertical_scale.is_finite() && metadata.vertical_scale > 0.0) {
        return Err(Error::BadMetadata(
            "vertical_scale must be finite and > 0".into(),
        ));
    }
    if !(metadata.horizontal_scale.is_finite() && metadata.horizontal_scale > 0.0) {
        return Err(Error::BadMetadata(
            "horizontal_scale must be finite and > 0".into(),
        ));
    }
    if !metadata.height_offset.is_finite() {
        return Err(Error::BadMetadata("height_offset must be finite".into()));
    }
    let expected_x = metadata.grid_width.div_ceil(metadata.logical_side());
    let expected_y = metadata.grid_height.div_ceil(metadata.logical_side());
    if metadata.count_x != expected_x || metadata.count_y != expected_y {
        return Err(Error::BadMetadata(format!(
            "tile counts ({}, {}) do not match ceil(grid/logical) = ({}, {})",
            metadata.count_x, metadata.count_y, expected_x, expected_y
        )));
    }
    Ok(())
}
