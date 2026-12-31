//! Encoder/decoder for the Godot MTerrain `MResource` binary payload format.
//!
//! This crate operates directly on the byte payloads that Godot stores as
//! `compressed_data[name]` inside an `MResource`. It does not parse the
//! surrounding Godot `.res` text wrapper.
//!
//! It also provides a tiled heightmap container whose LOD levels form a
//! CDLOD-style quadtree with conservative node bounds ([`TileWriter`] /
//! [`TileReader`]); see [`Metadata`] for the geometry and [`TileWriter`] for
//! the layout.
//!
//! Heightmaps are quantized with QTQ: every decoded sample is within the
//! requested `accuracy` of its input (up to f32 rounding), and the output
//! stays decodable by the upstream Godot plugin.

mod bounds;
mod compress;
mod decode;
mod encode;
mod flatten;
mod format;
mod half;
mod header;
mod heightmap;
mod image;
mod lod;
mod metadata;
mod parent;
mod qtq;
mod rivers;
mod tiles;

pub use blob_table::ReadAt;
pub use bounds::{NodeBounds, decode_bounds};
pub use decode::{DEFAULT_MAX_OUTPUT_BYTES, DecodeOptions, DecodedImage, decode};
pub use encode::{EncodeOptions, encode, encode_heightmap, encode_heightmap_f32};
pub use format::{
    Compress, DEFAULT_ZSTD_LEVEL, FileCompress, Format, MAX_LOD, MAX_TILE_SIZE, MIN_TILE_SIZE,
    ZSTD_LEVEL_MAX, ZSTD_LEVEL_MIN,
};
pub use lod::{GridWindow, TileGeometry, downsample, extract_tile};
pub use metadata::{LevelInfo, Metadata, read_metadata, write_metadata};
pub use rivers::{River, RiverPoint, Rivers, decode_rivers, encode_rivers};
pub use tiles::{
    DecodedTile, EncodedTile, ParentTile, TileEncoder, TileEncoding, TileInspect, TileOptions,
    TileReader, TileWriter, decode_tile, decode_tile_with_parent,
};

use thiserror::Error;

/// Errors produced while encoding or decoding an MResource payload or a
/// tiled table.
#[derive(Debug, Error)]
pub enum Error {
    #[error("payload too short: need at least {needed} bytes, got {got}")]
    TooShort { needed: usize, got: usize },
    #[error("bad magic number: expected 77, got {0}")]
    BadMagic(u8),
    #[error("unsupported MResource version: {0}")]
    BadVersion(u8),
    #[error("unsupported image format value: {0}")]
    BadFormat(u8),
    #[error("invalid width: {0}")]
    BadWidth(u32),
    #[error("invalid dimensions: {width}x{height}")]
    BadDimensions { width: u32, height: u32 },
    /// Decoding would exceed [`DecodeOptions::max_output_bytes`].
    #[error("decoded size {needed} bytes exceeds the {limit}-byte limit")]
    OutputTooLarge { needed: usize, limit: usize },
    #[error("invalid data length: expected {expected} bytes, got {got}")]
    BadDataLength { expected: usize, got: usize },
    #[error("invalid flag combination: {0}")]
    BadFlags(String),
    #[error("invalid QTQ data: {0}")]
    BadQtq(String),
    #[error("invalid FLATTEN data: {0}")]
    BadFlatten(String),
    #[error("non-finite height sample: {0}")]
    NonFiniteHeight(String),
    #[error("invalid tile metadata: {0}")]
    BadMetadata(String),
    #[error("invalid river data: {0}")]
    BadRivers(String),
    /// An option or function argument supplied by the caller is invalid.
    #[error("invalid argument: {0}")]
    InvalidArgument(String),
    /// [`TileWriter`] was given a duplicate tile, or `finish` was called before
    /// every tile was written.
    #[error("tile writer misuse: {0}")]
    WriterState(String),
    #[error("blob-table error: {0}")]
    Table(#[from] blob_table::Error),
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),
    #[error("compression error: {0}")]
    Compression(String),
    #[error("image codec error: {0}")]
    Image(String),
    #[error("unsupported operation: {0}")]
    Unsupported(String),
}

pub type Result<T> = std::result::Result<T, Error>;
