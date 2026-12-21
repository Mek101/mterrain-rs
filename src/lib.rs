//! Encoder/decoder for the Godot MTerrain `MResource` binary payload format.
//!
//! This crate operates directly on the byte payloads that Godot stores as
//! `compressed_data[name]` inside an `MResource`. It does not parse the
//! surrounding Godot `.res` text wrapper.
//!
//! It also provides a tiled heightmap container with LOD levels
//! (`TileWriter` / `TileReader`); see the README for the layout.

mod compress;
mod decode;
mod encode;
mod flatten;
mod format;
mod half;
mod header;
mod image;
mod lod;
mod metadata;
mod qtq;
mod tiles;

pub use decode::{DecodedImage, decode};
pub use encode::{EncodeOptions, encode, encode_heightmap};
pub use format::{Compress, FileCompress, Format, MAX_LOD, MAX_TILE_SIZE, MIN_TILE_SIZE};
pub use lod::{
    extract_tile, pad, resample, resample_tile, resample_tile_from, resample_tile_window,
    tile_source_bounds,
};
pub use metadata::{LevelInfo, Metadata, read_metadata, write_metadata};
pub use tiles::{DecodedTile, TileOptions, TileReader, TileWriter, decode_tile};

use thiserror::Error;

/// Errors produced while encoding or decoding an MResource payload.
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
    #[error("blob-table error: {0}")]
    Table(String),
    #[error("compression error: {0}")]
    Compression(String),
    #[error("image codec error: {0}")]
    Image(String),
    #[error("unsupported operation: {0}")]
    Unsupported(String),
}

pub type Result<T> = std::result::Result<T, Error>;
