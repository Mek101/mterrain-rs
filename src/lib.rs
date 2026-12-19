//! Encoder/decoder for the Godot MTerrain `MResource` binary payload format.
//!
//! This crate operates directly on the byte payloads that Godot stores as
//! `compressed_data[name]` inside an `MResource`. It does not parse the
//! surrounding Godot `.res` text wrapper.
//!
//! See `plans/mterrain-rs-codec-plan.md` for the full format specification.

mod compress;
mod decode;
mod encode;
mod flatten;
mod format;
mod half;
mod header;
mod image;
mod metadata;
mod qtq;
mod tiles;

pub use decode::{DecodedImage, decode};
pub use encode::{EncodeOptions, encode, encode_heightmap};
pub use format::{Compress, FileCompress, Format};
pub use metadata::{Metadata, read_metadata, write_metadata};
pub use tiles::{
    DecodedMap, DecodedTile, TileOptions, TileReader, decode_map, decode_tile, decode_tiles,
    encode_map, encode_tiles, read_tape, write_tape,
};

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
    #[error("invalid tile metadata: {0}")]
    BadMetadata(String),
    #[error("blob-tape error: {0}")]
    Tape(String),
    #[error("compression error: {0}")]
    Compression(String),
    #[error("image codec error: {0}")]
    Image(String),
    #[error("unsupported operation: {0}")]
    Unsupported(String),
}

pub type Result<T> = std::result::Result<T, Error>;
