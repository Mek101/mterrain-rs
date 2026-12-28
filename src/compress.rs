//! File-compression layer: ZSTD, plus a passthrough for uncompressed data.

use std::io::Read;

use zstd::bulk::{self, Compressor};

use crate::format::{FileCompress, ZSTD_LEVEL_MAX, ZSTD_LEVEL_MIN};
use crate::{Error, Result};

/// Validate a Zstd compression level, accepting only `1..=22`.
pub(crate) fn validate_zstd_level(level: i32) -> Result<()> {
    if !(ZSTD_LEVEL_MIN..=ZSTD_LEVEL_MAX).contains(&level) {
        return Err(Error::InvalidArgument(format!(
            "zstd compression level {level} must be in {ZSTD_LEVEL_MIN}..={ZSTD_LEVEL_MAX}"
        )));
    }
    Ok(())
}

/// Build a reusable Zstd compression context for `level`. Reusing one across
/// many small inputs avoids re-allocating and re-initializing it per call.
pub(crate) fn new_zstd_compressor(level: i32) -> Result<Compressor<'static>> {
    validate_zstd_level(level)?;
    Ok(Compressor::new(level)?)
}

/// Compress `data` with the given file-compression algorithm (one-shot).
pub(crate) fn compress(data: &[u8], method: FileCompress) -> Result<Vec<u8>> {
    match method {
        FileCompress::None => Ok(data.to_vec()),
        FileCompress::Zstd(level) => {
            validate_zstd_level(level)?;
            Ok(bulk::compress(data, level)?)
        }
    }
}

/// Decompress one frame while allocating at most `max_size + 1` output bytes.
/// Returns an error if the decoded output exceeds `max_size`.
pub(crate) fn decompress_limited(
    data: &[u8],
    method: FileCompress,
    max_size: usize,
) -> Result<Vec<u8>> {
    match method {
        FileCompress::None => {
            if data.len() > max_size {
                return Err(Error::Compression("uncompressed body exceeds limit".into()));
            }
            Ok(data.to_vec())
        }
        FileCompress::Zstd(_) => {
            let frame_size = zstd::zstd_safe::find_frame_compressed_size(data)
                .map_err(|e| Error::Compression(e.to_string()))?;
            if frame_size != data.len() {
                return Err(Error::Compression("trailing bytes after Zstd frame".into()));
            }

            let decoder = zstd::stream::read::Decoder::new(data)?.single_frame();
            let limit = (max_size as u64).saturating_add(1);
            let mut limited = decoder.take(limit);
            let mut out = Vec::with_capacity(max_size.min(64 * 1024));
            limited.read_to_end(&mut out)?;
            if out.len() > max_size {
                return Err(Error::Compression(format!(
                    "Zstd output exceeds declared size {max_size}"
                )));
            }

            Ok(out)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn zstd_roundtrip() {
        let data = b"hello world hello world hello world";
        let c = compress(data, FileCompress::Zstd(3)).unwrap();
        let d = decompress_limited(&c, FileCompress::Zstd(3), data.len()).unwrap();
        assert_eq!(d, data);
    }

    #[test]
    fn zstd_level_out_of_range_is_rejected() {
        let data = b"hello world hello world hello world";
        for level in [0, 23, -1, 100] {
            assert!(compress(data, FileCompress::Zstd(level)).is_err());
        }
    }

    #[test]
    fn zstd_trailing_garbage_is_rejected() {
        let data = b"hello world hello world hello world";
        let mut compressed = compress(data, FileCompress::Zstd(3)).unwrap();
        compressed.extend_from_slice(&[0xAA, 0xBB]);
        assert!(decompress_limited(&compressed, FileCompress::Zstd(3), data.len()).is_err());
    }
}
