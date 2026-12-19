//! File-compression layer: ZSTD, plus a passthrough for uncompressed data.

use std::io::Read;

use crate::format::FileCompress;
use crate::{Error, Result};

/// Compress `data` with the given file-compression algorithm.
pub fn compress(data: &[u8], method: FileCompress) -> Result<Vec<u8>> {
    match method {
        FileCompress::None => Ok(data.to_vec()),
        FileCompress::Zstd => {
            zstd::encode_all(data, 3).map_err(|e| Error::Compression(e.to_string()))
        }
    }
}

/// Decompress `data` with the given file-compression algorithm.
/// `expected_size` is the uncompressed size stored in the header.
pub fn decompress(data: &[u8], method: FileCompress) -> Result<Vec<u8>> {
    match method {
        FileCompress::None => Ok(data.to_vec()),
        FileCompress::Zstd => zstd::decode_all(data).map_err(|e| Error::Compression(e.to_string())),
    }
}

/// Decompress one frame while allocating at most `max_size + 1` output bytes.
/// Returns an error if the decoded output exceeds `max_size`.
pub fn decompress_limited(data: &[u8], method: FileCompress, max_size: usize) -> Result<Vec<u8>> {
    match method {
        FileCompress::None => {
            if data.len() > max_size {
                return Err(Error::Compression("uncompressed body exceeds limit".into()));
            }
            Ok(data.to_vec())
        }
        FileCompress::Zstd => {
            let frame_size = zstd::zstd_safe::find_frame_compressed_size(data)
                .map_err(|e| Error::Compression(e.to_string()))?;
            if frame_size != data.len() {
                return Err(Error::Compression("trailing bytes after Zstd frame".into()));
            }
            let decoder = zstd::stream::read::Decoder::new(data)
                .map_err(|e| Error::Compression(e.to_string()))?
                .single_frame();
            let limit = (max_size as u64).saturating_add(1);
            let mut limited = decoder.take(limit);
            let mut out = Vec::with_capacity(max_size.min(64 * 1024));
            limited
                .read_to_end(&mut out)
                .map_err(|e| Error::Compression(e.to_string()))?;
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
        let c = compress(data, FileCompress::Zstd).unwrap();
        let d = decompress(&c, FileCompress::Zstd).unwrap();
        assert_eq!(d, data);
    }

    #[test]
    fn zstd_trailing_garbage_is_rejected() {
        let data = b"hello world hello world hello world";
        let mut compressed = compress(data, FileCompress::Zstd).unwrap();
        compressed.extend_from_slice(&[0xAA, 0xBB]);
        assert!(decompress_limited(&compressed, FileCompress::Zstd, data.len()).is_err());
    }
}
