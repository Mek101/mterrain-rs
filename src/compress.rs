//! File-compression layer: ZSTD, plus a passthrough for uncompressed data.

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
}
