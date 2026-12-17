//! File-compression layer: FastLZ (ported from Godot's reference
//! implementation), DEFLATE (zlib wrapper), ZSTD, and GZIP.

use std::io::{Read, Write};

use flate2::Compression;
use flate2::read::{GzDecoder, ZlibDecoder};
use flate2::write::{GzEncoder, ZlibEncoder};

use crate::format::FileCompress;
use crate::{Error, Result};

/// Compress `data` with the given file-compression algorithm.
pub fn compress(data: &[u8], method: FileCompress) -> Result<Vec<u8>> {
    match method {
        FileCompress::None => Ok(data.to_vec()),
        FileCompress::FastLz => Ok(fastlz_compress(data)),
        FileCompress::Deflate => {
            let mut enc = ZlibEncoder::new(Vec::new(), Compression::default());
            enc.write_all(data)
                .map_err(|e| Error::Compression(e.to_string()))?;
            enc.finish().map_err(|e| Error::Compression(e.to_string()))
        }
        FileCompress::Zstd => {
            zstd::encode_all(data, 3).map_err(|e| Error::Compression(e.to_string()))
        }
        FileCompress::Gzip => {
            let mut enc = GzEncoder::new(Vec::new(), Compression::default());
            enc.write_all(data)
                .map_err(|e| Error::Compression(e.to_string()))?;
            enc.finish().map_err(|e| Error::Compression(e.to_string()))
        }
    }
}

/// Decompress `data` with the given file-compression algorithm.
/// `expected_size` is the uncompressed size stored in the header.
pub fn decompress(data: &[u8], method: FileCompress, expected_size: usize) -> Result<Vec<u8>> {
    match method {
        FileCompress::None => Ok(data.to_vec()),
        FileCompress::FastLz => fastlz_decompress(data, expected_size),
        FileCompress::Deflate => {
            let mut dec = ZlibDecoder::new(data);
            let mut out = Vec::with_capacity(expected_size);
            dec.read_to_end(&mut out)
                .map_err(|e| Error::Compression(e.to_string()))?;
            Ok(out)
        }
        FileCompress::Zstd => {
            zstd::decode_all(data).map_err(|e| Error::Compression(e.to_string()))
        }
        FileCompress::Gzip => {
            let mut dec = GzDecoder::new(data);
            let mut out = Vec::with_capacity(expected_size);
            dec.read_to_end(&mut out)
                .map_err(|e| Error::Compression(e.to_string()))?;
            Ok(out)
        }
    }
}

// ---------------------------------------------------------------------------
// FastLZ — port of the reference implementation by Ariya Hidayat (level 1),
// as bundled in Godot's `thirdparty/misc/fastlz.c`.
// ---------------------------------------------------------------------------

const MAX_COPY: usize = 32;
const MAX_LEN: usize = 264; // 256 + 8
const MAX_DISTANCE: usize = 8192;

const HASH_LOG: usize = 13;
const HASH_SIZE: usize = 1 << HASH_LOG;
const HASH_MASK: usize = HASH_SIZE - 1;

#[inline]
fn fastlz_hash(v: u16) -> usize {
    ((v as usize).wrapping_mul(2654435769) >> (32 - HASH_LOG)) & HASH_MASK
}

#[inline]
fn read_u16_le(data: &[u8], pos: usize) -> u16 {
    u16::from_le_bytes([data[pos], data[pos + 1]])
}

/// FastLZ level-1 compression.
pub fn fastlz_compress(input: &[u8]) -> Vec<u8> {
    let length = input.len();
    if length == 0 {
        return Vec::new();
    }
    if length < 4 {
        let mut out = Vec::with_capacity(length + 1);
        out.push((length - 1) as u8); // literal run control = len - 1
        out.extend_from_slice(input);
        return out;
    }

    let mut out: Vec<u8> = Vec::with_capacity(length + length / 10 + 16);
    let mut htab = vec![0usize; HASH_SIZE];

    let mut ip = 0usize;
    let ip_bound = length - 2;

    // First control byte placeholder + first literal.
    out.push(0); // control byte for the first literal run
    out.push(input[ip]);
    ip += 1;
    let mut literal_run = 1usize;

    while ip < ip_bound {
        let seq = read_u16_le(input, ip);
        let hash = fastlz_hash(seq);
        let ref_pos = htab[hash];
        htab[hash] = ip;

        let distance = ip.wrapping_sub(ref_pos);
        let valid = distance != 0
            && distance < MAX_DISTANCE
            && input[ref_pos] == input[ip]
            && input[ref_pos + 1] == input[ip + 1]
            && input[ref_pos + 2] == input[ip + 2];

        if !valid {
            out.push(input[ip]);
            ip += 1;
            literal_run += 1;
            if literal_run == MAX_COPY {
                let ctrl_pos = out.len() - literal_run - 1;
                out[ctrl_pos] = (MAX_COPY - 1) as u8;
                out.push(0); // next control byte placeholder
                literal_run = 0;
            }
            continue;
        }

        // Flush pending literals.
        if literal_run > 0 {
            let ctrl_pos = out.len() - literal_run - 1;
            out[ctrl_pos] = (literal_run - 1) as u8;
            literal_run = 0;
        }

        // Extend the match.
        let mut len = 3usize;
        let max_len = (length - ip).min(MAX_LEN);
        while len < max_len && input[ref_pos + len] == input[ip + len] {
            len += 1;
        }

        let dist = distance - 1;
        if len <= 8 {
            // Short match: 2 bytes. len is 3..=8 -> code 1..=6.
            out.push((((len - 2) as u8) << 5) | ((dist >> 8) as u8));
            out.push((dist & 0xFF) as u8);
        } else {
            // Long match: 3 bytes. Order is control, extra length, distance low.
            out.push((7 << 5) | ((dist >> 8) as u8));
            out.push((len - 9) as u8);
            out.push((dist & 0xFF) as u8);
        }

        ip += len;

        // Update hash table for positions inside the match.
        if ip < ip_bound {
            htab[fastlz_hash(read_u16_le(input, ip))] = ip;
        }
        if ip + 1 < ip_bound {
            htab[fastlz_hash(read_u16_le(input, ip + 1))] = ip + 1;
        }

        // Start a new literal run.
        out.push(0);
    }

    // Remaining literals.
    while ip < length {
        out.push(input[ip]);
        ip += 1;
        literal_run += 1;
        if literal_run == MAX_COPY {
            let ctrl_pos = out.len() - literal_run - 1;
            out[ctrl_pos] = (MAX_COPY - 1) as u8;
            out.push(0);
            literal_run = 0;
        }
    }
    if literal_run > 0 {
        let ctrl_pos = out.len() - literal_run - 1;
        out[ctrl_pos] = (literal_run - 1) as u8;
    } else {
        out.pop(); // remove unused trailing control byte
    }

    out
}

/// FastLZ decompression (level 1).
pub fn fastlz_decompress(input: &[u8], expected_size: usize) -> Result<Vec<u8>> {
    let mut out = Vec::with_capacity(expected_size);
    let length = input.len();
    if length == 0 {
        return Ok(out);
    }

    let mut ip = 0usize;
    while ip < length {
        let ctrl = input[ip] as usize;
        ip += 1;

        if ctrl < 32 {
            // Literal run of ctrl+1 bytes.
            let len = ctrl + 1;
            if ip + len > length {
                return Err(Error::Compression("FastLZ literal overrun".into()));
            }
            out.extend_from_slice(&input[ip..ip + len]);
            ip += len;
        } else {
            // Match.
            let code = ctrl >> 5;
            let mut len = code - 1;
            let mut distance = (ctrl & 0x1F) << 8;
            if code == 7 {
                // Long match: extra length byte comes before the distance low byte.
                if ip >= length {
                    return Err(Error::Compression("FastLZ long-match overrun".into()));
                }
                len += input[ip] as usize;
                ip += 1;
            }
            if ip >= length {
                return Err(Error::Compression("FastLZ distance overrun".into()));
            }
            distance += input[ip] as usize;
            ip += 1;
            distance += 1;

            let ref_pos = out
                .len()
                .checked_sub(distance)
                .ok_or_else(|| Error::Compression("FastLZ distance before output start".into()))?;
            len += 3;

            if ref_pos + len > out.len() {
                for i in 0..len {
                    let b = out[ref_pos + i];
                    out.push(b);
                }
            } else {
                out.extend_from_within(ref_pos..ref_pos + len);
            }
        }
    }

    if out.len() != expected_size {
        return Err(Error::Compression(format!(
            "FastLZ output size mismatch: expected {expected_size}, got {}",
            out.len()
        )));
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fastlz_roundtrip_empty() {
        let data = b"";
        let c = fastlz_compress(data);
        let d = fastlz_decompress(&c, 0).unwrap();
        assert_eq!(d, data);
    }

    #[test]
    fn fastlz_roundtrip_small() {
        let data = b"abc";
        let c = fastlz_compress(data);
        let d = fastlz_decompress(&c, data.len()).unwrap();
        assert_eq!(d, data);
    }

    #[test]
    fn fastlz_roundtrip_text() {
        let data = b"the quick brown fox jumps over the lazy dog. the quick brown fox jumps over the lazy dog.";
        let c = fastlz_compress(data);
        let d = fastlz_decompress(&c, data.len()).unwrap();
        assert_eq!(d, data);
    }

    #[test]
    fn fastlz_roundtrip_repetitive() {
        let data = vec![0xABu8; 1000];
        let c = fastlz_compress(&data);
        let d = fastlz_decompress(&c, data.len()).unwrap();
        assert_eq!(d, data);
    }

    #[test]
    fn deflate_roundtrip() {
        let data = b"hello world hello world hello world";
        let c = compress(data, FileCompress::Deflate).unwrap();
        let d = decompress(&c, FileCompress::Deflate, data.len()).unwrap();
        assert_eq!(d, data);
    }

    #[test]
    fn zstd_roundtrip() {
        let data = b"hello world hello world hello world";
        let c = compress(data, FileCompress::Zstd).unwrap();
        let d = decompress(&c, FileCompress::Zstd, data.len()).unwrap();
        assert_eq!(d, data);
    }

    #[test]
    fn gzip_roundtrip() {
        let data = b"hello world hello world hello world";
        let c = compress(data, FileCompress::Gzip).unwrap();
        let d = decompress(&c, FileCompress::Gzip, data.len()).unwrap();
        assert_eq!(d, data);
    }
}
