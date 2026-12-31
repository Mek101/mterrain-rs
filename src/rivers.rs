//! Rivers stored in the trailing record of a tiled table.
//!
//! A river is a centerline polyline whose points each carry `width` and
//! `depth` in world units; coordinates are level-0 terrain sample coordinates.
//! The engine derives the water surface as `terrain_height(x, y) - depth`, so
//! no water level is stored (see `docs/rivers.md`).
//!
//! The record is a 10-byte clear header (flags, uncompressed body size, river
//! count) plus an optionally Zstd-compressed body holding that many rivers. An
//! empty `Rivers` set is stored as a zero-length record: no header, no body.

use crate::compress;
use crate::format::{
    FLAG_COMPRESSION_ZSTD, FileCompress, KNOWN_RIVER_FLAGS, RIVER_MIN_POINTS, RIVER_POINT_SIZE,
    RIVERS_HEADER_SIZE,
};
use crate::{Error, Result};

/// One centerline vertex. `width` and `depth` vary along the river, so they
/// belong to every point.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RiverPoint {
    /// x in level-0 terrain sample coordinates (finite).
    pub x: f32,
    /// y in level-0 terrain sample coordinates (finite).
    pub y: f32,
    /// Channel width in world units (finite, > 0).
    pub width: f32,
    /// Channel depth below the terrain surface in world units (finite, >= 0).
    pub depth: f32,
}

/// One river feature: an ordered centerline of at least two points.
#[derive(Debug, Clone, PartialEq)]
pub struct River {
    pub points: Vec<RiverPoint>,
}

/// All rivers of a tiled map, stored together in the trailing record.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Rivers {
    pub rivers: Vec<River>,
}

impl Rivers {
    /// Check every river has at least [`RIVER_MIN_POINTS`] points and every
    /// point is finite with `width > 0` and `depth >= 0`.
    ///
    /// Coordinates are only checked for finiteness here: whether they lie
    /// inside the map depends on the grid, which the record does not know (see
    /// [`crate::TileWriter::add_rivers`]).
    pub fn validate(&self) -> Result<()> {
        for (r, river) in self.rivers.iter().enumerate() {
            let count = river.points.len();
            if count < RIVER_MIN_POINTS {
                return Err(Error::BadRivers(format!(
                    "river {r} has {count} points, minimum is {RIVER_MIN_POINTS}"
                )));
            }
            for (i, p) in river.points.iter().enumerate() {
                if !(p.x.is_finite()
                    && p.y.is_finite()
                    && p.width.is_finite()
                    && p.depth.is_finite())
                {
                    return Err(Error::BadRivers(format!(
                        "river {r} point {i} ({}, {}) with width {}, depth {} is not finite",
                        p.x, p.y, p.width, p.depth
                    )));
                }
                if p.width <= 0.0 {
                    return Err(Error::BadRivers(format!(
                        "river {r} point {i} width {} must be > 0",
                        p.width
                    )));
                }
                if p.depth < 0.0 {
                    return Err(Error::BadRivers(format!(
                        "river {r} point {i} depth {} must be >= 0",
                        p.depth
                    )));
                }
            }
        }
        Ok(())
    }
}

/// Encode a `Rivers` set into a rivers record (header + optionally compressed
/// body), or into an empty `Vec` when the set holds no rivers.
pub fn encode_rivers(rivers: &Rivers, file_compress: FileCompress) -> Result<Vec<u8>> {
    rivers.validate()?;
    if rivers.rivers.is_empty() {
        return Ok(Vec::new());
    }
    let river_count = u32::try_from(rivers.rivers.len())
        .map_err(|_| Error::BadRivers("more than u32::MAX rivers".into()))?;

    let mut body = Vec::new();
    for river in &rivers.rivers {
        let point_count = u32::try_from(river.points.len())
            .map_err(|_| Error::BadRivers("a river has more than u32::MAX points".into()))?;
        body.extend_from_slice(&point_count.to_le_bytes());
        for p in &river.points {
            for value in [p.x, p.y, p.width, p.depth] {
                body.extend_from_slice(&value.to_le_bytes());
            }
        }
    }

    let body_size = u32::try_from(body.len())
        .map_err(|_| Error::BadRivers("rivers body larger than u32".into()))?;

    let (flags, body) = if file_compress.zstd_level().is_some() {
        (
            FLAG_COMPRESSION_ZSTD,
            compress::compress(&body, file_compress)?,
        )
    } else {
        (0, body)
    };

    let mut out = Vec::with_capacity(RIVERS_HEADER_SIZE + body.len());
    out.extend_from_slice(&flags.to_le_bytes());
    out.extend_from_slice(&body_size.to_le_bytes());
    out.extend_from_slice(&river_count.to_le_bytes());
    out.extend_from_slice(&body);
    Ok(out)
}

/// Decode and validate a rivers record.
///
/// A zero-length record is an empty `Rivers` set; a non-empty record carries
/// its river count in the header and must declare at least one river.
pub fn decode_rivers(blob: &[u8]) -> Result<Rivers> {
    if blob.is_empty() {
        return Ok(Rivers::default());
    }
    if blob.len() < RIVERS_HEADER_SIZE {
        return Err(Error::TooShort {
            needed: RIVERS_HEADER_SIZE,
            got: blob.len(),
        });
    }

    let flags = u16::from_le_bytes([blob[0], blob[1]]);
    let unknown = flags & !KNOWN_RIVER_FLAGS;
    if unknown != 0 {
        return Err(Error::BadFlags(format!(
            "unknown rivers flags {unknown:#06x}"
        )));
    }

    let body_size = u32::from_le_bytes([blob[2], blob[3], blob[4], blob[5]]) as usize;
    let river_count = u32::from_le_bytes([blob[6], blob[7], blob[8], blob[9]]);
    if river_count == 0 {
        return Err(Error::BadRivers(
            "a rivers record with a header must declare at least 1 river".into(),
        ));
    }

    let body = compress::decompress_limited(
        &blob[RIVERS_HEADER_SIZE..],
        FileCompress::from_flags(flags),
        body_size,
    )?;

    if body.len() != body_size {
        return Err(Error::BadDataLength {
            expected: body_size,
            got: body.len(),
        });
    }

    let mut rivers = Vec::new();
    let mut offset = 0;
    for r in 0..river_count {
        let rest = &body[offset..];
        if rest.len() < 4 {
            return Err(Error::BadRivers(format!(
                "river {r} is truncated: no point count"
            )));
        }

        let point_count = u32::from_le_bytes([rest[0], rest[1], rest[2], rest[3]]);
        if point_count < RIVER_MIN_POINTS as u32 {
            return Err(Error::BadRivers(format!(
                "river {r} has {point_count} points, minimum is {RIVER_MIN_POINTS}"
            )));
        }

        let end = (point_count as usize)
            .checked_mul(RIVER_POINT_SIZE)
            .and_then(|n| n.checked_add(4))
            .ok_or_else(|| Error::BadRivers(format!("river {r} point count overflows")))?;

        let points_bytes = rest.get(4..end).ok_or_else(|| {
            Error::BadRivers(format!(
                "river {r} declares {point_count} points ({} bytes) but only {} remain",
                end - 4,
                rest.len() - 4
            ))
        })?;

        let mut points = Vec::with_capacity(point_count as usize);
        let (chunks, _) = points_bytes.as_chunks::<RIVER_POINT_SIZE>();
        for chunk in chunks {
            let at =
                |i: usize| f32::from_le_bytes([chunk[i], chunk[i + 1], chunk[i + 2], chunk[i + 3]]);
            points.push(RiverPoint {
                x: at(0),
                y: at(4),
                width: at(8),
                depth: at(12),
            });
        }
        rivers.push(River { points });
        offset += end;
    }

    if offset != body.len() {
        return Err(Error::BadRivers(format!(
            "{} trailing bytes after the last river",
            body.len() - offset
        )));
    }

    let rivers = Rivers { rivers };
    rivers.validate()?;
    Ok(rivers)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample() -> Rivers {
        Rivers {
            rivers: vec![
                River {
                    points: vec![
                        RiverPoint {
                            x: 1.5,
                            y: 2.25,
                            width: 3.0,
                            depth: 0.5,
                        },
                        RiverPoint {
                            x: 4.0,
                            y: 5.5,
                            width: 6.25,
                            depth: 1.75,
                        },
                        RiverPoint {
                            x: 7.0,
                            y: 8.0,
                            width: 2.0,
                            depth: 0.0,
                        },
                    ],
                },
                River {
                    points: vec![
                        RiverPoint {
                            x: 0.0,
                            y: 0.0,
                            width: 1.0,
                            depth: 2.0,
                        },
                        RiverPoint {
                            x: 10.0,
                            y: 10.0,
                            width: 1.0,
                            depth: 2.0,
                        },
                    ],
                },
            ],
        }
    }

    /// A record with `body` as its uncompressed body, `flags` and
    /// `river_count`.
    fn record(body: &[u8], flags: u16, river_count: u32) -> Vec<u8> {
        let mut out = flags.to_le_bytes().to_vec();
        out.extend_from_slice(&(body.len() as u32).to_le_bytes());
        out.extend_from_slice(&river_count.to_le_bytes());
        out.extend_from_slice(body);
        out
    }

    fn point_bytes(p: RiverPoint) -> Vec<u8> {
        [p.x, p.y, p.width, p.depth]
            .into_iter()
            .flat_map(f32::to_le_bytes)
            .collect()
    }

    #[test]
    fn roundtrip_with_varying_width_and_depth() {
        for compress in [FileCompress::None, FileCompress::Zstd(3)] {
            let blob = encode_rivers(&sample(), compress).unwrap();
            let decoded = decode_rivers(&blob).unwrap();
            assert_eq!(decoded, sample(), "{compress:?}");
            assert_eq!(decoded.rivers[0].points[0].width, 3.0);
            assert_eq!(decoded.rivers[0].points[1].depth, 1.75);
        }
    }

    #[test]
    fn header_carries_flags_body_size_and_river_count() {
        let expected = sample()
            .rivers
            .iter()
            .map(|r| 4 + r.points.len() * 16)
            .sum::<usize>();

        let blob = encode_rivers(&sample(), FileCompress::None).unwrap();
        assert_eq!(u16::from_le_bytes([blob[0], blob[1]]), 0);
        let body_size = u32::from_le_bytes([blob[2], blob[3], blob[4], blob[5]]) as usize;
        assert_eq!(body_size, expected);
        assert_eq!(u32::from_le_bytes([blob[6], blob[7], blob[8], blob[9]]), 2);
        assert_eq!(blob.len(), RIVERS_HEADER_SIZE + body_size);

        let zstd = encode_rivers(&sample(), FileCompress::Zstd(3)).unwrap();
        assert_eq!(
            u16::from_le_bytes([zstd[0], zstd[1]]),
            FLAG_COMPRESSION_ZSTD
        );
        assert_eq!(
            u32::from_le_bytes([zstd[2], zstd[3], zstd[4], zstd[5]]),
            expected as u32
        );
        assert_eq!(u32::from_le_bytes([zstd[6], zstd[7], zstd[8], zstd[9]]), 2);
        assert!(zstd.len() < RIVERS_HEADER_SIZE + expected);
    }

    #[test]
    fn empty_rivers_roundtrip() {
        let blob = encode_rivers(&Rivers::default(), FileCompress::None).unwrap();
        assert!(blob.is_empty());
        assert_eq!(decode_rivers(&blob).unwrap(), Rivers::default());
        assert_eq!(
            encode_rivers(&Rivers::default(), FileCompress::Zstd(3)).unwrap(),
            Vec::<u8>::new()
        );
    }

    #[test]
    fn river_count_in_the_header_must_match_the_body() {
        let blob = encode_rivers(&sample(), FileCompress::None).unwrap();
        let body = &blob[RIVERS_HEADER_SIZE..];

        assert!(decode_rivers(&blob).is_ok());
        // One river fewer in the header: the second one is left over.
        let fewer = record(body, 0, 1);
        assert!(matches!(decode_rivers(&fewer), Err(Error::BadRivers(_))));
        // One river more in the header: the last one is missing.
        let more = record(body, 0, 3);
        assert!(matches!(decode_rivers(&more), Err(Error::BadRivers(_))));
        // A header without any river is not a valid encoding.
        let none = record(body, 0, 0);
        assert!(matches!(decode_rivers(&none), Err(Error::BadRivers(_))));
        let huge = record(body, 0, u32::MAX);
        assert!(matches!(decode_rivers(&huge), Err(Error::BadRivers(_))));
    }

    #[test]
    fn structural_errors_are_rejected() {
        let blob = encode_rivers(&sample(), FileCompress::None).unwrap();
        let body = &blob[RIVERS_HEADER_SIZE..];

        // Short header.
        for len in 1..RIVERS_HEADER_SIZE {
            assert!(matches!(
                decode_rivers(&blob[..len]),
                Err(Error::TooShort { .. })
            ));
        }
        // Unknown flags.
        assert!(matches!(
            decode_rivers(&record(body, 0x0001, 2)),
            Err(Error::BadFlags(_))
        ));
        // Truncated body: body_size still declares the full length.
        assert!(matches!(
            decode_rivers(&blob[..blob.len() - 1]),
            Err(Error::BadDataLength { .. })
        ));
        // Trailing bytes after the last river.
        let mut with_trailer = body.to_vec();
        with_trailer.push(0);
        assert!(matches!(
            decode_rivers(&record(&with_trailer, 0, 2)),
            Err(Error::BadRivers(_))
        ));

        // A river with a single point.
        let mut one = 1u32.to_le_bytes().to_vec();
        one.extend_from_slice(&point_bytes(sample().rivers[0].points[0]));
        assert!(matches!(
            decode_rivers(&record(&one, 0, 1)),
            Err(Error::BadRivers(_))
        ));
        // A river whose points are cut short.
        let mut short = 2u32.to_le_bytes().to_vec();
        short.extend_from_slice(&point_bytes(sample().rivers[0].points[0]));
        assert!(matches!(
            decode_rivers(&record(&short, 0, 1)),
            Err(Error::BadRivers(_))
        ));
        // A point count whose byte length overflows.
        let huge = record(&u32::MAX.to_le_bytes(), 0, 1);
        assert!(matches!(decode_rivers(&huge), Err(Error::BadRivers(_))));
        // No point-count field at all.
        assert!(matches!(
            decode_rivers(&record(&[0u8; 3], 0, 1)),
            Err(Error::BadRivers(_))
        ));
    }

    #[test]
    fn invalid_values_are_rejected() {
        let good = sample().rivers[0].points[0];
        let cases = [
            RiverPoint {
                x: f32::NAN,
                ..good
            },
            RiverPoint {
                y: f32::INFINITY,
                ..good
            },
            RiverPoint {
                width: f32::NAN,
                ..good
            },
            RiverPoint {
                depth: f32::NEG_INFINITY,
                ..good
            },
            RiverPoint { width: 0.0, ..good },
            RiverPoint {
                depth: -0.5,
                ..good
            },
        ];
        for bad in cases {
            let rivers = Rivers {
                rivers: vec![River {
                    points: vec![bad, good],
                }],
            };
            assert!(
                matches!(rivers.validate(), Err(Error::BadRivers(_))),
                "{bad:?}"
            );
            assert!(
                matches!(
                    encode_rivers(&rivers, FileCompress::None),
                    Err(Error::BadRivers(_))
                ),
                "{bad:?}"
            );

            // The decoder validates the same values.
            let mut body = 2u32.to_le_bytes().to_vec();
            body.extend_from_slice(&point_bytes(bad));
            body.extend_from_slice(&point_bytes(good));
            assert!(
                matches!(
                    decode_rivers(&record(&body, 0, 1)),
                    Err(Error::BadRivers(_))
                ),
                "{bad:?}"
            );
        }

        let short = Rivers {
            rivers: vec![River { points: vec![good] }],
        };
        assert!(matches!(short.validate(), Err(Error::BadRivers(_))));
    }
}
