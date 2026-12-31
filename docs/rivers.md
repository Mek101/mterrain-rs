# Storing Rivers in the Tiled Container

Status: proposal. No backward compatibility needed — metadata version and blob
layout may change freely.

## 1. Summary

A river is a **centerline polyline whose vertices each carry `width` and
`depth`**, both in world units. Width and depth are *not* constant along a
river, so they live on every point. There is no node/edge graph and no
separate `water_level`: the river's Z is derived from the terrain heightmap at
the point's `(x, y)` minus `depth`, which is also what lets rivers react to
terrain edits.

- The file stores **authoring intent**, not baked geometry. Terrain and rivers
  are edited at runtime and re-derived by the engine; this crate only bakes and
  reads them back.
- Coordinates are **level-0 terrain sample coordinates** (fractional `f32`,
  `x` in `[0, grid_width]`, `y` in `[0, grid_height]`), not normalized
  `[0, 1]` and not raw GeoPackage coordinates.
- `depth` is a world-unit value measured below the terrain surface, stored in
  the same world units as heightmap samples, `accuracy`, `min_height` and
  `max_height` (the crate never applies `vertical_scale` in code, so the
  heightmap samples are treated as world units).
- All rivers are stored together in **one trailing record** that every table
  has. It is **empty (zero-length) when there are no rivers**; otherwise it
  holds a 10-byte header — body compression, uncompressed size and the river
  count — followed by the body. The header has **no magic and no version of
  its own**, because rivers are not a self-describing, standalone format.

## 2. Data model

Public types (module `src/rivers.rs`):

```rust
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
    /// At least two points per river; every point finite, `width > 0`,
    /// `depth >= 0`. Used by `encode_rivers` and after decoding.
    pub fn validate(&self) -> Result<()>;
}
```

No `water_level`: the water/river Z is `terrain_height(x, y) - depth`, so it
follows terrain edits automatically. If a water surface that does *not* follow
the terrain is ever needed (e.g. a flat pool), a per-point `water_level` can be
added later.

## 3. Rivers record layout

Blob index is computed, not stored:
`Metadata::rivers_blob() = FIRST_TILE_BLOB + all_tile_count()`, the record after
the last tile. **Every table has that record**, and
`Metadata::record_count()` is always `FIRST_TILE_BLOB + all_tile_count() + 1`.

- No rivers: the record is a **zero-length blob** (no header, like a null
  tile).
- Otherwise: the clear header plus the body below, with `river_count >= 1`.

Clear header (**10 bytes**, little-endian; no magic, no version):

| offset | size | field                                             |
|-------:|-----:|---------------------------------------------------|
| 0      | 2    | `flags` (`u16`); bit 7 is `FLAG_COMPRESSION_ZSTD` |
| 2      | 4    | `body_size` (`u32`): uncompressed body length     |
| 6      | 4    | `river_count` (`u32`, `>= 1`)                     |

Body (optionally Zstd-compressed, per the `flags` bit): `river_count` rivers.
Each river:

| size                  | field                          |
|-----------------------|--------------------------------|
| 4                     | `point_count` (`u32`, >= 2)    |
| `point_count * 16`    | points: `x, y, width, depth` (each `f32`) |

Constants in `src/format.rs`:

```rust
/// Fixed size of the rivers record's clear header: flags u16, uncompressed
/// body size u32 and river count u32.
pub const RIVERS_HEADER_SIZE: usize = 10;
/// Bytes per centerline point: x, y, width, depth (four f32).
pub const RIVER_POINT_SIZE: usize = 16;
/// Minimum centerline points per river.
pub const RIVER_MIN_POINTS: usize = 2;
/// Flag bits valid on a rivers record.
pub const KNOWN_RIVER_FLAGS: u16 = FLAG_COMPRESSION_ZSTD;
```

Compression reuses the existing `FLAG_COMPRESSION_ZSTD` bit and the
`crate::compress::compress` / `decompress_limited` helpers with a
`FileCompress`, like tile records. `body_size` is the decompression limit and
the expected body length after inflation; the Zstd level is not stored because
Zstd frames are self-describing for decompression.

Because the count lives in the record, the record is self-describing: the
metadata carries no river count and nothing has to agree with it. A non-empty
record with `river_count == 0` is invalid, so a set has exactly one encoding.
A reader that only wants to know whether rivers exist asks the blob-table
index for the record's length (`TileReader::has_rivers`).

## 4. Metadata changes

None beyond the version byte: bump `METADATA_VERSION` from 5 to 6 (the record
count changed, so old and new readers reject each other either way, and the
version gives the clearer error). Bytes 51..56 stay reserved-zero, and
`Metadata` gains no field.

New helpers `Metadata::rivers_blob()` and `Metadata::record_count()`; the table
always has `FIRST_TILE_BLOB + all_tile_count + 1` records, which
`metadata::validate` includes in its u32 overflow check.

## 5. Container integration

### Writer (`src/tiles.rs`)

`TileWriter::new` keeps its signature and always reserves the rivers record
slot. Rivers are added with their own method, like tiles:

```rust
impl<W: std::io::Write + Seek> TileWriter<W> {
    /// Store `rivers` in the trailing rivers record. Once per table, before
    /// `finish`; a table without it stores an empty rivers record.
    pub fn add_rivers(&mut self, rivers: &Rivers) -> Result<()>;
}
```

`add_rivers`:

- rejects a second call (`Error::WriterState`), like a duplicate tile;
- validates the set (`Rivers::validate`) and rejects any point outside the
  map (`x` in `0..=grid_width`, `y` in `0..=grid_height`) with
  `Error::BadRivers`;
- encodes with `encode_rivers(rivers, options.file_compress)` and stores the
  record at `metadata.rivers_blob()`.

`finish` writes an empty record at `metadata.rivers_blob()` when `add_rivers`
was never called, then requires `writer.written() == total + 1` and reports the
tile-only count in its error message.

### Reader (`src/tiles.rs`)

`TileReader::open` requires `reader.len() == metadata.record_count()`.

```rust
impl<R: Read + Seek> TileReader<R> {
    /// Read and decode the trailing rivers record. Empty `Rivers` when the
    /// record is empty.
    pub fn read_rivers(&mut self) -> Result<Rivers>;

    /// Whether the table stores any rivers, from the record length alone.
    pub fn has_rivers(&self) -> bool;
}

impl<R: ReadAt> TileReader<R> {
    /// Positional variant of `read_rivers`, usable concurrently through
    /// `&self`.
    pub fn read_rivers_at(&self) -> Result<Rivers>;
}
```

The accessors read the record with `self.verify` (CRC checked; `read_blob` /
`read_blob_at`) and call `decode_rivers(&blob)`.

## 6. Encoding / decoding API (`src/rivers.rs`)

```rust
/// Encode a `Rivers` set into a rivers record (header + optionally compressed
/// body), or into an empty `Vec` when the set holds no rivers.
pub fn encode_rivers(rivers: &Rivers, file_compress: FileCompress) -> Result<Vec<u8>>;

/// Decode and validate a rivers record. A zero-length record is an empty
/// `Rivers` set.
pub fn decode_rivers(blob: &[u8]) -> Result<Rivers>;
```

`decode_rivers` steps:

1. Zero-length record: return empty `Rivers`.
2. Check `blob.len() >= RIVERS_HEADER_SIZE`; parse `flags`, `body_size` and
   `river_count`. Reject unknown flag bits and `river_count == 0`.
3. `decompress_limited(&blob[RIVERS_HEADER_SIZE..], method, body_size)` and
   require the inflated body to be exactly `body_size` bytes.
4. Parse exactly `river_count` river records; each checks
   `point_count >= RIVER_MIN_POINTS` and that enough bytes remain (checked
   arithmetic, and no allocation sized by the declared counts); reject trailing
   bytes.
5. `Rivers::validate` (finite; `width > 0`, `depth >= 0`).

Errors: `Error::TooShort` for a record shorter than the header,
`Error::BadFlags` for unknown flags, `Error::Compression` for Zstd problems,
`Error::BadDataLength` for an inflated body that does not match `body_size`,
and `Error::BadRivers(String)` for structural problems (short record,
`point_count < 2`, trailing bytes, a header count that does not match the body)
and value problems.

Export `RiverPoint`, `River`, `Rivers`, `encode_rivers`, `decode_rivers` from
`src/lib.rs`.

## 7. Tests

- `rivers` unit tests: encode/decode roundtrip (uncompressed and Zstd); varying
  width/depth per point preserved; header layout (flags, body size, count, both
  compressions); empty `Rivers` roundtrip; header count larger or smaller than
  the body and count 0 rejected; `point_count < 2`, truncated body, trailing
  bytes, unknown flags rejected; non-finite values, zero width and negative
  depth rejected.
- Metadata: version bumped to 6; bytes 51..56 must be 0.
- Container: `add_rivers` + `TileReader::open` + `read_rivers` /
  `read_rivers_at` roundtrip; `has_rivers` true and false; a table without
  `add_rivers` has an empty rivers record and reads back empty `Rivers`; a
  point outside the grid is rejected; a second `add_rivers` is rejected; a
  table with a missing or an extra record is rejected.
- The golden `.mres` files under `tests/golden` are single-image MResource
  payloads and carry no tiled metadata, so the version bump does not touch
  them.

## 8. Open points

- **River identity**: omitted (positional order suffices for a read-only bake).
  Add a per-river `id` / name later if a consumer needs named selection.
- **Extra GeoPackage columns**: only per-point width/depth and geometry are
  stored. Other columns can be added in a later revision without touching the
  heightmap data.
- **Coordinate conversion**: the baker converts GeoPackage coordinates into
  level-0 sample space; raw projected coordinates are deliberately not stored.
- **Point count type**: `u32` (not `u16`) so long rivers can exceed 65535
  vertices.
- **Water surface**: deriving Z from terrain ± depth is an engine-side
  interpretation; the format stores only the geometry and per-point width and
  depth.
- **Grid range check**: the record itself does not know the grid, so the
  `0..=grid_width` / `0..=grid_height` check lives in `TileWriter::add_rivers`;
  `encode_rivers` only checks finiteness and positivity.
