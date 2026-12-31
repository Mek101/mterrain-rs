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
- All rivers are stored together in **one trailing blob** appended after the
  tile blobs. Its header exists only to mark body compression and the
  uncompressed size; it has **no magic and no version of its own**, because
  rivers are not a self-describing, standalone format — the container's
  metadata owns their presence and count.

## 2. Data model

Proposed public types (new module `src/rivers.rs`):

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

/// All rivers of a tiled map, stored together in the trailing blob.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Rivers {
    pub rivers: Vec<River>,
}
```

No `water_level`: the water/river Z is `terrain_height(x, y) - depth`, so it
follows terrain edits automatically. If a water surface that does *not* follow
the terrain is ever needed (e.g. a flat pool), a per-point `water_level` can be
added later.

## 3. Rivers blob layout

Blob index is computed, not stored:
`RIVERS_BLOB = FIRST_TILE_BLOB + all_tile_count` (the first record after the
last tile). The blob exists only when `Metadata::river_count > 0`.

Clear header (**6 bytes**, little-endian; no magic, no version):

| offset | size | field                                             |
|-------:|-----:|---------------------------------------------------|
| 0      | 2    | `flags` (`u16`); bit 7 is `FLAG_COMPRESSION_ZSTD` |
| 2      | 4    | `body_size` (`u32`): uncompressed body length     |

Body (optionally Zstd-compressed, per the `flags` bit): `river_count` rivers,
count taken from `Metadata::river_count`. Each river:

| size                  | field                          |
|-----------------------|--------------------------------|
| 4                     | `point_count` (`u32`, >= 2)    |
| `point_count * 16`    | points: `x, y, width, depth` (each `f32`) |

Constants to add to `src/format.rs`:

```rust
/// Fixed size of the rivers blob clear header: flags u16 + body_size u32.
pub const RIVERS_HEADER_SIZE: usize = 6;
/// Bytes per centerline point: x, y, width, depth (four f32).
pub const RIVER_POINT_SIZE: usize = 16;
/// Minimum centerline points per river.
pub const RIVER_MIN_POINTS: usize = 2;
```

Compression reuses the existing `FLAG_COMPRESSION_ZSTD` bit and the
`crate::compress::compress` / `decompress_limited` helpers with a
`FileCompress`, like tile records. `body_size` is the decompression limit and
the expected body length after inflation; the Zstd level is not stored because
Zstd frames are self-describing for decompression.

## 4. Metadata changes

Instead of a flag bit, add a plain field to `Metadata`:

```rust
/// Number of rivers stored in the trailing blob; 0 means there is no rivers
/// blob. Serialized into the previously-reserved bytes at offset 51.
pub river_count: u32,
```

- Bump `METADATA_VERSION` from 5 to 6.
- `write_metadata` writes `river_count` with `write_u32(&mut out, 51, ...)`;
  `read_metadata` reads it with `read_u32(data, 51)`.
- Byte 55 stays reserved-zero (only bytes 51..55 are repurposed).

The record count of the table becomes
`FIRST_TILE_BLOB + all_tile_count + usize::from(river_count > 0)`.

## 5. Container integration

### Writer (`src/tiles.rs`)

The blob-table writer needs its record count up front, so river presence must
be known at construction:

```rust
impl<W: std::io::Write + Seek> TileWriter<W> {
    pub fn new(dst: W, width: u32, height: u32, options: TileOptions) -> Result<Self>;

    /// Like `new`, but also stores `rivers` in the trailing blob and sets
    /// `Metadata::river_count`. The rivers blob is written immediately; it
    /// does not depend on the height range computed in `finish`.
    pub fn new_with_rivers(
        dst: W,
        width: u32,
        height: u32,
        options: TileOptions,
        rivers: &Rivers,
    ) -> Result<Self>;
}
```

Changes:

- `record_count = FIRST_TILE_BLOB + tile_count + usize::from(!rivers.rivers.is_empty())`.
- `metadata.river_count = rivers.rivers.len() as u32` (checked to fit `u32`).
- Write `encode_rivers(rivers, options.file_compress)?` at index
  `FIRST_TILE_BLOB + tile_count` during construction, when non-empty.
- In `finish`, the "all tiles written" check counts tiles only: compare
  `writer.written()` against `total + u32::from(has_rivers_blob)`.

### Reader (`src/tiles.rs`)

`TileReader::open` currently requires
`reader.len() == FIRST_TILE_BLOB + all_tile_count`. Relax it:

```rust
let base = FIRST_TILE_BLOB + metadata.all_tile_count();
let expected = base + usize::from(metadata.river_count > 0);
if reader.len() != expected { /* BadMetadata */ }
```

Add accessors (both `Read + Seek` and `ReadAt` variants):

```rust
impl<R: Read + Seek> TileReader<R> {
    /// Read and decode the trailing rivers blob. Empty `Rivers` when
    /// `Metadata::river_count == 0`.
    pub fn read_rivers(&mut self) -> Result<Rivers>;
}

impl<R: ReadAt> TileReader<R> {
    /// Positional variant, usable concurrently through `&self`.
    pub fn read_rivers_at(&self) -> Result<Rivers>;
}
```

Both read blob `base` with `read_blob(..., self.verify)` (CRC checked) and call
`decode_rivers(&blob, metadata.river_count)`.

## 6. Encoding / decoding API (`src/rivers.rs`)

```rust
/// Encode a `Rivers` set into a rivers blob (header + optionally compressed
/// body). `river_count` is stored in metadata, not in the blob.
pub fn encode_rivers(rivers: &Rivers, file_compress: FileCompress) -> Result<Vec<u8>>;

/// Decode and validate a rivers blob holding `river_count` rivers.
pub fn decode_rivers(blob: &[u8], river_count: u32) -> Result<Rivers>;
```

`decode_rivers` steps:

1. Check `blob.len() >= RIVERS_HEADER_SIZE`; parse `flags` and `body_size`.
   Reject unknown flag bits.
2. `decompress_limited(&blob[RIVERS_HEADER_SIZE..], method, body_size)`.
3. Parse exactly `river_count` river records; each checks
   `point_count >= RIVER_MIN_POINTS` and that enough bytes remain; reject
   trailing bytes.
4. Validate values (finite; `width > 0`, `depth >= 0`) and return `Rivers`.

Errors reuse `Error::BadDataLength`, `Error::BadFlags`, `Error::Compression`;
add `Error::BadRivers(String)` for structural problems (short record,
`point_count < 2`, trailing bytes, invalid river count).

`Rivers::validate(&self)` is used by `encode_rivers`. Export `RiverPoint`,
`River`, `Rivers`, `encode_rivers`, `decode_rivers` from `src/lib.rs`.

## 7. Tests

- `rivers` unit tests: encode/decode roundtrip (uncompressed and Zstd); varying
  width/depth per point preserved; `point_count < 2` rejected; truncated body
  rejected; trailing bytes rejected; unknown flags rejected; non-finite values
  rejected.
- Metadata: `river_count` roundtrips through `write_metadata`/`read_metadata`;
  byte 55 must be 0; version bumped to 6.
- Container: `TileWriter::new_with_rivers` + `TileReader::open` +
  `read_rivers_at` roundtrip; `river_count == 0` produces a table without the
  rivers blob; a table with `river_count > 0` but no extra record is rejected,
  and a table with an extra record but `river_count == 0` is rejected.
- Golden: update existing golden `.mres` files for the bumped metadata version.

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
