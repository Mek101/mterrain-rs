# Adding parent LOD residuals to lossy U16 QTQ

This integrates the main method of [Compressed Random-Access Trees for Spatially Coherent Data](https://web.archive.org/web/20250618214505/https://hhoppe.com/ratrees.pdf).

## Integration scope

Add one candidate to the existing QTQ leaf search. A Parent leaf stores signed corrections to a prediction made from the decoded coarser tile. Keep the existing independent modes, spatial subdivision, outer compressor and U16 rendering cache. Start with LOD 0 children and independent LOD 1 parents. This limits a cold request to one extra tile and lets four siblings reuse it.

The expected win is smaller correction ranges on curved, coherent terrain. Local planes may already handle slopes well. Cliffs, noise, coarse filtering and parent quantization can erase the gain. The main cost is making an otherwise independent tile depend on another read, decode and cache entry.

## 1. Change the encoder input

Build coarsest first. Encode the parent normally, then decode its **final stored bytes** with the runtime decoder. Pass that immutable height grid, validity mask and revision into the child encoder. Keep the original child as the error reference. Never use the source parent or a GPU-filtered approximation.

For a child height H and decoded prediction P, store a quantized correction to H - P. Reconstruction adds that correction to the same P. The remaining height error is the correction quantization error. A poor parent increases the bits needed to meet the child budget. A different parent at runtime breaks the guarantee.

## 2. Map a child into its parent

Assume LOD 0 is finest, tiles share endpoints, each side has N = S + 1 vertices, S is even, and indices increase in the same directions at both levels. For child tile (tx, ty) and local vertex (x, y), use floor division, including for negative coordinates.

~~~text
px = floorDiv(tx, 2)
py = floorDiv(ty, 2)
parentKey = (lod + 1, px, py)
u = (tx - 2*px)*S + x
v = (ty - 2*py)*S + y
i = u div 2
j = v div 2
a = parent[i,j]
if u even and v even    return a
if v even               return (a + parent[i+1,j] + 1) div 2
if u even               return (a + parent[i,j+1] + 1) div 2
return (a + parent[i+1,j] + parent[i,j+1] + parent[i+1,j+1] + 2) div 4
~~~

Use 32-bit sums. Read only the taps in the selected branch. At the final endpoint i or j can equal S. Reject Parent for the leaf if a valid child sample needs a missing or invalid tap. Skip child holes through the existing mask.

For N = 257 the four child origins map to (0,0), (128,0), (0,128) and (128,128). The last vertex of the last quadrant maps to (256,256). Tile (-1,0) belongs to parent (-1,0) in its right half.

If tiles use cell centers, halos, different vertical scales or shifted grids, derive coordinates from the world transforms first. Convert predictions into child height units with a specified rounding rule before subtraction. Freeze these rules in the format version.

## 3. Add Parent to the leaf search

Precompute one prediction grid and validity mask per child. Reuse them across all candidate subdivisions. Leave the existing border path unchanged.

~~~text
for each candidate leaf B:
    best = existingBestIndependentMode(B)
    if all required predictions valid:
        r = int32(source[B]) - int32(prediction[B])
        candidate = existingQuantizer.encodeSigned(r, childBudget)
        trial = clampU16(prediction[B] + decodeSigned(candidate))
        if meetsQuality(trial, source[B], childBudget):
            best = cheaper(best, candidate including mode and metadata)
    compare best with sum of optimized children plus split overhead
~~~

- Residuals span -65535 through +65535. Keep differences, minima and reconstruction in signed 32-bit arithmetic. A range can reach 131070. Reject unsupported widths or metadata values before packing.
- If the packer accepts unsigned values only, subtract the signed minimum and store that minimum in the leaf. Reuse the current step and width selection on the shifted range. A zero-width payload can still have a nonzero constant correction.
- Encode corrections at **all valid interior vertices**, including even/even positions. Filtering and lossy parent encoding can change inherited heights. Omit a correction only if the decoder knows about the omission and the resulting error fits the child budget.
- Prefer the independent mode on ties. Do not apply a fitted plane to the parent corrections in the first experiment.

### Small decoder test

Given parent corners 100, 110, 120, 130, the center prediction is 115. A source value of 108 gives -7. With nearest rounding to multiples of 5 the stored index is -1, decoded correction -5, reconstructed height 110 and absolute error 2. Repeat with positive corrections and near both U16 limits. Adapt the expected index if the codec uses a block offset.

## 4. Make the final choice per tile

Produce A using the existing independent encoder and B using the expanded leaf search. Serialize both through the same production outer compressor. Compare final bytes including headers, masks, borders and index entries. Local bit costs cannot predict the final compressed size reliably.

Choose B only when it uses Parent, meets quality and saves more than a configurable tile threshold. Start at zero to measure potential. Sweep the threshold against cold-load latency. Keep A on ties. Store one winning stream. A fallback at encode time does not make B independently decodable.

| Location | Change |
|---|---|
| Tile directory | Expose a dependency flag before payload I/O. Derive the parent key from coordinates and record its expected revision or content ID. |
| Format version | Define Parent tag, signed offset representation, tap rounding and coordinate convention. Keep old independent streams readable. |
| Leaf payload | Reuse current width, step and packed values with the signed correction base where needed. |
| Decoder | Reject missing or stale references. Add prediction after unpacking, clamp once, then publish the tile. |

## 5. Integrate with CDLOD streaming and edits

1. Read the directory flag. Request parent and child bytes concurrently. Deduplicate parent requests across siblings. Pin the decoded CPU parent until all dependent decodes finish. A GPU-only resident texture may still require a CPU decode.
2. Schedule child decoding as a continuation. Avoid blocking all workers waiting for parents. Keep the last valid coarser mesh visible while waiting. On revision mismatch, reload a consistent generation or report failure.
3. Preserve canonical shared edge heights and hole masks. Test neighboring independent and dependent tiles together. At mixed LODs, verify the existing stitch and morph targets against the decoded coarse mesh. The bilinear storage predictor can differ from the renderer's triangle interpolation.
4. After a parent edit, rebuild dependent children from their authoritative sources, even when those children were untouched. Publish the new directory and tile generation together. If extending beyond LOD 0, propagate invalidation down the dependency chain and cap its depth with independent levels.

## 6. Compare implementations at matched lossy quality

**A** is the shipping QTQ implementation. **B** is the same build with Parent enabled only at LOD 0. First run B with Parent disabled and verify it reproduces A's decisions or explain any format overhead. For a third codec, give it the same source pyramid and include every auxiliary stream it needs.

Use identical source tiles, masks, borders, hardware, worker counts, cache budgets and camera traces. Include plains, slopes, curved hills, cliffs, noisy scans and holes. Sweep several production tolerances. Tune each codec to the same measured vertical error limit in metres per LOD. Compare at common quality points and report RMS and normals alongside maximum error. Equal slider settings alone are insufficient.

| Measure | How to compare |
|---|---|
| Disk | Sum final bytes across all LODs, counting shared parents once. Report LOD 0 separately, bytes before outer compression, and savings as 100 × (1 − totalB / totalA). |
| Predictor use | Record dependent tile fraction, Parent share by valid sample count, residual widths, fallback causes and sibling reuse. Group by terrain type. |
| Fidelity | Measure max, p95 and RMS elevation error versus each source LOD. Compare p95 normal angle using the production normal generator and world spacing. Count hole-mask changes. |
| Decode | Time CPU unpack and reconstruction with parent ready. Separately time end-to-end request through GPU readiness. Report median, p95 and p99 over repeated runs. |
| Streaming | Replay cold teleports, warm flyovers, sibling bursts and cache thrashing. Record actual bytes fetched, extra parent reads, cache hits, peak pinned RAM, missed frame deadlines and time displaying coarse terrain. |
| Editing | Measure encode time, dependent tiles rebuilt, bytes rewritten and time to publish a consistent generation. |

### Release checks

- Exercise all quadrants, negative coordinates, corners, odd/even branches, half-step rounding, extreme heights and holes. Compare encoder trial heights with the runtime decoder sample by sample.
- Check every shared edge for mismatches. Sweep the camera through morph transitions and inspect cracks, popping and shading. Test missing, stale and evicted parents plus simultaneous sibling requests.
- Set quality, p99 latency and memory limits before testing. Keep Parent only where total stored bytes fall and all limits hold. If cold reads dominate, raise the savings threshold or restrict the feature to groups with reliable parent residency before adding more levels.

No storage or performance gains are assumed. The first decision is whether LOD 0 savings justify the measured parent dependency.
