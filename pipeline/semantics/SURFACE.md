# Surface: smooth labelled meshes for Clean and Real modes

`surface.py` replaces the 0.25 m voxel boxes of Clean mode with real surfaces: a truncated signed distance field
(TSDF) fused from the same inputs as `fuse.py`, meshed with marching cubes, labelled, photo-coloured and
decimated, plus massing blocks for buildings. The viewer draws it in two looks (see viewer/README.md, Clean mode):
**Real** (photo colours per vertex, the default for a scene without splats) and **Clean** (class palette).
What the cameras saw always wins: massing blocks only fill building parts no camera measured, and are flagged
`predicted`.

```sh
OMP_NUM_THREADS=2 nice -n 10 .venv/bin/python -m pipeline.semantics.surface --root $RS --scene $RS/scene \
    [--truth truth/voxels_truth.npz] [--t0 0 --t1 60] [--trunc-rel 0.08 --trunc-max 1.0]   # monocular depth
.venv/bin/python -m pytest pipeline/semantics/tests/test_surface.py -q
```

Options: `--near-voxel 0.08 --far-voxel 0.25 --near-radius 25 --near-range 35 --far-depth 60 --far-range 120
--stride 2 --far-stride 4 --budget 1.5e6 (triangles per km) --trunc-rel 0.025 --trunc-max 0.6 --no-colour
--cams front,back`.

## Inputs

Exactly fuse.py's: `calib/rig.json`, `poses/ego.npz`, `depth/keyframes.json`, `depth/<cam>/<n>.npy` (z-depth,
724x469), `masks/semantic/<cam>/<n>.png` (N1), `masks/dyn/<cam>/<n>.png` (pixels with a track id are ignored),
plus the keyframe JPEGs `data/drive/frames/<cam>/<n>.jpg` for colour (any size; frames wider than 1600 px are
decoded at half size). Without JPEGs the vertices get class colours and `surface.json` says `colors: "class"`.

## Output: N7 `<scene>/semantics/surface.json`

```json
{ "format": "dashsplat-surface", "version": 1, "colors": "photo",
  "voxel": {"near": 0.08, "far": 0.25}, "near_radius": 25.0,
  "classes": [{"id": 0, "name": "road", "color": "#5a5d63"}, ...],
  "chunks": [{"file": "surface-near-4.bin", "layer": "near", "origin": [x, y, z],
              "bounds": [[xmin, ymin, zmin], [xmax, ymax, zmax]], "vertices": V, "triangles": T}, ...],
  "stats": {...} }
```

- `layer`: `near` (0.08 m field, within `near_radius` of the drive path), `far` (0.25 m field, beyond it),
  `near-objects` / `far-objects` (the same fields' vegetation, pole, traffic light and sign triangles, kept apart
  because those objects are reconstructed per instance by another stage; the viewer leaves them out unless
  `?surfaceObjects=1`), or `massing` (predicted building blocks, class 2, unshared vertices per quad).
- `predicted`: true for `massing` (made up where nothing was measured; the viewer tints it violet like other
  predicted content); false for everything measured.
- `origin`: world metres (the same frame as N5 voxels and drive.json), floor of the chunk's minimum corner.
- Chunk file, little-endian, no header, sections back to back:
  1. `float32[V][3]` position relative to `origin`;
  2. `uint8[V][3]` sRGB photo colour (or the class table colour where no view saw the vertex);
  3. `uint8[V]` class (Cityscapes train id, the vertex's majority label);
  4. `uint32[T][3]` triangle indices, counter-clockwise seen from outside (free space).
  Section offsets are `0, 12V, 15V, 16V` (all 4-byte aligned); file size `16V + 12T`.
- Chunks group regions into 51.2 m squares per layer; seam vertices between regions are welded.
- `stats`: timings, samples, triangle counts before and after decimation, triangles per km, peak memory, the
  massing blocks, and with `--truth` the Chamfer scores below.

## Algorithm

1. **Fusion** (one pass over the keyframes in time order, both layers). Every `--stride`-th depth pixel with a
   static label (not sky, not classes 11-18, not in a dyn mask) becomes a hit point. Its surface normal comes from
   the depth map by central differences 2 px apart (the reversed ray across depth edges); grazing views
   (cos < 0.1) are dropped. Seven samples are taken along the normal through the hit, spread over the truncation
   band (jittered per ray so every voxel layer is reached), and each voxel gets the point-to-plane distance of its
   centre, divided by the truncation and clipped to [-1, 1]. The truncation grows with depth,
   `max(3 voxels, trunc_rel * z)` capped at `trunc_max` (0.6 m near, 1.2 m far), because depth error grows with z.
   Weights: `(floor / z)^2` (floor 2 m near, 5 m far) x view angle to the surface x ray angle to the optical axis;
   free space more than a voxel in front of a surface counts half and the space behind 0.6, so one view's wrong
   free space cannot erase what several views agree on. Labels are voted (same weights) in the voxel of the hit.
   The near layer takes depth up to 35 m; the far layer up to 60 m, and 120 m for building and vegetation pixels.
2. **Regions.** Voxels are binned into xy regions of 128 (near, 10.24 m) or 64 (far, 16 m) voxels, sparse
   (packed 64-bit keys, `np.unique` / `bincount` reductions, no per-point Python). A region is meshed and freed
   when no later keyframe's camera is within range of it, so memory follows the regions around the car.
   Regions keep one extra voxel on each side, so neighbours mesh the shared plane from identical values.
3. **Meshing.** Dense per-region grid, normalised Gaussian smoothing (sigma 0.8 voxel; fills the gaps between
   sparse far rays and removes stair steps), `skimage.measure.marching_cubes` on cells whose 8 corners were
   observed, vertex class = label of the nearest labelled voxel (3x3x3 search). Dropped: road, sidewalk and terrain
   except curb faces (near vertical, |n_z| < 0.35, 6-40 cm above the lowest ground in the 3x3 m around), unlabelled triangles, the part
   outside the layer's band (near: path distance <= 25 m, far: > 24.5 m), components smaller than 40 (near) / 12
   (far) triangles. Taubin smoothing (6 lambda/mu pairs, seams fixed).
4. **Colour.** For each vertex, up to 10 nearest keyframes per camera are tried; a view counts if the vertex
   projects inside the image, faces it (cos > 0.15), is not under sky or a mover, and its camera z agrees with the
   depth map within 3 % (+ 5 cm). Score = cos / distance; the three best views' colours are combined by the
   per-channel median (mean of two, or the single one).
5. **Decimation.** Adaptive quadric vertex clustering: cells of 8, 4 and 2 voxels, split by class; a cell
   collapses when its normals agree (cos 0.985), every vertex lies within a quarter voxel of the cell plane and
   its luminance spread is < 10; else its vertices try the next finer cell, and stay as they are after the last.
   A collapsed cell's vertex is the minimiser of its summed face-plane quadrics (sharp edges stay sharp); colour
   is the area-weighted mean. Seam vertices are never moved. Tolerances are loosened (x1.6) until the region is
   within its share of `--budget` (80 % near, 20 % far, spread over the band area).
6. **Massing (predicted).** Building vertices are rasterised at 0.5 m, closed, split into 8-connected
   components; a footprint is the convex hull of the points and the same points pushed 10 m away from the path
   (the cameras see only the street face), simplified (0.25 m), extruded from the local ground to the 98th
   percentile height, flat roof, cut into ~1 m quads. Every quad within 0.75 m of the measured building surface
   is dropped (observed geometry wins), so the blocks only close what no camera saw (roofs, side and back walls).
   Blocks with less than 40 m2 of measured building surface, or whose footprint reaches within 4 m of the drive
   path, are dropped (mislabelled points on real data).

## Measured

HW4 fixture (`work-fixtures/hw4`: 6 cameras, 160 keyframes x 6, 160 m of drive, 1 % depth noise, JPEGs 362x234),
default options, `nice -n 10`, `OMP_NUM_THREADS=2`, on this Mac under load 8-18:

- **Accuracy against the analytic fixture surfaces** (distance of mesh samples to the true primitives; the
  fixture's world, not its 0.25 m truth voxels): building median 2.4 cm / p90 13.9 cm, fence 1.9 / 5.4 cm,
  vegetation 2.5 / 14.1 cm. The same for the fused voxels drawn as boxes (what Clean mode drew before): building
  24.7 / 50 cm, fence 20.1 / 35.7 cm, vegetation 17.2 / 49.1 cm. Poles are inflated (median 14 cm, a 0.1 m pole in
  a 0.08 m field with 0.24 m truncation), which is why furniture stays with the models.
- **Against the truth voxels' surfaces** (`--truth`, exposed faces of the 0.25 m truth voxels, building / wall /
  fence / vegetation within 25 m of the path; both sides quantised): accuracy median 7.6 cm (boxes 12.5 cm),
  p90 12.9 cm (boxes 30.3 cm); completeness median 22 cm (boxes 12.5 cm): the truth also has roofs and back walls
  that no camera sees, which the boxes reach by their 25 cm size and the surface does not.
- **Massing**: the four blocks come out 11.01 / 9.03 / 14.01 / 6.98 m tall (truth 11 / 9 / 14 / 7 m).
- **Size**: 969 k marching-cubes triangles near, 13 k far -> after decimation 40 k near + 2.2 k far + 37 k
  objects + 7.8 k predicted massing = 547 k triangles per km (budget 1.5 M). 2.3 MB of chunk files.
- **Time and memory**: 191 s (integration 149 s for 380 M samples, meshing 10 s, colour 18 s, decimation 1 s);
  peak 1.54 GB RSS (the near layer's active regions plus the photo cache).
- **Tests** (`tests/test_surface.py`, 6 tests, about 50 s): facade position (median < 5 cm on the synth street),
  normals face the street, ground and movers left out, decimation and massing height, a tessellated cube keeps its
  corners, footprint simplification and extrusion.

Clean demo street (`viewer/tools/clean-demo-scene.py`, 16 s, 6 cameras at 362x234, no JPEGs so class colours):
125 s, peak 845 MB, 54 k near + 9.7 k far + 35 k objects + 33 k predicted massing triangles (1.03 M per km); the
two facades' blocks come out 9.88 / 9.94 m tall (truth 10 m).

Real Model Y footage (`dashsplat-work/hf5min`, t = 0-60 s, 586 m, 3156 views of which 1841 have depth;
Depth-Anything-V2-Small metric depth, SegFormer labels), `--trunc-rel 0.08 --trunc-max 1.0`: 935 s on a loaded
Mac (integration 353 s for 650 M samples, meshing 186 s, colour 315 s from 17.6 k JPEG decodes), peak 1.37 GB;
10.1 M marching-cubes triangles near -> 269 k near + 38 k far + 44 k predicted massing (14 blocks) + 1.79 M
"-objects" (vegetation dominates and its noisy surface does not decimate); 3.6 M triangles per km in all, 0.6 M
without the objects chunks; 51 MB of chunks. 72 % of vertices got a photo colour. The result
(`viewer/screenshots/11-surface-real-hf5min.png`) is honest but poor: per-frame monocular depth disagrees between
frames by several %, so facades and hedges fuse into torn sheets and fragments rather than walls. Fixing that needs
consistent depth (multi-view refinement or a scale/shift fit per frame against the fused field), not meshing.

## Limits

- Thin objects (poles, sign plates) inflate in a 0.08 m field; they are written to the "-objects" chunks only.
- The surface is open where no camera looked (roofs, backs); massing fills buildings there as predicted geometry,
  nothing fills vegetation.
- Colour is per vertex: detail finer than the decimated mesh (signs' text, window frames on flat walls) is lost.
- The triangle budget is met on the fixture, not on noisy real depth (flatness tests fail on noise).
- Peak memory is about 1.4-1.55 GB, at the 1.5 GB target; `--far-range` and the photo cache size dominate.

