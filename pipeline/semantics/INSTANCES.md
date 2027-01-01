# Instances: the actual trees, poles, lights and signs, reconstructed in 3D

`instances.py` replaces the procedural stand-ins of Clean mode with the objects the cameras photographed. Each
instance (an N3 static object, or a tree found in the vegetation voxels) becomes a cloud of surface points with
the colour it had in the footage, plus a fitted core mesh for posts and signs. A point that no frame of the
whole drive ever saw is flagged `predicted`; an instance that fewer than 4 frames show is left to its procedural
model and flagged `fallback`; a seed whose views do not agree on a compact shape is `rejected` (a false object of
the monocular fusion).

```sh
RS=~/orca/dashsplat-work/hf5min
OMP_NUM_THREADS=2 nice -n 10 .venv/bin/python -m pipeline.semantics.instances --root $RS --scene <scene> \
    --video ~/orca/datasets/tesla-fsd-drive-5min/videos --dump /tmp/inst.pkl
.venv/bin/python -m pipeline.semantics.instances --root $RS --sheet out.png --sheet-dump /tmp/inst.pkl --sheet-ids 6,14
# fixtures (exact poses, 1 % depth noise): score against the analytic truth
.venv/bin/python -m pipeline.semantics.instances --root work-fixtures/hw4 --truth --depth-sigma 0.01 --scene <scene>
.venv/bin/python -m pytest pipeline/semantics/tests/test_instances.py -q
```

Without `--video` only keyframes (JPEG + N1 mask + depth) are used. Options: `--kinds`, `--only <ids>`,
`--max-views 60`, `--frame-step 2` (native frames considered: every 2nd, plus every keyframe), `--max-trees 60`,
`--tree-dist 25` (trees within 25 m of the drive), `--tree-cell-out 0.08`, `--no-occluders`, `--depth-sigma 0.1`.
Viewer: Clean mode with `?instances=1` (`?pred=1` paints predicted points magenta), see viewer/README.md.

## Output N9

`<scene>/semantics/instances.json`:
`{format: "dashsplat-instances", version: 1, origin: [x, y, z], points: {file: "instances.bin", count,
record_bytes: 20}, instances: [...]}`; per instance `id` (furniture: index in N3 order, trees from 1000), `kind`
(pole, street_light, traffic_light, sign, tree), `status` (observed, fallback, rejected, duplicate), `seed`
({source: static | vegetation, id}: for static the N3 id the instance replaces), `bbox` [x0, y0, z0, x1, y1, z1]
(the volume searched), and for reconstructed ones `axis` {p, d} (post / trunk axis fitted to the lowest 2 m),
`z0`, `z1`, `height`, `cell` (fine cell size), `n_observed`, `n_predicted`, `consistency` {precision, recall,
views}, `n_views`, `views_by_cam`, `radius` (splat radius), `points` {offset, count} into the binary, and for
furniture `mesh` {cylinders: [x0, y0, z0, x1, y1, z1, r, "#rgb"], plates: [{corners, normal, front, back}],
boxes: [{lo, hi, color}]}. `instances.bin`: 20-byte little-endian records float32 x, y, z (relative to
`origin`), uint8 r, g, b, uint8 flags (1 observed, 2 predicted), int8 nx, ny, nz (unit normal x 127), uint8 radius
(2 mm units). `maps/semantics/instances.json` holds the full per-instance diagnostics (carving counts, registration
shifts, contact with the volume, truth scores with `--truth`) and a summary.

## Method

1. **Seeds.** Furniture: one box per N3 object around post, arm and lamp heads, plus 0.5 m. Trees: vegetation
   voxels more than 0.5 m above the local ground, a top-height map at 0.5 m, its local maxima at least 3 m apart
   and 3 m high as markers, a watershed on the smoothed heights splits touching crowns, each crown capped at 5 m
   from its peak; trees within 25 m of the drive, nearest first.
2. **Views of the whole drive.** Every 2nd native frame and every keyframe of every camera whose image holds the
   volume centre within 40 m and shows it at least 24 px tall (pose at the frame time from the trajectory,
   `T_world_cam`). Frames where the camera is inside the volume or the volume is not in front are dropped. The
   views are capped at 60 by greedy max-min spacing of the viewing directions (instance to camera), seeded with
   the nearest keyframe, with a mild preference for keyframes (they have depth) and near views. This picks the
   approach (front, pillars), abeam (pillars, repeaters) and departure (repeaters, back) by itself.
3. **Per-view masks.** A crop around the projected volume (at least half as wide as tall, for context), resampled
   to at most 512 px. Keyframes: N1 labels, z-depth and the full-resolution JPEG. Other frames: decoded from the
   MP4 (each camera and clip once, sequentially; only the needed frames are converted and only the crop is kept,
   cached as JPEG under `$RS/cache/instances/`) and segmented with SegFormer-B2 on the crop only (upscaled to 384 px
   on its long side), label PNG cached next to it. Per pixel: the instance's classes (tree: vegetation; pole: pole;
   street light: pole, light; traffic light: pole, light, sign; sign: sign, pole) = inside; movable classes,
   unlabelled and outside the camera mask = unknown; the static voxel map (N2, ground excluded, the volume itself
   excluded) splatted into the crop as an occluder depth = unknown where it is in front; everything else = outside.
   At keyframes depth refines this: an instance pixel whose depth is far behind the cell (> max(2 m, 25 %)) is
   another object (outside), one whose depth is clearly behind the cell (> max(3 cells, 3 sigma z)) means the ray
   crossed the cell in free space (outside), a non-instance pixel in front of the cell is an occluder (unknown).
4. **Visual hull with registration.** Coarse cells (4x the fine cell: 12 cm for poles and signs, 16 cm for
   traffic lights, 20 cm for trees) are tested against masks dilated by the projected cell, first with the views
   within 1 s of the nearest one (dead-reckoned poses agree over a few seconds), 70 % rule. Then every view's
   mask gets a 2D shift (template match of the hull silhouette against inside minus half of outside pixels, search
   radius = 1 m at the view's distance, quadratic shift penalty, edge-of-window matches ignored) that absorbs pose
   drift, rolling shutter and rig error, and all views carve again (80 %), twice. Fine cells (3 / 4 / 5 cm) are
   tested only in the children of the coarse hull's boundary cells (interior coarse cells are filled): a cell
   survives where at least 85 % of the views that see it (inside or outside, not unknown) put it inside, and at
   least 2 do. The largest 26-connected part is kept.
5. **Check.** Consistency per view: share of the hull silhouette on instance pixels (precision) and share of the
   instance pixels near the hull that it covers (recall), medians. Accepted when precision >= 0.5 over >= 4 views
   and the shape is compact: posts at least 1 m tall with the lowest 2 m within 0.6 m of the axis (traffic lights
   and signs may be a head or plate only, >= 0.4 m); trees at least 2 m tall. A tree hull that touches a side
   of its volume over more than 0.5 m^2 is retried once with that side moved out by 2 m, then rejected as not
   free-standing (hedge, woods: the voxel layer keeps drawing those). Two accepted instances whose axes are
   closer than 0.6 m (trees 1.2 m) are one object: the one with better precision x sqrt(observed points) is kept,
   the other is `duplicate`; a fallback seed within 1.5 m of a reconstructed post is a duplicate too. When the
   whole drive's views fail, the views within 1.5 s of the nearest one are tried alone (`view_set: near`).
   Seeds whose hull lands on instance pixels (precision >= 0.5) but stays partial, or whose nearest views agree
   but the whole set does not, become `fallback` (seen; keep the stock model); seeds with no consistent hull
   even in their nearest views are `rejected` (false objects). A tree face shared with a neighbouring tree seed
   is where two crowns meet and is accepted; other contact is enlarged by 2 m once, then more than 8 m^2 of it is
   hedge / woods (`rejected`).
6. **Surface and colour.** Surface cells (occupied with an empty 6-neighbour), normals from the gradient of the
   blurred occupancy. A view observes a surface cell when the cell wins that view's z-buffer of the surface,
   faces the camera, falls on an instance pixel and is not occluded. Colour = median of the 3 best observing
   views (facing / distance, keyframes x1.5). Class per cell = vote of the observing views.
7. **Unseen sides.** Axis from the lowest 2 m (per-slab centroids, line fit, vertical when tilted more than about
   11 degrees). In height bins (25 cm, trees 50 cm) where some of 16 sectors around the axis were observed and others
   never were, hull cells of the never-observed sectors beyond the 90th-percentile observed radius are removed
   (the hull there is only a silhouette extrusion). Surface cells still not observed are `predicted` and take the
   median colour of the observed cells at their height.
8. **Mesh** (furniture). Post: per 25 cm slab, cells within 0.6 m of the axis, a cylinder of their median
   radius with the slab's median colour. Arm (pole cells farther out, street and traffic lights): one rod along
   the main direction. Sign plate: class-7 cells, PCA plane, a vertical quad from the 3-97 % extents, front and
   back colour from the cells on either side. Lamp heads: groups of class-6 cells as boxes.
9. **Output.** Points are the fine surface cells (trees merged to 8 cm blocks), splat radius 0.75 cell.

## Measured

Fixtures (work-fixtures/hw3, hw4; exact poses, 1 % depth noise, truth from fixtures/world.py), `--truth
--depth-sigma 0.01`, all 20 seeds of each (14 N3 objects, 6 trees), 348 s each at nice 10 on the loaded Mac:

| | trees (6) | poles (4) | street lights (4) | traffic lights (2) | signs (4) |
|---|---|---|---|---|---|
| hw4 IoU median [min-max] | 0.78 [0.64-0.79] | 0.66 [0.59-0.68] | 0.45 [0.28-0.47] | 0.35 | 0.16 |
| hw3 IoU (4 cameras) | 0.66 [0.57-0.70] | 0.59 [0.45-0.69] | 0.43 | 0.35 | 0.12 |
| hw4 height error median / max | 0.20 / 0.40 m | 0.06 / 0.09 | 0.03 / 0.24 | 0.08 / 0.12 | 0.00 / 0.03 |
| hw4 post radius error, post xy error | crown +0.39 m (hw3 +1.61) | 1.6 cm, 1.3 cm | 3.1 cm, 0.9 cm | 5.2 cm, 1.8 cm | 1.5 cm, 1.9 cm |

All 20 seeds reconstructed on both (the N3 list has 3 misplaced objects; their volumes still hold the true post).
Predicted share of points 29 % (hw4) / 35 % (hw3, no pillar cameras). The hull is fatter than the object where no
view looks along it: a sign plate seen face-on and back-on is 0.45 m thick (truth 4 cm; the fitted plate mesh is
thin, the points are not), an arm over the road seen only from below grows upward (+0.24 m), so IoU is low for
signs and arms while positions, heights and post radii are good to centimetres.

Real drive (hf5min, t = 0-60 s, Model Y HW4, dead-reckoned poses, R3's N2 / N3), `--video ... --margin 1.5` for
furniture and `--kinds tree --max-trees 40` in two processes (`--tag f`, `--tag t`, then `--combine f,t`):

- 140 furniture seeds (69 poles, 48 signs, 22 traffic lights, 1 street light): 27 reconstructed (7 poles, 10
  signs, 9 traffic lights / mast arms, 1 street light), 40 fallback (seen, but the views disagree: mostly the
  t = 5-15 s turn, where the dead-reckoned poses drift 1-2 m), 66 rejected (no consistent hull: 37 of the 69 poles),
  7 duplicates (streak copies and signs on a reconstructed pole). So of the 69 pole seeds 7 are real, reconstructed
  posts and 23 more are kept as stock models; 11 of the 27 used only the views within 1.5 s of the nearest one.
- 40 tree seeds: 20 reconstructed, 8 fallback, 12 rejected (hedge / woods, or no hull). The trees here are tree
  lines (pines, oaks, palm rows), so most reconstructions are crown masses cut where they meet their neighbour.
- 1.48 M points (furniture 216 k at 3-4 cm, trees 1.36 M merged to 8 cm), `instances.bin` 31 MB. 45 % of the
  points are predicted: the far sides of roadside trees and posts that no camera of the drive saw.
- Views per reconstructed instance 35-60 (cap 60), from all six cameras; back and repeater views (after the
  pass) are 45-72 % of them (p10-p90, median 56 %). Viewing directions: before, abeam and after the pass.
- Cost: furniture 2661 s, trees 2240 s (two processes in parallel, loaded Mac). Non-keyframe views: 4425 crops
  decoded from the MP4s (decode 1353 s, because every instance decodes its clips from frame 0: 433 k frames
  decoded; batching the decode across instances would make this one pass of about 13 k frames) and segmented on
  the crop only (SegFormer-B2 on MPS, 1171 s, 0.26 s per crop). Keyframes (N1 + depth) need neither: in the 0-60 s
  window 41-68 % of the selected views are keyframes (p10-p90, median 60 %).

Previews: `report/instances-real-sheet.png` (8 real instances: the wooden utility pole, a mast arm with its street
sign and signal heads, a signal head, two signs on posts, three tree crowns; photo | reconstruction from the same
camera | from 90 degrees | observed vs predicted), `viewer/screenshots/11-instances-real-intersection.png` (start
intersection: span-wire signal heads and trees), `11-instances-real-treeline.png` (t = 29 s), and
`11-instances-fixture-hw4.png` (fixture: trees, street lights with arms, mast-arm traffic lights, signs).

## Limits

- Pose drift is the main failure: in the turn, views 2-3 s apart put the same pole up to 1-2 m apart, more than
  the per-view 2D registration (1 m search) can absorb, so those posts fall back to stock models. Task Q (visual
  pose refinement) should turn most fallbacks into reconstructions.
- Visual hulls are conservative: concavities (between palm crowns, under a canopy) are filled, plates and arms
  seen only face-on or from below are thick. Trunks labelled vegetation are found; trunks hidden by bushes are not.
- Tree lines: crowns are split at the watershed between seeds, so a continuous tree line is drawn as adjacent
  chunks with flat faces where they meet, and woods deeper than the volume are rejected (the voxel layer keeps
  them).
- Monocular keyframe depth is only used for occluders and coarse gating (`--depth-sigma 0.1`); thin posts take the
  depth of what is behind them.
- Colours are the photo's, including its weather and exposure (rainy, grey footage here); no relighting.
- `--video` decodes each instance's clips from frame 0 (see cost above).

## Viewer

Clean mode with `?instances=1` (`src/render/instanceLayer.ts`, hooked in `src/main.ts` where the semantic layer is
built): N3 objects that were reconstructed, rejected or merged lose their stock model, and vegetation voxels inside
reconstructed trees are dropped; fallbacks keep theirs. Points are drawn as camera-facing round splats (one
instanced draw) with a gentle normal shading, the furniture core mesh as a second draw. `?pred=1` paints predicted
points magenta. A "real" mode (Task J) did not exist on main when this was written; the layer lives in Clean mode
behind the flag.
