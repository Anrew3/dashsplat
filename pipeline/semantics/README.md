# Semantics: voxel fusion, static objects, viewer export

This stage turns per-camera semantic labels, metric depth and ego poses into a map the viewer can draw cleanly:
a sparse grid of labelled voxels (buildings, walls, fences, vegetation, ground, poles, ...), and a list of static
street furniture (poles, traffic lights, signs, street lights) clustered from it. Lanes come from the ground atlas
in a separate step (`lanes.py`, see LANES.md); `export.py` packs everything for the viewer.

```sh
.venv/bin/python pipeline/masks/run_masks.py --cams all              # also writes masks/semantic (N1)
OMP_NUM_THREADS=2 nice -n 10 .venv/bin/python -m pipeline.semantics.fuse --root $RS     # -> maps/semantics/voxels.npz
.venv/bin/python -m pipeline.semantics.objects --root $RS                               # -> maps/semantics/static.json
.venv/bin/python -m pipeline.semantics.export --root $RS --scene $RS/scenes/<name>      # -> <scene>/semantics/
.venv/bin/python -m pytest pipeline/semantics/tests -q                                  # 18 tests, about 25 s
```

Useful options: `fuse --voxel 0.25 --stride 4 --carve-stride 8 --max-depth 60 --min-hits 3 --min-ratio 0.4
--cams front,back --t0 100 --t1 120 --truth truth/voxels_truth.npz --preview out.png`; `objects --truth
truth/static_truth.json --max-arm 10 --merge 1.5 --min-views 3`; `export --chunk 1024`. `fuse` also writes `maps/semantics/fuse.json`
(parameters, counts, timings, and the per-class scores when `--truth` is given). Its counts include `views`
(keyframe views selected), `views_used` (views that gave points), `views_missing_depth` and
`views_missing_semantic` (views skipped for a missing depth .npy or N1 PNG); `run.py` copies the four into
`run.json`.

## Inputs and outputs

All paths are relative to the install root `$RS`; formats N1-N5 are defined in the project plan.

- In: `calib/rig.json`, `poses/ego.npz`, `depth/keyframes.json`, `depth/<cam>/<n>.npy` (z-depth, 724x469),
  `masks/semantic/<cam>/<n>.png` (N1), `masks/dyn/<cam>/<n>.png` (optional; pixels with a track id are ignored).
- N1, written by `pipeline/masks/run_masks.py` next to the existing masks: uint8 Cityscapes train id per pixel,
  255 outside the calibration mask. Keyframes segmented before this change have no semantic mask; re-run
  `run_masks.py --overwrite` for them (fuse skips views without one).
- N2 `maps/semantics/voxels.npz`: `voxel_size`, `origin` (world corner of index 0,0,0), `ijk` (all >= 0),
  `label`, `conf` (winning share of the distance-weighted votes), `n_obs` (number of camera views with a hit),
  `classes` (JSON class table). Only occupied static voxels: no sky, no classes 11-18.
- N3 `maps/semantics/static.json`: one entry per object, base `x, y, z` on the ground, `height`, `yaw`,
  `size [w, d, h]` in the yaw frame, `n_voxels`, `conf` (mean voxel conf). A `traffic_light` is one object per
  mast: base and `height` of the post, `yaw` from the post towards its farthest lamp head, `size` covering post,
  arm and heads, plus `head [x, y, z]` (centre of the farthest head), `arm_length` (post to head, m) and `lamps`
  (centre of every head on the mast). A head with no post within 10 m has `arm_length` 0 and its base under it.
- N5 `<scene>/semantics/`, version 2: `semantics.json` with `voxel: {size, origin, count, chunk_columns,
  chunks: [{origin: [x, y, z], count, file}]}`; the voxels are split into chunks of 1024 x 1024 voxel columns
  (256 m at 0.25 m), one file `voxels-<n>.bin` each, of 8-byte records int16 i, j, k, uint8 label,
  uint8 conf*255 relative to that chunk's own origin (centre = chunk origin + (ijk + 0.5) * size), sorted by
  k, j, i. So a map has no size limit (version 1's single `voxel.origin` + `voxel.file` capped it at int16, 8.19 km
  at 0.25 m; the viewer still reads version 1). Plus copies of `static.json` and `lanes.json` (an empty document
  when the map has none yet).

## Algorithm

`fuse.py`, two passes over the selected keyframes (all cameras, sorted by time, processed in chunks of about 40 m
of travel so memory stays bounded by the number of surface voxels, not the drive length).

1. **Votes.** Every 4th pixel of the depth grid (`--stride`) is kept if its depth is valid and at most 60 m, its
   ray has `r_z >= 0.25` (drops the fisheye periphery, about 75 degrees off axis), it has a label (not 255) and
   it is not in a dynamic-object mask. It is lifted with the z-depth formula `X = r * z / r_z`, moved to the
   world with `T_world_cam` evaluated per image row (rolling shutter), and binned into voxels. Each voxel collects
   per-class votes weighted by `1 / max(z, 5 m)`, a hit count, and the number of views that hit it. Points are
   reduced per view with `np.unique` / `np.bincount` on packed 64-bit keys (19 bits per axis plus 5 class bits);
   there is no per-point Python loop.
2. **Free-space carving.** Candidate voxels are those with at least 3 hits whose vote winner is a static class.
   A sparser ray set (every 8th pixel, `--carve-stride`) is marched from the camera in steps of half a voxel up
   to one voxel short of the measured range; samples that land in a candidate are counted as misses. The lookup
   is a dense int32 window within 60 m of the chunk's ego positions, and for samples outside it (a fisheye ray's
   range is z / r_z, up to 4x the 60 m z cap, and the cameras sit off the ego origin) a binary search in the
   sorted candidate keys, so every candidate a ray crosses gets its miss. Misses are scaled by `(8/4)^2 * 0.5` so they are on
   the same scale as hits (ray density and samples per voxel).
   With uncertain depth (monocular, `--depth-rel-sigma s`, e.g. 0.1 on the lite path) a ray is marched only to
   `range * (1 - 2 s)` and each sample counts `min(1, (range (1 - 2 s) - d) / (2 s range))` of a miss, so views
   whose depths of the same surface disagree by up to about 2 s no longer carve each other's voxels.
   `--depth-rel-sigma-ground` sets it separately for rays that end on road / sidewalk / terrain (lite depth is
   fitted to the flat ground there, so 0.02 keeps the road one layer thick). `--align-depth` additionally rescales
   each view's non-ground depth by the factor in [e^-0.2, e^0.2] that best matches the multi-view consensus map
   (a second vote pass; on hf5min it changed 106 of 1768 views and the voxel counts by < 3 %, so it is off by
   default). Both default to 0 / off, which is the exact behaviour above.
3. **Decision.** Keep a candidate if `hits >= 3` and `hits / (hits + misses) >= 0.4`. Label = vote argmax,
   conf = winning share. Sky (10) and movable classes (11-18) are dropped after the vote, so a parked car never
   turns into a grey block, and a voxel whose votes are mostly sky disappears.

`objects.py`: 26-connected components of the union of pole (5) and traffic sign (7) voxels, also bridging
vertical gaps up to 1 m (thin poles often lose a few voxels). Components are found without a dense grid: the
neighbour pairs come from looking up each voxel's 26 (with the gap rule 98) offset keys in the sorted packed keys,
then `scipy.sparse.csgraph.connected_components`, so memory follows the voxel count (a 3 km x 3 km map with 4000
poles and 2 M ground voxels: whole `extract` 4.9 s, 158 MB traced peak, 418 MB process peak; the old dense box
grid would have needed 12000 x 12000 x 24 cells). Inside a component, xy columns with a vertical run
of at least 1.5 m are trunks; 8-connected trunk columns form one post. A component with two or more posts (poles
joined by a sign gantry, a wire or a mislabelled tree) is split by assigning each voxel to the nearest post in xy.
Each part becomes an object: `sign` if at least 10 % of its voxels are class 7, else `street_light` if taller than
7 m with voxels in its top 40 % reaching more than 1 m from the post, else `pole`. Traffic light voxels (6) are
clustered into lamp heads separately; each head hangs on the nearest pole or street light within 10 m
(`--max-arm`) whose top reaches the head, and that post becomes one `traffic_light` (see N3 above). Base `z` is the
median top of ground voxels (road, sidewalk, terrain) within 2.5 m (KD-tree over the ground voxels' xy), else the
object's lowest voxel. `yaw` points from the post to the head for street lights and traffic lights. For a sign it
is the plate normal, the least-variance eigenvector of the sign voxels' xy, signed towards
`unit(nearest trajectory point - base) - unit(ego heading there)`: a plate across the road faces the way the ego
came from (what the front cameras saw head-on), a plate along the road faces the road. Objects shorter than 1 m
or with fewer than 3 voxels are dropped.
Duplicates from per-view depth disagreement (`--merge 1.5`, `--min-views 3`): signs, poles / street lights and free
lamp heads (no post within reach) closer than 1.5 m to another of their kind are merged (single linkage, the
merged object re-described from the union of voxels), and a part none of whose voxels was hit from at least 3
camera views (`n_obs`) is dropped. The fixtures' objects are unchanged by this (identical static.json).

## Measured

Synthetic analytic street in `tests/synth.py` (flat road / sidewalk / terrain, two facades, 4 posts, a parked car
and a moving car; 1 % depth noise, 1 % label noise). This is a test scene, not the Task A fixture; numbers against
the fixture's truth will be added when it lands.

- Speed and memory, full-size run of the same street (6 cameras: pinhole front + 5 fisheyes, 724x469 depth,
  20 s at 8 m/s, keyframes every 0.5 m = 1926 views, 23.1 M voted points, 540 M carving samples), `nice -n 10`,
  `OMP_NUM_THREADS=2`, on this Mac while other jobs held the load at 12-25: fuse 80 s wall (votes 32 s,
  carving 46 s; 47 s CPU), peak memory 471 MB; 247 530 voxels kept of 418 615 candidates. objects 0.6 s,
  export 0.2 s (voxels.bin 1.9 MB). Before batching, carving took 57 s and peaked at 1.36 GB.
- Objects on that run: all 4 posts, right kinds; xy error <= 0.13 m, heights 6.0 / 6.0 / 2.75 / 8.75 m against
  6.0 / 6.0 / 2.6 (+ plate to 2.9) / 8.5 m; sign yaw -1.52 rad (truth -pi/2), street-light yaw 1.45 rad (truth
  pi/2). Preview: `report/fuse-synth-street.png` (top-down class map and an oblique window).
- Tests (`tests/test_fuse.py`): road in the z = 0 voxel layers (< 0.2 % strays from label noise), facades within
  0.5 m of truth with median conf > 0.9, every pole found; parked and moving cars leave no voxels; 3 % depth
  outliers leave floaters above the road without carving and none with it; all 4 posts found with the right kind,
  xy error < 0.3 m, height within 0.5 m, sign and street-light yaw within 0.3 rad; two poles joined by a sign are
  split; export round-trips voxels, labels and conf.

## Limits

- Labels and depth are trusted per pixel. Label noise at object borders (pole vs building behind it) shows up as
  wrong-label voxels at silhouettes; conf is low there and the viewer can fade them.
- Carving removes voxels that the cameras see through. Thin structures (poles a few cm wide in a 25 cm voxel)
  lose some voxels to grazing rays; on the test street carving removed about a third of pole voxels while every
  pole stayed whole enough to be detected. `--min-ratio` trades floaters against thin-structure recall.
- Surfaces that lie on a voxel boundary (flat ground at z = 0) occupy two layers before carving; carving keeps the
  layer the rays hit first, so the ground is one voxel thick but may sit half a voxel off.
- Static means "not in a dyn mask and not a movable class". Construction cones, bins, or parked trailers that the
  segmenter calls something static become blocks.
- Depth beyond 60 m is ignored, so tall far buildings are only mapped from nearer keyframes.
- A chunk's k index is int16 too, so one chunk can hold 8 km of height; no road gets near it.
- The face of a sign is inferred from the drive direction, not seen: a sign facing away from the ego's approach
  (for the other carriageway) is drawn facing the ego's side.
- Objects are not tracked across drives and a traffic light hung on a span wire (no post) becomes one object at its
  own xy, with z on the ground below it.

## Vehicles

`vehicles.py`: every car, truck, bus, motorcycle, bicycle and person around the ego car as a tracked 3D box
(class, size, heading, speed), from the masks and depth alone, so the lite path (no movers stage, no Apple
Vision, no hand seeds) still gets traffic. Output `maps/semantics/vehicles.json` (all tracks, all classes) and,
with `--scene`, the viewer's `<scene>/objects.json`, so its clean vehicle models drive around.

```sh
OMP_NUM_THREADS=2 nice -n 10 .venv/bin/python -m pipeline.semantics.vehicles --root $RS --scene <scene> \
    [--t0 0 --t1 60] [--preview bev.png --preview-zoom 16.5 19.5] [--overlay front.jpg --overlay-frames 219,648]
.venv/bin/python -m pytest pipeline/semantics/tests/test_vehicles.py -q    # 7 tests; DASHSPLAT_FIXTURES=<dir>
```

`run.py` appends it as the last step when `masks/dyn` or `masks/semantic` exists (`--no-vehicles` to skip).

**Detection** (`detect_view`, vehicles.py:294). Instances are the `masks/dyn` ids (class from the JSON `class` or
`label`), plus 4-connected components of the movable N1 classes (vehicle 13-16, bike 12/17/18, person 11) that no
instance covers, cut where depth jumps by more than 12 % between neighbours. A mask is eroded by one pixel, its
depth kept within [q25 - 1 m, q25 + class length + 1 m], and rescaled towards the ground-contact range
(`contact_scale`, :254: for each mask column whose lowest pixel stands on road / sidewalk / terrain, the ray
meets the ego ground plane; fused with the depth by their errors, 8 % for depth and pixel size x range / camera
height + 4 % for contact). Points 0.15 m to class height + 0.6 m above the plane are kept. A blob longer than
1.6 class lengths + 1 m (a row of parked cars) is cut into car-length pieces along its main axis. Boxes
(`fit_box`, :77) use class priors (car 4.7x1.9x1.5, truck 7.5x2.5x3.2, bus 12x2.55x3.2, motorcycle 2.1x0.8x1.5,
bicycle 1.8x0.6x1.6, person 0.6x0.6x1.75, each with a clamp range): an L-shape search (closeness criterion,
1 degree steps) with a soft prior towards the road axes, the visible faces placed on the points and the far
side from the prior; a box cut off by the image edge, or whose two legs are no longer than a car is wide, lies
along the road. When the points are too noisy (0.05 m + 8 % of range > 0.6 m, i.e. beyond about 7 m on
monocular depth) the box is the prior along the ego heading, pushed behind the visible surface.

**Tracking.** Views within 0.08 s are one time step; duplicates (boxes overlapping by 80 % of their half sizes
plus the depth error) are fused by their covariances (`merge_batch`, :419; 0.15 m + 1.5x the depth error along
the ray, 0.15 m + 1 % of range across, more along the box for cut-off boxes). BEV constant-velocity Kalman filter
(acceleration noise 3 m/s^2 for vehicles), Hungarian matching on the Mahalanobis distance (chi2 < 13.8 and
< 3 m + 5 % of range, groups never mix), confirm after 2 hits, end after 1.5 s unseen (3 s when slower than
1 m/s). Offline (`stitch`, :605): tracks are joined when one starts within 4 s of another's end where its
straight-line motion leads, or when two follow one object at the same time. Each track is RTS-smoothed over
every time step from its first to last detection (state 1 where it had no detection). **Parked**: when the
cameras moved at least 3 m during its life, the bearings (camera -> box centre) must meet at one point
(`static_fit`, :651, chi2 per bearing < 2) and that point is its position: a monocular depth 20 % short makes
a parked car seem to drive at 20 % of the ego's speed, the bearings do not; otherwise its weighted straight-line
speed must be < 0.5 m/s. Parked pieces of one object within 2.5 m are joined (`merge_parked`, :785). Yaw: the
velocity direction above 2 m/s, else the box fits (mod pi) turned to the nearest moving heading, or to the ego
heading for a track that never moves. Size: median of the observed dimensions, else the prior; class by votes.

**Cleanup (task V3)**, measured on the real-vs-render sheet of `hf-p` (HF Model Y, t 20-30 s), where a sideways
Model 3 stood in the road beside the Budget lorry and a second "black truck" followed it:
- *Yaw 0 bug*: beyond about 7 m every box is the prior (no visible faces), so the old heading rule's weights
  `npts x faces` were all 0, `arctan2(0, 0)` gave yaw 0 and "the nearest multiple of pi to the ego heading" kept it:
  every far parked car stood across the road (ego heading 76 deg). Now (`_yaw_from_road`) the heading is the
  **road direction** (`LaneDir`: lane lines within 8 m from `maps/semantics/lanes.json`, signed by the ego path's
  heading at the nearest point; else that heading); moving tracks take its sign from their travel direction and
  the travel direction itself only when **clearly turning** (> 25 deg off the road for >= 1 s, > 3 m/s, within
  25 m); standing ones take confident close box fits (>= 3 with faces within 15 m) only for angled parking
  (25-70 deg off). `--no-road-yaw` restores the old rule (with the weights fixed). `yaw_source` is recorded.
- *Collinear bearings*: a car straight ahead that drives with the ego is seen on one line of sight, so the
  bearing fit called it parked (chi2 tiny) at a point far down that line. Parked-by-bearings now also needs the
  bearings to cross at >= 6 deg (`--min-parallax`) and the fitted point's range within x1.5 of the measured
  (`--max-range-ratio`).
- *Chains*: a young track (< 5 hits) ends after 0.7 s unseen (`--young-age`); association and stitching need
  range continuity (|delta range| <= 5 m + 30 % + 8 m/s x gap: a far car 56 m ahead and the lorry 16 m ahead on the
  same bearing a second later are two objects); stitching never joins pieces that clearly move in opposite
  directions (an oncoming car in front and a follower behind became one U-turning "sedan").
- *Duplicates*: tracks of one group whose boxes overlap in BEV (80 % of the summed half sizes + 0.5 m + 3 % of the
  range along, half that across) at >= 60 % of their common time steps are joined (`merge_overlapping`,
  `--merge-overlap`, 1 = off).
- *Evidence*: a kept track needs >= 5 time steps with a detection (`--min-obs`, was 3) in >= 4 distinct keyframe
  views (`--min-dets`) at >= 2 times.
- *Phantom check by reprojection* (`mask_support`): at every keyframe view where a car/truck/bus box is claimed
  visible (in front, within 50 m, >= 60 % in the image), the share of its projected rectangle covered by vehicle
  pixels (N1 13-16 or masks/dyn); a view supports it at >= 15 %; with >= 3 claimed views and < 30 % supporting,
  the track is dropped. `support: [claimed, supporting]` is recorded.

  hf-p window, mask detector: 133 raw -> 61 tracks / 59 exported before; 138 raw -> 103 after stitching ->
  58 dropped for evidence, 6 phantoms, 2 merges -> 37 tracks (35 vehicles, 1 truck), 22 s. With RF-DETR-Seg (the
  `--demo` detector, venvs/b2): 122 raw -> 75 -> 35 dropped for evidence, 12 phantoms, 1 merge -> **27 tracks, one
  truck** (was 4 trucks, 2 of them "parked" duplicates of the lorry), 154 s. Before / after on the four sheet
  frames: `pipeline/lite/report/v3-tracks-before.png`, `v3-tracks-after.png` (the sideways phantom at 26.1 s and
  the duplicate lorry at 28.1 s are gone; every box sits on a vehicle). Synthetic tests unchanged (5 pass).

**Photo textures** (`vehicle_tex.py`, after `vehicle_id.py` in `--demo`): each exported car / truck / bus gets a
2 x 2 WebP atlas (rear | front over left | right, cells <= 512 px, alpha = observed vehicle pixels) in
`<scene>/vehicles/<id>.webp` and a `texture` entry in objects.json (faces with camera, time, cosine, size in px,
coverage; `paint` = body colour measured beside them). Per face the best keyframe view over all cameras and the
whole track (projected area x cosine x sharpness x coverage, observed time steps only, within 40 m, cos >= 0.5
front/rear, >= 0.3 sides, >= 64 px), rectified by the homography of the face window (face + 20 % at the ends and
above, then cropped to the covered rows and columns, so a box a little off still gets the whole body);
coverage = vehicle pixel and not hidden by nearer depth. An unseen side is the other side mirrored (flagged
`predicted`); front and rear are never invented; the rest is paint. hf-p (RF-DETR tracks): 12 of 27 vehicles
textured (rear 2, front 2, left 7, right 3 observed, 10 mirrored sides), 280 KB in all, 6 s. The Budget lorry's
back (676 px wide in the 28.1 s frame) shows its livery; its sides were only seen at a grazing 0.18 cosine, so
they are paint, measured from the vehicle pixels beside its back (grey-white, not the back's blue).

**Viewer format** (`viewer_objects`, :830, read by `viewer/src/scene/objects.ts`): `{objects: [{id, name,
class, size: [L, W, H], t_first, t_last, track: {t, x, y, z, yaw, state}}]}`, world metres, z = ground under
the box centre, yaw radians, state 0 observed / 1 coasted. No `file`: the name carries a colour word from the
median pixel colour ("white SUV", "grey sedan parked", "black truck"), so `namedPaint` matches and the clean
mode never fetches a splat scan; `vehicleKind` picks the model from `class` (bus, truck -> lorry) and the name
(SUV, sedan). Only cars, trucks and buses are exported (`--all-classes` adds bikes and people, which the viewer
would draw as cars). If the scene has `rsb/index.json`, its `objects` flag is set so the viewer fetches the file.

### Measured

- `tests/synth.py` street (4 cameras, 181x117, 1 % depth noise, `--depth-sigma 0.02`): parked car position error
  0.07 m, yaw 0.0 deg, size +0.2 / +0.1 / -0.05 m (length is the 4.7 m prior); moving car (12 m/s) 0.23 m median
  (0.32 m p90), yaw 0.3 deg, fitted speed 11.95 m/s; 0 ID switches, 0 false tracks. 1.3 s.
- Task A fixtures, 3 parked cars, default options (8 % depth error assumed): hw3 (4 cams, 640 views) median
  position error 0.19 / 0.17 / 0.22 m, yaw 0.0 / 0.2 / 0.2 deg, size -0.27 / +0.20 / +0.05 m, 0 ID switches,
  0 false tracks, 7.2 s; hw4 (6 cams, 960 views) 0.19 / 0.16 / 0.18 m, 0.1 / 0.3 / 0.3 deg, 0 switches, 0 false,
  8.3 s. Before the bearing fit and the joins, the cars broke into 2-3 tracks when the ego passed them (the
  repeaters see them cut off).
- Real Model Y footage (`hf5min`, t 0-60 s, lite masks + Depth-Anything depth, 1841 views with depth):
  6764 detections -> 675 raw tracks -> 301 tracks (250 car, 20 truck, 8 bus, 19 person, 3 bicycle, 1 motorcycle),
  138 parked, 278 exported to objects.json; 212 tracks last >= 1 s and hold 89 % of the detections. 65 s
  (detection 51 s, mostly decoding JPEGs for the colour; `--no-colour` 30 s). No truth here: before the
  bearing test and the tighter gate 16 tracks drove at the ego's pace 9+ m off the road (parked rows seen
  with a biased depth), now 5.
  Previews: `report/vehicles-hf5min-bev.png` (whole window + a zoom at 16.5-19.5 s),
  `report/vehicles-hf5min-front.png` (front keyframes 219 and 648 with the boxes; green observed, orange
  coasted), `report/vehicles-synth-bev.png`.

### Limits

- Monocular depth: beyond about 7 m the box shape is the prior, so headings of slow or parked cars come from the
  road direction, not the car; a turning truck gets a box along the ego heading (frame 219).
- Moving cars inherit the depth scale error (a car 30 m away with 8 % error is placed +-2.4 m along the ray).
- Row-of-parked-cars "conveyor": when cars of a lot drop in and out of detection, successive ones can be chained
  into one track pacing the ego (5 left on hf5min, e.g. id 98 in frame 648).
- Big vehicles near the ego can be followed twice (car and truck pieces of one lorry, frame 219).
- Colours are from overcast, graded footage; most cars come out grey.
- The viewer has no person or bike model; they stay in vehicles.json.
