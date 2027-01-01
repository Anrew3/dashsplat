# Calibration library: one rig prior per vehicle type, learned drive by drive

`calib/library/<key>.json`, code in `pipeline/common/caliblib.py`. Without it every build starts from the
hand-made tables of `pipeline/lite/rig_prior.py` (HW4 lens angles from a Model 3, Model Y mount heights) and pays
for a photometric ground refinement (about 5 min) before `pipeline/lite/refine.py` can start. With
`--vehicle <key>` the rig stage starts from the mean of every accepted drive of that vehicle type, and refine.py
gets priors as tight as the library has earned.

```
python -m pipeline.build <clips> --name x --vehicle modely-hw4-hfexport            # read, and learn on success
python -m pipeline.build <clips> --name x --vehicle modely-hw4-hfexport --no-calib-learn   # read only
python -m pipeline.common.caliblib show [KEY]                  # means, sigmas, provenance
python -m pipeline.common.caliblib merge KEY --rig calib/rig.json [--sync calib/sync.json] [--residual-px X]
python -m pipeline.common.caliblib seed KEY --rig rig.json [--sync sync.json] --profile hw4-modely [--large]
```

## Keys

`<model>-<refresh>-<hw>-<source>`, lower case, refresh optional where there is only one:

| part | values | why it is part of the key |
|---|---|---|
| model | `model3`, `modely`, ... | body, mount positions, mirror / pillar geometry |
| refresh | `highland`, `pre`, `juniper`, none | a facelift moves or replaces cameras |
| hw | `hw3`, `hw4` | sensor, lens, resolution (HW4 front 2896x1876, HW3 1280x960 / 724x470) |
| source | `usb` (TeslaCam SEI), `app` (Tesla app export), `hfexport` (HF dataset) | resolution after export, rolling-shutter readout, and above all the clock: time offsets are only shared between recordings made by the same source |

Entries in the repo: `modely-hw4-hfexport` (seeded from the 60 s refined hf5min window; Task Q accepted it) and
`model3-hw3-app` (seeded from the visual-odometry rig only: Task Q's refinement of that clip was not adopted, so
every sigma is large: 10 cm, 2 deg, 50 ms, 5 % focal). Both are JSON numbers only, no imagery, no location. A new
type is `caliblib seed` from any accepted rig.json, or a first `--vehicle` build with an entry seeded from the
nearest type.

## What is shared per vehicle type, what varies per car

Shared (this is what the library stores, with a mean and a sigma):

* lens model and sizes, intrinsics (f, principal point, k1..k4): same lens design and sensor, a car differs by
  production tolerance (about 0.1 % of f, a pixel of principal point);
* T_ego_cam translation: the mount points are in the body design (a car differs by millimetres to a
  centimetre or two, depending on how the ego origin is defined);
* T_ego_cam rotation: a car differs by its camera assembly tolerance (tenths of a degree) plus a possible
  re-calibration by Tesla service;
* time_offset_s and rs_readout_s: set by the camera firmware and the clock of the exporting source (hence
  the `source` in the key). The offsets of the HF export (back camera -478 ms) are properties of that dataset.

Per car, per drive (never stored, always re-estimated by `refine.py`): the trajectory, the exact roll / pitch of
the car on the road, tyre pressure and load (ego height above the ground), lens contamination, and any camera that
was knocked. The library sigmas are the uncertainty of the *type mean*; a particular car additionally differs by
the between-drive spread, which is tracked separately (`spread` in the file) and is part of every prior.

## File format (`format: "dashsplat-calib-library"`, version 1)

```
{ "key", "description", "profile": "hw4-modely" | "hw3-app" (rig_prior profile for masks), "n_drives",
  "cameras": { "<cam>": {
      "model": "OPENCV" | "OPENCV_FISHEYE", "width", "height",
      "params":      { "names": [fx, fy, cx, cy, k1..k4], "stats": [ STAT x 8 ] },
      "t_ego_cam":   { "translation": [ STAT x 3 ]   // m, ego frame (x forward, y left, z up)
                       "rotvec":      [ STAT x 3 ] }, // rotation vector of R_ego_cam, rad
      "time_offset_s": STAT, "rs_readout_s": STAT, "mask": "mask_<cam>.png" } },
  "provenance": [ { "drive_id", "date", "residual_px", "accepted", ("flagged": {cam: [parameters]}) } ] }
STAT = { "mean", "sigma", "info", "spread", "n" }
```

`sigma` is what a reader uses. `info` is the accumulated precision (so `sigma` can be floored without losing the
information), `spread` the between-drive standard deviation, `n` the number of drives behind the mean.
`provenance` holds a 12-hex hash of the refined rig.json as `drive_id` (no names, no places, no clip paths), the
date, the mean over cameras of the final median reprojection residual (px) and whether it was merged.
Masks are not stored (they are images of the footage); the rig stage builds them with
`rig_prior --no-refine` and keeps their file names.

## Merging (`caliblib.merge`)

Per scalar parameter of each camera (rotation in the tangent space at the library mean, so wrap-around cannot
matter):

1. innovation z = |x - mean| / sqrt(sigma^2 + spread^2 + sigma_x^2), sigma_x = refine.py's own estimate for the
   drive (`refine_q.estimate_sigma` in rig.json, split-half offset sigma in sync.json; 2 cm / 0.3 deg / 5 ms when
   absent);
2. z > 3: the drive is an outlier for this camera. The camera is **not merged at all** (a half-merged camera
   would mix two solutions), and the parameter names are recorded under `flagged` in the provenance line;
3. otherwise Huber weight w = min(1, 1.345 / z), precision update `info += w / (sigma_x^2 + spread^2)`,
   mean = precision-weighted, spread = running RMS of the innovations (the seed spread counts as one drive);
4. `sigma = max(floor, 1 / sqrt(info), spread / sqrt(n))`.

Floors (realistic, never shrunk below): 1 cm translation, 0.1 deg rotation, 1 ms time offset and readout; focal
0.1 % of f, 0.5 px principal point, 1e-3 distortion. A drive hash that was already merged is skipped.

## How the builder uses it

* **rig** (`--vehicle KEY`): `rig_prior --no-refine` (masks only, seconds), then `calib/rig.json` is written from
  the library means (original mask names kept) and copied to `calib/rig_prior.json`, exactly the file layout the
  `rig_prior` path produces. The photometric ground refinement is skipped. An explicit `--rig` still wins.
* **pose_refine**: `calib/prior_sigma.json` (`caliblib.prior_sigma`: 3 x hypot(sigma, spread) per quantity) goes to
  `refine.py --prior-sigma`, which takes the minimum of that and its own defaults: a library entry can only
  tighten the solve (time offset, readout, rotation, position, log f, k1, k2, principal point). With the
  strict floors and a young entry the priors are the refine defaults.
* Soft priors do not hard-limit a correction: with tens of thousands of observations the data can move a
  camera several sigma away from the prior (5 s window: left pillar 8.9 deg from a 1 deg prior). Hard
  limiting is the job of the 3 sigma test in `merge()` below (the camera is flagged, not learned), not of the BA.
* The time offsets of cameras whose library prior is tighter than 15 ms are centred on the library value, not on
  refine.py's coarse yaw-rate estimate (`apply_prior_sigma`).
* **learn**: after refine.py, `caliblib.gate(root)` decides whether the refinement may be learned. It requires
  calib/sync.json + a refine_q rig, no `status: NOT ADOPTED` (the operator's / Task Q's verdict, see
  `pipeline/lite/POSES.md`), every camera's final median reprojection residual <= 2 px with >= 85 % inliers and an RMS
  below the pre-refinement RMS, and split-half offset sigmas <= 10 ms. Only then `merge()` runs; a rejected
  refinement merges nothing (and leaves no trace in the library). `--no-calib-learn` skips the step.

## Refresh

When a type changes (software update that moves the crop, a new hardware refresh, a different export tool) start a
new key by `caliblib seed` rather than merging into the old one. If a camera keeps getting flagged for one
car, that car is not the type: seed a key for it. The library is plain JSON in git; review a merge with
`git diff calib/library`. Commit the learned entries from a build you trust; run with `--no-calib-learn` on
drives you do not.

## Measured

hf5min, window 20-25 s (5 s), stages ingest, rig, pose_refine via the builder, `nice -n 10`, OMP_NUM_THREADS=2, one
shared Mac (load 5-8). Reference = the accepted 60 s refinement the library was seeded from (so this is a
same-car, same-drive test, an optimistic one for the library; a different car of the type would start further out).

| | from scratch (`rig_prior` photometric) | `--vehicle modely-hw4-hfexport` |
|---|---|---|
| rig stage | 10 m 07 s | 5 s (masks only) |
| pose_refine (tracking 45 s included) | ~5 m (4 m 25 s with cached tracks) | 4 m 03 s (BA with centred offsets: 4 m 06 s with cached tracks) |
| rig + pose_refine | ~15 m | ~4 m 10 s, **3.6x** |
| back camera offset error vs reference | 321 ms (sigma 77 ms) | 28 ms (sigma 13 ms) |
| right repeater offset sigma | 12.1 ms | 4.4 ms |
| median reprojection, 6 cameras | 0.7 - 1.6 px | 0.7 - 1.4 px |
| refine gate | rejects (offset sigma back 77 ms, right repeater 12 ms) | rejects (back 13 ms > 10 ms): nothing merged |

Almost all of the saving is the rig stage; the BA itself is not faster (its cost is the observation count, not the
prior), but it converges to a better answer on a short window because the offsets start at the right place.
Both 5 s results are rejected by the gate, which is the intended behaviour: a window this short cannot validate a
rig. Learn from windows of 30 s or more.
