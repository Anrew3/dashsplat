# HW3 support

HW3 cars have four cameras: front, back, left_repeater, right_repeater, all 1280x960, about 36 fps. There are
no pillar cameras. This file says what works now, what was changed, and what still needs real HW3 footage.

## Status

The safe layer is done: camera discovery, the ingest and runner gates, and the stage camera lists follow the
rig. Nothing downstream of ingest has been run on real HW3 data (none exists here). The calibration, the
724x469 depth/mask grid consumers and the positional six-camera code are listed below and were not touched.
HW4 behaviour is unchanged; `pipeline/common/tests/test_cameras.py` pins every HW4 list, order and constant
to the literal values the stages had before, and checks ingest with six files.

## What changed

- `pipeline/common/cameras.py` (new): `HW4_CAMS`, `HW3_CAMS`, `profile_of(names)`, `cams_from_rig(rig, order)`,
  `ordered`, `active_cams`. The three HW4 orderings that existed (ingest, depth/genfill/road, atlas) are kept
  as separate constants because positional code depends on them.
- `ingest/ingest.py`: `discover_cams` accepts exactly the HW4 six or HW3 four per clip and fails with a clear
  message otherwise (a missing pillar used to crash in `av.open`). The SEI `ver` field is counted per run,
  printed, stored as `sei_versions` in `meta.json`, and unknown versions only warn (`KNOWN_SEI_VERSIONS = {1}`
  is an assumption; nobody has checked other versions). If the front clips carry no SEI at all, ingest stops and
  points at the telemetry-sidecar route (`pipeline/ingest/hf_dataset.py`, parquet adapter). Whether real HW3
  clips carry SEI is unknown.
- `run/raw.py`: the camera gate is derived from `rig.json` (`cams_from_rig`); HW3 inventories record `cams`.
  HW4 inventories are unchanged.
- `run/stages.py`: the road-pose check iterates the rig's cameras in the old order.
- `depth/rscommon.py`: `CAMS` is the HW4 list unless `$RS/calib/rig.json` is an HW3 rig. It is imported by
  run_depth, keyframes, run_masks and render_prod, so they follow. `depth/produce.py` FRONT_SIDES/REAR/ALL are
  filtered by it. `AUTO_MODEL` keeps the repeater choice (a bake-off on HW3 lenses is still to do).
- `groundtex/atlas.py`: the camera list is the HW4 order filtered by the rig.
- `genfill/views.py`: `CAMS` filtered by the rig; the front-is-2x read heuristic now keys on image width
  (>= 2000 px is read at half size), identical for HW4. `genfill/clip.py`: pillar views only if in the rig; the
  real-video aspect comes from the rig front size.
- `viewer/src/scene/rig.ts`: `defaultRig("hw3")` fallback (approximate, uncalibrated). Scene `rig.json` still
  wins and `cameraGeometry` already follows whatever cameras the rig has.

## Needs real footage: backlog (not changed)

Nothing below was touched. Line numbers are from the audit and may drift.

The 724x469 grid (about 60 sites): `movers/removal.py:19`, `movers/model.py:70/222/255`, `movers/parallax.py:72`,
`movers/skin.py:109`, `movers/filter.py:24`, `livemap/geometry.py:11/39/47`, the stitch `v5*`/`v2*` files,
`groundtex/terrain_classes.py:20`, `depth/verify_outputs.py:38`. They assume the grid maps to a 1448x938 or
2896x1876 frame; 1280x960 is 4:3, so the aspect differs.

Positional six-camera code: `livemap/inputs.py:135` (`CAMS[1:5]`), `livemap/build.py:40` (`CAMS[:-1]`),
`livemap/render.py:129`, `poses/offline.py:77` (`ci==6`), many `range(6)` in poses/road/calib,
`genfill/views.py` `held_frames` (column index into `schedule.npz` by the six-name order), the `FOV` table in
`genfill/views.py` (HW4 front 44 degrees; HW3 front and repeater design FOVs are unknown).

Hard asserts and masks: `ibr/pack.py:61/127/129`; `calib/features.py:14/22/103-105` (pillar mask polygons);
`calib/solve.py:81/364`; `calib/deliver.py`; `run/calibration.py` (1448 px normalisation); `run/rig-baseline.json`
(HW4 only); `poses/tracks.py:13-20` and `:112` (width literal); `groundtex/finish_v5.py:356` (frame ids);
`stitch/v2eval.py:344` (per-camera times).

Also open: calibrate an HW3 rig (`pipeline/calib`), choose per-lens depth models for the 1280x960 repeaters,
and confirm which SEI versions HW3 clips carry.

## Video-only footage (Tesla mobile-app exports)

The first real HW3 footage is a 30 s mobile-app export of a Model 3: four 724x470 24 fps MP4s, no SEI, no
telemetry, files started up to 0.8 s apart. It runs through the lite path, not the SEI path:
`pipeline/ingest/video_only.py` (frames, tables, pulldown-aware clock), `pipeline/lite/rig_prior.py --profile
hw3-app` (approximate rig), `pipeline/lite/vo.py` (camera sync, visual odometry, lens refinement),
`pipeline/lite/perceive.py`, then the semantics stages. Results and evidence: `pipeline/lite/README.md`, section
"HW3 app footage". Findings that matter beyond this clip:

- The app keeps 2 of every 3 sensor frames (36 -> 24 fps), so frame times alternate 1/36 and 2/36 s. Any
  stage that assumes `i / 24` misplaces every odd frame by 14 ms.
- The app output is 724x470 for every camera; how it maps the 1280x960 sensor is unknown. The VO-refined lenses
  (front 776 px pinhole assumed, repeaters 529-544 px, back 324 px equidistant) are only valid for this export
  size.
- Without telemetry the metric scale comes from the front camera height (1.40 m prior); on this clip the lane
  dash period confirms it to about 2 %.
