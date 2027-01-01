# Lite path: approximate rig + small-model perception

For footage that arrives without a calibration or SEI metadata (first use: the Hugging Face drive
`cfahlgren1/tesla-fsd-drive-5min`, a Model Y HW4, CC BY 4.0, ingested by `pipeline/ingest/hf_dataset.py`), this
stage writes the inputs the semantics stage (`pipeline/semantics/fuse.py`, `objects.py`) needs: `calib/rig.json`,
N1 semantic masks, sky / road / dyn masks and metric z-depth on the 724x469 grid. Everything runs on a Mac (MPS)
with two small models.

```sh
RS=~/orca/dashsplat-work/hf5min
OMP_NUM_THREADS=2 nice -n 10 .venv/bin/python -m pipeline.lite.rig_prior --root $RS \
    --overlay pipeline/lite/report/rig-overlay.png --overlay-t 10,32,95          # about 5 min
OMP_NUM_THREADS=2 nice -n 10 .venv/bin/python -m pipeline.lite.perceive --root $RS --t0 0 --t1 60 --side-every 2
.venv/bin/python -m pipeline.lite.perceive --root $RS --lane-check                    # front lane width from depth
.venv/bin/python -m pipeline.lite.perceive --root $RS --preview pipeline/lite/report/perceive-30s.png --preview-t 30
```

## rig_prior.py: the rig is approximate

Not a calibration. See the module docstring for the full recipe. In short: equidistant fisheye lenses whose
focal length and k1 reproduce the sensor angles a bundle adjustment found for the same HW4 lenses on a Model 3
(`pipeline/calib/REPORT.md`); Model 3 mount poses raised for the taller Model Y body; masks from temporal median /
standard deviation of moving keyframes (dark rims, the dataset's blacked-out rear plate area, bodywork); then a
photometric refinement on the flat ground of the dead-reckoned trajectory (front: yaw, pitch, height against
itself 6 m later; other lenses: yaw, pitch, roll against the front's view of the same road patch).

Measured on hf5min:

| lens | f (px) | k1 | prior yaw / pitch / roll (deg) | refined | ground NCC prior -> refined |
|---|---:|---:|---|---|---|
| front | 3659 | -0.114 | -0.4 / 0.0 / -0.4, h 1.45 m | -0.06 / -0.17 / -0.4, h 1.49 m | 0.095 -> 0.226 |
| back | 482 | -0.018 | 179.2 / -33.3 / -1.0 | 177.2 / -32.4 / -0.1 | -0.015 -> 0.015 |
| left_pillar | 1046 | -0.085 | 70.3 / -4.1 / 0.1 | 70.0 / -3.0 / 0.0 | 0.007 -> 0.044 |
| right_pillar | 1038 | -0.082 | -68.8 / -4.4 / -0.2 | -69.4 / -4.1 / 0.1 | -0.018 -> 0.022 |
| left_repeater | 1042 | -0.084 | 142.8 / -4.8 / 0.3 | 141.1 / -3.1 / -0.8 | -0.010 -> 0.073 |
| right_repeater | 1041 | -0.080 | -141.8 / -3.1 / 0.4 | -141.6 / -3.5 / -0.2 | 0.020 -> 0.087 |

The front's published focal length is 3638.7 px (research/01), 0.6 % below ours. The cross-camera NCC scores are
low (motion blur on the side lenses at 18-25 m/s, vehicles, a single dead-reckoned trajectory), so the side-lens
refinement moved them by at most 2 deg and should be read as "the prior was not contradicted", not as a fit.
Visual check, `report/rig-overlay.png` (t = 10 s in the left turn, 32 s and 95 s straight): magenta = ego lane
lines at +-1.83 m, orange = next lane lines at +-5.49 m, projected from the trajectory 30 m back to 40 m ahead.
At 32 s and 95 s the front's magenta lines lie on the painted lane lines to within a few pixels at 10-20 m; the
repeaters' magenta lines lie on the dashed / edge lines beside the car; the pillars' orange line follows the
median yellow line and the right curb; the rear lines are 20-40 px (at 1448 px width) wide of the dashes at
15-25 m behind, i.e. the lane is narrower than 3.66 m or the rear yaw is off by about 1 deg.

## perceive.py

SegFormer-B2 Cityscapes (input 1024x664) gives train ids 0-18 directly. Depth Anything V2 Small (798x518) gives
affine-invariant disparity; per frame, scale and shift are fitted (Huber IRLS) to the flat-ground distance of
road pixels computed from the rig and the ego ground plane, then converted to z-depth. Per lens the disparity is
fitted against inverse range or inverse z-depth, whichever had the lower residual on 4 keyframes at t = 20-35 s
(median relative error): front range 1.7 % vs z 2.6 %; pillars range 2-3 % vs z 5 %; right repeater range 2.8 % vs
z 4.0 %; left repeater z 3.1 % vs range 3.7 %; rear z. The 180-degree rear lens fails on its periphery (65 %
error when fitted over the whole lens), so it is fitted within 45 deg of its axis (4-5 %) and its depth kept only
within 60 deg. Dyn instances are connected components of classes 11-18, tracked between consecutive keyframes by
IoU (no motion flag: `moving` and `speed_mps` are null).

Measured on hf5min, t = 0-60 s (526 keyframes per lens; side and rear lenses every 2nd keyframe = 263 each),
batch 1, MPS, `nice -n 10`, `OMP_NUM_THREADS=2`, with other jobs holding the load at 8-40:

| lens | frames | s/frame (wall, incl. I/O) | flat-ground residual median / p90 |
|---|---:|---:|---|
| front | 526 | 0.72 | 1.6 % / 2.7 % |
| back | 263 | 0.56 | 4.7 % / 6.7 % |
| left_pillar | 263 | 0.61 | 2.3 % / 3.2 % |
| right_pillar | 263 | 0.54 | 2.6 % / 3.1 % |
| left_repeater | 263 | 0.55 | 3.9 % / 9.6 % |
| right_repeater | 263 | 0.56 | 3.1 % / 4.1 % |

Model load 11 s; total 1841 frames in about 26 min. The residual is |z - z_ground| / z_ground on the road pixels at
3-30 m that the fit used, so it measures how planar the predicted road is, not independent accuracy. Every frame
had enough ground for its own fit.

Lane-width check (`--lane-check`, independent of the fit pixels' depth values only in that paint is lifted with
the predicted depth): on 36 front keyframes at 15-40 s the nearest lane-paint peaks either side, 6-20 m ahead,
are 3.5 m apart (median; IQR 3.2-3.6 m) against the nominal 3.66 m.

End to end (`pipeline.semantics.fuse --t0 0 --t1 60`, then `objects`): 1841 views, 21.6 M points, 45 s; 186 323
voxels kept (147 k road, 20 k vegetation, 13 k terrain, 2.9 k sidewalk, 2.1 k building, 659 pole, 262 traffic
light, 298 sign), 99 static objects (42 poles, 30 traffic lights, 27 signs). Carving removed 673 k of 859 k
candidates, much more than on the synthetic street: per-frame monocular depth disagrees between views, so rays
from one view pass through another view's surfaces. Preview: `report/fuse-topdown-0-60s.png`.

## ipm_atlas.py: flat-ground ground atlas (reality-ground v1)

```sh
OMP_NUM_THREADS=2 nice -n 10 .venv/bin/python -m pipeline.lite.ipm_atlas --root $RS --t0 0 --t1 60 --refine-pitch \
    --out $RS/scene/ground --preview pipeline/lite/report/atlas-lanes-0-60s.png \
    --crop=-10,-25,90,110 --crop-preview pipeline/lite/report/atlas-lanes-turn-0-20s.png    # about 13 min
```

Inverse perspective mapping of the full-resolution keyframe JPEGs (front 2896 wide) onto the plane z = 0 of the
dead-reckoned trajectory, written as pipeline/groundtex/FORMAT.md tiles with provenance (255 = observed, flat 9x9
height grid) so `pipeline.semantics.lanes` runs on it unchanged (`--preview` runs it and writes
`maps/semantics/lanes.json`). 2 cm tiles within 15 m of the path, 4 cm out to 40 m, coverage taper to 44 m. Per
texel every keyframe view is scored by the pixels per metre of ground in its worst direction (sigma_min of the
ground-to-image Jacobian, so near and top-down views win), front x1.5; a view counts only where its N1 label is
road / sidewalk / terrain (eroded one cell, so vehicles 11-18 and sky are excluded), not in a dyn mask, and its
predicted depth is not much shorter than the flat-ground depth. Valid views are blended with a soft winner-takes-all
(weights exp((score - best) / 0.15), ramped over 0.5 m inside each view's valid region). Per-camera, per-channel
exposure gains come from the median log-RGB difference of camera pairs over shared ground (front fixed; measured:
side and rear lenses R x0.77-0.82, G/B x0.91-0.98). `--refine-pitch`: per front keyframe, the pitch offset that
makes two lane lines 6-30 m ahead parallel on the ground (RANSAC lines through top-hat paint pixels, root of the
slope difference over +-1.5 deg); median-smoothed over 1.5 s; the median is applied to the front lens as a rig
error, the time-varying rest to every lens as body pitch.

Measured on hf5min t = 0-60 s (1841 views): 312 of 526 front keyframes gave a pitch, offset median +0.36 deg
(p10/p90 0.08/0.61; 0.4-0.5 deg at 10-30 s, about 0 while stopped), so the rig's front pitch is about 0.4 deg low.
334 tiles (248 at 2 cm), 3.0 MB WebP, 10 min for the tiles + 26 s exposure + 3.5 min pitch at load 10-20.
Lanes on it: 401 lines (266 dashed, 95 solid, 15 stop lines, 1 crosswalk, 24 road edges); before the pitch
refinement 374 lines with 5 stop lines and no crosswalk. Previews: `report/atlas-lanes-0-60s.png` (whole drive)
and `report/atlas-lanes-turn-0-20s.png` (start intersection and left turn). Straight sections are sharp (dashes,
chevrons, arrows readable). Known defects: in the left turn (t = 5-15 s) the crosswalk and stop-line paint
appears twice along an arc, i.e. the dead-reckoned yaw / position drifts by about 1-2 m through the turn (not
fixable by pitch); the wet road's reflections differ between views, which shows as 1-2 m blocks where adjacent
side-lens keyframes meet next to the car; tall vegetation labelled terrain smears radially at the band's edge.

## Fusion on real (monocular) depth

`pipeline.semantics.fuse --depth-rel-sigma 0.1 --depth-rel-sigma-ground 0.02` (carve only to range x (1 - 2
sigma), misses fade out over the last 2 sigma; ground rays 0.02 because lite depth is fitted to the ground) and
`objects` with its duplicate merging (signs / poles / free lamp heads within 1.5 m, >= 3 views). hf5min t = 0-60 s:

| | building | vegetation | pole | traffic light | sign | road | carved / candidates | objects |
|---|---:|---:|---:|---:|---:|---:|---|---|
| before (R2: exact depth) | 2 052 | 20 323 | 659 | 262 | 298 | 146 932 | 673 k / 859 k | 81: 36 pole, 28 sign, 17 light |
| sigma 0.1, ground 0.1 | 6 305 | 103 086 | 4 623 | 1 126 | 1 561 | 356 699 (2 layers) | 277 k | |
| sigma 0.1, ground 0.02 | 5 460 | 95 966 | 4 362 | 1 126 | 1 518 | 188 278 | 524 k / 859 k | 140: 69 pole, 48 sign, 22 light, 1 street light |
| + `--align-depth` | 5 559 | 98 108 | 4 293 | 1 129 | 1 581 | 188 307 | 523 k | (not used) |

Objects before are `objects` (current code) on R2's map, without merging (`--merge 0 --min-views 1`); on the same
map merging leaves 26 (13 pole, 6 sign, 7 light). Without merging the sigma-0.1 map gives 359 objects (179 poles,
124 signs, 56 lights), so merging removes about 60 %. Vegetation and building surfaces now survive along the
whole drive (`report/fuse-real-topdown.png`, `-zoom.png`, `-oblique.png`), but a pole seen at different depths is a
radial streak 1-3 m long, so 69 poles over 560 m is still too many and positions are good to about 1-2 m.
The fixtures are unchanged with default parameters: `pipeline.semantics.run --truth` on work-fixtures/hw3 gives
129 103 voxels and exactly the scores in pipeline/semantics/REPORT.md; voxels.npz and static.json are identical.
Exported to `$RS/scene/semantics` (335 193 voxels, 4 chunks, 2.7 MB) next to `$RS/scene/ground`.

## Limits

- The rig and the depth scale share one assumption: the road is the flat plane z = 0 of the dead-reckoned ego
  frame. Grades, crowns, braking pitch and speedometer scale error bias both.
- Depth is monocular per frame: no temporal or cross-camera consistency. Far depth (> 30 m) is only loosely
  constrained by a ground fit at 2-45 m; distant trees often fall past 150 m (q <= 1/150) and are written as 0
  (see the pillar and front tiles of `report/perceive-30s.png`).
- Adjacent vehicles of one class merge into one instance; instance ids are only stable between consecutive keyframes.
- Models: SegFormer weights are non-commercial (NVIDIA licence); DA V2 Small is Apache-2.0. See THIRD_PARTY.md.

## HW3 app footage: video only (`pipeline/ingest/video_only.py`, `vo.py`, `rig_prior.py --profile hw3-app`)

Input: four MP4s exported by the Tesla mobile app from an HW3 Model 3 (724x470, 24 fps, about 30 s, H.264, no
SEI, no telemetry). Private footage: only the video streams are decoded, container metadata (including the
QuickTime location tag) is never read, nothing is uploaded, frames stay under `$RS` (outside git).

```sh
RS=~/orca/dashsplat-work/hw3-video1
SRC=<folder with the four MP4s>
py=".venv/bin/python"; export OMP_NUM_THREADS=2
nice -n 10 $py -m pipeline.ingest.video_only --src $SRC --out $RS                       # 6 s, all frames
nice -n 10 $py -m pipeline.lite.rig_prior --root $RS --profile hw3-app --no-refine      # prior rig + masks
nice -n 10 $py -m pipeline.lite.vo --root $RS                                           # ~15 min
nice -n 10 $py -m pipeline.lite.perceive --root $RS --cams front,back,left_repeater,right_repeater
nice -n 10 $py -m pipeline.semantics.fuse --root $RS && $py -m pipeline.semantics.objects --root $RS
```

Camera map (default in `video_only.py`, checked on frames at 1, 10 and 20 s): file `... 2.MP4` = front (hood at
the bottom, double yellow line on the left), `... 3.MP4` = left_repeater (body and mirror on the image left, sees
the yellow line), `...45.MP4` = right_repeater (body and mirror on the image right, curb and houses), `...46.MP4`
= back (strong fisheye, plate frame at the bottom). A car overtaking on the left shows up in back (image right =
ego left) and then the left repeater, so none of the views is mirrored.

Clock. The cameras run at 36 fps and the app keeps 2 of every 3 frames: consecutive frames are alternately
1/36 and 2/36 s apart. Tracked image motion alternates 2.3 : 4.4 px (front, median), the same in all four files,
so frame i is taken at (3 (i // 2) + i % 2) / 36 s. Offsets (from matching each camera's own yaw rate, from
5-point rotations, against the front's; `report/hw3-sync.png`): back +812 ms, left_repeater +54 ms,
right_repeater +62 ms (mean |yaw-rate difference| at the optimum 1.06-1.10 deg/s; the front's yaw rate has
sd 6.4 deg/s). Motion-energy cross-correlation, tried first, is not usable here (+674 / +8 / -912 ms with two
equal peaks for the repeaters).

Rig. Prior from nominal FOVs and horizon rows (`rig_prior.py`, `HW3APP_*`), masks from hand-drawn bodywork
polygons. The VO then sets the front's yaw/pitch from the straight-driving direction (-0.03 / +0.47 deg, prior
0 / +1.1), roll from the road plane (0.05 deg); the height stays at the 1.40 m prior. `vo.py calib` refined the
other lenses against the front VO poses: back f 310 -> 324 px, k1 -0.09, pitch -25.6 deg; left repeater f 520 ->
544 px, k1 -0.36; right repeater f 520 -> 529 px, k1 -0.18; orientation changes <= 0.9 deg. Their median
reprojection stays high (back 4.9 px, repeaters 7.6-8.7 px against 0.69 px for the front), so the repeaters are
not used in the final BA and their depth/fusion contribution should be read as approximate.

VO evidence (`vo/report.json`, `report/hw3-vo-*.png`):
- 289 m in 29.9 s, standstill until 2.3 s, a right turn at 1-5 m/s until ~6 s, then 10-19 m/s. Front BA median
  reprojection 0.69 px (window medians 0.6-0.9 px), 340 s for 14 windows.
- Scale, independently of the camera-height prior: in the bird's-eye road strip built from the poses
  (`hw3-vo-bev.png`, every front frame projected at 7-16 m ahead into path coordinates) the dashed lane line
  repeats every 11.95-12.2 m in all four 80 m segments; the usual US 10 ft + 30 ft pattern is 12.19 m, so the
  scale is within about 2 % if this road uses it. The lane between the dashed line and the double yellow is
  3.55-3.7 m wide (line offsets 1.4 / 4.95 m and 1.5 / 5.2 m).
- Consistency: lane lines, curbs and driveway edges in the strip are single and straight over 280 m; dashes are
  not doubled (a pose error of a few decimetres between frames would smear or double them). On the two straight
  stretches the yaw changes by +0.08 deg over 101 m and -0.86 deg over 73 m. World z stays within -0.43..+0.10 m.
- The future path projected into the front image (`hw3-vo-path-overlay.png`, wheel tracks +-0.8 m in yellow,
  a 3.5 m lane in magenta, ticks every 5 m) follows the lane at 7-19 s.
- Weak segment: 2.3-6 s (pull-away and the slow right turn). Road points 7.5-16 m ahead sit 0.5-1 m off the ego
  plane there (elsewhere |median| < 0.2 m), the yaw has a 4 deg kink at 4.3 s, and 3 keyframe pairs were
  flagged (bit 16 in poses/ego.npz quality_flag). The turn's total of ~65 deg is plausible but not verified.

Things that did not work and why (kept short so nobody repeats them): a free road-plane fit seeded with a wrong
pitch prior converges to a plane tilted 2.7 deg against the motion (the h-normalisation and 15 % inlier gate
lock onto the seed); chaining 2-frame essential-matrix translations biased the path upward by ~7 deg; scipy
`least_squares(x_scale="jac")` accepted no step on this problem; recoverPose once returned a flipped rotation at
pull-away.

Perception and fusion on this clip (all keyframes, every 1 m of VO travel: 240 front + 239 per other lens):
perceive 0.59-0.68 s/frame (MPS, `nice -n 10`), flat-ground residual median front 2.4 %, right repeater 2.3 %,
left repeater 5.3 %, back 7.3 %; `--lane-check` lane width from predicted depth 3.8 m (IQR 3.5-3.9, only 9
frames qualified). `semantics.fuse`: 957 views, 21 s, 78 936 voxels (40 k road, 19 k vegetation, 8.4 k
building, 4.6 k terrain, 4.5 k sidewalk, 563 pole, 158 traffic light, 546 sign; `report/hw3-fused-topdown.png`).
`semantics.objects`: 72 static objects (24 poles, 36 signs, 11 traffic lights, 1 street light); 18 of 24 poles
fuse to a footprint <= 0.75 m (median 0.5 x 0.5 m, i.e. two voxels) across all the frames that saw them, which
needs pose errors well under a metre. `semantics.vehicles`: 164 tracks (65 parked). Lanes were skipped: the
lite IPM atlas (`pipeline/lite/ipm_atlas.py`, Task R3) is not on main.

## Alternative heads and the bake-off

`perceive.py --seg-model segformer|eomt|m2f_vistas` swaps the semantic head. The default is `m2f_vistas` (Mapillary Vistas classes: curb, lane paint, more pole/sign types); its training data is non-commercial, which the owner accepted on 2026-11-25 (dashsplat is non-commercial). Results, licences and the evaluation set are in [research/10-perception-bakeoff.md](../../research/10-perception-bakeoff.md); the scripts are in `pipeline/lite/bakeoff/`.

## splat_fit.py: Gaussian splats of a short window (lite tier)

Photometric 3DGS on MetalSplat (MPS) from these same inputs, written as viewer tiles + `scene/map.json`; also the
GPU tier's fitter (`--device cuda`, gsplat). Results, the DA3 consistency test (`depth_consistency.py`) and the
RunPod plan: [SPLAT.md](SPLAT.md). hf5min t = 20-30 s: 590 k splats, held-out PSNR 24.1 dB (25.1 pose-aligned),
about 15 min and < 4 GB for 10 s of driving.

`perceive.py --seg-model eomt|m2f_vistas` swaps the semantic head (default `segformer`); `m2f_vistas` is eval only because its training-data terms are unresolved. Results, licences and the evaluation set are in [research/10-perception-bakeoff.md](../../research/10-perception-bakeoff.md); the scripts are in `pipeline/lite/bakeoff/`.

## Pose refinement and camera time sync (`refine.py`)

`pipeline/lite/refine.py` replaces dead-reckoned / front-only VO poses with a multi-camera windowed BA and
estimates per-camera clock offsets, readout and rig corrections (originals kept as `poses/ego_dr.npz` /
`ego_vo.npz` and `calib/rig_prior.json`; report in `calib/sync.json`). Method, full-tier design, results on
hf5min and the HW3 clips, and what it does not fix: [POSES.md](POSES.md). Headline: the hf5min back camera's
frames are 472 ms (17 frames) earlier than their `frame_seq_no` says; that is now in `calib/rig.json`.
