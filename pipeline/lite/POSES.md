# Poses and per-camera time sync (Task Q)

Dead-reckoned (telemetry speed + heading) or front-only VO poses are not good enough for a map: in the hf5min
left turn (t = 5-15 s) the dead-reckoned yaw/position drifts 1-2 m, which doubles the crosswalk and stop line in
the IPM atlas and smears poles into 1-3 m radial streaks. `pipeline/lite/refine.py` refines the 6-DoF ego poses
with all cameras and estimates each camera's clock offset, rolling-shutter readout and small extrinsic /
intrinsic corrections. Same on-disk formats as before: `poses/ego.npz` (original kept as `ego_dr.npz` /
`ego_vo.npz`), `calib/rig.json` (original kept as `rig_prior.json`), plus `calib/sync.json` (the sync report).
Every downstream stage picks the offsets up through `pipeline/common/rig.py` `T_world_cam` (row time).

## Full tier (rented NVIDIA GPU, pipeline/cuda) - the real target

Design, not yet run (pods cost money; the main agent decides):

1. **Initial geometry, all frames.** COLMAP 4.x with a rig definition (6 sensors, `rig_config` with the
   lite rig as the prior, sensor_from_rig refined), SEI / telemetry pose priors (`PosePriorBundleAdjuster`),
   GLOMAP global mapper on all frames of all cameras, GPU BA (Caspar / cuDSS). Fisheyes: OPENCV_FISHEYE or the
   newer tangent-Sampson models. Alternative initialiser for footage without SEI (HW3 app exports):
   MapAnything-apache or DA3-Base run on overlapping windows of 8-16 frames from several cameras with the lite
   poses as conditioning; VGGT only for research comparisons (non-commercial weights).
2. **Time offsets and rolling shutter in BA.** COLMAP has no rolling-shutter / clock model, so export its
   tracks and run this module's model on the GPU host (the same residuals: observation at
   `t_frame + time_offset_s + (v/H - 0.5) rs_readout_s`, pose interpolated on a time-continuous trajectory) -
   either as is (numpy, minutes for a drive) or ported to Ceres / Theseus for all frames instead of keyframes.
   Priors as here: offset 0 +- 20 ms, readout from the rig or ~25 ms +- 10 ms.
3. **Photometric polish inside the splat optimiser.** gsplat 3DGUT (fisheye + rolling shutter via start/end
   viewmats) or 3DGRUT with per-image pose deltas, a per-camera `time_offset_s` and `rs_readout_s` as learnable
   scalars (gradients flow through the start/end pose interpolation), per-camera exposure (PPISP). Photometric
   error is the strongest timing signal on full-resolution frames; colour is never the only cue (wet-road
   reflections), so the geometric BA terms stay in the loss with a small weight.
4. Map-anchored landmarks (K's per-instance reconstructions, building corners, paint dash ends) re-identified
   over the whole drive in every camera, as long-baseline observations in step 2.

Outputs are the same files as the lite tier.

## Lite tier (this Mac): pipeline/lite/refine.py

```sh
RS=~/orca/dashsplat-work/hf5min
OMP_NUM_THREADS=2 nice -n 10 .venv/bin/python -m pipeline.lite.refine --root $RS --t0 0 --t1 60    # tracks,lag,xcam,ba,write
.venv/bin/python -m pipeline.lite.refine --root $RS --t0 0 --t1 60 --steps inject                 # validation
.venv/bin/python -m pipeline.lite.refine --root $RS --t0 0 --t1 60 --steps handoff                # vehicle cross-check
```

See the module docstring for the steps. In short: per-camera KLT tracks on every 2nd frame (decoded from the
source MP4s when only keyframes are on disk), SIFT tracks across adjacent cameras on the keyframes (front ->
pillars ahead in time, pillar <-> repeater, repeater <-> back, linked by union-find; these are the tracks that
tie the cameras' clocks together), then rounds of

* windowed BA over 6-DoF ego knots every 0.125 s (40-knot windows, half overlapping; Levenberg-Marquardt with a
  Schur complement on the points, finite-difference sparse Jacobians) with every camera observed at its own row
  time, the initial trajectory's relative motion as a soft prior, no side slip, near-level attitude and road
  points on the ego ground plane;
* a rig solve over all observations with the poses fixed: per-camera time offset (front = 0), readout,
  rotation, mount position, focal scale, k1/k2 (principal point too for the video-only rig); formal sigmas
  from the Schur complement of J^T J, and a split-half (first / second half of the window) re-solve as an
  empirical check;
* from round 2, static poles from `maps/semantics/static.json` re-identified by projection in every keyframe's
  N1 mask (a single pole run inside a 40 px window), as 1-D (column) observations with the pole position free.

Two more pieces were needed on real data (both found the hard way, kept so nobody repeats them):

* **Coarse sync first.** The hf5min back camera's `frame_seq_no` runs 17 frames ahead of the other five
  (clip_00: back seq 31-2175, the others end at 2157-2158), i.e. its frames are really taken 472 ms earlier
  than their table time. A 472 ms error is far outside a +-20 ms prior and corrupts the first pose round, so
  `coarse` solves offsets with a +-1 s prior on the initial trajectory first and applies only large,
  split-half-consistent ones.
* **The front is the reference and priors are never robustified.** With the front's yaw and principal point
  both free they trade 1:1 (4.5 deg vs 61 px on HW3); with soft-L1 applied to prior rows, mount positions
  wandered by metres. Points seen by a single camera do not tie its clock to the others (a time shift is
  almost a gauge for the camera's own tracks), so the SIFT cross-camera tracks are essential.

* **Keep the height prior loose, flatten at write time.** Holding the path planar inside the BA (z prior
  0.1 m, level 0.5 deg) made hf5min's path 5.7 % shorter than the speedometer (552.6 vs 585.7 m): the
  cameras see a ~3 m rise at t = 15-25 s, and a flat path can only agree with them by shrinking. With the
  default 1 m / 1 deg the length agrees; `write` then removes z and slow roll / pitch for the flat-world lite
  atlas.

Run time on this Mac (nice 10, 2 threads, other jobs running): hf5min 0-60 s, 6 cameras: tracks 4 min
(decoding the MP4s), xcam 8 min, coarse 3 min, 3 rounds 9 min. HW3 30 s, 4 cameras: xcam 4 min, rounds 9 min.

## Results

### hf5min, t = 0-60 s (HW4 Model Y, telemetry dead reckoning as the initial trajectory)

Median reprojection (px, native resolution; front 2896 wide, others 1448), same observations, initial vs
refined poses + rig (`refine/ba.json`): front 5.79 -> 1.46, back 4.18 -> 1.18, left pillar 2.08 -> 0.85, right
pillar 1.92 -> 0.91, left repeater 3.99 -> 1.19, right repeater 3.81 -> 1.51. 105 k KLT points + 10 312
cross-camera SIFT tracks (front 702 observations, pillars 3.6-5.2 k, repeaters 14-18 k, back 19 k), 28 pole
landmarks (14-21 px column RMS: the N1 pole masks are coarse, so they are weak constraints). The refined path
is 584.1 m long against 585.7 m of speedometer (0.3 %), its heading differs by up to 1.7 deg, the turn moved by
about 1.5 m.

Clock offsets vs the front (ms, sigma = hypot(formal, half the even/odd 5 s block split difference)):

| camera | final | round 1 / 2 / 3 | original HW4 calib (Model 3, other car) |
|---|---|---|---|
| back | **-478.0 +- 2.3** (-17 frames = -472.2, then -5.8) | -474.2 / -477.1 / -478.0 | -8.7 |
| left_pillar | -2.5 +- 1.4 | -0.2 / -1.3 / -2.5 | +1.2 |
| right_pillar | -5.3 +- 3.2 | -2.1 / -5.1 / -5.3 | -6.8 |
| left_repeater | -4.8 +- 0.6 | -3.1 / -3.5 / -4.8 | -3.1 |
| right_repeater | +16.9 +- 2.3 | +8.1 / +15.0 / +16.9 | +1.1 |

Read these honestly: the back's whole-frame error is certain (the frame counts say the same). The small
offsets are of the size the HW4 calibration found (a few ms) but are **not** known to +-2 ms: the real-data
injection below misses by 4-26 ms, and the right repeater still moved 2 ms in the last round. Rolling-shutter
readout is not determined on this drive (estimates -31 to +35 ms around priors of 14-18 ms), so do not read
anything into the written `rs_readout_s`.

Injection on hf5min (`refine/inject.json`; +12 ms into left_repeater's frame times, -7 ms into back's):
rig-only re-solve error +26.3 / -4.3 ms; two full rounds from the coarse offsets +14.7 / +9.2 ms. **Fails the
+-2 ms target on real data.** On the synthetic rig (`pipeline/lite/tests/test_refine.py`: three cameras, a
turning and accelerating trajectory, 0.3 px noise) +12.00 / -6.91 ms and the readouts (to 0.05 ms) are
recovered, so the model and solver are right; real-data accuracy is limited by the approximate rig, cameras
that share few points (front <-> pillars: 48-782 verified SIFT matches) and pose / offset trade-offs inside a
window.

Vehicle handoff cross-check (`refine/handoff*.json`; residual clock error of camera B vs A from track jumps
across the viewing ray; median ms (MAD, n)), before / after: left_repeater->back -132 (193, 39) / +6 (155, 62),
right_repeater->back +127 (238, 83) / +25 (381, 66), left_pillar->left_repeater +75 (214, 16) / +64 (217, 48).
It moves towards 0 but its precision is +-20-60 ms (monocular box depth), so it confirms frame-level sync only.

Downstream (`refine/compare.json`, `report/poses-turn-before-after.png`, `report/poses-trajectory-offsets.png`;
same code and parameters before and after, only poses + rig changed):

| | before (dead reckoning, prior rig) | after |
|---|---|---|
| turn crop (-10..90, -25..110 m): stop lines / dashed / solid / crosswalk | 12 / 93 / 23 / 1 | 4 / 95 / 41 / 0 |
| turn crop Laplacian variance (sharpness) | 5.97 | 6.39 |
| lane width (neighbouring parallel lines), median, IQR, sd | 3.61 m, 3.02-4.04, 0.58 | 3.58 m, 3.40-3.74, 0.44 |
| static objects (poles / signs / lights) | 140 (69 / 48 / 22) | 143 (65 / 52 / 23) |
| pole footprint median / p90 | 1.00 / 2.55 m | 1.00 / 2.50 m |
| vehicle tracks (parked) | 301 (138) | 300 (118) |

Fewer stop-line fragments (12 -> 4), longer solid lines and a lane-width IQR that halves say the paint lines up
better, but **the crosswalk arc in the middle of the intersection is still doubled** in the after image, and
pole streaks did not shrink: they are set by per-frame monocular depth (pipeline/lite/README.md), not by the
poses (refined poses with the prior rig, or the refined rig with dead-reckoned poses, give the same footprints
within one voxel).

Not fixed / caveats: the doubled crosswalk arc (needs depth-consistent ground or a photometric atlas alignment
term), small offsets to +-2 ms, readout. The lite atlas assumes the world plane z = 0, so the written poses are
flattened (z = 0, slow roll / pitch removed; the BA saw a ~3 m rise at 15-25 s). Stages that consumed the old
poses (instances, surface, splats) are stale until rerun.

### HW3 app clips (private; previews only in $RS/report/) - not adopted

Initial: the front-only VO (`poses/ego_vo.npz`) and the VO-calibrated rig. The coarse offsets already in the
frame tables (back +812, left +54, right +62 ms) were confirmed (no whole-frame change). Fine offsets on top,
final run: back -6.0 +- 8.0, left repeater -16.7 +- 1.7, right repeater -24.1 +- 0.4 ms, **not converged** (all
three move by -2 to -9 ms per round, a common-mode drift against the front). Median reprojection (px at 724
wide) front 1.35 -> 0.92, back 4.92 -> 0.96, left repeater 7.53 -> 1.47, right repeater 5.93 -> 0.89, with the
repeaters' and back's rotation (2-4 deg), focal, k1/k2 and principal point free: the 7.6-8.7 px repeater
residuals of the VO calibration were mostly rig (lens + orientation), not timing. Readout: back and right
repeater about -25 ms (negative = read bottom to top; the app export may flip these sensors), left repeater
+38 +- 13 ms. An earlier run with the same settings (front orientation fixed) fused 48 -> 46 static objects,
20 -> 16 poles, pole footprint median 0.88 -> 0.75 m.

Why not adopted: the refined trajectory turns **84 deg** at the right turn where the VO says 65 deg (front-only
yaw rates integrate to 60 deg, back 79, repeaters 100-120 deg), it descends 10 m over 290 m before flattening,
and its length is 278 vs 288 m, while the VO's scale is independently confirmed by the dash period (12.2 m).
So `poses/ego.npz` and `calib/rig.json` stay the VO originals; the refinement is kept as
`poses/ego_refined.npz`, `calib/rig_refined.json`, `calib/sync.json` (marked NOT ADOPTED). The likely culprit
is the repeater lens model (free focal + k1/k2 can trade with rotation rate during the slow turn); next step:
fix the repeater focal from the hood / mirror geometry or an HW3 calibration, then re-run.

## Files

* `pipeline/lite/refine.py` - the stage; `pipeline/lite/poses_report.py` - before/after metrics and PNGs;
  `pipeline/lite/tests/test_refine.py` - synthetic offset/readout recovery.
* `$RS/calib/sync.json` - offsets / readout per camera (ms, sigma), rounds, reprojection, landmark counts,
  coarse sync, yaw-rate check, injection and handoff checks; `$RS/refine/` - ba.json, lag.json, xcam.json,
  compare.json, inject.json, handoff*.json, state.npz (knots + rig vector).
