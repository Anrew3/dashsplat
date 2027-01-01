# Gaussian splats from our own inputs: lite (Mac) and full (rented NVIDIA GPU)

`pipeline/lite/splat_fit.py` fits 3D Gaussian splats photometrically to the keyframe photos of a short window of a
drive, using only what the lite path already produced: the approximate rig (`calib/rig.json`), dead-reckoned poses
(`poses/ego.npz`), SegFormer masks (movers, sky) and Depth-Anything-V2-Small metric depth (initial points only).
It writes viewer tiles (`scene/tiles/*.ply`, contract PLY, 50 m tiles, layers `ground` / `scenery`) and
`scene/map.json`, so the viewer's Live mode streams them over the photo ground atlas. The same script is the GPU
tier's fitter: on CUDA it swaps MetalSplat's renderer for gsplat (`--device cuda`, adapter `gsplat_render`).

## Measured on hf5min, t = 20-30 s (straight road, 20 m/s, 200 m), this 16 GB Mac

| | |
|---|---|
| views | 630 keyframes (front 180, five other lenses 90 each), 724x469 virtual pinholes; 553 train, 77 held out (every 8th per lens) |
| gaussians | 731 664 initial (from lite depth) -> 760 286 fitted -> 590 142 exported (390 477 `ground`, 199 665 `scenery`; 3 607 removed from the car's swept volume) |
| output | 62 tiles, 33 MB PLY in `$RS/scene/tiles`, `$RS/scene/map.json`; `$RS/work-splat/{summary.json,splats.npz,fit.log}` |
| fit | 10 000 steps, **0.084 s/step**, 839 s of fitting + 6-21 s loading per (re)start: **about 15 min of compute for 10 s of driving (about 90 s per driving second)** |
| memory peak | process RSS **2.55 GB**, MPS driver **1.30 GB** (the fit itself never caused swap) |
| held-out PSNR (masked: no sky, movers or bodywork) | **24.1 dB** with the raw dead-reckoned pose, **25.1 dB** after a 30-step pose alignment; train 26.7 dB |
| per lens, held out (raw / aligned) | front 23.8 / 24.4, left pillar 21.2 / 22.5, right pillar 24.8 / 25.5, left repeater 24.6 / 25.8, right repeater 25.2 / 26.1, rear 25.5 / 26.9 |
| learned pose corrections | rms 0.97 deg rotation, 3.4 cm translation per view (the rig and dead reckoning are approximate) |
| colour model | side lenses x0.53-0.64 gain + 0.12-0.23 bias against the front, rear x0.79: the lenses' exposures differ a lot |

The guard aborted the run five times (system swap grew by more than 2 GB within 1-10 min, driven by other jobs:
the GPU had 10.4 GB allocated by other processes and up to 9.5 GB of memory was wired); each abort
checkpointed and the run resumed when memory was back above 35 % free. Wall time was therefore about 30 min.

Pictures: `report/splat-heldout.png` (held-out photo vs render from the same camera pose, four lenses),
`report/splat-chase-25s.png` (viewer, Live mode, chase view at t = 25 s), `report/splat-side-25s.png` (orbit 80 deg).
What it looks like: a coherent 3D street — trees are volumes with the right silhouettes against the sky, poles and
signs stand, lane lines, chevrons and arrows are on the road and line up across lenses (no torn shards as with the
per-frame TSDF in `viewer/screenshots/11-surface-real-hf5min.png`). It is soft: fine paint and leaves blur, road
splats far from the path smear radially (needles along viewing rays seen by one lens only), and colour has a
green-grey cast from the overcast, wet scene and the strong side-lens gains. Movers are masked out (no cars).

### Depth for the GPU tier: does pose-conditioned DA3 run here, and is it consistent?

`pipeline/depth/run_depth.py --model da3-large-1.1 --cams front --t0 20 --t1 30` (window of 5 keyframes, 518 px,
rig poses as conditioning) on a shadow `$RS` (`work-splat/da3-rs`, symlinks to the read-only inputs, frame
tables restricted to the keyframe JPEGs): **181 frames, 2.80 s/frame, peak memory footprint 7.6 GB (RSS 3.2 GB)**;
weights 1.64 GB (`depth-anything/DA3-LARGE-1.1` @ 0e109ae; the model card now says apache-2.0, our PORT.md lists
CC BY-NC 4.0 — treat as NC until checked). MapAnything (4.91 GB weights, 9.1 GB MPS at 518 px on the Studio) was
not downloaded: over the 4 GB cap and too big for this machine next to anything else. Six lenses with DA3 would be
about 17 s per keyframe here, about 2 h for 10 s of driving at 1 m keyframes: not a Mac path.

Cross-frame consistency (`pipeline/lite/depth_consistency.py`, front, reference keyframes every 0.5 s at 21-29 s,
points moved with the trajectory into the frames 2/4/6/8 m later, median AbsRel and implied/predicted ratio):

| pixels | source | +2 m | +4 m | +6 m | +8 m |
|---|---|---|---|---|---|
| all static (mostly road) | lite DA-V2 | 0.4 % (1.000) | 0.6 % | 0.9 % | 1.1 % (0.998) |
| all static (mostly road) | DA3 posed | 3.5 % (1.035) | 5.3 % | 7.2 % | 9.3 % (1.092) |
| structures + vegetation, < 40 m | lite DA-V2 | 2.2 % (0.989) | 3.6 % | 6.0 % | 6.6 % (0.934) |
| structures + vegetation, < 40 m | DA3 posed | 5.7 % (0.999), 7 pairs | 2.1 %, 5 pairs | 3.6 %, 3 pairs | 7.6 % (1.065), 3 pairs |

The lite road numbers are consistent by construction (each frame is scaled to the flat ground). DA3's ratio grows
with distance moved (1.035 -> 1.092): its scale disagrees with the dead-reckoned motion by about 1 % per metre of
baseline (road height ratio 0.91 in its own check), and it places roadside structures much farther (median 85 m vs
54 m on a front frame at 25 s), leaving few structure pixels under 40 m to compare. So on this footage, with an
approximate rig and dead-reckoned poses, DA3 is **not** measurably more cross-frame consistent than the
ground-scaled DA-V2; its multi-view consistency depends on good poses, which is what the GPU tier must bring first.
The splats sidestep the question: they only use depth to start, and the photometric fit over 553 views (plus pose
corrections) is what makes them consistent.

## Quality pass (task V1): what limits the lite splats, and what helped

**One protocol for every number below** (`pipeline/lite/splat_eval.py`): the 77 held-out keyframes (every 8th
per lens), rendered from the *exported* `splats.npz` with the raw dead-reckoned pose (what the viewer has) on the
724x469 pinholes, against the photo; PSNR raw, PSNR after a per-image affine colour fit ("fit", Task T's number:
the baseline reproduces T's 22.67 dB exactly) and masked SSIM of the fitted render. LPIPS: no weights offline.
The fitter's own "held" PSNR (25.0 dB in the table above) is not comparable: it scores in the photo-side colour
space, where the side lenses' 0.5-0.6 gain shrinks the error, and with test-time pose alignment.

Diagnosis (hf5min 20-30 s, worker P's fit, evidence in parentheses), ranked by what it costs:
1. **The model does not even reproduce its training views** (raw pose 23.6 dB fit, 23.8 with each view's own
   learned pose; structures 18.9 dB, vegetation 20.4, road 27.6): the residual is mostly trees / poles and blur,
   not generalisation. Longer schedules barely help it (below).
2. **Photo-side lens colour model**: side photos are mapped by x0.5-0.64 + 0.12-0.23 into the front's space before
   the loss, which halves the side lenses' residual and lets their content stay soft (left pillar 19.8 dB).
3. **Ground as thick fuzz**: road gaussians are blobs, not discs (< 1 % have an axis ratio above 10, so the
   "needles" are not the problem), held-out road 25.7 vs 27.6 dB on training views; from a chase camera the road
   is mottled with dark blobs (`report/v1-chase.png`, left).
4. **Rig error per lens**: the learned per-view corrections have a lens-wide mean of 0.5-1.5 deg (right pillar
   0.8 / -1.2 deg); applying each lens's training-view mean to its held-out views gains only +0.15 dB.
5. Colour cast: the render's road matches the front photo's road to 1-3 % (0.41, 0.51, 0.45 vs 0.41, 0.52,
   0.46): the green-grey is the camera's own, which the viewer's Natural grade neutralises; splat colours stay in
   the front lens's space so that grade (tuned on it) stays right. Exposure flicker per frame is 1-4 % (rear up to
   17 % on two frames), not a main cost.

A/B (5 000 steps each unless noted, same protocol; fit PSNR / SSIM / raw PSNR):

| run | change | fit dB | SSIM | raw dB | kept? |
|---|---|---|---|---|---|
| P (main) | v0, 10 000 steps | 22.67 | 0.778 | 21.53 | baseline |
| a0 | v0, 5 000 steps | 22.26 | 0.774 | 21.25 | |
| a1 | `--colour render`: lens gain / bias on the render (splat part), not on the photo | 22.70 | 0.777 | 21.09 | yes |
| a2 | a1 + densify bar re-taken each round (1.47 M gaussians) | 21.90 | 0.766 | 20.17 | no: overfits |
| a4 | a1 + anisotropy cap 10:1 | 22.70 | 0.778 | 21.08 | no: neutral |
| a5 | a1 + hi-res crops (front 1448 px from the 2896 JPEG, sides native) on 50 % of steps | 22.50 | 0.774 | 20.84 | no |
| a6 | a1 + opacity penalty 0.01 | 22.73 | 0.778 | 21.07 | yes (small) |
| a7 | a6-like + colour lr x4 | 22.59 | 0.776 | 20.43 | no |
| f1 | a6, 20 000 steps | 22.77 | 0.778 | 20.57 | no: = 5 k |
| **g1** | **a6 + `--ground-flat 1`: road / sidewalk gaussians stay within 20 cm of the path height and flat (vertical sigma <= 3 cm)** | **22.98** | **0.780** | **21.51** | **yes (new default)** |
| a3 | soft DA-V2 depth prior (relative L1, own render pass) | diverged | | | no: NaN within 500 steps in three formulations; open |

Per lens, P -> g1 (fit dB): front 24.11 -> 24.28, left pillar 19.84 -> 20.33, right pillar 20.31 -> 20.35, left
repeater 20.61 -> 20.95, right repeater 21.73 -> 21.91, rear 27.97 -> 28.74; road 25.73 -> 26.31, structures
18.53 -> 18.64, vegetation 19.82 -> 20.10. Raw (no colour fit) 21.53 -> 21.51. g1: 942 k fitted, 700 k exported,
39 MB of tiles, 0.16-0.19 s/step on the shared machine (the ground prior about doubles the step: it touches every
ground row each step), so 5 000 steps cost about what 10 000 did; RSS 2.9 GB, MPS 1.4 GB.

Pictures (before = P's fit, after = g1, same pose, no colour fit): `report/v1-heldout.png` (held-out photos:
crisper lane paint and chevrons on the side lenses, cleaner rear) and `report/v1-chase.png` (8 m behind / 3.5 m
above the car and a 45 deg orbit at 22 / 25 / 28 s: the road's dark blobs are mostly gone, markings are
continuous). Still soft: trees, the near road in the repeaters (dashes 2-6 m to the side are not reconstructed in
either fit), fine paint at distance.

New defaults (also what `pipeline.build` / `--demo` runs, with `--steps 5000` for the lite tier; V7 makes it auto, 5 000-10 000): `--colour render
--opacity-reg 0.01 --ground-flat 1` (V4 adds `--pose-refine 0 --sync 1`, see "Underfit diagnosis"). v0 is `--colour photo --opacity-reg 0 --ground-flat 0 --steps 10000`.
Options kept for the GPU tier, off here: `--hires 2` (crops of the 2x pinhole), `--densify quantile`,
`--aniso`, `--depth-w` (experimental). `splat_compare.py` writes the before / after sheets.

What would move it further (not done): the ground as a height-field layer initialised from T's 3D photo atlas,
a working depth prior, per-lens rig correction fed back into `calib/rig.json`, and more views (every frame
rather than 1 m keyframes) for the side lenses, which are where held-out PSNR is lowest.

## Underfit diagnosis (task V4): why the fitter does not reproduce its own training views

V1 found the model scores only 23.6-23.8 dB (affine-fit PSNR) on its own *training* views and read that as
"the training views are mutually inconsistent". V4 tested six hypotheses with cheap, decisive runs. Every number
is `splat_eval` (fit PSNR, raw pose, black background; `--split train` = every 8th training view, diagnostics);
3 000-step fits, one at a time, `nice -n 10`, on hf-p's photos / masks / depth for t = 20-30 s unless noted.
Run folders: `../dashsplat-work/v4-work/runs/<name>/{fit.log,held.json,train.json}`.

**Answer: the views are not inconsistent, the fitter's poses are.** Three findings, two of them bugs:

1. **The per-view pose correction (`--pose-refine 1`, v0) was the main cause, and it was a
   bug.** On a stationary window (hf5min 43-60 s; the car stands still from 46 s, so every view of a lens has
   the same pose) the photos of one lens agree with each other to **38-42 dB** (photo vs photo, same
   pipeline), but the fit reproduced its training views at only **24.9 dB**. The learned corrections of views
   that share one pose had spread by 0.1-0.3 deg (2-5 px on the front pinhole), so the gaussians fitted a blurred
   average (render sharpness, mean |Laplacian|, 5x below the photo) shifted 1.5-3.3 px from the raw pose. The
   cause is dense `torch.optim.Adam` over the (n_views, 6) correction tensor: a view is drawn about once every
   600 steps, and after its one gradient Adam keeps moving that row on its stale first moment. The result is a
   normalised step of about 30 x lr per draw, whatever the gradient's size, so the rows random-walk.
   **Pose refine off: stationary training views 24.9 -> 27.1 dB, held 25.3 -> 28.0 dB.**
   On the moving window the gain is smaller but real: held 23.18 -> 23.34 dB, SSIM 0.777 -> 0.798, training
   views 23.77 -> 24.17. Now the default (`--pose-refine 0`; also 11 % faster per step: 0.089 vs 0.100 s). Fixing the optimiser
   instead (`--view-opt row`: an Adam that steps only the drawn row, plus a per-lens rotation) did not pay:
   the per-lens rotation is unconstrained and drifted to 3.5 deg on the left repeater, so held-out fell to 22.74.
   The option is kept off.
2. **`splat_fit` ignored the rig's clock offsets (bug).** The pose of each frame was taken at the frame time,
   not at `t + time_offset_s` as `rig.py row_time` defines it. On hf5min the refined rig (task Q) has the back
   camera **478 ms** late, which is 9.5 m at 20 m/s. V1's setup (hf-p) used the old rig with zero offsets, so
   it carried that error in the data. Now `view_pose()` applies the offset in `splat_fit`, `splat_eval` and
   `splat_depth`. With the refined rig, poses and sync (root `v4-work/ref`: hf-p's inputs plus hf5min's
   `calib/` and `poses/`): **held 22.71 -> 23.18 dB** (back +1.1, repeaters +0.8, pillars +0.6, front -0.2),
   training views 23.34 -> 23.77.
3. **What remains is representation, not inconsistency.** The fitter itself is sound. An oracle run
   (every keyframe replaced by a render of V1's g1 model from the same pose, so the views are consistent by
   construction) reaches 29.95 dB on its training views and 29.28 dB held out in 3 000 steps. Even with
   consistent poses, though, real photos stop at 27-28 dB when stationary and 24.2 dB when moving. The error is
   (base fit, training views) in vegetation (58 % of the squared error, 19 dB), photo edges (19 % of pixels, 50 % of the error) and a
   4 px band at the sky boundary (1.7 % of pixels, 19 % of the error at 12 dB; part of that is the black
   evaluation background behind mixed tree / sky pixels). More capacity does not help: 1 M gaussians on the
   stationary window give +0.1 dB at the raw pose.

Hypotheses (training-view fit dB unless noted; base = v0 recipe, 3 000 steps, 23.34 train / 22.71 held):

| | test | result | verdict |
|---|---|---|---|
| H1 rolling shutter | learned per-lens readout (+ clock residual), first-order RS on the gaussians (`--rs learn`, `rs_means`) | front only +0.14; all lenses +0.02 train, -0.03 held; readouts stay at 18-21 ms | **rejected**: the stationary window underfits just as badly, so motion is not the cause |
| H2 fisheye -> pinhole | photo -> grid -> pinhole -> grid round trip | 41 (front), 38-40 (sides), 48 dB (rear) | **rejected** as a cause of underfit (the pinholes cover only 53 % (rear) - 76 % of each lens's pixels, which loses field of view, not consistency) |
| H3 extrinsic / timing | refined rig + poses + clock sync | +0.43 train, +0.47 held | **confirmed** for timing (bug 2); per-view corrections were harmful (bug 1) |
| H4 exposure | per-frame log gain (`--exposure view`) | 0.00 train, -0.02 held; gain rms 4 % | rejected |
| H5 view dependence | SH degree 1 | fitter's own training PSNR +0.2 dB; exported DC-only -0.4 | rejected (and the viewer is DC only) |
| H6 fitter bug | synthetic hw4 fixture with exact poses: 24.4 train / 24.3 held. Inconclusive: the fixture's frames are half-grid, q82 JPEGs with 1 % label noise. Oracle (above): 29.95 | | **confirmed** as the per-view pose optimiser (bug 1); the rasteriser and loss are fine |
| single lens | front only, moving | front 24.79 vs 24.30 with all lenses | cross-lens conflict costs about 0.5 dB |

**Free-space consistency and near-field rule** (requested after the HW3 demo showed smoky floaters in front of
the front camera): `--free-space w` counts, for each training view, gaussians whose centre is in front of the
view's DA-V2 depth by more than max(1 m, 15 %) (or over sky). It penalises the opacity of the current view's
violators and prunes gaussians that violate in more than half of 3 or more observations. `--near-r 1.5` prunes non-ground
gaussians within 1.5 m of any camera centre's track. On hf5min 20-30 s with pose refine off: held 23.34 ->
**22.87** (front 24.13 -> 23.95, right pillar 20.79 -> 18.87, left repeater 22.02 -> 22.19, right repeater
22.81 -> 22.28, rear 29.10 -> 28.75; road 26.8 -> 25.5, structures 18.95 -> 19.29). The run pruned 300 k of
914 k gaussians, because DA-V2's per-frame depth is not consistent enough to act as a hard free-space oracle
(the road suffers most). **Kept off.** hf5min has no front-camera floaters to remove (front SSIM unchanged at
0.814), so the HW3 failure needs testing on that clip. If it is used, try `--near-r` alone first; it is cheap
and does not depend on depth.

**Result with the new defaults** (5 000 steps, the lite tier's setting; root `v4-work/ref`, same 77 held-out
keyframes and protocol as V1's g1):

| | held fit dB | SSIM | raw dB | road / side / struct / veg | own training views (fit dB) |
|---|---|---|---|---|---|
| V1 g1 (hf-p rig and poses, pose refine on) | 22.98 | 0.780 | 21.51 | 26.31 / 22.11 / 18.64 / 20.10 | 23.84 |
| **V4** (refined rig and poses, clock sync, pose refine off) | **23.98** | **0.815** | **22.45** | 27.27 / 24.51 / 19.60 / 20.94 | 24.92 |

Per lens, held out (fit dB, g1 -> V4): front 24.28 -> 24.76, left pillar 20.33 -> 21.14, right pillar 20.35 ->
21.73, left repeater 20.95 -> 22.39, right repeater 21.91 -> 23.71, rear 28.74 -> 29.34. The fit has 940 k
gaussians, 726 k of them exported, and runs at 0.17 s/step on the shared machine (about 14 min). Peak memory: RSS 2.9 GB, MPS 2.3 GB.
The swap guard stopped it once at step 1194 because other jobs were swapping; it resumed with `--resume 1`.
About +0.5 dB comes from the poses and sync (bug 2) and about +0.2 dB plus most of the SSIM gain from turning
pose refine off (bug 1). The rest is the longer schedule of a fit whose views now agree. Visibly: the fence along
the right repeater, lane dashes and the speed sign come out where g1 was smeared.

Sheets: `report/v4-heldout.png` (held-out photo | V1 g1 | V4, same keyframes, each model rendered with the
poses it was fitted with) and `report/v4-chase.png`.

New defaults: `--pose-refine 0 --sync 1`, plus V1's `--colour render --opacity-reg 0.01 --ground-flat 1`. These
options are tested but off: `--rs learn|fixed` (`--rs-init`), `--exposure view`, `--sh 1`, `--view-opt row`,
`--free-space`, `--near-r`. `splat_eval --rs <summary.json>` renders with a fit's learned rolling shutter, and
`splat_compare --root-before` renders the 'before' fit with its own poses. The depth-prior NaN was not
revisited.

What would move it further: the remaining gap is representation of vegetation and edges at 724x469 (oracle
30 dB vs 24 dB real). Options are a sky-coloured background in training and evaluation for mixed sky-boundary
pixels, anti-aliased (mip) rendering for thin poles and wires, and, for the moving case, more views of each
surface (every frame rather than 1 m keyframes). Feeding the per-lens rotation back into the rig is a job for
task Q's bundle adjustment, not the photometric fit (the fit's per-lens rotation is not observable enough here).

## V7: the dark blob behind the car, eval protocol v2, re-tests on the fixed baseline

Same window, root `v7-work/ref` (= V4's), one fit at a time, `nice -n 10`; runs in
`../dashsplat-work/v7-work/runs/<name>/{fit.log,held.json}` (`run.sh` resumes swap-guard aborts by itself).

**1. The dark blob on the road 2-4 m behind the car** (V4 `report/v4-chase.png`, t = 22 s chase and orbit) was a
**hole**, not dark paint: the chase renders on black and the road layer there was transparent. Source: the rear
camera's keyframe at 22.44 s (frame 789). SegFormer labelled 161 k of its pixels on the wet road (which reflects
the overcast sky) as **sky**. splat_fit supervises sky pixels as "transparent" (random background), so that
one view carved the road away along its rays. Not bodywork, not the plate mask: every other back view and the
front views see that patch as plain road. Fix at the source, in the masks (`splat_fit.sky_split`, option
`--sky-min-elev`, default -2 deg): a sky label on a pixel whose world ray points more than 2 deg below the
horizon is a mislabel. It becomes "unknown" (neither sky nor a valid photo pixel). Across the window only rear
views have such pixels (25 of 90; frame 789 is the only large one). Dark low-alpha pixels near the path in the
t = 22 s chase / orbit: 2 086 / 1 765 -> 0 / 0. Sheet: `report/v7-blob-chase.png` (V4 | sky fix, same
settings otherwise; held-out scores -0.15 dB, within run-to-run noise: V4's run was resumed once, which changes
its random sequence).

**2. Eval protocol v2** (`splat_eval --sky <sky.json>`; the sky comes from `pipeline/lite/sky.py` over the same
window, `v7-work/sky-20-30/`). Protocol v1 renders on black, so a correct half-transparent leaf at the sky
boundary is scored against a bright photo pixel. v2 keeps `all` = v1 (so history stays comparable) and adds
`all_v2` (the render composited over the measured sky along each pixel's world ray, then the same affine fit and
valid pixels) and `all_band` (black background, a 4 px band next to the sky mask excluded). V4's final fit:
v1 **23.98** / SSIM 0.815 -> v2 **25.06** / 0.822 (band: 24.95). Most of the gain is in structures
(19.6 -> 21.3) and vegetation (20.9 -> 22.9), i.e. the tree and pole silhouettes against the sky. Use v2 from
now on, and quote v1 next to it.

**3. Re-tests** (5 000 steps unless noted, all with the sky fix; held-out, 77 views):

| run | change | v1 fit dB | v1 SSIM | v1 raw | **v2 fit dB** | v2 SSIM | band dB | road / struct / veg (v1) | kept? |
|---|---|---|---|---|---|---|---|---|---|
| V4 final5k | V4 defaults, no sky fix | 23.98 | 0.815 | 22.45 | 25.06 | 0.822 | 24.95 | 27.27 / 19.60 / 20.94 | before |
| skyfix | + sky fix | 23.83 | 0.812 | 22.32 | 24.95 | 0.819 | 24.76 | 27.09 / 19.43 / 20.91 | yes (base) |
| hires2 | `--hires 2` (front 1448 px from the 2896 JPEG, sides native 1448x938, on 50 % of steps) | 23.48 | 0.802 | 21.92 | 24.54 | 0.808 | 24.41 | 26.94 / 19.11 / 20.33 | no (-0.4) |
| dens08 | densify bar at the 80th percentile, max 1.5 M | 23.66 | 0.810 | 22.12 | 24.78 | 0.816 | 24.59 | 26.98 / 19.50 / 20.60 | no (-0.2) |
| **steps10k** | **10 000 steps** | **24.31** | **0.830** | **22.67** | **25.60** | **0.838** | **25.25** | 27.03 / 20.26 / 21.57 | **yes** |
| gflat3 | ground prior x3 | 23.86 | 0.813 | 22.30 | 25.05 | 0.820 | 24.85 | 27.17 / 19.58 / 20.79 | no (neutral, 30 % slower) |

Not re-run: SH degree 1. The viewer and the export are DC only, and V4 measured the exported DC of an SH-1 fit at
-0.4 dB, so a fitter gain cannot reach the viewer. Ground prior 0.3 and 20 000 steps were also skipped (compute
budget; the gflat3 result says the prior's strength is not the lever). V1 rejected the longer schedule (f1, 20 k =
5 k) while the pose optimiser drifted. With views that agree, 10 k gains **+0.5 dB v1 / +0.65 dB v2** and SSIM
+0.02 over 5 k. Every lens gains (v2 fit: front 26.41, left pillar 23.41, right pillar 23.13, left repeater
24.36, right repeater 25.27, rear 30.21), and so do structures and vegetation. Hi-res crops and more
densification still lose at this resolution and count of views.

Sheets: `report/v7-heldout.png` and `report/v7-chase.png` (V4 final5k | V7 = sky fix + 10 k steps). The blob is
gone and poles and trees are sharper. Open: on one held-out rear view (24.9 s) the 10 k fit shows light / dark
smudges in the first metre behind the bumper (ground gaussians that only near-field rear views constrain; that
view -1.9 dB, rear-lens mean unchanged).

**New defaults** (`splat_fit` and `pipeline.build`, `--demo` included): `--sky-min-elev -2`, and `--steps 0` =
auto: 18 x the window's training views, clipped to 5 000-10 000 (hf5min 20-30 s: 553 views -> 10 000; a
sparse window keeps 5 000). The build now passes `--max-points 1000000` explicitly; before, the flag sat inside
a comment, so the default of 1 M applied anyway. Cost: 10 000 steps at 0.16 s/step is about 27 min per 10 s window
with 553 views (about 160 s of compute per driving second), twice the 5 k setting.

**DEMO-B (`demo-hf60`, hf5min 0-60 s, six 10 s windows) re-run with these defaults** (`pipeline.build ... --resume
--stages splats`, then `viewer/tools/demo.ts`). Auto steps: 5 100 / 10 000 / 10 000 / 10 000 / 5 000 / 5 000 (282 /
672 / 948 / 660 / 150 / 54 training views). The splat stage took 1 h 59 min wall, including two swap-guard pauses
(it was 1 h 00 min before). The fitter's own held-out PSNR per window (its colour space, not splat_eval):
21.96 -> 22.88, 23.47 -> 25.02, 23.38 -> 25.07, nan -> nan (w03: a held-out view without valid pixels;
pre-existing), 23.62 -> 24.92, 25.94 -> 32.31. The first build ran from another branch, so this
before / after also contains whatever else differed there. Sheet: `report/v7-demoB-compare.png` (front photo |
before | after, the demo's own compare keyframes): smoother road with fewer smears and haze streaks, lane
markings and the traffic-light gantry crisper; trees are still smoky.

## V13: smoky streaks and dark soot against the sky (multi-window builds)

Evidence: demo-hf60 `scene/demo/compare/sheet.jpg` (6 lenses): smoke in the sky and tree tops (front, pillars,
repeaters, back) and a grey-teal veil. Work dir `../dashsplat-work/v13-work` (hf5min 20-30 s = V7's steps10k copy;
demo-hf60 windows w00-w05).

**Cause: overlapping windows, not one window's splats.** A build fits 10 s windows and every window exported all it
reconstructed, including its fringe: what its front lens saw 100 m ahead, its rear lens behind, its side lenses at
the ends, from few views and far away (big, semi-transparent, grey). The viewer draws every window at once, so the
next window's fringe lies over this window's good reconstruction. Proof: MetalSplat renders of demo-hf60 from the
front pose at 17.2 s: window w01 alone is clean, the union shows the smoke plume over the palms, and w02 alone (20-30
s) draws it. Every V1-V7 measurement fitted one window, so the protocol never saw it.

Hypotheses tested and rejected (hf5min 20-30 s, one window, per-gaussian evidence = blending weight summed over sky /
valid pixels of all 553 training keyframes, rendered over each lens's whole field (`splat_eval --wide 2`), one
backward pass per view): culling gaussians the training views mostly see against sky (230-9 600), near-camera ones
(2 800-5 900), upper-hemisphere low-evidence (13 000) or oversized needles (2 400), or beyond 35 / 60 m: each costs
0.1-0.3 dB (beyond 35 m: -1.4 dB without the backdrop) and none lowers the sky error. The backdrop is not involved
(`?layers=sky`: same smoke).

**Fix: window ownership** (`pipeline/lite/splat_cull.py`, rule `own`, default in `pipeline.build` for every
multi-window build; export only, seconds per window): a gaussian belongs to the window in which the car passes
closest to it; a window drops what the car passes before its start / after its end when its own stretch of path
is > 0.5 m farther from it (so a car standing still keeps its splats) and a neighbouring window exists.
`splats_fit.npz` keeps the fit's export so the cull can be re-run.

Measured on demo-hf60's held-out keyframes in 20-30 s (77 views, all lenses; the scene the viewer streams = all six
windows; sky = `scene/sky.json`). `sky` = pixels the masks call sky 2 deg or more above the horizon, rendered over
the lens's whole field (`--wide 2`): mean splat opacity there (0 = clear sky) and the composite's PSNR.

| splats | v1 fit dB | v2 fit dB | SSIM | sky opacity (wide) | sky dB (wide) | v2 struct / veg (wide) |
|---|---:|---:|---:|---:|---:|---:|
| all windows (before) | 23.01 | 23.32 | 0.810 | 0.46 | 16.96 | 17.17 / 18.84 |
| **all windows, ownership cull (V13)** | **25.05** | **26.15** | **0.850** | **0.20** | **20.49** | 17.53 / 21.83 |
| window w02 alone (reference) | 25.51 | 27.00 | 0.864 | 0.19 | 21.07 | 17.83 / 22.78 |

The cull recovers 2.0 of the 2.5 dB the neighbours cost. Viewer compare (12 photo / render pairs, regions from the
photo's own masks, eroded 15 px): sky mean abs error 0.121 -> 0.066, sky pixels >= 0.15 darker than the photo 28 %
-> 7 %, vegetation 0.099 -> 0.089, road unchanged (0.056).

**Colour.** With the smoke gone the render matches the photos: mean bias render - photo over the 12 pairs is
road (0.00, -0.01, +0.03), vegetation (+0.01, 0.00, +0.02), sky (0.00, -0.06, -0.03); front lens road within 0.02.
The "green-grey cast" was the grey-teal veil. Remaining per-lens offsets are camera differences the fitter already
learns (left pillar R +0.08 = its fitted bias -0.079): the export keeps the front lens as the colour reference, the
same reference as the backdrop (levelled to the front lens) and the atlas, so no change to the fitter's colour
model, the export or the Natural grade. Sheets: `report/v13-compare.png` (photo | before | V13, six lenses),
`report/v13-stills.png` (demo stills before | V13). Left: soft trees from the rear lens's own window (back view),
a dark blob in the closeup still, one smoky tree in the treeline still.

`splat_eval` gains `sky` / `per_lens_sky`, `road_colour` / `veg_colour` (photo vs raw render per lens) and `--wide F`
(diagnostics: pinholes F x wider, about the lens's whole field as the viewer's cams mode shows it).

## V14: lens artefacts, the teal cast, vehicle faces and the ghost panel (demo-hf-turn)

Evidence: the demo-hf-turn critique (`scene/demo/CRITIQUE.md`, items 4, 6, 7) and its six-lens sheet. Work copy
`../dashsplat-work/v14/demo-hf-turn` (APFS clone of the build; window w02 = 20-30 s re-fitted once). Viewer colour
is now measured on screen: `pipeline/lite/viewer_colour.py` warps each photo (and its semantic mask) into the
pinhole the viewer's cams mode renders (`demo.ts --only compare` now records each pair's fov in demo.json and the
grade in `compare/grade.json`) and compares road / vegetation / sky / building regions (movers out, eroded).

**Teal cast: no white balance at all, and the front lens as the colour reference.** Every lite photo layer is drawn
in the front lens's colours (V13), and on HW4 the front camera is the tealest of the six (road cast
G-(R+B)/2 = 0.078 / B-R = 0.047 against 0.03-0.06 / -0.01-0.02 on the other five; buildings, terrain and grass
shifted the same way). The viewer's Natural grade estimates its gains live from road splats near the path; a lite
scene's road is the photo atlas, so the estimate never reached its 60 000 samples and the demo ran with gains
1, 1, 1 (`compare/grade.json`: `wb: null`). Not the README's 1.16 / 0.94 / 0.94 (the original Model 3 drive), not
the atlas or backdrop levelling. Fix: `pipeline/lite/scene_grade.py` (publish stage) writes `scene/grade.json`:
per region class the other lenses' median colour over the front lens's, chromatic ratio, per-channel median over
classes -> gains (brightness kept; demo-hf-turn 1.081 / 0.954 / 0.979) and the sky's own gains (1.036 / 0.961 /
1.010: cloud is not a grey card; the sky then keeps its full chroma). The viewer loads it first (`?wbLive=1` = old).

| on screen, 12 photo / viewer pairs | road cast (G-(R+B)/2, B-R) | veg cast | sky cast | road / sky / bldg MAE |
|---|---|---|---|---|
| photographs | 0.049, 0.005 | 0.042, -0.001 | 0.045, 0.048 | |
| V13 viewer (no grade) | 0.086, 0.059 | 0.064, 0.022 | 0.083, 0.062 | 0.056 / 0.072 / 0.098 |
| **V14 viewer (grade.json)** | **0.052, 0.017** | **0.042, -0.005** | **0.039, 0.045** | **0.051 / 0.060 / 0.096** |

Sky stays ~0.035 darker than the photographs (brightness, not hue). Sheet: `report/v14-colour.png`.

**Lens artefacts.** `pipeline/lite/lens_artefacts.py` (new build stage `lens` after perceive) writes
`masks/lens/<cam>/<n>.png`: (A) brightness constancy along the motion predicted from depth + poses, aperture-safe
(only edges the scene should cross by >= 8 px at >= 30 deg), static/tested over +-4 s and the whole window;
(B) >= 10 deg above the horizon, the per-8-s median image: pixels that never change (MAD < 0.02) but stand out
(|M - blur M| >= 0.04): drops and streaks against the sky, the rear fisheye's vignette arc. Flagged on average:
front 4.4 %, back 5.7 %, repeaters 2.4-2.8 %, pillars 0.3-0.8 % (some lane-edge and wire false positives; they only
remove supervision). The atlas, backdrop, splat fit (`--lens-mask 1`), splat_eval (clean-area scoring, new
`lens` metrics) and vehicle textures leave them out. **Finding: the dark diagonal shards at the top of the rear
and repeater views were not splats** (they stayed with an empty tile list and went with `?photo=0`): the
photo backdrop lifted those static artefacts onto its far curtains as scenery. With the masks they are gone
(`report/v14-lens.png`; one right-repeater shard at 13.75 s remains, window w01 / its knots were not re-checked).
Re-fit of w02 with the masks (same protocol, clean pixels, held out):

| w02 (20-30 s), splat_eval | all dB fit | SSIM | all_v2 | sky dB | wide x2 all / all_v2 |
|---|---:|---:|---:|---:|---:|
| V13 fit | 25.57 | 0.862 | 27.06 | 22.74 | 22.71 / 23.89 |
| V14 fit (masks/lens) | **25.62** | **0.865** | **27.22** | 22.73 | **22.82 / 24.04** |

**Ghost panel behind the Budget truck = a hole in the backdrop**, not a second track or the rigid layer: the curtain
masks movers, the lead truck held its distance so no lens ever saw past it, and the vehicle-shaped transparent
window showed the pale sky through the curtain. `backdrop.py` now records where movers hid the far field (`Wm`) and
inpaints those holes from the scenery around (colour and alpha, normalised so the hole does not bleed into its
rim). **Untextured oncoming / far cars**: `vehicle_tex.py` dropped every view beyond 40 m and every face under 64 px
(an oncoming car is seen head-on, small); now `--max-range 90`, `--min-px 40` (sides), `--min-px-end 28`
(front/rear), `--why` prints rejections: textured vehicles 98 -> 123 of 131, observed front faces 32 -> 66, rear
19 -> 54. Sheet: `report/v14-vehicles.png` (V13 | V14 stills; the white panel is gone).

## Why not the original fitter

The original splat stage is `pipeline/stitch` (v4fit / v5fit on MetalSplat). It cannot run on this drive: it needs
the Studio-only products of the full pipeline (stitched-v3 / ground-v2 scenes, v3 objects, DA3 production depth
windows, teachers, physical-exposure manifests, the BA rig) and was sized for a 96 GB M-series Studio. Its
renderer, though, is public and MIT: **MetalSplat** (github.com/tchauffi/metalsplat @ 84e8c3a, pure Python +
Metal kernels compiled at run time through `torch.mps.compile_shader`, no build step). `splat_fit.py` uses it
directly with a standard 3DGS recipe (SparseAdam, AbsGS densification, opacity reset, pruning) plus three things
our inputs need: a random-background sky term (sky pixels must stay transparent), per-lens colour gain/bias (front
is the reference), and per-view pose corrections (a small rigid motion of the world about each camera, learned
through the gaussian means; held-out views get a 30-step test-time alignment for the "pose-aligned" PSNR and are
also scored with their raw dead-reckoned pose). Alternatives considered: gsplat on MPS (CUDA kernels only; no MPS
backend), OpenSplat (AGPL-3.0, needs a libtorch C++ build), Brush (Apache-2.0, WGPU; a separate binary with its
own dataset format and no mask / sky / pose-correction hooks). MetalSplat was the one that ran with no build.

Setup (no install into the shared venv; it is pure Python):

```sh
mkdir -p ../dashsplat-work/third_party && cd ../dashsplat-work/third_party
curl -sL https://codeload.github.com/tchauffi/metalsplat/tar.gz/84e8c3a433f71c107e9387d3f72a765436c11f6e | tar xz
mv metalsplat-84e8c3a433f71c107e9387d3f72a765436c11f6e metalsplat-84e8c3a
cd - && export PYTHONPATH=$PWD/../dashsplat-work/third_party/metalsplat-84e8c3a/src
OMP_NUM_THREADS=2 nice -n 10 .venv/bin/python -m pipeline.lite.splat_fit --root $RS --t0 20 --t1 30 --steps 10000 \
    --max-points 800000            # writes $RS/scene/{map.json,tiles/}, $RS/work-splat/{summary.json,splats.npz}
```

Guards: a thread watches `vm.swapusage` and the resource watchdog; if swap grows by more than `--max-swap-gb` (2)
or the watchdog is CRIT for over 2 min, the fit writes `work-splat/checkpoint.pt` and exits with code 3;
`--resume 1` continues (gaussians, colour model, pose corrections and schedule; Adam moments restart).

## GPU tier (RunPod, pipeline/cuda): plan

Target: the whole drive at full quality, same on-disk formats (contract PLY tiles + map.json). Order matters:
poses first, then depth, then splats.

1. **Poses and rig (CPU, minutes):** Task Q's visual pose refinement / BA over all frames (`pipeline/poses`,
   Ceres, built by `setup-drive.sh`). The Mac fit needed ~1 deg per-view corrections; better poses are the biggest
   single quality lever for both depth and splats.
2. **Masks:** Mask2Former Swin-L Cityscapes panoptic (pinned in `drive_models.py`), measured 0.84 s per six-camera
   keyframe on A40 (masks only) -> about 15 min for hf5min's 1 019 keyframes.
3. **Depth (initialisation and depth prior):** `run_depth.py --model auto` (DA3-LARGE-1.1 posed on front/rear,
   MapAnything on the four side lenses), measured 2.5 s per six-camera keyframe on L40S end to end -> about 45 min
   for hf5min. Optional upgrade worth a bake-off on this drive: VGGT / MapAnything jointly estimating poses + depth
   over short windows. Check `depth_consistency.py` on the output before fitting.
4. **Splats:** `pipeline/lite/splat_fit.py --device cuda` (same script; gsplat 1.5.3 antialiased rasteriser through
   `gsplat_render`, AbsGS from gsplat's absgrad; MetalSplat is still imported for the model, SparseAdam and
   densification, which are plain torch). Full tier settings: native resolution (front pinhole 1448x938 from the
   2896 sensor, sides 1448x938), all frames in the window rather than 1 m keyframes, 30 000 steps, up to 3 M
   gaussians, 10 s windows with 2 s overlap (merge by keeping each gaussian from the window whose centre time is
   nearest), SH degree 0 (the viewer is DC only). The gsplat adapter has not been run (no CUDA here): validate it
   first on one window against the Mac fit's held-out PSNR (expect >= the 25 dB here at 724 px).
   Mac-side review (pipeline/cuda/session, fake-gsplat tests): the adapter's AbsGS accumulation raised UnboundLocalError
   (`+=` on a closure variable) and would have crashed the first CUDA step; fixed. Its AbsGS signal is now in
   pixel units like metalsplat's (it was x W/2, which also weighted hi-res crops twice), and `depth` is the
   accumulated depth metalsplat returns (was gsplat's normalised "ED"), so SplatScene / splat_eval render on CUDA too.
   The session's smoke job checks it against real gsplat (pod/gsplat_check.py).
5. **Estimated cost (planning numbers, not measurements):** gsplat at ~2-3 M gaussians and ~1.4 MP views is
   roughly 25-40 ms/step on an L40S/A40 -> 12-20 min per 10 s window; hf5min (5 min) = ~36 windows = 7-12 GPU-h,
   or ~2-3 h wall on four pods. At the measured $1.11/h (L40S secure, incl. disk) or $0.60/h (A40): **about
   $5-14 for the splats of a 5-minute drive**, plus ~$1.5 for masks + depth and ~$0.5 setup (gsplat JIT build ~6 min,
   weights ~10 GB). Halving steps (15 000) roughly halves it; the original v5 fit used 1 600 steps per chunk with
   strong priors, measured at $1.54 per driving minute for geometry (`pipeline/cuda/README.md`, Task 5).
6. **Prepared, not run:** `setup-drive.sh` now installs gsplat (constraints-splat.txt) into the drive venv; the
   pod command is `RS=... .venv/bin/python -m pipeline.lite.splat_fit --root $RS --t0 <a> --t1 <b> --device cuda
   --steps 30000 --max-points 3000000` per window (no resolution flag yet: the 724x469 grid is hard-wired through
   the lite masks; full-res needs masks at native size or upsampled ones). No pod was started; the main agent asks
   the owner before renting.

## Go / no-go for local splats

- **Go** for previews of short windows: a 10 s window fits in about 15 min with < 4 GB of memory, streams in the
  viewer, and looks like the place (24-25 dB held-out). Useful to check a drive before paying for the GPU tier.
- **No-go** for whole-drive local splats as the product path: about 90 s of compute per driving second (7.5 h for
  hf5min, ~90 h for an hour of driving) at 724x469 and preview quality, and on this shared 16 GB machine the run
  is repeatedly interrupted by other jobs' memory pressure. Whole drives go to the GPU tier.

## V9: quality-weighted loss (`--quality-w`, measured, kept off)

Per training pixel a blur sigma in pinhole pixels (`quality.pinhole_blur`): resampling (grid px per pinhole px: the
fisheye periphery is upsampled), lens blur growing to the corner, motion blur over a 3 ms exposure (camera velocity
and yaw rate, DA-V2 depth), rotation sigma x focal and clock sigma x image speed; weight
w = clamp(b_ref / blur, `--quality-w`, 1) on the L1 term (SSIM unweighted, sky weight 1, never 0), b_ref = 25th
percentile over the training pixels. `--quality-rig 1` (default when on) widens a lens's clock sigma by the rig's
distance from the calibration library (hf-v3's back camera: 478 ms -> weight 0.3 everywhere).

hf-v9 20-30 s, 5 000 steps (lite), same 77 held-out views (splat_eval, colour-fit dB / SSIM); each run was
checkpoint-resumed 2-3 times by the swap guard (Adam moments restart), so +-0.05 dB is noise:

| run | mean weight front / pillars / repeaters / back | all | front | L / R pillar | L / R repeater | back |
|---|---|---|---|---|---|---|
| base | 1 | **23.30** / 0.799 | **24.86** | **20.57 / 20.60** | **21.08 / 22.60** | 28.54 |
| `--quality-w 0.3` | 0.99 / 0.60, 0.50 / 0.46, 0.39 / 0.30 | 23.14 / 0.797 | 24.56 | 20.32 / 20.49 | 20.98 / 22.39 | 28.64 |
| `--quality-w 0.3 --quality-rig 0` | 0.96 / 0.71, 0.63 / 0.69, 0.66 / 0.47 | 23.24 / 0.796 | 24.85 | 20.33 / 20.43 | 20.95 / 22.58 | 28.66 |

Both lose (-0.17 and -0.07 dB, SSIM -0.002/-0.003); only the back lens gains (+0.1 dB). Down-weighting the side
lenses' near-ground, motion-blurred and peripheral pixels takes away the very constraints that pin depth and the
side road, and the held-out score of those lenses falls first. Kept off by default (V7's defaults unchanged); the
lever that worked for the atlas, dropping the mis-timed back camera, belongs in the rig (refine.py / the library),
not in loss weights.

## V10 hero window: every native frame, 1448 px, 25 k steps (the Mac's best frame)

The owner's request: the Mac's best 3 s. hf5min **t = 26-29 s**: straight road at 21 m/s, the Budget box truck ahead
in our lane (28 -> 17 m), the 45 speed sign and trees on the right. Root `../dashsplat-work/v10/root`: hf5min's
refined `calib/` (clock offsets) and `poses/` (symlinks), **every native frame** of all six lenses (36 fps, 108 per
lens, **648 views**) decoded from `clip_00/*.mp4` with the frame tables (`pipeline/lite/v10_hero.py prep`), and V11
native perception (`perceive.py`, Mask2Former Vistas at 1448 px + DA-V2-S) for every frame: 52 min wall on the shared
machine, 3-7 s/frame. Held out: every 8th frame per lens (`held.json`, 78 views); **both fits are scored on exactly
these views** (`--held-list` in `splat_fit` / `splat_eval`). Caveat: a held-out hero frame sits 1/36 s (0.6 m) from
its training neighbours, the lite fit's nearest keyframe about 1 m away. So part of the gain below is denser
sampling of the same path, which is the point of using every frame, but it is not a harder test.

| | lite (current defaults) | hero |
|---|---|---|
| views | 1 m keyframes, 246 train (41 per lens) | every frame, 570 train (95 per lens) |
| resolution | 724x469 pinholes | 724x469 for the first 10 % of steps, then 75 % of steps on the whole 2x pinhole (front 1448x938, f = 1830, from the 2896 JPEG; sides native 1448x938) (`--hires 2 --hires-full 1 --hires-gscale 2`) |
| steps / cap | 5 000 (auto) / 1 M | 25 000 / 2 M |
| movers | masked | masked, except the truck: a **rigid layer** (below) |
| gaussians | 954 k fitted, 724 k exported | 1.87 M fitted, **1.22 M static exported + 73 k truck** |
| fit time | 6 min (0.07 s/step) | 2 h 50 min of fitting (0.07 s/step at 724 px on a quiet machine, 0.22-0.41 s/step at 1448 px under contention); 3 h 06 min wall, 7 swap-guard aborts and resumes, all caused by other jobs |
| memory peak | RSS 1.85 GB, MPS 1.85 GB | RSS 3.16 GB, **MPS 3.32 GB** (at the 2 M cap; no swap caused by the fit) |

**Held-out, splat_eval protocol** (724 px, raw pose, 78 views, movers excluded, static splats only = what the viewer
streams; fit dB / SSIM):

| | v1 `all` | v2 `all_v2` | road / side / struct / veg (v2) |
|---|---|---|---|
| lite | 25.81 / 0.863 | 27.03 / 0.867 | 29.2 / 28.1 / 22.3 / 24.9 |
| **hero** | **27.21 / 0.901** | **29.11 / 0.908** | 30.9 / 30.2 / **24.9 / 27.3** |

Per lens (v2 fit dB, lite -> hero): front 25.58 -> **24.83**, left pillar 26.43 -> 29.29, right pillar 25.55 ->
29.14, left repeater 27.23 -> 29.91, right repeater 26.02 -> 28.99, rear 31.37 -> 32.49 (v1: front 24.83 -> 23.97,
LP 24.56 -> 25.75, RP 25.20 -> 27.77, LR 25.29 -> 27.70, RR 24.91 -> 27.56, rear 30.07 -> 30.51). SSIM gains on
every lens (front 0.841 -> 0.856 v2). Structures and vegetation gain most (+2.6 / +2.4 dB): poles, signs and
leaves are what more views and pixels buy.

**Front at 1448x938** (`v10_hero.py hires-eval`, the 13 held-out front frames at the trained resolution, same masks
upsampled; fit dB / SSIM, v2 over the measured sky): lite 24.34 / 0.853 (v2 25.09), hero static only 23.61 / 0.867
(v2 24.49), **hero with the truck layer 24.69 / 0.888 (v2 25.68 / 0.894)**. **Truck pixels: lite 19.2 dB, hero
34.5 dB.**

**The truck as a rigid layer** (`splat_fit --rigid`, `v10_hero.py rigid-init`): the front lens's largest Cityscapes
truck instance per frame becomes `masks/rigid/front/<n>.png`. Its ground contact (lowest mask pixels on the flat
ground) gives a track, a straight line (17.3 m/s, 0.26 m residual) sampled into 15 knots (x, y, z, yaw every
0.25 s). The initial gaussians are DA-V2 depth on the mask, clamped near the contact depth, moved into the truck's
own frame. In the fit those gaussians live in that object frame and are posed per view, `R_z(yaw(t)) x + p(t)`. Their
flag is carried through densify / prune and the knots are learned with a row-wise Adam (V4's lesson). Truck pixels
are supervised; every other mover is still masked. The export keeps the static tiles as before, and `rigid.npz`
holds the truck (object frame + track). The viewer does not stream it yet, so the chase view shows the viewer's
own vehicle proxy there.

What limited it:
1. **Static floaters hidden behind the truck.** Without the truck layer the hero's front loses to lite in the last
   0.5 s (held-out 28.6-28.8 s: 22.8-20.9 vs 24.8-23.1 dB). The cause is static gaussians that the truck occluded
   in every training view (nothing penalised them), plus bright streaks on the wet road just ahead of the truck,
   which few views see unoccluded. With the truck rendered, the front is +0.35 dB over lite at 1448 px. Remedies:
   an opacity / free-space penalty on static gaussians inside the rigid object's swept volume, and the truck
   rendered in the viewer.
2. **The shared machine, not memory.** MPS peaked at 3.3 GB with the 2 M cap. Step time rose 6x under other jobs'
   load, and other jobs' swap tripped the guard 7 times (each resume restarts Adam). With headroom, a 3 M cap
   would have fitted under the 6 GB limit.
3. **Masks are still on the 724 grid.** The hi-res steps upsample them (nearest), so mask edges, sky boundaries and
   the truck outline are 2 px staircases at 1448.
4. **The near road** ahead of the car is mottled (dark patches) at 1448 px: the wet road's view-dependent
   reflections, with the DC-only colour.
5. **Time.** 3 s of driving took about 4 h of wall time (perception 52 min + fit 3 h). That is a showcase, not a
   pipeline setting.

What the GPU tier adds: the same recipe (it is `splat_fit`; `--device cuda` uses gsplat) at about 25-40 ms/step
would make these 25 000 steps 10-17 min. Native-resolution masks and depth for every frame (A40: ~0.8 s per
six-camera frame), 3 M+ gaussians, and rigid layers for every tracked vehicle (needs 3D tracks, not only the front
lens's one truck) would become affordable for whole drives in overlapping windows. The front-lens loss above says
the rigid layers need a free-space term before they ship.

Pictures: `report/v10-hero-front.png` (held-out front frame at t = 27.89 s, 1448x938: photo | lite | hero, crops of
the truck livery, the 45 sign and a tree edge), `report/v10-chase.png` (viewer Live mode, chase and treeline stills,
lite | hero; `viewer/tools/demo.ts --only stills --t0 26 --t1 29`). Full-resolution hero frame:
`../dashsplat-work/v10/hero/hero-front-001004-1448x938.png` (photo beside it). Numbers:
`../dashsplat-work/v10/runs/{lite,hero}/{held.json,work/summary.json}`, `../dashsplat-work/v10/hero/hires-eval.json`.
The decoded frames and per-frame depth were deleted after the run; `prep` and `perceive` recreate them.

## Loop re-fits (LOOP.md)

`--init-npz`, `--seeds`, `--pseudo`, `--pseudo-w`, `--pseudo-frac`, `--lr-means`, `--densify-from`, `--gen-opacity-cap`:
warm-started re-fits with down-weighted, coverage-masked pseudo-views for `pipeline/lite/loop.py`; per-gaussian
`prov` (0 observed, 1 predicted, 2 generated) goes into splats.npz, the PLY tiles and map.json. Measured: a plain
2 000-step warm re-fit of the V7 window adds +0.24 dB held-out (v2) but moves single lenses by up to -0.27 dB.

With the V10 rigid layer (`--rigid`): its gaussians are appended after the warm-start (and seed) gaussians with
`prov` 0 (observed: fitted to real masks/rigid pixels), re-initialised from the `--rigid` npz on every fit (it is
never in splats.npz, so a warm start never carries it), hidden (opacity 0) in pseudo-view steps (an Improver's view
of the exported static scene has no truck and no time to pose it at), and exported to rigid.npz with its `prov`.
The V13 ownership cull (splat_cull.py) works on splats.npz only and keeps rigid.npz whole (`rigid_kept` in
cull.json): the closest-pass rule does not apply to a layer in its own object frame.

## VOBJ: vehicles as objects refined over the whole drive (PAUSED, 2026-11-26)

`pipeline/lite/vobj.py` (crops -> fit -> export; score / sheets / orbit). Per vehicle: object-centred crops from
every keyframe of all six lenses (native JPEG, own / free / ignore labels, coasted track states left out, dyn
instances and blobs assigned to one box), a procedural body template (sedan / SUV / van / pickup / box truck /
bus) scaled to the kind-clamped box, then one fit over all views: composite over the photo, silhouette, box scale
+-10 %, per-time pose correction (box-IoU registration init, smoothness prior), the object re-labelling its views
at 15 % / 55 % and dropping views it cannot explain (ID switches), mirror completion (prov 1). The track's yaw is
canonicalised (mod pi, direction of travel) so front never flips with rear. Build stage `vobj` (after splats; on
with `--demo`/`--vobj`, off `--no-vobj`); viewer `objects.ts` draws `vobj` objects as splats along the refined
track in every mode (`?vobj=0` = old clean models), ghost only where coasted.

demo-hf-turn (work copy `../dashsplat-work/vobj/root`, inputs read-only): **79 of 131 vehicles qualify** (>= 12
views, >= 2 sides). Fit 2 x 30 min wall (2 processes, 3 481 s of fitting, ~22 ms/step), MPS peak 0.25 GB, RSS
0.8 GB; 611 of 3 209 views dropped by the object. Held out (every 8th keyframe per lens, 464 crops, 79 vehicles;
"current" = template + vehicle_tex photo faces by box projection + paint, a splat proxy of the viewer's clean
vehicle):

| held-out vehicle crops | PSNR own px | PSNR own+free | SSIM | LPIPS |
|---|---:|---:|---:|---:|
| current (photo faces) | 16.26 | 21.22 | 0.844 | 0.173 |
| template + paint | 14.35 | 19.70 | 0.842 | 0.199 |
| **object (refined track)** | **19.49** | **25.27** | **0.892** | **0.112** |
| object, raw track | 18.36 | 23.80 | 0.863 | 0.133 |
| current / object, same test-time box alignment | 16.08 / 18.80 | 21.78 / 24.88 | 0.862 / 0.887 | 0.151 / 0.113 |

Wins on every lens. Sheets: `report/vobj-vehicles.png` (photo | labels | current | object), `report/vobj-orbit.png`.
Limits: objects are muddy / wispy at silhouettes; tracks that cover two adjacent parked cars (v34, v97, v77) or a
row of cars labelled bus (v83) give meaningless objects (needs a quality gate -> fallback). A/B on 6 vehicles:
`--opa-bin 0.05 --sil-w 0.8` is worse (19.47 vs 19.69 dB), defaults kept.

**PAUSED here.** Done: crops + fit for all 79 (`../dashsplat-work/vobj/work/obj/*.npz`), score, sheets. Not done:
`export` into the work scene, viewer stills (chase/orbit, vobj on vs `?vobj=0`), quality gate, FEATURES.md row,
decision on `--demo` default (currently on). Resume (no refit needed):

    cd <worktree>; export OMP_NUM_THREADS=2 W=../dashsplat-work/vobj
    nice -n 10 .venv/bin/python -m pipeline.lite.vobj export --root $W/root --work $W/work
    (viewer: vite build; bun viewer/tools/demo.ts demo-hf-turn --scenes $W/scenes --only stills --t0 11 --t1 17 [--query vobj=0 --out ...])
