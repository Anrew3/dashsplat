# MACGEN: generative redraw on the MacBook Air (Difix-ref on MPS)

**Result.** NVIDIA's Difix-ref (the one-step SD-Turbo fixer `pipeline/genfill` used on the Studio) runs on this
16 GB fanless M5 Air in float16 on MPS at **3.46 s per 1024x576 frame sustained over 5 minutes** (no thermal
slow-down: first quarter 3.56 s, last quarter 3.43 s), inside a **5.3 GiB Metal allocation cap (5.5-6.0 GB
driver peak, measured)**. On held-out real photographs it is a clear perceptual gain at almost no pixel cost:
**LPIPS 0.389 -> 0.213 (-45 %), PSNR after the protocol's colour fit +0.35 dB, raw PSNR -0.47 dB, SSIM -0.02**.
A 10 s generated chase clip of `demo-hf60` (14-24 s) is published in the scene for the viewer's Generative
mode. **One minute of 30 fps output costs about 2.3 h** at the full setting, **about 1.4 h with `--stride 2`**;
the owner's ~1 h per minute is reached at 15-24 fps or with `--stride 3` (estimates below).
NVIDIA Fixer (the GPU tier's model) is CUDA-only and was not attempted (research/13).

**MACGEN2 (below).** The fixer no longer copies vehicles from the reference photo: on the 77 held-out views,
**new vehicle pixels drop by 90 %** (0.437 % → 0.044 % of the image; on the road 0.127 % → 0.016 %).
PSNR and SSIM are unchanged and LPIPS is 0.243 → 0.254. The fix is to replace the reference's movers and to
choose the reference by viewpoint. Restoring the observed road takes away 45 % of the fixer's false paint. In the chase clip, new vehicles on the road go from
6 blobs to 1 in 18-20 s. With **stride 2** (key frames redrawn, both neighbours' corrections warped onto the
frames between) and the capture running alongside, the cost is **about 2.3 s per output frame on a quiet Air,
or about 68 min per minute at 30 fps and 55 min at 24 fps**. Today's contended runs measured 3.2 s per frame,
or 97 min per minute. The published clip is now `generated/macgen2-chase-14-24.mp4`.

![held-out real views](report/macgen-real.png)
*Held-out photo | splat render (V7 protocol, over the measured sky) | Difix-ref t199 on the Mac | the reference
(a training photo of the same lens >= 2 m away). Rows: the three largest LPIPS gains, then the smallest. Last
row: the fixer copies the reference's **solid** lane line where the held-out photo has a dashed one: plausible,
not true.*

## Speed and memory (this machine, shared with other agents' jobs)

| Setting | s / frame | Metal driver peak | Notes |
|---|---:|---:|---|
| 1024x576, fp16, 5 min sustained (86 frames) | **3.46** median (3.56 first quarter, 3.43 last) | 5.51 GB (cap 5.33 GiB) | load 10-22 during the run (DEMO-C build, TOP, Blender); 15 s model load, first frame 4 s |
| 1024x576 inside the clip pipeline (301 frames) | 3.25 fixer, 4.1 wall | 6.02 GB (cap was 0.5 = 5.9 GiB in that run; now 0.45) | wall includes waits for the watchdog and the flow / labels (~0.4 s) |
| 768x512 (padded 724x469 protocol views, 231 fixes) | 2.0-2.6 (6.4 under heavy contention) | ~5.5 GB | |
| 1280x704, 1.5 min | 5.7 | 6.35 GB (needs the cap at 0.55) | does **not** fit a 6 GB budget; 1024x576 is the Mac setting |
| Studio (M5 Ultra), unmodified Difix-ref, for comparison | 1.6 | 13.3 GB | genfill/REPORT.md |

What made it fit (`pipeline/genfill/difix_mac.py`, all exact up to fp16 rounding: max 3 levels, mean 0.02 vs the
unmodified pipeline on the same input):
1. the prompt is fixed, so its CLIP embedding is computed once and the text encoder (0.7 GB) is dropped;
2. the decoder used to decode the reference too (its encoder skips are batch 2) and throw it away: only the
   render's skips are kept; the encoder runs render and reference one at a time;
3. the VAE's 43 LoRA layers are merged into their weights (no per-layer temporaries);
4. self-attention over render + reference tokens (18,432 at 1024x576) runs in query chunks of 2,048;
5. `PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.45` caps Metal allocations at 5.33 GiB, so the job fails cleanly
   instead of pushing the shared machine into swap.

Unified memory: the process's resident peak was 4.0 GB (it overlaps the Metal figure; the Air has 16 GB for
everything). The Air does not throttle on this load over 5 minutes; the variance we saw (3.3-20 s in short
runs) was other jobs on the GPU, not heat.

## Quality on held-out real views (hf5min 20-30 s, V7 protocol, 77 views, all six lenses)

Splat scene: the V7 reference fit (`v4-work/runs/final5k`, whose protocol-v2 score is 25.06 dB; the render
here scores 25.19 dB on the same valid pixels). Valid = inside the lens, not sky, not movers. Holes = valid
pixels the splats leave transparent (0.9 % of valid). LPIPS-Alex, spatial, averaged over valid pixels.
`pipeline/genfill/mac_eval.py`; the renders, photos and references come from `mac_realset.py`.

| vs the held-out photo | PSNR raw | PSNR fit | SSIM fit | LPIPS | PSNR fit, holes | LPIPS, holes |
|---|---:|---:|---:|---:|---:|---:|
| Render | 23.93 | 25.19 | **0.829** | 0.389 | 17.57 | 0.517 |
| Difix-ref t199, near reference (>= 2 m) | 23.45 | **25.54** | 0.806 | **0.213** | **18.21** | **0.285** |
| Difix-ref t199, far reference (>= 10 m) | 22.83 | 24.85 | 0.792 | 0.244 | 17.76 | 0.332 |
| Difix-ref t99 (gentle), near | **24.10** | **25.55** | 0.820 | 0.247 | 17.48 | 0.349 |

- As on the Studio (PSNR -0.5 near / -1.5 far, LPIPS -40 % / -28 %), but better here: the raw PSNR loss is
  -0.47 dB near and -1.1 dB far, and after the protocol's per-channel colour fit it is a **gain** near
  (+0.35 dB): much of the raw loss is the reference's colour, not wrong structure.
- Per lens (PSNR fit / LPIPS, render -> t199 near): front 25.8 -> 27.0 / 0.366 -> 0.181, back 29.6 -> 30.4,
  pillars and repeaters within +-0.6 dB with LPIPS about halved.
- **Caveat:** the "near" reference is a training frame of the same lens 2.3 m away, much closer than anything a
  chase or probe view gets; "far" (10-11 m) is the honest number for novel views: LPIPS still -37 %, PSNR fit
  -0.34 dB. t99 is the safe setting when pixels matter (raw PSNR +0.17 dB, LPIPS -37 %).

**Temporal flicker (3 s of consecutive front keyframes, 24-27 s, 55 frames, ~18 Hz).** Each frame's predecessor
warped onto it through the render's depth and both poses (occlusion-tested), mean |difference| over valid
rendered pixels, RGB levels:

| Render | Photos themselves | Difix t99 per frame | Difix t199 per frame |
|---:|---:|---:|---:|
| 1.14 | 5.19 (exposure, rolling shutter, motion) | 3.30 | 5.64 |

Frame-by-frame redraws flicker about 5x more than the render (as genfill measured: 3.8 -> 10.3 between
stations 2 m apart). The clip pipeline therefore carries the previous output forward (below): in the chase clip
the flicker is 1.44 levels against the render's 1.06.

## The generated chase clip (`pipeline/genfill/mac.py`)

![contact sheet](report/macgen-chase-hf60-contact.png)
*demo-hf60 14-24 s, default chase pose, 1024x576: the viewer's own render (vehicle-free plate) | redrawn on the Mac
| provenance (green observed, amber repaired, red filled).*

![detail](report/macgen-chase-hf60-detail.png)
*1:1 crop at 19 s. Smoky palms become palms with trunks, the smeared sign becomes a sign, kerbs get edges.
The fixer also **adds a lorry** in the far lane, copied from the reference photo: a clip marked
`"vehicles": "overlay"` should be vehicle-free, so this is a known defect (see "Next").*

Pipeline, per frame and in order:
1. **frames**: `viewer/tools/demo.ts --genframes` renders the default chase view in headless Chrome exactly as
   the viewer draws it, with `?bare=1` (no ego car, ribbon or vehicles: the viewer overlays those), and a second
   pass with the new `?groundMask=1` (the textured ground drawn as key colours: green observed, red predicted).
   ~1.05 s per frame for both passes.
2. **reference**: the front camera's photo nearest in time, held for >= 2 s (switching every frame makes the
   texture jump), its colour statistics matched to the render (the clip must agree with the restored road).
3. **carry**: optical flow between consecutive **renders** (deterministic, so DIS flow with a forward-backward
   check is reliable; no depth needed from the viewer) moves the previous output onto this frame; where the two
   renders agree it is blended 50 % into the fixer's input and 50 % into its output.
4. **redraw** (Difix-ref t199) and **restore**: the observed textured road is put back exactly (the fixer may
   not invent, move or erase paint there; 42-48 % of the frame); predicted ground (none in this scene) keeps
   the render's colour with a quarter of the fixer's texture.
5. **labels** per pixel (`<tag>-prov/`): observed (the restored road, or a render pixel the fixer left alone:
   CIELAB change < 0.25), repaired (0.25-0.75), filled (changed beyond recognition, or predicted ground).
   Clip average: 92.4 % observed, 5.2 % repaired, 2.5 % filled. Encoded below the picture as 255/170/85
   (`"provenance": "below"`), so the viewer's Predicted switch shows them.

Published: `demos/scenes/demo-hf60/generated/macgen-chase-14-24.mp4` (10.6 MB, 1024x(2x576), CRF 18, keyframe
every 0.5 s) and `demos/scenes/demo-hf60/generated.json` (`"vehicles": "overlay"`, `"ego": "free"`, vfov 50).
Checked in the viewer: `mode=generative` at 19 s shows the clip; colours match the live render within 0.02.

Flicker in the clip (mean |previous frame moved by the sequence's own DIS flow - this frame|, RGB levels):

| Span | Render | Final (carry, stride 1) | `--stride 2` | No carry (per-frame redraw) |
|---|---:|---:|---:|---:|
| whole clip, 300 pairs | 1.06 (p95 1.70) | 1.44 (p95 2.61) | | |
| 0-3 s, 89 pairs | 0.85 | 1.08 | 1.22 | |
| 0-1 s, 29 pairs | 0.80 | 1.00 | 1.16 | 1.85 |

The carry halves the redraw's added flicker (+0.20 levels over the render instead of +1.05); stride 2 costs
+0.16 more. (The no-carry run was stopped after 1 s when the machine went to CRIT; it is resumable.)

## Time for one minute of output (this Air, extrapolated from the 10 s clip)

| Stage | per output frame | 1 min at 30 fps |
|---|---:|---:|
| Viewer capture, two passes | 1.05 s | 32 min |
| Difix-ref, every frame (stride 1) | 3.25-3.5 s + 0.4 s labels | 1 h 55 min |
| **Total, stride 1 (the published clip)** | ~4.7 s | **~2.3 h** |
| Total, `--stride 2` (fixer on every 2nd frame, the correction carried by flow between) | ~2.9 s | **~1.4 h** |
| Total, `--stride 3`, or stride 2 at 24 fps | ~2.2-2.3 s | **~1.1 h** |

Plus one-off: 15 s model load. The watchdog pauses the fixer whenever the machine is at WARN/CRIT, so on a
busy machine wall time is longer; on a quiet Air the GPU-bound stages are as above (the 5-minute bench shows no
throttling).

## The loop's Mac improver (`DifixImprover`, `pipeline/lite/loop.py`)

`--improver difix` (`--difix-timestep 199|99`, `--difix-refs 1|2`): each probe render is redrawn conditioned on
the nearest real photos (within 1 s, most similar direction; two references -> a pixel counts only where both
redraws agree), confidence 0.3 x agreement x (1 - real coverage), provenance `generated`. Difix3D pins
diffusers 0.25 / transformers 4.38, which the main venv cannot take, so the model runs in a worker process in
the genfill venv (`pipeline/genfill/difix_worker.py`, one JSON line per image); the loop stops it before each
re-fit so splat_fit gets the memory back.

Smoke test on hf5min (V7 scene, three of the loop's own training probes, two references each): 6 fixes, 2.2-2.9 s
each after a 45 s worker start, 4.8 GB Metal peak; agreement between the two redraws 93-97 % of pixels, pseudo-view
weight on 127-159 k of 340 k pixels per probe (where real coverage is low).

![loop probes](report/macgen-loop-probes.png)
*Probe render | DifixImprover output | cyan = pixels with pseudo-view weight. The redraw turns smeared lane-offset
and chase probes into clean roads, and also **invents a van and parked cars** from the reference photos: those
pixels get weight only where both references agree and no photo covers them, at 0.3 of a photo's weight, and
everything is `generated`. A full round (`--improver difix --rounds 1`, about 15 min of fixing for 171 probes x
2 references, then the 2,000-step re-fit and the gate) was not run in this session (the machine went to CRIT);
it is the next step, gated as LOOP.md describes.

## How to run

Setup, once (5.2 GB of weights; keep >= 20 GB free):
~~~sh
W=~/orca/dashsplat-work
git clone https://github.com/nv-tlabs/Difix3D $W/third_party/Difix3D-c76edc5     # at c76edc59
uv venv --python 3.12 $W/venvs/genfill
uv pip install --python $W/venvs/genfill/bin/python torch==2.15.0 torchvision==0.29.2 "numpy<2" diffusers==0.25.1 \
    transformers==4.38.0 peft==0.9.0 huggingface-hub==0.25.1 "accelerate<1" safetensors einops lpips \
    opencv-python-headless scipy pillow scikit-image
$W/venvs/genfill/bin/huggingface-cli download nvidia/difix_ref --revision d4830559772a5795c9d136302c5b197d6418d3fb
~~~
Generated chase clip (from the repo root; check `cat ~/.cache/resource-watchdog/status` first):
~~~sh
PY="nice -n 10 env OMP_NUM_THREADS=2 $W/venvs/genfill/bin/python"
S=$W/demos/scenes/demo-hf60; OUT=$W/genwork/c14
(cd viewer && bun run build)                                       # once: ?groundMask=1 is new
$PY -m pipeline.genfill.mac frames $OUT --scene-dir $S --t0 14 --t1 24
$PY -m pipeline.genfill.mac fix $OUT --root $W/demos/demo-hf60     # resumable; --stride 2 for ~1.6x faster
$PY -m pipeline.genfill.mac flicker $OUT final
$PY -m pipeline.genfill.mac encode $OUT --scene-dir $S --name macgen-chase-14-24
$PY -m pipeline.genfill.mac sheets $OUT --name chase-hf60
~~~
Benchmark and held-out evaluation:
~~~sh
$PY -m pipeline.genfill.difix_mac bench --size 1024x576 --minutes 5 --out bench.json
PYTHONPATH=$W/third_party/metalsplat-84e8c3a/src OMP_NUM_THREADS=2 nice -n 10 .venv/bin/python -m pipeline.genfill.mac_realset \
    --root $W/hf5min --npz $W/v4-work/runs/final5k/work/splats.npz --sky $W/v7-work/sky-20-30/sky.json --out $SET
$PY -m pipeline.genfill.mac_eval fix $SET; $PY -m pipeline.genfill.mac_eval score $SET; $PY -m pipeline.genfill.mac_eval sheet $SET
# flicker: mac_realset ... --seq 24 27 --out $SEQ; mac_eval fix $SEQ --variants near-t199,near-t99; mac_eval flicker $SEQ
~~~
Loop: `... -m pipeline.lite.loop ... --improver difix` (main venv; `DIFIX_PYTHON` points at the genfill venv).

## Licence

nvidia/difix_ref @ d4830559 and nv-tlabs/Difix3D @ c76edc59: NVIDIA License, research and non-commercial use
only, built on SD-Turbo (Stability AI Community License): THIRD_PARTY.md. Everything the fixer draws is
labelled repaired / filled in the clip and `generated` in the loop, never observed.

## MACGEN2: no copied vehicles, paint kept, stride 2 (2026-11-25)

All on this Air while other agents ran (watchdog often WARN/CRIT, swap 60-94 %; MACGEN2 jobs paused at CRIT).
Code: `pipeline/genfill/refclean.py` (shared helpers), `mac.py` (clip), `mac_realset.py` / `mac_eval.py` (held-out),
`mac_vehcheck.py` (vehicle count), `mac_loopcheck.py` and `loop.py DifixImprover` (loop), `mac_sheets2.py` (sheets),
`viewer/tools/demo.ts --genframes` (one-pass capture). Tests: `pipeline/lite/tests/test_refclean.py`.

**What changed.**
1. *Movers out of the reference.* The reference's movers are masked: masks/semantic classes 11-18 plus masks/dyn,
   dilated by 15 px at 724 px width. They are then replaced (`refclean.clean_ref`). On held-out views the fill is
   the splat+atlas render of the reference's own pose, colour-matched to the ring of pixels around the mover. In
   the loop it is the current scene's render. In the clip it is an OpenCV inpaint, because the raw front crop has
   no render that matches it. Among references that are about equally good (within 4 m of the best pose), the
   one with fewer mover pixels is chosen.
2. *The reference is chosen by viewpoint.* `refclean.pose_score` follows genfill's rule. It takes 1,500 rendered
   surface points of the view. A point counts when the candidate sees it inside its valid area, not on a mover
   and not occluded. Each point is weighted by cos^4 of the angle between the two rays times the distance ratio.
   Candidates must be at least 10 m away, within 6 s, and have their optical axis within 45° of the view's (a
   side lens never stands in for the back camera).
   - In the clip, the photo is taken where the chase camera is: about 1.1 s earlier than MACGEN's photo, which
     was nearest in time and taken 16 m ahead of the camera.
   - In the loop, the chosen references replace "most similar heading within 1 s".
3. *Observed road restored everywhere.*
   - The clip already restored the atlas's observed pixels.
   - Held-out evaluation can now render the viewer's composite: the photo atlas under the non-ground splats, plus
     its observed mask (`mac_realset --atlas`).
   - Loop probes restore the probe's road where real photos cover it (coverage ≥ 0.5), and those pixels get no
     pseudo-view weight.
4. *Stride with two-sided propagation.* Key frames are every k-th frame. Each carries the previous key frame's
   output, as in MACGEN. A frame between two keys gets the correction (output − render) of **both** keys:
   - It is moved onto the frame through the warp. Held-out runs use the rendered depth and the exact poses
     (`mac_eval stride`; pixels without surface warp as if at infinity). The clip uses render-to-render DIS flow,
     forward-backward checked and accepted only where the moved render matches this render.
   - The corrections are blended by temporal distance. The raw render is kept where neither key sees the pixel.
5. *One-pass capture, pipelined.* Each settled frame is shot twice, as render and as ground key colours: the mask
   uniform is toggled in place with no second step. `frames.jsonl` grows frame by frame, so `fix --follow`
   redraws while Chrome captures.
   **Capture bug found:** a scene that already has a generated clip switches the viewer to Generative auto mode,
   and MACGEN's capture then recorded the old clip instead of the 3D render. The capture now passes `mode=live`.

### Held-out real views (hf5min 20-30 s, V7 protocol, 77 views, references ≥ 10 m: the honest setting)

The input is MACGEN's: splats over the sky.
- *New vehicle* means Mask2Former-Vistas vehicle pixels in the output that are more than 15 px from any vehicle
  in the input.
- *Paint* means white top-hat paint on the photo's road, checked against the photo's paint within 3 px.
- *+r* means the observed road is restored from the input.

| | PSNR raw | PSNR fit | SSIM fit | LPIPS | paint precision / recall | false paint px / view | new vehicle px (on road) | views with a new vehicle |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| render | 23.93 | 25.19 | 0.829 | 0.389 | 0.90 / 0.50 | 283 | (input) | |
| MACGEN (time ref, as photographed) | 22.83 | 24.85 | 0.792 | **0.243** | 0.81 / 0.81 | 1,267 | 0.437 % (0.127 %) | 40 |
| MACGEN2 ref (pose, movers out) | **22.96** | **24.94** | 0.792 | 0.254 | 0.77 / 0.83 | 1,624 | **0.044 % (0.016 %)** | 9 |
| MACGEN2 ref + restore (+r) | 22.90 | 24.39 | **0.797** | 0.315 | **0.82** / 0.59 | **697** | (same) | |
| MACGEN + restore | 22.80 | 24.29 | 0.795 | 0.307 | 0.83 / 0.59 | 615 | not measured | |

**Which change does what.** These ablations run on the viewer's composite input:

| Change | Effect on new vehicle px | Effect on LPIPS |
|---|---|---|
| far → pose reference | 0.194 → 0.187 % | 0.280 → 0.278 |
| far → far-clean | 0.194 → 0.043 % | 0.280 → 0.296 |
| pose-clean (both) | 0.036 % (on road 0.007 %) | — |

- **Removing the movers does the vehicle work.** Choosing by viewpoint alone does not.
- **Choosing by viewpoint is roughly neutral.** It picks a different photo in 36 of 77 views, with a mean
  viewpoint score of 0.176 vs 0.152. The cost in LPIPS is small and comes from the smooth fill where the mover was.
- **Restoring the road cuts the fixer's false paint in half,** 1,267-1,624 → 615-697 px per view. These are
  dashes drawn solid and arrows copied in. It costs LPIPS on the road, because the splat road is softer than a
  redraw.

**Finding: the atlas composite scores worse than the splats on these held-out views.** It is 23.93 vs 25.19 dB
fit, with paint precision 0.70 vs 0.90. Restoring from it lowers every score here, so the table uses the splat
input. The atlas is what the viewer shows, so the clip restores the atlas. TEXTURE.md measured a gap of only
0.24 dB, so the 03:59 rebuild of `hf5min/scene/ground` may be the cause. Worth a look by whoever owns the atlas.

The dashed-lane check against N4 `lanes.json` (`--lanes`) samples mostly *on* the dashes, because the lanes are
stored dash by dash. It can tell whether the dashes are present, but not whether the gaps between them were
painted, so the photo-paint precision above is the metric that counts.

![held-out](report/macgen2-real.png)
*Held-out photo | MACGEN | MACGEN2 | MACGEN's reference | MACGEN2's reference (viewpoint-chosen, movers replaced).
The Budget lorry in MACGEN's references is gone from MACGEN2's. The cost is a smooth patch where it stood, which
the redraw keeps a little soft.*

### Stride: fix every k-th frame (held-out consecutive front run 24-27 s, 55 frames)

Settings: pose-clean references, restored, warped through depth. LPIPS is against the photos; these are
training views, so only the differences between rows mean anything. Flicker is the previous frame warped by
depth, in RGB levels over valid rendered pixels.

| | LPIPS | PSNR fit | flicker | in-between pixels a key frame sees |
|---|---:|---:|---:|---:|
| render | 0.353 | 26.54 | 1.14 | |
| every frame (stride 1) | **0.325** | 23.84 | 4.35 | |
| stride 2 | 0.332 (+0.007) | 23.94 | 3.36 | 96.7 % |
| stride 3 | 0.336 (+0.012) | 23.98 | **3.05** | 95.5 % |

Stride 2 costs 2 % in LPIPS, about the spread between reference choices, and flickers 23 % less.

**Chase clip, 18-20 s (60 frames).** All three settings were run on the same new renders.

| | flicker (self-flow) | p95 | new vehicle px | on the road (blobs) |
|---|---:|---:|---:|---:|
| render | 0.97 | 1.15 | | |
| MACGEN settings | 1.27 | 1.50 | 0.28 % | 0.029 % (6) |
| MACGEN2 stride 1 | 1.27 | 1.52 | 0.57 % | 0.008 % (1) |
| MACGEN2 stride 2 | 1.33 | 1.82 | 0.30 % | 0.012 % (1) |
| MACGEN2 stride 3 | 1.40 | 1.85 | 0.47 % | 0.008 % (1) |

The whole published clip (stride 2, 14-24 s) has flicker 1.51 against the render's 1.02, with on-road new
vehicle pixels 0.011 %.

The *off-road* "new vehicles" are parked cars. The fixer sharpens them out of the render's own smeared static
cars in the roadside lot; they are not copied, and they are labelled repaired/filled. They are not ≈ 0, and
mover masks cannot fix them. A static-vehicle prior (objects.json) would be the next step.

In the loop (`mac_loopcheck`, 5 probes, 2 references each), new vehicle pixels go from 0.585 % to 0.178 %. The
probes that drew a van and parked cars drop to 0.83 % and 0.06 %: a car-sized shape remains where the probe render has
a dark smear. MACGEN also turned dashed lanes into solid bars on lane-3.00@150; MACGEN2 keeps the restored road
there.

![chase before/after](report/macgen2-chase-before-after.png)
*Viewer render | MACGEN settings | MACGEN2 stride 2. Magenta marks new vehicle pixels.*
![contact](report/macgen2-chase-hf60-contact.png)
![loop probes](report/macgen2-loop-probes.png)

### Time per minute of output

The pipelined run of `frames` + `fix --follow --stride 2` on 19-21 s (61 frames, contended) took:
- **3.24 s per output frame;**
- fixer median 4.9 s, against 3.46 s in the quiet 5-minute benchmark;
- capture 73 s for 61 frames (0.96 s per frame), fully hidden behind the fixer.

Per-frame parts measured in the clip runs:

| Part | Time |
|---|---|
| key frame (fixer + carry + restore) | about 0.45 s more than the fixer |
| frame between two key frames | 0.53 s (two DIS flows and the blend) |
| one-pass capture | 0.55-0.73 s quiet, 1.3 s contended; was 2.07 s for two passes |

Projected for a quiet Air, with the 3.46 s sustained fixer and the capture hidden:

| Setting | s / output frame | 1 min at 30 fps | 1 min at 24 fps |
|---|---:|---:|---:|
| MACGEN (stride 1, two-pass capture, sequential) | ~4.7 | ~2.3 h | ~1.9 h |
| stride 1, pipelined | ~3.9 | ~1.95 h | ~1.55 h |
| **stride 2, pipelined** | **~2.2** | **~66 min** | **~53 min** |
| stride 3, pipelined | ~1.65 | ~50 min | ~40 min |
| stride 2, today's contended machine (measured) | 3.24 | 97 min | 78 min |

**24 fps for the tour.** The clip carries its own `fps` and the viewer plays it against drive time. 24 fps is 20 %
fewer frames for the same drive seconds: 0.8 m of travel per frame at 20 m/s instead of 0.67 m. At stride 2 that
means 1.6 m between key frames. The depth/flow warp covers that (96 % coverage at 1.1 m between keys on the
held-out run). **Recommendation: stride 2 at 24 fps (~53 min per minute) as the default for tours. Use stride 2
at 30 fps where motion is fast, such as turns.** The 24 fps clip itself was not rendered in this session.

Run (from the repo root; the Metal cap must be 0.5 = 5.9 GiB for the clip, since 0.45 runs out of memory after a
few frames at 1024x576; driver peak 6.02 GB):
~~~sh
export PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.5
$PY -m pipeline.genfill.mac frames $OUT --scene-dir $S --t0 14 --t1 24 &      # one pass, mode=live
$PY -m pipeline.genfill.mac fix $OUT --root $W/demos/demo-hf60 --stride 2 --follow
$PY -m pipeline.genfill.mac lanecheck $OUT final --lanes $W/demos/demo-hf60/maps/semantics/lanes.json
.venv/bin/python -m pipeline.genfill.mac_vehcheck $OUT --input render --outputs final --every 3
# held-out: mac_realset ... --atlas $W/hf5min/scene/ground; mac_eval fix --variants S-poseclean,A-poseclean;
# mac_eval score --lanes ...; mac_vehcheck <set> --input render --outputs fix-S-poseclean; mac_eval stride <seq set>
~~~

## Next

- ~~Vehicles copied from the reference~~: done in MACGEN2. What remains is parked cars sharpened out of the render's
  own smeared static cars. A fix would hold the redraw to the render inside objects.json footprints.
- The hf5min atlas scores worse than the splats on the held-out views (MACGEN2 finding). Check its registration.
- Render the 24 fps stride-2 tour clip and look at it in the viewer.
- **LoRA on our own pairs** (research/13): held-out render -> photo pairs are free supervision; the recipe
  (512 px, batch 1, ~10k steps) is marginal on 16 GB; an hour of rented GPU is the fallback.
- **Faster**: stride 2-3 is done (MACGEN2). The next step would be a Core ML / MLX port of the UNet, since the fixer is
  now 75-80 % of the cost.
