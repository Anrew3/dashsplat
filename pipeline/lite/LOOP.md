# The loop: reconstruct, render what we know, add inferred content, re-fit, repeat

`pipeline/lite/loop.py` runs rounds of research/11 section 7.3 on a fitted splat window. It is the machinery the
GPU tier needs: there, a generative fixer (NVIDIA Fixer) plugs in as one `Improver` class. On this Mac it runs
the non-generative `SymmetryImprover`, which only re-uses what the cameras saw.

```sh
export PYTHONPATH=$WORK/third_party/metalsplat-84e8c3a/src OMP_NUM_THREADS=2
nice -n 10 .venv/bin/python -m pipeline.lite.loop --root $RS --t0 20 --t1 30 --base $RS/work-splat/splats.npz \
    --work $RS/work-splat/loop --scene $RS/scene --sky $RS/scene/sky.json \
    --instances $RS/scene/semantics/instances.json --rounds 2 --improver symmetry      # or null (control), fixer (GPU)
python -m pipeline.build <clips> --name X --splats --loop 2                           # opt-in; full tier uses Fixer
.venv/bin/python -m pytest pipeline/lite/tests/test_loop.py -q
```

## One round

```
 current scene (splats.npz, prov)                         held-out REAL views (splat_eval v2, 77 views, 6 lenses)
   |                                                                   ^
   | (a) render probes: lane +-1.5/+-3 m ahead, +-2 m behind,          | (d) gate: real >= -0.05 dB (no lens < -0.15),
   |     chase 7 m back / 3 m up, two rear-quarter orbits,             |     probe hole fraction down, sharpness not
   |     every 10 m  (171 on 200 m; eval set: 95, interleaved)         |     down > 3 %   -> else roll back and stop
   v                                                                   |
 (b) Improver.improve(probe) -> image, confidence, seeds   --->  (c) splat_fit --init-npz --seeds --pseudo
     weight = confidence x (1 - real coverage)                        2 000 steps, no densify, pseudo-views on 20 %
                                                                      of steps at weight 0.3, never pose/exposure
```

- **(a) Probes.** `probe_poses` puts virtual 90-degree pinholes (724x469, f = 360) off the driven path: where the
  viewer's camera goes and no camera went. A second set at the half-way stations (+-2.25 m, chase, +-135 degree
  orbits) is never trained on and is what the gate scores.
- **(b) Improvers** (`Improver.improve(probe, ctx) -> dict(rgb, conf, seeds, stats)`; `state` = the provenance code
  of what it adds):
  - `NullImprover`: identity, confidence 0. A round with it is a plain warm-started re-fit: **the control**.
  - `SymmetryImprover` (no generative model): (1) **ground**: a transparent probe pixel whose ray meets the ground
    within 40 m is re-projected into the real photos of +-4 s and takes the nearest real view that sees that point
    on a valid pixel with nothing nearer in front (what the photo road atlas is made of; confidence 0.8); ground
    that no real view saw is continued by inpainting (a prior; 0.3); (2) **instances**: the predicted points of the
    reconstructed poles / trees / signs (INSTANCES.md: never-seen sectors completed by rotational symmetry,
    coloured from the observed cells at their height) where the splats are transparent, or in front of what the
    splats show where no real view supports it (0.4); (3) **backdrop**: far-field rays take the photo along the
    same direction from the best-aligned real lens (V8's infinite-depth idea; confidence 0 by default, shown only:
    at unknown depth it would make haze). Seeds: flat ground gaussians at the filled ground points and the
    instance points used, thinned to 10 cm, provenance `predicted`.
  - `FixerImprover` (GPU tier): see below. On the Mac it refuses with a message (no CUDA).
  - `DifixImprover` (Mac tier, `--improver difix`): Difix-ref in fp16 on MPS under a 5.3 GiB cap, in a worker
    process in the genfill venv; same references, agreement and confidence rule as FixerImprover. See MACGEN.md.
- **(c) Pseudo-views in the fit.** `splat_fit` gained `--init-npz` (warm start from an exported fit, its colour
  model and `prov`), `--seeds`, `--pseudo` (npz of K, T, uint8 image in the splat colour space, uint8 per-pixel
  weight), `--pseudo-w` (0.3), `--pseudo-frac` (0.2), `--lr-means`, `--densify-from`, `--gen-opacity-cap` (0.9 for
  anything not observed). The per-pixel weight is the improver's confidence times **1 - real coverage**: the probe
  pixel's rendered surface point re-projected into the real views of +-4 s, counted where the real view has a
  valid pixel and its own render sees the same surface (depth within max(0.3 m, 5 %)), saturating at 3 views. So a
  pseudo-view only supervises pixels no real photo covers; observed pixels are never touched by inferred content.
  A pseudo step has no lens colour model, no pose or exposure parameters (research/11 R4).
- **(d) Gate** (`gate()`): held-out real views (splat_eval protocol v2 over the measured sky, every lens) may
  not lose more than 0.05 dB overall (the run-to-run noise measured in V7/V9) nor 0.15 dB on any lens; the
  novel-view proxy must improve: the share of eval-probe rays that meet the ground within 40 m but see alpha < 0.5
  ("ground hole fraction") must fall, and the mean Tenengrad sharpness of the opaque probe pixels must not fall by
  more than 3 %. Fail -> the round's scene is discarded (roll back) and the loop stops.
- **(e) Stop**: `--rounds` (2-3), the first failed gate, or an accepted round that cut the holes by < 5 % and
  gained < 0.02 dB.
- **Promotion**: after a re-fit, an inferred gaussian that >= 3 real training views see unoccluded on a valid
  pixel becomes `observed` (research/11: "a generated Gaussian that later gains >= 3 real views of support and
  agrees with them is promoted").

**Limitations of the proxy.** There is no ground truth for a novel pose. Hole fraction only measures that
*something* is drawn; a fixer that paints plausible nonsense lowers it too. Tenengrad rewards any high-frequency
content, including hallucinated texture and splat noise; it guards against blur, not against invention. That is
why the real-view gate is the hard one and the proxy only has to move the right way. A learned no-reference
metric (MUSIQ / CLIP-IQA, or FID against the real frames) is the next step on the GPU tier; none is installed
here (no LPIPS weights offline either).

## Provenance: observed | predicted | generated

| | where | codes |
|---|---|---|
| splats | `splats.npz` `prov`, `prov_round` (uint8); PLY tiles: extra float properties `prov`, `prov_round` after the contract fields (only when something is not observed; plain fits are unchanged); `map.json` `provenance` {codes, counts} and per tile `provenance` counts | 0 observed, 1 predicted, 2 generated |
| ground atlas texels | `ground/prov/<tile>.png` (existing) | 255 observed, 127 predicted, 0 unsupported; **63 = generated** (reserved for a fixer-filled atlas) |
| instance points | `instances.bin` flags (existing) | 1 observed, 2 predicted, **4 = generated** (reserved) |

Viewer: **`?gen=1`** tints loop-inferred splats (amber predicted, magenta generated), like `?pred=1` does for
instance points. It reads the PLY tiles (the compact `.rsb` cache has no provenance, so it is bypassed).

## Plugging the fixer in on the GPU tier

`FixerImprover(model="fixer" | "difix_ref", timestep=99, c_max=0.3)`: per probe it takes the two real photos of
+-1 s whose optical axes are closest to the probe's, fixes the render conditioned on each, keeps pixels where the
two fixes agree (mean abs difference < 0.08; research/11 R3 "cross-seed agreement") and sets
confidence = 0.3 x agreement x (1 - real coverage); provenance `generated`. Start at t99 (genfill: t99 keeps PSNR
within 0.3 dB, t199 loses 0.5-1.5 dB but cuts LPIPS 28-40 %). Probes beyond ~30 degrees from a real view are
mostly invention (genfill REPORT section 10): the lane / chase / orbit set stays within that.

1. Pod setup (pipeline/cuda): `git clone https://github.com/nv-tlabs/Fixer` (Apache-2.0), weights `nvidia/Fixer`
   (NVIDIA Open Model License, commercial use allowed; not for in-vehicle use; list in THIRD_PARTY.md), run in the
   cosmos-predict2 container. `loop.load_fixer()` expects a module `fixer_infer` with
   `FixerPipeline.from_pretrained(...)` returning a callable `fix(render_uint8, ref=uint8, timestep) -> uint8`:
   a ~30-line wrapper around the repo's inference script, written on the first pod (not testable here).
   Difix-ref (`pipeline/genfill/difix.py`, non-commercial) is the drop-in comparison (`--fixer-model difix_ref`).
2. `python -m pipeline.build ... --tier full --loop 2`: after each window's fit, `loop.py --improver fixer
   --device cuda --steps 6000`, publishing the accepted round into the window's scene.
3. Fixer works at 576x1024; render the probes at that size (or crop/pad the 724x469 probes) and fine-tune on our
   own renders later (Hybrid-GS: +0.03 score from fine-tuning on street-scene artifacts).
4. Per round log (loop.json): real held-out per lens, probe metrics, pixels supervised per source, seeds,
   provenance counts, promotions, seconds. Add `generated` share of chase-path pixels and stop above 25 %.

**Cost per round on RunPod** (planning numbers from research/08 section 6 and research/11 A3, not measured):
per 10 s window, 171 probes x 2 references x Fixer 50-90 ms (A100-L40) = 20-30 s; re-fit 6 000 steps at
25-40 ms/step = 2.5-4 min; evals and coverage ~1 min. About **4-6 GPU-minutes per window per round**, so for the
5-minute hf5min drive (30 windows) **2-3 L40S-hours = $2.2-3.3 per round** at $1.09/h secure ($1.6-2.4
community); 3 rounds $7-10, on top of the $5-14 base splat fit (SPLAT.md). Matches research/11's "USD 2-5 per
round".

## Measured on hf5min t = 20-30 s (this Mac, lite)

Base = V7's `steps10k` fit (`v7-work/runs/steps10k`, copied to `dashsplat-work/loop/base`), root `v7-work/ref`,
runs in `dashsplat-work/loop/runs/<name>/{loop.json,round1/}`. Every round: 2 000 warm-start steps, no
densification; held-out = splat_eval protocol v2 (77 views, all six lenses, over the measured sky, colour-fit dB);
probe proxy over the 95 eval probes. One heavy job at a time, `nice -n 10`, the machine shared with V10 / V13 and
a Blender job (watchdog WARN once; the first attempt was stopped by the fit's swap guard 8 times at step 7-9: the
loop process held 1.5 GB during the fit and `splat_fit` re-read the pseudo npz per view; both fixed, RSS 1.8 GB).

| run | improver, settings | v2 dB | SSIM | v1 dB | front | L pillar | R pillar | L rep. | R rep. | back | probe holes | sharpness | gate |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| base | (round 0) | **25.60** | 0.838 | 24.31 | 26.41 | 23.41 | 23.13 | 24.36 | 25.27 | 30.21 | 0.49 % | 0.0826 | |
| null | control, lr 4e-4 | 25.82 | 0.842 | 24.68 | 27.02 | 23.73 | 23.29 | 24.37 | 25.00 | 30.28 | 0.049 % | 0.0795 | FAIL (R rep. -0.27, sharpness -3.8 %) |
| sym | symmetry (ground + instances), w 0.3, lr 4e-4 | 25.69 | 0.839 | 24.65 | 26.90 | 23.54 | 22.95 | 24.24 | 25.03 | 30.27 | **0.010 %** | 0.0779 | FAIL (R pillar -0.17, R rep. -0.23, sharpness -5.7 %) |
| nullb | control, lr 1e-4 | **25.84** | 0.842 | 24.69 | 27.03 | 23.69 | 23.28 | 24.42 | 25.01 | 30.41 | 0.040 % | 0.0794 | FAIL (R rep. -0.26, sharpness -3.9 %) |
| symb | symmetry (ground only), w 0.2, lr 1e-4 | 25.78 | 0.840 | 24.67 | 26.98 | 23.57 | 23.17 | 24.34 | 25.18 | 30.22 | **0.015 %** | 0.0795 | FAIL (sharpness -3.8 %) |

What this says:
1. **A plain warm re-fit is not neutral.** 2 000 more steps from the exported scene add +0.22-0.24 dB v2 (+0.37 v1;
   front +0.6) and close 90 % of the probe holes by themselves, but move single lenses by up to -0.27 dB (right
   repeater) and soften the probes (Tenengrad -4 %; it prunes ~20 % of the gaussians). The gate as specified
   (against the previous scene, every lens within noise) rejects even that control: the per-lens re-fit noise is
   about +-0.3 dB, not +-0.05. Hence `--gate-ref control` (judge an improver against the same re-fit without
   pseudo-views; one extra fit per round) - implemented, not yet run.
2. **Against its control, the symmetry improver trades real-view PSNR for coverage.** sym vs null: -0.13 dB v2
   (R pillar -0.34), holes 0.049 -> 0.010 %, sharpness -2 %. The ground-only, lighter variant symb vs nullb:
   -0.06 dB v2 (R rep. +0.17, back -0.19), holes 0.040 -> 0.015 % (-63 %), sharpness equal. The instance part
   (flat median-colour back sides of trees) is what costs most; ground re-projection is nearly free.
3. **No round was accepted**, so the loop stopped after round 1 each time and `--rounds 2` never reached round 2;
   the accepted scene stays the base. On this window (straight road, six lenses, V7's sky fix) the base already
   has only 0.5 % ground holes: there is little for a non-generative improver to add, which is the expected
   outcome on the Mac. The probes' remaining defects are blur and smoke on trees, which only a fixer addresses.
4. **Provenance works end to end.** sym round 1: 62 547 seeds (10 cm), 48 703 promoted to observed after the
   re-fit (>= 3 real views see them: most ground holes in a probe are covered from other angles), 12 015 left
   `predicted` (1.9 %); symb: 7 759 seeds, 2 360 promoted, 5 392 predicted. Tiles carry `prov`, map.json the counts.

Timings (s): improve 419-672 for 171 probes (pixel coverage over ~95 real views per probe dominates; null skips
it: 48), re-fit 321-436 (0.14-0.18 s/step + 21-47 s load), evals 134-156 (77 held-out views + 95 probes), round 0
(real views, support, evals) ~90. One symmetry round is about 15-20 min here; the five runs took 1 h 30 min.

Sheets: `report/loop-hf5min-holes.png` (the three eval probes with most holes at round 0: base | control
re-fit | symmetry round 1 | `?gen=1` tint, with 2x crops of the holes; dark smears near the verge are the holes,
amber = predicted ground) and `report/loop-hf5min-r1-probes.png` (training probes of `sym`: before | improved
pseudo-view, cyan = supervised pixels | after | tint).

Next (GPU tier): run `--gate-ref control` with FixerImprover on the same window; add a learned no-reference
metric; fit the probes at 576x1024 for Fixer; try more re-fit steps with a schedule that does not soften
(the control's -4 % sharpness).
