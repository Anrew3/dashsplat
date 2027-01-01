# Task FF: feed-forward first draft / streaming preview on the Mac

**STATUS: PAUSED (2026-11-26 ~01:55, owner asked to give the machine a break).** Every FF process is stopped. Partial
results are below. "Resume" at the end lists the next steps.

Window: hf5min t = 20-25 s on the V7 root (`dashsplat-work/v4-work/ref`): 315 views, 274 train, 41 held out.
All scores use the V7 protocol (`splat_eval --sky v7-work/sky-20-30/sky.json`): v1 fit dB / SSIM, plus v2 fit dB.

## Installed and working (each in its own venv under `dashsplat-work/venvs/`)

| model | licence | venv / weights | runs on MPS? | speed / memory (shared, busy machine) |
|---|---|---|---|---|
| **AnySplat** (Sage-PhysicalAI/AnySplat @ 5f5e208) | MIT code, MIT weights (HF `lhjiang/anysplat`, 2.9 GB) | `venvs/anysplat` (torch 2.15) | **yes**, using shims in `ff/shims` (torch_scatter becomes scatter_reduce, xformers becomes SDPA, gsplat is stubbed), autocast cuda->mps fp16, aggregator fp16, float32 sin/cos patch | 448x294, chunks of 8 views per lens: **0.8 s/view** (1.24 views/s), 274 views in 3.7 min. MPS 5.3-5.6 GB driver, 3.1 GB tensors (needs `PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.5`). A mixed-rig chunk (6 lenses, 12 views) needed 9.3 GB and its poses were poor (1.7-3.4 m, 2.4-4.8 deg) |
| **DrivingForward** SF (fangzhou2000 @ 5d0a2c7, packnet-sfm @ de53b31, both MIT) | MIT code; nuScenes weights, licence not stated (treat as NC) | reuses `venvs/anysplat`; weights `ff/weights/drivingforward/weights/weights_SF` (0.17 GB) | **yes** (depth and Gaussian nets only; pytorch3d stub) | 640x352, 6 cameras: **1.7 s per rig timestep**, MPS 5.2 GB (volumetric fusion) |
| **CUT3R** (CUT3R @ 8bc15dc) | CC BY-NC-SA 4.0 (code and weights) | `venvs/cut3r`; `ff/weights/cut3r/cut3r_512_dpt_4_64.pth` (3.2 GB) | loads and runs after a RoPE fix (the pose token sits at position -1). **The front stream (79 frames) ran out of MPS memory at the 5.9 GB cap**: `forward_recurrent` keeps every frame's output on the GPU | not measured yet |

## AnySplat alignment to our poses

A Sim(3) per chunk from the predicted cameras (`ff_init convert`) gives the following median residuals:
- front: 4-8 cm and 0.1-0.2 deg, scale consistent (22-24)
- side lenses: 0.1-0.5 m and 0.1-1.4 deg
- rear: 0.5-1.2 m, scale drifts (14-36)

## Held-out quality as-is, no fitting (V7 protocol)

| init | v1 fit dB | SSIM | v2 fit dB |
|---|---:|---:|---:|
| our default depth cloud (`base0001`, 1 step) | **20.97** | **0.751** | **20.87** |
| AnySplat native gaussians | 20.42 | 0.717 | 20.04 |
| AnySplat per-pixel points to our init format | 20.70 | 0.750 | 20.70 |
| DrivingForward native gaussians | 20.24 | 0.714 | 20.10 |
| DrivingForward points | 20.52 | 0.749 | 20.54 |
| *fitted, default init: 1 000 / 2 500 / 5 000 (V7 auto) steps* | 22.41 / 22.73 / 23.36 | 0.767 / 0.783 / 0.806 | 23.28 / 23.67 / 24.54 |

So far, zero-shot, neither feed-forward draft beats our own ground-scaled DA-V2 cloud as a starting point. The
warm-start test (`--init-npz`) is not done yet. The first try is void: splat_fit labelled ground by `z < 0.25` and
marked 89 % of AnySplat's gaussians as ground, and the ground-flat prior then wrecked the fit. The fix is in place:
`ff_init` now writes a `ground` label (from the road/sidewalk mask) and `splat_fit --init-npz` uses it.

## Code (this branch)

- `pipeline/lite/ff_init.py`: `prep`, `convert` (Sim(3) alignment, native or points), `stream` (snapshots of the
  growing scene), `auto` (prep, then the model's venv, then convert)
- `pipeline/lite/ff_models/{anysplat,drivingforward,cut3r}.py`: model runners, numpy + torch only
- `pipeline/lite/ff_sheet.py`: multi-column held-out sheets
- `pipeline.build --init ff:<model>`: adds an `ff init` step and passes `--init-npz` to splat_fit. Wired but not run
  end to end. With the default `--init depth` the receipts do not change.
- `splat_fit`: a warm start honours a `ground` array in the npz

## Resume

Work dir `dashsplat-work/ff`: `run.sh <name> <steps> [--init-npz X]` (fit plus eval), `asis.sh`, `infer.sh`. The views
cache `views-20-25g.npz` and the converted `anysplat/{native,points}`, `drivingforward/{native,points}` splats are
kept. The raw `pred.npz` files were deleted to save disk; `infer.sh anysplat --out ff/anysplat --group lens --chunk 8`
recreates the AnySplat one in about 4 min.
1. `run.sh asP1000 1000 --init-npz ff/anysplat/points/splats.npz`, then asN1000 (native, now labelled) and 2 500 steps,
   compared with base1000 / 2500 / 5000. Optionally the same for DrivingForward points.
2. CUT3R: move each frame's outputs to the CPU inside the loop (write a per-frame loop instead of `forward_recurrent`),
   then measure fps and `ff_init stream` snapshots at 21-25 s (score with `asis.sh <name> <npz> <tau>`).
3. Sheets `report/ff-*.png`, recommendation, and whether to keep `--init ff:anysplat`.
