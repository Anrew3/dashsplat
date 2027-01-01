# Performance: faster without losing quality

Every speed-up here comes with a **parity check that must pass before it is adopted**. A change that is faster but
fails its check stays off, however good the speed number looks. Expected gains are planning numbers with their
basis; replace them with measurements (receipts, `--profile` timings) before quoting them.

Covers the rented-GPU session (pipeline/cuda/session) and the 16 GB fanless MacBook Air, which is where the product
must run (PLAN "TIERS REVISED").

## The parity rules

| Kind | When it applies | Pass condition |
|---|---|---|
| **bitwise** | a change that should not change any number: caching, scheduling, lossless I/O, receipts, parallel CPU stages with the same code | output bytes (or decoded pixels / arrays) identical: `cmp`, `np.array_equal`, `sha256` |
| **splat** | anything touching fitting or rendering | `pipeline/lite/splat_eval.py` on the fixed held-out views (protocol v2 with `--sky`), same window and seed: `all.psnr_fit` and `all_v2.psnr_fit` within noise, per-lens psnr_fit none worse than 2 x noise, `ssim_fit` within 0.002 |
| **road** | anything touching the ground atlas or viewer composition | `pipeline/lite/road_eval.py score`: `psnr_road_fit`, `psnr_paint` within noise, `grad_ratio` not lower by more than 0.02; `banding_eval.py` `band_rms_pct` not higher |
| **mask** | segmentation numerics (precision, conversion, batching) | per-pixel label agreement with the reference path >= 99.5 % on >= 50 held-out frames from 3 lenses, thin-class IoU (pole, sign, light, curb, paint) within 0.5 pt, research/10 box hit rates unchanged |
| **depth** | depth numerics | AbsRel between new and reference output <= 0.5 % after scale/shift alignment, and the splat check on a fit that uses the depth prior |
| **student** | a trained model replacing a teacher | the task metric on held-out time ranges (DSEG: teacher agreement + research/10 boxes + V11 boundary metric; DDEPTH: AbsRel / delta1 vs fused teachers) AND the end-to-end splat + road checks of a lite build |

**Noise** is measured, not assumed: run the reference configuration twice with different seeds (or twice with the
same seed where the backend is nondeterministic) on the same window; noise = |difference|, floor 0.05 dB PSNR. A
result "within noise" means |delta| <= max(2 x noise, 0.05 dB). On the shared Mac, timing comparisons alternate
A/B/A/B back to back and report medians with the watchdog line (see "Shared machine").

## GPU session (RunPod)

| # | Speed-up | Expected gain | Parity check | Status |
|---|---|---|---|---|
| G1 | **Two GPU lanes on one card** (reference build next to teachers/students; plan.py packs them by VRAM estimate) | session wall 5.4 h serial -> 3.7 h on an L40S (plan dry run): -32 % time and money | results: none needed (independent jobs, own seeds); check that no job's per-step time inflates > 25 % vs its solo estimate, and no OOM (receipts: peak_alloc_gb) | in the kit |
| G2 | **GPU type by price/performance**: L40S community $0.79/h (48 GB) vs A100 80 GB community $1.19 vs H100 SXM community $2.69 (research/08 prices) | plan dry run, whole session: L40S $3.05 in 3.7 h; A100 PCIe $3.07 in 2.5 h; H100 SXM $4.49 in 1.6 h. Speed factors are research/08 guesses | none (same code); record the GPU in every receipt so numbers are never mixed across cards | L40S community default; A100 if no L40S or if NuRec needs headroom |
| G3 | **Community vs secure vs spot** | community is 28 % cheaper than secure for the L40S; spot cheaper still but interruptible (price not in research/08) | none; spot only with checkpoints (all jobs have them; the reference build loses at most one window) | community default; spot needs `--interruptible --rate` |
| G4 | **Re-download vs network volume** | network volume $0.07/GB-month: ~60 GB of envs + weights + data = $4.2/month to save ~15-20 min of bootstrap ($0.25-0.35 per session at $1.09/h). Break-even ~12-17 sessions/month; it also pins the pod to one datacenter (fewer GPUs to choose from) | bitwise (pinned revisions + dataset SHA256SUMS.json) | re-download (one session); revisit at > 10 sessions/month |
| G5 | **Batched, prefetched perception** (DataLoader workers decode JPEG while the GPU runs; batch 4-8 at fixed shape) | teacher passes are host-bound: PORT.md measured 1.7 of 2.5 s per keyframe as host work on L40S. 1.5-2.5x on teach_seg / teach_depth | mask / depth parity vs batch 1 (padding differs per size: batch only equal shapes, per lens). Difix: batch > 1 is broken upstream (README: VAE fails at batch 2) - never batch it | next change to the teacher loops |
| G6 | **Mixed precision where parity holds**: bf16 autocast for student training; fp16 teacher inference | 1.5-2x on SegFormer / DA-V2 steps; ~2x teacher throughput, half the memory | students: bf16 vs fp32 on 500 steps, loss curves within 1 %, held-out metric within noise. Teachers: mask/depth parity vs fp32 on 50 frames. **Splat fitting stays fp32** (gsplat backward and densification statistics; no parity evidence) | students bf16 (in the kit); teacher fp16 only after its check |
| G7 | **torch.compile** | students 1.2-1.4x after a 1-3 min compile; Difix-ref < 3 % (measured, README) - skip; Fixer 2x at 1024x576 (ROUND3: 261 -> 133 ms) but changes outputs by up to 3 levels | allclose 1e-3 on a fixed batch + the task metric within noise. Compiled Fixer only if its downstream gate (LOOP real-view gate) gives the same accept/reject | students: try in a later session; Fixer: eager until the gate agrees |
| G8 | **channels_last** for the conv parts (SegFormer decode head, Mask2Former pixel decoder, Difix VAE) | 5-15 % with AMP on Ampere/Ada [inference] | allclose 1e-3 + mask parity | try with G6 |
| G9 | **cudnn.benchmark** at fixed shapes | 5-10 % on convs | within noise (algorithm choice is nondeterministic); turn off for anything that must be bitwise | students on; evals off |
| G10 | **gsplat settings**: `packed=True` for > 1 M gaussians (less memory, often faster at large N), `radius_clip` of 0.5-1 px for far views, `absgrad` and `antialiased` stay as they are (they are quality choices that match metalsplat's AbsGS and antialias) | packed: memory -20-40 %, speed +-10 % [inference]; radius_clip 5-15 % | splat parity on one 10 s window at the full-tier settings; packed should be bitwise-close (same math, different layout): allclose 1e-5 on one render first | adapter now matches metalsplat's conventions (pixel-unit AbsGS, accumulated depth) and the `+=` bug is fixed; packed/radius_clip untested |
| G11 | **GPU video decode** (NVDEC via torchcodec / PyNvVideoCodec) and decode-once frame caching | frames job 6 -> ~2 min; more for every-frame jobs (instances `--video`) | H.264 decoding is bit-exact by spec, the YUV->RGB conversion is not: compare 20 frames per lens, max |diff| <= 1 level, else keep the CPU conversion. Caching: bitwise | cache in the kit (decode once, JPEG q95 shared by all teachers); NVDEC later |
| G12 | **Parallel CPU stages**: decode per (clip, camera) in a process pool; atlas / semantics on CPU while the GPU fits other windows | frames 6 -> 2 min on 8+ vCPUs; the reference build overlaps CPU and GPU stages | bitwise (same code, same inputs) | frames: sequential today, pool is a one-line change |
| G13 | **No recomputation**: build receipts (`--resume`), per-frame teacher label files, checkpoints every 500 steps on the pod volume, pinned HF cache with refs/main | a restart costs minutes, not the job; a second session reuses nothing but code (no network volume), so this is about interruptions | bitwise (receipt hashes are path independent, BUILD.md) | in the kit |
| G14 | **I/O formats**: uncompressed `.npz` per frame for labels (zip overhead small), memory-mapped `.npy` shards for training loaders, PNG compression level 1 for masks, WebP with its encoder threads for viewer tiles | loaders 2-3x on small files; mask writes 3-5x faster (bigger files) | bitwise on decoded pixels / arrays (all lossless; WebP tiles: lossy, keep the current quality setting and compare with the road check) | labels npz in the kit; shards later |
| G15 | **Deadline-aware runner + time boxes** | no paid minute is wasted on a job that cannot finish; results packaged before the guards act | none | in the kit |

## On the Mac (M5 Air, 16 GB, fanless)

| # | Speed-up | Expected gain | Parity check | Status |
|---|---|---|---|---|
| M1 | **Students replace teachers in perceive** (DSEG SegFormer-B2 instead of the Mask2Former Swin-L native pass) | perceive's hottest stage: native Mask2Former ~4 s/frame x 6 lenses (PLAN, PERF) vs SegFormer-B2 0.32 s (research/10): ~10x on segmentation, i.e. roughly -50 % of the lite build's perceive time | **student** rule: teacher agreement on held-out ranges, research/10 boxes (pole hit 0.91 for the teacher vs 0.74 for stock SegFormer: the student must land within 3 mIoU of the teacher), V11 boundary metric, then splat + road checks of a lite 20-30 s build | needs the session; perceive wiring is the follow-up |
| M2 | **Core ML / MLX conversion of the students** (coremltools, fp16, GPU/ANE; Apple already ships Core ML DA-V2 and Depth Pro 2 builds, research/13 A.4) | 2-4x over PyTorch MPS for SegFormer / DA-V2 [inference]; lower memory, cooler (ANE) | mask / depth parity vs the PyTorch fp32 student on 100 held-out frames; thin-class IoU within 0.5 pt | after M1 |
| M3 | **fp16 on MPS** for inference (perceive heads, Difix already fp16) | 1.3-2x and half the memory | mask / depth parity per model; Difix: SSIM vs fp32 >= 0.99 on 20 frames. fp32 stays for splat fitting and for any training on MPS (research/13: fp16 NaNs) | **Mask2Former: adopted** (`perceive --half`, default): 1.8x (4.92 -> 2.73 s/frame, same shared GPU), grid labels 99.90 % identical on 54 frames of 3 lenses (min 99.42 %), research/10 boxes identical hit rates (mean fractions within 0.1 pt), V11 boundary alignment within 1 % (see 'Measured'); plus batch 2 (`--batch 2`, labels bit-identical to batch 1): -13 % GPU time. DA-V2 depth stays fp32 (no depth / splat check run) |
| M4 | **Thermal-aware scheduling** on the fanless Air: one heavy GPU stage at a time, chunks of a few minutes, measure sustained (not burst) s/frame over >= 5 min; when throughput drops > 20 % from the first minute, pause briefly or shrink the batch | avoids the 20-40 % throttling loss of long runs [inference; measure: research/13 asks for a 5-minute sustained number] | bitwise (scheduling only) | design rule; builder already serialises stages |
| M5 | **Keyframe selection by novelty** (ego motion, image change, uncovered area) instead of a fixed 1 m spacing | 20-40 % fewer keyframes at stops and slow traffic [inference] | **only if parity holds**: splat check on the fixed protocol views (they stay fixed: the protocol defines them, not the selector), road + banding checks over the same window, and the pose gate unchanged | proposal |
| M6 | **Better init, fewer steps**: DDEPTH student depth prior / feed-forward init (NuRec, research/12) so the fit converges sooner | 20-40 % fewer fit steps at equal quality [inference] | splat check at equal wall time AND at equal steps | after the session |
| M7 | **Difix LoRA tuned to our renders** | not faster: better redraw for the same Mac cost (~1.6 s at 1024x576 on MPS, research/12) | its own gate: LPIPS better than stock, PSNR within 0.3 dB (research/13 D.3), then the LOOP real-view gate | session job |
| M8 | **Reuse, do not recompute**: receipts (`--resume`), cached perceive outputs per keyframe, the session's reference scene as the comparison instead of re-running long Mac fits | reruns of an unchanged stage cost ~0 | bitwise | builder already does it |
| M9 | **Shared-machine effect**: other sessions and apps (at the time of writing Blender at ~390 % CPU, swap 68 %) change every timing; respect the watchdog (`nice -n 10`, `OMP_NUM_THREADS=2`, MPS <= 6 GB, pause at CRIT) | not a speed-up: it decides whether a measured gain is real | timing A/B/A/B back to back with medians and the watchdog line; a gain smaller than the run-to-run spread under the same load is not a gain | rule |
| M10 | **Pipelined perceive** (`perceive --pipeline`, default): the next keyframe's JPEG decodes on one thread and the previous keyframe's CPU work (Vistas -> grid reduction, ground fit of the depth, instance tracking, PNG / npy writes) runs on another while the GPU runs the networks; one model load for all lenses (already so), cached keyframes skipped (already so) | host work was ~0.35 s of ~3.3 s per frame (profile: forward 2.7 s, depth 0.2, metric fit 0.07, raw->grid 0.05, decode 0.03-0.06, PNG 0.005); hidden behind the GPU now | **bitwise**: every mask / depth / json file byte-identical to the serial loop (fp32: 3 A/B rounds x 16 frames; fp16 batch 2 vs serial batch 1: 4 rounds x 14 frames) | **adopted** |
| M11 | **Atlas tiles on 2 forked workers** (`RS_ATLAS_WORKERS`, default 2; `ipm_atlas.ordered_map`): contiguous runs of tiles along the path per worker, records merged in tile order; also the lane-pitch search per front keyframe. The two exposure fits stay serial: their warm image cache along the path beats workers that reload it (measured 7 s serial vs 35 s parallel) | tiles -21 % (564 -> 446 s on hf5min 20-25 s with a busy CPU; OpenCV already used 10 GCD threads in the serial run, children run it single-threaded because GCD does not survive fork); lane pitch 12.1 -> 7.8 s | **bitwise**: all 258 files of scene/ground identical (tiles, prov, paint, ground.json, pitch.json; atlas.json minus its timing fields) | **adopted** (ground3d uses the same Atlas.run) |
| M12 | **ground3d reuses the atlas stage's lane-pitch table** (builder passes `--pitch-from scene/ground/pitch.json`) | one lane-pitch search per window instead of two (12 s per 5 s here; ~4 min per 30 s in the DEMO-C log under load) | **bitwise**: the search is seeded per frame and candidate; the table round-trips JSON exactly (same pitch offsets) | **adopted** |
| M13 | **pose_refine: exact pose memo + decode prefetch** (`refine.pose_at`): the finite-difference Jacobians perturb a few parameters per evaluation; only observations whose time / knot interval / knots changed are recomputed and spliced into the stored poses (`_pose_at` is element-wise: checked bit-for-bit on random splits). Video decode for the KLT tracks runs on a helper thread | 386 -> 269 s (-30 %) on hf5min 20-25 s; `_pose_at` cumulative 165 -> 43 s in the profile | **bitwise**: poses/ego.npz, calib/rig.json, refine/*.npz identical, sync.json identical apart from its timing fields (3 runs) | **adopted** |
| M14 | **Separable D-SSIM in the splat loss** (`splat_fit --ssim separable`, default): the 11x11 Gaussian window is g g^T, so two 11-tap passes over the five moment maps in one grouped conv give the same local means | SSIM forward + backward 46 -> 13 ms on an idle GPU (bimodal under contention); step split before: render 13 %, loss 18 %, backward 54 %, optimiser 11 %, data 4 % (no data stall) | **splat** rule, hf5min 20-25 s, builder settings (8500 steps), splat_eval v2 with --sky: reference = the builder's fit (old code) and a second fit with `--ssim conv` (noise: psnr_fit 0.033 dB, all_v2 0.042 dB, ssim_fit 0.000). Separable minus the mean of the two: psnr_fit +0.019 dB, all_v2 -0.001 dB, ssim_fit 0.000; per lens within 2 x that lens's run-to-run spread (worst left_repeater -0.15 dB vs a 0.10 dB spread) | **adopted**: step time 0.102 -> 0.090 s (-12 %, short A/B/A/B fits at 468 k gaussians, idle-ish GPU) |
| M15 | **instances over 2 forked workers** (`instances.py --workers`, `RS_INSTANCE_WORKERS`, default 2; keyframe mode only, the --video crop cache stays serial) | 104 -> 76 s (-27 %) on hf5min 20-25 s (34 seeds; the longest seeds bound it) | **bitwise**: instances.bin identical, instances.json identical apart from per-instance seconds | **adopted** |

## Measured on this Mac (Task PERF, 2026-11-25/26)

Benchmark: `pipeline.build --demo --vehicle modely-hw4-hfexport --no-calib-learn --window 20 25` on the HF dataset
(hf5min t = 20-25 s: 91 keyframes per lens x 6 lenses = 546 views, 8500 splat steps) into fresh scenes under
`dashsplat-work/perf/` (`base5` = the code before this task, `new5` = after). The Mac was shared the whole time
(Blender, the DEMO-C and MACGEN builds, other agents: load 2-40, swap 60-95 %, CRIT pauses), so every stage was
also timed as an A/B pair back to back (old code from a frozen copy, new code from the branch, same inputs; the
watchdog line is in `perf/x-ab-*.txt`). A/B numbers are what the speed-ups are judged on; the builder columns show
how much the load moves them.

| stage | before (A/B) | after (A/B) | gain | parity | builder base5 / new5 |
|---|---:|---:|---:|---|---:|
| perceive (36 keyframes, 3 lenses) | 136 / 162 s (3.4-4.7 s per frame) | 63 / 60 s (1.35-1.76 s) | **2.4x** | fp16: mask rule passed (M3); pipeline + batch: bitwise | 88 m 16 s / 13 m 36 s |
| pose_refine | 386 s | 269 s | **1.43x** | bitwise | 5 m 35 s / 2 m 21 s |
| atlas | 598 / 295 / 181 s (tiles 564 / 250 / 157 s) | 657* / 106 / 167 s (tiles 446 / 86 / 144 s) | tiles -9 to -66 %, median -21 % | bitwise | 12 m 03 s / 3 m 35 s |
| instances | 104 s | 76 s | **1.37x** | bitwise (bar timing fields) | 3 m 53 s / 58 s |
| ground3d | (not A/B'd: same Atlas.run as atlas + one lane-pitch search less) | | ~atlas | bitwise | 17 m 26 s / 8 m 37 s |
| splats (per step, 468 k gaussians) | 0.103 / 0.101 s | 0.086 / 0.094 s | **-12 %** | splat rule passed (M14) | 21 m 31 s / 11 m 45 s |
| semantics, backdrop, ingest, publish | untouched | | | | 2 m 13 s + 1 m 09 s + 23 s / 58 s + 1 m 33 s + 28 s |

Builder totals: base5 2 h 16 m + 21 m 31 s of splats (run separately: the frozen copy did not find MetalSplat) under
load 4-40 with many CRIT pauses; new5 43 m 57 s at load 2-21. End-to-end quality, new5 against base5 (all
differences come from the fp16 labels; every other change is byte-identical): masks/semantic 99.90 % identical over
all 546 views (every lens >= 99.86 %, thin-class IoU pole 0.98, light 0.94, sign 0.99, paint 0.99); splat_eval v2
psnr_fit 23.022 -> 23.058 dB, all_v2 24.397 -> 24.490, ssim_fit 0.808 -> 0.808 (noise 0.033 / 0.042 dB), per lens
-0.12 to +0.17 dB; banding_eval band_rms_pct 0.149 -> 0.151 (peak ratio 18.6 -> 18.0), seam_eval border p90 0.0232
-> 0.0216 (`perf/parity/e2e/`). road_eval needs the viewer renders and was not run.

\* first parallel version also ran the two exposure fits on workers: 35 s instead of 7 s (each worker reloads the
images a serial pass keeps warm), now serial again. Tiles are bound by OpenCV, which already used all 10 cores
through GCD in the serial run; forked children must run it single-threaded (GCD does not survive fork), so the
2-process gain depends on how busy the other cores are.

Profiles that chose the work: perceive per frame (fp32, shared GPU) 2.71 s Mask2Former forward, 0.21 s DA-V2,
0.07 s ground fit, 0.05 s raw-to-grid, 0.03-0.06 s JPEG decode, 0.04 s mask post-processing, 0.005 s PNG
encode; on an idle GPU fp16 batch 2 runs the forward in 0.92 s per frame (batch 1: 1.07 s, batch 3: 0.98 s and
5.6 GB). pose_refine: the rig solve's finite-difference Jacobian re-posed every observation each evaluation
(`rig._exp` 180 s of 437 s under cProfile), and windowed refines decode each clip from its start (cost grows with
`t0`; not changed). splat_fit step split (`RS_SPLAT_PROFILE=1`): render 13 %, loss 18 %, backward 54 %, optimiser +
priors 11 %, data 4 %, densify 1 % - no data-loading stall, no host-device copy worth removing; the D-SSIM convs
were the only cheap target. Atlas tiles: Gaussian low-pass of every candidate view per tile (`TopKBlend.add`) and
mask / image reads (LRU caches of 120 views thrash when a tile has ~300 candidates; a scan-resistant cache is the
next bitwise-safe step).

Not done here: DA-V2 fp16 (0.2 s per frame; needs the depth + splat checks), keyframe selection by novelty (M5:
needs perceive + atlas + splat re-runs behind its gate), Core ML conversions (M2, after the students).

### Projection for a 60 s clip (`--demo`, 6 lenses, every keyframe: ~4 360 views)

From the DEMO-C build (30 s, same flags, same shared Mac) doubled, with the measured factors applied:

| stage | before | after |
|---|---:|---:|
| perceive | 5 h 09 m | 2 h 09 m (idle GPU: ~1 h 20 m at 1.1 s per view) |
| pose_refine | 55 m | 39 m |
| atlas | 28 m | 23 m |
| semantics | 18 m | 18 m |
| instances | 36 m | 26 m |
| ground3d | 81 m | ~58 m |
| splats (6 windows) | 2 h 25 m | 2 h 08 m |
| backdrop | 39 m | 39 m |
| ingest, rig, publish | 3 m | 3 m |
| **total** | **~11.9 h** | **~7.7 h** (quiet Mac: roughly half of each) |

Scaling new5 (44 m for 5 s) by 12 gives ~8.8 h, an overestimate: a 5 s window's atlas and ground3d also pay the
44 m band beyond both ends of a 100 m path (about twice the tiles per driving second), its refine decodes 20 s of
video before the window, and its splats get 8500 steps per 5 s against 10 000 per 10 s window. Per unit, new5 ran
perceive at 1.3-1.6 s per view and the splat fit at 0.076-0.083 s per step (60 s: 60 000 steps, ~80 min).

So this task buys ~1.5x end to end with no quality change; one hour per minute of clip is not reachable on the Air
with the teachers. What is left: perceive's Mask2Former (M1 DSEG student: ~10x on that line, then M2 Core ML) and
the splat fit (~2 h per minute at 0.09 s per step x 10 000 steps per 10 s window: only fewer steps, M6, or fewer
views, M5, move it, both behind the splat check).

## Top five, by expected effect on the Mac version

1. **M1 students replace teachers** (~10x on segmentation, the slowest lite stage) - needs the session.
2. **M2 Core ML / MLX of the students** (another 2-4x on top, cooler on the fanless Air).
3. **G1 two lanes on one GPU** (-32 % session time and money) and **G2/G3 L40S community** (the cheapest card that
   fits every job) - they make the session that produces 1 and 2 cost about $3.
4. **G5 batched, prefetched teacher passes** (1.5-2.5x on host-bound inference; the same pattern speeds perceive on
   the Mac).
5. **M5 novelty keyframes** (20-40 % fewer frames) - only behind its parity gate.

Adopted in Task PERF (defaults, all behind their checks above): M3 fp16 + batch 2 Mask2Former, M10 pipelined
perceive, M11 atlas / ground3d tile workers, M12 one lane-pitch search, M13 pose memo + decode prefetch, M14
separable D-SSIM, M15 instance workers. Opt-outs: `perceive --no-half --no-pipeline --batch 1`,
`RS_ATLAS_WORKERS=1`, `RS_INSTANCE_WORKERS=1`, `splat_fit --ssim conv`.
