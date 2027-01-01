# Ground in 3D, curbs and photo-textured meshes (Task T, lite tier)

Four stages, all CPU except the optional splat-depth render:

```sh
RS=...; SCENE=$RS/scene; export OMP_NUM_THREADS=2
nice -n 10 .venv/bin/python -m pipeline.lite.heightfield --root $RS --t0 20 --t1 30 --out $RS/work-texture   # 5 cm heights + curbs
nice -n 10 .venv/bin/python -m pipeline.lite.ground3d --root $RS --t0 20 --t1 30 --heights $RS/work-texture/heightfield.npz \
    --out $SCENE/ground --refine-pitch                                       # photo atlas projected at the real heights
nice -n 10 .venv/bin/python -m pipeline.lite.texmesh --root $RS --t0 20 --t1 30 --work $RS/work-texture --scene $SCENE [--facades]
PYTHONPATH=$THIRD/metalsplat-84e8c3a/src nice -n 10 .venv/bin/python -m pipeline.lite.texeval --root $RS --scene $SCENE \
    --flat-ground <flat atlas dir> --out $RS/work-texture/eval.json        # held-out check (needs work-splat/splats.npz)
# tools: pipeline.lite.splat_depth (depth rendered from fitted splats), pipeline.lite.mesh_tearing (surface.json shard metrics),
#        pipeline.lite.raster (numpy triangle rasteriser used by texmesh / texeval)
```

## 1. Depth source for geometry: DA-V2 per frame wins on this footage

hf5min t = 20-30 s (worker P's build `dashsplat-work/hf-p`, read-only; outputs in the shadow roots `hf-t`, `hf-ts`).
(a) the lite DA-V2-Small depth (per frame, scaled to the flat ground), (b) depth rendered from worker S's fitted
splats (`splat_depth.py`: 555 k gaussians, raw pose, expected z / alpha, alpha > 0.6, resampled to the 724x469 lens
grid; 630 maps in 17 s).

Cross-frame consistency (`depth_consistency.py`, median AbsRel of a point moved 2 / 8 m along the drive):

| lens, pixels | DA-V2 +2 m / +8 m | splat depth +2 m / +8 m |
|---|---|---|
| front, all static | 0.4 % / 0.9 % | 2.6 % / 6.4 % |
| front, structures + vegetation | 2.2 % / 5.6 % | 4.2 % / 9.7 % |
| right pillar, structures | 11.7 % / 25.4 % | 9.4 % / 12.0 % |
| left repeater, structures | 9.3 % / 25.7 % | 18.2 % / 36.2 % |

Splat depth is not the multi-view consistent depth one would expect: the photometric fit models the road and
surroundings as layered, semi-transparent fuzz (ground splats median opacity 0.1, spread +-15 cm), so a rendered ray
stops early: road depth comes out at 0.75x (front) to 0.5x (repeaters, rear) of the ground plane, and the median
(alpha = 0.5) depth, measured by depth peeling in 40 slices, is no better (0.76x / 0.48x).

Height fields from each (`heightfield.py`): DA-V2 cell spread 1.9 cm, road roughness 0.97 cm (0.38 cm after the
road smoothing below), road at z = 0; splat depth spread 2.4 cm, roughness 4.1 cm and most of the ground lifted
by more than 30 cm. TSDF meshes (`surface.py`, same window, `mesh_tearing.py`, near layer): structures 51 % of the
area in shards < 1 m2 with DA-V2 vs 31 % with splat depth, but 15 vs 18 m of open boundary per m2 and 3.2x the
area / 4x the triangles from fuzz (13.5 M triangles per km): both are shard soup in a render from the photo poses.
**Decision: DA-V2 depth for the ground and curbs; neither source makes TSDF walls.** The GPU tier fixes it at
the source (PGSR-style depth/normal regularised splats, research/08 §3), not here.

## 2. Ground height field and curbs (`heightfield.py`)

Ground pixels (Cityscapes road / sidewalk / terrain, not movers, z < 20 m, stride 2) of every keyframe are lifted
and binned into 5 cm cells within 20 m of the path, in 40 m path windows (bounded memory); per cell median, MAD,
label votes; small holes (<= 0.5 m) filled per label; Gaussian smoothing *within each label* (road 0.6 m,
sidewalk / terrain 0.2 m) keeps the steps sharp. Curbs: road cells next to sidewalk / terrain, step = median height
15-45 cm into the other side minus 15-45 cm into the road; 8-25 cm steps are linked (connected components in
path arclength x lateral offset, gap <= 3 m), resampled every 0.5 m and smoothed; `curb: true` when >= 30 % of the
top side is labelled sidewalk (Vistas "Curb" / "Curb Cut" map to sidewalk 1 in N1, perceive/segmodels.py: no
separate curb id is written, so the boundary + height step is the detector). The field is then made crisp:
12 cm either side of a curb line takes the road / top height. Output `work-texture/heightfield.npz`,
`curbs.json` (format `dashsplat-curbs` v1: N4-style `road_edge` lines with `curb_height`, `top`, `toward_top`).

hf5min 20-30 s: 636 views, 21.7 M points, 22-48 s; 1.33 M cells measured; 12 curb lines, 250 m, median heights
9-15 cm (Florida curb-and-gutter is ~15 cm: monocular depth likely under-measures a little). Projected back into the
photos the road and top lines sit on the visible curb faces (`report/textured-curbs-overlay.png`, yellow = road
height, magenta = top). HW3 (`hw3-p`, 0-30 s, 4 lenses, 596 views): 22 lines, 142 m, 9-22 cm; the right-hand curb
lines on the back / repeater views follow the curbs, some short ones sit on driveway and lawn edges (previews only
in `hw3-p/t-texture/preview/`).

## 3. Atlas on the real ground (`ground3d.py`)

ipm_atlas's views, scores, exposure gains and blending, unchanged, but each texel is projected at h(x, y) (node
spacing 4 texels instead of 8), and every tile's `grid` carries the heights (65x65 = 16 cm within 1 m of measured
cells, 9x9 elsewhere; viewers already read any grid size). Unknown areas ease to the ego path's height. hf: 141
tiles, 170 s (+ lane pitch), 81 tiles at 65x65, ground.json 2.4 MB.

## 4. Textured meshes (`texmesh.py`) and viewer

Curbs: vertical face road -> top along each curb line + 0.25 m top strip. Facades (`--facades`, off by default):
Hough line segments on the 10 cm density of building / wall / fence points, vertical planes from the height field
to the 90th-percentile height, kept only if photo-consistent (median NCC >= 0.45 over up to 8 frontal views) and
mostly labelled structure in those views (hf: 28 candidates -> 4; HW3: 131 -> 9). Per triangle: z-buffer
visibility on the 724x469 grid (`raster.py`), not sky / mover, not behind something the depth map puts in front,
facing (cos > 0.15), >= 24 px inside the lens mask; data = log projected area + log relative sharpness; ICM
smoothness; atlas exposure gains + per-view gains from shared triangles; edge-connected same-view charts cropped
from the full-resolution JPEG (<= 1 cm texels), shelf-packed into one WebP atlas per 50 m chunk (<= 4096 px).
`texmesh.json` (`dashsplat-texmesh` v1) is rewritten after every chunk; chunk file = float32 xyz (rel. origin) |
float32 uv (v = image row / height) | uint8 kind (1 curb face, 2 curb top, 3 facade) padded to 4 | uint32 indices.
hf: 1.7 k curb triangles, 5 chunks, 12 s, 80 kB of WebP.

Viewer: `render/texMesh.ts` streams the chunks (160 m around the focus, polls an incomplete texmesh.json) with
the atlas's colour path, visible in Live/photo mode with the ground; `?texmesh=0` off. main.ts hook: 10 lines.

## Validation (hf5min 20-30 s, 77 held-out views of the splat fit, raw poses)

PSNR, masked (no sky / movers); "fit" = after a per-image affine colour fit (splat colours live in the front
lens's space, textures carry the atlas gains). "mesh px" = pixels the meshes cover.

| variant | raw | fit | fit, mesh px |
|---|---|---|---|
| splats alone | 21.53 | 22.67 | 24.81 |
| flat atlas + non-ground splats (today's Live) | 20.24 | 22.34 | 24.59 |
| 3D atlas + non-ground splats | 21.09 | 22.43 | 24.56 |
| 3D atlas + textured curbs + splats | 21.08 | 22.42 | 24.52 |

The height field is a measurable gain over the flat atlas (+0.85 dB raw, +0.09 fit); curbs are neutral in PSNR (a
thin band) and show as real 3D steps (`report/textured-curb.png`, HW3 likewise). Nothing beats the splats alone on
held-out PSNR: they were fitted per view with per-lens colour, the atlas blends lenses with residual exposure and
view-switch bands. Facade planes cost 0.1-0.4 dB and look like per-triangle patchwork (`report/textured-facade.png`:
1 deg pose errors between the views that texture neighbouring triangles), hence opt-in. Pictures:
`report/textured-{chase,curb,facade,heldout,curbs-overlay}.png`.

## GPU tier (same formats)

- Geometry: splats trained with PGSR-style multi-view depth/normal consistency (re-implement in gsplat: PGSR, GOF,
  2DGS-reference code are Inria-licence derived, research only; MetalSplat ships a 2DGS renderer under MIT that
  could serve the lite tier), road as its own height-field sub-model fitted to that depth; then TSDF from rendered
  depth for structures (`surface.py` unchanged) and `heightfield.py --depth <rendered>` for ground and curbs.
- Poses first (Task Q / BA): the 1 deg per-view errors are what make facade textures patchy.
- Texturing: all frames at full resolution (not keyframes), mvs-texturing (BSD-3, MRF view selection + global /
  local seam levelling) on the decimated meshes, KTX2 (Basis) instead of WebP; `texmesh.py`'s chunk format and
  viewer layer stay. Masks at native resolution (Mask2Former, a separate Vistas curb id would replace the
  boundary heuristic).
- Cost: CPU minutes per drive-minute for heights / atlas / texturing; the geometry cost is in the splat fit
  (SPLAT.md).

## Limits

Lite curbs come from monocular relative depth (heights ~10 % low, a few false lines on lawn / driveway edges);
grass relief is noisy (0.2 m smoothing); the curb top strip can float where the lawn dips; facades need better poses;
only keyframes with masks (side lenses every 2nd) texture the meshes.

## Atlas de-banding (V6, default; `--no-deband` restores V5)

Banding on the road (a stripe per keyframe, ~1.15 m apart at 20 m/s) was confirmed on hf-v5: the owner map of the atlas
(`report/v6-owner-atlas.png`, `ipm_atlas --owner-dir`) is a stack of ~1 m strips across the lane, and the along-track lane
luminance (`banding_eval.py`, `report/v6-banding.png`) is a sawtooth of +-4 % with its spectral peak at 1/keyframe spacing.
Fix (`atlas_blend.py`): per-frame, per-lens exposure + radial vignetting (c1 r^2 + c2 r^4) fitted by robust least squares
on road-only overlaps (chroma kept per lens, not per frame), then the top-k (16) views per texel blended: low frequencies
(sigma 0.2 m) with a wide score weight (tau 0.35), border feathering and a soft median against glare; high frequencies
from the sharp weights (tau 0.07).

| hf-v5 20-30 s | V5 | V6 |
|---|---|---|
| banding peak power / median (at 1/1.15 m) | 637 | 46.5 |
| band rms, % of lane luminance | 1.02 | 0.41 |
| road PSNR raw / fit (44 held-out views, all lenses) | 22.52 / 26.84 | 22.63 / 26.65 |
| front lens road PSNR raw / fit | 23.90 / 26.28 | 23.73 / 25.98 |
| front paint grad ratio | 0.78 | 0.72 |

Held-out PSNR is not improved: it rewards a view-dependent copy of the nearest keyframe (wet reflections included).

## Source choice by measured quality (V9, default; `--select score` / build `--no-quality-select` restore V6)

The lenses are not equal (HW4 front 2896 px, five 1448 px fisheyes; soft fisheye periphery; wet-road reflections), and
a fixed "front first" rule fails where the front cannot see. `quality.py` gives every candidate (view, ground node) an
effective ground resolution: pixel footprint + lens blur b0 (1 + k r^2) + per-lens rotation sigma x focal, mapped to
the ground through the inverse Jacobian of the projection (so range and grazing angle count), plus motion blur over
the exposure (camera translation and rotation, 3 ms assumed) and the clock sigma x the point's ground motion, plus
mount position sigma; q = -log(worst-direction metres) - 0.5 max(0, log(sin 25 deg / sin elevation)) (grazing rays:
view-dependent reflections). Sigmas: `calib/sync.json` of a refined rig, else the calibration library entry of the
rig's profile; a rig whose clock offset disagrees with the library widens that lens's time sigma by the disagreement.
On hf-v3's prior rig that is the back camera: library -478 ms, rig 0 ms, i.e. the back frames are placed 9.5 m
from where they were taken (the V4 splat finding), so quality mode never uses them on the road. The exposure fits still
pair views by pixels per metre (every lens takes part in the colour match). `--v9` also takes the high frequencies
from only the top 3 views per texel and, on lane paint (sharp-weighted Vistas paint share, dilated 10 cm), the low
band from the sharp weights too (a 10-15 cm line lives largely below V6's 0.2 m low-pass, which smeared it).

Per-texel source lens (`report/v9-source-lens.png`, 40 m at t = 24 s): V6 is a patchwork of all six lenses with the
mis-timed back camera owning strips of the ego lane (its hedge and sky smear across the lane); V9: front owns the
ego lane ahead (owner range ~6.6 m: the closest road the front sees past the hood), the pillars own the adjacent
lanes, shoulders and verges; repeaters and back fill only gaps (share of the window: front 23 %, pillars 77 %).

hf-v9 (= hf-v8 inputs) 20-30 s, held-out protocol: the 77 splat_eval held-out keyframes (k % 8 == 4, now all six
lenses) are **left out of the atlas** (`--exclude-held 8`, so the score is not a copy of the scored frame), viewer
rendered from their poses (`demo.ts --roadeval`), `road_eval.py`; `banding_eval.py` on the same atlases.

| atlas | road PSNR raw / fit | paint fit | front paint grad | front road raw | pillars road raw L / R | banding peak / band rms % |
|---|---|---|---|---|---|---|
| V6 | 22.49 / 26.97 | 22.12 | 0.83 | 23.86 | 18.58 / 21.55 | 72.8 / 0.90 |
| V6 without the back lens | 22.63 / 26.98 | 22.21 | 0.91 | 24.18 | 18.60 / 21.46 | 90.4 / 0.59 |
| V6 + top-3 HF + sharp paint | 22.46 / 26.97 | 22.11 | 0.93 | 23.79 | 18.60 / 21.52 | 65.3 / 0.91 |
| quality select only | 22.85 / 27.14 | 22.47 | 0.98 | 24.34 | 19.51 / 22.18 | 85.3 / 0.40 |
| **V9** (quality + top-3 + sharp paint) | **22.80 / 27.14** | **22.47** | **1.06** | 24.26 | 19.50 / 22.18 | **66.9 / 0.40** |

V9 wins on every summary number: road +0.31 dB raw / +0.18 fit, front paint gradient 0.83 -> 1.06 (V6 on hf-v5 had
lost 0.78 -> 0.72), the keyframe band halved (rms 0.90 -> 0.40 %; the peak ratio is relative to a lower floor:
broadband 0.3-3 cy/m rms 2.03 -> 0.78 %). Dropping the mis-timed back lens explains about half of the PSNR gain; the
rest is the pillars (+0.9 / +0.6 dB raw) and the front. Repeater and back held-out views lose 0.1-0.35 dB fit (their
own lens no longer textures the road they look at). Road Laplacian energy (lap_ratio) falls 0.31 -> 0.24: less
cross-lens ghosting texture, also a little less real asphalt grain. `report/v9-heldout-road.png`: photo | V6 | V9.

## TOP: seam levelling (default; `--no-top` restores V9)

Seen from above (map / top-down camera) the atlas showed its tiles and holes: rotated patches with exposure steps,
cut-outs where the splat ground showed through, and on demo-hf60 almost no atlas on the ego lane itself. Measured
with `seam_eval.py` (tiles within 15 m of the path; tile-border colour step per 0.64 m piece vs. the same measurement on
lines 2.56 m inside the tiles; hard alpha edges; coverage). Causes found, in `ipm_atlas.render_tile`:

1. **View ranking ignored validity.** A tile kept the views that rank top 6 at some node by score alone, then the 16 best
   by peak score. Under the path the top views are the side lenses, whose body / mover / occlusion masks reject the
   texel; a stopped car's dozens of identical frames all see the same lead car. Those texels had no source although
   lower-ranked views saw them: holes along the whole ego lane (lane profile 1.3 % textured on demo-hf60 0-60 s) and
   behind traffic. With the quality score each view is best near where it was taken, so a tile on a curve has 50-90
   rank-1 views; the 16-view cut dropped most of them, and neighbouring tiles blended different view sets: steps at
   the tile borders.
2. **Tile-local filtering.** The 0.2 m low-pass (sigma 10 texels) saw only the 8-texel gutter beyond the border
   (reflected), and the edge ramp treated the tile border as an edge of every view.
3. **Hard alpha** wherever the atlas ends (`have` is binary).

Fix: views are ranked only where the node is valid for them (ground label, no mover, not occluded); every view that
ranks top 8 at some node streams into a per-texel top-8 blend (`atlas_blend.TopKBlend`: memory of 8 views, no 16-view
cap, a soft cut 0.15 above the 9th score so the result depends on the texel's own candidates, not on the tile);
tiles render with a 32-texel margin cropped to the format's 8-texel gutter; ramps pad the tile border by repetition.
Then `atlas_seams.py` (run by `Atlas.run` from lossless `raw/` copies, also standalone with `--out`): per shared
border the strip means (0-8 cm either side, opaque) are compared, smoothed along the border (0.4 m) and each tile
moves half-way with a weight easing to 0 at 2.5 m inside (a smooth log offset: texture and paint kept; steps
> 0.35 log are left alone); enclosed holes < 0.5 m2 are filled from the surrounding colour and flagged **predicted**
(provenance 127); remaining atlas edges get a 0.3 m alpha feather computed on the 3 x 3 tile neighbourhood. Format
unchanged (FORMAT.md v1). Cost: tiles about 2.5x slower (demo-hf60 0-60 s: 93 min on the busy Mac vs. 20).

| demo-hf60 0-60 s (seam_eval) | before (V9) | TOP |
|---|---|---|
| tile border step median / p90 (log lum.) | 0.0159 / 0.0922 | 0.0051 / 0.0235 |
| control (inside tiles) median / p90 | 0.0064 / 0.0419 | 0.0068 / 0.0443 |
| border p90 / control p90 | 2.20 | 0.53 |
| border pieces with a step > 5 % | 20.5 % | 3.3 % (control 8.6 %) |
| opaque / covered within 15 m of the path | 77.4 / 77.4 % | 94.1 / 94.8 % |
| hard alpha edges, m per 100 m2 | 37.0 | 0.0 |
| ego-lane profile textured (banding_eval) | 1.3 % | 98.7 % |

Held-out (20-30 s, `--exclude-held 8`, 132 views of all six lenses, `demo.ts --roadeval`, `road_eval.py score`):

| atlas | road PSNR raw / fit | paint raw / fit | all-valid fit | paint grad | lap | banding band rms % / hf rms % |
|---|---|---|---|---|---|---|
| V9 | 24.01 / 27.99 | 20.92 / 23.27 | 24.21 | 0.92 | 0.55 | 0.41 / 1.11 (profile 2 % textured) |
| TOP | 23.90 / 28.09 | 20.50 / 23.37 | 24.06 | 1.10 | 0.62 | 0.40 / 0.66 |

Fit PSNR, sharpness and banding improve; raw road / paint PSNR fall 0.1 / 0.4 dB because the atlas now covers road
that the per-view-fitted splats drew before (TEXTURE.md validation: nothing beats the splats alone on raw held-out
PSNR). The keyframe band is the V9 level (0.40 %); `peak_ratio` rises (9.7 -> 262) because V9's profile was almost all
holes and TOP's broadband floor is lower (hf rms -40 %), not from a stronger band (rank 16 instead of 8: 0.385 %).
Pictures: `dashsplat-work/demos/topdown/v-top/atlas-{before,after}-{stop,turn,highway,intersection}.jpg` and
`atlas-{before,after}-chase-*.jpg`. Remaining: road genuinely never seen (behind the lead vehicle while stopped) stays
a feathered hole over the splat ground; a few sawtooth edges where a view's coarse-node mask ends.
