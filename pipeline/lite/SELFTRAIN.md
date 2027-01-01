# Self-training pilot (V12): the 3D map relabels frames, LoRA fine-tunes the segmenter

Research/11 section E, run 2026-11-25 on hf5min (HW4, Hugging Face drive), MPS, `nice -n 10`, `OMP_NUM_THREADS=2`.
Code: `pipeline/lite/selftrain.py` (one stage per process). Work files: `dashsplat-work/v12/` (not in git).

**Result: the adapter is rejected.** It wins two more hand boxes, but it does so by making thin masks fatter, and
it is worse on the held-out boundary measure (paint, curb) and slightly worse on held-out sign and light IoU. The
perceive flag (`--seg-lora`) and the builder stage `selftrain` were **not** wired, because the gate said no. The
loop itself (relabel, train, gate) works and is reusable.

## The loop

```
perceive (base Mask2Former Vistas, 1448x938 single pass)        stage infer   --tag base   (915 views, t = 0-60 s)
  -> fuse t = 0-40 s views only (bake-off frames removed)       stage fuse    --name train
  -> pseudo-labels on 307 training frames                       stage labels
  -> LoRA fine-tune                                             stage train   --name r8
  -> infer the adapter on held-out + bake-off frames            stage infer   --tag lora --lora v12/lora-r8
  -> fuse t = 42-60 s for both models, score, verdict           stage fuse --name held / stage score
  -> sheets                                                     stage sheets
```

Pseudo-label rules (`pseudo_label`):

- Every grid pixel is lifted to 3D with **the frame's own depth**, so the label is z-buffered by construction. It takes
  the label of the fused voxel it lands in only when the voxel has conf >= 0.7 **and >= 3 agreeing views** (a
  separate pass counts, per voxel, the views whose own label equals the voxel label: `agree.npy`).
- A 1 px band where two voxel classes meet is ignored (a depth error at a boundary picks the wrong voxel).
- Accepted thin instances (`instances.json` status `observed`: 7 poles, 10 signs, 9 lights, 1 street light) are
  rendered (cylinders as poles, plates as sign / light faces), occlusion-tested against the frame depth, and
  **registered per view**: the 2-D shift (<= 16 px) that best overlaps the model's own pole / sign / light pixels
  is applied, and an instance with best IoU < 0.25 is skipped. Without this, signs landed ~35 px off (pose error).
- Road pixels on bright paint in the ground atlas (luminance top-hat over 1 m, observed texels) become `paint`.
- Everything else is 255 (ignore): sky, every vehicle and person (the voxel map drops them), voxels without
  agreement.
- Disagreement with the model's own mask is kept only on strong evidence (conf >= 0.85 and >= 5 agreeing views, or an
  instance / atlas source). A voxel label never overrules the model's paint / pole / light / sign (a 25 cm voxel
  cannot judge a sub-voxel class).

Numbers: 307 training frames, 17 % of pixels labelled (16.7 M), 91 % of those agree with the base model, 0.66 M weak
disagreements and 0.45 M sub-voxel disagreements dropped, 15.6 M kept: 14.4 M road, 0.48 M atlas paint, 0.34 M fence,
0.22 M each sidewalk / vegetation / terrain, 36 k pole, 17 k each sign / light, 3.6 k building (69 k pixels from
instances). Sheet `report/v12-labels.png`: the map labels mostly the ground; things above it are sparse.

Training (`stage_train`): peft LoRA rank 8 (alpha 16, no dropout) on the pixel decoder (value / output projections,
FFN), the transformer decoder (q, v, FFN), the mask embedder and the last Swin stage; 0.69 M trainable of 216 M
(0.32 %). The 65 Vistas class-x-mask probabilities are pooled into 20 groups (19 Cityscapes + paint) and trained with
class-weighted NLL (inverse square root of frequency, capped at 10), ignore 255. 896x576 crops of the 1448x938 frame,
hflip, AdamW 2e-4, 2 epochs = 608 steps, 37 min at 3.7 s/step, MPS peak 4.99 GB (1024x640 crops hit 7.1 GB). Loss
0.71 -> 0.30.

## Evaluation (and how weak it is)

| | base | LoRA |
|---|---|---|
| held-out IoU vs base's held-out 3D map: road / sidewalk / terrain | 0.992 / 0.857 / 0.737 | 0.991 / 0.861 / 0.741 |
| ... pole / light / sign (3.7 k / 2.3 k / 2.8 k px) | 0.840 / 0.936 / 0.909 | 0.846 / **0.930 / 0.894** |
| held-out self-consistency (each model vs its own 3D map): pole / sign / sidewalk | 0.840 / 0.909 / 0.857 | 0.856 / 0.894 / 0.875 |
| bake-off boxes hit (86 boxes): vehicle / pole / sign / light | 32 / 22 / 12 / 9 | 32 / **23** / 12 / **10** |
| bake-off mean covered fraction: pole / light | 0.50 / 0.44 | 0.58 / 0.53 |
| bake-off pole/sign/light/vehicle pixels outside every box, per frame | 2537 | **3448** |
| boundary on a strong image edge, held-out front (pole / sign / light / paint / curb) | 0.866 / 0.921 / 0.976 / 0.899 / 0.864 | 0.854 / 0.929 / 0.972 / **0.700 / 0.837** |
| same, bake-off front frames | 0.898 / 0.951 / 0.991 / 0.741 / 0.915 | 0.892 / 0.888 / 0.965 / **0.520** / 0.909 |

Gate (`verdict`): reject if any class with >= 1000 held-out labelled pixels loses > 0.005 IoU, any bake-off class
loses a box, or any thin class's boundary-on-edge share drops by > 0.02. Fails on light (-0.006), sign (-0.015),
paint (0.90 -> 0.70) and curb (0.86 -> 0.84). Sheets: `report/v12-heldout.png` (yellow = changed where no 3D label:
mostly a wider rim along paint lines), `report/v12-bakeoff.png`.

What reads as a gain is fattening: more box pixels covered, a third more class pixels outside the boxes, boundaries
moved off the image edges. The likely causes are the label sources (fat 25 cm voxels and 8 cm instance cylinders
rendered over thin poles; atlas paint ~1 texel wider than the line and smeared by pose error) plus the class weight
cap of 10 on pole / sign / light, which rewards covering more pixels.

Why these numbers prove little:

- **Small held-out set.** The drive is slow for 0-40 s (854 of the 923 views) and fast after, so the 42-60 s window
  has 42 views and its 3D map 8 438 voxels (3 992 with >= 3 agreeing views). Held-out thin classes have 2-4 k
  labelled pixels; one sign is a few hundred.
- **The held-out reference is the base model's own map.** It is multi-view filtered, but it is base's labels, so
  it favours base. The symmetric check (each model vs its own map) is mixed (pole, sidewalk up; sign down); neither is ground truth.
- **Overlap.** 8.2 % of held-out labelled pixels fall in voxels that the training map also has (places seen in both
  windows). Not removed from the score.
- **Bake-off frames are inside the training window** (t = 20-38 s). Their own masks and every training frame within
  +-1 s were excluded, but the same places were labelled through the training map, so the boxes are not held out.
  Boxes were drawn by one person, 86 in all; one box is 3-7 points of hit rate.
- The ground atlas used for paint labels was built from 0-60 s views (it is not model output, but it covers the
  held-out window). Paint is not scored by IoU (voxels cannot judge it); only by the boundary measure.
- One drive, one seed, one setting. No repeat runs.

## Licence

The teacher here is Mask2Former Vistas itself (its masks fused in 3D). Research/11 E2.6 warns that Vistas-derived
pseudo-labels carry the Vistas terms; the owner treats Vistas as non-commercial for this project. The adapter is
for this project only; do not ship it or the labels.

## What to try next (not done: the 3 h budget was used)

1. Thin labels: erode voxel labels of thin classes to their 2D-consistent core, render instance cylinders with the
   measured radius, drop atlas paint or snap it to the frame's own bright-line edges. Cap class weights at ~3.
2. A distillation term (KL to the frozen base on ignored pixels) so unlabelled classes cannot drift.
3. A real held-out drive (or the 60-110 s span once it has depth), and the gold boxes grown to ~100 with boundary
   polygons, as research/11 E2.2 asks.
4. Only if the gate passes: `perceive.py --seg-lora <dir>` (load with `PeftModel.from_pretrained(...).merge_and_unload()`
   as `selftrain.load_model` does) and an opt-in builder stage `selftrain` between `semantics` and a second perceive
   pass.

## Reproduce

```
W=~/orca/dashsplat-work/v12; P="nice -n 10 env OMP_NUM_THREADS=2 .venv/bin/python -m pipeline.lite.selftrain"
$P --stage infer --tag base --t0 0 --t1 60          # 50 min
$P --stage infer --tag base --views bakeoff        # then delete the bake-off frames' masks/semantic + paint
$P --stage fuse --tag base --name train --t0 0 --t1 40
$P --stage fuse --tag base --name held --t0 42 --t1 60
$P --stage labels
$P --stage train --name r8 --epochs 2              # 37 min, needs peft (installed in the shared venv)
$P --stage infer --tag lora --lora $W/lora-r8 --views held
$P --stage infer --tag lora --lora $W/lora-r8 --views bakeoff
$P --stage fuse --tag lora --name held --t0 42 --t1 60
$P --stage score --tag lora                        # -> $W/eval-lora.json
$P --stage sheets --tag lora
```
