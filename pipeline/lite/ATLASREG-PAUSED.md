# ATLAS-REG: PAUSED

Findings so far (work dir ~/orca/dashsplat-work/atlasreg, demo scenes untouched):
- hf5min atlas = V5 flat (no de-band/V9/TOP), built with the refined rig (-478 ms back); only hf5min/scene/rig.json is stale (zero offsets). demo-hf60 = V9+TOP; demo-hf-turn = V9, no TOP.
- Reproduced MACGEN2 (25.19 vs 23.93). Excl-held A/B on hf5min (V5/V6/V9/TOP): TOP is best, none adds blur or misregistration; V9/TOP fix the front lens (+12 cm -> +1 cm along).
- Pillars register to <= 2 cm; front/repeaters/back are 12-40 cm off at raw pose (rig). Gap = composite drops sidewalk/grass ground splats (-3 dB there), atlas holes, and numpy eval aliasing (no mips).
- Road-only atlas (atlas_roadmask.py, viewer ?atlas=road, default "all") gives +0.12 dB hybrid on hf60.

Resume: run atlas_composite_eval.py --ss 3 (supersampled, mip-like) on hf60 / hf5min-TOP to confirm the remaining gap; then decide the default.
