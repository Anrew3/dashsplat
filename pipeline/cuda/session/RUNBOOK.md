# Session runbook (for the main agent)

You run this only after the owner has (1) stored the API key (README.md), (2) set the account limit, and (3) given
the go for a dollar cap in their own words. You never set `DASHSPLAT_SPEND_OK` yourself: ask the owner to run the
`up --live` line, or to tell you the cap and set it in a terminal they control. All commands are from the repo root
with `py=.venv/bin/python`.

## Planned jobs and cost (L40S community, $0.822/h incl. 230 GB disk; estimates, not measurements)

| # | job | lane | start-end (min) | est. min | est. $ | time box | value | check when it finishes |
|---|---|---|---|---:|---:|---:|---|---|
| 1 | bootstrap | setup | 0-22 | 22 | 0.30 | 40 | must | `state/*.ok` for drive_env, student_env, genfill_extra, fixer_env, difix3d, models, dataset; `dataset` receipt says 30 videos |
| 2 | smoke | setup | 22-26 | 4 | 0.05 | 11 | must | `out/smoke/smoke.json`: every env ok; `.venv` gsplat check peak_err_px <= 1.5, depth within 1 %; `difix_flags.missing == []` |
| 3 | frames | B | 26-32 | 6 | 0.08 | 15 | must | `frames/index.json`: ~3 600 frames; by_split test ~840, val ~120 |
| 4 | teach_seg | B | 32-46 | 14 | 0.19 | 27 | 1 | `s_per_frame` <= 0.25; `mean_top1` 0.8-0.95 (much lower = wrong preprocessing) |
| 5 | dseg | B | 46-81 | 35 | 0.48 | 61 | 1 | loss falling in `session/dseg.log`; `metrics.json` eval.miou_city > base_miou_city |
| 6 | teach_depth | B | 81-111 | 30 | 0.41 | 53 | 2 | `teachers_ok` has >= 2 teachers; `mean_kept_fraction` 0.4-0.9 |
| 7 | ddepth | B | 111-136 | 25 | 0.34 | 45 | 2 | eval.student.absrel < eval.base.absrel |
| 8 | ref60 | A | 26-131 | 105 | 1.44 | 173 | 1 | `out/ref60/eval/splat_eval_*.json` all.psnr_fit per window (Mac lite: ~24-25 dB at 724 px; expect >= that) |
| 9 | difix_pairs | A | 131-147 | 16 | 0.22 | 31 | 3 | `stats.json` train >= 300 pairs, test >= 80; previews look like the same view |
| 10 | difix_lora | A | 147-187 | 40 | 0.55 | 69 | 3 | `metrics.json` gate.adopt; errors == [] |
| 11 | nurec_fixer | B | 187-212 | 25 | 0.34 | 45 | 4 | `report.json` fixer.ms_median (ROUND3: 133-261 ms at 1024x576); NuRec status |
| 12 | package | setup | 212-215 | 3 | 0.04 | 10 | must | `MANIFEST.json` |
|  | **total** |  | **215 + 8 boot** |  | **$3.05** |  |  | secure cloud: $4.17; A100 80 GB community: 143 + 8 min, $3.07; H100 SXM community: 91 + 8 min, $4.49 (speed factors are research/08 guesses) |

The value rank decides what is dropped first if time or money runs short (`plan.py` trims, the pod runner skips).

## Before (on the Mac, no money)

1. `cat ~/.cache/resource-watchdog/status` (OK or WARN; wait on CRIT).
2. `OMP_NUM_THREADS=2 nice -n 10 $py -m pipeline.cuda.session.preflight` -> must end `9/9 passed` (~70 s).
3. `$py -m pipeline.cuda.session.plan` -> read the table, the DROPPED lines (none by default) and the guardrails.
   Options: `--gpu A100-80-PCIe` (if no L40S is offered; the max rate follows the choice), `--cloud secure`
   (if community allocation fails), `--skip nurec_fixer` (saves 25 min), `--max-hours 3 --cap 10`.
4. `security find-generic-password -s dashsplat-runpod >/dev/null && echo stored` (never print the key).
5. `ls ~/.ssh/id_ed25519.pub` (or set `RS_SSH_KEY`).

## Start (owner's terminal, keep it open; tmux is fine)

```sh
DASHSPLAT_SPEND_OK=15 OMP_NUM_THREADS=2 .venv/bin/python -m pipeline.cuda.session.session up --live --cap 15
```

Expected output and timing:

| t (min) | line | if not |
|---|---|---|
| 0 | `API key loaded from the keychain` | `NoKey` message: README step 2 |
| 0 | the plan table again | |
| 0-1 | `created pod <id> at $0.8xx/h` + the response field names | `N pod(s) already running`: ask the owner (another session?); `rate above max`: the pod was terminated, rerun with the other cloud / GPU |
| 2-10 | (silent while the image pulls) | no SSH by 20 min: the guard terminates; rerun once with `--cloud secure` |
| ~10 | `bundle: ~600 files, ~8 MB` then `runner started on the pod` | |
| then | one line per job state change (`bootstrap: running`, `... done 21.4`) and `pulled N files` after each job | |

The session folder is printed in the write lines: `~/orca/dashsplat-work/gpu-session/<timestamp>/`. Ctrl-C only
detaches; re-attach with `$py -m pipeline.cuda.session.session watch --live --sess <folder>` (same env vars).

## While it runs (every ~20 minutes)

- `$py -m pipeline.cuda.session.session status --live --sess <folder>`: job states, heartbeat age (< 120 s while
  a job works), `pods` should list exactly one pod.
- Projected spend: `jq . <folder>/progress.json` and `<folder>/guard.log` (the guard logs only when it acts).
- Look at results as they arrive in `<folder>/results/<job>/`, e.g. `jq .eval results/dseg/metrics.json`.
- Pod logs: `ssh ... root@<ip> -p <port> tail -50 /workspace/session/<job>.log` (ip/port in `<folder>/ssh.json`;
  the SSH command is in `session.py Ctl.ssh`).

Decisions you may take without the owner (they only reduce spend): skip a job that has not started
(`ssh ... touch /workspace/session/skip-<job>`; its dependants are skipped too), kill a running one
(`ssh ... pkill -f "jobs job <job>"`: it is marked failed, its checkpoint stays), or end early (`down`). Anything
that increases spend (longer cap, second pod, pricier GPU) needs the owner.

## Abort

1. Normal: `$py -m pipeline.cuda.session.session down --live --sess <folder>` -> pulls what is done, terminates,
   prints `terminated: {... "terminated": true, "usd_upper": ...}`.
2. Without pulling: add `--no-sync`.
3. If the Mac side is broken: RunPod console -> Pods -> the `dashsplat-...` pod -> Terminate. The pod also ends
   itself (selfguard) at the wall clock, after 10 min idle, or 10 min after its plan is done.
4. Always confirm: `status` shows `pods: []` (or the console shows no pod, no network volume: the kit never creates one).

## After the session (Mac)

1. `<folder>/results/pull-report.json`: `problems` must be `[]`. `<folder>/summary.json`: the spend upper bound.
2. Students: `results/dseg/` and `results/ddepth/` are `save_pretrained` folders (safetensors, transformers 5.24.1
   layout = the Mac's .venv). Load test on the Mac:
   `$py -c "from transformers import SegformerForSemanticSegmentation as S; S.from_pretrained('<folder>/results/dseg')"`.
3. Wiring them into perceive.py (a `--seg-model dseg` head in pipeline/lite/segmodels.py mapping the 65 Vistas ids
   through `VISTAS_TO_CITY`, and a depth-model path for DA-V2) is the next Mac task; adopt only after the parity
   checks in docs/PERFORMANCE.md ("Students replace teachers"): research/10 boxes and V11 boundary metric on the Mac,
   splat_eval / road_eval of a lite build with the student vs today's perceive.
4. `results/ref60/`: open the scene in the viewer next to the Mac's lite build of 20-80 s; the per-window
   `splat_eval_*.json` are the targets to aim the Mac at.
5. `results/difix_lora/metrics.json`: adopt only if `gate.adopt` is true; the adapter loads through Difix3D's
   `model.Difix(pretrained_path=...)` (re-save the safetensors in its .pkl layout first; POD-VERIFY in difix_eval.py).
6. Replace the estimates in `plan.py` (`gpu_min`, `vram_gb`) with the receipts (`results/<job>/receipt.json`:
   seconds, gpu, peak_alloc_gb) so the next plan is measured, and note the spend in pipeline/cuda/README.md.
7. Revoke the key or delete it from the Keychain if the owner wants (README).

## Verified only on the pod (preflight cannot)

- RunPod REST field names (`costPerHr`, `publicIp`, `portMappings`) and the GraphQL balance query; the first
  `up --live` prints the response's field names; a missing field aborts and terminates.
- That RunPod injects `RUNPOD_API_KEY` / `RUNPOD_POD_ID` into the pod for self-termination (round 3 relied on it);
  if not, selfguard falls back to stopping PID 1 and the Mac guard remains the primary terminator.
- The real gsplat 1.5.3 against the adapter (`smoke` runs `pod/gsplat_check.py`; the Mac tests use a fake gsplat).
- Package resolution on the NGC image: transformers 5.24.1 / hub 2.4.0 on NGC torch 2.7, MoGe and Depth Pro 2 from
  their pinned commits, the Fixer env (copied from round 3, which worked).
- Teacher APIs at the pinned revisions (MoGe-2 / DA3 via pipeline/depth/models.py, Depth Pro 2 H, Mask2Former via
  pipeline/lite/native.py), Difix3D `train_difix.py` flags (smoke checks `--help`) and its checkpoint layout.
- Every time and VRAM estimate in the plan; the full-tier `pipeline.build` on CUDA for 60 s (never run end to end).
- Instant NuRec: only a probe; the NCore V4 conversion of our rig is a later work item.
