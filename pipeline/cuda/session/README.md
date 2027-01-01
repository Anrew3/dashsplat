# RunPod session kit (make the Mac version better and faster)

One focused rented-GPU session, about 3.5-4 hours and about $3-5 at the planned rates (a $15 cap is enforced by the
kit; the owner's $20 account limit is the outer bound). The point of the session is not the session. It is to give
the 16 GB Mac things it cannot make itself:

| Job | What comes back to the Mac | Why the Mac needs it |
|---|---|---|
| `teach_seg` + `dseg` | a SegFormer-B2 student distilled from Mask2Former Swin-L Vistas soft labels | Vistas-class masks (poles, curbs, paint) at SegFormer speed: perceive's slowest stage |
| `teach_depth` + `ddepth` | a Depth-Anything-V2-Small student trained on fused MoGe-2 / DA3-Giant / Depth Pro 2 depth | sharper, rig-consistent depth with the same model size the Mac already runs |
| `ref60` | a full-quality reference build of 60 s of the HW4 drive, with the fixed held-out eval | a target for the Mac's lite build (scores and a scene to compare side by side) |
| `difix_pairs` + `difix_lora` | Difix-ref adapted to our own render artefacts, with an adopt/reject gate | a better generative redraw at the same Mac cost (MACGEN, LOOP) |
| `nurec_fixer` | NVIDIA Fixer timing and quality on our renders; an Instant NuRec probe | research/12 D.2 questions, answered with numbers |

`python -m pipeline.cuda.session.plan` prints the whole plan with estimated minutes, dollars, value rank and the
basis of each estimate. The kit never starts a pod and never calls the RunPod API unless the owner's go is given
(below). The step-by-step for the agent that runs the session is [RUNBOOK.md](RUNBOOK.md); speed rules and their
parity checks are in [docs/PERFORMANCE.md](../../../docs/PERFORMANCE.md).

## For the owner: the API key

The key is read from the environment variable `RUNPOD_API_KEY` or from the macOS Keychain, and nowhere else. It is
never written to a file, a log, git or a command line (`ps` cannot show it): the controller keeps it in memory and
sends it only as the `Authorization` header of its own HTTPS calls to RunPod; its watchdog process receives it on
stdin. The pod never gets your key: it ends itself with the short-lived pod key RunPod injects into every pod.

1. RunPod console -> Settings -> API Keys -> create a key just for this project (you can revoke it after the
   session). Set the account's spending limit ($20) in Billing.
2. Store it in the login Keychain. With `-w` last and no value, `security` asks for the key, so it never appears in
   your shell history or the process list:

   ```sh
   security add-generic-password -a "$USER" -s dashsplat-runpod -w
   ```

3. Check that it is there without printing it: `security find-generic-password -s dashsplat-runpod >/dev/null && echo stored`
4. To remove it after the session: `security delete-generic-password -s dashsplat-runpod`, and revoke the key in the
   console.

When you are ready to spend, the go is one environment variable with the session's dollar cap, given in the
terminal that runs the session (agents never set it themselves):

```sh
DASHSPLAT_SPEND_OK=15 .venv/bin/python -m pipeline.cuda.session.session up --live --cap 15
```

## Safety, in one table

| Risk | What the kit does |
|---|---|
| runaway bill | two independent guards terminate the pod: `guard.py` on the Mac (started before the pod exists) and `pod/selfguard.sh` on the pod. Triggers: wall clock (4 h), projected spend at the cap (rate x time, and measured balance drop when the API reports it), no progress for 10 min, 10 min after the plan finishes or fails, no SSH 20 min after create, Mac controller silent 10 min. It also refuses to start if another pod is running or the price is above the plan's maximum rate |
| results lost to the guards | the pod runner is deadline-aware: no job starts if it cannot finish before max_hours - 15 min, and at that point it checkpoints, packages and reports done. Results are pulled after each job, not only at the end |
| spot / community interruption | everything lives on the pod volume (`/workspace`), each job resumes from its checkpoints or receipts; `session watch` re-attaches |
| private footage leaves the Mac | upload is source code only: git-tracked text files, no media, no `report*` folders, nothing whose path names footage, audited a second time from the tar itself. The HF dataset (public, CC BY 4.0) is downloaded on the pod from Hugging Face at a pinned revision. Your HW3 clips and the work folder are never read |
| something unexpected comes back | only `/workspace/out/<job>/` comes back, checked file by file against the pod's SHA-256 manifest, an extension allow-list and size caps; anything else is deleted from staging and reported |
| floating versions | the image digest, every model revision, every git commit and every pip version is in [lock.json](lock.json) |

## Files

| File | Role |
|---|---|
| `plan.py` | the declarative plan: jobs, estimates, prices (research/08), value ranks, guardrails, schedule with two GPU lanes, trimming to the time and money budget, the pod create request |
| `session.py` | the controller on the Mac: `up`, `watch`, `sync`, `down`, `status`, `preflight` (dry run unless `--live`) |
| `guard.py` | the Mac-side watchdog process |
| `apikey.py` | key from env / Keychain, redaction, argv guard |
| `runpod_api.py` | minimal HTTPS client (create / get / list / terminate / stop pods, balance) |
| `sync.py` | the upload bundle and its privacy audit; the results pull with manifest checks |
| `lock.json`, `lockfile.py` | pins, and a reader for shell scripts |
| `pod/selfguard.sh` | the pod's start command: self-termination + sshd |
| `pod/bootstrap.sh` | envs, pinned weights, the dataset (idempotent) |
| `pod/jobs.py` | the pod runner (lanes, time boxes, deadline, heartbeat, status) and every job |
| `pod/distill.py` | teachers, soft labels, depth fusion, the two student trainers and their evals |
| `pod/pairs.py`, `pod/difix_eval.py`, `pod/probe_fixer.py`, `pod/gsplat_check.py` | Difix data and gate, Fixer / NuRec probe, the gsplat adapter smoke check |
| `preflight.py`, `tests/` | the CPU-only pre-flight (run it before every session) |
