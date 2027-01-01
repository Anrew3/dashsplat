"""Job nurec_fixer (research/12 D.2): NVIDIA Fixer timing + quality on our renders, then a time-boxed Instant NuRec probe.

    python -m pipeline.cuda.session.pod.probe_fixer --pairs pairs.json --out <dir> [--nurec-minutes 20]

Fixer: the inference API that pipeline/cuda/round3_fixer.py measured (third_party/Fixer/src/inference_pretrained_model,
pretrained_fixer.pkl at timestep 250, BF16, 1024x576 eager), on the Difix test renders upscaled to 1024x576:
median ms after warm-up, peak memory, and PSNR / LPIPS-free comparison against the real photo (the Difix job has the
LPIPS numbers; here only PSNR so this env needs no extra package). Output is `generated` content (LOOP.md).
Instant NuRec: clone at the pinned commit, fetch the pinned weights, record the README's inference entry point, the
NCore V4 input schema it documents and whether `run_inference.py --help` works. Converting our rig to NCore V4 is the
real work item (research/12 D.2): it is attempted only if the repo ships a converter for generic pinhole rigs; the
time box stops the probe, never the session.
"""
import argparse
import json
import os
import statistics
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

RS = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(RS))
LOCK = json.loads((RS / "pipeline/cuda/session/lock.json").read_text())


def fixer(pairs, out, n=24):
    import torch
    from PIL import Image
    from huggingface_hub import snapshot_download
    m = LOCK["models"]["fixer"]
    W = Path(os.environ.get("DS_ROOT", "/workspace"))
    local = W / "models/fixer"
    snapshot_download(m["repo"], revision=m["revision"], local_dir=str(local),
                      allow_patterns=["base/*", "pretrained/*", "README.md"])
    sys.path.insert(0, str(RS / "third_party/Fixer/src"))
    from inference_pretrained_model import load_and_compile_model, model_inference, postprocess_output, preprocess_image
    dev, dt = torch.device("cuda"), torch.bfloat16
    model = load_and_compile_model(str(local / "pretrained/pretrained_fixer.pkl"), 250, False, 1, dev, dt, compile=False)
    model.eval()
    model.set_eval()
    size = (1024, 576)
    times, ps_in, ps_out = [], [], []
    torch.cuda.reset_peak_memory_stats()
    for k, p in enumerate(pairs[:n]):
        im = Image.open(p["image"]).convert("RGB").resize(size, Image.Resampling.BILINEAR)
        tg = np.asarray(Image.open(p["target_image"]).convert("RGB").resize(size, Image.Resampling.BILINEAR),
                        np.float32) / 255
        with torch.inference_mode():
            torch.cuda.synchronize()
            t = time.perf_counter()
            y = model_inference(model, 1, size[1], size[0], dt, dev, x=preprocess_image(im, dev, dt))
            torch.cuda.synchronize()
            if k:
                times.append(time.perf_counter() - t)
        o = np.asarray(postprocess_output(y, size).convert("RGB"), np.float32) / 255
        ps_in.append(10 * np.log10(1 / max(1e-10, np.mean((np.asarray(im, np.float32) / 255 - tg) ** 2))))
        ps_out.append(10 * np.log10(1 / max(1e-10, np.mean((o - tg) ** 2))))
        if k < 2:
            (out / "previews").mkdir(exist_ok=True)
            Image.fromarray(np.concatenate([np.asarray(im), (o * 255).astype(np.uint8), (tg * 255).astype(np.uint8)], 1)
                            ).resize((1056, 198)).save(out / "previews" / f"fixer-{k}.jpg", quality=80)
    return dict(ms_median=round(statistics.median(times) * 1000, 1) if times else None, frames=len(pairs[:n]),
                size=list(size), peak_alloc_gb=round(torch.cuda.max_memory_allocated() / 1e9, 2),
                psnr_render=round(float(np.mean(ps_in)), 3), psnr_fixer=round(float(np.mean(ps_out)), 3),
                note="no-reference Fixer; output is generated content (LOOP.md provenance)")


def nurec(out, minutes):
    t_end = time.time() + minutes * 60
    g = LOCK["git"]["instant_nurec"]
    d = RS / "third_party/instant-nurec"
    r = dict(commit=g["commit"])
    if not (d / ".git").exists():
        subprocess.run(["git", "init", "-q", str(d)], check=True)
        subprocess.run(["git", "-C", str(d), "fetch", "-q", "--depth", "1", g["url"], g["commit"]], check=True,
                       timeout=300)
        subprocess.run(["git", "-C", str(d), "checkout", "-q", "--detach", "FETCH_HEAD"], check=True)
    files = [str(p.relative_to(d)) for p in d.rglob("*") if p.is_file() and ".git" not in p.parts]
    r["files"] = len(files)
    r["entry_points"] = [f for f in files if f.endswith(".py") and ("infer" in f or "convert" in f or "ncore" in f.lower())][:40]
    readme = (d / "README.md").read_text(errors="replace") if (d / "README.md").exists() else ""
    r["readme_head"] = readme[:3000]
    r["mentions_ncore"] = "ncore" in readme.lower()
    left = t_end - time.time()
    if left > 60:
        req = d / "requirements.txt"
        if req.exists():
            p = subprocess.run([sys.executable, "-m", "pip", "install", "-c", str(RS / "envs/ngc.txt"), "-r", str(req)],
                               capture_output=True, text=True, timeout=max(60, left - 120))
            r["install_rc"], r["install_tail"] = p.returncode, p.stderr[-1200:]
    for ep in r["entry_points"][:3]:
        if time.time() > t_end - 30:
            break
        p = subprocess.run([sys.executable, ep, "--help"], cwd=d, capture_output=True, text=True, timeout=120)
        r.setdefault("help", {})[ep] = dict(rc=p.returncode, out=(p.stdout or p.stderr)[-1500:])
    r["status"] = ("probe only: NCore V4 conversion of the Tesla rig is the next work item (research/12 D.2); "
                   "run it in a later session with a converter written against this README")
    return r


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pairs", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--nurec-minutes", type=float, default=20)
    a = ap.parse_args(argv)
    a.out.mkdir(parents=True, exist_ok=True)
    pairs = list(json.loads(a.pairs.read_text())["test"].values())
    rep = {}
    for name, fn in (("fixer", lambda: fixer(pairs, a.out)), ("instant_nurec", lambda: nurec(a.out, a.nurec_minutes))):
        t = time.time()
        try:
            rep[name] = fn()
        except Exception as e:  # noqa: BLE001 — a probe failure is a result, not a session failure
            rep[name] = dict(error=f"{type(e).__name__}: {e}"[:800])
        rep[name]["seconds"] = round(time.time() - t, 1)
        (a.out / "report.json").write_text(json.dumps(rep, indent=1))
    print(json.dumps({k: {kk: vv for kk, vv in v.items() if kk != "readme_head"} for k, v in rep.items()}))


if __name__ == "__main__":
    main()
