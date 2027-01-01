"""Depth rendered from the fitted splats (pipeline/lite/splat_fit.py) at every keyframe, as a multi-view consistent
replacement for the per-frame monocular depth (DA-V2) in the geometry stages (TSDF meshes, ground height field).

    PYTHONPATH=$THIRD/metalsplat-84e8c3a/src OMP_NUM_THREADS=2 nice -n 10 .venv/bin/python -m pipeline.lite.splat_depth \
        --root $RS --out $RS2/depth [--t0 20 --t1 30] [--poses $RS2/splat-views.npz]

Inputs: $RS/work-splat/splats.npz (exported gaussians, world frame), $RS/work-splat/checkpoint.pt (optional: the
per-view pose corrections `dpose` of the fit), the lite rig / poses / keyframes / masks.

Output: <out>/<cam>/<n:06d>.npy float16 z-depth on the 724x469 grid of each lens (same contract as perceive.py's
depth: pixel centre uv = ((j+0.5)*W/724, (i+0.5)*H/469), 0 = invalid), <out>/keyframes.json copied, and with
--poses an npz of the per-view corrected camera poses (cam, n, T_world_cam raw and corrected) for texturing.

Depth is rendered with the RAW (dead-reckoned) pose and the uncorrected splats: backprojecting it with the same raw
pose lands exactly on the splat surface, so every view agrees on one geometry (the splat world). The photo-aligned
pose of a view (the fit's correction applied) is what texturing uses to look up colours.

Depth = alpha-weighted expected z / alpha (MetalSplat's accumulated depth is not normalised), kept where alpha
> --min-alpha and not sky; it is rendered on the lens's virtual pinhole (splat_fit.pinhole) and resampled (nearest)
to the distorted grid; grid pixels outside the pinhole's field of view are 0.
"""
import argparse, json, os, shutil, sys, time
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from pipeline.common.rig import Trajectory, load_rig  # noqa: E402
from pipeline.lite.common import GRID, atomic_save_npy  # noqa: E402
from pipeline.lite.splat_fit import CAMS, frame_times, grid_maps, pinhole, view_motion, view_pose  # noqa: E402


def rodrigues(w):
    R, _ = cv2.Rodrigues(np.asarray(w, np.float64).reshape(3, 1))
    return R


def view_list(root, t0, t1, cams=CAMS, sync=True):
    """Exactly splat_fit.load_views' ordering (so checkpoint dpose rows line up), without loading images."""
    rig = load_rig(root / "calib/rig.json")
    traj = Trajectory(root / "poses/ego.npz")
    kf = json.loads((root / "depth/keyframes.json").read_text())["frames"]
    out = []
    for cname in cams:
        if cname not in rig:
            continue
        cam = rig[cname]
        ft = frame_times(root, cname)
        ents = [e for e in kf.get(cname, []) if t0 <= e["t"] < t1]
        ents = [e for e in ents if (root / f"depth/{cname}/{e['n']:06d}.npy").exists()
                and (root / f"masks/semantic/{cname}/{e['n']:06d}.png").exists()]
        for e in ents:
            t = ft.get(e["n"], e["t"])
            vel, omg = view_motion(traj, cam, t, sync)
            out.append(dict(cam=cname, n=e["n"], t=t, T=view_pose(traj, cam, t, sync), vel=vel, omg=omg))
    return out


def corrected_pose(T_world_cam, w, t):
    """splat_fit applies x' = x + w x (x - c) + t to the gaussians before rendering with the raw camera; the
    equivalent camera is T_world_cam_corr = A^-1 T_world_cam with A(x) = R(w)(x - c) + c + t."""
    c = T_world_cam[:3, 3]
    R = rodrigues(w)
    A = np.eye(4)
    A[:3, :3] = R
    A[:3, 3] = c + t - R @ c
    return np.linalg.inv(A) @ T_world_cam


class SplatScene:
    """The fitted gaussians on the GPU plus a renderer for arbitrary pinhole cameras."""

    def __init__(self, npz, device="mps"):
        import torch
        from metalsplat import Camera, render
        if str(device).startswith("cuda"):  # GPU tier: the same aux fields through gsplat (splat_fit.gsplat_render)
            from pipeline.lite.splat_fit import gsplat_render as render
        self.torch, self.Camera, self._render = torch, Camera, render
        d = np.load(npz)
        self.origin = d["origin"].astype(np.float64)
        dev = self.dev = device
        q = d["quat"] / np.linalg.norm(d["quat"], axis=1, keepdims=True)
        self.xyz = d["xyz"].astype(np.float64)
        self.m = SimpleNamespace(
            means=torch.tensor((self.xyz - self.origin).astype(np.float32), device=dev),
            scales=torch.tensor(np.exp(d["log_scale"]).astype(np.float32), device=dev),
            quats=torch.tensor(q.astype(np.float32), device=dev),
            opacities=torch.tensor((1 / (1 + np.exp(-d["raw_opacity"]))).astype(np.float32), device=dev),
            colors=torch.tensor(np.clip(d["rgb"], 0, 1).astype(np.float32), device=dev), sh_degree=0)
        self.n = len(self.xyz)

    def subset(self, keep):
        """A view of the model with only the gaussians where keep (bool, N) is true."""
        k = self.torch.tensor(np.asarray(keep), device=self.dev)
        return SimpleNamespace(means=self.m.means[k], scales=self.m.scales[k], quats=self.m.quats[k],
                               opacities=self.m.opacities[k], colors=self.m.colors[k], sh_degree=0)

    def camera(self, T_world_cam, K, size=GRID):
        torch = self.torch
        T = np.array(T_world_cam, np.float64)
        T[:3, 3] -= self.origin
        R = torch.tensor(T[:3, :3].T, dtype=torch.float32)
        return self.Camera(R_wc=R, t_wc=-R @ torch.tensor(T[:3, 3], dtype=torch.float32), fx=float(K[0, 0]),
                           fy=float(K[1, 1]), cx=float(K[0, 2]), cy=float(K[1, 2]), img_width=int(size[0]),
                           img_height=int(size[1])).to(self.dev)

    def render(self, T_world_cam, K, size=GRID, model=None, bg=(0, 0, 0)):
        """-> rgb (H,W,3) float 0-1 (on bg), z-depth (H,W) (expected depth / alpha), alpha (H,W)."""
        torch = self.torch
        with torch.no_grad():
            r = self._render(model or self.m, self.camera(T_world_cam, K, size),
                             background=torch.tensor(bg, dtype=torch.float32, device=self.dev), return_aux=True)
            a = (1 - r.final_T).clamp(0, 1)
            z = r.depth / a.clamp_min(1e-6)
            return r.image.clamp(0, 1).cpu().numpy(), z.cpu().numpy(), a.cpu().numpy()


def load_dpose(ckpt, n_views):
    if not ckpt or not Path(ckpt).exists():
        return None
    import torch
    ck = torch.load(ckpt, map_location="cpu", weights_only=False)  # our own file (splat_fit checkpoint)
    if ck.get("n_views") != n_views:
        print(f"checkpoint has {ck.get('n_views')} views, window has {n_views}: pose corrections not used")
        return None
    print(f"pose corrections from {ckpt} (fit step {ck['step']})")
    return ck["dpose"].numpy().astype(np.float64)


def pinhole_to_grid(cam, K):
    """(gi, gj, ok): for each distorted 724x469 grid pixel the nearest pinhole pixel (same optical axis)."""
    W, H = GRID
    j, i = np.meshgrid(np.arange(W), np.arange(H))
    uv = np.stack([(j + 0.5) * cam.width / W, (i + 0.5) * cam.height / H], -1)
    r = cam.unproject(uv.reshape(-1, 2)).reshape(H, W, 3)
    ok = np.isfinite(r).all(-1) & (r[..., 2] > 1e-3)
    rz = np.where(ok, r[..., 2], 1.0)
    px = K[0, 0] * np.where(ok, r[..., 0], 0) / rz + K[0, 2]
    py = K[1, 1] * np.where(ok, r[..., 1], 0) / rz + K[1, 2]
    gj, gi = np.floor(px).astype(np.int64), np.floor(py).astype(np.int64)
    ok &= (gj >= 0) & (gj < W) & (gi >= 0) & (gi < H)
    return np.clip(gi, 0, H - 1), np.clip(gj, 0, W - 1), ok


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--splats", type=Path, help="default <root>/work-splat/splats.npz")
    ap.add_argument("--checkpoint", type=Path, help="default <root>/work-splat/checkpoint.pt")
    ap.add_argument("--out", type=Path, required=True, help="depth directory to write (not <root>/depth)")
    ap.add_argument("--poses", type=Path, help="write per-view raw + corrected poses here (npz)")
    ap.add_argument("--t0", type=float, default=20.0)
    ap.add_argument("--t1", type=float, default=30.0)
    ap.add_argument("--min-alpha", type=float, default=0.6)
    ap.add_argument("--max-z", type=float, default=120.0)
    a = ap.parse_args(argv)
    root = a.root.resolve()
    assert a.out.resolve() != (root / "depth").resolve(), "refusing to overwrite the input depth"
    T0 = time.time()
    rig = load_rig(root / "calib/rig.json")
    views = view_list(root, a.t0, a.t1)
    dpose = load_dpose(a.checkpoint or root / "work-splat/checkpoint.pt", len(views))
    S = SplatScene(a.splats or root / "work-splat/splats.npz")
    print(f"{len(views)} views, {S.n} gaussians", flush=True)
    a.out.mkdir(parents=True, exist_ok=True)
    shutil.copy(root / "depth/keyframes.json", a.out / "keyframes.json")
    maps = {}
    idx = {c: [] for c in CAMS}
    cov = []
    for k, v in enumerate(views):
        cam = rig[v["cam"]]
        K = pinhole(cam)
        if v["cam"] not in maps:
            maps[v["cam"]] = pinhole_to_grid(cam, K)
        gi, gj, ok = maps[v["cam"]]
        _, z, al = S.render(v["T"], K)
        good = (al > a.min_alpha) & (z > 0.3) & (z < a.max_z)
        zg = np.where(ok & good[gi, gj], z[gi, gj], 0)
        sem = cv2.imread(str(root / f"masks/semantic/{v['cam']}/{v['n']:06d}.png"), cv2.IMREAD_UNCHANGED)
        zg[sem == 10] = 0  # sky
        atomic_save_npy(a.out / v["cam"] / f"{v['n']:06d}.npy", zg.astype(np.float16))
        idx[v["cam"]].append(v["n"])
        cov.append(float((zg > 0).mean()))
        if k % 100 == 0:
            print(f"  {k}/{len(views)} {v['cam']} {v['n']} valid {cov[-1]:.0%} {time.time() - T0:.0f} s", flush=True)
    for c, ns in idx.items():
        if ns:
            (a.out / c / "index.json").write_text(json.dumps({"frames": ns, "source": "pipeline/lite/splat_depth.py"}))
    if a.poses:
        raw = np.stack([v["T"] for v in views])
        cor = raw.copy()
        if dpose is not None:
            cor = np.stack([corrected_pose(v["T"], dpose[k, :3], dpose[k, 3:]) for k, v in enumerate(views)])
        np.savez(a.poses, cam=np.array([v["cam"] for v in views]), n=np.array([v["n"] for v in views]),
                 t=np.array([v["t"] for v in views]), T_raw=raw, T_corr=cor, has_corr=dpose is not None)
    print(f"done: {len(views)} depth maps, mean valid {np.mean(cov):.0%}, {time.time() - T0:.0f} s")


if __name__ == "__main__":
    main()
