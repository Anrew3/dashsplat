"""Export culling of fitted splats per window (task V13: the smoky streaks and dark "soot" against the sky).

    PYTHONPATH=$THIRD/metalsplat-84e8c3a/src OMP_NUM_THREADS=2 nice -n 10 .venv/bin/python -m pipeline.lite.splat_cull \
        --root $RS --work $RS/work-splat/wNN --scene $RS/scene/splat/wNN --t0 10 --t1 20 --span 0 60 [--rules own]

Re-exports one window's gaussians without re-fitting (seconds). Input: <work>/splats_fit.npz (splat_fit's export;
on the first run over an older work folder splats.npz is copied there first, so the cull can be re-run). Output:
<work>/splats.npz (the culled set: what splat_eval scores and the viewer streams), <scene>/tiles + map.json,
<work>/cull.json. pipeline.build runs it for every window of a multi-window build before merging the tile lists.

Cause (SPLAT.md "V13"): a build is fitted in 10 s windows and every window exported everything it reconstructed,
including what it only saw from afar or from its fringe (the road 100 m ahead through the front lens, the trees
behind the car through the rear lens): low-resolution, few-view gaussians, big and semi-transparent. The viewer
draws all windows at once, so the next window's fringe lies over this window's good reconstruction as grey-teal
haze and dark smoke against the sky, worst in the side and rear lenses (demo-hf60 compare sheet). A single-window
fit (hf5min 20-30 s, the V1-V7 protocol) has no neighbour, which is why the protocol never saw it.

Rules
  own     (default) a gaussian belongs to the window in which the car passes closest to it (xy, over --span): one
          the car passes more than --own-margin s before t0 / after t1 is dropped when a neighbouring window
          exists. Window ends at the span's ends keep everything on their outer side.
  Evidence rules (measured, off by default: each cost 0.1-0.3 dB held-out and did not improve the sky): per
  gaussian, its blending weight summed over the sky / valid pixels of every training keyframe rendered over the
  lens's whole field (pinhole focal / 2; one backward pass per view, d image / d colour) = w_sky / w_ok; dcam =
  distance to the nearest lens centre over the window.
  sky     w_sky > --sky-ratio x w_ok and w_sky > --sky-min
  near    off the road (> --near-z) and within --near-r (2 sigma reach) of a lens centre
  weak    above --weak-z m with w_ok < --weak-min (upper-hemisphere gaussians no valid photo pixel supports)
  big     above --weak-z, largest axis > --big-m and max / min axis > --big-aniso
  far     --far R > 0: above --weak-z and farther than R from the window's path (the backdrop's far field)
"""
import argparse, json, shutil, sys, time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from pipeline.common.rig import Trajectory, load_rig  # noqa: E402
from pipeline.lite.common import GRID, atomic_write_json  # noqa: E402

CAMS = ["front", "left_pillar", "right_pillar", "left_repeater", "right_repeater", "back"]
DEFAULTS = dict(sky_ratio=1.0, sky_min=2.0, weak_z=3.0, weak_min=1.0, big_m=1.0, big_aniso=8.0, far=0.0,
                near_r=1.0, near_z=0.25, own_margin=0.0, own_tol=0.5)
RULES = "own"  # the default (SPLAT.md "V13"); sky,near,big,weak,far are measured options (each cost 0.1-0.3 dB)


def evidence(root, npz, t0, t1, holdout=8, sync=True, sky_min_elev=-2.0, device="mps", wide=2.0, log=print):
    """(w_sky, w_ok, n_views): per-gaussian blending weight summed over sky / valid pixels of the training views,
    rendered on pinholes `wide` x wider than splat_fit's (focal / wide), i.e. over the lens's whole field."""
    import cv2
    import torch
    from pipeline.lite.splat_depth import SplatScene, view_list
    from pipeline.lite.splat_fit import MOVERS, grid_maps, pinhole, sky_split
    rig = load_rig(root / "calib/rig.json")
    S = SplatScene(npz, device=device)
    col = torch.zeros(S.n, 3, device=S.dev, requires_grad=True)
    model = type(S.m)(**{**vars(S.m), "colors": col})
    per, maps = {}, {}
    for v in view_list(root, t0, t1, sync=sync):
        per.setdefault(v["cam"], []).append(v)
    views = [v for vl in per.values() for k, v in enumerate(vl) if k % holdout != holdout // 2]
    T0 = time.time()
    for k, v in enumerate(views):
        cam = rig[v["cam"]]
        if v["cam"] not in maps:
            K = pinhole(cam)
            K[:2, :2] /= wide
            maps[v["cam"]] = (K, *grid_maps(cam, K))
        K, gx, gy, okl = maps[v["cam"]]
        near = lambda q: cv2.remap(q, gx, gy, cv2.INTER_NEAREST)  # noqa: E731
        sem = near(cv2.imread(str(root / f"masks/semantic/{v['cam']}/{v['n']:06d}.png"), cv2.IMREAD_UNCHANGED))
        dp = root / f"masks/dyn/{v['cam']}/{v['n']:06d}.png"
        dyn = near(cv2.imread(str(dp), cv2.IMREAD_UNCHANGED).astype(np.float32)) > 0 if dp.exists() else sem < 0
        mover = cv2.dilate((dyn | np.isin(sem, list(MOVERS))).astype(np.uint8), np.ones((7, 7), np.uint8)) > 0
        sky, bad = sky_split(sem, okl, K, v["T"], sky_min_elev)
        ok = okl & ~mover & ~sky & ~bad
        w = torch.tensor(np.stack([sky, ok, okl], -1).astype(np.float32), device=S.dev)
        r = S._render(model, S.camera(v["T"], K), background=torch.zeros(3, device=S.dev))
        (r * w).sum().backward()
        if k % 100 == 0:
            log(f"  evidence: view {k}/{len(views)} ({time.time() - T0:.0f} s)")
    g = col.grad.detach().cpu().numpy().astype(np.float64)
    return g[:, 0], g[:, 1], len(views)


def camera_distance(root, t0, t1, xyz, cams=CAMS):
    """distance of each point to the nearest centre of any lens over the window (+- 2 s), clock offsets ignored"""
    from scipy.spatial import cKDTree
    rig = load_rig(root / "calib/rig.json")
    Te = Trajectory(root / "poses/ego.npz").T_world_ego(np.arange(t0 - 2, t1 + 2, 0.02))
    cs = np.concatenate([(Te @ rig[c].T_ego_cam)[:, :3, 3] for c in cams if c in rig])
    return cKDTree(cs).query(xyz)[0]


def features(root, npz, t0, t1, cache=None, device="mps", log=print):
    """per-gaussian evidence + geometry, cached in `cache` (npz) when given"""
    if cache and Path(cache).exists():
        return dict(np.load(cache))
    d = np.load(npz)
    w_sky, w_ok, nv = evidence(root, npz, t0, t1, device=device, log=log)
    f = dict(w_sky=w_sky, w_ok=w_ok, dcam=camera_distance(root, t0, t1, d["xyz"].astype(np.float64)),
             views=np.array(nv))
    if cache:
        np.savez(cache, **f)
    return f


def path_xyz(root, t0, t1):
    traj = Trajectory(root / "poses/ego.npz")
    return traj.T_world_ego(np.arange(t0 - 2, t1 + 2, 0.05))[:, :3, 3]


def owner_time(root, span, xyz, t0=None, t1=None):
    """(t, gap): drive time at which the car passes closest (xy) to each point over the build span, and how much
    farther the window's own stretch of path [t0, t1] is from the point than that closest pass (m; 0 if no window)"""
    from scipy.spatial import cKDTree
    tt = np.arange(span[0], span[1] + 1e-6, 0.05)
    P = Trajectory(root / "poses/ego.npz").T_world_ego(tt)[:, :3, 3]
    dmin, j = cKDTree(P[:, :2]).query(xyz[:, :2])
    gap = np.zeros(len(xyz))
    if t0 is not None:
        win = (tt >= t0 - 1e-6) & (tt <= t1 + 1e-6)
        gap = cKDTree(P[win, :2]).query(xyz[:, :2])[0] - dmin
    return tt[j], gap


def own_rule(tnear, t0, t1, span, margin, gap=None, tol=0.5):
    """a gaussian the car passes more than `margin` s before t0 / after t1 belongs to the neighbouring window (if
    there is one): that window's cameras saw it from close by, this one only from afar or from its fringe. With
    `gap` (owner_time), only if the window's own path passes more than `tol` m farther from it (a car standing
    still or crawling passes the same spot in several windows; each of them keeps it)."""
    out = np.zeros(len(tnear), bool)
    if t0 > span[0] + 1e-3:
        out |= tnear < t0 - margin
    if t1 < span[1] - 1e-3:
        out |= tnear > t1 + margin
    if gap is not None:
        out &= gap > tol
    return out


def rules(d, w_sky, w_ok, path, p=DEFAULTS, dcam=None):
    """-> dict of boolean masks (True = cull) over the gaussians of npz dict d ("own" is added by the caller)"""
    from scipy.spatial import cKDTree
    xyz = d["xyz"].astype(np.float64)
    dh, j = cKDTree(path[:, :2]).query(xyz[:, :2])
    hz = xyz[:, 2] - path[j, 2]  # height above the road under the nearest path point
    sc = np.exp(d["log_scale"].astype(np.float64))
    smax, smin = sc.max(1), sc.min(1)
    up = hz > p["weak_z"]
    out = dict(sky=(w_sky > p["sky_ratio"] * w_ok) & (w_sky > p["sky_min"]),
               weak=up & (w_ok < p["weak_min"]),
               big=up & (smax > p["big_m"]) & (smax / np.maximum(smin, 1e-6) > p["big_aniso"]))
    out["far"] = up & (dh > p["far"]) if p["far"] > 0 else np.zeros(len(xyz), bool)
    # near: off the road surface and within near_r of a lens centre (2 sigma reach): no static surface is there
    out["near"] = ((dcam - 2 * smax < p["near_r"]) & (hz > p["near_z"])) if dcam is not None else np.zeros(len(xyz), bool)
    return out, dict(dh=dh, hz=hz, smax=smax, aniso=smax / np.maximum(smin, 1e-6))


def cull_window(root, work, scene, t0, t1, params=DEFAULTS, use=RULES, span=None, device="mps", log=print):
    from pipeline.lite.splat_fit import export_scene
    work, scene = Path(work), Path(scene)
    src = work / "splats_fit.npz"
    if not src.exists():
        shutil.copy2(work / "splats.npz", src)
    d = dict(np.load(src))
    use_l = [k for k in use.split(",") if k]
    nv, masks = None, {}
    if set(use_l) - {"own"}:  # the evidence rules need one render + backward pass per training view
        f = features(root, src, t0, t1, cache=work / "cull_features.npz", device=device, log=log)
        nv = int(f["views"])
        masks, _ = rules(d, f["w_sky"], f["w_ok"], path_xyz(root, t0, t1), params, f["dcam"])
    sp = span or (t0, t1)
    tn, gap = owner_time(root, sp, d["xyz"], t0, t1)
    masks["own"] = own_rule(tn, t0, t1, sp, params["own_margin"], gap, params["own_tol"])
    masks = {k: masks[k] for k in use_l}
    drop = np.zeros(len(d["xyz"]), bool)
    for m in masks.values():
        drop |= m
    keep = ~drop
    out = {k: (v[keep] if k != "origin" else v) for k, v in d.items()}
    np.savez_compressed(work / "splats.npz", **out)
    t_end = float(Trajectory(root / "poses/ego.npz").t[-1])
    for old in (scene / "tiles").glob("*.ply") if (scene / "map.json").exists() else ():
        old.unlink()  # this window's previous export (splat_fit's or an earlier cull's): map.json is rewritten below
    ntiles, nbytes = export_scene(out, scene, t0, t1, t_end)
    stats = dict(window=[t0, t1], views=nv, params=params, rules=use, fitted=len(keep), kept=int(keep.sum()),
                 removed={k: int(m.sum()) for k, m in masks.items()}, tiles=ntiles, tile_bytes=nbytes)
    if (work / "rigid.npz").exists():
        # the V10 rigid (mover) layer lives in its own object frame with a pose track fitted to this window's views:
        # ownership by closest pass does not apply to it, so it is kept whole (splat_fit never puts it in splats.npz)
        stats["rigid_kept"] = int(len(np.load(work / "rigid.npz")["xyz"]))
    atomic_write_json(work / "cull.json", stats, indent=1)
    log(json.dumps(stats))
    return stats


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--work", type=Path, required=True)
    ap.add_argument("--scene", type=Path, required=True)
    ap.add_argument("--t0", type=float, required=True)
    ap.add_argument("--t1", type=float, required=True)
    ap.add_argument("--device", default="mps")
    ap.add_argument("--span", type=float, nargs=2, help="the whole build's time span (windows split it): with it, "
                    "rule 'own' drops what a neighbouring window owns")
    ap.add_argument("--rules", default=RULES, help="which rules cull (comma list; '' = none, a plain re-export)")
    for k, v in DEFAULTS.items():
        ap.add_argument("--" + k.replace("_", "-"), type=float, default=v)
    a = ap.parse_args(argv)
    cull_window(a.root.resolve(), a.work, a.scene, a.t0, a.t1, {k: getattr(a, k) for k in DEFAULTS}, a.rules, a.span, a.device)


if __name__ == "__main__":
    main()
