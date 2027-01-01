"""V10 hero window: every native frame of a short window, all six lenses, for the Mac's best splat frame.

    py=.venv/bin/python
    $py -m pipeline.lite.v10_hero prep --src $RS --video ../datasets/tesla-fsd-drive-5min/videos/clip_00 \
        --root ../dashsplat-work/v10/root --t0 26 --t1 29
    $py -m pipeline.lite.perceive --root ../dashsplat-work/v10/root --t0 26 --t1 29      # V11 native (default)
    $py -m pipeline.lite.v10_hero lite-root --root ../dashsplat-work/v10/root --src $RS --out ../dashsplat-work/v10/lite

prep: a new $RS-style root whose calib/, poses/ and frame tables are symlinks to the (read-only) source root (its
refined rig with clock offsets and refined poses), whose data/drive/frames/<cam>/<n>.jpg are decoded from the
clip's MP4s (every native frame whose frame-table time lies in [t0, t1), JPEG q 95, native size), and whose
depth/keyframes.json lists every one of those frames (so splat_fit and perceive treat each frame as a view).
The frame tables are read as data only (n, clip, idx, t).

lite-root: the lite baseline's root: same frames / masks / depth (symlinks), keyframes.json restricted to the source
root's 1 m keyframes plus the hero's held-out frames (so both fits are scored on the same held-out views; the
held-out list is written to held.json and passed to splat_fit / splat_eval with --held-list).
"""
import argparse, json, os, sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from pipeline.lite.splat_fit import CAMS  # noqa: E402


def window_rows(src, cam, t0, t1):
    rows = json.loads((src / f"data/drive/cams/{cam}.json").read_text())
    return [dict(n=int(r["n"]), clip=str(r["clip"]), idx=int(r["idx"]), t=float(r["t"])) for r in rows
            if t0 <= float(r["t"]) < t1]


def prep(src, video, root, t0, t1, cams=CAMS, quality=95):
    src, root = Path(src).resolve(), Path(root)
    (root / "data/drive/frames").mkdir(parents=True, exist_ok=True)
    (root / "depth").mkdir(parents=True, exist_ok=True)
    for rel in ("calib", "poses", "data/drive/cams", "data/drive/meta.json", "data/drive/timeline.npz"):
        p = root / rel
        if not p.exists() and (src / rel).exists():
            p.parent.mkdir(parents=True, exist_ok=True)
            os.symlink(src / rel, p)
    frames = {}
    for cam in cams:
        rows = window_rows(src, cam, t0, t1)
        assert rows and len({r["clip"] for r in rows}) == 1, f"{cam}: window must lie in one clip"
        want = {r["idx"]: r["n"] for r in rows}
        out = root / f"data/drive/frames/{cam}"
        out.mkdir(parents=True, exist_ok=True)
        todo = {i: n for i, n in want.items() if not (out / f"{n:06d}.jpg").exists()}
        if todo:
            cap = cv2.VideoCapture(str(Path(video) / f"{cam}.mp4"))
            i = 0
            while i <= max(todo):
                ok, img = cap.read()
                if not ok:
                    raise SystemExit(f"{cam}: video ended at frame {i}")
                if i in todo:
                    cv2.imwrite(str(out / f"{todo[i]:06d}.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, quality])
                i += 1
            cap.release()
        frames[cam] = [dict(n=r["n"], t=r["t"], kind="every-frame") for r in rows]
        print(f"{cam}: {len(rows)} frames n {rows[0]['n']}-{rows[-1]['n']}", flush=True)
    (root / "depth/keyframes.json").write_text(json.dumps(dict(source="v10_hero prep: every native frame", t0=t0, t1=t1,
                                                               frames=frames), indent=0))
    return frames


def held_list(root, holdout=8):
    """the hero's held-out views: every `holdout`-th frame per lens (k % holdout == holdout // 2), as splat_fit"""
    kf = json.loads((Path(root) / "depth/keyframes.json").read_text())["frames"]
    return {c: [e["n"] for k, e in enumerate(kf[c]) if k % holdout == holdout // 2] for c in kf}


def lite_root(root, src, out, holdout=8):
    root, src, out = Path(root).resolve(), Path(src).resolve(), Path(out)
    out.mkdir(parents=True, exist_ok=True)
    for rel in ("calib", "poses", "data", "masks"):
        if not (out / rel).exists():
            os.symlink(root / rel, out / rel)
    (out / "depth").mkdir(exist_ok=True)
    kf = json.loads((root / "depth/keyframes.json").read_text())
    skf = json.loads((src / "depth/keyframes.json").read_text())["frames"]
    held = held_list(root, holdout)
    frames = {}
    for c, ents in kf["frames"].items():
        keep = {e["n"] for e in skf.get(c, [])} | set(held[c])
        frames[c] = [e for e in ents if e["n"] in keep]
        if not (out / "depth" / c).exists():
            os.symlink(root / "depth" / c, out / "depth" / c)
        n_tr = sum(1 for e in frames[c] if e["n"] not in held[c])
        print(f"{c}: {n_tr} keyframes to train, {len(held[c])} held out", flush=True)
    (out / "depth/keyframes.json").write_text(json.dumps(dict(kf, frames=frames, source="v10 lite: 1 m keyframes + hero held-out"), indent=0))
    (root / "held.json").write_text(json.dumps(held))
    (out / "held.json").write_text(json.dumps(held))


def rigid_init(root, cam_name="front", cls=14, knot_dt=0.25, n_init=12, voxel=0.06, out=None):
    """The Budget truck as a rigid layer for splat_fit --rigid. Per frame of `cam_name`: the largest instance of
    Cityscapes class `cls` (truck) in masks/dyn -> masks/rigid/<cam>/<n>.png (eroded 1 px). Its ground contact (median
    of the lowest mask pixel per column, central 60 % of columns) intersected with the flat ground gives a world point
    per frame; a robust straight-line fit over time gives the initial track, sampled at knots every knot_dt s. Initial
    gaussians: DA-V2 depth of the mask pixels of n_init training frames, rescaled per frame so the median matches the
    contact distance, moved into the object frame (world minus track position), voxel-thinned."""
    from pipeline.common.rig import Trajectory, load_rig
    from pipeline.lite.common import GRID
    from pipeline.lite.perceive import CamGeom
    from pipeline.lite.splat_fit import view_pose
    root = Path(root)
    rig = load_rig(root / "calib/rig.json")
    cam = rig[cam_name]
    traj = Trajectory(root / "poses/ego.npz")
    geom = CamGeom(cam)
    kf = json.loads((root / "depth/keyframes.json").read_text())["frames"][cam_name]
    held = json.loads((root / "held.json").read_text()).get(cam_name, []) if (root / "held.json").exists() else []
    (root / f"masks/rigid/{cam_name}").mkdir(parents=True, exist_ok=True)
    rows = []
    for e in kf:
        n, t = e["n"], e["t"]
        if not (root / f"masks/dyn/{cam_name}/{n:06d}.json").exists():
            continue
        dyn =cv2.imread(str(root / f"masks/dyn/{cam_name}/{n:06d}.png"), cv2.IMREAD_UNCHANGED)
        inst = [d for d in json.loads((root / f"masks/dyn/{cam_name}/{n:06d}.json").read_text()) if d["label"] == cls]
        if not inst:
            continue
        d = max(inst, key=lambda d: d["area"])
        m = cv2.erode((dyn == d["id"]).astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
        cv2.imwrite(str(root / f"masks/rigid/{cam_name}/{n:06d}.png"), m.astype(np.uint8) * 255)
        ys, xs = np.nonzero(m)
        cols = np.arange(*np.percentile(xs, [20, 80]).astype(int))
        bot = np.array([ys[xs == c].max() for c in cols if (xs == c).any()])
        i, j = int(np.median(bot)), int(np.median(cols))
        n_ego, h = traj.ground_plane(np.array(t))
        lam = geom.ground_range(np.asarray(n_ego, float), float(h))[i, j]
        if not np.isfinite(lam):
            continue
        T = view_pose(traj, cam, t)
        pc = geom.ray[i, j] * lam
        rows.append(dict(n=n, t=t, m=m, T=T, contact=(T[:3, :3] @ pc + T[:3, 3]), zc=pc[2]))
    ts = np.array([r["t"] for r in rows])
    X = np.stack([r["contact"] for r in rows])
    ok = np.ones(len(ts), bool)
    for _ in range(3):   # robust line fit per axis
        coef = [np.polyfit(ts[ok], X[ok, k], 1) for k in range(3)]
        res = np.linalg.norm(X - np.stack([np.polyval(c, ts) for c in coef], 1), axis=1)
        ok = res < max(3 * np.median(res), 0.3)
    knot_t = np.arange(ts.min() - knot_dt, ts.max() + 2 * knot_dt, knot_dt)
    knot_p = np.stack([np.polyval(c, knot_t) for c in coef], 1)
    vel = np.array([c[0] for c in coef])
    # initial gaussians from n_init training frames
    tr = [r for r in rows if r["n"] not in held]
    pick = [tr[k] for k in np.linspace(0, len(tr) - 1, min(n_init, len(tr))).astype(int)]
    P, Cc = [], []
    for r in pick:
        z = np.load(root / f"depth/{cam_name}/{r['n']:06d}.npy").astype(np.float32)
        mm = r["m"] & (z > 0.5)
        if mm.sum() < 50:
            continue
        # DA-V2 smears the truck's back over ~5 m of depth: keep it near the contact depth (the fit does the rest)
        z = np.clip(z * (r["zc"] / np.median(z[mm])), r["zc"] - 1.0, r["zc"] + 1.5)
        pc = geom.ray[mm] * (z[mm] / geom.rz[mm])[:, None]
        pw = pc @ r["T"][:3, :3].T + r["T"][:3, 3]
        P.append(pw - np.array([np.polyval(c, r["t"]) for c in coef]))
        img = cv2.resize(cv2.imread(str(root / f"data/drive/frames/{cam_name}/{r['n']:06d}.jpg")), GRID, interpolation=cv2.INTER_AREA)
        Cc.append(img[mm][:, ::-1] / 255.0)
    P, Cc = np.concatenate(P), np.concatenate(Cc)
    _, first = np.unique(np.floor(P / voxel).astype(np.int64), axis=0, return_index=True)
    P, Cc = P[first].astype(np.float32), Cc[first].astype(np.float32)
    out = Path(out or root / "rigid_init.npz")
    np.savez(out, P=P, C=Cc, V=np.full(len(P), voxel, np.float32), knot_t=knot_t, knot_p=knot_p)
    rel = [np.linalg.norm((r["contact"] - r["T"][:3, 3])[:2]) for r in rows]
    info = dict(frames=len(rows), inliers=int(ok.sum()), speed_mps=round(float(np.linalg.norm(vel[:2])), 2),
                fit_resid_m=round(float(np.median(res)), 3), range_m=[round(float(rel[0]), 1), round(float(rel[-1]), 1)],
                gaussians=len(P), knots=len(knot_t))
    print(json.dumps(info), flush=True)
    return info


def load_rigid(S, path):
    """the fitted rigid layer (splat_fit work/rigid.npz) as tensors in the object frame, plus its track"""
    torch = S.torch
    d = np.load(path)
    q = d["quat"] / np.linalg.norm(d["quat"], axis=1, keepdims=True)
    f = lambda x: torch.tensor(np.asarray(x, np.float32), device=S.dev)  # noqa: E731
    return dict(means=f(d["xyz"]), scales=f(np.exp(d["log_scale"])), quats=f(q), opacities=f(1 / (1 + np.exp(-d["raw_opacity"]))),
                colors=f(np.clip(d["rgb"], 0, 1)), knot_t=d["knot_t"], knot_p=d["knot_p"])


def with_rigid(S, R, t):
    """S's static gaussians plus the rigid layer posed at time t (world = R_z(yaw) x + p, in S's local frame)"""
    from types import SimpleNamespace
    from pipeline.lite.splat_fit import rigid_pose_at, rigid_world
    torch = S.torch
    kp = torch.tensor(R["knot_p"] - np.r_[S.origin, 0], dtype=torch.float32, device=S.dev)
    pose = rigid_pose_at(R["knot_t"], kp, t)[0]
    flag = torch.ones(len(R["means"]), dtype=torch.bool, device=S.dev)
    mw, qw = rigid_world(R["means"], R["quats"], flag, pose)
    cat = lambda a, b: torch.cat([a, b])  # noqa: E731
    return SimpleNamespace(means=cat(S.m.means, mw), scales=cat(S.m.scales, R["scales"]), quats=cat(S.m.quats, qw),
                           opacities=cat(S.m.opacities, R["opacities"]), colors=cat(S.m.colors, R["colors"]), sh_degree=0)


def hires_eval(root, models, sky=None, scale=2, cam_name="front", out=None, sheet_t=None, sheet=None, hero_dir=None):
    """Held-out views of `cam_name` (held.json) at `scale` x the grid pinhole (front: 1448x938, f = 1830, from the
    2896 JPEG reduced to 1448 as splat_fit --hires does). models: {label: (splats.npz, rigid.npz or None)}.
    Scores per model, as splat_eval: fit PSNR / SSIM on static valid pixels (movers, sky excluded; grid masks
    upsampled), v2 (over the measured sky), and on the rigid object's mask (masks/rigid) raw and fit PSNR."""
    from pipeline.common.rig import load_rig
    from pipeline.lite.common import GRID, save_small_png
    from pipeline.lite.splat_depth import SplatScene, view_list
    from pipeline.lite.splat_eval import SkyMap, affine_fit, load_target, masked_ssim, psnr
    from pipeline.lite.splat_fit import grid_maps, hires_maps, pinhole
    root = Path(root)
    rig = load_rig(root / "calib/rig.json")
    cam = rig[cam_name]
    held = set(json.loads((root / "held.json").read_text())[cam_name])
    views = [v for v in view_list(root, 0, 1e9, cams=[cam_name]) if v["n"] in held]
    K = pinhole(cam)
    K2 = K.copy()
    K2[:2] *= scale
    size = (GRID[0] * scale, GRID[1] * scale)
    hx, hy, red = hires_maps(cam, K, scale)
    gx, gy, _ = grid_maps(cam, K)
    skymap = SkyMap(sky) if sky else None
    scenes = {lab: (SplatScene(npz), rp) for lab, (npz, rp) in models.items()}
    rigids = {lab: (load_rigid(S, rp) if rp else None) for lab, (S, rp) in scenes.items()}
    up = lambda x: x.repeat(scale, 0).repeat(scale, 1)  # noqa: E731
    rows, keep = [], {}
    tsheet = sheet_t if sheet_t is not None else views[len(views) // 2]["t"]
    vs = min(views, key=lambda v: abs(v["t"] - tsheet))
    for v in views:
        _, _, sem, valid = load_target(root, rig, v)
        img = cv2.imread(str(root / f"data/drive/frames/{cam_name}/{v['n']:06d}.jpg"))
        if red[0] != img.shape[1]:
            img = cv2.resize(img, red, interpolation=cv2.INTER_AREA)
        tgt = cv2.remap(img, hx, hy, cv2.INTER_LINEAR)[..., ::-1].astype(np.float32) / 255
        val, semh = up(valid), up(sem)
        rp = root / f"masks/rigid/{cam_name}/{v['n']:06d}.png"
        rmask = np.zeros_like(val)
        if rp.exists():   # the mask lives on the distorted grid: to the pinhole as load_target does, eroded 2 px
            rm = cv2.remap(cv2.erode(cv2.imread(str(rp), 0), np.ones((5, 5), np.uint8)), gx, gy, cv2.INTER_NEAREST) > 0
            rmask = up(rm)
        r = dict(n=v["n"], t=round(v["t"], 3))
        for lab, (S, _) in scenes.items():
            R = rigids[lab]
            pred, _, alpha = S.render(v["T"], K2, size=size, model=with_rigid(S, R, v["t"]) if R else None)
            pf = affine_fit(pred, tgt, val)
            r[lab] = dict(psnr_fit=psnr(pf, tgt, val), ssim_fit=masked_ssim(pf, tgt, val), psnr_raw=psnr(pred, tgt, val))
            if skymap is not None:
                comp = np.clip(pred + (1 - alpha[..., None]) * skymap.colour(K2, v["T"], size), 0, 1)
                cf = affine_fit(comp, tgt, val)
                r[lab].update(v2_psnr_fit=psnr(cf, tgt, val), v2_ssim_fit=masked_ssim(cf, tgt, val))
                pred = comp
            if rmask.sum() > 200:
                r[lab].update(rigid_psnr_raw=psnr(pred, tgt, rmask), rigid_psnr_fit=psnr(affine_fit(pred, tgt, rmask), tgt, rmask))
            if v is vs:
                keep[lab] = pred
        if v is vs:
            keep["photo"], keep["sem"], keep["rigid"] = tgt, semh, rmask
        rows.append(r)
        print(json.dumps(r), flush=True)
    mean = lambda lab, k: round(float(np.mean([x[lab][k] for x in rows if x[lab].get(k) is not None])), 3) if any(x[lab].get(k) is not None for x in rows) else None  # noqa: E731
    keys = ["psnr_fit", "ssim_fit", "psnr_raw", "v2_psnr_fit", "v2_ssim_fit", "rigid_psnr_raw", "rigid_psnr_fit"]
    res = dict(views=len(rows), size=list(size), cam=cam_name, sheet_view=dict(n=vs["n"], t=round(vs["t"], 3)),
               mean={lab: {k: mean(lab, k) for k in keys} for lab in models}, rows=rows)
    if out:
        Path(out).parent.mkdir(parents=True, exist_ok=True)
        Path(out).write_text(json.dumps(res, indent=1))
    if sheet:
        hero_sheet(keep, list(models), res, sheet, hero_dir, vs)
    return res


def _crop_boxes(keep, size, box=200):
    """truck livery (top of the rigid mask), a sign (largest traffic-sign blob), a tree edge (most vegetation / sky
    boundary pixels in a box), all in hi-res pinhole pixels"""
    W, H = size
    out = {}
    clamp = lambda x, y: (int(np.clip(x - box // 2, 0, W - box)), int(np.clip(y - box // 2, 0, H - box)))  # noqa: E731
    ys, xs = np.nonzero(keep["rigid"])
    if len(xs):
        out["truck livery"] = clamp(int(np.median(xs)), int(np.percentile(ys, 30)))
    sign = (keep["sem"] == 7).astype(np.uint8)
    n, cc, st, cen = cv2.connectedComponentsWithStats(sign)
    if n > 1:
        k = 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))
        out["sign"] = clamp(int(cen[k][0]), int(cen[k][1]))
    veg, sky = (keep["sem"] == 8).astype(np.uint8), (keep["sem"] == 10).astype(np.uint8)
    edge = (cv2.dilate(veg, np.ones((5, 5))) & cv2.dilate(sky, np.ones((5, 5)))).astype(np.float32)
    s = cv2.boxFilter(edge, -1, (box, box), normalize=False)
    y, x = np.unravel_index(np.argmax(s), s.shape)
    out["tree edge"] = clamp(int(x), int(y))
    return out, box


DISPLAY = {"lite": "lite: 1 m keyframes, 724 px, 5k steps", "hero": "hero: every frame, 1448 px, 25k steps, truck layer"}


def hero_sheet(keep, labels, res, sheet, hero_dir, vs):
    from pipeline.lite.common import save_small_png
    H, W = keep["photo"].shape[:2]
    u8 = lambda x: (np.clip(x, 0, 1) * 255).astype(np.uint8)[..., ::-1].copy()  # noqa: E731
    cols = [("photo (held out)", keep["photo"])] + [(lab, keep[lab]) for lab in labels if "static" not in lab]
    boxes, box = _crop_boxes(keep, (W, H))
    top = []
    for name, im in cols:
        t = cv2.resize(u8(im), (W // 3, H // 3), interpolation=cv2.INTER_AREA)
        sc = ""
        if name in res["mean"]:
            r = [x for x in res["rows"] if x["n"] == vs["n"]][0][name]
            sc = f"  {r['psnr_fit']:.2f} dB fit" + (f", truck {r['rigid_psnr_fit']:.1f}" if r.get("rigid_psnr_fit") else "")
        for (bn, (x, y)) in boxes.items():
            cv2.rectangle(t, (x // 3, y // 3), ((x + box) // 3, (y + box) // 3), (0, 255, 255), 1)
        lab = DISPLAY.get(name, name)
        cv2.putText(t, lab, (6, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 4)
        cv2.putText(t, lab, (6, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 0), 1)
        if sc:
            cv2.putText(t, sc.strip(), (6, 42), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 4)
            cv2.putText(t, sc.strip(), (6, 42), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 0), 1)
        top.append(t)
    rows = [np.concatenate(top, 1)]
    cw = W // 3
    for bn, (x, y) in boxes.items():
        tiles = []
        for name, im in cols:
            c = cv2.resize(u8(im[y:y + box, x:x + box]), (cw, cw), interpolation=cv2.INTER_NEAREST if cw >= box else cv2.INTER_AREA)
            cv2.putText(c, f"{bn}: {name.split(' ')[0]}", (6, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 4)
            cv2.putText(c, f"{bn}: {name.split(' ')[0]}", (6, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 1)
            tiles.append(c)
        rows.append(np.concatenate(tiles, 1))
    hdr = np.zeros((30, rows[0].shape[1], 3), np.uint8)
    cv2.putText(hdr, f"hf5min front t={vs['t']:.2f}s (held out), {W}x{H} pinhole; crops {box}px native -> {cw}px", (8, 21),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
    p, kb = save_small_png(np.concatenate([hdr] + rows, 0), sheet, max_kb=390)
    print(f"sheet {p} {kb:.0f} kB", flush=True)
    if hero_dir:
        Path(hero_dir).mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(Path(hero_dir) / f"hero-front-{vs['n']:06d}-{W}x{H}.png"), u8(keep[labels[-1]]))
        cv2.imwrite(str(Path(hero_dir) / f"photo-front-{vs['n']:06d}-{W}x{H}.png"), u8(keep["photo"]))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sp = ap.add_subparsers(dest="cmd", required=True)
    p = sp.add_parser("prep")
    p.add_argument("--src", type=Path, required=True)
    p.add_argument("--video", type=Path, required=True)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--t0", type=float, required=True)
    p.add_argument("--t1", type=float, required=True)
    q = sp.add_parser("lite-root")
    q.add_argument("--root", type=Path, required=True)
    q.add_argument("--src", type=Path, required=True)
    q.add_argument("--out", type=Path, required=True)
    r = sp.add_parser("rigid-init")
    r.add_argument("--root", type=Path, required=True)
    e = sp.add_parser("hires-eval")
    e.add_argument("--root", type=Path, required=True)
    e.add_argument("--model", action="append", required=True, help="label=splats.npz[,rigid.npz] (last = hero)")
    e.add_argument("--sky", type=Path)
    e.add_argument("--out", type=Path)
    e.add_argument("--sheet", type=Path)
    e.add_argument("--sheet-t", type=float)
    e.add_argument("--hero-dir", type=Path)
    a = ap.parse_args(argv)
    if a.cmd == "hires-eval":
        models = {}
        for m in a.model:
            lab, paths = m.split("=", 1)
            ps = paths.split(",")
            models[lab] = (ps[0], ps[1] if len(ps) > 1 else None)
        res = hires_eval(a.root, models, a.sky, out=a.out, sheet_t=a.sheet_t, sheet=a.sheet, hero_dir=a.hero_dir)
        print(json.dumps(res["mean"], indent=1))
    elif a.cmd == "prep":
        prep(a.src, a.video, a.root, a.t0, a.t1)
    elif a.cmd == "rigid-init":
        rigid_init(a.root)
    else:
        lite_root(a.root, a.src, a.out)


if __name__ == "__main__":
    main()
