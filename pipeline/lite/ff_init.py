"""Feed-forward first draft / init for the lite splat fit (Task FF, pipeline/lite/FF.md).

A pretrained feed-forward model (AnySplat, CUT3R, ...) runs in its own venv on the window's *training* views and
writes gaussians or per-pixel points in its own frame plus its predicted cameras. This module does the parts that
need our rig / poses / masks (the shared venv):

    prep     dump the window's views (724x469 pinholes, K, cam-to-world T, valid / sky masks, held flag) to one npz
             the model scripts read (pipeline/lite/ff_models/*.py; numpy + torch only)
    convert  model output -> splats.npz (splat_fit / splat_eval / viewer format) in our world frame:
             a Sim(3) per chunk from the model's predicted cameras to our poses (rotation average, then scale and
             shift from the camera centres), then either the model's own gaussians (--mode native) or its per-pixel
             points on valid pixels thinned like splat_fit.init_cloud (--mode points); provenance = 1 (predicted)

    .venv/bin/python -m pipeline.lite.ff_init prep --root $RS --t0 20 --t1 25 --out ff/views-20-25.npz
    <model venv>/bin/python pipeline/lite/ff_models/anysplat.py --views ff/views-20-25.npz --out ff/anysplat
    .venv/bin/python -m pipeline.lite.ff_init convert --views ff/views-20-25.npz --pred ff/anysplat/pred.npz \
        --mode native --out ff/anysplat/native/splats.npz
    splat_fit ... --init-npz ff/anysplat/native/splats.npz      (or pipeline.build --init ff:anysplat)
"""
import argparse, json, sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))


# ------------------------------------------------------------------ prep
def prep(a):
    from pipeline.lite.splat_fit import CAMS, load_views
    views = load_views(a.root, a.t0, a.t1, a.holdout, a.cams.split(",") if a.cams else CAMS)
    order = np.argsort([v["t"] for v in views], kind="stable")
    views = [views[i] for i in order]
    out = dict(rgb=np.stack([v["rgb"] for v in views]), valid=np.stack([v["valid"] for v in views]),
               sky=np.stack([v["sky"] for v in views]), K=np.stack([v["K"] for v in views]).astype(np.float64),
               T=np.stack([v["T"] for v in views]).astype(np.float64), t=np.array([v["t"] for v in views]),
               n=np.array([v["n"] for v in views]), cam=np.array([v["cam"] for v in views]),
               held=np.array([v["held"] for v in views]), ground=np.stack([np.isin(v["sem"], [0, 1]) for v in views]),
               depth=np.stack([v["depth"] for v in views]).astype(np.float16))
    a.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(a.out, **out)
    print(f"{len(views)} views ({(~out['held']).sum()} train) -> {a.out}")


# ------------------------------------------------------------------ alignment
def rot_avg(Rs):
    """chordal L2 mean of rotation matrices"""
    U, _, Vt = np.linalg.svd(np.sum(Rs, 0))
    R = U @ Vt
    if np.linalg.det(R) < 0:
        U[:, -1] *= -1
        R = U @ Vt
    return R


def sim3_from_cams(Tp, To):
    """Sim(3) (s, R, t) with To ~ S Tp for cam-to-world 4x4 stacks: R from the camera orientations (robust when the
    centres are nearly collinear, as on a straight road), s and t from the centres. Returns s, R, t, residuals."""
    R = rot_avg(To[:, :3, :3] @ np.transpose(Tp[:, :3, :3], (0, 2, 1)))
    cp, co = Tp[:, :3, 3], To[:, :3, 3]
    mp, mo = cp.mean(0), co.mean(0)
    X = (cp - mp) @ R.T
    s = float(np.sum(X * (co - mo)) / max(np.sum(X * X), 1e-12))
    t = mo - s * R @ mp
    res_c = np.linalg.norm(co - (s * cp @ R.T + t), axis=1)
    Rr = To[:, :3, :3] @ np.transpose(R @ Tp[:, :3, :3], (0, 2, 1))
    res_r = np.degrees(np.arccos(np.clip((np.trace(Rr, axis1=1, axis2=2) - 1) / 2, -1, 1)))
    return s, R, t, res_c, res_r


def quat_wxyz_to_mat(q):
    w, x, y, z = q.T
    return np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w),
                     2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w),
                     2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)], -1).reshape(-1, 3, 3)


def mat_to_quat_wxyz(M):
    from scipy.spatial.transform import Rotation
    q = Rotation.from_matrix(M).as_quat()  # xyzw
    return np.concatenate([q[:, 3:], q[:, :3]], 1)


def thin_points(P, C, rng_m, base=0.15, seed=0, G=None):
    """splat_fit.init_cloud's distance-adaptive voxel thinning: one point per voxel of clip(0.04 range, 15 cm, 1.6 m)"""
    lvl = np.clip(np.floor(np.log2(np.clip(0.04 * rng_m, base, 1.6) / base)), 0, 4).astype(np.int64)
    vox = (base * 2.0 ** lvl).astype(np.float32)
    q = np.floor(P / vox[:, None]).astype(np.int64) + (1 << 19)
    k = (q[:, 0] << 43) | (q[:, 1] << 23) | (q[:, 2] << 3) | lvl
    perm = np.random.default_rng(seed).permutation(len(P))
    _, first = np.unique(k[perm], return_index=True)
    i = perm[first]
    return P[i], C[i], vox[i], (None if G is None else G[i])


def write_npz(path, xyz, rgb, scale, quat, opac, origin=None, ground=None):
    path.parent.mkdir(parents=True, exist_ok=True)
    opac = np.clip(opac, 0.006, 0.99)
    origin = np.round(xyz.mean(0) * [1, 1, 0]) if origin is None else origin
    np.savez_compressed(path, origin=origin, xyz=xyz.astype(np.float32), log_scale=np.log(np.maximum(scale, 1e-4)).astype(np.float32),
                        raw_opacity=np.log(opac / (1 - opac)).astype(np.float32), rgb=np.clip(rgb, 0, 1).astype(np.float32),
                        quat=quat.astype(np.float32), prov=np.ones(len(xyz), np.uint8), prov_round=np.zeros(len(xyz), np.uint8),
                        **({} if ground is None else dict(ground=ground.astype(np.uint8))))
    return len(xyz)


def convert(a):
    V = np.load(a.views)
    pr = np.load(a.pred, allow_pickle=True)
    T, K, valid, sky = V["T"], V["K"], V["valid"], V["sky"]
    chunks = pr["chunk"]                       # (Nv_used,) chunk id per used view
    vidx = pr["view_idx"]                      # index into the views npz
    Tp = pr["pred_T"]                          # (Nv_used, 4, 4) predicted cam-to-world, model frame of its chunk
    stats, Ps, Cs, Ss, Qs, Os, Rg, Gs = [], [], [], [], [], [], [], []
    for c in np.unique(chunks):
        sel = np.where(chunks == c)[0]
        s, R, t, rc, rr = sim3_from_cams(Tp[sel], T[vidx[sel]])
        stats.append(dict(chunk=int(c), views=len(sel), scale=s, centre_res_m=float(np.median(rc)),
                          rot_res_deg=float(np.median(rr))))
        if a.mode == "native":
            g = pr["g_chunk"] == c
            P = pr["g_xyz"][g] @ R.T * s + t
            Ps.append(P)
            Cs.append(pr["g_rgb"][g])
            Ss.append(pr["g_scale"][g] * s)
            Qs.append(mat_to_quat_wxyz(R[None] @ quat_wxyz_to_mat(pr["g_quat"][g])))
            Os.append(pr["g_opac"][g])
            if "ground" in V and "pix_xyz" in pr and "pix_valid" not in pr:
                # ground label of each fused gaussian = that of the nearest per-pixel point of its chunk
                import cv2
                from scipy.spatial import cKDTree
                h, w = pr["pix_xyz"].shape[1:3]
                pts = pr["pix_xyz"][sel][:, ::2, ::2].reshape(-1, 3).astype(np.float32)
                lab = np.stack([cv2.resize(V["ground"][vidx[j]].astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST)[::2, ::2]
                                for j in sel]).reshape(-1) > 0
                ok = np.isfinite(pts).all(1)
                Gs.append(lab[ok][cKDTree(pts[ok]).query(pr["g_xyz"][g], k=1)[1]])
            # distance to the nearest camera of the chunk, for the range cut
            cc = T[vidx[sel], :3, 3]
            Rg.append(np.min(np.linalg.norm(P[:, None, :2] - cc[None, ::max(1, len(cc) // 8), :2], axis=2), 1))
        else:
            # per-pixel points of each view (model frame) -> world; keep valid pixels only
            for j in sel:
                vi = vidx[j]
                pts = pr["pix_xyz"][j].astype(np.float32)          # (h, w, 3) at the model's resolution
                h, w = pts.shape[:2]
                import cv2
                if "pix_valid" in pr:   # the model cropped: it gives the valid mask (and colours) at its own grid
                    m = pr["pix_valid"][j].copy()
                else:
                    m = cv2.resize(valid[vi].astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST) > 0
                if "pix_conf" in pr and a.conf_q > 0:
                    cf = pr["pix_conf"][j]
                    m &= cf > np.quantile(cf, a.conf_q)
                if "ground" in V and "pix_valid" not in pr:   # road / sidewalk pixels: splat_fit's ground layer
                    Gs.append(cv2.resize(V["ground"][vi].astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST)[m] > 0)
                rgb = (pr["pix_rgb"][j] if "pix_rgb" in pr else cv2.resize(V["rgb"][vi], (w, h), interpolation=cv2.INTER_AREA))[m] / 255.0
                P = pts[m] @ R.T * s + t
                rng_m = np.linalg.norm(P - T[vi, :3, 3], axis=1)
                keep = (rng_m > 0.5) & (rng_m < a.max_range)
                Ps.append(P[keep])
                Cs.append(rgb[keep])
                if len(Gs) == len(Ps):
                    Gs[-1] = Gs[-1][keep]
                Rg.append(rng_m[keep])
    P = np.concatenate(Ps).astype(np.float32)
    C = np.concatenate(Cs).astype(np.float32)
    rg = np.concatenate(Rg)
    if a.mode == "native":
        S, Q, O = np.concatenate(Ss), np.concatenate(Qs), np.concatenate(Os)
        Gp = np.concatenate(Gs) if Gs and len(Gs) == len(Ps) else None
        keep = (rg < a.max_range) & (O > a.min_opac) & np.isfinite(P).all(1)
        P, C, S, Q, O = P[keep], C[keep], S[keep], Q[keep], O[keep]
        Gp = None if Gp is None else Gp[keep]
        if a.max_points and len(P) > a.max_points:   # keep the most opaque
            i = np.argsort(-O)[:a.max_points]
            P, C, S, Q, O = P[i], C[i], S[i], Q[i], O[i]
            Gp = None if Gp is None else Gp[i]
        S = np.clip(S, 1e-3, a.max_scale)
    else:
        Gp = np.concatenate(Gs) if Gs and len(Gs) == len(Ps) else None
        P, C, vox, Gp = thin_points(P, C, rg, G=Gp)
        if a.max_points and len(P) > a.max_points:
            i = np.random.default_rng(0).choice(len(P), a.max_points, replace=False)
            P, C, vox = P[i], C[i], vox[i]
            Gp = None if Gp is None else Gp[i]
        S = np.repeat(vox[:, None] * 0.5, 3, 1)
        Q = np.tile([1.0, 0, 0, 0], (len(P), 1))
        O = np.full(len(P), 0.3)   # as splat_fit.init_cloud's start
    n = write_npz(a.out, P, C, S, Q, O, ground=Gp)
    rep = dict(mode=a.mode, gaussians=n, chunks=stats,
               centre_res_m_median=float(np.median([c["centre_res_m"] for c in stats])),
               rot_res_deg_median=float(np.median([c["rot_res_deg"] for c in stats])), meta=json.loads(str(pr["meta"])) if "meta" in pr else {})
    a.out.with_name("convert.json").write_text(json.dumps(rep, indent=1))
    print(json.dumps({k: v for k, v in rep.items() if k != "chunks"}))


# ------------------------------------------------------------------ stream (growing scene snapshots)
def stream(a):
    """snapshots of a streaming model's scene at drive times tau: only frames that have arrived (time <= tau), each
    stream's Sim(3) fitted online on those frames (the car knows its odometry live) -> <out>/snap-<tau>/splats.npz"""
    pr = dict(np.load(a.pred, allow_pickle=True))
    V = np.load(a.views)
    tv = V["t"][pr["view_idx"]]
    per_view = [k for k, x in pr.items() if k not in ("meta", "g_xyz", "g_rgb", "g_scale", "g_quat", "g_opac", "g_chunk")
                and getattr(x, "shape", ()) and x.shape[0] == len(tv)]
    for tau in [float(x) for x in a.times.split(",")]:
        m = tv <= tau
        sub = {k: (pr[k][m] if k in per_view else pr[k]) for k in pr if not k.startswith("g_")}
        snap = a.out / f"snap-{tau:05.2f}"
        snap.mkdir(parents=True, exist_ok=True)
        np.savez(snap / "pred.npz", **sub)
        convert(argparse.Namespace(views=a.views, pred=snap / "pred.npz", mode="points", max_range=a.max_range, min_opac=0.01,
                                   max_scale=2.0, max_points=a.max_points, conf_q=a.conf_q, out=snap / "splats.npz"))
        (snap / "pred.npz").unlink()


# ------------------------------------------------------------------ auto (pipeline.build --init ff:<model>)
MODELS = {
    # model: (venv, script, extra PYTHONPATH (relative to the work folder), script args, convert mode)
    "anysplat": ("anysplat", "anysplat.py", ["ff/shims", "third_party/AnySplat-5f5e208"],
                 ["--group", "lens", "--chunk", "8", "--weights", "lhjiang/anysplat"], "points"),
    "cut3r": ("cut3r", "cut3r.py", ["third_party/CUT3R-8bc15dc"],
              ["--ckpt", "{work}/ff/weights/cut3r/cut3r_512_dpt_4_64.pth"], "points"),
    "drivingforward": ("anysplat", "drivingforward.py", ["ff/shims"],
                       ["--weights", "{work}/ff/weights/drivingforward/weights/weights_SF",
                        "--src", "{work}/third_party/DrivingForward-5d0a2c7"], "points"),
}


def auto(a):
    """prep -> the model's own venv -> convert: writes a.out (splats.npz for splat_fit --init-npz)"""
    import os, subprocess
    venv, script, paths, args, mode = MODELS[a.model]
    from pipeline.build.runner import default_work
    work = Path(a.ff_work) if a.ff_work else default_work()
    tmp = a.out.parent
    tmp.mkdir(parents=True, exist_ok=True)
    a.holdout, a.cams = 8, a.cams or ""
    views = tmp / "views.npz"
    prep(argparse.Namespace(root=a.root, t0=a.t0, t1=a.t1, holdout=8, cams=a.cams, out=views))
    env = dict(os.environ, PYTHONPATH=":".join(str(work / p) for p in paths), OMP_NUM_THREADS="2",
               PYTORCH_MPS_HIGH_WATERMARK_RATIO="0.5", PYTORCH_MPS_LOW_WATERMARK_RATIO="0.4")
    cmd = [str(work / "venvs" / venv / "bin/python"), str(Path(__file__).with_name("ff_models") / script),
           "--views", str(views), "--out", str(tmp / a.model)] + [x.format(work=work) for x in args]
    print(" ".join(cmd), flush=True)
    subprocess.run(["nice", "-n", "10"] + cmd, env=env, check=True)
    convert(argparse.Namespace(views=views, pred=tmp / a.model / "pred.npz", mode=a.mode or mode, max_range=80.0,
                               min_opac=0.01, max_scale=2.0, max_points=a.max_points, conf_q=a.conf_q, out=a.out))
    views.unlink()                              # the views cache is large and cheap to rebuild
    (tmp / a.model / "pred.npz").unlink()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = ap.add_subparsers(dest="cmd", required=True)
    p = sp.add_parser("prep")
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--t0", type=float, default=20.0)
    p.add_argument("--t1", type=float, default=30.0)
    p.add_argument("--holdout", type=int, default=8)
    p.add_argument("--cams", default="")
    p.add_argument("--out", type=Path, required=True)
    c = sp.add_parser("convert")
    c.add_argument("--views", type=Path, required=True)
    c.add_argument("--pred", type=Path, required=True)
    c.add_argument("--mode", default="native", choices=["native", "points"])
    c.add_argument("--max-range", type=float, default=80.0)
    c.add_argument("--min-opac", type=float, default=0.01)
    c.add_argument("--max-scale", type=float, default=2.0)
    c.add_argument("--max-points", type=int, default=1_000_000)
    c.add_argument("--conf-q", type=float, default=0.0, help="points: drop pixels below this confidence quantile")
    c.add_argument("--out", type=Path, required=True)
    u = sp.add_parser("auto", help="prep + model + convert in one go (pipeline.build --init ff:<model>)")
    u.add_argument("--model", required=True, choices=sorted(MODELS))
    u.add_argument("--root", type=Path, required=True)
    u.add_argument("--t0", type=float, default=20.0)
    u.add_argument("--t1", type=float, default=30.0)
    u.add_argument("--cams", default="")
    u.add_argument("--mode", default="", choices=["", "native", "points"])
    u.add_argument("--max-points", type=int, default=1_000_000)
    u.add_argument("--conf-q", type=float, default=0.0)
    u.add_argument("--ff-work", default="", help="default: pipeline.build's work folder (dashsplat-work); ""holds venvs/<model>, third_party/ and ff/ (weights, shims); pipeline/lite/FF.md")
    u.add_argument("--out", type=Path, required=True)
    st = sp.add_parser("stream", help="growing-scene snapshots of a streaming model (cut3r)")
    st.add_argument("--views", type=Path, required=True)
    st.add_argument("--pred", type=Path, required=True)
    st.add_argument("--times", default="21,22,23,24,25")
    st.add_argument("--max-range", type=float, default=80.0)
    st.add_argument("--max-points", type=int, default=1_000_000)
    st.add_argument("--conf-q", type=float, default=0.0)
    st.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    {"prep": prep, "convert": convert, "auto": auto, "stream": stream}[a.cmd](a)


if __name__ == "__main__":
    main()
