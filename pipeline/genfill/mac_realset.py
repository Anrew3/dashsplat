"""Held-out real views for judging the Mac fixer (MACGEN quality, pipeline/lite/MACGEN.md): splat_eval's V7 protocol
views (every 8th keyframe per lens, k % 8 == 4, never trained on), rendered over the measured sky exactly as protocol
v2 scores them, with the photo as truth and reference photographs from the TRAINING views of the same lens:
  near  the training view closest in time whose camera is >= 2 m away (as genfill REPORT.md section 4, "near")
  far   the same at >= 10 m ("far")
Writes <out>/views.json + render/<id>.png, alpha/<id>.png, photo/<id>.png, valid/<id>.png, ref-near/<id>.png,
ref-far/<id>.png, z/<id>.npy (render depth, 0 = none; all at the protocol grid, 724x469). Also --seq: a 3 s run of consecutive front keyframes
(training and held alike, references always >= 2 m away and from training views) for the flicker check.
MACGEN2 (--atlas <scene>/ground): also the viewer's composite (the photo road atlas under the non-ground splats,
texeval.py's rule) as render-atlas/<id>.png, the atlas's OBSERVED pixels that are visible as obs/<id>.png (what the
clip path restores exactly), the photo's movers as veh/<id>.png, and more references, all >= --ref-min (10 m, the
honest distance for novel views):
  far-clean   MACGEN's "far" photo (same lens, nearest in time) with its movers replaced from a splat+atlas render of
              the reference's own pose (refclean.clean_ref; movers = masks/semantic 11-18 + masks/dyn, dilated 15 px)
  pose        chosen by viewpoint instead (refclean.pose_score over the training views of every lens within 6 s:
              sees the view's surface from a similar direction and distance, not on a mover, not occluded)
  pose-clean  that photo with its movers replaced
Runs in the main .venv (metalsplat renderer):

    PYTHONPATH=$THIRD/metalsplat-84e8c3a/src OMP_NUM_THREADS=2 nice -n 10 .venv/bin/python -m pipeline.genfill.mac_realset \
        --root $W/hf5min --npz $W/v4-work/runs/final5k/work/splats.npz --sky $W/v7-work/sky-20-30/sky.json --out $SET
"""
import argparse, json, sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from pipeline.common.rig import load_rig  # noqa: E402
from pipeline.lite.splat_depth import SplatScene, view_list  # noqa: E402
from pipeline.lite.splat_eval import SkyMap, load_target  # noqa: E402
from pipeline.lite.common import GRID  # noqa: E402
from pipeline.genfill.refclean import clean_ref, pose_score, surface_points, vehicle_mask  # noqa: E402


def save(p, img):
    p.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(p), img[..., ::-1] if img.ndim == 3 else img)


def u8(x):
    return (np.clip(x, 0, 1) * 255 + 0.5).astype(np.uint8)


def read_dyn(root, rig, v):
    """masks/dyn of a view on the protocol grid (None if absent)"""
    from pipeline.lite.splat_fit import grid_maps, pinhole
    p = root / f"masks/dyn/{v['cam']}/{v['n']:06d}.png"
    if not p.exists():
        return None
    gx, gy, _ = grid_maps(rig[v["cam"]], pinhole(rig[v["cam"]]))
    return cv2.remap(cv2.imread(str(p), cv2.IMREAD_UNCHANGED).astype(np.float32), gx, gy, cv2.INTER_NEAREST)


class Composite:
    """the viewer's picture on a pinhole: the photo road atlas (3D height grid) under the non-ground splats, over the
    sky (texeval.py's compositing), and which pixels show the atlas's OBSERVED texels (provenance 255)"""

    def __init__(self, S, gdir, path_xy, sky):
        from pipeline.lite.texeval import TexturedMesh, load_ground
        self.S, self.sky = S, sky
        self.nog = S.subset(~(S.xyz[:, 2] < 0.25))
        self.tex = TexturedMesh()
        load_ground(gdir, self.tex, path_xy)
        # the same mesh with each tile's provenance image as its texture (same pixel grid as the colour texture)
        self.prov = TexturedMesh()
        g = {t["texture"]: t for t in json.loads((Path(gdir) / "ground.json").read_text())["tiles"]}
        tiles = [t for t in g.values()]
        self._prov_tiles(gdir, tiles, path_xy)
        self.tex.done()
        self.prov.done()

    def _prov_tiles(self, gdir, tiles, path_xy, radius=60.0):
        from pipeline.lite.texeval import TexturedMesh, load_ground  # noqa: F401
        for t in tiles:
            x0, y0, x1, y1 = t["bounds"]
            if np.min(np.hypot(path_xy[:, 0] - (x0 + x1) / 2, path_xy[:, 1] - (y0 + y1) / 2)) > radius:
                continue
            img = cv2.imread(str(Path(gdir) / t["texture"]), cv2.IMREAD_UNCHANGED)
            pr = cv2.imread(str(Path(gdir) / t["provenance"]), cv2.IMREAD_UNCHANGED) if t.get("provenance") else None
            if pr is None:
                pr = np.zeros(img.shape[:2], np.uint8)
            if pr.ndim == 3:
                pr = pr[..., 0]
            if pr.shape != img.shape[:2]:
                pr = cv2.resize(pr, (img.shape[1], img.shape[0]), interpolation=cv2.INTER_NEAREST)
            r, c = t["grid"]["rows"], t["grid"]["cols"]
            X, Y = np.meshgrid(np.linspace(x0, x1, c), np.linspace(y0, y1, r))
            P = np.stack([X, Y, np.array(t["grid"]["z"], np.float64).reshape(r, c)], -1).reshape(-1, 3)
            ts, gut = t["texelSize"], t["gutter"]
            UV = np.stack([(P[:, 0] - x0) / ts + gut, (P[:, 1] - y0) / ts + gut], 1)
            q = np.arange(r * c).reshape(r, c)
            aa, b, cc, d = q[:-1, :-1].ravel(), q[:-1, 1:].ravel(), q[1:, :-1].ravel(), q[1:, 1:].ravel()
            F = np.concatenate([np.stack([aa, b, d], 1), np.stack([aa, d, cc], 1)])
            self.prov.add(P, UV, F, np.dstack([pr, pr, pr, np.full_like(pr, 255)]))

    ss = 1     # ATLAS-REG: supersampling of the atlas pass (the viewer's mip-mapped texture is a box-filtered one;
    #            the numpy rasteriser samples one bilinear texel per pixel, which aliases a 2 cm texture at range)

    def _tex(self, mesh, T, K):
        if self.ss <= 1:
            return mesh.render(T, K)
        from pipeline.lite.common import GRID
        s = self.ss
        K2 = K.copy()
        K2[:2] *= s
        rgb, z, cov = mesh.render(T, K2, size=(GRID[0] * s, GRID[1] * s))
        w = cov.astype(np.float32)
        box = lambda a: cv2.resize(a, GRID, interpolation=cv2.INTER_AREA)  # noqa: E731
        f = box(w)
        c = box(rgb * w[..., None]) / np.maximum(f, 1e-6)[..., None]
        zz = box(np.where(cov, z, 0).astype(np.float32)) / np.maximum(f, 1e-6)
        ok = f > 0.5
        return np.where(ok[..., None], c, 0).astype(np.float32), np.where(ok, zz, np.inf), ok

    def render(self, T, K):
        rn, zn, an = self.S.render(T, K, model=self.nog)
        zn = np.where(an > 0.5, zn, np.inf)
        rm, zm, cov = self._tex(self.tex, T, K)
        pm, _, pcov = self._tex(self.prov, T, K)
        front = cov & (zm < zn + 0.3)
        bg = np.where(cov[..., None], rm, self.sky.colour(K, T))
        comp = rn + (1 - an)[..., None] * bg
        comp = np.where(front[..., None], rm, comp)
        obs = front & pcov & (pm[..., 0] > 0.9)
        return np.clip(comp, 0, 1), obs


def write_clean(a, rig, comp2, r, rt, vid, name):
    """the reference with its movers replaced from the composite rendered at the reference's own pose"""
    K, _, sem, _ = load_target(a.root, rig, r)
    veh = vehicle_mask(sem, read_dyn(a.root, rig, r), dilate=15)
    plate, _ = comp2.render(r["T"], K)
    img, frac = clean_ref(u8(rt), veh, u8(plate))
    save(a.out / f"ref-{name}" / f"{vid}.png", img)
    return round(frac, 4)


def pick_ref(v, train, min_d):
    c = v["T"][:3, 3]
    cand = [q for q in train if q["cam"] == v["cam"] and np.linalg.norm(q["T"][:3, 3] - c) >= min_d]
    return min(cand, key=lambda q: abs(q["t"] - v["t"])) if cand else None


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--npz", type=Path, required=True)
    ap.add_argument("--sky", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--t0", type=float, default=20.0)
    ap.add_argument("--t1", type=float, default=30.0)
    ap.add_argument("--holdout", type=int, default=8)
    ap.add_argument("--seq", type=float, nargs=2, help="t0 t1 of a consecutive front run instead of the held views")
    ap.add_argument("--atlas", type=Path, help="MACGEN2: <scene>/ground (reality-ground v1) for the viewer composite")
    ap.add_argument("--ref-min", type=float, default=10.0, help="pose references at least this far away (m)")
    a = ap.parse_args(argv)
    rig = load_rig(a.root / "calib/rig.json")
    vl = view_list(a.root, a.t0, a.t1)
    per = {}
    for v in vl:
        per.setdefault(v["cam"], []).append(v)
    held, train = [], []
    for cam, lst in per.items():
        for k, v in enumerate(lst):
            (held if k % a.holdout == a.holdout // 2 else train).append(v)
    if a.seq:
        views = [v for v in per["front"] if a.seq[0] <= v["t"] <= a.seq[1]]
    else:
        views = held
    S = SplatScene(a.npz, device="mps")
    sky = SkyMap(a.sky)
    comp2 = None
    if a.atlas:
        comp2 = Composite(S, a.atlas, np.array([v["T"][:2, 3] for v in vl]), sky)
        # every training view's depth and movers once (pose scoring: occlusion, not on a mover)
        for q in train:
            if a.seq and not (a.seq[0] - 6 <= q["t"] <= a.seq[1] + 6):
                continue
            Kq, _, semq, validq = load_target(a.root, rig, q)
            _, zq, alq = S.render(q["T"], Kq)
            q["K"], q["z"], q["valid"] = Kq, np.where(alq > 0.5, zq, np.inf).astype(np.float16), validq
            q["veh"] = vehicle_mask(semq, read_dyn(a.root, rig, q), dilate=0)
        print("pose candidates ready", flush=True)
    out = []
    for v in views:
        K, tgt, sem, valid = load_target(a.root, rig, v)
        pred, z, alpha = S.render(v["T"], K)
        comp = np.clip(pred + (1 - alpha[..., None]) * sky.colour(K, v["T"]), 0, 1)
        vid = f"{v['cam']}_{v['n']:06d}"
        save(a.out / "render" / f"{vid}.png", u8(comp))
        save(a.out / "alpha" / f"{vid}.png", u8(alpha))
        save(a.out / "photo" / f"{vid}.png", u8(tgt))
        save(a.out / "valid" / f"{vid}.png", valid.astype(np.uint8) * 255)
        save(a.out / "sem" / f"{vid}.png", sem.astype(np.uint8))
        (a.out / "z").mkdir(exist_ok=True)
        np.save(a.out / "z" / f"{vid}.npy", np.where(alpha > 0.5, z, 0).astype(np.float16))
        e = dict(id=vid, cam=v["cam"], n=v["n"], t=round(float(v["t"]), 4), refs={},
                 T=np.asarray(v["T"]).round(6).tolist(), K=np.asarray(K).round(4).tolist())
        for name, d in (("near", 2.0), ("far", 10.0)):
            r = pick_ref(v, train, d)
            if r is None:
                continue
            _, rt, _, _ = load_target(a.root, rig, r)
            save(a.out / f"ref-{name}" / f"{vid}.png", u8(rt))
            e["refs"][name] = dict(n=r["n"], t=round(float(r["t"]), 3), dist=round(float(np.linalg.norm(r["T"][:3, 3] - v["T"][:3, 3])), 2))
            if comp2 is not None and name == "far":
                e["refs"]["far-clean"] = dict(e["refs"]["far"], replaced=write_clean(a, rig, comp2, r, rt, vid, "far-clean"))
        if comp2 is not None:
            ca, obs = comp2.render(v["T"], K)
            save(a.out / "render-atlas" / f"{vid}.png", u8(ca))
            save(a.out / "obs" / f"{vid}.png", obs.astype(np.uint8) * 255)
            save(a.out / "veh" / f"{vid}.png", vehicle_mask(sem, read_dyn(a.root, rig, v), dilate=3).astype(np.uint8) * 255)
            X = surface_points(v["T"], K, np.where(alpha > 0.5, z, 0), valid)
            # optical axes within 45 degrees (a side lens never stands in for the back camera: different content
            # and colour), >= ref_min away, within 6 s
            cand = [q for q in train if "z" in q and np.linalg.norm(q["T"][:3, 3] - v["T"][:3, 3]) >= a.ref_min
                    and abs(q["t"] - v["t"]) <= 6.0 and float(q["T"][:3, 2] @ v["T"][:3, 2]) > 0.7]
            sc = [pose_score(X, v["T"], q["T"], q["K"], GRID, q["valid"], q["veh"], q["z"]) for q in cand]
            if cand:
                k = int(np.argmax(sc))
                r = cand[k]
                _, rt, _, _ = load_target(a.root, rig, r)
                save(a.out / "ref-pose" / f"{vid}.png", u8(rt))
                d = dict(cam=r["cam"], n=r["n"], t=round(float(r["t"]), 3), score=round(float(sc[k]), 4),
                         dist=round(float(np.linalg.norm(r["T"][:3, 3] - v["T"][:3, 3])), 2))
                e["refs"]["pose"] = d
                e["refs"]["pose-clean"] = dict(d, replaced=write_clean(a, rig, comp2, r, rt, vid, "pose-clean"))
                if "far" in e["refs"]:
                    rf = [j for j, q in enumerate(cand) if q["cam"] == v["cam"] and q["n"] == e["refs"]["far"]["n"]]
                    e["refs"]["far"]["score"] = round(float(sc[rf[0]]), 4) if rf else None
        out.append(e)
        print(vid, e["refs"], flush=True)
    (a.out / "views.json").write_text(json.dumps(dict(root=str(a.root), npz=str(a.npz), sky=str(a.sky), window=[a.t0, a.t1],
                                                      seq=a.seq, views=out), indent=1))


if __name__ == "__main__":
    main()
