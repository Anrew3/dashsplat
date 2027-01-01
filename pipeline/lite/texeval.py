"""Held-out check of the textured ground + meshes against splats alone, from the photos' own camera poses.

    PYTHONPATH=$THIRD/metalsplat-84e8c3a/src OMP_NUM_THREADS=2 nice -n 10 .venv/bin/python -m pipeline.lite.texeval \
        --root $RS --scene $SCENE [--flat-ground $RS/scene/ground] --out $RS/work-texture/eval.json \
        [--sheet pipeline/lite/report/textured-heldout.png]

Views: splat_fit.py's held-out keyframes (every 8th per lens, never trained on), rendered on the same 724x469
virtual pinholes with the raw dead-reckoned pose. Variants, composited the way the viewer draws them (opaque meshes
z-tested against the splats; where the splats are in front they are drawn over the mesh with their transmittance):
  splats            all gaussians (Live mode without the atlas)
  atlas_flat+splats the flat ground atlas (--flat-ground) under the non-ground splats (ground-layer splats hidden)
  atlas_3d+splats   the height-field atlas of <scene>/ground under the non-ground splats
  full              atlas_3d + textured curbs / facades (<scene>/texmesh) + non-ground splats
Scores: PSNR over the valid pixels (inside the lens, not sky, not movers) (a) raw and (b) after a per-image affine
colour fit (gain + bias per channel), because the splats' colours live in the front lens's colour space while
the textures carry the ground atlas's exposure gains; plus the same on the pixels the meshes cover.
"""
import argparse, json, sys, time
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from pipeline.common.rig import load_rig  # noqa: E402
from pipeline.lite.common import GRID, save_small_png  # noqa: E402
from pipeline.lite.raster import bary_original, rasterize  # noqa: E402
from pipeline.lite.splat_depth import SplatScene, view_list  # noqa: E402
from pipeline.lite.splat_fit import MOVERS, SKY, grid_maps, pinhole  # noqa: E402


def sample(img, x, y):
    """bilinear lookup of img at float pixel coordinates (any count; cv2.remap needs < 32k per side)."""
    n = len(x)
    w = 1024
    pad = (-n) % w
    mx = np.pad(x.astype(np.float32), (0, pad)).reshape(-1, w)
    my = np.pad(y.astype(np.float32), (0, pad)).reshape(-1, w)
    out = cv2.remap(img, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    return out.reshape(-1, img.shape[2])[:n].astype(np.float32) / 255


class TexturedMesh:
    """World-space triangles with per-vertex uv (pixels of their texture) and a texture per face."""

    def __init__(self):
        self.P, self.UV, self.F, self.tex = [], [], [], []
        self.images = []
        self.n = 0

    def add(self, P, UVpx, F, img_rgba):
        tid = len(self.images)
        self.images.append(img_rgba)
        self.P.append(P)
        self.UV.append(UVpx)
        self.F.append(F + self.n)
        self.tex.append(np.full(len(F), tid))
        self.n += len(P)

    def done(self):
        cat = lambda a, d: np.concatenate(a) if a else np.zeros(d)  # noqa: E731
        self.P, self.UV = cat(self.P, (0, 3)), cat(self.UV, (0, 2))
        self.F, self.tex = cat(self.F, (0, 3)).astype(np.int64), cat(self.tex, (0,)).astype(np.int64)
        return self

    def render(self, T_world_cam, K, size=GRID):
        """-> rgb float (H,W,3) 0-1, z (H,W) (inf empty), cover (H,W) bool."""
        W, H = size
        Ti = np.linalg.inv(T_world_cam)
        Xc = self.P @ Ti[:3, :3].T + Ti[:3, 3]
        ok = Xc[:, 2] > 0.2
        uv = Xc[:, :2] / np.where(ok, Xc[:, 2], 1)[:, None] * [K[0, 0], K[1, 1]] + K[:2, 2]
        tri, dep = rasterize(uv, Xc[:, 2], self.F, W, H, vvalid=ok)
        rgb = np.zeros((H, W, 3), np.float32)
        cover = np.zeros((H, W), bool)
        if (tri >= 0).any():
            i, j, f, w0, w1, w2 = bary_original(uv, self.F, tri, H, W)
            # perspective-correct texture coordinates
            iz = 1 / Xc[f, 2]
            wz = np.stack([w0 * iz[:, 0], w1 * iz[:, 1], w2 * iz[:, 2]], 1)
            wz /= wz.sum(1, keepdims=True)
            t = (self.UV[f] * wz[..., None]).sum(1)
            tid = self.tex[tri[i, j]]
            for k in np.unique(tid):
                m = tid == k
                img = self.images[k]
                s = sample(img, t[m, 0] - 0.5, t[m, 1] - 0.5)
                a = s[:, 3] > 0.5 if img.shape[2] == 4 else np.ones(len(s), bool)
                ii, jj = i[m][a], j[m][a]
                rgb[ii, jj] = s[a, :3]
                cover[ii, jj] = True
        dep = np.where(cover, dep, np.inf)
        return rgb, dep, cover


def load_ground(ground_dir, mesh, near_xy=None, radius=60.0):
    g = json.loads((Path(ground_dir) / "ground.json").read_text())
    for t in g["tiles"]:
        x0, y0, x1, y1 = t["bounds"]
        if near_xy is not None and np.min(np.hypot(near_xy[:, 0] - (x0 + x1) / 2, near_xy[:, 1] - (y0 + y1) / 2)) > radius:
            continue
        img = cv2.imread(str(Path(ground_dir) / t["texture"]), cv2.IMREAD_UNCHANGED)
        img = cv2.cvtColor(img, cv2.COLOR_BGRA2RGBA)
        r, c = t["grid"]["rows"], t["grid"]["cols"]
        X, Y = np.meshgrid(np.linspace(x0, x1, c), np.linspace(y0, y1, r))
        Z = np.array(t["grid"]["z"], np.float64).reshape(r, c)
        P = np.stack([X, Y, Z], -1).reshape(-1, 3)
        ts, gut = t["texelSize"], t["gutter"]
        UV = np.stack([(P[:, 0] - x0) / ts + gut, (P[:, 1] - y0) / ts + gut], 1)
        q = np.arange(r * c).reshape(r, c)
        a, b, cc, d = q[:-1, :-1].ravel(), q[:-1, 1:].ravel(), q[1:, :-1].ravel(), q[1:, 1:].ravel()
        F = np.concatenate([np.stack([a, b, d], 1), np.stack([a, d, cc], 1)])
        mesh.add(P, UV, F, img)


def load_texmesh(scene, mesh):
    tj = Path(scene) / "texmesh/texmesh.json"
    if not tj.exists():
        return 0
    doc = json.loads(tj.read_text())
    n = 0
    for ch in doc["chunks"]:
        b = (tj.parent / ch["file"]).read_bytes()
        V, T = ch["vertices"], ch["triangles"]
        P = np.frombuffer(b, "<f4", 3 * V, 0).reshape(V, 3).astype(np.float64) + ch["origin"]
        UV = np.frombuffer(b, "<f4", 2 * V, 12 * V).reshape(V, 2).astype(np.float64)
        off = 20 * V + V + (-V) % 4
        F = np.frombuffer(b, "<u4", 3 * T, off).reshape(T, 3).astype(np.int64)
        img = cv2.cvtColor(cv2.imread(str(tj.parent / ch["texture"])), cv2.COLOR_BGR2RGB)
        mesh.add(P, UV * [img.shape[1], img.shape[0]], F, img)
        n += T
    return n


def psnr(a, b, m):
    if m.sum() < 50:
        return None
    mse = ((a[m] - b[m]) ** 2).mean()
    return float(-10 * np.log10(max(mse, 1e-10)))


def affine_fit(pred, tgt, m):
    out = pred.copy()
    if m.sum() < 50:
        return out
    for c in range(3):
        A = np.stack([pred[m][:, c], np.ones(m.sum())], 1)
        g, b = np.linalg.lstsq(A, tgt[m][:, c], rcond=None)[0]
        out[..., c] = pred[..., c] * g + b
    return np.clip(out, 0, 1)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--scene", type=Path, required=True)
    ap.add_argument("--flat-ground", type=Path)
    ap.add_argument("--t0", type=float, default=20.0)
    ap.add_argument("--t1", type=float, default=30.0)
    ap.add_argument("--holdout", type=int, default=8)
    ap.add_argument("--out", type=Path)
    ap.add_argument("--sheet", type=Path)
    ap.add_argument("--max-views", type=int, default=0)
    a = ap.parse_args(argv)
    T0 = time.time()
    root = a.root
    rig = load_rig(root / "calib/rig.json")
    views = view_list(root, a.t0, a.t1)
    held = []
    per = {}
    for v in views:
        per.setdefault(v["cam"], []).append(v)
    for c, vl in per.items():
        held += [v for k, v in enumerate(vl) if k % a.holdout == a.holdout // 2]
    if a.max_views:
        held = held[:: max(1, len(held) // a.max_views)]
    S = SplatScene(root / "work-splat/splats.npz")
    ground_layer = S.xyz[:, 2] < 0.25
    m_nog = S.subset(~ground_layer)
    path_xy = np.array([v["T"][:2, 3] for v in views])
    g3 = TexturedMesh()
    load_ground(a.scene / "ground", g3, path_xy)
    meshes_d = {}
    if a.flat_ground:
        mf = TexturedMesh()
        load_ground(a.flat_ground, mf, path_xy)
        meshes_d["atlas_flat+splats"] = mf.done()
    meshes_d["atlas_3d+splats"] = g3.done()
    full = TexturedMesh()
    load_ground(a.scene / "ground", full, path_xy)
    ntm = load_texmesh(a.scene, full)
    meshes_d["full"] = full.done()
    print(f"{len(held)} held-out views; texmesh {ntm} triangles; loaded in {time.time() - T0:.0f} s", flush=True)
    names = ["splats"] + list(meshes_d)
    res = {n: {"raw": [], "fit": [], "mesh_px_fit": [], "lens": []} for n in names}
    sheet = []
    for k, v in enumerate(held):
        cam = rig[v["cam"]]
        K = pinhole(cam)
        gx, gy, okl = grid_maps(cam, K)
        img = cv2.imread(str(root / f"data/drive/frames/{v['cam']}/{v['n']:06d}.jpg"))
        img = cv2.resize(img, GRID, interpolation=cv2.INTER_AREA)
        tgt = cv2.remap(img, gx, gy, cv2.INTER_LINEAR)[..., ::-1].astype(np.float32) / 255
        near = lambda q: cv2.remap(q, gx, gy, cv2.INTER_NEAREST)  # noqa: E731
        sem = near(cv2.imread(str(root / f"masks/semantic/{v['cam']}/{v['n']:06d}.png"), cv2.IMREAD_UNCHANGED))
        dp = root / f"masks/dyn/{v['cam']}/{v['n']:06d}.png"
        dyn = near(cv2.imread(str(dp), cv2.IMREAD_UNCHANGED).astype(np.float32)) > 0 if dp.exists() else sem < 0
        mover = cv2.dilate((dyn | np.isin(sem, list(MOVERS))).astype(np.uint8), np.ones((7, 7), np.uint8)) > 0
        valid = okl & ~mover & (sem != SKY)
        rs, zs, al = S.render(v["T"], K)
        rn, zn, an = S.render(v["T"], K, model=m_nog)
        zn = np.where(an > 0.5, zn, np.inf)
        outs = {"splats": (rs, np.zeros(rs.shape[:2], bool))}
        for name, M in meshes_d.items():
            rm, zm, cov = M.render(v["T"], K)
            front = cov & (zm < zn + 0.3)
            comp = rn + (1 - an)[..., None] * np.where(cov[..., None], rm, 0)
            comp = np.where(front[..., None], rm, comp)
            outs[name] = (np.clip(comp, 0, 1), cov)
        cover_any = outs["full"][1] if "full" in outs else None
        for name, (pred, cov) in outs.items():
            res[name]["raw"].append(psnr(pred, tgt, valid))
            pf = affine_fit(pred, tgt, valid)
            res[name]["fit"].append(psnr(pf, tgt, valid))
            res[name]["mesh_px_fit"].append(psnr(pf, tgt, valid & cover_any) if cover_any is not None else None)
            res[name]["lens"].append(v["cam"])
        if a.sheet and v["cam"] in ("front", "right_pillar", "left_repeater") and sum(1 for s in sheet if s[0] == v["cam"]) < 1 and k % 3 == 0:
            tiles = [tgt] + [affine_fit(outs[n][0], tgt, valid) for n in ("splats", "full")]
            sheet.append((v["cam"], np.concatenate(tiles, 1), [res[n]["fit"][-1] for n in ("splats", "full")]))
        if k % 10 == 0:
            print(f"  {k}/{len(held)} {v['cam']} " + " ".join(f"{n} {res[n]['fit'][-1]:.2f}" for n in names if res[n]['fit'][-1]), flush=True)
    summary = {}
    for n in names:
        r = res[n]
        f = lambda key: round(float(np.mean([x for x in r[key] if x is not None])), 2) if any(x is not None for x in r[key]) else None  # noqa: E731
        lens = {}
        for c in sorted(set(r["lens"])):
            lens[c] = round(float(np.mean([x for x, l in zip(r["fit"], r["lens"]) if l == c and x is not None])), 2)
        summary[n] = dict(psnr_raw=f("raw"), psnr_fit=f("fit"), psnr_fit_mesh_pixels=f("mesh_px_fit"), per_lens_fit=lens)
    out = dict(views=len(held), window=[a.t0, a.t1], texmesh_triangles=ntm, seconds=round(time.time() - T0), variants=summary)
    print(json.dumps(out, indent=1))
    if a.out:
        a.out.write_text(json.dumps(out, indent=1))
    if a.sheet and sheet:
        rows = []
        for cam, im, ps in sheet:
            im = (np.clip(im, 0, 1) * 255).astype(np.uint8)[..., ::-1].copy()
            for x, lab in zip((0, GRID[0], 2 * GRID[0]), (f"photo {cam} (held out)", f"splats {ps[0]:.1f} dB", f"atlas 3D + meshes + splats {ps[1]:.1f} dB")):
                cv2.putText(im, lab, (x + 8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
            rows.append(im)
        save_small_png(np.concatenate(rows, 0), a.sheet, max_kb=390)


if __name__ == "__main__":
    main()
