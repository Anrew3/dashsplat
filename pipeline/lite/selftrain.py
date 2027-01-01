#!/usr/bin/env python3
"""V12 self-training pilot (research/11 section E): the multi-view 3D map relabels frames, the segmenter is
LoRA-fine-tuned on those labels, and a held-out gate decides whether the adapter is kept. See SELFTRAIN.md.

One stage per process (one model resident, MPS, nice -n 10, OMP_NUM_THREADS=2):

  infer   Mask2Former Vistas (+ optional LoRA adapter, --lora) single native pass at 1448x938 (the perceive
          default) on the selected keyframes -> <work>/<tag>/masks/semantic|paint/<cam>/<n>.png (Cityscapes ids on the
          724x469 grid, as perceive writes them) and raw/<cam>/<n>.png (raw Vistas ids at half native size) for
          the front frames and the 20 bake-off frames. <work>/<tag> symlinks calib, poses, data, depth to --root, so
          pipeline.semantics.fuse runs on it unchanged.
  fuse    pipeline.semantics.fuse on <work>/<tag> for a time window -> <work>/<tag>/maps/<name>/voxels.npz, plus
          agree.npy: per voxel, the number of VIEWS whose own label equals the voxel's label (the >= 3 guard).
  labels  pseudo-labels for the training frames: each pixel is lifted to 3D with the frame's own depth (so it is
          z-buffered by construction) and takes the label of the fused voxel it lands in, when conf >= 0.7 and
          >= 3 agreeing views; accepted thin instances (instances.json status 'observed') are rendered over it with
          an occlusion test against the frame depth; road pixels on bright paint in the ground atlas become 'paint'.
          Everything else is 255 (ignore). Where the label disagrees with the model's own mask the pixel is kept
          only on strong evidence (conf >= 0.85 and >= 5 agreeing views, or instance / atlas paint), else ignored.
  train   LoRA (peft) on the Mask2Former pixel decoder, transformer decoder, mask embedder and the last Swin stage
          (rank 8); the semantic probabilities (sum over queries of class x mask) are pooled into the 20 label
          groups (19 Cityscapes + paint) and trained with class-balanced NLL, ignore 255.
  score   held-out metrics (see SELFTRAIN.md) -> <work>/eval.json and the per-class accept / reject verdict.
  sheets  pipeline/lite/report/v12-*.png

    OMP_NUM_THREADS=2 nice -n 10 python -m pipeline.lite.selftrain --stage infer --tag base --t0 0 --t1 60
"""
import argparse, json, resource, sys, time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from pipeline.lite.common import GRID, atomic_imwrite, atomic_write_json  # noqa: E402

RS = (Path.home() / "orca/dashsplat-work/hf5min")
WORK = (Path.home() / "orca/dashsplat-work/v12")
GT = RS / "b2/gt"
CAMS = ["front", "back", "left_pillar", "right_pillar", "left_repeater", "right_repeater"]
NATIVE = (1448, 938)
PAINT = 19                     # label group 19 = lane paint (Vistas lane marking / crosswalk), 0-18 Cityscapes
VOID = 20                      # Vistas classes with no Cityscapes id (ego vehicle, animals ...): never a target
NG = 21
NAMES = ["road", "sidewalk", "building", "wall", "fence", "pole", "light", "sign", "vegetation", "terrain", "sky",
         "person", "rider", "car", "truck", "bus", "train", "motorcycle", "bicycle", "paint"]
MIN_CONF, MIN_AGREE = 0.7, 3
STRONG_CONF, STRONG_AGREE = 0.85, 5
TRAIN_T, HELD_T = (0.0, 40.0), (42.0, 60.0)
LORA_TARGETS = (r".*(pixel_level_module\.decoder\.encoder\.layers\.\d+\.(self_attn\.(value_proj|output_proj)|fc1|fc2)"
                r"|transformer_module\.decoder\.layers\.\d+\.(self_attn\.(q_proj|v_proj)|fc1|fc2)"
                r"|mask_predictor\.mask_embedder\.\d+\.0"
                r"|encoder\.layers\.3\.blocks\.\d+\.attention\.(q_proj|v_proj))$")


# ------------------------------------------------------------------------------------------------ frames
def bakeoff():
    return json.loads((GT / "frames.json").read_text())


def keyviews(t0, t1, front_every=2, side_every=2, root=RS):
    """(t, cam, n) keyframe views with a depth file in [t0, t1]; every k-th of them per camera."""
    kf = json.loads((root / "depth/keyframes.json").read_text())["frames"]
    out = []
    for c in CAMS:
        rows = [e for e in kf[c] if t0 <= e.get("t_key", e["t"]) <= t1 and (root / "depth" / c / f"{e['n']:06d}.npy").exists()]
        rows = rows[::front_every if c == "front" else side_every]
        out += [(float(e["t"]), c, int(e["n"])) for e in rows]
    return sorted(out)


def near_bakeoff(t, cam, margin=1.0):
    return any(f["cam"] == cam and abs(f["t"] - t) <= margin for f in bakeoff())


def train_views():
    return [v for v in keyviews(*TRAIN_T, front_every=2, side_every=2) if not near_bakeoff(v[0], v[1])][::2]


def held_views():
    """the base run's views (every 2nd keyframe with depth over 0-60 s) that fall in the held-out window"""
    return [v for v in keyviews(0.0, 60.0, front_every=2, side_every=2) if HELD_T[0] <= v[0] <= HELD_T[1]]


def mk_root(tag):
    r = WORK / tag
    r.mkdir(parents=True, exist_ok=True)
    for d in ("calib", "poses", "data", "depth"):
        if not (r / d).exists():
            (r / d).symlink_to(RS / d)
    return r


def load_rgb(cam, n):
    import cv2
    return cv2.imread(str(RS / "data/drive/frames" / cam / f"{n:06d}.jpg"))[..., ::-1].copy()


def native_rgb(rgb):
    import cv2
    if rgb.shape[1] != NATIVE[0]:
        rgb = cv2.resize(rgb, NATIVE, interpolation=cv2.INTER_AREA)
    return rgb


def group_matrix(id2label):
    """(C_vistas, NG) 0/1 matrix and the id -> group lut."""
    from pipeline.lite import segmodels
    lut = np.full(256, VOID, np.uint8)
    for k, v in id2label.items():
        c = segmodels.VISTAS_TO_CITY.get(v, 255)
        lut[k] = PAINT if v in segmodels.VISTAS_PAINT else (VOID if c == 255 else c)
    M = np.zeros((len(id2label), NG), np.float32)
    M[np.arange(len(id2label)), lut[:len(id2label)]] = 1
    return M, lut


def city_from_groups(g):
    """group map -> Cityscapes ids as perceive writes them (paint is road, void is wall like perceive's lut)"""
    c = g.copy()
    c[g == PAINT] = 0
    c[g == VOID] = 3
    return c


# ------------------------------------------------------------------------------------------------ model
def load_model(dev, lora=None):
    from pipeline.lite import native as nat
    m = nat.M2F(dev)
    if lora:
        from peft import PeftModel
        m.model = PeftModel.from_pretrained(m.model, str(lora)).merge_and_unload().eval()
    return m


def stage_infer(a):
    import cv2, torch
    from pipeline.common import rig as crig
    from pipeline.lite import native as nat, segmodels
    from pipeline.lite.perceive import CamGeom
    dev = torch.device("mps")
    root = mk_root(a.tag)
    m = load_model(dev, a.lora)
    lut_city = np.full(256, 3, np.uint8)
    paint_lut = np.zeros(256, bool)
    for k, v in m.id2label.items():
        c = segmodels.VISTAS_TO_CITY.get(v, 3)
        lut_city[k] = 3 if c == 255 else c
        paint_lut[k] = v in segmodels.VISTAS_PAINT
    rig = crig.load_rig(RS / "calib/rig.json")
    geoms = {c: CamGeom(rig[c]) for c in CAMS}
    if a.views == "bakeoff":
        views = [(f["t"], f["cam"], f["n"]) for f in bakeoff()]
    elif a.views == "held":
        views = held_views()
    else:
        views = keyviews(a.t0, a.t1, a.front_every, a.side_every)
    t_start, done, mem = time.time(), 0, 0.0
    for t, cam, n in views:
        out = root / "masks/semantic" / cam / f"{n:06d}.png"
        raw_p = root / "raw" / cam / f"{n:06d}.png"
        want_raw = cam == "front" or a.views == "bakeoff"
        if out.exists() and (raw_p.exists() or not want_raw):
            continue
        raw = m.single(native_rgb(load_rgb(cam, n)), NATIVE)
        lab, paint = nat.raw_to_grid(raw, lut_city, paint_lut, GRID)
        wm = geoms[cam].wm
        atomic_imwrite(root / "masks/paint" / cam / f"{n:06d}.png", ((paint & wm) * 255).astype(np.uint8))
        if want_raw:
            atomic_imwrite(raw_p, raw)
        atomic_imwrite(out, np.where(wm, lab, 255).astype(np.uint8))
        done += 1
        mem = max(mem, torch.mps.driver_allocated_memory() / 1e9)
        torch.mps.empty_cache()
        if done % 25 == 0:
            print(f"{a.tag}: {done}/{len(views)} {(time.time() - t_start) / done:.2f} s/frame, mps {mem:.2f} GB", flush=True)
    atomic_write_json(root / "infer.json", dict(views=len(views), done=done, s=round(time.time() - t_start, 1),
                                                mps_gb=round(mem, 2), lora=str(a.lora) if a.lora else None))
    print(f"{a.tag}: {done} frames in {time.time() - t_start:.0f} s, mps {mem:.2f} GB")


# ------------------------------------------------------------------------------------------------ fusion
def stage_fuse(a):
    from pipeline.semantics import fuse
    root = mk_root(a.tag)
    out = root / "maps" / a.name / "voxels.npz"
    out.parent.mkdir(parents=True, exist_ok=True)
    fuse.main(["--root", str(root), "--t0", str(a.t0), "--t1", str(a.t1), "--out", str(out),
               "--depth-rel-sigma", "0.1", "--depth-rel-sigma-ground", "0.02"])
    agree = agree_counts(root, a.t0, a.t1, out)
    np.save(out.with_name("agree.npy"), agree)
    print("voxels", len(agree), "with >= 3 agreeing views", int((agree >= 3).sum()))


def voxel_keys(v, Xw):
    from pipeline.semantics.fuse import pack
    return pack(np.floor((Xw - v["origin"]) / v["voxel_size"]).astype(np.int64))


def agree_counts(root, t0, t1, vox_path):
    """Per fused voxel: number of views in which at least one sample pixel landing in it had the voxel's label."""
    from pipeline.semantics.common import load_voxels
    from pipeline.semantics.fuse import Fuser, load_view, pack
    v = load_voxels(vox_path)
    keys = pack(v["ijk"])
    order = np.argsort(keys)
    ks = keys[order]
    F = Fuser(root, t0=t0, t1=t1, log=lambda *x: None)
    cnt = np.zeros(len(keys), np.int32)
    for t, cam, n in F.views:
        g = F.grid(cam, 4)
        d = load_view(root, cam, n, g)
        if d is None:
            continue
        z, sem, _ = d
        keep = (z > 0) & (z <= 60) & (sem != 255)
        if not keep.any():
            continue
        T = F.poses(cam, t, g)[g.row[keep]]
        Xw = np.einsum("nij,nj->ni", T[:, :3, :3], g.f[keep] * z[keep, None]) + T[:, :3, 3] + F.anchor
        k = voxel_keys(v, Xw)
        i = np.clip(np.searchsorted(ks, k), 0, len(ks) - 1)
        hit = ks[i] == k
        vi = order[i[hit]]
        ok = sem[keep][hit] == v["label"][vi]
        cnt[np.unique(vi[ok])] += 1
    return cnt


class Map:
    def __init__(self, vox_path):
        from pipeline.semantics.common import load_voxels
        from pipeline.semantics.fuse import pack
        self.v = load_voxels(vox_path)
        keys = pack(self.v["ijk"])
        self.order = np.argsort(keys)
        self.ks = keys[self.order]
        self.agree = np.load(Path(vox_path).with_name("agree.npy"))

    def lookup(self, Xw):
        """-> (label, conf, agree) per point, label 255 where no voxel"""
        k = voxel_keys(self.v, Xw)
        i = np.clip(np.searchsorted(self.ks, k), 0, len(self.ks) - 1)
        hit = self.ks[i] == k
        vi = self.order[i]
        lab = np.where(hit, self.v["label"][vi], 255).astype(np.uint8)
        return lab, np.where(hit, self.v["conf"][vi], 0), np.where(hit, self.agree[vi], 0)


# ------------------------------------------------------------------------------------------------ pseudo-labels
class Geo:
    def __init__(self):
        from pipeline.common import rig as crig
        from pipeline.semantics.fuse import CamGrid
        self.crig = crig
        self.rig = crig.load_rig(RS / "calib/rig.json")
        self.traj = crig.Trajectory(RS / "poses/ego.npz", timeline=RS / "data/drive/timeline.npz")
        self.grids = {c: CamGrid(self.rig[c], GRID[0], GRID[1], 1, 0.25) for c in CAMS}

    def lift(self, cam, t, n):
        """world points of every grid pixel with valid depth -> (I, J, Xw, z)"""
        g = self.grids[cam]
        z = np.load(RS / "depth" / cam / f"{n:06d}.npy").astype(np.float32)[g.I, g.J]
        ok = (z > 0) & (z <= 60)
        T = self.crig.T_world_cam(self.rig[cam], t, g.row_v, self.traj)[g.row[ok]]
        Xw = np.einsum("nij,nj->ni", T[:, :3, :3], g.f[ok] * z[ok, None]) + T[:, :3, 3]
        return g.I[ok], g.J[ok], Xw, z[ok]

    def project(self, cam, t, Xw):
        """world points -> (grid x, grid y, z) with the mid-row pose"""
        c = self.rig[cam]
        T = self.crig.T_world_cam(c, t, None, self.traj)
        Xc = (Xw - T[:3, 3]) @ T[:3, :3]
        with np.errstate(invalid="ignore", divide="ignore"):
            uv, ok = c.project(Xc)
        x = np.where(ok, uv[..., 0] * GRID[0] / c.width - 0.5, np.nan)
        y = np.where(ok, uv[..., 1] * GRID[1] / c.height - 0.5, np.nan)
        return x, y, Xc[..., 2]


def load_instances(path):
    keep = []
    for i in json.loads(Path(path).read_text())["instances"]:
        if i["status"] == "observed" and i["kind"] in ("pole", "sign", "traffic_light", "street_light"):
            keep.append(i)
    return keep


def render_instances(geo, cam, t, inst, depth_grid, model_lab=None, r_pole=0.08, max_shift=16, min_iou=0.25):
    """label map (255 = none) of the accepted thin instances, occlusion-tested against the frame depth. With
    model_lab, every instance is registered to the frame: the 2-D shift (<= max_shift px) that best overlaps the
    model's own pole / light / sign pixels is applied, and an instance whose best IoU is < min_iou is skipped
    (pose and depth errors put a reconstruction ~1 m off; the per-view check keeps only instances this view
    confirms, and the label then adds the parts of the object the model missed)."""
    import cv2
    H, W = GRID[1], GRID[0]
    lab = np.full((H, W), 255, np.uint8)
    zbuf = np.full((H, W), np.inf, np.float32)
    c = geo.rig[cam]
    f_grid = float(c.params[0]) * GRID[0] / c.width
    thin = None if model_lab is None else np.isin(model_lab, (5, 6, 7))
    d = depth_grid
    stats = dict(tried=0, kept=0)
    for i in inst:
        il = np.full((H, W), 255, np.uint8)
        iz = np.full((H, W), np.inf, np.float32)
        for cyl in i["mesh"].get("cylinders", []):
            p0, p1 = np.array(cyl[:3]), np.array(cyl[3:6])
            L = np.linalg.norm(p1 - p0)
            s = np.linspace(0, 1, max(2, int(L / 0.05) + 1))[:, None]
            x, y, z = geo.project(cam, t, p0 + s * (p1 - p0))
            ok = np.isfinite(x) & np.isfinite(y) & (z > 1.0) & (z < 60)
            if ok.sum() < 2:
                continue
            m = np.zeros((H, W), np.uint8)
            for xi, yi, zi in zip(x[ok], y[ok], z[ok]):
                r = max(0.7, min(r_pole * f_grid / zi, 12))
                cv2.circle(m, (int(round(xi * 4)), int(round(yi * 4))), int(round(r * 4)), 1, -1, shift=2)
            zz = float(np.median(z[ok]))
            sel = (m > 0) & (zz < iz)
            il[sel], iz[sel] = 5, zz
        cls = {"sign": 7, "traffic_light": 6}.get(i["kind"])
        for pl in (i["mesh"].get("plates", []) if cls else []):
            C = np.array(pl["corners"], float)
            x, y, z = geo.project(cam, t, C)
            if not (np.all(np.isfinite(x)) and np.all(z > 1.0) and np.all(z < 60)):
                continue
            m = np.zeros((H, W), np.uint8)
            cv2.fillConvexPoly(m, np.round(np.stack([x, y], 1) * 4).astype(np.int32), 1, shift=2)
            zz = float(z.mean())
            sel = (m > 0) & (zz < iz)
            il[sel], iz[sel] = cls, zz
        has = il != 255
        if has.sum() < 3:
            continue
        stats["tried"] += 1
        if thin is not None:
            ys, xs = np.nonzero(has)
            best, bs = -1.0, (0, 0)
            for dy in range(-max_shift, max_shift + 1, 2):
                for dx in range(-max_shift, max_shift + 1, 2):
                    yy, xx = ys + dy, xs + dx
                    ok = (yy >= 0) & (yy < H) & (xx >= 0) & (xx < W)
                    inter = thin[yy[ok], xx[ok]].sum()
                    y0, y1 = max(0, ys.min() + dy - 4), min(H, ys.max() + dy + 5)
                    x0, x1 = max(0, xs.min() + dx - 4), min(W, xs.max() + dx + 5)
                    union = has.sum() + thin[y0:y1, x0:x1].sum() - inter
                    iou = inter / max(union, 1)
                    if iou > best:
                        best, bs = iou, (dy, dx)
            if best < min_iou:
                continue
            il = np.roll(il, bs, (0, 1))
            iz = np.roll(iz, bs, (0, 1))
            has = il != 255
        vis = has & (iz < zbuf) & ((d <= 0) | (d >= 0.8 * iz))   # not hidden behind something markedly nearer
        lab[vis], zbuf[vis] = il[vis], iz[vis]
        stats["kept"] += 1
    return lab, stats


class Atlas:
    """bright-paint mask of the ground atlas (scene/ground tiles): luminance top-hat over a 1 m median"""

    def __init__(self, gdir=RS / "scene/ground", thr=22):
        self.gdir, self.thr, self.cache = gdir, thr, {}
        self.tiles = {t["id"]: t for t in json.loads((gdir / "ground.json").read_text())["tiles"]}

    def tile(self, tid):
        if tid not in self.cache:
            import cv2
            t = self.tiles.get(tid)
            if t is None:
                self.cache[tid] = None
            else:
                from PIL import Image
                im = np.asarray(Image.open(self.gdir / t["texture"]).convert("RGBA"))
                prov = cv2.imread(str(self.gdir / t["provenance"]), 0)
                L = cv2.cvtColor(np.ascontiguousarray(im[..., :3]), cv2.COLOR_RGB2GRAY)
                k = int(round(1.0 / t["texelSize"])) | 1
                bg = cv2.medianBlur(L, min(k, 255))
                paint = ((L.astype(np.int16) - bg) > self.thr) & (prov == 255) & (im[..., 3] > 200)
                self.cache[tid] = (t, paint)
        return self.cache[tid]

    def paint_at(self, X):
        out = np.zeros(len(X), bool)
        tx, ty = np.floor(X[:, 0] / 10.24).astype(int), np.floor(X[:, 1] / 10.24).astype(int)
        for a, b in set(zip(tx.tolist(), ty.tolist())):
            r = self.tile(f"{a}_{b}")
            if r is None:
                continue
            t, paint = r
            s = (tx == a) & (ty == b)
            gp, ts = t["gutter"], t["texelSize"]
            j = np.floor((X[s, 0] - t["bounds"][0]) / ts + gp).astype(int)
            i = np.floor((X[s, 1] - t["bounds"][1]) / ts + gp).astype(int)
            j, i = np.clip(j, 0, paint.shape[1] - 1), np.clip(i, 0, paint.shape[0] - 1)
            out[s] = paint[i, j]
        return out


def pseudo_label(geo, mp, cam, t, n, inst=None, atlas=None, model_lab=None, strict=True):
    """-> (label uint8 on GRID, 255 ignore; source map 0 none / 1 voxel / 2 instance / 3 atlas paint; info dict)"""
    import cv2
    H, W = GRID[1], GRID[0]
    I, J, Xw, z = geo.lift(cam, t, n)
    lab, conf, agree = mp.lookup(Xw)
    good = (lab != 255) & (conf >= MIN_CONF) & (agree >= MIN_AGREE)
    strong = good & (conf >= STRONG_CONF) & (agree >= STRONG_AGREE)
    L = np.full((H, W), 255, np.uint8)
    S = np.zeros((H, W), np.uint8)
    ST = np.zeros((H, W), bool)
    info = {}
    L[I[good], J[good]] = lab[good]
    S[I[good], J[good]] = 1
    ST[I[strong], J[strong]] = True
    # ignore a 1 px band where two voxel classes meet (depth error at a boundary picks the wrong voxel)
    lo = cv2.erode(L, np.ones((3, 3), np.uint8))
    hi = cv2.dilate(np.where(L == 255, 0, L).astype(np.uint8), np.ones((3, 3), np.uint8))
    band = (L != 255) & ((lo != L) & (lo != 255) | (hi != L))
    L[band], S[band] = 255, 0
    if atlas is not None:
        road = good & (lab == 0)
        p = np.zeros(len(I), bool)
        p[road] = atlas.paint_at(Xw[road])
        L[I[p], J[p]] = PAINT
        S[I[p], J[p]] = 3
    if inst:
        dg = np.zeros((H, W), np.float32)
        dg[I, J] = z
        r, ist = render_instances(geo, cam, t, inst, dg, model_lab)
        m = r != 255
        L[m], S[m] = r[m], 2
        info["instances"] = ist
    if model_lab is not None:
        lab_m = model_lab
        has = L != 255
        dis = has & (lab_m != L)
        info.update(labelled=int(has.sum()), agree=int((has & ~dis).sum()), disagree=int(dis.sum()))
        if strict:   # disagreement survives only on strong 3D evidence or an instance / atlas source
            drop = dis & (S == 1) & ~ST
            # a 25 cm voxel cannot overrule a sub-voxel class: the model's paint / pole / light / sign inside a
            # voxel labelled otherwise is ignored, never trained away
            sub = dis & (S == 1) & np.isin(lab_m, (5, 6, 7, PAINT))
            L[drop | sub], S[drop | sub] = 255, 0
            info["dropped_weak_disagree"] = int(drop.sum())
            info["dropped_subvoxel"] = int((sub & ~drop).sum())
    info["kept"] = int((L != 255).sum())
    return L, S, info


def model_groups(tag, cam, n):
    """the model's own mask in label groups (Cityscapes + paint) on the grid"""
    import cv2
    r = WORK / tag
    c = cv2.imread(str(r / "masks/semantic" / cam / f"{n:06d}.png"), 0)
    p = cv2.imread(str(r / "masks/paint" / cam / f"{n:06d}.png"), 0)
    if c is None:
        return None
    g = c.copy()
    g[(p > 0) & (c == 0)] = PAINT
    return g


def stage_labels(a):
    import cv2
    geo = Geo()
    mp = Map(WORK / "base/maps/train/voxels.npz")
    inst = load_instances(RS / "maps/semantics/instances.json")
    atlas = Atlas()
    out = WORK / "labels"
    stats = dict(frames=0, per_class=[0] * 20, labelled=0, agree=0, disagree=0, dropped_weak_disagree=0, dropped_subvoxel=0, kept=0,
                 sources={1: 0, 2: 0, 3: 0}, pixels=0)
    t_s = time.time()
    views = train_views()
    for t, cam, n in views:
        mg = model_groups("base", cam, n)
        if mg is None:
            continue
        L, S, info = pseudo_label(geo, mp, cam, t, n, inst, atlas, mg)
        atomic_imwrite(out / cam / f"{n:06d}.png", L)
        atomic_imwrite(out / cam / f"{n:06d}_src.png", S)
        stats["frames"] += 1
        stats["pixels"] += int((mg != 255).sum())
        for k in ("labelled", "agree", "disagree", "dropped_weak_disagree", "dropped_subvoxel", "kept"):
            stats[k] += info.get(k, 0)
        bc = np.bincount(L[L != 255], minlength=20)
        stats["per_class"] = [x + int(y) for x, y in zip(stats["per_class"], bc[:20])]
        for s in (1, 2, 3):
            stats["sources"][s] += int(((S == s) & (L != 255)).sum())
    stats["per_class"] = dict(zip(NAMES, stats["per_class"]))
    stats["sources"] = {"voxel": stats["sources"][1], "instance": stats["sources"][2], "atlas_paint": stats["sources"][3]}
    stats["views"] = [[t, c, n] for t, c, n in views]
    stats["seconds"] = round(time.time() - t_s, 1)
    atomic_write_json(out / "labels.json", stats, indent=1)
    print(json.dumps({k: v for k, v in stats.items() if k != "views"}, indent=1))


# ------------------------------------------------------------------------------------------------ training
def stage_train(a):
    import cv2, torch
    from peft import LoraConfig, get_peft_model
    torch.manual_seed(0)
    rng = np.random.default_rng(0)
    dev = torch.device("mps")
    lab_dir = WORK / "labels"
    meta = json.loads((lab_dir / "labels.json").read_text())
    views = [tuple(v) for v in meta["views"] if (lab_dir / v[1] / f"{v[2]:06d}.png").exists()]
    m = load_model(dev)
    Mg, _ = group_matrix(m.id2label)
    Mg = torch.from_numpy(Mg).to(dev)
    model = m.model
    for p in model.parameters():
        p.requires_grad_(False)
    cfg = LoraConfig(r=a.rank, lora_alpha=2 * a.rank, lora_dropout=0.0, target_modules=LORA_TARGETS, bias="none")
    model = get_peft_model(model, cfg)
    n_tr = sum(p.numel() for p in model.parameters() if p.requires_grad)
    n_all = sum(p.numel() for p in model.parameters())
    print(f"trainable {n_tr / 1e6:.2f} M of {n_all / 1e6:.1f} M ({100 * n_tr / n_all:.2f} %)")
    model.eval()   # no dropout / drop-path; LoRA dropout is 0
    # class-balanced weights: inverse square root of the pseudo-label frequency, mean 1 over labelled pixels
    freq = np.array([meta["per_class"][k] for k in NAMES], np.float64)
    w = np.where(freq > 0, 1 / np.sqrt(np.maximum(freq, 1)), 0)
    w = w / max((w * freq).sum() / max(freq.sum(), 1), 1e-12)
    w = np.clip(w, 0, 10)
    wt = torch.tensor(np.concatenate([w, [0.0]]), dtype=torch.float32, device=dev)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=a.lr, weight_decay=0.0)
    steps = a.epochs * len(views)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / 20) * max(0.0, 1 - s / steps))
    MEAN = torch.tensor([0.485, 0.456, 0.406], device=dev).view(1, 3, 1, 1)
    STD = torch.tensor([0.229, 0.224, 0.225], device=dev).view(1, 3, 1, 1)
    CW, CH = 896, 576
    log, t0, mem = [], time.time(), 0.0
    step = 0
    for ep in range(a.epochs):
        for vi in rng.permutation(len(views)):
            t, cam, n = views[vi]
            rgb = native_rgb(load_rgb(cam, n))
            L = cv2.imread(str(lab_dir / cam / f"{n:06d}.png"), 0)
            Ln = cv2.resize(L, NATIVE, interpolation=cv2.INTER_NEAREST)
            ys, xs = np.nonzero(Ln != 255)
            if len(ys) < 500:
                continue
            # crop centred near a random labelled pixel (so mostly-unlabelled corners are rarely drawn)
            k = rng.integers(len(ys))
            x0 = int(np.clip(xs[k] - CW // 2, 0, NATIVE[0] - CW)) // 2 * 2
            y0 = int(np.clip(ys[k] - CH // 2, 0, NATIVE[1] - CH)) // 2 * 2
            img = rgb[y0:y0 + CH, x0:x0 + CW]
            lab = Ln[y0:y0 + CH:2, x0:x0 + CW:2]   # labels at half crop resolution (the grid scale)
            if rng.random() < 0.5:
                img, lab = img[:, ::-1], lab[:, ::-1]
            x = torch.from_numpy(np.ascontiguousarray(img)).to(dev).permute(2, 0, 1)[None].float() / 255
            x = (x - MEAN) / STD
            y = torch.from_numpy(np.ascontiguousarray(lab).astype(np.int64)).to(dev)[None]
            o = model(pixel_values=x)
            cls = o.class_queries_logits.softmax(-1)[..., :-1]
            msk = o.masks_queries_logits.sigmoid()
            p = torch.einsum("bqc,bqhw->bchw", cls, msk)
            G = torch.einsum("bchw,cg->bghw", p, Mg)
            G = G / G.sum(1, keepdim=True).clamp_min(1e-6)
            G = torch.nn.functional.interpolate(G, size=lab.shape, mode="bilinear", align_corners=False)
            loss = torch.nn.functional.nll_loss(G.clamp_min(1e-6).log(), y, weight=wt, ignore_index=255)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            step += 1
            mem = max(mem, torch.mps.driver_allocated_memory() / 1e9)
            log.append(float(loss))
            del o, cls, msk, p, G, loss
            torch.mps.empty_cache()
            if step % 20 == 0:
                print(f"ep {ep} step {step}/{steps} loss {np.mean(log[-20:]):.4f} {(time.time() - t0) / step:.2f} s/step "
                      f"mps {mem:.2f} GB", flush=True)
                torch.mps.empty_cache()
    out = WORK / f"lora-{a.name}"
    model.save_pretrained(str(out))
    atomic_write_json(out / "train.json", dict(steps=step, epochs=a.epochs, rank=a.rank, lr=a.lr, crop=[CW, CH],
                                               trainable_m=round(n_tr / 1e6, 2), total_m=round(n_all / 1e6, 1),
                                               class_weight=dict(zip(NAMES, [round(float(v), 3) for v in w])),
                                               loss_first20=float(np.mean(log[:20])), loss_last20=float(np.mean(log[-20:])),
                                               seconds=round(time.time() - t0, 1), mps_gb_max=round(mem, 2),
                                               peak_rss_gb=round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e9, 2),
                                               loss=[round(v, 4) for v in log]), indent=1)
    print(f"saved {out} in {time.time() - t0:.0f} s, mps max {mem:.2f} GB")


# ------------------------------------------------------------------------------------------------ evaluation
def iou_table(pairs, classes=range(20)):
    """pairs: list of (pred, label) group maps -> per-class IoU and pixel count of the label"""
    inter, union, cnt = np.zeros(20), np.zeros(20), np.zeros(20)
    for P, L in pairs:
        ok = L != 255
        p, l = P[ok], L[ok]
        for c in classes:
            a, b = p == c, l == c
            inter[c] += (a & b).sum()
            union[c] += (a | b).sum()
            cnt[c] += b.sum()
    return {NAMES[c]: dict(iou=round(float(inter[c] / union[c]), 4), px=int(cnt[c])) for c in classes if cnt[c] > 0}


def edge_scores(tags, views):
    """V11 boundary-on-edge (v11_eval.edge_align) of the thin groups on native-half raw maps"""
    import cv2
    from pipeline.lite.bakeoff.seg import GROUPS, VISTAS
    from pipeline.lite.v11_eval import edge_align
    G = {n: i for i, n in enumerate(GROUPS)}
    stats = json.loads(((Path.home() / "orca/dashsplat-work/v11/seg_stats.json")).read_text())
    lut = np.zeros(256, np.uint8)
    for k, v in stats["id2label"].items():
        lut[int(k)] = VISTAS.get(v, 0)
    res = {}
    for tag in tags:
        acc = {c: [] for c in ("pole", "sign", "light", "paint", "curb")}
        for cam, n, rgb_path in views:
            raw = cv2.imread(str(WORK / tag / "raw" / cam / f"{n:06d}.png"), 0)
            if raw is None:
                continue
            g = lut[raw]
            img = cv2.imread(str(rgb_path))
            gray = cv2.cvtColor(cv2.resize(img, (g.shape[1], g.shape[0]), interpolation=cv2.INTER_AREA),
                                cv2.COLOR_BGR2GRAY).astype(np.float32)
            for c in acc:
                e = edge_align(gray, g == G[c])
                if e:
                    acc[c].append(e)
        res[tag] = {c: dict(edge_over_ring=round(float(np.nansum([x["edge"] * x["n"] for x in l]) /
                                                     max(np.nansum([x["ring"] * x["n"] for x in l]), 1e-9)), 3),
                            on_strong_edge=round(float(np.sum([x["strong"] * x["n"] for x in l]) / max(sum(x["n"] for x in l), 1)), 3),
                            boundary_px=int(sum(x["n"] for x in l))) for c, l in acc.items() if l}
    return res


def bakeoff_boxes(tags):
    import cv2
    from pipeline.lite.bakeoff.score_seg import score
    from pipeline.lite.bakeoff.seg import GROUPS, VISTAS
    from pipeline.lite.v11_eval import to_grid_groups
    stats = json.loads(((Path.home() / "orca/dashsplat-work/v11/seg_stats.json")).read_text())
    lut = np.zeros(256, np.uint8)
    for k, v in stats["id2label"].items():
        lut[int(k)] = VISTAS.get(v, 0)
    d = WORK / "bakeoff_groups"
    d.mkdir(exist_ok=True)
    for tag in tags:
        for f in bakeoff():
            raw = cv2.imread(str(WORK / tag / "raw" / f["cam"] / f"{f['n']:06d}.png"), 0)
            cv2.imwrite(str(d / f"{tag}_{f['i']:02d}.png"), to_grid_groups(lut[raw]))
    return score(tags, d)


def verdict(res, tag, min_px=1000, tol_iou=0.005, tol_edge=0.02):
    """Reject when ANY class with >= min_px labelled held-out pixels loses > tol_iou IoU against the base model's
    held-out 3D map, when any bake-off box class loses a box, or when the boundary-on-edge share (on_strong_edge)
    of any thin class drops by > tol_edge on the held-out front frames (fatter masks win boxes but not edges)."""
    ref, new = res["iou"]["base_vs_base"], res["iou"][f"{tag}_vs_base"]
    worse = {c: round(new[c]["iou"] - ref[c]["iou"], 4) for c in ref if ref[c]["px"] >= min_px and c in new
             and new[c]["iou"] < ref[c]["iou"] - tol_iou}
    bx = res["bakeoff_boxes"]
    lost = {c: [bx["base"][c]["hit_rate"], bx[tag][c]["hit_rate"]] for c in ("vehicle", "pole", "sign", "light")
            if bx[tag][c]["hit_rate"] < bx["base"][c]["hit_rate"]}
    eb, en = res["edges_held_front"]["base"], res["edges_held_front"][tag]
    edges = {c: [eb[c]["on_strong_edge"], en[c]["on_strong_edge"]] for c in eb if c in en
             and en[c]["on_strong_edge"] < eb[c]["on_strong_edge"] - tol_edge}
    return dict(accept=not (worse or lost or edges), worse_classes_held=worse, bakeoff_classes_lost=lost,
                boundary_worse_held=edges, rule=dict(min_px=min_px, tol_iou=tol_iou, tol_edge=tol_edge))


def stage_eval(a):
    import cv2
    geo = Geo()
    tags = ["base", a.tag]
    held = held_views()
    maps = {t: Map(WORK / t / "maps/held/voxels.npz") for t in tags}
    train_map = Map(WORK / "base/maps/train/voxels.npz")
    atlas = Atlas()
    res = dict(held_views=len(held), held_window=HELD_T, train_window=TRAIN_T)
    # (A) held-out: every model vs the BASE model's held-out 3D map (fused from t = 42-60 views only; biased toward
    #     base, since that map is base's own labels made multi-view consistent); (B) each model vs its OWN map
    #     (multi-view self-consistency); overlap: share of labelled held-out pixels whose voxel is also in the
    #     training map (places seen in both windows)
    pairs = {f"{m}_vs_{ref}": [] for m in tags for ref in tags}
    overlap, total = 0, 0
    for t, cam, n in held:
        preds = {m: model_groups(m, cam, n) for m in tags}
        if any(p is None for p in preds.values()):
            continue
        for ref in tags:
            L, _, _ = pseudo_label(geo, maps[ref], cam, t, n, None, None, None, strict=False)
            for m in tags:   # Cityscapes classes: paint counts as road (a 25 cm voxel cannot judge paint)
                pairs[f"{m}_vs_{ref}"].append((np.where(preds[m] == PAINT, 0, preds[m]), L))
            if ref == "base":
                I, J, Xw, _ = geo.lift(cam, t, n)
                lab_tr, _, _ = train_map.lookup(Xw)
                sel = L[I, J] != 255
                overlap += int((sel & (lab_tr != 255)).sum())
                total += int(sel.sum())
    res["iou"] = {k: iou_table(v) for k, v in pairs.items()}
    res["held_pixels_in_train_voxels"] = round(overlap / max(total, 1), 3)
    # (C) the 86 hand boxes of research/10 (frames t = 20-38 s: inside the TRAINING window, their +-1 s excluded
    #     from training, but the same places were labelled through the training map)
    res["bakeoff_boxes"] = bakeoff_boxes(tags)
    # (D) boundary-on-edge (V11 measure): bake-off front frames and held-out front frames
    bk = [(f["cam"], f["n"], GT / f"{f['i']:02d}_raw.jpg") for f in bakeoff() if f["cam"] == "front"]
    hf = [(c, n, RS / "data/drive/frames" / c / f"{n:06d}.jpg") for t, c, n in held if c == "front"]
    res["edges_bakeoff_front"] = edge_scores(tags, bk)
    res["edges_held_front"] = edge_scores(tags, hf)
    res["verdict"] = verdict(res, a.tag)
    atomic_write_json(WORK / f"eval-{a.tag}.json", res, indent=1)
    print(json.dumps({k: v for k, v in res.items() if k != "iou"}, indent=1))
    for k in (f"base_vs_base", f"{a.tag}_vs_base", f"base_vs_{a.tag}", f"{a.tag}_vs_{a.tag}"):
        print(k, {c: v["iou"] for c, v in res["iou"][k].items()})


# ------------------------------------------------------------------------------------------------ sheets
PAL = np.array([(128, 64, 128), (244, 35, 232), (70, 70, 70), (102, 102, 156), (190, 153, 153), (255, 220, 0),
                (255, 0, 0), (255, 140, 0), (107, 142, 35), (152, 251, 152), (70, 130, 180), (220, 20, 60),
                (255, 0, 0), (0, 0, 142), (0, 0, 70), (0, 60, 100), (0, 80, 100), (0, 0, 230), (119, 11, 32),
                (255, 255, 255), (40, 40, 40)], np.uint8)


def colour(g, rgb=None, alpha=0.65):
    out = PAL[np.minimum(g, 20)].astype(np.float32)
    if rgb is not None:
        out = alpha * out + (1 - alpha) * rgb.astype(np.float32)
    out[g == 255] = 0 if rgb is None else rgb[g == 255] * 0.35
    return out.astype(np.uint8)


def put_text(img, s):
    import cv2
    cv2.putText(img, s, (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 3, cv2.LINE_AA)
    cv2.putText(img, s, (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
    return img


def stage_sheets(a):
    import cv2
    from pipeline.lite.common import save_small_png
    rep = Path(__file__).resolve().parent / "report"
    tw, th = 362, 234

    def small(x, interp=cv2.INTER_NEAREST):
        return cv2.resize(x, (tw, th), interpolation=interp)

    # (1) pseudo-labels vs the model's own masks on training frames
    meta = json.loads((WORK / "labels/labels.json").read_text())
    views = [tuple(v) for v in meta["views"]]
    pick = []
    for c in CAMS:
        cv = [v for v in views if v[1] == c]
        if cv:
            pick.append(cv[len(cv) // 2])
    rows = []
    for t, cam, n in pick:
        rgb = cv2.resize(load_rgb(cam, n), GRID, interpolation=cv2.INTER_AREA)
        mg = model_groups("base", cam, n)
        L = cv2.imread(str(WORK / "labels" / cam / f"{n:06d}.png"), 0)
        ag = np.zeros((*L.shape, 3), np.uint8)
        has = L != 255
        ag[has & (mg == L)] = (0, 200, 0)
        ag[has & (mg != L)] = (255, 0, 255)
        ag = (0.6 * ag + 0.4 * rgb * (~has[..., None] * 0.5 + has[..., None])).astype(np.uint8)
        tiles = [put_text(small(rgb, cv2.INTER_AREA), f"{cam} t={t:.1f}"), put_text(small(colour(mg, rgb)), "model (base)"),
                 put_text(small(colour(L, rgb)), "3D pseudo-label"), put_text(small(ag), "green agree / magenta differ")]
        rows.append(np.concatenate(tiles, 1))
    sheet = np.concatenate(rows, 0)
    print(save_small_png(sheet[..., ::-1].copy(), rep / "v12-labels.png"))
    # (2) held-out frames: base vs fine-tuned vs base held-out 3D map
    geo, atlas = Geo(), Atlas()
    mp = Map(WORK / "base/maps/held/voxels.npz")
    held = held_views()
    pick = [v for v in held if v[1] == "front"]
    pick = [pick[len(pick) // 4], pick[3 * len(pick) // 4]] + [next(v for v in held if v[1] == c) for c in ("left_pillar", "right_repeater")]
    rows = []
    for t, cam, n in pick:
        rgb = cv2.resize(load_rgb(cam, n), GRID, interpolation=cv2.INTER_AREA)
        b, f = model_groups("base", cam, n), model_groups(a.tag, cam, n)
        L, _, _ = pseudo_label(geo, mp, cam, t, n, None, atlas, None, strict=False)
        diff = rgb.copy() // 3
        has = L != 255
        diff[has & (b != L) & (f == L)] = (0, 220, 0)     # fixed by fine-tuning
        diff[has & (b == L) & (f != L)] = (255, 0, 0)     # broken by fine-tuning
        diff[(b != f) & ~has] = (255, 255, 0)             # changed where no 3D label
        tiles = [put_text(small(rgb, cv2.INTER_AREA), f"held-out {cam} t={t:.1f}"), put_text(small(colour(b, rgb)), "base"),
                 put_text(small(colour(f, rgb)), "LoRA"), put_text(small(colour(L, rgb)), "base held-out 3D map"),
                 put_text(small(diff), "green fixed / red broken / yellow other")]
        rows.append(np.concatenate(tiles, 1))
    print(save_small_png(np.concatenate(rows, 0)[..., ::-1].copy(), rep / "v12-heldout.png"))
    # (3) bake-off frames: thin classes, base vs LoRA with boxes
    from pipeline.lite.bakeoff.boxlabels import LABELS
    from pipeline.lite.bakeoff.score_seg import PAL as BPAL
    rows = []
    for i in (2, 6, 12, 16):
        raw = cv2.resize(cv2.imread(str(GT / f"{i:02d}_raw.jpg")), GRID, interpolation=cv2.INTER_AREA)
        for c, boxes in LABELS[i].items():
            for x0, y0, x1, y1 in boxes:
                cv2.rectangle(raw, (x0, y0), (x1, y1), (0, 255, 255), 1)
        tiles = [put_text(small(raw, cv2.INTER_AREA), f"bake-off #{i}")]
        for tag in ("base", a.tag):
            g = cv2.imread(str(WORK / "bakeoff_groups" / f"{tag}_{i:02d}.png"), 0)
            col = BPAL[np.minimum(g, len(BPAL) - 1)][..., ::-1]
            tiles.append(put_text(small((0.6 * col + 0.4 * raw).astype(np.uint8)), "base" if tag == "base" else "LoRA"))
        rows.append(np.concatenate(tiles, 1))
    print(save_small_png(np.concatenate(rows, 0), rep / "v12-bakeoff.png"))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--stage", required=True, choices=["infer", "fuse", "labels", "train", "score", "sheets"])
    ap.add_argument("--tag", default="base", help="output folder under the work dir (one per model)")
    ap.add_argument("--lora", type=Path, default=None, help="LoRA adapter folder for infer")
    ap.add_argument("--views", default="window", choices=["window", "held", "bakeoff"])
    ap.add_argument("--t0", type=float, default=0.0)
    ap.add_argument("--t1", type=float, default=60.0)
    ap.add_argument("--front-every", type=int, default=2)
    ap.add_argument("--side-every", type=int, default=2)
    ap.add_argument("--name", default="train", help="fuse: map name; train: adapter name")
    ap.add_argument("--rank", type=int, default=8)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--epochs", type=int, default=2)
    a = ap.parse_args(argv)
    {"infer": stage_infer, "fuse": stage_fuse, "labels": stage_labels, "train": stage_train, "score": stage_eval,
     "sheets": stage_sheets}[a.stage](a)


if __name__ == "__main__":
    main()
