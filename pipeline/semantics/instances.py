"""Per-instance 3D reconstruction of the street furniture and trees the cameras actually saw (N9).

    OMP_NUM_THREADS=2 nice -n 10 python -m pipeline.semantics.instances --root $RS --scene <scene> \
        [--video <dir with clip_XX/<cam>.mp4>] [--kinds tree,pole,...] [--only 3,17] [--truth]

Reads   maps/semantics/voxels.npz (N2) and static.json (N3) as instance seeds, calib/rig.json, poses/ego.npz,
        data/drive/cams/<cam>.json, depth/keyframes.json, masks/semantic (N1), depth/<cam>/<n>.npy,
        data/drive/frames/<cam>/<n>.jpg; with --video every native frame of every camera (decoded on demand).
Writes  <scene>/semantics/instances.json + instances.bin (N9, see INSTANCES.md), maps/semantics/instances.json
        (per-instance diagnostics), cache/instances/ (small crops + their SegFormer labels; reused on reruns).

Per instance: seed volume -> all views of the whole drive whose frustum holds it within 40 m, capped by angular
diversity -> per-view instance masks (class pixels, depth-gated at keyframes, movable classes and voxel-map
occluders = unknown) -> two-level visual hull (coarse cells 4x fine; a cell survives where >= 85 % of the views
that see it put it inside the mask) with a per-view 2D silhouette registration that absorbs pose / rig error ->
surface cells, normals, photo colour (median of the 3 best views that see the cell unoccluded) -> unseen sides
completed by rotational symmetry about the post / trunk axis (flagged predicted) -> points + fitted mesh.
No per-point Python loops; one SegFormer pass per non-keyframe crop.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from pipeline.common import rig as crig  # noqa: E402
from pipeline.semantics.common import (GROUND, atomic_write_bytes, atomic_write_json, load_voxels,  # noqa: E402
                                       voxel_centres)

POLE, LIGHT, SIGN, VEG = 5, 6, 7, 8
MOVABLE = np.arange(11, 19)
KIND_CLASSES = {"pole": (POLE,), "street_light": (POLE, LIGHT), "traffic_light": (POLE, LIGHT, SIGN),
                "sign": (SIGN, POLE), "tree": (VEG,)}
FURNITURE = ("pole", "street_light", "traffic_light", "sign")
FINE = {"tree": 0.05, "traffic_light": 0.04}   # fine cell (m); others 0.03
COARSE = 4                                     # coarse cell = 4 fine cells
GRID_MAX = 512                                 # crop grid: longest side (px)
FLAG_OBSERVED, FLAG_PREDICTED, FLAG_FALLBACK = 1, 2, 4
REC = np.dtype([("x", "<f4"), ("y", "<f4"), ("z", "<f4"), ("r", "u1"), ("g", "u1"), ("b", "u1"), ("flags", "u1"),
                ("nx", "i1"), ("ny", "i1"), ("nz", "i1"), ("radius", "u1")])   # 20 bytes; radius in mm / 2


def fine_cell(kind):
    return FINE.get(kind, 0.03)


# ------------------------------------------------------------------------------------------------ seeds
class Seed:
    def __init__(self, id, kind, lo, hi, base, source, source_id, extra=None):
        self.id, self.kind = id, kind
        self.lo, self.hi = np.asarray(lo, float), np.asarray(hi, float)
        self.base = np.asarray(base, float)          # (x, y, z) on the ground
        self.source, self.source_id = source, source_id
        self.extra = extra or {}

    @property
    def centre(self):
        return 0.5 * (self.lo + self.hi)

    def corners(self, n=3):
        g = [np.linspace(self.lo[a], self.hi[a], n) for a in range(3)]
        return np.stack(np.meshgrid(*g, indexing="ij"), -1).reshape(-1, 3)


def furniture_seeds(static, margin=0.5, max_half=2.0):
    """One seed per N3 object: post (+ arm and lamp heads for a traffic light) with a margin."""
    out = []
    for o in static:
        if o["kind"] not in FURNITURE:
            continue
        x, y, z = o["x"], o["y"], o.get("z", 0.0)
        h = float(o["height"])
        w, d = (min(max_half, max(0.3, s / 2)) for s in (o["size"] + [0, 0])[:2])
        c, s = np.cos(o["yaw"]), np.sin(o["yaw"])
        ext = np.array([[a * c * w - b * s * d, a * s * w + b * c * d] for a in (-1, 1) for b in (-1, 1)])
        pts = [np.array([x, y]) + ext]
        for p in (o.get("lamps") or []) + ([o["head"]] if o.get("head") else []):
            pts.append(np.array([[p[0], p[1]]]) + [[-0.4, -0.4], [0.4, 0.4]])
            h = max(h, p[2] - z + 0.6)
        if o["kind"] == "street_light":
            L = max(1.0, float(o["size"][1]) if len(o["size"]) > 1 else 3.0)
            pts.append(np.array([[x + c * L, y + s * L]]))
        P = np.concatenate(pts)
        lo = np.r_[P.min(0) - margin, z - 0.25]
        hi = np.r_[P.max(0) + margin, z + h + 0.75]
        out.append(Seed(len(out), o["kind"], lo, hi, (x, y, z), "static", o["id"]))
    return out


def tree_seeds(v, path_xy, start_id=0, max_dist=30.0, cell=0.5, min_top=3.0, min_sep=3.0, max_radius=5.0,
               min_vox=40, margin=0.5, limit=None):
    """Vegetation voxels (class 8) -> tree instances: a top-height map at `cell` m, its local maxima (one per crown,
    at least `min_sep` apart and `min_top` above the ground) as markers, a watershed on the smoothed heights splits
    touching crowns, each segment capped at `max_radius` from its peak. Nearest to the drive first."""
    from scipy import ndimage
    from scipy.spatial import cKDTree
    from skimage.feature import peak_local_max
    from skimage.segmentation import watershed
    C = voxel_centres(v)
    veg = v["label"] == VEG
    if veg.sum() < min_vox:
        return []
    gm = np.isin(v["label"], GROUND)
    gz_tree = cKDTree(C[gm, :2]) if gm.sum() > 10 else None
    gz_val = C[gm, 2] + v["voxel_size"] / 2 if gm.any() else None
    P = C[veg]
    if path_xy is not None and len(path_xy):
        dpath = cKDTree(path_xy).query(P[:, :2])[0]
        P = P[dpath <= max_dist + max_radius]
    if len(P) < min_vox:
        return []
    if gz_tree is not None:
        gz = gz_val[gz_tree.query(P[:, :2], k=min(8, len(gz_val)))[1]]
        gz = np.median(gz.reshape(len(P), -1), 1)
    else:
        gz = np.zeros(len(P))
    hz = P[:, 2] - gz
    keep = hz > 0.5
    P, gz, hz = P[keep], gz[keep], hz[keep]
    o = P[:, :2].min(0) - cell
    ij = np.floor((P[:, :2] - o) / cell).astype(int)
    shape = tuple(ij.max(0) + 2)
    H = np.zeros(shape)
    np.maximum.at(H, (ij[:, 0], ij[:, 1]), hz)
    N = np.zeros(shape)
    np.add.at(N, (ij[:, 0], ij[:, 1]), 1)
    foot = ndimage.binary_closing(H > 1.5, iterations=1)
    Hs = ndimage.gaussian_filter(H, 1.0)
    peaks = peak_local_max(Hs, min_distance=max(1, int(round(min_sep / cell))), threshold_abs=min_top,
                           labels=foot.astype(int), exclude_border=False)
    if not len(peaks):
        return []
    markers = np.zeros(shape, int)
    markers[peaks[:, 0], peaks[:, 1]] = np.arange(1, len(peaks) + 1)
    seg = watershed(-Hs, markers, mask=foot)
    lab = seg[ij[:, 0], ij[:, 1]]
    out = []
    for k, (pi, pj) in enumerate(peaks, 1):
        m = lab == k
        if m.sum() < min_vox:
            continue
        pxy = o + (np.array([pi, pj]) + 0.5) * cell
        q = P[m]
        q = q[np.hypot(q[:, 0] - pxy[0], q[:, 1] - pxy[1]) <= max_radius]
        if len(q) < min_vox:
            continue
        d = cKDTree(path_xy).query(pxy)[0] if path_xy is not None and len(path_xy) else 0.0
        if d > max_dist:
            continue
        z0 = float(np.median(gz[m]))
        lo = np.r_[q[:, :2].min(0) - margin, z0 - 0.25]
        hi = np.r_[q[:, :2].max(0) + margin, q[:, 2].max() + v["voxel_size"] / 2 + margin]
        out.append((d, lo, hi, (pxy[0], pxy[1], z0), len(q)))
    out.sort(key=lambda r: r[0])
    if limit:
        out = out[:limit]
    return [Seed(start_id + i, "tree", lo, hi, base, "vegetation", i, dict(n_voxels=n, path_dist=round(d, 2)))
            for i, (d, lo, hi, base, n) in enumerate(out)]


# ------------------------------------------------------------------------------------------------ views
class Drive:
    """Rig, trajectory, frame tables and the keyframes that have N1 masks + depth."""

    def __init__(self, root, video=None, cams=None):
        self.root = Path(root)
        self.rig = crig.load_rig(self.root / "calib/rig.json")
        self.traj = crig.Trajectory(self.root / "poses/ego.npz", timeline=self.root / "data/drive/timeline.npz")
        self.cams = [c for c in (cams or self.rig) if c in self.rig]
        self.video = Path(video) if video else None
        kf = json.loads((self.root / "depth/keyframes.json").read_text())["frames"]
        self.tab, self.key = {}, {}
        for c in self.cams:
            rows = json.loads((self.root / "data/drive/cams" / f"{c}.json").read_text())
            n = np.array([r["n"] for r in rows])
            t = np.array([r["t"] for r in rows], float)
            clip = np.array([r.get("clip", "") for r in rows])
            idx = np.array([r.get("idx", r["n"]) for r in rows])
            self.tab[c] = dict(n=n, t=t, clip=clip, idx=idx)
            keys = set()
            for e in kf.get(c, []):
                nn = int(e["n"])
                if (self.root / "masks/semantic" / c / f"{nn:06d}.png").exists() and \
                        (self.root / "data/drive/frames" / c / f"{nn:06d}.jpg").exists():
                    keys.add(nn)
            self.key[c] = keys
        self.has_video = {}
        if self.video:
            for c in self.cams:
                for clip in set(self.tab[c]["clip"].tolist()):
                    self.has_video[(c, clip)] = (self.video / clip / f"{c}.mp4").exists()

    def usable(self, cam):
        """Boolean per frame-table row: can this frame be used (keyframe with masks, or decodable video)?"""
        T = self.tab[cam]
        ok = np.isin(T["n"], list(self.key[cam])) if self.key[cam] else np.zeros(len(T["n"]), bool)
        if self.video:
            ok |= np.array([self.has_video.get((cam, c), False) for c in T["clip"]])
        return ok


def project(cam, T_wc, X):
    """World points -> native uv, camera z, valid."""
    R, p = T_wc[:3, :3], T_wc[:3, 3]
    Xc = (X - p) @ R
    with np.errstate(invalid="ignore", divide="ignore", over="ignore"):
        uv, ok = cam.project(Xc)
    return uv, Xc[:, 2], ok & (Xc[:, 2] > 0.3)


def candidates(drive, seed, max_dist=40.0, frame_step=2, min_px=24):
    """Every usable frame (every `frame_step`-th native frame, all keyframes) of every camera whose image holds the
    seed's centre within max_dist m and shows it at least min_px tall. Returns list of dicts."""
    out = []
    c0 = seed.centre
    probe = seed.corners(3)
    for cam in drive.cams:
        C = drive.rig[cam]
        T = drive.tab[cam]
        use = drive.usable(cam)
        isk = np.isin(T["n"], list(drive.key[cam]))
        sel = use & ((np.arange(len(use)) % frame_step == 0) | isk)
        if not sel.any():
            continue
        ii = np.nonzero(sel)[0]
        Tw = drive.traj.T_world_ego(T["t"][ii] + C.time_offset_s) @ C.T_ego_cam
        pc = Tw[:, :3, 3]
        dist = np.linalg.norm(pc - c0, axis=1)
        near = dist <= max_dist
        ii, Tw, pc, dist = ii[near], Tw[near], pc[near], dist[near]
        if not len(ii):
            continue
        Xc = np.einsum("nji,nj->ni", Tw[:, :3, :3], c0 - pc)
        with np.errstate(invalid="ignore", divide="ignore"):
            uv, ok = C.project(Xc)
        ok &= Xc[:, 2] > 0.3
        for k in np.nonzero(ok)[0]:
            uvp, zz, okp = project(C, Tw[k], probe)
            if okp.sum() < 3:
                continue
            hpx = np.ptp(uvp[okp, 1])
            if hpx < min_px:
                continue
            r = ii[k]
            out.append(dict(cam=cam, row=int(r), n=int(T["n"][r]), t=float(T["t"][r]), key=bool(isk[r]),
                            dist=float(dist[k]), dir=(pc[k] - c0) / max(dist[k], 1e-6), px=float(hpx)))
    return out


def select_views(cands, max_views=60, min_sep_deg=1.0):
    """Greedy max-min spacing of viewing directions (instance -> camera), seeded by the nearest keyframe, with a
    mild preference for keyframes (masks + depth) and near views."""
    if not cands:
        return []
    D = np.array([c["dir"] for c in cands])
    dist = np.array([c["dist"] for c in cands])
    key = np.array([c["key"] for c in cands])
    q = (0.75 + 0.25 * key) * (1.0 - 0.4 * np.clip(dist / 40.0, 0, 1))
    first = int(np.argmin(np.where(key, dist, dist + 1e3)))
    chosen = [first]
    mind = np.arccos(np.clip(D @ D[first], -1, 1))
    mind[first] = -1
    while len(chosen) < min(max_views, len(cands)):
        s = mind * q
        k = int(np.argmax(s))
        if mind[k] < np.radians(min_sep_deg):
            break
        chosen.append(k)
        mind = np.minimum(mind, np.arccos(np.clip(D @ D[k], -1, 1)))
        mind[chosen] = -1
    return [cands[i] for i in chosen]


class View:
    """One frame's crop around the projected instance volume, resampled to a crop grid of <= GRID_MAX px:
    labels, optional z-depth (keyframes), RGB, voxel-map occluder depth, camera-mask validity, 2D shift."""

    def __init__(self, drive, c, seed):
        self.cam, self.n, self.t, self.key = c["cam"], c["n"], c["t"], c["key"]
        self.dist = c["dist"]
        C = self.C = drive.rig[self.cam]
        T0 = crig.T_world_cam(C, self.t, None, drive.traj)
        uv, _, ok = project(C, T0, seed.centre[None])
        row = float(uv[0, 1]) if ok[0] else C.height / 2
        self.T = crig.T_world_cam(C, self.t, row, drive.traj)       # rolling shutter: pose at the instance's row
        cpos = self.T[:3, 3]
        if np.all((cpos > seed.lo - 0.5) & (cpos < seed.hi + 0.5)):
            raise ValueError("camera inside the instance volume")
        probe = seed.corners(5)
        uvp, zp, okp = project(C, self.T, probe)
        if (zp > 0.3).mean() < 0.9 or okp.mean() < 0.4:
            raise ValueError("volume not in front of / inside the image")
        u0, v0 = np.floor(uvp[okp].min(0)) - 8
        u1, v1 = np.ceil(uvp[okp].max(0)) + 8
        # context for the segmenter: crop at least half as wide as tall (and vice versa)
        w, h = u1 - u0, v1 - v0
        if w < 0.5 * h:
            u0, u1 = u0 - (0.5 * h - w) / 2, u1 + (0.5 * h - w) / 2
        if h < 0.5 * w:
            v0, v1 = v0 - (0.5 * w - h) / 2, v1 + (0.5 * w - h) / 2
        self.u0, self.v0 = max(0, int(u0)), max(0, int(v0))
        self.u1, self.v1 = min(C.width, int(u1)), min(C.height, int(v1))
        cw, ch = self.u1 - self.u0, self.v1 - self.v0
        self.s = min(1.0, GRID_MAX / max(cw, ch, 1))
        self.W, self.H = max(1, int(round(cw * self.s))), max(1, int(round(ch * self.s)))
        self.shift = np.zeros(2)
        self.lab = self.dep = self.rgb = None
        self.occ = None
        # camera mask on the crop grid
        gx = self.u0 + (np.arange(self.W) + 0.5) / self.s
        gy = self.v0 + (np.arange(self.H) + 0.5) / self.s
        GX, GY = np.meshgrid(gx, gy)
        self.valid = C.mask_at(np.stack([GX, GY], -1))
        self._gx, self._gy = gx, gy
        self.f_px = float(C.params[0]) * self.s                     # px per (m / m) at the crop grid, near axis

    @property
    def rect(self):
        return (self.u0, self.v0, self.u1, self.v1)

    def to_grid(self, X):
        """World points -> crop grid px (float, shift applied), camera z, valid."""
        uv, z, ok = project(self.C, self.T, X)
        g = (uv - [self.u0, self.v0]) * self.s + self.shift
        ok &= np.all(np.isfinite(g), 1)
        return np.where(ok[:, None], g, -1.0), z, ok

    def sample(self, arr, scale_x, scale_y, nearest=True):
        """Resample a full-frame array given on its own grid (native px * scale) onto the crop grid."""
        import cv2
        mx = (self._gx * scale_x - 0.5).astype(np.float32)
        my = (self._gy * scale_y - 0.5).astype(np.float32)
        MX, MY = np.meshgrid(mx, my)
        return cv2.remap(arr, MX, MY, cv2.INTER_NEAREST if nearest else cv2.INTER_LINEAR,
                         borderMode=cv2.BORDER_CONSTANT, borderValue=255 if arr.dtype == np.uint8 and nearest else 0)

    def load_key(self, root):
        import cv2
        C = self.C
        lab = cv2.imread(str(root / "masks/semantic" / self.cam / f"{self.n:06d}.png"), cv2.IMREAD_UNCHANGED)
        H, W = lab.shape
        self.lab = self.sample(lab, W / C.width, H / C.height)
        pd = root / "depth" / self.cam / f"{self.n:06d}.npy"
        if pd.exists():
            d = np.load(pd).astype(np.float32)
            self.dep = self.sample(d, d.shape[1] / C.width, d.shape[0] / C.height)
        img = cv2.imread(str(root / "data/drive/frames" / self.cam / f"{self.n:06d}.jpg"))
        self.rgb = self.sample(img[..., ::-1].copy(), img.shape[1] / C.width, img.shape[0] / C.height, nearest=False)


# ------------------------------------------------------------------------------------------------ video crops
class CropCache:
    """Small crops of native frames (decoded from the MP4s, sequentially, once per camera and clip) and their
    SegFormer labels, cached under cache/instances/ so reruns skip decoding and segmentation."""

    def __init__(self, root, drive, log=print):
        self.dir = Path(root) / "cache/instances"
        self.drive, self.log = drive, log
        self.stats = dict(decoded_frames=0, crops=0, decode_s=0.0, seg_crops=0, seg_s=0.0)
        self.seg = None

    def path(self, v, ext):
        return self.dir / v.cam / f"{v.n:06d}_{v.u0}_{v.v0}_{v.u1}_{v.v1}_{v.W}.{ext}"

    def fill(self, views):
        """Decode every crop the views need that is not cached yet."""
        import av
        import cv2
        need = {}
        for v in views:
            if not self.path(v, "jpg").exists():
                T = self.drive.tab[v.cam]
                r = int(np.searchsorted(T["n"], v.n))
                need.setdefault((v.cam, T["clip"][r]), {}).setdefault(int(T["idx"][r]), []).append(v)
        for (cam, clip), idxs in sorted(need.items()):
            t0 = time.time()
            last = max(idxs)
            with av.open(str(self.drive.video / clip / f"{cam}.mp4")) as con:
                st = con.streams.video[0]
                st.thread_type, st.thread_count = "AUTO", 2
                for i, fr in enumerate(con.decode(st)):
                    self.stats["decoded_frames"] += 1
                    if i in idxs:
                        img = fr.to_ndarray(format="bgr24")
                        for v in idxs[i]:
                            crop = img[v.v0:v.v1, v.u0:v.u1]
                            crop = cv2.resize(crop, (v.W, v.H), interpolation=cv2.INTER_AREA)
                            p = self.path(v, "jpg")
                            p.parent.mkdir(parents=True, exist_ok=True)
                            cv2.imwrite(str(p), crop, [cv2.IMWRITE_JPEG_QUALITY, 92])
                            self.stats["crops"] += 1
                    if i >= last:
                        break
            self.stats["decode_s"] += time.time() - t0
            self.log(f"    decoded {cam}/{clip} up to frame {last}: {sum(len(x) for x in idxs.values())} crops, "
                     f"{time.time() - t0:.1f} s")

    def segment(self, views):
        import cv2
        todo = [v for v in views if not self.path(v, "png").exists()]
        if not todo:
            return
        if self.seg is None:
            import os
            os.environ.setdefault("HF_HUB_OFFLINE", "1")   # pinned revision, already in the local cache
            import torch
            from transformers import SegformerForSemanticSegmentation
            from pipeline.lite.perceive import SEG_REPO, SEG_REV
            self.torch = torch
            self.dev = torch.device("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
            self.seg = SegformerForSemanticSegmentation.from_pretrained(SEG_REPO, revision=SEG_REV).to(self.dev).eval()
        from pipeline.lite.perceive import MEAN, STD
        torch = self.torch
        t0 = time.time()
        for v in todo:
            rgb = cv2.imread(str(self.path(v, "jpg")))[..., ::-1]
            # the segmenter sees the crop at >= 384 px on its long side (thin far poles need the pixels)
            k = max(1.0, 384 / max(v.W, v.H))
            w, h = int(round(v.W * k / 4) * 4) or 4, int(round(v.H * k / 4) * 4) or 4
            x = cv2.resize(rgb, (w, h), interpolation=cv2.INTER_LINEAR).astype(np.float32) / 255.0
            x = torch.from_numpy(((x - MEAN) / STD).transpose(2, 0, 1)[None].copy()).to(self.dev)
            with torch.inference_mode():
                lg = self.seg(pixel_values=x).logits
                lg = torch.nn.functional.interpolate(lg, size=(v.H, v.W), mode="bilinear", align_corners=False)
                lab = lg.argmax(1)[0].byte().cpu().numpy()
            cv2.imwrite(str(self.path(v, "png")), lab)
        self.stats["seg_crops"] += len(todo)
        self.stats["seg_s"] += time.time() - t0

    def load(self, v):
        import cv2
        v.rgb = cv2.imread(str(self.path(v, "jpg")))[..., ::-1].copy()
        v.lab = cv2.imread(str(self.path(v, "png")), cv2.IMREAD_UNCHANGED)
        v.lab = np.where(v.valid, v.lab, 255).astype(np.uint8)


# ------------------------------------------------------------------------------------------------ occluders
class Occluders:
    """Static voxel map (N2, no ground) as an occluder z-buffer for frames without depth."""

    def __init__(self, v):
        from scipy.spatial import cKDTree
        C = voxel_centres(v)
        m = ~np.isin(v["label"], GROUND)
        self.P = C[m]
        self.vs = float(v["voxel_size"])
        self.tree = cKDTree(self.P) if len(self.P) else None

    def render(self, view, seed, pad=1.0):
        import cv2
        out = np.full((view.H, view.W), np.inf, np.float32)
        if self.tree is None:
            return out
        cpos = view.T[:3, 3]
        dmax = np.linalg.norm(seed.centre - cpos) + np.linalg.norm(seed.hi - seed.lo) / 2
        idx = self.tree.query_ball_point(cpos, dmax)
        if not idx:
            return out
        P = self.P[idx]
        inside = np.all((P > seed.lo - pad) & (P < seed.hi + pad), 1)
        P = P[~inside]
        g, z, ok = view.to_grid(P)
        x, y = np.floor(g[:, 0]).astype(int), np.floor(g[:, 1]).astype(int)
        ok &= (x >= 0) & (y >= 0) & (x < view.W) & (y < view.H)
        if not ok.any():
            return out
        x, y, z = x[ok], y[ok], z[ok].astype(np.float32)
        r = np.clip(0.5 * self.vs * view.f_px / np.maximum(z, 0.5), 0, 24)
        for lo, hi in ((0, 1.5), (1.5, 3), (3, 6), (6, 12), (12, 25)):
            m = (r >= lo) & (r < hi)
            if not m.any():
                continue
            img = np.full((view.H, view.W), np.inf, np.float32)
            np.minimum.at(img, (y[m], x[m]), z[m])
            k = int(np.ceil(hi))
            img = cv2.erode(img, np.ones((2 * k + 1, 2 * k + 1), np.uint8)) if k > 1 else img
            out = np.minimum(out, img)
        return out


# ------------------------------------------------------------------------------------------------ carving
class Masks:
    """Per-view boolean maps for one instance and level."""

    def __init__(self, view, classes, r_px):
        import cv2
        lab = view.lab
        self.inraw = np.isin(lab, classes)
        k = int(round(r_px))
        self.ind = cv2.dilate(self.inraw.astype(np.uint8), np.ones((2 * k + 1, 2 * k + 1), np.uint8)).astype(bool) \
            if k >= 1 else self.inraw
        self.unk = np.isin(lab, MOVABLE) | (lab == 255) | ~view.valid
        self.view = view


TOUCH_MAX_M2 = 8.0  # trees: a hull still cut by its (once enlarged) volume over more than this is hedge / woods
DEPTH_GATE = True   # instance pixels gated by keyframe depth (off for monocular depth: thin posts and trunks take
                    # the depth of what is behind them, which would carve them away)
RATIO = 0.85        # fine cells: share of the views that see a cell that must put it inside the mask
DEPTH_SIGMA = 0.1   # relative 1-sigma error of keyframe depth (lite monocular depth; fixtures: 0.01)


def states(view, M, X, tol_far=(2.0, 0.25), tol_occ=(1.0, 0.15), cell=0.03):
    """+1 inside the instance mask, -1 seen and outside, 0 unknown (not in view, occluded, movable, unlabelled).
    With depth (keyframes): an instance pixel whose surface lies far behind the cell is another object (-1), one
    whose surface lies clearly behind the cell means the ray crossed the cell in free space (-1, depth
    refinement, tolerance 3 sigma), a non-instance pixel whose surface lies in front is an occluder (0)."""
    g, z, ok = view.to_grid(X)
    x, y = np.floor(g[:, 0]).astype(int), np.floor(g[:, 1]).astype(int)
    ok &= (x >= 0) & (y >= 0) & (x < view.W) & (y < view.H)
    st = np.zeros(len(X), np.int8)
    if not ok.any():
        return st, g, z, ok
    xi, yi, zi = x[ok], y[ok], z[ok]
    inn = M.ind[yi, xi]
    unk = M.unk[yi, xi]
    if view.dep is not None and DEPTH_GATE:
        d = view.dep[yi, xi]
        far = M.inraw[yi, xi] & (d > 0) & (d > zi + np.maximum(tol_far[0], tol_far[1] * zi))
        occl = ~M.inraw[yi, xi] & (d > 0) & (d < zi - np.maximum(tol_occ[0], tol_occ[1] * zi))
        free = M.inraw[yi, xi] & (d > 0) & (zi < d - np.maximum(3 * cell, 3 * DEPTH_SIGMA * d))
        inn &= ~far & ~free
        unk |= occl
    if view.occ is not None:
        unk |= view.occ[yi, xi] < zi - np.maximum(0.5, 0.05 * zi)
    s = np.where(inn, 1, np.where(unk, 0, -1)).astype(np.int8)
    st[ok] = s
    return st, g, z, ok


def carve(views, masks, X, ratio, cell=0.03):
    nin = np.zeros(len(X), np.int32)
    nout = np.zeros(len(X), np.int32)
    for v, M in zip(views, masks):
        s = states(v, M, X, cell=cell)[0]
        nin += s > 0
        nout += s < 0
    keep = (nin >= 2) & (nin >= ratio * (nin + nout))
    return keep, nin, nout


def silhouette(view, X, r_px):
    import cv2
    g, z, ok = view.to_grid(X)
    x, y = np.floor(g[:, 0]).astype(int), np.floor(g[:, 1]).astype(int)
    ok &= (x >= 0) & (y >= 0) & (x < view.W) & (y < view.H)
    S = np.zeros((view.H, view.W), np.uint8)
    S[y[ok], x[ok]] = 1
    k = int(np.floor(r_px + 0.25))
    if k >= 1:
        S = cv2.dilate(S, np.ones((2 * k + 1, 2 * k + 1), np.uint8))
    return S.astype(bool)


def register(view, M, X, r_px, R):
    """2D shift of the view's mask that best matches the hull silhouette (pose / rig error of this frame relative
    to the others). Score = overlap with instance pixels - 0.5 overlap with seen-background, mild shift penalty."""
    import cv2
    old = view.shift.copy()
    view.shift = np.zeros(2)
    S = silhouette(view, X, r_px).astype(np.float32)
    view.shift = old
    if S.sum() < 4:
        return old
    R = int(max(2, min(R, 96)))
    IN = M.inraw.astype(np.float32)
    OUT = (~M.inraw & ~M.unk).astype(np.float32)
    pad = lambda a: cv2.copyMakeBorder(a, R, R, R, R, cv2.BORDER_CONSTANT, value=0)  # noqa: E731
    a = cv2.matchTemplate(pad(IN), S, cv2.TM_CCORR)
    b = cv2.matchTemplate(pad(OUT), S, cv2.TM_CCORR)
    sc = a - 0.5 * b
    if sc.max() <= 0:
        return old
    yy, xx = np.mgrid[-R:R + 1, -R:R + 1]
    sc = sc - 0.4 * sc.max() * (xx ** 2 + yy ** 2) / R ** 2
    j, i = np.unravel_index(int(np.argmax(sc)), sc.shape)
    if max(abs(i - R), abs(j - R)) >= R:     # on the edge of the search window: not a reliable match
        return old
    return np.array([i - R, j - R], float)


class Grid:
    def __init__(self, lo, hi, cell):
        self.lo, self.cell = np.asarray(lo, float), float(cell)
        self.n = np.maximum(1, np.ceil((np.asarray(hi) - lo) / cell).astype(int))
        self.n = ((self.n + COARSE - 1) // COARSE) * COARSE
        self.nc = self.n // COARSE

    def centres(self, ijk, coarse=False):
        c = self.cell * (COARSE if coarse else 1)
        return self.lo + (ijk + 0.5) * c


def reconstruct(seed, views, log=print, ratio=None, core_s=1.0, reg_m=1.0):
    """Visual hull of one instance. Returns dict with occ (dense fine bool grid), grid, diagnostics."""
    from scipy import ndimage
    ratio = RATIO if ratio is None else ratio
    classes = KIND_CLASSES[seed.kind]
    cell = fine_cell(seed.kind)
    G = Grid(seed.lo, seed.hi, cell)
    cc = cell * COARSE
    rc = lambda v: 0.87 * cc * v.f_px / max(v.dist, 1.0)  # noqa: E731  (coarse cell half-diagonal in px)
    rf = lambda v: 0.5 * cell * v.f_px / max(v.dist, 1.0)  # noqa: E731  (fine half-cell in px)
    Mc = [Masks(v, classes, rc(v)) for v in views]
    ijk_c = np.stack(np.meshgrid(*[np.arange(k) for k in G.nc], indexing="ij"), -1).reshape(-1, 3)
    Xc = G.centres(ijk_c, coarse=True)
    # 1. core: views close in time to the nearest one (dead-reckoned poses agree over a second or two)
    t_near = views[0].t
    dt = np.array([abs(v.t - t_near) for v in views])
    core = [i for i in range(len(views)) if dt[i] <= core_s]
    if len(core) < 4:
        core = list(np.argsort(dt)[:6])
    keep, _, _ = carve([views[i] for i in core], [Mc[i] for i in core], Xc, 0.6, cc)
    diag = dict(core_views=len(core), coarse_core=int(keep.sum()))
    if not keep.any():
        return dict(grid=G, occ=None, diag=diag)
    # 2. grow outwards in time: each batch of views is registered (2D shift) to the current hull before it
    # carves, so pose drift that grows with time is absorbed step by step
    used = list(core)
    for i in used:
        views[i].shift = register(views[i], Mc[i], Xc[keep], rc(views[i]), reg_m * views[i].f_px / max(views[i].dist, 1.0))
    rest = [i for i in np.argsort(dt) if i not in set(core)]
    for b0 in range(0, len(rest), 8):
        batch = rest[b0:b0 + 8]
        H = Xc[keep]
        for i in batch:
            views[i].shift = register(views[i], Mc[i], H, rc(views[i]), reg_m * views[i].f_px / max(views[i].dist, 1.0))
        used += batch
        k2 = carve([views[i] for i in used], [Mc[i] for i in used], Xc, 0.7, cc)[0]
        if k2.any():
            keep = k2
    # 3. all views: register again, carve at 80 %
    H = Xc[keep]
    for v, M in zip(views, Mc):
        v.shift = register(v, M, H, rc(v), reg_m * v.f_px / max(v.dist, 1.0))
    k2 = carve(views, Mc, Xc, 0.8, cc)[0]
    if k2.any():
        keep = k2
    diag["coarse"] = int(keep.sum())
    diag["shift_px_med"] = round(float(np.median([np.hypot(*v.shift) for v in views])), 2)
    diag["shift_m_med"] = round(float(np.median([np.hypot(*v.shift) * v.dist / v.f_px for v in views])), 3)
    # 4. fine level: children of boundary coarse cells are carved, interior coarse cells are filled
    occ_c = np.zeros(tuple(G.nc), bool)
    occ_c[tuple(ijk_c[keep].T)] = True
    inner = ndimage.binary_erosion(occ_c, structure=ndimage.generate_binary_structure(3, 1), border_value=0)
    bnd = occ_c & ~inner
    sub = np.stack(np.meshgrid(*[np.arange(COARSE)] * 3, indexing="ij"), -1).reshape(-1, 3)
    bc = np.argwhere(bnd)
    fijk = (bc[:, None, :] * COARSE + sub[None]).reshape(-1, 3)
    Mf = [Masks(v, classes, rf(v)) for v in views]
    fkeep, nin, nout = carve(views, Mf, G.centres(fijk), ratio, cell)
    occ = np.repeat(np.repeat(np.repeat(inner, COARSE, 0), COARSE, 1), COARSE, 2)
    occ[tuple(fijk[fkeep].T)] = True
    # the largest 26-connected component (floaters from label noise go)
    lab, nlab = ndimage.label(occ, structure=np.ones((3, 3, 3)))
    if nlab > 1:
        sizes = np.bincount(lab.ravel())
        sizes[0] = 0
        occ = lab == int(np.argmax(sizes))
    diag["fine_tested"] = int(len(fijk))
    diag["cells"] = int(occ.sum())
    return dict(grid=G, occ=occ, masks=Mf, diag=diag)


# ------------------------------------------------------------------------------------------------ surface
def surface(occ):
    from scipy import ndimage
    inner = ndimage.binary_erosion(occ, structure=ndimage.generate_binary_structure(3, 1), border_value=0)
    s = occ & ~inner
    f = ndimage.gaussian_filter(occ.astype(np.float32), 1.0)
    g = np.stack(np.gradient(f), -1)
    ijk = np.argwhere(s)
    gi = g[tuple(ijk.T)]
    gn = np.linalg.norm(gi, axis=1)
    n = -gi / np.maximum(gn, 1e-6)[:, None]
    # sub-cell position: move each surface cell along its normal to the 0.5 level of the blurred occupancy, so a
    # smooth surface is not drawn as a staircase of cells (offset in cells, at most one)
    off = np.clip((f[tuple(ijk.T)] - 0.5) / np.maximum(gn, 1e-3), -1.0, 1.0)
    return ijk, n, off


def observe(views, masks, X, N, cell):
    """Per surface cell: views that see it unoccluded (z-buffer of the surface itself, facing test, mask says
    instance), its colour there, a quality score, and the class it was seen as."""
    V = len(views)
    score = np.zeros((len(X), V), np.float32)
    rgb = np.zeros((len(X), V, 3), np.uint8)
    cls = np.full((len(X), V), 255, np.uint8)
    for k, (v, M) in enumerate(zip(views, masks)):
        g, z, ok = v.to_grid(X)
        x, y = np.floor(g[:, 0]).astype(int), np.floor(g[:, 1]).astype(int)
        ok &= (x >= 0) & (y >= 0) & (x < v.W) & (y < v.H)
        if not ok.any():
            continue
        zb = np.full((v.H, v.W), np.inf, np.float32)
        np.minimum.at(zb, (y[ok], x[ok]), z[ok])
        d = v.T[:3, 3] - X
        dn = np.linalg.norm(d, axis=1)
        facing = np.einsum("ij,ij->i", N, d) / np.maximum(dn, 1e-6)
        vis = ok.copy()
        xo, yo = np.where(ok, x, 0), np.where(ok, y, 0)
        vis &= z <= zb[yo, xo] + 3 * cell + 0.01 * z
        vis &= facing > 0.05
        vis &= M.ind[yo, xo] & ~M.unk[yo, xo]
        if v.occ is not None:
            vis &= ~(v.occ[yo, xo] < z - np.maximum(0.5, 0.05 * z))
        if not vis.any():
            continue
        score[vis, k] = facing[vis] / np.maximum(dn[vis], 1.0) * (1.0 + 0.5 * v.key)
        rgb[vis, k] = v.rgb[yo[vis], xo[vis]]
        cls[vis, k] = v.lab[yo[vis], xo[vis]]
    return score, rgb, cls


def colours(score, rgb, best=3):
    """Robust colour: median over the `best` highest-scoring views that see the cell."""
    order = np.argsort(-score, axis=1)[:, :best]
    sc = np.take_along_axis(score, order, 1)
    c = np.take_along_axis(rgb, order[..., None], 1).astype(np.float32)
    c[sc <= 0] = np.nan
    import warnings
    with np.errstate(all="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        med = np.nanmedian(c, axis=1)
    return med, (score > 0).sum(1)


def fit_axis(P, z_lo, span=2.0):
    """Post / trunk axis from the lowest `span` m of the hull: per 0.25 m slab centroid, least-squares line."""
    low = P[P[:, 2] <= z_lo + span]
    if len(low) < 5:
        low = P
    zs = np.floor((low[:, 2] - z_lo) / 0.25)
    u, inv = np.unique(zs, return_inverse=True)
    cx = np.bincount(inv, low[:, 0]) / np.bincount(inv)
    cy = np.bincount(inv, low[:, 1]) / np.bincount(inv)
    cz = np.bincount(inv, low[:, 2]) / np.bincount(inv)
    if len(u) >= 3:
        A = np.stack([cz - cz.mean(), np.ones_like(cz)], 1)
        (ax, bx), (ay, by) = np.linalg.lstsq(A, cx, rcond=None)[0], np.linalg.lstsq(A, cy, rcond=None)[0]
        d = np.array([ax, ay, 1.0])
        if np.hypot(ax, ay) > 0.2:   # more than ~11 deg off vertical: not a post, use vertical
            d = np.array([0, 0, 1.0])
            bx, by = cx.mean(), cy.mean()
        p = np.array([bx, by, cz.mean()])
    else:
        d, p = np.array([0, 0, 1.0]), np.array([cx.mean(), cy.mean(), cz.mean()])
    return p, d / np.linalg.norm(d)


def complete(occ, G, obs_cells, axis, zbin=0.25, sectors=16):
    """Unseen sides: in height bins where some sectors (about the axis) were observed and others never were,
    cells of the never-observed sectors beyond the observed radius (90th percentile) are removed - the hull
    there is only a silhouette extrusion. Returns the new occupancy and the number of removed cells."""
    p, d = axis
    ijk = np.argwhere(occ)
    X = G.centres(ijk)
    t = (X - p) @ d
    Q = X - p - t[:, None] * d
    ref = np.array([1.0, 0, 0]) - d[0] * d
    ref /= np.linalg.norm(ref)
    ref2 = np.cross(d, ref)
    r = np.linalg.norm(Q, axis=1)
    th = np.arctan2(Q @ ref2, Q @ ref)
    zb = np.floor((t - t.min()) / zbin).astype(int)
    sb = np.floor((th + np.pi) / (2 * np.pi) * sectors).astype(int) % sectors
    nz = zb.max() + 1
    key = zb * sectors + sb
    obs = np.zeros(nz * sectors, bool)
    # observed cells (surface cells that some view saw) mark their (height, sector) bin as observed
    m_obs = obs_cells[tuple(ijk.T)]
    obs[np.unique(key[m_obs])] = True
    rmax = np.full(nz, np.nan)
    if m_obs.any():
        for z in np.unique(zb[m_obs]):
            rmax[z] = np.percentile(r[m_obs & (zb == z)], 90)
    bin_obs = obs.reshape(nz, sectors)
    partial = bin_obs.any(1) & ~bin_obs.all(1)
    drop = ~obs[key] & partial[zb] & np.isfinite(rmax[zb]) & (r > np.nan_to_num(rmax[zb]) + G.cell)
    out = occ.copy()
    out[tuple(ijk[drop].T)] = False
    return out, int(drop.sum())


# ------------------------------------------------------------------------------------------------ mesh
def hexcol(c):
    c = np.clip(np.nan_to_num(np.asarray(c, float), nan=128), 0, 255).astype(int)
    return "#%02x%02x%02x" % tuple(c)


def fit_mesh(kind, X, col, cls, axis, cell):
    """Post as cylinder segments (per 0.25 m slab: centre and radius of the hull section within 0.6 m of the axis),
    the arm (pole cells farther out) as one rod, sign plates (class 7 cells, PCA) as quads with a front and back
    colour, lamp heads (class 6 cells) as boxes."""
    from scipy import ndimage
    p, d = axis
    t = (X - p) @ d
    Q = X - p - t[:, None] * d
    r = np.linalg.norm(Q, axis=1)
    out = dict(cylinders=[], plates=[], boxes=[])
    post = (r <= 0.6) & (cls != SIGN) & (cls != LIGHT)
    if post.sum() >= 10:
        zb = np.floor((X[post, 2] - X[post, 2].min()) / 0.25).astype(int)
        Pp, Cp = X[post], col[post]
        prev = None
        for z in np.unique(zb):
            m = zb == z
            if m.sum() < 3:
                continue
            c = Pp[m].mean(0)
            rr = float(np.clip(np.median(np.linalg.norm(Pp[m, :2] - c[:2], axis=1)) + cell / 2, 0.02, 0.4))
            colz = np.nanmedian(Cp[m], 0)
            z0 = float(Pp[m, 2].min() - cell / 2)
            z1 = float(Pp[m, 2].max() + cell / 2)
            seg = [round(float(c[0]), 3), round(float(c[1]), 3), round(z0, 3), round(float(c[0]), 3),
                   round(float(c[1]), 3), round(z1, 3), round(rr, 3), hexcol(colz)]
            if prev is not None and prev[5] >= z0 - 0.3:
                seg[2] = prev[5]
            out["cylinders"].append(seg)
            prev = seg
    arm = (r > 0.6) & (cls == POLE)
    if arm.sum() >= 10 and kind in ("street_light", "traffic_light"):
        A = X[arm]
        c = A.mean(0)
        u = np.linalg.svd(A - c, full_matrices=False)[2][0]
        s = (A - c) @ u
        a, b = c + u * np.percentile(s, 2), c + u * np.percentile(s, 98)
        out["cylinders"].append([*np.round(a, 3).tolist(), *np.round(b, 3).tolist(), 0.05,
                                 hexcol(np.nanmedian(col[arm], 0))])
    sg = cls == SIGN
    if sg.sum() >= 12:
        S = X[sg]
        c = S.mean(0)
        _, _, Vt = np.linalg.svd(S - c, full_matrices=False)
        n = Vt[2]
        n[2] = 0
        n /= max(np.linalg.norm(n), 1e-6)
        e1 = np.array([-n[1], n[0], 0.0])
        e2 = np.array([0, 0, 1.0])
        a = (S - c) @ e1
        b = (S - c) @ e2
        a0, a1 = np.percentile(a, [3, 97])
        b0, b1 = np.percentile(b, [3, 97])
        corners = [c + e1 * x + e2 * y for x, y in ((a0, b0), (a1, b0), (a1, b1), (a0, b1))]
        side = (S - c) @ n
        front = col[sg][side >= 0]
        back = col[sg][side < 0]
        out["plates"].append(dict(corners=np.round(corners, 3).tolist(), normal=np.round(n, 3).tolist(),
                                  front=hexcol(np.nanmedian(front, 0)) if len(front) else "#9aa0a6",
                                  back=hexcol(np.nanmedian(back, 0)) if len(back) else "#9aa0a6"))
    lt = cls == LIGHT
    if lt.sum() >= 8:
        L = X[lt]
        # lamp heads: groups of class-6 cells within 0.5 m
        q = np.floor((L - L.min(0)) / 0.25).astype(int)
        img = np.zeros(q.max(0) + 1, bool)
        img[tuple(q.T)] = True
        lab, nl = ndimage.label(ndimage.binary_dilation(img, iterations=1), structure=np.ones((3, 3, 3)))
        li = lab[tuple(q.T)]
        for k in range(1, nl + 1):
            m = li == k
            if m.sum() < 5:
                continue
            lo, hi = L[m].min(0) - cell / 2, L[m].max(0) + cell / 2
            out["boxes"].append(dict(lo=np.round(lo, 3).tolist(), hi=np.round(hi, 3).tolist(),
                                     color=hexcol(np.nanmedian(col[lt][m], 0))))
    return out


# ------------------------------------------------------------------------------------------------ one instance
def run_instance(seed, drive, occluders, cache, max_views=60, min_views=4, frame_step=2, log=print):
    t0 = time.time()
    cands = candidates(drive, seed, frame_step=frame_step)
    sel = select_views(cands, max_views=max_views)
    rec = dict(id=seed.id, kind=seed.kind, seed=dict(source=seed.source, id=seed.source_id, **seed.extra),
               bbox=np.round(np.r_[seed.lo, seed.hi], 3).tolist(), base=np.round(seed.base, 3).tolist(),
               candidates=len(cands))
    if not sel:
        return dict(rec, status="fallback", reason="no views", n_views=0), None
    views = []
    for c in sel:
        try:
            v = View(drive, c, seed)
        except ValueError:
            continue
        if v.W >= 4 and v.H >= 4:
            views.append(v)
    vid = [v for v in views if not v.key]
    if vid and cache is not None:
        cache.fill(vid)
        cache.segment(vid)
    for v in views:
        if v.key:
            v.load_key(drive.root)
        else:
            cache.load(v)
        v.occ = occluders.render(v, seed) if occluders is not None else None
    classes = KIND_CLASSES[seed.kind]
    # views where the instance's classes show up inside the projected volume at all
    seen = [v for v in views if np.isin(v.lab, classes).sum() >= 6]
    rec.update(n_views=len(views), n_views_key=sum(v.key for v in views), n_views_with_class=len(seen),
               views_by_cam={c: sum(v.cam == c for v in views) for c in drive.cams})
    if len(seen) < min_views:
        return dict(rec, status="fallback", reason=f"{len(seen)} views show it"), None
    views = sorted(seen, key=lambda v: v.dist)
    args = (drive, occluders, cache, max_views, min_views, frame_step, log, t0)
    out = check_instance(seed, views, dict(rec), *args)
    if out[0]["status"] == "observed" or seed.kind == "tree":
        return out
    # the whole drive's views disagree (dead-reckoned drift, e.g. in a turn): the views within 1.5 s of the
    # nearest one alone
    near = [v for v in views if abs(v.t - views[0].t) <= 1.5]
    if min_views <= len(near) < len(views):
        for v in near:
            v.shift = np.zeros(2)
        out2 = check_instance(seed, near, dict(rec, view_set="near"), *args)
        if out2[0]["status"] == "observed":
            out2[0]["note"] = "views within 1.5 s of the nearest only (the whole drive's views disagree: pose drift)"
            return out2
        if out2[0].get("carve", {}).get("coarse_core", 0) > 0 and out[0]["reason"] == "no consistent hull":
            out = out2
    # seen (a hull from the nearest views) but not consistently: keep the procedural model; nothing at all: false
    if out[0].get("carve", {}).get("coarse_core", 0) > 0 and out[0]["status"] == "rejected" \
            and out[0]["reason"] == "no consistent hull":
        out = (dict(out[0], status="fallback", reason="seen, but the views disagree on its shape"), None)
    return out


def check_instance(seed, views, rec, drive, occluders, cache, max_views, min_views, frame_step, log, t0):
    """Visual hull of the views, contact / consistency / shape checks, surface, colour, completion, mesh."""
    classes = KIND_CLASSES[seed.kind]
    r = reconstruct(seed, views, log=log)
    rec["carve"] = r["diag"]
    if r["occ"] is None or not r["occ"].any():
        return dict(rec, status="rejected", reason="no consistent hull"), None
    G, occ = r["grid"], r["occ"]
    cell = G.cell
    # contact with the volume's side faces (m^2): a tree whose hull is cut by its own volume continues beyond it
    # (a hedge, woods, or a crown bigger than its seed)
    touch = {}
    for ax, name in ((0, "x"), (1, "y")):
        nlo = int(np.floor((seed.lo[ax] - G.lo[ax]) / cell))
        nhi = int(np.floor((seed.hi[ax] - G.lo[ax]) / cell))
        for side, sl in (("-", slice(max(nlo, 0), nlo + 2)), ("+", slice(max(nhi - 2, 0), nhi))):
            sub = np.take(occ, np.arange(occ.shape[ax])[sl], axis=ax).any(axis=ax)
            touch[name + side] = round(float(sub.sum() * cell * cell), 2)
    rec["touch_m2"] = touch
    if seed.kind == "tree":
        # a face shared with a neighbouring tree seed is where two crowns meet (the cut is the split between
        # them); any other contact means the vegetation goes on (or the seed was too small): enlarge once, then
        # more than TOUCH_MAX_M2 of it = hedge / woods
        def shared(k):
            ax, sg = "xy".index(k[0]), k[1]
            o = 1 - ax
            for nb in getattr(seed, "nbrs", []):
                face = seed.lo[ax] if sg == "-" else seed.hi[ax]
                near = (nb[3 + ax] >= face - 1.0) if sg == "-" else (nb[ax] <= face + 1.0)
                beyond = (nb[ax] < face) if sg == "-" else (nb[3 + ax] > face)
                if near and beyond and nb[o] < seed.hi[o] and nb[3 + o] > seed.lo[o]:
                    return True
            return False
        free = {k: a for k, a in touch.items() if a > 0.5 and not shared(k)}
        rec["touch_shared"] = sorted(k for k, a in touch.items() if a > 0.5 and k not in free)
        if free and not seed.extra.get("expanded"):
            lo, hi = seed.lo.copy(), seed.hi.copy()
            for k in free:
                ax = "xy".index(k[0])
                if k[1] == "-":
                    lo[ax] -= 2.0
                else:
                    hi[ax] += 2.0
            s2 = Seed(seed.id, seed.kind, lo, hi, seed.base, seed.source, seed.source_id, dict(seed.extra, expanded=True))
            s2.nbrs = getattr(seed, "nbrs", [])
            return run_instance(s2, drive, occluders, cache, max_views, min_views, frame_step, log)
        if sum(free.values()) > TOUCH_MAX_M2:
            return dict(rec, status="rejected", reason="not free-standing (hull cut by its volume: hedge / woods)"), None
        if rec["touch_shared"]:
            rec["note"] = "crown joins a neighbouring tree (split at the volume between them)"
    # consistency: how much of each view's hull silhouette lands on instance pixels (precision) and how much of
    # the instance pixels near the hull it explains (recall)
    Xo = G.centres(np.argwhere(occ))
    prec, recl = [], []
    for v, M in zip(views, r["masks"]):
        S = silhouette(v, Xo, 0.5)
        known = ~M.unk
        if (S & known).sum() < 4:
            continue
        prec.append((S & M.ind & known).sum() / (S & known).sum())
        near = silhouette(v, Xo, max(3.0, 0.3 * v.f_px / max(v.dist, 1)))
        tgt = M.inraw & near
        if tgt.sum() >= 4:
            recl.append((S & tgt).sum() / tgt.sum())
    rec["consistency"] = dict(precision=round(float(np.median(prec)), 3) if prec else 0.0,
                              recall=round(float(np.median(recl)), 3) if recl else 0.0, views=len(prec))
    # surface, observation, colour
    ijk, N, off = surface(occ)
    X = G.centres(ijk) + off[:, None] * cell * N
    score, rgb, cls = observe(views, r["masks"], X, N, cell)
    obs = (score > 0).any(1)
    obs_grid = np.zeros(occ.shape, bool)
    obs_grid[tuple(ijk[obs].T)] = True
    Pall = G.centres(np.argwhere(occ))
    axis = fit_axis(Pall, Pall[:, 2].min())
    occ2, removed = complete(occ, G, obs_grid, axis, zbin=0.5 if seed.kind == "tree" else 0.25)
    if removed:
        ijk, N, off = surface(occ2)
        X = G.centres(ijk) + off[:, None] * cell * N
        score, rgb, cls = observe(views, r["masks"], X, N, cell)
        occ = occ2
    col, nsee = colours(score, rgb)
    observed = nsee > 0
    # predicted cells: colour of the observed cells at the same height (else all observed)
    if (~observed).any() and observed.any():
        zb = np.floor((X[:, 2] - X[:, 2].min()) / 0.5).astype(int)
        glob = np.nanmedian(col[observed], 0)
        for z in np.unique(zb[~observed]):
            m = (zb == z) & observed
            col[(zb == z) & ~observed] = np.nanmedian(col[m], 0) if m.any() else glob
    col = np.nan_to_num(col, nan=128.0)
    # class per cell (vote among the views that saw it; unseen: nearest seen)
    votes = np.zeros((len(X), 19), np.int32)
    for k in range(cls.shape[1]):
        c = cls[:, k]
        m = c < 19
        np.add.at(votes, (np.nonzero(m)[0], c[m]), 1)
    ccl = np.where(votes.sum(1) > 0, votes.argmax(1), classes[0]).astype(np.uint8)
    hz = Pall[:, 2].max() - axis[0][2] + (axis[0][2] - Pall[:, 2].min())
    z_lo, z_hi = float(Pall[:, 2].min() - cell / 2), float(Pall[:, 2].max() + cell / 2)
    low = Pall[Pall[:, 2] <= z_lo + 2.0]
    base_r = float(np.percentile(np.hypot(low[:, 0] - axis[0][0], low[:, 1] - axis[0][1]), 90)) if len(low) else 0
    rec.update(axis=dict(p=np.round(axis[0], 3).tolist(), d=np.round(axis[1], 4).tolist()),
               z0=round(z_lo, 3), z1=round(z_hi, 3), height=round(z_hi - z_lo, 3), base_radius=round(base_r, 3),
               cell=cell, n_points=int(len(X)), n_observed=int(observed.sum()), n_predicted=int((~observed).sum()),
               completion_removed=removed, seconds=round(time.time() - t0, 1))
    del hz
    # acceptance: a compact, consistent hull
    cons = rec["consistency"]
    ok = cons["precision"] >= 0.5 and cons["views"] >= min_views
    if seed.kind in ("traffic_light", "sign"):      # heads on span wires, plates: no post needed
        ok &= rec["height"] >= 0.4 and (base_r <= 0.6 or rec["height"] <= 2.5)
    elif seed.kind in FURNITURE:
        ok &= rec["height"] >= 1.0 and base_r <= 0.6
    else:
        ok &= rec["height"] >= 2.0
    rec["status"] = "observed" if ok else "rejected"
    if not ok:
        rec["reason"] = "inconsistent or not compact"
        if cons["precision"] >= 0.5 and cons["views"] >= min_views:
            # the hull lands on the right pixels but is only a piece: seen, views disagree (pose drift)
            rec["status"], rec["reason"] = "fallback", "partial hull: the views disagree on its shape"
    mesh = fit_mesh(seed.kind, X, col, ccl, axis, cell) if seed.kind in FURNITURE else None
    if mesh:
        rec["mesh"] = mesh
    flags = np.where(observed, FLAG_OBSERVED, FLAG_PREDICTED).astype(np.uint8)
    pts = dict(X=X, col=col, N=N, flags=flags, cls=ccl, occ=occ, grid=G, views=views)
    return rec, pts


def thin(X, col, N, flags, cell, to):
    """Merge surface cells into blocks of `to` m (trees: fewer, bigger splats)."""
    if to <= cell * 1.01:
        return X, col, N, flags, cell
    k = np.floor(X / to).astype(np.int64)
    k = (k[:, 0] * 1_000_003 + k[:, 1]) * 1_000_003 + k[:, 2]
    u, inv = np.unique(k, return_inverse=True)
    cnt = np.bincount(inv).astype(float)[:, None]
    Xm = np.stack([np.bincount(inv, X[:, a]) for a in range(3)], 1) / cnt
    Cm = np.stack([np.bincount(inv, col[:, a]) for a in range(3)], 1) / cnt
    Nm = np.stack([np.bincount(inv, N[:, a]) for a in range(3)], 1)
    Nm /= np.maximum(np.linalg.norm(Nm, axis=1, keepdims=True), 1e-6)
    ob = np.bincount(inv, (flags & FLAG_OBSERVED) > 0) > 0
    return Xm, Cm, Nm, np.where(ob, FLAG_OBSERVED, FLAG_PREDICTED).astype(np.uint8), to


def dedupe(recs, xy_m=0.6, tree_m=1.2):
    """Two seeds that reconstruct the same post / tree (radial streak duplicates of monocular fusion, or a sign
    and the pole it hangs on): keep the one with the better precision x sqrt(observed points), i.e. the more
    complete one."""
    acc = [r for r in recs if r["status"] == "observed"]
    acc.sort(key=lambda r: -(r["consistency"]["precision"] * np.sqrt(r["n_observed"])))
    kept = []
    for r in acc:
        p = r["axis"]["p"]
        lim = tree_m if r["kind"] == "tree" else xy_m
        dup = next((k for k in kept if (k["kind"] == "tree") == (r["kind"] == "tree")
                    and np.hypot(k["axis"]["p"][0] - p[0], k["axis"]["p"][1] - p[1]) < lim), None)
        if dup is not None:
            r["status"], r["reason"], r["duplicate_of"] = "duplicate", "same object as another seed", dup["id"]
        else:
            kept.append(r)
    # a furniture seed that fell back to its stock model next to a reconstructed post is the same object (radial
    # streak of the monocular fusion): no stock model there
    for r in recs:
        if r["status"] == "fallback" and r["kind"] != "tree" and "base" in r:
            dup = next((k for k in kept if k["kind"] != "tree"
                        and np.hypot(k["axis"]["p"][0] - r["base"][0], k["axis"]["p"][1] - r["base"][1]) < 1.5), None)
            if dup is not None:
                r["status"], r["reason"], r["duplicate_of"] = "duplicate", "stock model next to a reconstruction", dup["id"]


# ------------------------------------------------------------------------------------------------ truth (fixtures)
def truth_occupancy(P, G, kind, centre, radius=2.0):
    """Analytic truth occupancy (fixtures/world.py primitives near the instance) on the fine grid."""
    ijk = np.stack(np.meshgrid(*[np.arange(k) for k in G.n], indexing="ij"), -1).reshape(-1, 3)
    X = G.centres(ijk)
    occ = np.zeros(len(X), bool)
    want = KIND_CLASSES[kind]
    for cx, cy, r, z0, z1, label, obj in P.cyls:
        if label in want and np.hypot(cx - centre[0], cy - centre[1]) < radius + 3:
            occ |= (np.hypot(X[:, 0] - cx, X[:, 1] - cy) <= r) & (X[:, 2] >= z0) & (X[:, 2] <= z1)
    for c, r, label, obj in P.spheres:
        if label in want and np.hypot(c[0] - centre[0], c[1] - centre[1]) < radius + 3:
            occ |= np.linalg.norm(X - c, axis=1) <= r
    for c, h, yaw, label, obj in P.boxes:
        if label in want and np.hypot(c[0] - centre[0], c[1] - centre[1]) < radius + 6:
            d = X - c
            u = np.cos(yaw) * d[:, 0] + np.sin(yaw) * d[:, 1]
            w = -np.sin(yaw) * d[:, 0] + np.cos(yaw) * d[:, 1]
            occ |= (np.abs(u) <= h[0]) & (np.abs(w) <= h[1]) & (np.abs(d[:, 2]) <= h[2])
    return occ.reshape(tuple(G.n))


def truth_score(rec, pts, P):
    G, occ = pts["grid"], pts["occ"]
    c = rec["axis"]["p"]
    tr = truth_occupancy(P, G, rec["kind"], c)
    if not tr.any():
        return dict(iou=None, note="no truth primitive in the volume")
    inter = (occ & tr).sum()
    iou = inter / max((occ | tr).sum(), 1)
    tz = G.centres(np.argwhere(tr))
    res = dict(iou=round(float(iou), 3), truth_cells=int(tr.sum()),
               height_err=round(float(rec["z1"] - (tz[:, 2].max() + G.cell / 2)), 3))
    # radius: post (lowest 2 m) for furniture, crown (widest slab) for trees
    if rec["kind"] == "tree":
        rr = lambda Q: float(np.percentile(np.hypot(Q[:, 0] - c[0], Q[:, 1] - c[1]), 95))  # noqa: E731
        Ph = G.centres(np.argwhere(occ))
        res["crown_radius"] = round(rr(Ph[Ph[:, 2] > 3.0]), 3) if (Ph[:, 2] > 3.0).any() else None
        res["crown_radius_truth"] = round(rr(tz[tz[:, 2] > 3.0]), 3) if (tz[:, 2] > 3.0).any() else None
    else:
        Ph = G.centres(np.argwhere(occ))
        low = Ph[Ph[:, 2] < 1.5]
        tl = tz[tz[:, 2] < 1.5]
        if len(low) and len(tl):
            sec = lambda Q: np.sqrt(len(Q) / max(len(np.unique(np.floor(Q[:, 2] / G.cell))), 1) * G.cell ** 2 / np.pi)  # noqa: E731
            res["post_radius"] = round(float(sec(low)), 3)
            res["post_radius_truth"] = round(float(sec(tl)), 3)
            res["post_xy_err"] = round(float(np.hypot(*(tl[:, :2].mean(0) - low[:, :2].mean(0)))), 3)
    return res


# ------------------------------------------------------------------------------------------------ output
def write_n9(scene_dir, recs, points, origin, name="instances"):
    """<scene>/semantics/instances.json + instances.bin (20-byte records, see INSTANCES.md)."""
    out = Path(scene_dir) / "semantics"
    chunks, off = [], 0
    insts = []
    for r in recs:
        e = {k: r[k] for k in ("id", "kind", "status", "seed", "bbox") if k in r}
        for k in ("axis", "z0", "z1", "height", "cell", "n_observed", "n_predicted", "mesh", "consistency",
                  "n_views", "views_by_cam", "radius"):
            if k in r:
                e[k] = r[k]
        p = points.get(r["id"])
        if p is not None and r["status"] == "observed":
            n = len(p)
            e["points"] = dict(offset=off, count=n)
            chunks.append(p)
            off += n
        insts.append(e)
    data = np.concatenate(chunks) if chunks else np.zeros(0, REC)
    atomic_write_bytes(out / f"{name}.bin", data.tobytes())
    meta = dict(format="dashsplat-instances", version=1, origin=[round(float(x), 3) for x in origin],
                points=dict(file=f"{name}.bin", count=int(len(data)), record_bytes=REC.itemsize,
                            layout="float32 x,y,z (m, relative to origin); uint8 r,g,b; uint8 flags "
                                   "(1 observed, 2 predicted); int8 nx,ny,nz (x127); uint8 radius (2 mm units)"),
                instances=insts)
    atomic_write_json(out / f"{name}.json", meta)
    return out / f"{name}.json", len(data)


def combine(root, scene_dir, tags):
    """Merge runs made with --tag (e.g. furniture and trees in two processes) into the final N9 + diagnostics,
    then dedupe across them."""
    recs, points, origin = [], {}, None
    for t in tags:
        d = json.loads((Path(root) / f"maps/semantics/instances-{t}.json").read_text())
        m = json.loads((Path(scene_dir) / f"semantics/instances-{t}.json").read_text())
        raw = np.frombuffer((Path(scene_dir) / "semantics" / m["points"]["file"]).read_bytes(), REC)
        o = np.array(m["origin"])
        origin = o if origin is None else origin
        pts = {i["id"]: i["points"] for i in m["instances"] if "points" in i}
        for r in d["instances"]:
            recs.append(r)
            if r["id"] in pts:
                q = raw[pts[r["id"]]["offset"]:pts[r["id"]]["offset"] + pts[r["id"]]["count"]].copy()
                for k, a in enumerate("xyz"):
                    q[a] = (q[a] + o[k] - origin[k]).astype(np.float32)
                points[r["id"]] = q
    for r in recs:
        if r["status"] == "duplicate":
            r["status"] = "observed" if r.get("reason") == "same object as another seed" else "fallback"
    dedupe(recs)
    summary = dict(seeds=len(recs), status={k: sum(r["status"] == k for r in recs)
                                            for k in ("observed", "fallback", "rejected", "duplicate")})
    atomic_write_json(Path(root) / "maps/semantics/instances.json", dict(summary=summary, instances=recs), indent=1)
    print(json.dumps(summary))
    return write_n9(scene_dir, recs, points, origin)


def to_records(X, col, N, flags, radius, origin):
    rec = np.zeros(len(X), REC)
    q = X - origin
    rec["x"], rec["y"], rec["z"] = q[:, 0], q[:, 1], q[:, 2]
    c = np.clip(np.round(col), 0, 255).astype(np.uint8)
    rec["r"], rec["g"], rec["b"] = c[:, 0], c[:, 1], c[:, 2]
    rec["flags"] = flags
    n = np.clip(np.round(N * 127), -127, 127).astype(np.int8)
    rec["nx"], rec["ny"], rec["nz"] = n[:, 0], n[:, 1], n[:, 2]
    rec["radius"] = np.uint8(np.clip(round(radius * 1000 / 2), 1, 255))
    return rec


# ------------------------------------------------------------------------------------------------ report sheet
def _splat(img, zb, uv, z, col, r_px):
    """Painter splat of points into img (H,W,3) with a z-buffer, disc radius r_px (scalar or per point)."""
    H, W = img.shape[:2]
    r_px = np.broadcast_to(np.asarray(r_px, float), z.shape)
    for rr in np.unique(np.clip(np.round(r_px), 0, 6)):
        m = np.clip(np.round(r_px), 0, 6) == rr
        R = int(rr)
        offs = [(dx, dy) for dx in range(-R, R + 1) for dy in range(-R, R + 1) if dx * dx + dy * dy <= R * R + R]
        for dx, dy in offs:
            x = np.floor(uv[m, 0]).astype(int) + dx
            y = np.floor(uv[m, 1]).astype(int) + dy
            ok = (x >= 0) & (y >= 0) & (x < W) & (y < H)
            x, y, zz, cc = x[ok], y[ok], z[m][ok], col[m][ok]
            o = np.argsort(-zz)
            x, y, zz, cc = x[o], y[o], zz[o], cc[o]
            near = zz < zb[y, x]
            zb[y[near], x[near]] = zz[near]
            img[y[near], x[near]] = cc[near]


def _shade(col, N, sun=(0.35, -0.45, 0.82)):
    s = np.asarray(sun) / np.linalg.norm(sun)
    k = 0.72 + 0.28 * np.clip(N @ s, -1, 1)
    return np.clip(col * k[:, None], 0, 255)


def sheet(dump_path, root, out_png, ids=None, tile=(210, 280)):
    """Per instance: photo crop (nearest view) | reconstruction drawn from that same camera | reconstruction from
    90 degrees to the side | the same, observed (grey) vs predicted (magenta) points."""
    import pickle
    import cv2
    from pipeline.lite.common import save_small_png
    d = dict(recs=[], pts={})
    for dp in str(dump_path).split(","):
        e = pickle.load(open(dp, "rb"))
        d["recs"] += e["recs"]
        d["pts"].update(e["pts"])
    for p in d["pts"].values():
        for vv in p["views"]:
            if "rgb" not in vv:
                vv["rgb"] = cv2.imdecode(np.frombuffer(vv["jpg"], np.uint8), cv2.IMREAD_COLOR)[..., ::-1]
    rig = crig.load_rig(Path(root) / "calib/rig.json")
    recs = {r["id"]: r for r in d["recs"]}
    ids = ids or list(d["pts"])
    TW, TH = tile
    rows = []
    for i in ids:
        if i not in d["pts"]:
            continue
        p, r = d["pts"][i], recs[i]
        X, col, N, fl = p["X"], p["col"].astype(float), p["N"], p["flags"]
        best, bs = p["views"][0], -1
        for vv in p["views"]:
            uv, z, ok = project(rig[vv["cam"]], vv["T"], X[::7])
            g = (uv - [vv["rect"][0], vv["rect"][1]]) * vv["s"] + vv["shift"]
            H0, W0 = vv["rgb"].shape[:2]
            inside = ok & (g[:, 0] >= 0) & (g[:, 1] >= 0) & (g[:, 0] < W0) & (g[:, 1] < H0)
            sc = inside.mean() ** 3 * np.ptp(g[inside, 1]) if inside.sum() > 3 else 0
            if sc > bs:
                best, bs = vv, sc
        v = best
        C = rig[v["cam"]]
        rgb = v["rgb"]
        H, W = rgb.shape[:2]
        uv, z, ok = project(C, v["T"], X)
        g = (uv - [v["rect"][0], v["rect"][1]]) * v["s"] + v["shift"]
        img = np.full((H, W, 3), 235, np.uint8)
        zb = np.full((H, W), np.inf)
        rad = np.maximum(0.5, 0.75 * r["cell"] * float(C.params[0]) * v["s"] / np.maximum(z, 0.5))
        _splat(img, zb, g[ok], z[ok], _shade(col, N)[ok].astype(np.uint8), rad[ok])
        # side view: orthographic, looking along the horizontal direction 90 deg from the camera's
        c = X.mean(0)
        vd = c - v["T"][:3, 3]
        vd[2] = 0
        vd /= max(np.linalg.norm(vd), 1e-6)
        side = np.array([-vd[1], vd[0], 0.0])        # new viewing direction
        right = np.cross(side, [0, 0, 1.0])
        q = X - c
        u2, w2, dep = q @ right, -q[:, 2], q @ side
        ext = max(np.ptp(u2), np.ptp(w2), 0.5) * 1.1
        sc = min(W, H) / ext if False else min(TW / max(np.ptp(u2) * 1.1, 0.3), TH / max(np.ptp(w2) * 1.1, 0.3))
        uv2 = np.stack([u2 * sc + TW / 2, w2 * sc + TH / 2], 1)
        img2 = np.full((TH, TW, 3), 235, np.uint8)
        _splat(img2, np.full((TH, TW), np.inf), uv2, dep, _shade(col, N).astype(np.uint8), max(0.5, r["cell"] * sc * 0.7))
        fc = np.where((fl & FLAG_PREDICTED)[:, None] > 0, [[214, 64, 170]], [[150, 150, 150]]).astype(float)
        img3 = np.full((TH, TW, 3), 235, np.uint8)
        _splat(img3, np.full((TH, TW), np.inf), uv2, dep, _shade(fc, N).astype(np.uint8), max(0.5, r["cell"] * sc * 0.7))

        def fit(a):
            k = min(TW / a.shape[1], TH / a.shape[0])
            a = cv2.resize(a, (max(1, int(a.shape[1] * k)), max(1, int(a.shape[0] * k))), interpolation=cv2.INTER_AREA)
            out = np.full((TH, TW, 3), 235, np.uint8)
            y0, x0 = (TH - a.shape[0]) // 2, (TW - a.shape[1]) // 2
            out[y0:y0 + a.shape[0], x0:x0 + a.shape[1]] = a
            return out
        row = np.concatenate([fit(rgb), fit(img), img2, img3], 1)
        lab = (f"#{i} {r['kind']}  {v['cam']} n{v['n']}  {r['n_views']} views  prec {r['consistency']['precision']:.2f}"
               f"  h {r['height']:.1f} m  pred {100 * r['n_predicted'] / max(r['n_points'], 1):.0f}%")
        bar = np.full((22, row.shape[1], 3), 255, np.uint8)
        cv2.putText(bar, lab, (6, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (30, 30, 30), 1, cv2.LINE_AA)
        rows.append(np.concatenate([bar, row[..., ::-1]], 0))
    head = np.full((26, rows[0].shape[1], 3), 255, np.uint8)
    cv2.putText(head, "photo (nearest view) | reconstruction, same camera | reconstruction, 90 deg to the side | "
                "observed (grey) / predicted (magenta)", (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 0, 0), 1,
                cv2.LINE_AA)
    img = np.concatenate([head] + rows, 0)
    return save_small_png(img, out_png)


# ------------------------------------------------------------------------------------------------ main
def build_seeds(root, kinds, max_trees, tree_dist, margin=0.5):
    v = load_voxels(root / "maps/semantics/voxels.npz")
    static = json.loads((root / "maps/semantics/static.json").read_text())["objects"]
    seeds = [s for s in furniture_seeds(static, margin=margin) if s.kind in kinds]
    if "tree" in kinds:
        traj = crig.Trajectory(root / "poses/ego.npz", timeline=root / "data/drive/timeline.npz")
        path = traj.p[:, :2]
        lo, hi = voxel_centres(v).min(0) - 50, voxel_centres(v).max(0) + 50
        path = path[np.all((path > lo[:2]) & (path < hi[:2]), 1)]
        trees = tree_seeds(v, path, start_id=1000, max_dist=tree_dist, limit=max_trees)
        boxes = [np.r_[t.lo, t.hi] for t in tree_seeds(v, path, start_id=1000, max_dist=tree_dist + 10)]
        for t in trees:
            t.nbrs = [b for b in boxes if not np.allclose(b, np.r_[t.lo, t.hi])]
        seeds += trees
    return v, seeds


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", required=True)
    ap.add_argument("--scene", help="viewer scene dir (writes <scene>/semantics/instances.json + .bin)")
    ap.add_argument("--video", help="folder with <clip>/<cam>.mp4: use every native frame, not only keyframes")
    ap.add_argument("--kinds", default="pole,street_light,traffic_light,sign,tree")
    ap.add_argument("--only", help="comma list of instance ids (furniture = N3 order, trees from 1000)")
    ap.add_argument("--max-views", type=int, default=60)
    ap.add_argument("--frame-step", type=int, default=2, help="native frames considered: every k-th")
    ap.add_argument("--margin", type=float, default=0.5,
                    help="furniture volume margin around the N3 box (m); 1.5 for dead-reckoned monocular maps")
    ap.add_argument("--no-depth-gate", action="store_true",
                    help="do not gate instance pixels by keyframe depth (monocular depth: thin posts, trunks)")
    ap.add_argument("--ratio", type=float, default=RATIO, help="fine-cell visual hull vote (0.85; 0.75 lite)")
    ap.add_argument("--max-trees", type=int, default=60)
    ap.add_argument("--tree-dist", type=float, default=25.0)
    ap.add_argument("--tree-cell-out", type=float, default=0.08, help="tree splats are merged to this size (m)")
    ap.add_argument("--no-occluders", action="store_true")
    ap.add_argument("--depth-sigma", type=float, default=DEPTH_SIGMA,
                    help="relative depth error of keyframe depth (0.1 lite monocular, 0.01 fixtures)")
    ap.add_argument("--truth", action="store_true", help="fixture: score against fixtures/world.py")
    ap.add_argument("--dump", help="write per-instance npz (points, views) here for the report sheet")
    ap.add_argument("--tag", help="write instances-<tag>.json/.bin (parallel runs; merge with --combine)")
    ap.add_argument("--combine", help="comma list of tags to merge into instances.json/.bin (needs --scene)")
    ap.add_argument("--sheet", help="only render the cut-out sheet PNG from a --dump file (with --sheet-dump)")
    ap.add_argument("--sheet-dump")
    ap.add_argument("--sheet-ids", help="comma list of instance ids for the sheet")
    ap.add_argument("--workers", type=int, default=int(__import__("os").environ.get("RS_INSTANCE_WORKERS", "2")),
                    help="forked workers over the seeds (keyframe mode only; 1 = serial; $RS_INSTANCE_WORKERS)")
    a = ap.parse_args(argv)
    root = Path(a.root)
    if a.combine:
        print(combine(root, a.scene, a.combine.split(",")))
        return
    if a.sheet:
        ids = [int(x) for x in a.sheet_ids.split(",")] if a.sheet_ids else None
        print(sheet(a.sheet_dump, root, a.sheet, ids))
        return
    globals()["DEPTH_SIGMA"] = a.depth_sigma
    globals()["RATIO"] = a.ratio
    globals()["DEPTH_GATE"] = not a.no_depth_gate
    t_start = time.time()
    kinds = a.kinds.split(",")
    v, seeds = build_seeds(root, kinds, a.max_trees, a.tree_dist, a.margin)
    if a.only:
        ids = {int(x) for x in a.only.split(",")}
        seeds = [s for s in seeds if s.id in ids]
    print(f"{len(seeds)} seeds: " + ", ".join(f"{k} {sum(s.kind == k for s in seeds)}" for k in kinds), flush=True)
    drive = Drive(root, video=a.video)
    occl = None if a.no_occluders else Occluders(v)
    cache = CropCache(root, drive) if a.video else None
    P = None
    if a.truth:
        from pipeline.semantics.fixtures.world import build_world
        P = build_world()
    recs, points = [], {}
    origin = np.round(drive.traj.p[0], 0)
    dumps = {}
    workers = 1 if (cache is not None or a.workers < 2 or len(seeds) < 4) else a.workers
    # PERF: seeds are independent (no shared state without the --video crop cache): forked workers, results in
    # seed order, so instances.json / .bin are identical to --workers 1 except the per-instance seconds
    from pipeline.lite.ipm_atlas import ordered_map
    results = ordered_map(lambda s: run_instance(s, drive, occl, cache, max_views=a.max_views, frame_step=a.frame_step),
                          seeds, workers, chunks_per_worker=len(seeds))    # chunks of one: per-seed cost varies a lot
    for s, (rec, pts) in zip(seeds, results):
        if pts is not None:
            X, col, N, flags, rad = pts["X"], pts["col"], pts["N"], pts["flags"], pts["grid"].cell
            if s.kind == "tree":
                X, col, N, flags, rad = thin(X, col, N, flags, rad, a.tree_cell_out)
            rec["radius"] = round(rad * 0.75, 4)
            points[s.id] = to_records(X, col, N, flags, rad * 0.75, origin)
            if P is not None:
                rec["truth"] = truth_score(rec, pts, P)
            if a.dump:
                dumps[s.id] = pts
        recs.append(rec)
        msg = f"  {s.id:4d} {s.kind:13s} {rec['status']:9s} views {rec.get('n_views', 0):2d}"
        if "consistency" in rec:
            msg += (f" prec {rec['consistency']['precision']:.2f} rec {rec['consistency']['recall']:.2f}"
                    f" h {rec.get('height', 0):.2f} pts {rec.get('n_points', 0)} pred {rec.get('n_predicted', 0)}"
                    f" shift {rec['carve'].get('shift_m_med', 0)} m {rec.get('seconds', 0)} s")
        if "truth" in rec:
            msg += " truth " + json.dumps(rec["truth"])
        if rec.get("reason"):
            msg += f" ({rec['reason']})"
        print(msg, flush=True)
    dedupe(recs)
    summary = dict(seeds=len(seeds), seconds=round(time.time() - t_start, 1),
                   status={k: sum(r["status"] == k for r in recs) for k in ("observed", "fallback", "rejected",
                                                                             "duplicate")},
                   by_kind={k: {st: sum(r["status"] == st for r in recs if r["kind"] == k)
                                for st in ("observed", "fallback", "rejected", "duplicate")} for k in kinds})
    if cache is not None:
        summary["video"] = {k: round(x, 1) if isinstance(x, float) else x for k, x in cache.stats.items()}
    if P is not None:
        ious = [r["truth"]["iou"] for r in recs if r.get("truth", {}).get("iou") is not None]
        summary["truth_iou_median"] = round(float(np.median(ious)), 3) if ious else None
    print(json.dumps(summary), flush=True)
    name = f"instances-{a.tag}" if a.tag else "instances"
    atomic_write_json(root / f"maps/semantics/{name}.json", dict(summary=summary, instances=recs), indent=1)
    if a.scene:
        p, n = write_n9(a.scene, recs, points, origin, name)
        print(f"wrote {p} ({n} points)")
    if a.dump:
        import pickle
        import cv2
        Path(a.dump).parent.mkdir(parents=True, exist_ok=True)
        slim = {}
        for k, p in dumps.items():
            slim[k] = dict(X=p["X"], col=p["col"], N=p["N"], flags=p["flags"],
                           views=[dict(cam=v.cam, n=v.n, key=v.key, rect=v.rect, s=v.s, shift=v.shift, T=v.T,
                                       jpg=cv2.imencode(".jpg", v.rgb[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, 88])[1].tobytes(),
                                       dist=v.dist) for v in p["views"][::max(1, len(p["views"]) // 10)][:10]])
        with open(a.dump, "wb") as f:
            pickle.dump(dict(recs=recs, pts=slim, origin=origin), f)


if __name__ == "__main__":
    main()
