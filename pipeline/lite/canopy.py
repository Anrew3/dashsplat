"""Per-splat class + a top-down canopy impostor from the splats' own colours (task TOP, vegetation from above).

    OMP_NUM_THREADS=2 nice -n 10 .venv/bin/python -m pipeline.lite.canopy --root $RS --scene $RS/scene

Why: no camera on the car ever sees a tree crown from above. The fitted splats of a crown are only consistent from
road level; from a map / top-down / high orbit view they read as streaky green smears. The viewer therefore fades
crown splats out as the camera pitches down and draws this impostor in their place (viewer/README.md "Vegetation
from above"). The chase view is unchanged: the impostor is invisible there and the splats are untouched.

1. Class per splat. Every splat tile listed in <scene>/map.json gets two float PLY properties (rewritten in place,
   idempotent; other properties untouched):
     class   Cityscapes train id (the perception's Vistas head, masks/semantic): each splat is projected into every
             2nd keyframe of every lens within 45 m and votes with the label under it where it is not behind that
             keyframe's depth (photo_votes); the majority of >= 2 votes wins. Else the N2 voxel map
             (maps/semantics/voxels.npz: the centre voxel, else its 3x3x3 neighbourhood's majority). Else a
             heuristic: green-dominant colour and > VEG_H above the local ground -> 8 (vegetation). -1 = none.
     canopy  1 = the splat gives way from above: vegetation (8) more than VEG_H above the local ground (the drive's
             height at the nearest trajectory point), or an unlabelled splat more than FLOATER_H above it (soft
             few-view floaters: grey veils from above), within IMPOSTOR_R of the driven path; else 0. The viewer
             fades exactly these as the camera looks down.
2. Canopy impostor <scene>/semantics/canopy.json + canopy.png + canopy.bin: a height field over the crowns'
   footprint at CELL metres. Per cell: the top of the crown (a high percentile of the crown splats' z, smoothed
   and rounded down towards the footprint's edge so a tree reads as a dome), its colour (opacity- and
   height-, saturation- and darkness-weighted mean of the crown splats' DC colour, so the upper foliage, not the
   sky-greyed leaf edges, dominates; holes filled from the
   neighbours) and a coverage alpha (soft footprint). Flagged `predicted`: the tops were never seen, the colours
   are the sides' colours carried up.
   canopy.png: RGBA8, row 0 = the south edge (y0), colour in sRGB-ish display values like the splats' DC.
   canopy.bin: uint16 little endian, nx * ny, height above z0 in centimetres (0 = no crown).
"""
import argparse, json, sys, time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

SH_C0 = 0.28209479177387814
VEG, TERRAIN = 8, 9
VEG_H = 0.5        # m above the local ground: vegetation above it (bushes, hedges, crowns) is drawn by the impostor
FLOATER_H = 0.8    # m: unlabelled splats above it fade from above too (no impostor)
CELL = 0.4         # impostor cell (m)
IMPOSTOR_R = 80.0  # m from the driven path: beyond, the splats stay (few-view rays, hazed in the map view)
MIN_CROWN = 2.0    # m^2: smaller footprints are specks


# ------------------------------------------------------------------ PLY (binary little endian, vertex element)
def read_ply(path):
    raw = Path(path).read_bytes()
    end = raw.index(b"end_header") + len(b"end_header")
    end = raw.index(b"\n", end) + 1
    head = raw[:end].decode("ascii", "replace").splitlines()
    props, count, in_v = [], 0, False
    T = {"float": "<f4", "float32": "<f4", "double": "<f8", "uchar": "u1", "uint8": "u1", "int": "<i4",
         "uint": "<u4", "short": "<i2", "ushort": "<u2", "char": "i1", "int32": "<i4", "uint32": "<u4"}
    for ln in head:
        w = ln.split()
        if not w:
            continue
        if w[0] == "element":
            in_v = w[1] == "vertex"
            if in_v:
                count = int(w[2])
        elif w[0] == "property" and in_v:
            props.append((w[2], T[w[1]]))
    dt = np.dtype(props)
    data = np.frombuffer(raw, dtype=dt, count=count, offset=end).copy()
    comments = [ln for ln in head if ln.startswith("comment")]
    return data, comments


def write_ply(path, data, comments):
    names = data.dtype.names
    tn = {"<f4": "float", "<f8": "double", "|u1": "uchar", "<i4": "int", "<u4": "uint", "<i2": "short",
          "<u2": "ushort", "|i1": "char"}
    head = ["ply", "format binary_little_endian 1.0", *comments, f"element vertex {len(data)}"]
    head += [f"property {tn[data.dtype[n].str]} {n}" for n in names]
    head.append("end_header")
    tmp = Path(str(path) + ".tmp")
    with open(tmp, "wb") as f:
        f.write(("\n".join(head) + "\n").encode("ascii"))
        f.write(data.tobytes())
    tmp.replace(path)


def with_fields(data, extra):
    """data + float32 fields (replacing ones of the same name)"""
    keep = [(n, data.dtype[n].str) for n in data.dtype.names if n not in extra]
    out = np.empty(len(data), dtype=keep + [(n, "<f4") for n in extra])
    for n, _ in keep:
        out[n] = data[n]
    for n, v in extra.items():
        out[n] = v
    return out


# ------------------------------------------------------------------ voxel lookup
class Voxels:
    def __init__(self, npz):
        z = np.load(npz, allow_pickle=False)
        self.vs = float(z["voxel_size"])
        self.org = z["origin"].astype(np.float64)
        ijk = z["ijk"].astype(np.int64)
        self.lo = ijk.min(0) - 1
        self.shape = tuple((ijk.max(0) - self.lo + 2).tolist())
        self.grid = np.full(self.shape, 255, np.uint8)
        q = ijk - self.lo
        self.grid[q[:, 0], q[:, 1], q[:, 2]] = z["label"]

    def label(self, xyz):
        """centre voxel's label, else the majority of the 3x3x3 neighbourhood, else 255"""
        q = np.floor((xyz - self.org) / self.vs).astype(np.int64) - self.lo
        S = np.array(self.shape)
        out = np.full(len(xyz), 255, np.uint8)
        inside = np.all((q >= 0) & (q < S), axis=1)
        qi = q[inside]
        lab = self.grid[qi[:, 0], qi[:, 1], qi[:, 2]]
        miss = lab == 255
        if miss.any():
            qm = qi[miss]
            votes = np.zeros((len(qm), 20), np.uint8)
            for d in np.stack(np.meshgrid([-1, 0, 1], [-1, 0, 1], [-1, 0, 1], indexing="ij"), -1).reshape(-1, 3):
                p = np.clip(qm + d, 0, S - 1)
                l = self.grid[p[:, 0], p[:, 1], p[:, 2]]
                l = np.where(l > 18, 19, l)
                votes[np.arange(len(qm)), l] += 1
            votes[:, 19] = 0
            best = votes.argmax(1)
            lab[miss] = np.where(votes.max(1) > 0, best, 255)
        out[inside] = lab
        return out


def photo_votes(root, xyz, every=2, reach=45.0, log=print):
    """per splat, votes of the perception labels (masks/semantic: Cityscapes train ids from the Vistas head) of the
    keyframes that see it: every splat projected into every `every`-th keyframe of every lens within `reach` m,
    voting where it is not behind the keyframe's depth map (lenient: DA-V2 depth) and the pixel is a static class
    or sky. (N, 11) uint16, columns = classes 0..10."""
    import cv2
    from pipeline.common import rig as crig
    root = Path(root)
    R = crig.load_rig(root / "calib/rig.json")
    traj = crig.Trajectory(root / "poses/ego.npz")
    kf = json.loads((root / "depth/keyframes.json").read_text())["frames"]
    votes = np.zeros((len(xyz), 11), np.uint16)
    cell = 10.0
    key = np.floor(xyz[:, :2] / cell).astype(np.int64)
    order = np.lexsort((key[:, 1], key[:, 0]))
    uk, start, cnt = np.unique(key[order], axis=0, return_index=True, return_counts=True)
    cells = {(int(k[0]), int(k[1])): order[a:a + c] for k, a, c in zip(uk, start, cnt)}
    nv, t0 = 0, time.time()
    for cam, frames in kf.items():
        if cam not in R:
            continue
        C = R[cam]
        for e in frames[::every]:
            n = int(e["n"])
            pm, pd = root / "masks/semantic" / cam / f"{n:06d}.png", root / "depth" / cam / f"{n:06d}.npy"
            if not pm.exists() or not pd.exists():
                continue
            T = crig.T_world_cam(C, float(e["t"]), None, traj)
            o = T[:3, 3]
            c0 = np.floor((o[:2] - reach) / cell).astype(int)
            c1 = np.floor((o[:2] + reach) / cell).astype(int)
            idx = [cells[(i, j)] for i in range(c0[0], c1[0] + 1) for j in range(c0[1], c1[1] + 1) if (i, j) in cells]
            if not idx:
                continue
            idx = np.concatenate(idx)
            Xc = (xyz[idx] - o) @ T[:3, :3]
            near = (Xc[:, 2] > 0.3) & (np.einsum("ij,ij->i", Xc, Xc) < reach * reach)
            idx, Xc = idx[near], Xc[near]
            uv, ok = C.project(Xc)
            sem = cv2.imread(str(pm), cv2.IMREAD_UNCHANGED)
            dep = np.load(pd)
            H, W = sem.shape
            px = np.clip((np.nan_to_num(uv[:, 0]) * W / C.width).astype(int), 0, W - 1)
            py = np.clip((np.nan_to_num(uv[:, 1]) * H / C.height).astype(int), 0, H - 1)
            d = dep[py, px].astype(np.float32)
            lab = sem[py, px]
            vis = ok & (lab <= 10) & (((Xc[:, 2] < d * 1.2 + 0.6) & (d > 0)) | (lab == 10))
            np.add.at(votes, (idx[vis], lab[vis].astype(np.int64)), 1)
            nv += 1
    log(f"  photo labels: {nv} views ({time.time() - t0:.0f} s)")
    return votes


def ground_z(root, xy):
    """the drive's ground height at the nearest trajectory point (the ego frame's origin is on the road)"""
    from scipy.spatial import cKDTree
    e = np.load(Path(root) / "poses/ego.npz")
    P = e["T_world_ego"][:, :3, 3]
    d, i = cKDTree(P[:, :2]).query(xy, k=1)
    return P[i, 2], d


# ------------------------------------------------------------------ main
def classify_tiles(root, scene, vox, photo=True, log=print):
    m = json.loads((scene / "map.json").read_text())
    pts, cols, ops = [], [], []
    stats = dict(tiles=0, splats=0, photo=0, labelled=0, heuristic=0, crown=0)
    tiles = []
    for t in m["tiles"]:
        f = scene / t["file"]
        if not f.is_file() or f.suffix != ".ply":
            continue
        data, comments = read_ply(f)
        if len(data):
            tiles.append((f, data, comments))
    if not tiles:
        return None, stats
    allxyz = np.concatenate([np.stack([d["x"], d["y"], d["z"]], 1).astype(np.float64) for _, d, _ in tiles])
    V = photo_votes(root, allxyz, log=log) if photo else None
    off = 0
    for f, data, comments in tiles:
        xyz = np.stack([data["x"], data["y"], data["z"]], 1).astype(np.float64)
        lab = vox.label(xyz) if vox is not None else np.full(len(xyz), 255, np.uint8)
        if V is not None:
            v = V[off:off + len(xyz)].astype(np.float32)
            tot = v.sum(1)
            best = v.argmax(1)
            # the photographs' majority where at least 2 views agree (sky votes mean a floater: left to the voxels /
            # the heuristic)
            sure = (tot >= 2) & (v.max(1) >= 0.5 * tot) & (best != 10)
            lab = np.where(sure, best, lab).astype(np.uint8)
            stats["photo"] += int(sure.sum())
        off += len(xyz)
        rgb = np.clip(0.5 + SH_C0 * np.stack([data["f_dc_0"], data["f_dc_1"], data["f_dc_2"]], 1), 0, 1)
        gz, dpath = ground_z(root, xyz[:, :2])
        h = xyz[:, 2] - gz
        green = (rgb[:, 1] > rgb[:, 0] * 1.02) & (rgb[:, 1] > rgb[:, 2] * 1.02)
        heur = (lab == 255) & green & (h > VEG_H)
        cls = np.where(lab == 255, -1.0, lab.astype(np.float32)).astype(np.float32)
        cls[heur] = VEG
        near = dpath < IMPOSTOR_R
        crown = (cls == VEG) & (h > VEG_H) & near
        fade = crown | ((cls < 0) & (h > FLOATER_H) & near)
        write_ply(f, with_fields(data, {"class": cls, "canopy": fade.astype(np.float32)}), comments)
        op = 1 / (1 + np.exp(-data["opacity"].astype(np.float64)))
        sel = crown & (op > 0.15)
        pts.append(np.c_[xyz[sel], h[sel]])
        cols.append(rgb[sel])
        ops.append(op[sel])
        stats["tiles"] += 1
        stats["splats"] += len(data)
        stats["labelled"] += int((lab != 255).sum())
        stats["heuristic"] += int(heur.sum())
        stats["crown"] += int(crown.sum())
    log(f"  classified {stats['splats']} splats in {stats['tiles']} tiles: {stats['photo']} by the photographs' "
        f"labels, {stats['labelled']} labelled in all, "
        f"{stats['heuristic']} by colour/height, {stats['crown']} crown")
    if not pts:
        return None, stats
    return (np.concatenate(pts), np.concatenate(cols), np.concatenate(ops)), stats


def build_canopy(P, C, O, cell=CELL):
    """height field + colour + coverage over the crown splats' footprint"""
    from scipy import ndimage as ndi
    x0, y0 = np.floor(P[:, :2].min(0) / cell) * cell - 2 * cell
    nx = int(np.ceil((P[:, 0].max() - x0) / cell)) + 3
    ny = int(np.ceil((P[:, 1].max() - y0) / cell)) + 3
    ix = ((P[:, 0] - x0) / cell).astype(np.int64)
    iy = ((P[:, 1] - y0) / cell).astype(np.int64)
    k = iy * nx + ix
    n = nx * ny
    # upper foliage dominates the colour, and so do saturated, darker splats: the pale grey ones are leaves seen
    # against the sky (the sky's colour blended in), which is not what a crown looks like from above
    mx, mn = C.max(1), C.min(1)
    sat = (mx - mn) / np.maximum(mx, 1e-3)
    lum = C @ np.array([0.3, 0.59, 0.11])
    w = O * (0.4 + P[:, 3] / max(1.0, np.percentile(P[:, 3], 95))) * (0.2 + 2.0 * sat) * np.clip(1.25 - lum, 0.2, 1)
    wsum = np.bincount(k, w, n)
    col = np.stack([np.bincount(k, w * C[:, c], n) for c in range(3)], 1)
    cnt = np.bincount(k, O, n)
    # crown top: a high percentile of z per cell (sort by cell then z; take the 90th)
    order = np.lexsort((P[:, 2], k))
    ks, zs = k[order], P[order, 2]
    starts = np.r_[0, np.flatnonzero(np.diff(ks)) + 1]
    ends = np.r_[starts[1:], len(ks)]
    top = np.full(n, np.nan)
    top[ks[starts]] = zs[starts + ((ends - starts - 1) * 0.9).astype(np.int64)]
    top = top.reshape(ny, nx)
    occ = (cnt.reshape(ny, nx) > 1.0)
    # footprint: close small gaps between splats, drop specks (< MIN_CROWN)
    occ = ndi.binary_closing(occ, np.ones((3, 3)), iterations=2) | occ
    occ = ndi.binary_fill_holes(occ)
    lab, nl = ndi.label(occ)
    if nl:
        sizes = ndi.sum(occ, lab, np.arange(1, nl + 1))
        occ &= np.isin(lab, 1 + np.flatnonzero(sizes * cell * cell >= MIN_CROWN))
    # fill top / colour inside the footprint from the neighbours (normalised Gaussian)
    have = ~np.isnan(top)
    sig = 0.9 / cell
    nz = ndi.gaussian_filter(np.where(have, top, 0.0), sig)
    dz = ndi.gaussian_filter(have.astype(float), sig)
    top_f = np.where(dz > 1e-3, nz / np.maximum(dz, 1e-3), np.nan)
    # rounded towards the footprint's edge: a dome over the distance to the edge (radius ~ 2.5 m)
    dist = ndi.distance_transform_edt(occ) * cell
    base = np.nanmin(top_f[occ]) if occ.any() else 0.0
    dome = np.sqrt(np.clip(dist / 2.5, 0, 1) * (2 - np.clip(dist / 2.5, 0, 1)))
    zmin = np.where(occ, top_f - (1 - dome) * np.minimum(2.0, 0.45 * (top_f - base + 1.5)), np.nan)
    wsum2 = wsum.reshape(ny, nx)
    cc = col.reshape(ny, nx, 3)
    hv = wsum2 > 0
    sc = 0.8 / cell
    num = np.stack([ndi.gaussian_filter(cc[..., c], sc) for c in range(3)], -1)
    den = ndi.gaussian_filter(wsum2, sc)[..., None]
    smooth = num / np.maximum(den, 1e-6)
    raw = cc / np.maximum(wsum2[..., None], 1e-6)
    colour = np.where(hv[..., None], 0.55 * raw + 0.45 * smooth, smooth)
    alpha = np.clip(ndi.gaussian_filter(occ.astype(float), 0.6 / cell) * 1.6 - 0.3, 0, 1) * occ
    alpha = np.maximum(alpha, ndi.gaussian_filter(occ.astype(float), 0.5 / cell) * 0.9)
    return dict(x0=float(x0), y0=float(y0), nx=nx, ny=ny, cell=cell, top=zmin, colour=colour, alpha=alpha, occ=occ)


def write_canopy(scene, cv, stats):
    import cv2
    out = scene / "semantics"
    out.mkdir(parents=True, exist_ok=True)
    occ, top = cv["occ"], cv["top"]
    valid = cv["alpha"] > 0.004
    z0 = float(np.nanmin(np.where(valid, np.nan_to_num(top, nan=np.inf), np.inf))) if valid.any() else 0.0
    # cells in the soft rim (outside the footprint) take the nearest footprint height
    from scipy import ndimage as ndi
    if occ.any():
        _, (iy, ix) = ndi.distance_transform_edt(~occ, return_indices=True)
        top = np.where(occ, top, top[iy, ix])
    hc = np.where(valid, np.clip(np.round((np.nan_to_num(top, nan=z0) - z0) * 100) + 1, 1, 65535), 0).astype("<u2")
    (out / "canopy.bin").write_bytes(hc.tobytes())
    rgba = np.zeros((cv["ny"], cv["nx"], 4), np.uint8)
    rgba[..., :3] = np.clip(np.nan_to_num(cv["colour"]) * 255 + 0.5, 0, 255)
    rgba[..., 3] = np.clip(cv["alpha"] * 255 + 0.5, 0, 255)
    rgba[~valid] = 0
    cv2.imwrite(str(out / "canopy.png"), cv2.cvtColor(rgba, cv2.COLOR_RGBA2BGRA))
    lab, nl = ndi.label(occ)
    doc = {"format": "dashsplat-canopy", "version": 1, "predicted": True,
           "note": "tree crowns as seen from above: never observed (no camera looks down on a crown); a height field "
                   "built from the crown splats' own colours and extents (pipeline/lite/canopy.py)",
           "x0": cv["x0"], "y0": cv["y0"], "nx": cv["nx"], "ny": cv["ny"], "cell": cv["cell"], "z0": round(z0, 3),
           "height": "canopy.bin", "colour": "canopy.png", "veg_h": VEG_H, "crowns": int(nl),
           "area_m2": round(float(occ.sum()) * cv["cell"] ** 2, 1), "splats": stats}
    (out / "canopy.json").write_text(json.dumps(doc, indent=1))
    return doc


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", required=True, type=Path)
    ap.add_argument("--scene", required=True, type=Path)
    ap.add_argument("--cell", type=float, default=CELL)
    ap.add_argument("--no-photo", action="store_true", help="voxel labels + heuristic only (no keyframe projection)")
    a = ap.parse_args(argv)
    t0 = time.time()
    vpath = a.root / "maps/semantics/voxels.npz"
    vox = Voxels(vpath) if vpath.is_file() else None
    if vox is None:
        print(f"  no {vpath}: colour/height heuristic only")
    res, stats = classify_tiles(a.root, a.scene, vox, photo=not a.no_photo)
    if res is None:
        print("  no crown splats: no canopy written")
        return 0
    cv = build_canopy(*res, cell=a.cell)
    doc = write_canopy(a.scene, cv, stats)
    print(f"  canopy: {doc['crowns']} crowns, {doc['area_m2']} m2, {doc['nx']}x{doc['ny']} cells "
          f"({time.time() - t0:.0f} s)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
