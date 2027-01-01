"""Shared pieces of the semantics stage: class table, file formats (N2 voxels.npz, N3 static.json) and
evaluation against a fixture's ground truth. Only numpy, OpenCV and the standard library."""
import json
import os
from pathlib import Path

import numpy as np

# Cityscapes train ids (pipeline/masks/seg.py:3-7) with a muted display palette for the viewer.
CLASSES = [
    (0, "road", "#5a5d63"), (1, "sidewalk", "#8d8f94"), (2, "building", "#c9cbcf"), (3, "wall", "#b5b8bd"),
    (4, "fence", "#7d8187"), (5, "pole", "#9fa3a8"), (6, "traffic light", "#d0a640"),
    (7, "traffic sign", "#c7c27a"), (8, "vegetation", "#7f9284"), (9, "terrain", "#8f9a86"),
    (10, "sky", "#9fb6cc"), (11, "person", "#d27a6c"), (12, "rider", "#d2906c"), (13, "car", "#6c8fd2"),
    (14, "truck", "#6c7ad2"), (15, "bus", "#7a6cd2"), (16, "train", "#906cd2"), (17, "motorcycle", "#6cb4d2"),
    (18, "bicycle", "#6cd2c6"),
]
NC = len(CLASSES)
NAMES = {i: n for i, n, _ in CLASSES}
SKY = 10
MOVABLE = tuple(range(11, 19))
DROP = (SKY,) + MOVABLE
POLE, LIGHT, SIGN = 5, 6, 7
GROUND = (0, 1, 9)


def class_table_json():
    return json.dumps([dict(id=i, name=n, color=c) for i, n, c in CLASSES])


def class_rgb():
    """(256,3) uint8 lookup of class colours; 255 and unknown ids are black."""
    lut = np.zeros((256, 3), np.uint8)
    for i, _, c in CLASSES:
        lut[i] = [int(c[k:k + 2], 16) for k in (1, 3, 5)]
    return lut


def atomic_write_bytes(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_bytes(data)
    os.replace(tmp, path)


def atomic_write_json(path, obj, indent=None):
    atomic_write_bytes(path, json.dumps(obj, indent=indent).encode())


def save_voxels(path, voxel_size, origin, ijk, label, conf, n_obs):
    """Write N2 maps/semantics/voxels.npz."""
    import io
    buf = io.BytesIO()
    np.savez_compressed(buf, voxel_size=np.float32(voxel_size), origin=np.asarray(origin, np.float32),
                        ijk=np.asarray(ijk, np.int32).reshape(-1, 3), label=np.asarray(label, np.uint8),
                        conf=np.asarray(conf, np.float16), n_obs=np.asarray(n_obs, np.uint16),
                        classes=np.array(class_table_json()))
    atomic_write_bytes(path, buf.getvalue())


def load_voxels(path):
    with np.load(path) as d:
        return dict(voxel_size=float(d["voxel_size"]), origin=d["origin"].astype(np.float64),
                    ijk=d["ijk"].astype(np.int64), label=d["label"], conf=d["conf"].astype(np.float32),
                    n_obs=d["n_obs"] if "n_obs" in d else np.ones(len(d["label"]), np.uint16))


def voxel_centres(v):
    return v["origin"] + (v["ijk"] + 0.5) * v["voxel_size"]


# ------------------------------------------------------------------------------------------------
# Evaluation against fixture truth (N6: truth/voxels_truth.npz, truth/static_truth.json)


def compare_voxels(fused, truth, tol=1):
    """Per-class precision / recall of fused voxels against truth voxels.

    A fused voxel is a true positive for class c if a truth voxel of class c lies within `tol` voxels
    (Chebyshev distance, in the fused grid); recall symmetrically. Grids may differ in origin and size:
    truth centres are re-binned into the fused grid first."""
    s = fused["voxel_size"]
    o = fused["origin"]
    tc = np.floor((voxel_centres(truth) - o) / s).astype(np.int64)
    out = {}
    offs = np.stack(np.meshgrid(*[np.arange(-tol, tol + 1)] * 3, indexing="ij"), -1).reshape(-1, 3)

    def key(a):
        a = a + (1 << 18)
        return (a[:, 0] << 38) | (a[:, 1] << 19) | a[:, 2]

    def hit(src, dst):
        """Fraction of src voxels with a dst voxel within tol."""
        if not len(src):
            return np.zeros(0, bool)
        if not len(dst):
            return np.zeros(len(src), bool)
        dk = np.unique(key(dst))
        found = np.zeros(len(src), bool)
        for d in offs:
            q = key(src + d)
            i = np.minimum(np.searchsorted(dk, q), len(dk) - 1)
            found |= dk[i] == q
        return found

    labels = sorted(set(np.unique(truth["label"]).tolist()) | set(np.unique(fused["label"]).tolist()))
    tp_all = fp_all = fn_all = 0
    for c in labels:
        f = fused["ijk"][fused["label"] == c]
        t = tc[truth["label"] == c]
        pf = hit(f, t)
        rt = hit(t, f)
        out[NAMES.get(c, str(c))] = dict(fused=len(f), truth=len(t),
                                         precision=round(float(pf.mean()), 3) if len(f) else None,
                                         recall=round(float(rt.mean()), 3) if len(t) else None)
        tp_all += pf.sum()
        fp_all += (~pf).sum()
        fn_all += (~rt).sum()
    occ_p = hit(fused["ijk"], tc).mean() if len(fused["ijk"]) else 0.0
    occ_r = hit(tc, fused["ijk"]).mean() if len(tc) else 0.0
    out["_occupancy"] = dict(precision=round(float(occ_p), 3), recall=round(float(occ_r), 3))
    out["_labelled"] = dict(precision=round(float(tp_all / max(tp_all + fp_all, 1)), 3))
    return out


def masts(objs, max_arm=10.0):
    """Truth lists written as a lamp head ('traffic_light' at the head's xy) plus its post ('pole') -> the N3
    form objects.py emits: ONE traffic_light at the post base with `lamps` (head centres). A head is hung on the
    nearest post within max_arm whose top reaches the head's bottom; heads without one are kept as they are."""
    objs = [dict(o) for o in objs]
    posts = [i for i, o in enumerate(objs) if o["kind"] in ("pole", "street_light")]
    drop = set()
    for i, o in enumerate(objs):
        if o["kind"] != "traffic_light" or "lamps" in o:
            continue
        zb = o.get("z_bottom", o["z"] + o["height"] - 1.0)
        best, bd = None, max_arm
        for j in posts:
            p = objs[j]
            d = float(np.hypot(p["x"] - o["x"], p["y"] - o["y"]))
            if d <= bd and p["z"] + p["height"] >= zb:
                best, bd = j, d
        if best is None:
            continue
        p = objs[best]
        p["kind"] = "traffic_light"
        p.setdefault("lamps", []).append([o["x"], o["y"], (zb + o["z"] + o["height"]) / 2])
        drop.add(i)
    return [o for i, o in enumerate(objs) if i not in drop]


def compare_objects(found, truth, max_dist=2.0):
    """Greedy nearest matching of static objects by base xy (truth converted to one traffic_light per mast with
    `masts`). Returns matches and summary; a matched traffic light also gets head_err, the xy distance from its
    found `head` to the nearest truth lamp."""
    F = [o for o in found]
    T = masts(truth)
    pairs = []
    for i, a in enumerate(F):
        for j, b in enumerate(T):
            d = float(np.hypot(a["x"] - b["x"], a["y"] - b["y"]))
            if d < max_dist:
                pairs.append((d, i, j))
    pairs.sort()
    ui, uj, m = set(), set(), []
    for d, i, j in pairs:
        if i in ui or j in uj:
            continue
        ui.add(i)
        uj.add(j)
        r = dict(found=F[i]["id"], truth=T[j].get("id"), kind=F[i]["kind"], truth_kind=T[j]["kind"],
                 xy_err=round(d, 3), z_err=round(abs(F[i]["z"] - T[j]["z"]), 3),
                 height_err=round(F[i]["height"] - T[j]["height"], 3))
        if F[i].get("head") is not None and T[j].get("lamps"):
            r["head_err"] = round(min(float(np.hypot(F[i]["head"][0] - lx, F[i]["head"][1] - ly))
                                      for lx, ly, _ in T[j]["lamps"]), 3)
        m.append(r)
    errs = [x["xy_err"] for x in m]
    herr = [x["head_err"] for x in m if "head_err" in x]
    return dict(found=len(F), truth=len(T), matched=len(m),
                kind_correct=sum(x["kind"] == x["truth_kind"] for x in m),
                xy_err_median=round(float(np.median(errs)), 3) if errs else None,
                xy_err_max=round(float(np.max(errs)), 3) if errs else None,
                head_err_max=round(float(np.max(herr)), 3) if herr else None, matches=m)
