"""Tearing metrics for a surface.json mesh (pipeline/semantics/surface.py, N7): is it walls or shards?

    .venv/bin/python -m pipeline.lite.mesh_tearing <scene>/semantics/surface.json [--layers near,near-objects]

Per class group (structures = building / wall / fence; vegetation; poles+signs) over the chosen layers: triangles,
area, connected components (shared vertex), share of the area in components smaller than 1 m2 ("shards"), open
boundary edge length per m2 of surface (a closed or large smooth sheet has little boundary; torn sheets have a lot)
and the area of the largest component. Lower shard share and boundary density = less tearing.
"""
import argparse, json, sys
from pathlib import Path

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

GROUPS = {"structures": (2, 3, 4), "vegetation": (8,), "poles_signs": (5, 6, 7)}


def load_chunk(path, V, T):
    b = path.read_bytes()
    P = np.frombuffer(b, "<f4", 3 * V, 0).reshape(V, 3)
    cls = np.frombuffer(b, np.uint8, V, 15 * V)
    F = np.frombuffer(b, "<u4", 3 * T, 16 * V).reshape(T, 3)
    return P, cls, F


def metrics(P, F):
    if len(F) == 0:
        return dict(triangles=0)
    a = 0.5 * np.linalg.norm(np.cross(P[F[:, 1]] - P[F[:, 0]], P[F[:, 2]] - P[F[:, 0]]), axis=1)
    n = len(P)
    e = np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]])
    g = coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(n, n))
    _, lab = connected_components(g, directed=False)
    comp = lab[F[:, 0]]
    carea = np.bincount(comp, a)
    es = np.sort(e, 1)
    key = es[:, 0].astype(np.int64) * n + es[:, 1]
    uk, cnt = np.unique(key, return_counts=True)
    b = uk[cnt == 1]
    bl = np.linalg.norm(P[b // n] - P[b % n], axis=1).sum()
    used = np.unique(comp)
    return dict(triangles=int(len(F)), area_m2=round(float(a.sum()), 1), components=int(len(used)),
                shard_area_share=round(float(carea[carea < 1.0].sum() / max(a.sum(), 1e-9)), 3),
                boundary_m_per_m2=round(float(bl / max(a.sum(), 1e-9)), 2),
                largest_m2=round(float(carea.max()), 1))


def run(surface_json, layers=("near", "near-objects")):
    sj = Path(surface_json)
    doc = json.loads(sj.read_text())
    out = {}
    for gname, cl in GROUPS.items():
        Ps, Fs, off = [], [], 0
        for ch in doc["chunks"]:
            if ch["layer"] not in layers:
                continue
            P, cls, F = load_chunk(sj.parent / ch["file"], ch["vertices"], ch["triangles"])
            keep = np.isin(cls[F], cl).all(1)
            F = F[keep]
            Ps.append(P + np.array(ch["origin"], np.float32))
            Fs.append(F + off)
            off += len(P)
        if Ps:
            out[gname] = metrics(np.concatenate(Ps), np.concatenate(Fs) if Fs else np.zeros((0, 3), int))
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("surface", type=Path)
    ap.add_argument("--layers", default="near,near-objects")
    a = ap.parse_args(argv)
    print(json.dumps(run(a.surface, tuple(a.layers.split(","))), indent=1))


if __name__ == "__main__":
    main()
