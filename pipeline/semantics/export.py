"""Export the semantic map (N2 voxels, N3 static objects, N4 lanes) to the viewer scene format (N5).

    python -m pipeline.semantics.export --root $RS --scene <scene dir>

Reads   <root>/maps/semantics/{voxels.npz, static.json, lanes.json} (static/lanes optional: an empty
        document is written when missing)
Writes  <scene>/semantics/{semantics.json, voxels-<n>.bin, static.json, lanes.json}

N5 version 2: the voxels are split into chunks of --chunk x --chunk voxel columns (i, j); semantics.json lists
`voxel.chunks = [{origin: [x, y, z], count, file}]` and every chunk file holds `count` 8-byte little-endian
records: int16 i, int16 j, int16 k, uint8 label, uint8 conf255, relative to that chunk's origin, so voxel
centre = chunk origin + (ijk + 0.5) * size. Records are sorted by (k, j, i). Chunking lifts version 1's single
int16 index range (8.19 km at 0.25 m): a map may be any size.
"""
import argparse
import json
import shutil
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from pipeline.semantics.common import CLASSES, load_voxels, atomic_write_bytes, atomic_write_json  # noqa: E402

RECORD = np.dtype([("i", "<i2"), ("j", "<i2"), ("k", "<i2"), ("label", "u1"), ("conf", "u1")])
CHUNK = 1024           # voxel columns per chunk side (256 m at 0.25 m)
EMPTY = {"static.json": dict(format="dashsplat-static", version=1, objects=[]),
         "lanes.json": dict(format="dashsplat-lanes", version=1, lines=[])}


def pack_chunks(v, chunk=CHUNK):
    """Split the voxels into chunk x chunk voxel columns (i, j). Returns (map origin, [(chunk origin (3,),
    records, (ci, cj))]); each chunk's i, j, k are relative to its own origin (0 <= i, j < chunk, 0 <= k),
    records sorted by (k, j, i)."""
    ijk = np.asarray(v["ijk"], np.int64)
    vs = float(v["voxel_size"])
    origin = np.asarray(v["origin"], np.float64)
    if not len(ijk):
        return origin, []
    cij = ijk[:, :2] // chunk
    cid = cij[:, 0] * (1 << 31) + cij[:, 1]
    conf = np.clip(np.round(np.asarray(v["conf"], np.float32) * 255), 0, 255).astype(np.uint8)
    out = []
    order = np.argsort(cid, kind="stable")
    ucid, start = np.unique(cid[order], return_index=True)
    for a, b in zip(start, np.r_[start[1:], len(order)]):
        sel = order[a:b]
        q = ijk[sel]
        lo = np.r_[cij[sel[0]] * chunk, q[:, 2].min()]
        q = q - lo
        if q[:, 2].max() > 32767:
            raise SystemExit(f"voxel map is {q[:, 2].max() * vs:.0f} m tall: too large for int16 k")
        o = np.lexsort((q[:, 0], q[:, 1], q[:, 2]))
        rec = np.zeros(len(q), RECORD)
        rec["i"], rec["j"], rec["k"] = q[o, 0], q[o, 1], q[o, 2]
        rec["label"] = v["label"][sel][o]
        rec["conf"] = conf[sel][o]
        out.append((origin + lo * vs, rec, tuple(int(x) for x in cij[sel[0]])))
    return origin, out


def export(root, scene, chunk=CHUNK):
    src = Path(root) / "maps/semantics"
    dst = Path(scene) / "semantics"
    dst.mkdir(parents=True, exist_ok=True)
    v = load_voxels(src / "voxels.npz")
    origin, chunks = pack_chunks(v, chunk)
    for old in dst.glob("voxels*.bin"):                 # stale chunks of an earlier export
        old.unlink()
    entries = []
    for n, (corg, rec, _) in enumerate(chunks):
        name = f"voxels-{n}.bin"
        atomic_write_bytes(dst / name, rec.tobytes())
        entries.append(dict(origin=[round(float(x), 4) for x in corg], count=int(len(rec)), file=name))
    for name, empty in EMPTY.items():
        if (src / name).exists():
            shutil.copyfile(src / name, dst / (name + ".tmp"))
            (dst / (name + ".tmp")).replace(dst / name)
        else:
            atomic_write_json(dst / name, empty)
    doc = dict(format="dashsplat-semantics", version=2,
               voxel=dict(size=float(v["voxel_size"]), origin=[round(float(x), 4) for x in origin],
                          count=int(sum(e["count"] for e in entries)), chunk_columns=int(chunk), chunks=entries),
               classes=[dict(id=i, name=n, color=c) for i, n, c in CLASSES],
               lanes="lanes.json", static="static.json")
    atomic_write_json(dst / "semantics.json", doc, indent=1)
    return doc


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--root", required=True, type=Path)
    ap.add_argument("--scene", required=True, type=Path, help="viewer scene folder (semantics/ is created in it)")
    ap.add_argument("--chunk", type=int, default=CHUNK, help="voxel columns per chunk side (<= 32768)")
    a = ap.parse_args(argv)
    doc = export(a.root.resolve(), a.scene, min(a.chunk, 1 << 15))
    print(f"{doc['voxel']['count']} voxels -> {a.scene / 'semantics'}")


if __name__ == "__main__":
    main()
