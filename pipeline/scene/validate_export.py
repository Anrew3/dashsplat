"""Validate an export_std directory: python -m pipeline.scene.validate_export <export dir>

Loads scene.glb with pygltflib and checks accessors/bounds/animation/indices by hand; reads splats.ply back
and checks the INRIA fields (finite, unit quaternions); checks splats.glb's KHR_gaussian_splatting attributes."""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from pipeline.scene.export_std import read_ply  # noqa: E402


def check_glb(path, khr=False):
    from pygltflib import GLTF2
    g = GLTF2().load_binary(str(path))
    blob = g.binary_blob()
    msgs = []
    for i, a in enumerate(g.accessors):
        bv = g.bufferViews[a.bufferView]
        if (a.byteOffset or 0) + bv.byteOffset > len(blob):
            msgs.append(f"accessor {i} out of buffer")
        if a.componentType == 5126:
            n = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4}[a.type]
            arr = np.frombuffer(blob, "<f4", a.count * n, bv.byteOffset + (a.byteOffset or 0))
            if not np.isfinite(arr).all():
                msgs.append(f"accessor {i} non-finite")
    for m in g.meshes:
        for p in m.primitives:
            if p.indices is not None:
                a = g.accessors[p.indices]
                bv = g.bufferViews[a.bufferView]
                idx = np.frombuffer(blob, "<u4", a.count, bv.byteOffset)
                if a.count % 3 or idx.max() >= g.accessors[p.attributes.POSITION].count:
                    msgs.append(f"mesh {m.name}: bad indices")
    for an in g.animations:
        for s in an.samplers:
            if g.accessors[s.input].count != g.accessors[s.output].count:
                msgs.append(f"animation {an.name}: sampler count mismatch")
    for n in g.nodes:
        if n.rotation and abs(np.linalg.norm(n.rotation) - 1) > 1e-3:
            msgs.append(f"node {n.name}: non-unit quaternion")
    info = dict(nodes=len(g.nodes), meshes=len(g.meshes), materials=len(g.materials), textures=len(g.textures),
                animations=len(g.animations), cameras=len(g.cameras), accessors=len(g.accessors))
    return info, msgs


def check_ply(path):
    d = read_ply(path)
    n = len(d["x"])
    need = ["x", "y", "z", "f_dc_0", "f_dc_1", "f_dc_2", "opacity", "scale_0", "scale_1", "scale_2", "rot_0", "rot_1", "rot_2", "rot_3"]
    msgs = [f"missing {k}" for k in need if k not in d]
    if not msgs:
        q = np.stack([d[f"rot_{i}"] for i in range(4)], 1)
        if abs(np.linalg.norm(q, axis=1) - 1).max() > 1e-3:
            msgs.append("quaternions not unit")
        if not all(np.isfinite(d[k]).all() for k in need):
            msgs.append("non-finite values")
    return dict(count=n, bbox_min=[float(d["x"].min()), float(d["y"].min()), float(d["z"].min())],
                bbox_max=[float(d["x"].max()), float(d["y"].max()), float(d["z"].max())],
                opacity_range=[float(d["opacity"].min()), float(d["opacity"].max())],
                scale_range=[float(d["scale_0"].min()), float(d["scale_0"].max())]), msgs


def main(argv):
    root = Path(argv[1])
    bad = False
    info, m = check_glb(root / "scene.glb")
    print("scene.glb", info, m or "OK")
    bad |= bool(m)
    if (root / "splats.ply").exists():
        info, m = check_ply(root / "splats.ply")
        print("splats.ply", info, m or "OK")
        bad |= bool(m)
    if (root / "splats.glb").exists():
        from pygltflib import GLTF2
        g = GLTF2().load_binary(str(root / "splats.glb"))
        at = g.meshes[0].primitives[0].attributes
        ex = {k: v for k, v in vars(at).items() if ":" in k and v is not None}
        ok = "KHR_gaussian_splatting" in (g.extensionsUsed or []) and len(ex) >= 4
        print("splats.glb", dict(points=g.accessors[at.POSITION].count, khr_attrs=sorted(ex)), "OK" if ok else "BAD")
        bad |= not ok
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
