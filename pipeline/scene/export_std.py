"""Portable export of a dashsplat scene for Blender / Unreal / CARLA (no engine dependency).

    python -m pipeline.scene.export_std <scene dir> --out <dir> [--t0 S --t1 S] [--no-splats]
        [--clip XMIN YMIN XMAX YMAX [ZMIN ZMAX]] [--clip-path M] [--ply-frame enu|gltf] [--no-khr]
        [--ground-margin M]

Writes scene.glb (glTF 2.0: ground atlas tiles, texmesh chunks, vehicles with animation, ego rig, sky dome),
splats.ply (INRIA 3DGS layout), splats.glb (KHR_gaussian_splatting, ratified by Khronos) and README.md.
Frame: scene ENU metres (x east, y north, z up) -> glTF Y-up: (x, y, z)_gltf = (x, z, -y)_enu (det +1).
Animation time is drive time minus t0 (seconds from the start of the window).
"""
import argparse
import io
import json
import math
import struct
import sys
from pathlib import Path

import numpy as np
from PIL import Image

# ENU (x east, y north, z up) -> glTF (x right, y up, -z forward); proper rotation, det = +1
C = np.array([[1.0, 0, 0], [0, 0, 1.0], [0, -1.0, 0]])
TILE = 10.24


# ----------------------------------------------------------------------------------------------- maths
def enu_to_gltf(p):
    """(..., 3) ENU positions -> glTF Y-up."""
    p = np.asarray(p, float)
    return np.stack([p[..., 0], p[..., 2], -p[..., 1]], -1)


def rot_enu_to_gltf(R):
    """Rotation matrix(es) expressed in ENU -> the same rotation in the glTF frame (C R C^T)."""
    return C @ R @ C.T


def mat_to_quat(R):
    """Rotation matrix -> (x, y, z, w), w >= 0."""
    R = np.asarray(R, float)
    t = np.trace(R)
    if t > 0:
        s = 2 * math.sqrt(t + 1)
        q = [(R[2, 1] - R[1, 2]) / s, (R[0, 2] - R[2, 0]) / s, (R[1, 0] - R[0, 1]) / s, 0.25 * s]
    elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        s = 2 * math.sqrt(1 + R[0, 0] - R[1, 1] - R[2, 2])
        q = [0.25 * s, (R[0, 1] + R[1, 0]) / s, (R[0, 2] + R[2, 0]) / s, (R[2, 1] - R[1, 2]) / s]
    elif R[1, 1] > R[2, 2]:
        s = 2 * math.sqrt(1 + R[1, 1] - R[0, 0] - R[2, 2])
        q = [(R[0, 1] + R[1, 0]) / s, 0.25 * s, (R[1, 2] + R[2, 1]) / s, (R[0, 2] - R[2, 0]) / s]
    else:
        s = 2 * math.sqrt(1 + R[2, 2] - R[0, 0] - R[1, 1])
        q = [(R[0, 2] + R[2, 0]) / s, (R[1, 2] + R[2, 1]) / s, 0.25 * s, (R[1, 0] - R[0, 1]) / s]
    q = np.array(q)
    q /= np.linalg.norm(q)
    return q if q[3] >= 0 else -q


def quat_to_mat(q):
    x, y, z, w = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def rot_z(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])


def rot_y(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, 0, s], [0, 1.0, 0], [-s, 0, c]])


def rot_x(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[1.0, 0, 0], [0, c, -s], [0, s, c]])


def body_rotation(yaw, pitch=0.0, roll=0.0):
    """Body (x fwd, y left, z up) -> ENU, as the viewer: Rz(yaw) Ry(-pitch) Rx(roll), pitch nose-up."""
    return rot_z(yaw) @ rot_y(-pitch) @ rot_x(roll)


def enu_quat_to_gltf(q_wxyz):
    """Quaternions (w, x, y, z) [3DGS order] in ENU -> glTF-frame quaternions (x, y, z, w)."""
    q = np.asarray(q_wxyz, np.float64)
    q = q / np.maximum(np.linalg.norm(q, axis=-1, keepdims=True), 1e-12)
    # q_new = qC * q, qC the quaternion of C (a rotation of -90 deg about x)
    qc = mat_to_quat(C)  # x y z w
    cx, cy, cz, cw = qc
    w, x, y, z = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    nw = cw * w - cx * x - cy * y - cz * z
    nx = cw * x + cx * w + cy * z - cz * y
    ny = cw * y - cx * z + cy * w + cz * x
    nz = cw * z + cx * y - cy * x + cz * w
    out = np.stack([nx, ny, nz, nw], -1)
    return out


# ----------------------------------------------------------------------------------------------- PLY
PLY_OUT = ["x", "y", "z", "nx", "ny", "nz", "f_dc_0", "f_dc_1", "f_dc_2", "opacity",
           "scale_0", "scale_1", "scale_2", "rot_0", "rot_1", "rot_2", "rot_3"]


def read_ply(path):
    """Binary little-endian PLY -> dict of float32 arrays by property name (plus 'count')."""
    with open(path, "rb") as f:
        head = b""
        while not head.endswith(b"end_header\n"):
            line = f.readline()
            if not line:
                raise ValueError(f"{path}: no end_header")
            head += line
        props, n = [], 0
        for ln in head.decode("ascii").splitlines():
            p = ln.split()
            if p[:2] == ["element", "vertex"]:
                n = int(p[2])
            elif p and p[0] == "property":
                props.append((p[2], {"float": "<f4", "double": "<f8", "uchar": "u1", "int": "<i4",
                                     "uint": "<u4", "short": "<i2", "ushort": "<u2"}[p[1]]))
        if "binary_little_endian" not in head.decode("ascii"):
            raise ValueError(f"{path}: only binary_little_endian PLY is supported")
        a = np.fromfile(f, dtype=np.dtype(props), count=n)
    return {name: a[name].astype(np.float32) for name, _ in props}


def map_splat_fields(d, frame="enu"):
    """Viewer contract PLY fields -> INRIA layout (N, 17) float32 in PLY_OUT order.

    The contract is already the INRIA convention (scale log, opacity logit, rot wxyz, f_dc SH DC); this
    reorders, drops the viewer-only time fields (t_birth, t_death, e0.. ), zero-fills normals, normalises the
    quaternion, drops non-finite splats and, for frame='gltf', rotates positions and quaternions into the glTF
    Y-up frame so the PLY overlays scene.glb in importers that read raw axes."""
    need = ["x", "y", "z", "f_dc_0", "f_dc_1", "f_dc_2", "opacity", "scale_0", "scale_1", "scale_2",
            "rot_0", "rot_1", "rot_2", "rot_3"]
    miss = [k for k in need if k not in d]
    if miss:
        raise ValueError(f"PLY lacks contract fields {miss}")
    n = len(d["x"])
    out = np.zeros((n, len(PLY_OUT)), np.float32)
    for i, k in enumerate(PLY_OUT):
        if k in d:
            out[:, i] = d[k]
    q = out[:, 13:17].astype(np.float64)
    nq = np.linalg.norm(q, axis=1, keepdims=True)
    q = q / np.maximum(nq, 1e-12)
    ok = np.isfinite(out).all(1) & (nq[:, 0] > 1e-6)
    if frame == "gltf":
        out[:, 0:3] = enu_to_gltf(out[:, 0:3].astype(np.float64))
        qg = enu_quat_to_gltf(q)  # x y z w
        q = np.stack([qg[:, 3], qg[:, 0], qg[:, 1], qg[:, 2]], 1)  # back to w x y z
    out[:, 13:17] = q
    return out[ok]


def write_ply(path, arr):
    hdr = ("ply\nformat binary_little_endian 1.0\ncomment dashsplat export_std (INRIA 3DGS layout; scale log, "
           "opacity logit, rot wxyz)\nelement vertex %d\n" % len(arr)
           + "".join(f"property float {k}\n" for k in PLY_OUT) + "end_header\n")
    with open(path, "wb") as f:
        f.write(hdr.encode("ascii"))
        f.write(np.ascontiguousarray(arr, "<f4").tobytes())


# ----------------------------------------------------------------------------------------------- glTF builder
class GLB:
    def __init__(self):
        self.bin = bytearray()
        self.d = dict(asset=dict(version="2.0", generator="dashsplat pipeline.scene.export_std"),
                      scene=0, scenes=[dict(nodes=[])], nodes=[], meshes=[], materials=[], accessors=[],
                      bufferViews=[], images=[], textures=[], samplers=[], animations=[], cameras=[])
        self.d["samplers"].append(dict(magFilter=9729, minFilter=9987, wrapS=33071, wrapT=33071))

    def view(self, data, target=None):
        while len(self.bin) % 4:
            self.bin.append(0)
        bv = dict(buffer=0, byteOffset=len(self.bin), byteLength=len(data))
        if target:
            bv["target"] = target
        self.bin += data
        self.d["bufferViews"].append(bv)
        return len(self.d["bufferViews"]) - 1

    def accessor(self, arr, typ, comp, target=None, minmax=False, normalized=False):
        arr = np.ascontiguousarray(arr)
        bv = self.view(arr.tobytes(), target)
        a = dict(bufferView=bv, componentType=comp, count=int(len(arr)), type=typ)
        if normalized:
            a["normalized"] = True
        if minmax:
            a["min"] = arr.reshape(len(arr), -1).min(0).astype(float).tolist()
            a["max"] = arr.reshape(len(arr), -1).max(0).astype(float).tolist()
        self.d["accessors"].append(a)
        return len(self.d["accessors"]) - 1

    def image(self, pil, mime="image/png"):
        b = io.BytesIO()
        pil.save(b, "PNG" if mime == "image/png" else "JPEG")
        bv = self.view(b.getvalue())
        self.d["images"].append(dict(bufferView=bv, mimeType=mime))
        self.d["textures"].append(dict(sampler=0, source=len(self.d["images"]) - 1))
        return len(self.d["textures"]) - 1

    def material(self, **kw):
        self.d["materials"].append(kw)
        return len(self.d["materials"]) - 1

    def mesh(self, pos, idx, uv=None, normal=None, material=None, name=None):
        at = {"POSITION": self.accessor(pos.astype("<f4"), "VEC3", 5126, 34962, True)}
        if normal is not None:
            at["NORMAL"] = self.accessor(normal.astype("<f4"), "VEC3", 5126, 34962)
        if uv is not None:
            at["TEXCOORD_0"] = self.accessor(uv.astype("<f4"), "VEC2", 5126, 34962)
        prim = dict(attributes=at, indices=self.accessor(idx.astype("<u4").reshape(-1), "SCALAR", 5125, 34963))
        if material is not None:
            prim["material"] = material
        self.d["meshes"].append(dict(name=name, primitives=[prim]))
        return len(self.d["meshes"]) - 1

    def node(self, parent=None, **kw):
        self.d["nodes"].append({k: v for k, v in kw.items() if v is not None})
        i = len(self.d["nodes"]) - 1
        if parent is None:
            self.d["scenes"][0]["nodes"].append(i)
        else:
            self.d["nodes"][parent].setdefault("children", []).append(i)
        return i

    def save(self, path, used=()):
        d = {k: v for k, v in self.d.items() if v != []}
        if used:
            d["extensionsUsed"] = list(used)
        d["buffers"] = [dict(byteLength=len(self.bin))]
        js = json.dumps(d, separators=(",", ":")).encode()
        js += b" " * (-len(js) % 4)
        b = bytes(self.bin) + b"\0" * (-len(self.bin) % 4)
        with open(path, "wb") as f:
            f.write(struct.pack("<III", 0x46546C67, 2, 12 + 8 + len(js) + 8 + len(b)))
            f.write(struct.pack("<II", len(js), 0x4E4F534A) + js)
            f.write(struct.pack("<II", len(b), 0x004E4942) + b)


# ----------------------------------------------------------------------------------------------- scene parts
def hex_rgb(h, default=(0.5, 0.5, 0.5)):
    try:
        h = h.lstrip("#")
        return tuple(int(h[i:i + 2], 16) / 255 for i in (0, 2, 4))
    except Exception:
        return default


def srgb_to_lin(c):
    c = np.asarray(c, float)
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def ground_tile_mesh(t):
    """Vertices (ENU), uv and CCW-up triangles of one ground tile (FORMAT.md): rows south->north, cols
    west->east, each cell split SW-NE; uv v = row fraction from the image top (row 0 = south)."""
    rows, cols = t["grid"]["rows"], t["grid"]["cols"]
    z = np.array(t["grid"]["z"], float).reshape(rows, cols)
    x0, y0, x1, y1 = t["bounds"]
    xs, ys = np.linspace(x0, x1, cols), np.linspace(y0, y1, rows)
    X, Y = np.meshgrid(xs, ys)
    pos = np.stack([X, Y, z], -1).reshape(-1, 3)
    s, tt = np.meshgrid(np.linspace(0, 1, cols), np.linspace(0, 1, rows))
    uv = np.stack([s, tt], -1).reshape(-1, 2)
    i = np.arange(rows - 1)[:, None] * cols + np.arange(cols - 1)[None, :]
    sw, se, ne, nw = i, i + 1, i + 1 + cols, i + cols
    idx = np.concatenate([np.stack([sw, se, ne], -1).reshape(-1, 3), np.stack([sw, ne, nw], -1).reshape(-1, 3)])
    return pos, uv, idx


def add_ground(g, scene, tmin_xy, margin, stats):
    gj = json.loads((scene / "ground/ground.json").read_text())
    parent = g.node(name="ground")
    mat = {}
    n = 0
    for t in gj["tiles"]:
        x0, y0, x1, y1 = t["bounds"]
        if tmin_xy is not None:
            cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
            if np.min(np.hypot(tmin_xy[:, 0] - cx, tmin_xy[:, 1] - cy)) > margin + 7.3:
                continue
        im = Image.open(scene / "ground" / t["texture"]).convert("RGBA")
        gut = t.get("gutter", 0)
        p = t["pixels"]
        im = im.crop((gut, gut, gut + p, gut + p))
        if np.asarray(im)[..., 3].max() == 0:
            continue
        tex = g.image(im)
        m = g.material(name="ground_" + t["id"], pbrMetallicRoughness=dict(baseColorTexture=dict(index=tex), metallicFactor=0.0,
                                                                         roughnessFactor=0.95),
                       alphaMode="MASK", alphaCutoff=0.5, doubleSided=True)
        pos, uv, idx = ground_tile_mesh(t)
        me = g.mesh(enu_to_gltf(pos), idx, uv, material=m, name="ground_" + t["id"])
        g.node(parent, name="ground_" + t["id"], mesh=me)
        n += 1
    stats["ground_tiles"] = n


def add_texmesh(g, scene, tmin_xy, margin, stats):
    p = scene / "texmesh/texmesh.json"
    if not p.exists():
        return
    tj = json.loads(p.read_text())
    parent = g.node(name="texmesh")
    n = 0
    for c in tj["chunks"]:
        b = np.array(c["bounds"])
        if tmin_xy is not None:
            cx, cy = (b[0, 0] + b[1, 0]) / 2, (b[0, 1] + b[1, 1]) / 2
            if np.min(np.hypot(tmin_xy[:, 0] - cx, tmin_xy[:, 1] - cy)) > margin + 40:
                continue
        raw = (scene / "texmesh" / c["file"]).read_bytes()
        V, T = c["vertices"], c["triangles"]
        pos = np.frombuffer(raw, "<f4", V * 3).reshape(V, 3).astype(float) + np.array(c["origin"])
        uv = np.frombuffer(raw, "<f4", V * 2, V * 12).reshape(V, 2)
        idx = np.frombuffer(raw, "<u4", T * 3, V * 20 + V + (-V % 4)).reshape(T, 3)
        tex = g.image(Image.open(scene / "texmesh" / c["texture"]).convert("RGB"), "image/jpeg")
        m = g.material(name=c["id"], pbrMetallicRoughness=dict(baseColorTexture=dict(index=tex), metallicFactor=0.0,
                                                               roughnessFactor=0.95), doubleSided=True)
        me = g.mesh(enu_to_gltf(pos), idx, uv, material=m, name=c["id"])
        g.node(parent, name=c["id"], mesh=me)
        n += 1
    stats["texmesh_chunks"] = n


def box_mesh(L, W, H, atlas=True):
    """Box in the vehicle frame (x fwd, y left, z up, origin under the centre), per-face vertices, glTF-converted
    later. uv into the 2x2 atlas (rear|front / left|right), faces as pipeline/semantics/vehicle_tex.py face_frames."""
    z = np.array([0, 0, H])
    faces = {  # name: (origin bottom-left seen from outside, U, V, normal)
        "rear": ([-L / 2, W / 2, 0], [0, -W, 0], z, [-1, 0, 0]),
        "front": ([L / 2, -W / 2, 0], [0, W, 0], z, [1, 0, 0]),
        "left": ([L / 2, W / 2, 0], [-L, 0, 0], z, [0, 1, 0]),
        "right": ([-L / 2, -W / 2, 0], [L, 0, 0], z, [0, -1, 0]),
    }
    cell = {"rear": (0, 0), "front": (1, 0), "left": (0, 1), "right": (1, 1)}
    P, N, UV, I = [], [], [], []
    for k, (o, u, v, nrm) in faces.items():
        o, u, v = map(lambda a: np.array(a, float), (o, u, v))
        base = len(P)
        cu, cv = cell[k]
        for a, b in ((0, 0), (1, 0), (1, 1), (0, 1)):
            P.append(o + a * u + b * v)
            N.append(nrm)
            UV.append([(cu + a) / 2, (cv + 1 - b) / 2])
        I += [[base, base + 1, base + 2], [base, base + 2, base + 3]]
    # top and bottom (paint only)
    for zz, nz in ((H, 1), (0, -1)):
        base = len(P)
        pts = [[-L / 2, -W / 2, zz], [L / 2, -W / 2, zz], [L / 2, W / 2, zz], [-L / 2, W / 2, zz]]
        for q in pts:
            P.append(q)
            N.append([0, 0, nz])
            UV.append([0.5, 0.5])
        I += [[base, base + 1, base + 2], [base, base + 2, base + 3]] if nz > 0 else \
            [[base, base + 2, base + 1], [base, base + 3, base + 2]]
    return np.array(P, float), np.array(N, float), np.array(UV, float), np.array(I)


def track_keys(tr, t0, t1, t_first, t_last):
    """Resample a track to the window: key times (drive s), x, y, z, yaw (unwrapped)."""
    t = np.array(tr["t"], float)
    a, b = max(t0, t_first), min(t1, t_last)
    ts = np.unique(np.concatenate([[a], t[(t > a) & (t < b)], [b]]))
    yaw = np.unwrap(np.array(tr["yaw"], float))
    f = lambda k: np.interp(ts, t, np.array(tr[k], float))
    return ts, f("x"), f("y"), f("z"), np.interp(ts, t, yaw)


def add_vehicles(g, scene, t0, t1, stats):
    p = scene / "objects.json"
    if not p.exists():
        return
    objs = json.loads(p.read_text()).get("objects", [])
    parent = g.node(name="vehicles")
    nan = npk = 0
    for o in objs:
        if o["t_last"] < t0 or o["t_first"] > t1:
            continue
        L, W, H = o["size"]
        ts, x, y, z, yaw = track_keys(o["track"], t0, t1, o["t_first"], o["t_last"])
        if len(ts) < 1:
            continue
        pos, nrm, uv, idx = box_mesh(L, W, H)
        tex = o.get("texture")
        paint = hex_rgb((tex or {}).get("paint", "#808080"))
        pbr = dict(baseColorFactor=[*srgb_to_lin(paint).tolist(), 1.0], metallicFactor=0.2, roughnessFactor=0.6)
        if tex and (scene / tex["file"]).exists():
            at = Image.open(scene / tex["file"]).convert("RGBA")
            bg = Image.new("RGBA", at.size, tuple(int(c * 255) for c in paint) + (255,))
            at = Image.alpha_composite(bg, at).convert("RGB")
            pbr = dict(baseColorTexture=dict(index=g.image(at, "image/jpeg")), metallicFactor=0.1, roughnessFactor=0.6)
        m = g.material(name=f"vehicle_{o['id']}", pbrMetallicRoughness=pbr)
        # the mesh is built in the vehicle's own glTF-converted frame (origin under the centre)
        me = g.mesh(enu_to_gltf(pos), idx, uv, enu_to_gltf(nrm), m, f"vehicle_{o['id']}")
        name = f"vehicle_{o['id']}_{o.get('name', '').replace(' ', '_')}"
        moved = np.hypot(np.ptp(x), np.ptp(y))
        q_of = lambda yw: mat_to_quat(rot_enu_to_gltf(rot_z(yw)))
        extras = dict(id=o["id"], cls=o.get("class"), name=o.get("name"), size_lwh=[L, W, H],
                      t_first=o["t_first"], t_last=o["t_last"])
        if moved < 0.5:  # parked: static node at its median pose
            i = len(ts) // 2
            g.node(parent, name=name, mesh=me, translation=enu_to_gltf([np.median(x), np.median(y), np.median(z)]).tolist(),
                   rotation=q_of(np.median(yaw)).tolist(), extras=extras)
            npk += 1
            continue
        nd = g.node(parent, name=name, mesh=me, extras=extras,
                    translation=enu_to_gltf([x[0], y[0], z[0]]).tolist(), rotation=q_of(yaw[0]).tolist())
        tt = (ts - t0).astype("<f4")
        tr_ = enu_to_gltf(np.stack([x, y, z], -1)).astype("<f4")
        rq = np.array([q_of(w) for w in yaw], "<f4")
        # keep the quaternion hemisphere continuous so slerp takes the short way
        for k in range(1, len(rq)):
            if np.dot(rq[k], rq[k - 1]) < 0:
                rq[k] = -rq[k]
        samplers = [dict(input=g.accessor(tt, "SCALAR", 5126, minmax=True), output=g.accessor(tr_, "VEC3", 5126), interpolation="LINEAR"),
                    dict(input=g.accessor(tt, "SCALAR", 5126, minmax=True), output=g.accessor(rq, "VEC4", 5126), interpolation="LINEAR")]
        chans = [dict(sampler=0, target=dict(node=nd, path="translation")), dict(sampler=1, target=dict(node=nd, path="rotation"))]
        # visibility: scale 0 outside the life of the track (STEP)
        st, sv = [0.0], [0.0 if o["t_first"] > t0 else 1.0]
        if o["t_first"] > t0:
            st.append(o["t_first"] - t0); sv.append(1.0)
        if o["t_last"] < t1:
            st.append(o["t_last"] - t0); sv.append(0.0)
        if len(st) > 1:
            samplers.append(dict(input=g.accessor(np.array(st, "<f4"), "SCALAR", 5126, minmax=True),
                                 output=g.accessor(np.array([[v] * 3 for v in sv], "<f4"), "VEC3", 5126), interpolation="STEP"))
            chans.append(dict(sampler=2, target=dict(node=nd, path="scale")))
            g.d["nodes"][nd]["scale"] = [sv[0]] * 3
        g.d["animations"].append(dict(name=name, samplers=samplers, channels=chans))
        nan += 1
    stats["vehicles_animated"], stats["vehicles_parked"] = nan, npk


def add_ego(g, scene, t0, t1, stats):
    d = json.loads((scene / "drive.json").read_text())
    t = np.array(d["t"], float)
    k = (t >= t0) & (t <= t1)
    if k.sum() < 2:
        k = np.ones(len(t), bool)
    sel = np.where(k)[0]
    sel = sel[:: max(1, len(sel) // 600)]  # <= ~600 keys
    get = lambda n: np.array(d.get(n, [0] * len(t)), float)[sel]
    x, y, z, yaw, pit, rol = (get(n) for n in ("x", "y", "z", "yaw", "pitch", "roll"))
    yaw = np.unwrap(yaw)
    nd = g.node(name="ego", translation=enu_to_gltf([x[0], y[0], z[0]]).tolist())
    # ego node local axes = body axes converted by C: +x forward, +y up, +z right
    quats = np.array([mat_to_quat(rot_enu_to_gltf(body_rotation(a, b, c))) for a, b, c in zip(yaw, pit, rol)], "<f4")
    for i in range(1, len(quats)):
        if np.dot(quats[i], quats[i - 1]) < 0:
            quats[i] = -quats[i]
    g.d["nodes"][nd]["rotation"] = quats[0].tolist()
    for nm, pos, rot_deg in (("ego_front_camera", [1.75, 0, 1.4], 0.0), ("ego_chase_camera", [-15.5, 5.5 - 0.0, 0], -11.6)):
        g.d["cameras"].append(dict(type="perspective", name=nm, perspective=dict(yfov=math.radians(50 if "chase" in nm else 60),
                                                                           aspectRatio=16 / 9, znear=0.1, zfar=3000.0)))
        ci = len(g.d["cameras"]) - 1
        # camera looks down its -Z; ego local forward is +x -> rotate about Y by -90 deg, then pitch about camera X
        qc = mat_to_quat(rot_y(-math.pi / 2) @ rot_x(math.radians(rot_deg)))
        lp = [pos[0], pos[2] if "front" in nm else pos[1], 0.0]
        g.node(nd, name=nm, camera=ci, translation=lp, rotation=qc.tolist())
    tt = ((t[sel] - t0)).astype("<f4")
    tr = enu_to_gltf(np.stack([x, y, z], -1)).astype("<f4")
    g.d["animations"].append(dict(name="ego", samplers=[
        dict(input=g.accessor(tt, "SCALAR", 5126, minmax=True), output=g.accessor(tr, "VEC3", 5126), interpolation="LINEAR"),
        dict(input=g.accessor(tt, "SCALAR", 5126, minmax=True), output=g.accessor(quats, "VEC4", 5126), interpolation="LINEAR")],
        channels=[dict(sampler=0, target=dict(node=nd, path="translation")), dict(sampler=1, target=dict(node=nd, path="rotation"))]))
    stats["ego_keys"] = int(len(sel))
    return np.stack([x, y], -1), np.array([x[0], y[0], z[0]])


def sky_dome(radius=2000.0, nu=64, nv=32):
    """Inward-facing UV sphere (ENU), equirect uv as the viewer: u = 0.5 - az/2pi (az = atan2(y, x), centre
    column faces east), image row 0 = zenith, so v_gltf = 0.5 - el/pi."""
    az = np.linspace(-math.pi, math.pi, nu + 1)
    el = np.linspace(math.pi / 2, -math.pi / 2, nv + 1)
    A, E = np.meshgrid(az, el)
    P = np.stack([np.cos(E) * np.cos(A), np.cos(E) * np.sin(A), np.sin(E)], -1) * radius
    UV = np.stack([0.5 - A / (2 * math.pi), 0.5 - E / math.pi], -1)
    # u runs 1 -> 0 as az goes -pi -> pi, so no seam handling needed beyond duplicated column
    idx = []
    for r in range(nv):
        for c in range(nu):
            a, b = r * (nu + 1) + c, r * (nu + 1) + c + 1
            cc, d = a + nu + 1, b + nu + 1
            idx += [[a, b, d], [a, d, cc]]
    return P.reshape(-1, 3), UV.reshape(-1, 2), np.array(idx)


def add_sky(g, scene, centre, out, stats):
    p = scene / "sky.png"
    if not p.exists():
        return
    im = Image.open(p).convert("RGB")
    im.save(out / "sky_equirect.png")
    pos, uv, idx = sky_dome()
    # the sphere has +x -> az 0, outward-facing winding for az increasing / el decreasing; flip to face inward
    idx = idx[:, [0, 2, 1]]
    tex = g.image(im)
    m = g.material(name="sky", pbrMetallicRoughness=dict(baseColorTexture=dict(index=tex), metallicFactor=0.0, roughnessFactor=1.0),
                   doubleSided=True, extensions={"KHR_materials_unlit": {}})
    me = g.mesh(enu_to_gltf(pos), idx, uv, material=m, name="sky_dome")
    g.node(name="sky_dome", mesh=me, translation=enu_to_gltf(centre).tolist())
    stats["sky"] = True


# ----------------------------------------------------------------------------------------------- splats
def select_splat_tiles(scene, t0, t1):
    tiles = []
    for mp in sorted((scene / "splat").glob("*/map.json")):
        mj = json.loads(mp.read_text())
        for t in mj["tiles"]:
            if t0 is not None and (t["t_max"] <= t0 or t["t_min"] >= t1):
                continue
            tiles.append((mp.parent / t["file"], t))
    return tiles


def export_splats(scene, out, t0, t1, clip, clip_path, xy, frame, khr, stats):
    parts = []
    for f, t in select_splat_tiles(scene, t0, t1):
        d = read_ply(f)
        if t0 is not None and "t_birth" in d:
            keep = (d["t_birth"] < t1) & (d["t_death"] > t0)
            d = {k: v[keep] for k, v in d.items()}
        if len(d["x"]) == 0:
            continue
        a = map_splat_fields(d, "enu")
        parts.append(a)
    if not parts:
        stats["splats"] = 0
        return
    a = np.concatenate(parts)
    keep = np.ones(len(a), bool)
    if clip:
        lo = [clip[0], clip[1], -1e9][:3]
        hi = [clip[2], clip[3], 1e9]
        if len(clip) == 6:
            lo[2], hi[2] = clip[4], clip[5]
        keep &= ((a[:, :3] >= lo) & (a[:, :3] <= hi)).all(1)
    if clip_path and xy is not None:
        from scipy.spatial import cKDTree
        dist, _ = cKDTree(xy).query(a[:, :2])
        keep &= dist <= clip_path
    a = a[keep]
    stats["splats"] = int(len(a))
    enu = a
    if frame == "gltf":
        a = a.copy()
        a[:, 0:3] = enu_to_gltf(enu[:, 0:3].astype(np.float64))
        qg = enu_quat_to_gltf(enu[:, 13:17])
        a[:, 13:17] = np.stack([qg[:, 3], qg[:, 0], qg[:, 1], qg[:, 2]], 1)
    write_ply(out / "splats.ply", a)
    stats["splats_ply_bytes"] = (out / "splats.ply").stat().st_size
    if khr and len(enu):
        write_khr(out / "splats.glb", enu)
        stats["splats_glb_bytes"] = (out / "splats.glb").stat().st_size


def khr_arrays(enu):
    """INRIA-layout rows (ENU) -> KHR_gaussian_splatting attributes in the glTF frame (linear scale/opacity)."""
    pos = enu_to_gltf(enu[:, 0:3].astype(np.float64)).astype("<f4")
    q = enu_quat_to_gltf(enu[:, 13:17]).astype("<f4")
    scale = np.exp(enu[:, 10:13].astype(np.float64)).astype("<f4")
    op = (1 / (1 + np.exp(-enu[:, 9].astype(np.float64)))).astype("<f4")
    sh = enu[:, 6:9].astype("<f4")
    return pos, q, scale, op, sh


def write_khr(path, enu):
    g = GLB()
    pos, q, scale, op, sh = khr_arrays(enu)
    at = {"POSITION": g.accessor(pos, "VEC3", 5126, 34962, True),
          "KHR_gaussian_splatting:ROTATION": g.accessor(q, "VEC4", 5126),
          "KHR_gaussian_splatting:SCALE": g.accessor(scale, "VEC3", 5126),
          "KHR_gaussian_splatting:OPACITY": g.accessor(op, "SCALAR", 5126),
          "KHR_gaussian_splatting:SH_DEGREE_0_COEF_0": g.accessor(sh, "VEC3", 5126)}
    g.d["meshes"].append(dict(name="splats", primitives=[dict(mode=0, attributes=at, extensions={"KHR_gaussian_splatting": dict(
        kernel="ellipse", colorSpace="srgb_rec709_display", projection="perspective", sortingMethod="cameraDistance")})]))
    g.node(name="splats", mesh=0)
    for k in ("materials", "textures", "images", "samplers", "animations", "cameras"):
        g.d.pop(k)
    g.save(path, ["KHR_gaussian_splatting"])


# ----------------------------------------------------------------------------------------------- README
README = """# dashsplat scene export: {name}

Window: drive time {t0} to {t1} s{win_note}. Generated by `python -m pipeline.scene.export_std`.
No engine dependency: everything below is plain glTF 2.0 / PLY.

## Files

| file | contents |
|---|---|
| `scene.glb` | glTF 2.0: `ground` (one textured mesh per 10.24 m atlas tile, on its height grid), `texmesh` (photo curb / facade chunks), `vehicles` (boxes with photo atlases; animated, parked ones static), `ego` (animated empty with `ego_front_camera` and `ego_chase_camera` children), `sky_dome` (unlit textured sphere, radius 2 km) |
| `sky_equirect.png` | the sky panorama on its own (equirectangular, row 0 = zenith, centre column faces east) |
| `splats.ply` | standard INRIA 3DGS PLY: x y z nx ny nz f_dc_0..2 opacity (logit) scale_0..2 (log) rot_0..3 (w x y z), frame **{ply_frame}** |
| `splats.glb` | the same splats as glTF `KHR_gaussian_splatting` (ratified by Khronos; linear scale and opacity, SH degree 0, glTF frame) |

Stats: {stats}

## Coordinate frame and units

* Units are metres, time is seconds.
* The dashsplat scene frame is ENU: x east, y north, z up, origin at the drive start.
* glTF is right-handed Y-up (+Z toward the viewer, cameras look down -Z). Conversion used for **every** position in
  `scene.glb` and `splats.glb`: `(x, y, z)_gltf = (x_enu, z_enu, -y_enu)`. This is a proper rotation (det +1), so winding
  and handedness are kept. Rotations are conjugated the same way (`R_gltf = C R_enu C^T`).
* `splats.ply` is written {ply_frame_text}
* Blender's glTF importer converts Y-up to its own Z-up on import, which gives back ENU axes (x east, y north, z up).
  Unreal imports with a Y-up to Z-up and unit conversion (metres to centimetres) option; CARLA is Z-up, left-handed (Unreal), so
  mirror y (`y_carla = -y_enu` is the usual convention for ENU maps; check your OpenDRIVE origin).
* Animation time starts at 0 = drive time {t0} s. Vehicles outside their track's life are hidden by a STEP scale
  animation (scale 0). Parked vehicles (moved < 0.5 m) are static nodes.
* Ground texture colour is the camera's display-referred RGB (no grade); materials are plain base-colour PBR.
  Ground alpha (0 = unsupported) is an alpha-mask with cutoff 0.5, so unseen road is a hole, not invented.
* Vehicles are oriented boxes (catalog meshes of the viewer are procedural and not exported); their photo atlas is a 2 x 2
  grid (rear, front / left, right) composited over the measured paint colour. Unseen sides are mirrored copies (predicted).
* Not exported: the photo backdrop (`ibr.json`), semantic voxels/lanes (`semantics/`), per-splat time properties.

## Blender

1. File > Import > glTF 2.0 (`scene.glb`). Animations appear as actions (play the timeline; the window is {dur:.1f} s,
   set the scene FPS to your taste). Set the viewport clip end > 2000 m to see the sky dome, or use `sky_equirect.png` as a world texture.
2. Splats: install a 3DGS add-on (for example "3DGS Render by KIRI Engine" or "Blender-3DGS"), import `splats.ply`.
   Most add-ons read raw axes and expect Z-up ENU-like coordinates, which is the default here. If one expects glTF
   axes, re-export with `--ply-frame gltf`. The glTF importer does not read `splats.glb` unless your build supports `KHR_gaussian_splatting`.
3. The camera `ego_chase_camera` follows the car.

## Unreal Engine

* Scene: import `scene.glb` with the glTF importer / Interchange (Y-up to Z-up conversion on, scale 100 for centimetres).
* Splats: use a 3DGS plugin (for example the Luma or XScene plugins, or any `KHR_gaussian_splatting` capable loader for `splats.glb`);
  they load the PLY as is. Apply the same scale-100 / axis conversion to the splat actor as to the scene.

## CARLA

CARLA has no splat renderer. Use `scene.glb` for the road surface (ground tiles, curb meshes) and vehicle tracks
(`vehicle_*` node animations are the trajectories; sample translation/rotation keys, convert to Unreal axes), convert to
FBX with Blender, and import through the CARLA "Import map" pipeline with an OpenDRIVE you write separately. `splats.ply` is for visual reference only.

## Attribution

* Source footage: dataset `cfahlgren1/tesla-fsd-drive-5min` (Hugging Face), licensed CC BY 4.0. Credit the dataset and uploader
  when you redistribute these exports.
* Reconstruction: dashsplat (see the repository NOTICE and THIRD_PARTY.md for model and library licences).
{mapdata}"""


# ----------------------------------------------------------------------------------------------- main
def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("scene", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--t0", type=float)
    ap.add_argument("--t1", type=float)
    ap.add_argument("--no-splats", action="store_true")
    ap.add_argument("--no-khr", action="store_true", help="skip splats.glb (KHR_gaussian_splatting)")
    ap.add_argument("--clip", type=float, nargs="+", metavar="V", help="ENU box: xmin ymin xmax ymax [zmin zmax]")
    ap.add_argument("--clip-path", type=float, help="keep splats within this many metres of the ego path (in the window)")
    ap.add_argument("--ply-frame", choices=["enu", "gltf"], default="enu")
    ap.add_argument("--ground-margin", type=float, default=60.0, help="ground/curb tiles within this distance of the path (m)")
    a = ap.parse_args(argv)
    if a.clip and len(a.clip) not in (4, 6):
        ap.error("--clip takes 4 or 6 numbers")
    scene, out = a.scene, a.out
    out.mkdir(parents=True, exist_ok=True)
    dj = json.loads((scene / "drive.json").read_text())
    t0 = a.t0 if a.t0 is not None else 0.0
    t1 = a.t1 if a.t1 is not None else float(dj["duration"])
    windowed = a.t0 is not None or a.t1 is not None
    stats = {}
    g = GLB()
    xy, centre = add_ego(g, scene, t0, t1, stats)
    margin = a.ground_margin if windowed else None
    path_xy = xy if windowed else None
    add_ground(g, scene, path_xy, a.ground_margin, stats)
    add_texmesh(g, scene, path_xy, a.ground_margin, stats)
    add_vehicles(g, scene, t0, t1, stats)
    add_sky(g, scene, centre, out, stats)
    g.save(out / "scene.glb", ["KHR_materials_unlit"])
    stats["scene_glb_bytes"] = (out / "scene.glb").stat().st_size
    if not a.no_splats:
        export_splats(scene, out, t0 if windowed else None, t1, a.clip, a.clip_path, xy, a.ply_frame, not a.no_khr, stats)
    md = ""
    mdp = scene / "mapdata"
    if mdp.exists() or list(scene.glob("**/mapdata*.json")):
        md = "* Map data (OpenStreetMap contributors, ODbL; Overture Maps Foundation; USGS), see the scene's mapdata attribution list.\n"
    (out / "README.md").write_text(README.format(
        name=scene.name, t0=t0, t1=t1, win_note="" if windowed else " (whole drive)", dur=t1 - t0,
        ply_frame=a.ply_frame, stats=json.dumps(stats),
        ply_frame_text="in ENU (x east, y north, z up), the native scene frame, unrotated." if a.ply_frame == "enu" else
        "in the glTF Y-up frame (positions and quaternions rotated like scene.glb), so raw-axis importers overlay it on the glTF.",
        mapdata=md))
    print(json.dumps(stats, indent=1))
    return stats


if __name__ == "__main__":
    main()
