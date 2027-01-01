"""Coordinate conversion and PLY field mapping of pipeline/scene/export_std.py."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from pipeline.scene import export_std as E  # noqa: E402


def test_axes():
    p = E.enu_to_gltf([[1, 0, 0], [0, 1, 0], [0, 0, 1]])
    assert np.allclose(p, [[1, 0, 0], [0, 0, -1], [0, 1, 0]])  # east -> +x, north -> -z, up -> +y
    assert abs(np.linalg.det(E.C) - 1) < 1e-12


def test_rotation_conjugation_and_quat_roundtrip():
    R = E.body_rotation(0.7, 0.1, -0.2)
    Rg = E.rot_enu_to_gltf(R)
    v = np.array([0.3, -2.0, 1.1])
    assert np.allclose(E.enu_to_gltf(R @ v), Rg @ E.enu_to_gltf(v))
    q = E.mat_to_quat(Rg)
    assert np.allclose(E.quat_to_mat(q), Rg, atol=1e-9)
    # yaw about ENU z is a rotation about glTF +Y
    q = E.mat_to_quat(E.rot_enu_to_gltf(E.rot_z(0.5)))
    assert np.allclose(q, [0, np.sin(0.25), 0, np.cos(0.25)], atol=1e-9)
    # a car heading east-by-90deg (north) points to -z in glTF
    fwd = E.rot_enu_to_gltf(E.rot_z(np.pi / 2)) @ [1, 0, 0]
    assert np.allclose(fwd, [0, 0, -1], atol=1e-9)


def test_splat_quaternion_frame():
    rng = np.random.default_rng(1)
    q = rng.normal(size=(5, 4))
    qg = E.enu_quat_to_gltf(q)  # x y z w
    for a, b in zip(q / np.linalg.norm(q, axis=1, keepdims=True), qg):
        Re = E.quat_to_mat([a[1], a[2], a[3], a[0]])
        assert np.allclose(E.quat_to_mat(b), E.C @ Re, atol=1e-9)


def _contract(n=4):
    rng = np.random.default_rng(0)
    d = {k: rng.normal(size=n).astype(np.float32) for k in
         ["x", "y", "z", "f_dc_0", "f_dc_1", "f_dc_2", "opacity", "scale_0", "scale_1", "scale_2", "rot_0", "rot_1", "rot_2", "rot_3",
          "t_birth", "t_death", "e0"]}
    return d


def test_ply_field_mapping(tmp_path):
    d = _contract()
    d["rot_0"][0] = d["rot_1"][0] = d["rot_2"][0] = d["rot_3"][0] = 0  # degenerate quaternion -> dropped
    d["x"][1] = np.nan  # non-finite -> dropped
    out = E.map_splat_fields(d)
    assert out.shape == (2, len(E.PLY_OUT))
    assert np.allclose(np.linalg.norm(out[:, 13:17], axis=1), 1, atol=1e-5)
    assert np.all(out[:, 3:6] == 0)
    assert np.allclose(out[:, 9], d["opacity"][2:])  # logit passes through unchanged
    assert np.allclose(out[:, 10:13], np.stack([d["scale_0"], d["scale_1"], d["scale_2"]], 1)[2:])
    p = tmp_path / "a.ply"
    E.write_ply(p, out)
    back = E.read_ply(p)
    assert list(back) == E.PLY_OUT and np.allclose(back["f_dc_1"], out[:, 7])


def test_missing_field_and_gltf_frame():
    d = _contract()
    out_g = E.map_splat_fields(d, "gltf")
    out_e = E.map_splat_fields(d, "enu")
    assert np.allclose(out_g[:, 0:3], E.enu_to_gltf(out_e[:, 0:3].astype(float)), atol=1e-5)
    del d["scale_1"]
    try:
        E.map_splat_fields(d)
        assert False
    except ValueError:
        pass


def test_khr_encoding():
    row = np.zeros((1, len(E.PLY_OUT)), np.float32)
    row[0, 9] = 0.0  # logit 0 -> opacity 0.5
    row[0, 10:13] = np.log([0.1, 0.2, 0.3])
    row[0, 13] = 1.0
    pos, q, s, op, sh = E.khr_arrays(row)
    assert np.allclose(op, 0.5) and np.allclose(s, [[0.1, 0.2, 0.3]], atol=1e-6)
    assert abs(np.linalg.norm(q) - 1) < 1e-6


def test_ground_tile_mesh_winding():
    rows = cols = 3
    t = dict(bounds=[0, 0, 2, 2], grid=dict(rows=rows, cols=cols, z=[0.0] * 9))
    pos, uv, idx = E.ground_tile_mesh(t)
    a, b, c = (pos[idx[:, k]] for k in range(3))
    n = np.cross(b - a, c - a)
    assert (n[:, 2] > 0).all()  # upward winding
    assert np.allclose(uv[0], [0, 0]) and np.allclose(uv[-1], [1, 1])
