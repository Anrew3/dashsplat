"""pipeline/lite/canopy.py: PLY property round trip and the crown height field."""
import numpy as np

from pipeline.lite.canopy import build_canopy, read_ply, with_fields, write_ply


def test_ply_fields_round_trip(tmp_path):
    names = ["x", "y", "z", "f_dc_0", "f_dc_1", "f_dc_2", "opacity"]
    d = np.zeros(5, dtype=[(n, "<f4") for n in names])
    d["x"] = np.arange(5)
    f = tmp_path / "t.ply"
    write_ply(f, d, ["comment test"])
    a, c = read_ply(f)
    assert c == ["comment test"] and np.allclose(a["x"], d["x"])
    write_ply(f, with_fields(a, {"class": np.full(5, 8.0), "canopy": np.ones(5)}), c)
    b, _ = read_ply(f)
    write_ply(f, with_fields(b, {"class": np.full(5, 2.0)}), c)   # idempotent: replaced, not duplicated
    b, _ = read_ply(f)
    assert b.dtype.names.count("class") == 1 and b["class"][0] == 2 and b["canopy"][0] == 1


def test_crown_is_a_dome():
    rng = np.random.default_rng(0)
    n = 20000
    r = 3.0 * np.sqrt(rng.random(n))
    a = rng.random(n) * 2 * np.pi
    x, y = 10 + r * np.cos(a), 5 + r * np.sin(a)
    z = 8 - r ** 2 / 4 + rng.normal(0, 0.1, n)
    P = np.c_[x, y, z, z]
    C = np.tile([0.2, 0.4, 0.15], (n, 1))
    cv = build_canopy(P, C, np.full(n, 0.8), cell=0.4)
    top, occ = cv["top"], cv["occ"]
    iy, ix = int((5 - cv["y0"]) / 0.4), int((10 - cv["x0"]) / 0.4)
    assert occ[iy, ix] and 2.4 ** 2 * np.pi < occ.sum() * 0.16 < 3.6 ** 2 * np.pi
    edge = top[occ].min()
    assert top[iy, ix] > edge + 1.0                         # higher in the middle than at the rim
    assert abs(cv["colour"][iy, ix, 1] - 0.4) < 0.05        # the splats' own colour
