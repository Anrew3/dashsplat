"""pipeline/lite/loop.py: probe poses, ground hits, improvers, pseudo-view weights, gate, build wiring (no GPU)."""
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from pipeline.lite import loop as L
from pipeline.lite.common import GRID


class StraightTraj:
    """ego driving along +y at 10 m/s, z = 0"""

    def T_world_ego(self, t):
        t = np.atleast_1d(np.asarray(t, float))
        T = np.tile(np.eye(4), (len(t), 1, 1))
        T[:, :3, :3] = np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1.0]])   # ego x forward = world +y
        T[:, 1, 3] = 10 * t
        return T


def test_look_at_is_a_camera_looking_at_the_target():
    T = L.look_at([0, 0, 1.5], [0, 10, 1.5])
    R = T[:3, :3]
    assert np.allclose(R.T @ R, np.eye(3), atol=1e-9) and np.isclose(np.linalg.det(R), 1)
    assert np.allclose(R[:, 2], [0, 1, 0])           # optical axis +y
    assert np.allclose(R[:, 1], [0, 0, -1])          # image down = world down
    assert np.allclose(R[:, 0], [1, 0, 0])           # image right = world right of +y heading


def test_probe_poses_offsets_and_interleaved_eval_set():
    tr = StraightTraj()
    P = L.probe_poses(tr, 0, 10, every=10)            # 100 m of path: 10 stations
    kinds = {p["kind"] for p in P}
    assert kinds == {"lane", "back", "chase", "orbit"}
    lane = [p for p in P if p["kind"] == "lane" and p["name"].endswith("@0")]
    xs = sorted(round(p["T"][0, 3], 2) for p in lane)
    assert xs == [-3.0, -1.5, 1.5, 3.0]               # left of +y is -x
    assert all(np.isclose(p["T"][2, 3], 1.5) for p in lane)
    E = L.eval_probe_poses(tr, 0, 10, every=10)
    ys_train = {round(p["T"][1, 3]) for p in P if p["kind"] == "lane"}
    ys_eval = {round(p["T"][1, 3]) for p in E if p["kind"] == "lane"}
    assert not ys_train & ys_eval                     # never the same stations


def test_ground_hits_and_rays():
    T = L.look_at([0, 0, 1.5], [0, 10, 0.0])
    K = L.probe_K()
    X, hit = L.ground_hits(T, K, 0.0)
    W, H = GRID
    assert hit[H - 1].all() and not hit[0].any()      # bottom row hits the ground, top row (above horizon) not
    assert np.allclose(X[hit][:, 2], 0, atol=1e-6)
    assert (np.linalg.norm(X[hit] - T[:3, 3], axis=1) < L.GROUND_MAX).all()


def _probe(alpha_hole=True):
    T = L.look_at([0, 0, 1.5], [0, 10, 0.0])
    K = L.probe_K()
    W, H = GRID
    X, hit = L.ground_hits(T, K, 0.0)
    alpha = np.ones((H, W), np.float32)
    if alpha_hole:
        alpha[H - 120:, 300:420] = 0                  # a hole on the road just ahead
    return dict(name="p", kind="lane", t=0.0, T=T, K=K, rgb=np.zeros((H, W, 3), np.float32), alpha=alpha,
                z=np.full((H, W), 5.0, np.float32), ground_X=X, ground_hit=hit, rays=L.rays(T, K).astype(np.float32),
                cov=np.zeros((H, W), np.float32))


class FakeReal:
    """one real view: a camera 1.5 m up at y = -2 looking down the road, photo uniformly (0.2, 0.4, 0.6)"""

    def __init__(self):
        W, H = GRID
        T = L.look_at([0, -2, 1.5], [0, 8, 0.0])
        self.views = [dict(cam="front", t=0.0, T=T, K=L.probe_K(), rgb=np.tile(np.uint8([51, 102, 153]), (H, W, 1)),
                           valid=np.ones((H, W), bool), sky=np.zeros((H, W), bool), z=np.full((H, W), np.inf, np.float16))]
        self.every = 1

    def near(self, t, dt=4.0):
        return self.views


def test_null_improver_is_the_control():
    q = _probe()
    r = L.NullImprover().improve(q, SimpleNamespace(real=FakeReal()))
    assert r["seeds"] is None and not r["conf"].any()


def test_symmetry_improver_fills_ground_holes_from_the_photos():
    q = _probe()
    r = L.SymmetryImprover(instances=None).improve(q, SimpleNamespace(real=FakeReal()))
    W, H = GRID
    hole = (q["alpha"] < 0.5) & q["ground_hit"]
    assert r["stats"]["ground_photo_px"] == hole.sum()
    assert np.allclose(r["rgb"][hole], [0.2, 0.4, 0.6], atol=0.01)
    assert np.allclose(r["conf"][hole], 0.8) and not r["conf"][~hole & (q["alpha"] >= 0.5)].any()
    s = r["seeds"]
    assert len(s["xyz"]) > 100 and s["ground"].all() and np.allclose(s["xyz"][:, 2], 0, atol=1e-6)


def test_pseudo_weight_is_zero_where_real_views_cover(tmp_path):
    q = _probe()
    q["cov"][:] = 1.0                                 # everything covered by real photos: nothing to supervise
    st, _ = L.build_pseudo(L.SymmetryImprover(), iter([q]), SimpleNamespace(real=FakeReal()), 1, tmp_path)
    assert st["w_px"] == 0
    d = np.load(tmp_path / "pseudo.npz")
    assert d["w"].max() == 0 and d["rgb"].shape == (1, GRID[1], GRID[0], 3)
    sd = np.load(tmp_path / "seeds.npz")
    assert (sd["prov"] == L.PRED).all() and (sd["round"] == 1).all()


def test_fixer_refuses_without_cuda():
    torch = pytest.importorskip("torch")
    if torch.cuda.is_available():
        pytest.skip("CUDA machine")
    with pytest.raises(RuntimeError, match="14 GB"):
        L.FixerImprover()


def test_gate():
    a = SimpleNamespace(gate_db=0.05, gate_lens_db=0.15, gate_proxy=0.0)
    lens = lambda x: {"front": {"psnr_fit": 26 + x}, "back": {"psnr_fit": 30 + x}}  # noqa: E731
    prev = dict(real=dict(all_v2={"psnr_fit": 25.6}, per_lens_v2=lens(0)), probe={"all": dict(hole_frac=0.005, sharpness=0.08)})
    good = dict(real=dict(all_v2={"psnr_fit": 25.58}, per_lens_v2=lens(-0.02)), probe={"all": dict(hole_frac=0.003, sharpness=0.081)})
    ok, g = L.gate(prev, good, a)
    assert ok and g["rel_hole"] == pytest.approx(0.4)
    worse = dict(real=dict(all_v2={"psnr_fit": 25.5}, per_lens_v2=lens(-0.1)), probe=good["probe"])
    ok, g = L.gate(prev, worse, a)
    assert not ok and "held-out" in g["reasons"][0]
    no_gain = dict(real=good["real"], probe={"all": dict(hole_frac=0.005, sharpness=0.08)})
    assert not L.gate(prev, no_gain, a)[0]


def test_export_carries_provenance(tmp_path):
    from pipeline.lite.splat_fit import export_scene
    n = 10
    arr = dict(xyz=np.c_[np.arange(n), np.zeros(n), np.zeros(n)].astype(np.float32), log_scale=np.full((n, 3), -3, np.float32),
               raw_opacity=np.zeros(n, np.float32), rgb=np.full((n, 3), 0.5, np.float32),
               quat=np.tile(np.float32([1, 0, 0, 0]), (n, 1)), prov=np.array([0] * 7 + [1, 1, 2], np.uint8),
               prov_round=np.array([0] * 7 + [1, 1, 2], np.uint8))
    export_scene(arr, tmp_path, 0, 1, 1)
    m = json.loads((tmp_path / "map.json").read_text())
    assert m["provenance"]["counts"] == {"observed": 7, "predicted": 2, "generated": 1}
    head = (tmp_path / m["tiles"][0]["file"]).read_bytes()[:600].decode(errors="ignore")
    assert "property float prov\n" in head and "property float prov_round\n" in head
    del arr["prov"], arr["prov_round"]
    export_scene(arr, tmp_path / "plain", 0, 1, 1)    # no provenance: the contract PLY as before
    m = json.loads((tmp_path / "plain/map.json").read_text())
    assert "provenance" not in m
    assert b"prov" not in (tmp_path / "plain" / m["tiles"][0]["file"]).read_bytes()[:600]


def test_build_loop_flag_adds_a_loop_step(tmp_path, monkeypatch):
    from pipeline.build import stages
    src = SimpleNamespace(kind="hf", gps=False, cams=["front"], root=tmp_path)
    ctx = stages.Ctx(src, "x", "lite", tmp_path / "rs", tmp_path / "scenes", window=(20.0, 30.0), splats=True)
    ctx.cams = lambda: ["front"]
    monkeypatch.setattr(stages, "_metalsplat", lambda c: Path("/ms"))
    assert not any("pipeline.lite.loop" in s.argv for s in stages.plan_splats(ctx).steps if s.argv)
    ctx.loop = 2
    P = stages.plan_splats(ctx)
    lp = [s for s in P.steps if s.argv and "pipeline.lite.loop" in s.argv]
    assert len(lp) == 1 and "symmetry" in lp[0].argv and P.key["loop"] == 2
    ctx.tier = "full"
    assert "fixer" in [s for s in stages.plan_splats(ctx).steps if s.argv and "pipeline.lite.loop" in s.argv][0].argv
