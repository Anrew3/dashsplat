"""TOP: atlas seam levelling, hole feather and the per-texel rank cut on small synthetic inputs."""
import json

import numpy as np
from PIL import Image

from pipeline.lite.atlas_blend import blend_views
from pipeline.lite.atlas_seams import seam_pass
from pipeline.lite.seam_eval import Mosaic, border_steps

TS, GUT = 0.04, 8
P = 256


def _tile(tid, x0, y0, colour, alpha=None):
    N = P + 2 * GUT
    rng = np.random.default_rng(abs(hash(tid)) % 1000)
    rgb = np.clip(np.array(colour, np.float32)[None, None] + rng.normal(0, 2, (N, N, 3)), 0, 255).astype(np.uint8)
    a = np.full((N, N), 255, np.uint8) if alpha is None else alpha
    rec = {"id": tid, "bounds": [x0, y0, x0 + 10.24, y0 + 10.24], "pixels": P, "gutter": GUT, "texelSize": TS,
           "texture": f"tiles/{tid}.webp", "bytes": 0, "grid": {"rows": 9, "cols": 9, "z": [0.0] * 81}}
    return rec, np.dstack([rgb, a])


def _atlas(tmp_path, alpha_b=None):
    g = tmp_path / "g"
    (g / "tiles").mkdir(parents=True)
    (g / "raw").mkdir()
    recs = []
    for (tid, x0, col, al) in (("0_0", 0.0, (100, 100, 100), None), ("1_0", 10.24, (125, 125, 125), alpha_b)):
        rec, im = _tile(tid, x0, 0.0, col, al)
        Image.fromarray(im).save(g / rec["texture"], "WEBP", lossless=True)
        Image.fromarray(im).save(g / f"raw/{tid}.png")
        recs.append(rec)
    (g / "ground.json").write_text(json.dumps({"format": "reality-ground", "version": 1, "tiles": recs}))
    return g


def test_border_step_levelled(tmp_path):
    g = _atlas(tmp_path)
    tiles = [(0, 0), (1, 0)]
    b0, _ = border_steps(Mosaic(g), tiles)
    seam_pass(g, log=lambda *_: None)
    assert not (g / "raw").exists()
    M = Mosaic(g)
    b1, _ = border_steps(M, tiles)
    assert np.median(b0) > 0.2 and np.median(b1) < 0.03
    # the middle of each tile is untouched
    rgba, _ = M.sample(np.array([2.0, 18.0]), np.array([5.0, 5.0]))
    assert abs(int(rgba[0, 0]) - 100) <= 3 and abs(int(rgba[1, 0]) - 125) <= 3


def test_hole_feathered(tmp_path):
    N = P + 2 * GUT
    a = np.full((N, N), 255, np.uint8)
    a[:, GUT + 100:GUT + 140] = 0                    # a 1.6 m wide hole across tile 1_0
    g = _atlas(tmp_path, alpha_b=a)
    seam_pass(g, log=lambda *_: None)
    M = Mosaic(g)
    xs = 10.24 + (np.arange(60, 100) + 0.5) * TS      # walking towards the hole edge at 4.0 m into the tile
    al = M.sample(xs, np.full_like(xs, 5.0))[0][:, 3].astype(int)
    assert al[0] == 255 and al[-1] < 40 and np.all(np.diff(al) <= 2)   # a ramp, not a cut


def test_rank_cut_continuous():
    """Two neighbouring tiles that keep different extra views give the same colour where those views rank low."""
    N = 16
    def item(i, s, col):
        return dict(col=np.full((N, N, 3), col, np.float32), m=np.ones((N, N), bool), s=np.full((N, N), s, np.float32),
                    ramp=np.ones((N, N), np.float32), bf=np.ones((N, N), np.float32), i=i)
    base = [item(k, -0.1 * k, 100 + k) for k in range(8)]
    extra = item(99, -3.0, 250)                      # ranks 9th: outside rank_k
    a = blend_views(base, 0.04, 0.07, 0.35, 0.2, rank_k=8)[0]
    b = blend_views(base + [extra], 0.04, 0.07, 0.35, 0.2, rank_k=8)[0]
    assert np.abs(a - b).max() < 1e-3
    # identical scores (a stopped car's frames) still blend
    tie = blend_views([item(k, 0.0, 100) for k in range(10)], 0.04, 0.07, 0.35, 0.2, rank_k=8)[0]
    assert np.allclose(tie, 100, atol=1e-2)


def test_topk_stream_matches_rank_k():
    from pipeline.lite.atlas_blend import TopKBlend
    rng = np.random.default_rng(1)
    N, V = 24, 12
    items = []
    for k in range(V):
        m = rng.random((N, N)) > 0.2
        items.append(dict(col=rng.uniform(50, 200, (N, N, 3)).astype(np.float32), m=m,
                          s=rng.normal(0, 0.5, (N, N)).astype(np.float32), ramp=np.ones((N, N), np.float32),
                          bf=np.ones((N, N), np.float32), i=k, paint=None))
    ref = blend_views(items, 0.04, 0.07, 0.35, 0.2, rank_k=8)
    st = TopKBlend(N, 8, 0.04, 0.2)
    for it in items:
        st.add(it)
    out = st.finish(0.07, 0.35)
    assert np.array_equal(ref[1], out[1])
    h = ref[1]
    # the low-pass of each view is the same; only float summation order differs
    assert np.abs(ref[0][h] - out[0][h]).max() < 0.05


def test_small_hole_filled_predicted(tmp_path):
    N = P + 2 * GUT
    a = np.full((N, N), 255, np.uint8)
    a[GUT + 120:GUT + 126, GUT + 120:GUT + 126] = 0  # a 24 cm speck inside tile 1_0
    g = _atlas(tmp_path, alpha_b=a)
    for tid in ("0_0", "1_0"):
        Image.fromarray(np.full((N, N), 255, np.uint8)).save(g / f"prov_{tid}.png")
    man = json.loads((g / "ground.json").read_text())
    for t in man["tiles"]:
        t["provenance"] = f"prov_{t['id']}.png"
    (g / "ground.json").write_text(json.dumps(man))
    seam_pass(g, log=lambda *_: None)
    x, y = 10.24 + 123 * TS, 123 * TS
    rgba, _ = Mosaic(g).sample(np.array([x]), np.array([y]))
    assert rgba[0, 3] > 240 and abs(int(rgba[0, 0]) - 125) < 6
    prov = np.asarray(Image.open(g / "prov_1_0.png"))
    assert prov[GUT + 123, GUT + 123] == 127 and prov[GUT + 50, GUT + 50] == 255
