"""Task T helpers on small synthetic inputs: rasteriser, curb detection, texmesh chunk round trip."""
import numpy as np

from pipeline.lite.heightfield import Path2D, clean, detect_curbs
from pipeline.lite.raster import rasterize
from pipeline.lite.texmesh import chunk_bytes, curb_mesh


def test_raster_occlusion_and_coverage():
    uv = np.array([[10, 10], [90, 10], [10, 90], [20, 20], [80, 20], [20, 80]], float)
    z = np.array([5, 5, 5, 2, 2, 2], float)
    F = np.array([[0, 1, 2], [3, 4, 5]])
    tri, dep = rasterize(uv, z, F, 100, 100)
    assert tri[30, 30] == 1 and abs(dep[30, 30] - 2) < 1e-6      # the nearer triangle wins
    assert tri[12, 85] == 0 and tri[95, 95] == -1
    area0 = (tri == 0).sum() + (tri == 1).sum()
    assert abs(area0 - 0.5 * 80 * 80) < 120


def test_curb_step_detected():
    cell = 0.05
    ys, xs = np.mgrid[:400, :200]
    x = (xs + 0.5) * cell
    h = np.where(x > 6.0, 0.15, 0.0).astype(np.float32) + np.random.default_rng(0).normal(0, 0.005, xs.shape).astype(np.float32)
    lab = np.where(x > 6.0, 1, 0).astype(np.uint8)
    P = np.stack([np.full(50, 2.0), np.linspace(0, 20, 50)], 1)
    s = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))])
    F = dict(h=h, n=np.full(h.shape, 10), spread=np.full(h.shape, 0.01, np.float32), label=lab, cell=cell,
             origin=np.zeros(2), path=Path2D(np.c_[P, np.zeros(50)], s))
    hc, lc, _ = clean(F)
    lines, st = detect_curbs(hc, lc, F)
    assert len(lines) >= 1
    L = max(lines, key=lambda L: len(L["points"]))
    assert abs(np.median(L["h_top"] - L["h_road"]) - 0.15) < 0.03
    assert abs(np.median(L["points"][:, 0]) - 6.0) < 0.15
    cj = {"lines": [{"points": [[*p, r] for p, r in zip(L["points"], L["h_road"])], "top": list(L["h_top"]),
                     "toward_top": list(map(list, L["toward_top"])), "curb": True}]}
    Pm, Fm, Km = curb_mesh(cj)
    assert len(Fm) == 4 * (len(L["points"]) - 1) and set(Km) == {1, 2}
    b = chunk_bytes(Pm.astype(np.float32), np.zeros((len(Pm), 2)), Km, Fm, np.ones(len(Pm), np.uint8))
    V = len(Pm)
    assert len(b) == 21 * V + (-V) % 4 + 12 * len(Fm)
