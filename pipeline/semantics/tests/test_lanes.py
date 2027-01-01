"""Lane extraction on a small synthetic atlas: 2x2 tiles at 2 cm, WebP + provenance PNG, gutters, height grid.

World layout (metres, tile size 10.24): road along +x between y=6 and y=14.
  solid white edge lines y=6.5 and y=13.5 (x 0..20.48, cross the tile seam at x=10.24)
  dashed yellow centre line y=10.0, dashes 3 m on / 3 m off starting x=2.5 (the dash 8.5..11.5 crosses the seam)
  stop line x=18.0 (0.4 m wide) from y=10.4 to y=13.3
  crosswalk x=3..5.6, four... three stripes 0.45 m wide at y=11.0, 11.9, 12.8
  predicted (127) block x>14, y<8; unsupported (alpha 0) y>18.
Run `python -m pytest pipeline/semantics/tests/test_lanes.py -s` from the repo root.
"""
import json
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from pipeline.semantics import lanes  # noqa: E402

TS, PIX, GUT, TILE = 0.02, 512, 8, 10.24


def paint_masks(X, Y):
    edge = (np.abs(Y - 6.5) < 0.075) | (np.abs(Y - 13.5) < 0.075)
    dash = np.zeros_like(X, bool)
    for x0 in (2.5, 8.5, 14.5):
        dash |= (X >= x0) & (X <= x0 + 3.0) & (np.abs(Y - 10.0) < 0.075)
    stop = (np.abs(X - 18.0) < 0.2) & (Y >= 10.4) & (Y <= 13.3)
    cw = np.zeros_like(X, bool)
    for yc in (11.0, 11.9, 12.8):
        cw |= (X >= 3.0) & (X <= 5.6) & (np.abs(Y - yc) < 0.225)
    return edge, dash, stop, cw


def make_atlas(root: Path, seed=1):
    rng = np.random.default_rng(seed)
    (root / "ground").mkdir(parents=True, exist_ok=True)
    tiles = []
    for ty in range(2):
        for tx in range(2):
            n = PIX + 2 * GUT
            i = np.arange(n) + 0.5 - GUT
            X = tx * TILE + TS * i[None, :] + np.zeros((n, 1))
            Y = ty * TILE + TS * i[:, None] + np.zeros((1, n))
            road = (Y > 6.0) & (Y < 14.0)
            img = np.where(road[..., None], np.array([72, 74, 78]), np.array([96, 118, 70])).astype(np.float32)
            # asphalt / grass texture
            img += rng.normal(0, 5, img.shape[:2])[..., None]
            img += cv2.GaussianBlur(rng.normal(0, 14, img.shape[:2]).astype(np.float32), (0, 0), 6)[..., None] * 0.6
            edge, dash, stop, cw = paint_masks(X, Y)
            white = (edge | stop | cw)
            col = np.zeros(img.shape, np.float32)
            wm = cv2.GaussianBlur(white.astype(np.float32), (0, 0), 1.0)[..., None]
            ym = cv2.GaussianBlur(dash.astype(np.float32), (0, 0), 1.0)[..., None]
            img = img * (1 - wm) + np.array([215, 215, 210]) * wm
            img = img * (1 - ym) + np.array([225, 185, 40]) * ym
            # speckle (small bright blobs, must be rejected)
            for _ in range(60):
                cy, cx = rng.integers(0, n, 2)
                if road[cy, cx]:
                    cv2.circle(img, (int(cx), int(cy)), int(rng.integers(1, 3)), (200, 200, 200), -1)
            img = np.clip(img + rng.normal(0, 4, img.shape), 0, 255).astype(np.uint8)
            alpha = np.where(Y < 18.0, 255, 0).astype(np.uint8)
            prov = np.where(alpha > 0, 255, 0).astype(np.uint8)
            prov[(X > 14.0) & (Y < 8.0) & (alpha > 0)] = 127
            rgba = np.dstack([img * (alpha[..., None] > 0), alpha])
            name = f"{tx}_{ty}"
            Image.fromarray(rgba, "RGBA").save(root / "ground" / f"t{name}.webp", quality=95, alpha_quality=100)
            Image.fromarray(prov, "L").save(root / "ground" / f"t{name}.prov.png")
            xs = np.linspace(tx * TILE, (tx + 1) * TILE, 9)
            ys = np.linspace(ty * TILE, (ty + 1) * TILE, 9)
            z = (0.02 * xs[None, :] + 0.01 * ys[:, None] + 0.3 + 0.0 * xs[None, :]).ravel()
            tiles.append(dict(id=name, bounds=[tx * TILE, ty * TILE, (tx + 1) * TILE, (ty + 1) * TILE], texelSize=TS,
                              pixels=PIX, gutter=GUT, texture=f"t{name}.webp", provenance=f"t{name}.prov.png",
                              grid=dict(cols=9, rows=9, z=[float(v) for v in z])))
    man = dict(format="reality-ground", version=1, colour="camera-rgb-code", provenance=True, tiles=tiles)
    (root / "ground" / "ground.json").write_text(json.dumps(man))
    return root / "ground" / "ground.json"


def truth_lines():
    def L(kind, pts, color="white"):
        return dict(kind=kind, color=color, points=[[x, y, 0] for x, y in pts])
    out = [L("lane_solid", [(0, 6.5), (20.48, 6.5)]), L("lane_solid", [(0, 13.5), (20.48, 13.5)]),
           L("stop_line", [(18.0, 10.4), (18.0, 13.3)])]
    out.append(L("lane_dashed", [(2.5, 10.0), (5.5, 10.0), (8.5, 10.0), (11.5, 10.0), (14.5, 10.0), (17.5, 10.0)], "yellow"))
    out.append(L("crosswalk", [(3.0, 10.775), (5.6, 10.775), (5.6, 13.025), (3.0, 13.025), (3.0, 10.775)]))
    out += [L("road_edge", [(0, 6.0), (20.48, 6.0)]), L("road_edge", [(0, 14.0), (20.48, 14.0)])]
    return dict(lines=out)


def run(tmp_path):
    gj = make_atlas(tmp_path)
    mos = lanes.load_mosaic(gj)
    res = lanes.extract(mos)
    return gj, mos, res


def test_mapping_and_height(tmp_path):
    gj, mos, _ = run(tmp_path)
    # texel (col,row) centre world mapping, interior only
    assert abs(mos.x0) < 1e-9 and abs(mos.y0) < 1e-9
    w = mos.to_world([[0, 0], [511, 0]])
    assert np.allclose(w[0], [0.02 * 2 / 2 * 2, 0.02 * 2], atol=1e-6) or np.allclose(w[0], [0.02, 0.02], atol=1e-6)
    # 4 cm mosaic: pixel (250, 160) -> (10.02, 6.42)
    assert np.allclose(mos.to_world([250, 160]), [10.02, 6.42])
    # height grid is linear -> exact
    assert abs(lanes.surface_z(mos, 12.3, 4.7) - (0.02 * 12.3 + 0.01 * 4.7 + 0.3)) < 1e-6


def test_extraction_quality(tmp_path):
    gj, mos, res = run(tmp_path)
    kinds = [l["kind"] for l in res["lines"]]
    print(kinds)
    ev = lanes.evaluate(res, truth_lines(), mos, tol=0.15)
    print(json.dumps(ev, indent=1))
    lanes.render_preview(mos, res, tmp_path / "overlay.png", truth_lines())
    out = Path(__file__).resolve().parents[1] / "report" / "lanes-synthetic.png"
    lanes.render_preview(mos, res, out, truth_lines(), max_dim=1400)
    assert ev["all"]["recall_observed"] >= 0.9
    assert ev["all"]["precision"] >= 0.9
    assert kinds.count("lane_dashed") == 1          # three dashes (one crossing the tile seam) merge into one line
    assert kinds.count("stop_line") == 1
    assert kinds.count("crosswalk") == 1
    d = next(l for l in res["lines"] if l["kind"] == "lane_dashed")
    assert d["color"] == "yellow"
    xs = [p[0] for p in d["points"]]
    assert min(xs) < 2.7 and max(xs) > 17.2          # all three dashes in one polyline
    # the dash that straddles x=10.24 is one continuous piece: no point of the line lies off y=10 by > 8 cm
    assert max(abs(p[1] - 10.0) for p in d["points"]) < 0.08
    # z from the height grid
    p = d["points"][0]
    assert abs(p[2] - (0.02 * p[0] + 0.01 * p[1] + 0.3)) < 0.02
    # the south edge line is observed only for x < 14: nothing is extracted inside the predicted block
    south = [l for l in res["lines"] if l["kind"] == "lane_solid" and np.mean([q[1] for q in l["points"]]) < 10]
    assert south and max(q[0] for q in south[0]["points"]) < 14.3 and south[0]["observed_frac"] > 0.95
    north = [l for l in res["lines"] if l["kind"] == "lane_solid" and np.mean([q[1] for q in l["points"]]) > 10]
    assert north and max(q[0] for q in north[0]["points"]) > 20.0      # crosses the tile seam at x=10.24 unbroken
    assert len([l for l in res["lines"] if l["kind"] == "lane_solid"]) == 2


def test_dashes_3m_paint_9m_gap(tmp_path, monkeypatch):
    """The common 3 m paint / 9 m gap pattern merges into one lane_dashed line (gap limit 12.5 m)."""
    base = paint_masks

    def masks_9m_gap(X, Y):
        edge, _, stop, cw = base(X, Y)
        dash = np.zeros_like(X, bool)
        for x0 in (0.3, 12.3):                       # dashes 0.3-3.3 and 12.3-15.3: a 9 m gap
            dash |= (X >= x0) & (X <= x0 + 3.0) & (np.abs(Y - 10.0) < 0.075)
        return edge, dash, stop, cw

    monkeypatch.setitem(globals(), "paint_masks", masks_9m_gap)
    _, mos, res = run(tmp_path)
    dashed = [l for l in res["lines"] if l["kind"] == "lane_dashed"]
    assert len(dashed) == 1, [l["kind"] for l in res["lines"]]
    xs = [p[0] for p in dashed[0]["points"]]
    assert min(xs) < 0.6 and max(xs) > 15.0
