#!/usr/bin/env python3
"""Road-only variant of a ground atlas (ATLAS-REG): `ground/ground-road.json` + `ground/road/<tile>.webp`.

    atlas_roadmask.py --ground $SCENE/ground --heights $RS/work-texture/heightfield.npz [--grow 0.25] [--feather 0.15]

On held-out views the photo atlas beats / matches the splats on the road seen by the pillars but loses 2-4 dB on sidewalk,
verge and grass (flat-ish photo texture on terrain the splats model with relief and fuzz; ATLAS-REG,
pipeline/lite/TEXTURE.md "Atlas vs splats"). This writes the same manifest with every tile's alpha multiplied by a road
mask from the 5 cm height field's labels (road cells grown by --grow m, so paint edges and the gutter line stay; unmeasured
cells are not road), feathered by --feather m. Lane paint (tile `paint` PNG > 0) is always kept. Textures are re-encoded
(WebP, lossless alpha) into `road/`; provenance and height grids are shared with the full atlas. The viewer picks it with
`?atlas=road` or `live.atlas: "road"` in map.json (viewer/src/render/groundAtlas.ts).
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))


def road_mask(heights, x0, y0, ts, n, grow_m, feather_m):
    """float (n, n) road weight for texel centres (x0 + ts (j + .5), y0 + ts (i + .5)); row 0 south."""
    d = np.load(heights, mmap_mode="r")
    origin, cell = d["origin"], float(d["cell"])
    lab = d["label"]
    xs = x0 + ts * (np.arange(n) + 0.5)
    ys = y0 + ts * (np.arange(n) + 0.5)
    c0, c1 = int((xs[0] - origin[0]) / cell) - 40, int((xs[-1] - origin[0]) / cell) + 41
    r0, r1 = int((ys[0] - origin[1]) / cell) - 40, int((ys[-1] - origin[1]) / cell) + 41
    H, W = lab.shape
    out = np.zeros((n, n), np.float32)
    if c1 <= 0 or r1 <= 0 or c0 >= W or r0 >= H:
        return out
    rr0, rr1, cc0, cc1 = max(r0, 0), min(r1, H), max(c0, 0), min(c1, W)
    road = np.asarray(lab[rr0:rr1, cc0:cc1]) == 0
    road = ndimage.binary_closing(road, iterations=3)
    grown = ndimage.binary_dilation(road, iterations=max(1, int(round(grow_m / cell))))
    soft = ndimage.gaussian_filter(grown.astype(np.float32), max(feather_m / cell / 2, 0.5))
    ci = np.clip(((xs - origin[0]) / cell - 0.5 - cc0), 0, soft.shape[1] - 1)
    ri = np.clip(((ys - origin[1]) / cell - 0.5 - rr0), 0, soft.shape[0] - 1)
    return ndimage.map_coordinates(soft, np.meshgrid(ri, ci, indexing="ij"), order=1, mode="nearest")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--ground", type=Path, required=True)
    ap.add_argument("--heights", type=Path, required=True)
    ap.add_argument("--out-name", default="ground-road.json")
    ap.add_argument("--grow", type=float, default=0.25)
    ap.add_argument("--feather", type=float, default=0.15)
    a = ap.parse_args(argv)
    g = json.loads((a.ground / "ground.json").read_text())
    (a.ground / "road").mkdir(exist_ok=True)
    kept = 0.0
    tot = 0.0
    for t in g["tiles"]:
        im = Image.open(a.ground / t["texture"]).convert("RGBA")
        arr = np.asarray(im).copy()
        gut, n, ts = t["gutter"], t["pixels"], t["texelSize"]
        x0, y0 = t["bounds"][0], t["bounds"][1]
        N = n + 2 * gut
        m = road_mask(a.heights, x0 - gut * ts, y0 - gut * ts, ts, N, a.grow, a.feather)
        if t.get("paint") and (a.ground / t["paint"]).exists():
            p = np.asarray(Image.open(a.ground / t["paint"]))
            if p.shape[:2] == m.shape:
                m = np.maximum(m, (p > 0).astype(np.float32))
        had = arr[..., 3] > 0
        arr[..., 3] = (arr[..., 3] * m).astype(np.uint8)
        kept += float((arr[..., 3] > 229).sum())
        tot += float(had.sum())
        name = f"road/{Path(t['texture']).stem}.webp"
        Image.fromarray(arr).save(a.ground / name, format="WEBP", quality=90, alpha_quality=100, method=4)
        t["texture"] = name
        t["bytes"] = (a.ground / name).stat().st_size
    g["road_only"] = {"source": "pipeline/lite/atlas_roadmask.py", "grow_m": a.grow, "feather_m": a.feather}
    (a.ground / a.out_name).write_text(json.dumps(g))
    print(f"{a.ground / a.out_name}: {len(g['tiles'])} tiles, road share of textured texels {kept / max(tot, 1):.2f}")


if __name__ == "__main__":
    main()
