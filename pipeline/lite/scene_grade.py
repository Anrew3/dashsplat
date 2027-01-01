"""Per-scene colour grade from the scene's own photographs (V14): scene/grade.json for the viewer's Natural grade.

    .venv/bin/python -m pipeline.lite.scene_grade --root $RS --scene $RS/scene [--t0 a --t1 b] [--per-lens 40]

Why: every photo layer of a lite scene (splats, ground atlas, backdrop) is fitted or levelled in the FRONT lens's
colours (SPLAT.md "V13"), and on the HW4 drives the front camera is the tealest of the six (demo-hf-turn, medians
over 30 keyframes: road G-(R+B)/2 0.075 vs 0.030-0.056 on the other five, B-R 0.047 vs -0.012-0.019; buildings,
terrain and vegetation shifted the same way). The viewer's Natural grade estimated its white balance live from
road splats near the path; a lite scene's road is the photo atlas, so the estimate never reached its sample count
and the grade ran with no white balance (gains 1, 1, 1): the screen showed the front lens's teal. (The README's
1.16 / 0.94 / 0.94 were measured on the original project's Model 3 drive; they are not used by these scenes.)

What it measures: on keyframes of every lens (up to --per-lens, evenly in time), the median colour of five region
classes (Cityscapes ids from masks/semantic: road, vegetation, terrain, sky, building), not movers, not V14 lens
artefacts (masks/lens), inside the lens. For each class the target is the median of that class over the OTHER
lenses (the cameras' consensus); the chromatic ratio target / reference (brightness divided out) per class, and the
gains are the per-channel median of those ratios (one white-balance shift that holds for asphalt, foliage, grass,
facades and cloud alike, so a wet road's sky reflection in the front view does not decide it alone). The gains
keep brightness. `sky_gains`: the sky class's own ratio (the viewer grades the sky with it). `road` = the
reference lens's road colour (the viewer's apron colour). --neutral: grey road.
"""
import argparse, json, sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from pipeline.lite.common import GRID, atomic_write_json  # noqa: E402

MOVERS = tuple(range(11, 19))
CAMS = ("front", "back", "left_repeater", "right_repeater", "left_pillar", "right_pillar")
CLASSES = {"road": (0,), "veg": (8,), "terrain": (9,), "sky": (10,), "bldg": (2,)}


def lens_colours(root, cam, ents, per_lens, rig_mask=None):
    """{class: median colour (RGB 0..1)} over up to per_lens keyframes of one lens."""
    sel = ents if len(ents) <= per_lens else [ents[i] for i in np.linspace(0, len(ents) - 1, per_lens).round().astype(int)]
    acc = {k: [] for k in CLASSES}
    for e in sel:
        n = e["n"]
        sp = root / f"masks/semantic/{cam}/{n:06d}.png"
        fp = root / f"data/drive/frames/{cam}/{n:06d}.jpg"
        if not sp.exists() or not fp.exists():
            continue
        sem = cv2.imread(str(sp), cv2.IMREAD_UNCHANGED)
        img = cv2.resize(cv2.imread(str(fp)), GRID, interpolation=cv2.INTER_AREA)[..., ::-1].astype(np.float32) / 255
        bad = np.isin(sem, MOVERS)
        for sub in ("dyn", "lens"):
            p = root / f"masks/{sub}/{cam}/{n:06d}.png"
            if p.exists():
                bad |= cv2.imread(str(p), cv2.IMREAD_GRAYSCALE) > 0
        bad = cv2.dilate(bad.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0
        if rig_mask is not None:
            bad |= ~rig_mask
        for k, ids in CLASSES.items():
            m = np.isin(sem, ids) & ~bad
            m = cv2.erode(m.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
            if m.sum() < 500:
                continue
            c = img[m]
            if k == "road":   # no paint, no deep shadow
                L = c.mean(1)
                c = c[(L > 0.08) & (L < 0.75) & (c.max(1) - c.min(1) < 0.2)]
                if len(c) < 300:
                    continue
            acc[k].append(c.mean(0) if k == "sky" else np.median(c, 0))
    return {k: np.median(np.array(v), 0) for k, v in acc.items() if len(v) >= 3}, len(sel)


def cast(c):
    return [round(float(c[1] - (c[0] + c[2]) / 2), 4), round(float(c[2] - c[0]), 4)]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--scene", type=Path, help="default $RS/scene")
    ap.add_argument("--t0", type=float, default=-1e9)
    ap.add_argument("--t1", type=float, default=1e9)
    ap.add_argument("--per-lens", type=int, default=40)
    ap.add_argument("--reference", default="front", help="the lens the photo layers are drawn in (SPLAT.md V13)")
    ap.add_argument("--neutral", action="store_true", help="target a grey road instead of the lenses' consensus")
    a = ap.parse_args(argv)
    scene = a.scene or a.root / "scene"
    kf = json.loads((a.root / "depth/keyframes.json").read_text())["frames"]
    try:
        from pipeline.common.rig import load_rig
        rig = load_rig(a.root / "calib/rig.json")
    except Exception:
        rig = None
    cols, frames = {}, {}
    for cam in CAMS:
        ents = [e for e in kf.get(cam, []) if a.t0 <= e["t"] < a.t1]
        if not ents:
            continue
        mk = None
        if rig is not None and cam in rig:
            mk = cv2.resize(rig[cam].mask.astype(np.uint8), GRID, interpolation=cv2.INTER_NEAREST) > 0
        cols[cam], frames[cam] = lens_colours(a.root, cam, ents, a.per_lens, mk)
    ref = cols.get(a.reference, {})
    if "road" not in ref:
        raise SystemExit(f"no road measured on the reference lens {a.reference}")
    others = [c for c in cols if c != a.reference]
    ratios, per_class = [], {}
    for k in CLASSES:
        tg = [cols[c][k] for c in others if k in cols[c]]
        if k not in ref or len(tg) < 2:
            continue
        t = np.median(np.array(tg), 0)
        r = (t / t.mean()) / (ref[k] / ref[k].mean())
        ratios.append(r)
        per_class[k] = dict(reference=[round(float(v), 4) for v in ref[k]], target=[round(float(v), 4) for v in t],
                            ratio=[round(float(v), 4) for v in r], cast_ref=cast(ref[k]), cast_target=cast(t))
    road = ref["road"]
    if a.neutral or not ratios:
        g = road.mean() / road
    else:
        g = np.median(np.array(ratios), 0)
    g = g * road.mean() / (road * g).mean()          # keep brightness (the grade's gains never change it)
    g = np.clip(g, 0.72, 1.4)
    sky_g = None
    if "sky" in per_class and not a.neutral:
        # the sky's own shift (cloud is not a grey card; the front lens's sky differs from the others' less than its
        # road does): the viewer grades the sky panorama and the photographed sky with these instead
        sr, sk = np.array(per_class["sky"]["ratio"]), ref["sky"]
        sky_g = np.clip(sr * sk.mean() / (sk * sr).mean(), 0.72, 1.4)
    doc = dict(format="dashsplat-grade", version=2, method="neutral" if a.neutral else "lens-consensus",
               reference=a.reference, gains=[round(float(v), 4) for v in g], road=[round(float(v), 4) for v in road],
               sky_gains=None if sky_g is None else [round(float(v), 4) for v in sky_g],
               samples=int(sum(frames.values())), classes=per_class,
               lenses={c: {k: dict(colour=[round(float(x), 4) for x in v], cast=cast(v)) for k, v in d.items()}
                       for c, d in cols.items()})
    atomic_write_json(scene / "grade.json", doc, indent=1)
    print(f"grade.json: {doc['method']} gains {doc['gains']} sky {doc['sky_gains']} (reference {a.reference} road {doc['road']})")
    for k, v in per_class.items():
        print(f"  {k:8s} ratio {v['ratio']} cast ref {v['cast_ref']} consensus {v['cast_target']}")
    return doc


if __name__ == "__main__":
    main()
