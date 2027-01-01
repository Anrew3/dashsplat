#!/usr/bin/env python3
"""Before / after evidence for the visual pose refinement (pipeline/lite/refine.py).

    python -m pipeline.lite.poses_report --root $RS --before <dir> --after <dir> --out report.json \
        --png-prefix pipeline/lite/report/poses- [--crop=-10,-25,90,110]

<before>/<after> each hold ground/ (reality-ground atlas) and maps/ (static.json, lanes.json, vehicles.json).
Metrics:
  turn paint    in the crop: lane lines by kind (pipeline.semantics.lanes), Laplacian sharpness of the observed
                atlas texels, fraction of bright paint texels (a doubled stripe is two dimmer stripes)
  poles         count, footprint length (largest horizontal box side: a pole seen at inconsistent depths /
                poses is a radial streak) median / p90
  lane width    distances between neighbouring parallel lane lines (2.6-4.6 m apart), median, IQR, and the
                along-line sd per line pair (stability)
  vehicles      tracks, parked
  reprojection  per camera RMS before / after (refine/ba.json); offsets ms +- sigma (calib/sync.json)
"""
import argparse, json, sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from pipeline.lite.common import save_small_png  # noqa: E402

LANE_KINDS = ("lane_dashed", "lane_solid")


def crop_mosaic(ground_json, crop):
    from pipeline.semantics import lanes as L
    mos = L.load_mosaic(ground_json)
    c0, r0 = np.floor(mos.to_px(np.array(crop[:2]))).astype(int)
    c1, r1 = np.ceil(mos.to_px(np.array(crop[2:]))).astype(int)
    H, W = mos.obs.shape
    c0, r0, c1, r1 = max(c0, 0), max(r0, 0), min(c1, W), min(r1, H)
    return L.Mosaic(mos.rgb[r0:r1, c0:c1], mos.obs[r0:r1, c0:c1], mos.sup[r0:r1, c0:c1],
                    mos.x0 + c0 * L.PITCH, mos.y0 + r0 * L.PITCH, mos.tiles)


def paint_metrics(ground_json, lanes_json, crop):
    import cv2
    mos = crop_mosaic(ground_json, crop)
    g = cv2.cvtColor(mos.rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)
    obs = cv2.erode(mos.obs.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    lap = cv2.Laplacian(cv2.GaussianBlur(g, (3, 3), 0), cv2.CV_32F)
    th = cv2.morphologyEx(g, cv2.MORPH_TOPHAT, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (31, 31)))
    paint = th > 25
    lines = json.loads(Path(lanes_json).read_text())["lines"]
    inside = lambda p: crop[0] <= p[0] <= crop[2] and crop[1] <= p[1] <= crop[3]  # noqa: E731
    kinds = {}
    for ln in lines:
        if any(inside(p) for p in ln["points"]):
            kinds[ln["kind"]] = kinds.get(ln["kind"], 0) + 1
    return dict(observed_m2=round(float(obs.sum()) * 0.02 * 0.02, 1),
                laplacian_var=round(float(lap[obs].var()), 2),
                paint_frac_pct=round(100 * float(paint[obs].mean()), 3),
                paint_contrast_p99=round(float(np.percentile(th[obs], 99.5)), 1),
                lines_by_kind=kinds), mos


def pole_metrics(static_json, crop=None):
    objs = json.loads(Path(static_json).read_text())["objects"]
    poles = [o for o in objs if o["kind"] == "pole"]
    L = np.array([max(o["size"][0], o["size"][1]) for o in poles]) if poles else np.zeros(0)
    out = dict(objects=len(objs), by_kind={k: sum(o["kind"] == k for o in objs) for k in
                                           sorted({o["kind"] for o in objs})},
               poles=len(poles), pole_footprint_m=dict(median=round(float(np.median(L)), 2) if len(L) else None,
                                                       p90=round(float(np.percentile(L, 90)), 2) if len(L) else None,
                                                       le_0_75=int((L <= 0.75).sum())))
    return out


def lane_widths(lanes_json):
    lines = [ln for ln in json.loads(Path(lanes_json).read_text())["lines"] if ln["kind"] in LANE_KINDS]
    samp = []
    for i, ln in enumerate(lines):
        P = np.array(ln["points"])[:, :2]
        if len(P) < 2:
            continue
        seg = np.linalg.norm(np.diff(P, axis=0), axis=1)
        s = np.r_[0, np.cumsum(seg)]
        if s[-1] < 2:
            continue
        ss = np.arange(0, s[-1], 1.0)
        Q = np.stack([np.interp(ss, s, P[:, 0]), np.interp(ss, s, P[:, 1])], 1)
        d = np.gradient(Q, axis=0)
        d /= np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1e-9)
        samp.append((np.full(len(Q), i), Q, d))
    if not samp:
        return {}
    ids = np.concatenate([s[0] for s in samp])
    Q = np.concatenate([s[1] for s in samp])
    D = np.concatenate([s[2] for s in samp])
    from scipy.spatial import cKDTree
    tree = cKDTree(Q)
    widths, pair_w = [], {}
    for k in range(len(Q)):
        nb = tree.query_ball_point(Q[k], 4.8)
        nb = [j for j in nb if ids[j] != ids[k]]
        if not nb:
            continue
        nb = np.array(nb)
        v = Q[nb] - Q[k]
        along = v @ D[k]
        perp = abs(v[:, 0] * D[k, 1] - v[:, 1] * D[k, 0])
        par = abs(D[nb] @ D[k]) > np.cos(np.radians(10))
        m = par & (abs(along) < 0.7) & (perp > 2.6) & (perp < 4.6)
        if not m.any():
            continue
        # nearest neighbour line on each side: keep the smallest perpendicular distance
        j = nb[m][np.argmin(perp[m])]
        w = float(perp[m].min())
        widths.append(w)
        key = tuple(sorted((int(ids[k]), int(ids[j]))))
        pair_w.setdefault(key, []).append(w)
    w = np.array(widths)
    sds = [np.std(v) for v in pair_w.values() if len(v) >= 8]
    return dict(samples=len(w), median_m=round(float(np.median(w)), 3),
                iqr_m=[round(float(np.percentile(w, 25)), 3), round(float(np.percentile(w, 75)), 3)],
                sd_m=round(float(np.std(w)), 3), pairs=len(sds),
                along_pair_sd_median_m=round(float(np.median(sds)), 3) if sds else None)


def vehicle_metrics(path):
    if not Path(path).exists():
        return {}
    c = json.loads(Path(path).read_text())["counts"]
    return dict(tracks=c.get("tracks"), parked=c.get("parked"), raw_tracks=c.get("raw_tracks"))


def side_by_side(mb, ma, lanes_b, lanes_a, out_png, labels=("before: dead reckoning", "after: refined poses")):
    import cv2
    from pipeline.semantics import lanes as L
    tiles = []
    for mos, ln, lab in ((mb, lanes_b, labels[0]), (ma, lanes_a, labels[1])):
        tmp = Path(out_png).with_suffix(f".{len(tiles)}.tmp.png")
        L.render_preview(mos, json.loads(Path(ln).read_text()), tmp, max_dim=1400)
        im = cv2.imread(str(tmp))
        tmp.unlink()
        cv2.putText(im, lab, (12, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (255, 255, 255), 2, cv2.LINE_AA)
        tiles.append(im)
    h = min(t.shape[0] for t in tiles)
    tiles = [cv2.resize(t, (int(t.shape[1] * h / t.shape[0]), h)) for t in tiles]
    img = np.hstack([tiles[0], np.full((h, 8, 3), 255, np.uint8), tiles[1]])
    return save_small_png(img, out_png, max_kb=390)


def trajectory_png(root, out_png):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    root = Path(root)
    init = next(p for p in (root / "poses/ego_dr.npz", root / "poses/ego_vo.npz") if p.exists())
    st = np.load(root / "refine/state.npz")
    kt = st["kt"]
    a = np.load(init)
    m = (a["t"] >= kt[0]) & (a["t"] <= kt[-1])
    b = np.load(root / "poses/ego.npz")
    P0, P1 = a["T_world_ego"][m][:, :3, 3], b["T_world_ego"][m][:, :3, 3]
    ba = json.loads((root / "refine/ba.json").read_text())
    fig, ax = plt.subplots(1, 3, figsize=(16, 5), dpi=80)
    ax[0].plot(P0[:, 0], P0[:, 1], label="initial (dead reckoning / VO)")
    ax[0].plot(P1[:, 0], P1[:, 1], label="refined")
    ax[0].set_aspect("equal"); ax[0].grid(alpha=.3); ax[0].legend(); ax[0].set_title("path (m)")
    t = a["t"][m]
    ax[1].plot(t, np.linalg.norm(P1[:, :2] - P0[:, :2], axis=1), label="|xy| refined - initial (m)")
    ax[1].plot(t, P1[:, 2] - P0[:, 2], label="z refined - initial (m)")
    y0 = np.unwrap(np.arctan2(a["T_world_ego"][m][:, 1, 0], a["T_world_ego"][m][:, 0, 0]))
    y1 = np.unwrap(np.arctan2(b["T_world_ego"][m][:, 1, 0], b["T_world_ego"][m][:, 0, 0]))
    ax[1].plot(t, np.degrees(y1 - y0), label="yaw refined - initial (deg)")
    ax[1].set_xlabel("t (s)"); ax[1].grid(alpha=.3); ax[1].legend(fontsize=8)
    for cam in ba["cams"][1:]:
        v = [r["rig"].get(cam, {}).get("time_offset_ms") for r in ba["rounds"]]
        if all(x is not None for x in v):
            v = np.array(v)
            ax[2].errorbar(np.arange(1, len(v) + 1), v[:, 0], yerr=v[:, 1], marker="o", capsize=3, label=cam)
    ax[2].set_xlabel("round"); ax[2].set_ylabel("time offset vs front (ms)"); ax[2].grid(alpha=.3)
    ax[2].legend(fontsize=8); ax[2].set_title("per-camera clock offset by round")
    fig.tight_layout()
    tmp = Path(out_png).with_suffix(".tmp.png")
    fig.savefig(tmp); plt.close(fig)
    import cv2
    img = cv2.imread(str(tmp))
    tmp.unlink()
    return save_small_png(img, out_png, max_kb=390)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--root", required=True)
    ap.add_argument("--before", required=True)
    ap.add_argument("--after", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--crop", default="-10,-25,90,110")
    ap.add_argument("--png-prefix", default=None)
    a = ap.parse_args(argv)
    crop = [float(x) for x in a.crop.split(",")]
    res = {}
    mos = {}
    for tag, d in (("before", Path(a.before)), ("after", Path(a.after))):
        pm, mos[tag] = paint_metrics(d / "ground/ground.json", d / "maps/lanes.json", crop)
        res[tag] = dict(turn_paint=pm, static=pole_metrics(d / "maps/static.json"),
                        lane_width=lane_widths(d / "maps/lanes.json"),
                        vehicles=vehicle_metrics(d / "maps/vehicles.json"))
    root = Path(a.root)
    if (root / "refine/ba.json").exists():
        ba = json.loads((root / "refine/ba.json").read_text())
        res["reprojection"] = dict(before=ba["before"], after=ba["rounds"][-1]["reprojection"])
    if (root / "calib/sync.json").exists():
        s = json.loads((root / "calib/sync.json").read_text())
        res["offsets_ms"], res["readout_ms"] = s["offsets_ms"], s["readout_ms"]
    Path(a.out).write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))
    if a.png_prefix:
        print(side_by_side(mos["before"], mos["after"], Path(a.before) / "maps/lanes.json",
                           Path(a.after) / "maps/lanes.json", a.png_prefix + "turn-before-after.png"))
        print(trajectory_png(root, a.png_prefix + "trajectory-offsets.png"))


if __name__ == "__main__":
    main()
