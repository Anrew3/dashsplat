#!/usr/bin/env python3
"""V11: does perception on native-resolution frames beat the 724x469 lite run?  (research/11 D2, research/10 boxes)

One stage per process (one model resident, MPS, nice -n 10, OMP_NUM_THREADS=2):

  seg     (.venv)  Mask2Former Vistas, five ways, on the 20 bake-off frames (gt/<i>_raw.jpg: front 2896x1876, others
                   1448x938): squash (the lite path: 1024x664 -> HF processor 384x384), s1024, s1448, tiled, thin
                   (tiled + max-over-views protection of pole / light / sign / paint / curb). Raw Vistas class maps at half
                   native size -> <out>/seg/<variant>_<i>.npy, group maps on the 724x469 grid -> .png
  segscore (.venv) hit rates on the 86 boxes (bakeoff/boxlabels.py), pixel counts, far paint (> 40 m), boundary-edge
                   alignment, agreement with the lite labels -> <out>/seg_scores.json
  det     (b2 venv) RF-DETR-Seg Small: whole frame 724 / 1448 px and native tiles, recall of the vehicle boxes by distance
  depth   (.venv)  DA-V2-S vs Depth Pro 2 S/B at several widths: metric scale, flat-ground residual, edge sharpness at the
                   pole / sign silhouettes of the native tiled labels -> <out>/depth_scores.json
  sheets  (.venv)  report sheets pipeline/lite/report/v11-*.png

    OMP_NUM_THREADS=2 nice -n 10 .venv/bin/python -m pipeline.lite.v11_eval --stage seg --out $V11
"""
import argparse, json, resource, sys, time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from pipeline.lite.bakeoff.boxlabels import LABELS  # noqa: E402
from pipeline.lite.bakeoff.seg import GROUPS, VISTAS  # noqa: E402

RS = (Path.home() / "orca/dashsplat-work/hf5min")
GT = RS / "b2/gt"
GRID = (724, 469)
VARIANTS = ["squash", "s1024", "s1448", "tiled", "thin"]
G = {n: i for i, n in enumerate(GROUPS)}
THIN_G = [G["light"], G["sign"], G["pole"], G["paint"], G["curb"]]   # priority when a block holds several


def frames():
    return json.loads((GT / "frames.json").read_text())


def native_img(i):
    import cv2
    return cv2.imread(str(GT / f"{i:02d}_raw.jpg"))[..., ::-1].copy()


def group_lut(id2label):
    lut = np.zeros(256, np.uint8)
    for k, v in id2label.items():
        lut[k] = VISTAS.get(v, 0)
    return lut


def to_grid_groups(g):
    """group map at canvas size -> grid, keeping thin groups present anywhere in the block"""
    h, w = g.shape
    f = max(1, int(round(w / GRID[0])))
    if f == 1:
        return g[:GRID[1], :GRID[0]].copy()
    h2, w2 = (h // f) * f, (w // f) * f
    blk = g[:h2, :w2].reshape(h2 // f, f, w2 // f, f)
    out = blk[:, 0, :, 0].copy()
    for c in reversed(THIN_G):
        out[(blk == c).any((1, 3))] = c
    return out[:GRID[1], :GRID[0]]


# ------------------------------------------------------------------------------------------------------------- seg
def stage_seg(a):
    import cv2, torch
    from pipeline.lite import native, segmodels
    dev = torch.device("mps")
    t0 = time.time()
    m = native.M2F(dev)
    lut_g = group_lut(m.id2label)
    lut_city = np.full(256, 3, np.uint8)
    paint_lut = np.zeros(256, bool)
    for k, v in m.id2label.items():
        c = segmodels.VISTAS_TO_CITY.get(v, 3)
        lut_city[k] = 3 if c == 255 else c
        paint_lut[k] = v in segmodels.VISTAS_PAINT
    load_s = time.time() - t0
    out = a.out / "seg"
    out.mkdir(parents=True, exist_ok=True)
    times = {v: [] for v in VARIANTS}
    mem = {}
    for f in frames():
        i = f["i"]
        img = native_img(i)
        res = {}
        for v in ("squash", "s1024", "s1448", "tiled"):
            torch.mps.synchronize()
            t = time.time()
            if v == "squash":
                r = m.squash(img)
            elif v == "s1024":
                r = m.single(img, (1024, 664))
            elif v == "s1448":
                r = m.single(img, (1448, 938))
            else:
                r = m.tiled(img, tile=1024)
            torch.mps.synchronize()
            dt = time.time() - t
            if v == "tiled":
                res["tiled"], res["thin"] = r
                times["tiled"].append(dt); times["thin"].append(dt)
            else:
                res[v] = r
                times[v].append(dt)
            mem[v] = max(mem.get(v, 0), torch.mps.driver_allocated_memory() / 1e9)
            torch.mps.empty_cache()
        for v, raw in res.items():
            np.save(out / f"{v}_{i:02d}.npy", raw)
            cv2.imwrite(str(out / f"{v}_{i:02d}.png"), to_grid_groups(lut_g[raw]))
        city, _ = native.raw_to_grid(res["thin"], lut_city, paint_lut, GRID)
        cv2.imwrite(str(out / f"city_{i:02d}.png"), city)
        print(i, {v: round(times[v][-1], 1) for v in ("squash", "s1024", "s1448", "tiled")}, flush=True)
    stats = dict(device="mps", load_s=round(load_s, 1), n=len(times["squash"]),
                 s_per_frame={v: dict(front=round(float(np.median(t[:10])), 2), side=round(float(np.median(t[10:])), 2))
                              for v, t in times.items()},
                 mps_alloc_gb_max={v: round(x, 2) for v, x in mem.items()},
                 peak_rss_gb=round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e9, 2),
                 id2label=m.id2label)
    (a.out / "seg_stats.json").write_text(json.dumps(stats, indent=1))
    print({k: v for k, v in stats.items() if k != "id2label"})


def ground_ranges(fr, cam_name):
    """Flat-ground range per grid pixel (NaN above the horizon) for one frame."""
    from pipeline.common import rig as crig
    from pipeline.lite.perceive import CamGeom
    rig = crig.load_rig(RS / "calib/rig.json")
    traj = crig.Trajectory(RS / "poses/ego.npz")
    geom = CamGeom(rig[cam_name])
    n_ego, h = traj.ground_plane(np.array(fr["t"]))
    return geom, geom.ground_range(np.asarray(n_ego, float), float(h))


def edge_align(gray, mask):
    """Mean image-gradient magnitude on the mask boundary / on the band 4-8 px outside it (higher = the mask edge
    sits on a real image edge), and the share of boundary pixels within 1 px of a strong edge."""
    import cv2
    m = mask.astype(np.uint8)
    if m.sum() < 30:
        return None
    gx, gy = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    g = np.hypot(gx, gy)
    k3 = np.ones((3, 3), np.uint8)
    bd = (m > 0) & (cv2.erode(m, k3) == 0)
    near = cv2.dilate(bd.astype(np.uint8), k3)    # 1 px tolerance
    ring = (cv2.dilate(m, np.ones((17, 17), np.uint8)) > 0) & (cv2.dilate(m, np.ones((9, 9), np.uint8)) == 0)
    gm = cv2.dilate(g, k3)
    thr = np.percentile(g, 90)
    return dict(n=int(bd.sum()), edge=float(gm[bd].mean()), ring=float(g[ring].mean()) if ring.any() else float("nan"),
                strong=float((gm[bd] >= thr).mean()))


def stage_segscore(a):
    import cv2
    from pipeline.lite.bakeoff.score_seg import CLS, THR, score
    seg = a.out / "seg"
    stats = json.loads((a.out / "seg_stats.json").read_text())
    id2label = {int(k): v for k, v in stats["id2label"].items()}
    lut_g = group_lut(id2label)
    fr = frames()
    # (1) hit rates on the 86 boxes: score_seg expects files <model>_<i>.png on the grid
    boxes = score(VARIANTS, seg)
    res = dict(boxes=boxes, boxes_total=sum(len(b) for i in range(20) for b in LABELS[i].values()))
    # (2) pixel counts per group in NATIVE pixels (canvas px x scale^-2), per camera class (front / side)
    per = {v: {} for v in VARIANTS}
    for v in VARIANTS:
        for kind, rng in (("front", range(0, 10)), ("side", range(10, 20))):
            tot = np.zeros(len(GROUPS))
            for i in rng:
                raw = np.load(seg / f"{v}_{i:02d}.npy")
                g = lut_g[raw]
                tot += np.bincount(g.ravel(), minlength=len(GROUPS)) * (4 if True else 1) / len(list(rng))
            per[v][kind] = {n: int(tot[G[n]]) for n in ("pole", "light", "sign", "paint", "curb", "vehicle")}
    res["native_px_per_frame"] = per
    # (3) far paint and boundary alignment on the 10 front frames (canvas 1448x938)
    far, align, agree = {v: [] for v in VARIANTS}, {v: {c: [] for c in ("pole", "sign", "light", "paint", "curb")} for v in VARIANTS}, {}
    for f in fr[:10]:
        i = f["i"]
        geom, rng = ground_ranges(f, "front")
        rngc = cv2.resize(np.nan_to_num(rng, nan=0).astype(np.float32), (1448, 938), interpolation=cv2.INTER_NEAREST)
        gray = cv2.cvtColor(cv2.resize(native_img(i), (1448, 938), interpolation=cv2.INTER_AREA)[..., ::-1].copy(),
                            cv2.COLOR_BGR2GRAY).astype(np.float32)
        base = None
        for v in VARIANTS:
            g = lut_g[np.load(seg / f"{v}_{i:02d}.npy")]
            band = (g == G["paint"]) & (rngc > 40) & (rngc < 120)
            n, cc, st, _ = cv2.connectedComponentsWithStats(band.astype(np.uint8), connectivity=8)
            far[v].append(dict(px=int(band.sum()), comps=int((st[1:, cv2.CC_STAT_AREA] >= 6).sum())))
            for c in align[v]:
                e = edge_align(gray, g == G[c])
                if e:
                    align[v][c].append(e)
            if v == "squash":
                base = g
            else:
                for c in ("pole", "sign", "light", "paint", "curb"):
                    A, B = base == G[c], g == G[c]
                    u = (A | B).sum()
                    if u:
                        agree.setdefault(v, {}).setdefault(c, []).append(float((A & B).sum() / u))
    res["far_paint_beyond_40m"] = {v: dict(px_per_frame=int(np.mean([x["px"] for x in far[v]]) * 4),
                                          dashes_per_frame=round(float(np.mean([x["comps"] for x in far[v]])), 1),
                                          frames_with_any=int(sum(x["comps"] > 0 for x in far[v]))) for v in VARIANTS}
    res["boundary_edge_alignment"] = {v: {c: dict(edge_over_ring=round(float(np.nansum([x["edge"] * x["n"] for x in l]) /
                                                                          max(np.nansum([x["ring"] * x["n"] for x in l]), 1e-9)), 3),
                                                  on_strong_edge=round(float(np.sum([x["strong"] * x["n"] for x in l]) /
                                                                             max(sum(x["n"] for x in l), 1)), 3),
                                                  boundary_px=int(sum(x["n"] for x in l))) for c, l in d.items() if l}
                                     for v, d in align.items()}
    res["iou_vs_lite_squash"] = {v: {c: round(float(np.mean(l)), 3) for c, l in d.items()} for v, d in agree.items()}
    # (4) hit rate per class and distance band of the boxes (box height on the grid as a distance proxy for any camera)
    band = {v: {} for v in VARIANTS}
    for v in VARIANTS:
        for f in fr:
            i = f["i"]
            g = np.asarray(__import__("cv2").imread(str(seg / f"{v}_{i:02d}.png"), 0))
            for c, bs in LABELS[i].items():
                for x0, y0, x1, y1 in bs:
                    x0, y0, x1, y1 = max(0, x0), max(0, y0), min(g.shape[1], x1), min(g.shape[0], y1)
                    fr_ = float((g[y0:y1, x0:x1] == CLS[c]).mean())
                    key = f"{c}:{'small' if (y1 - y0) < 25 else 'large'}"
                    d = band[v].setdefault(key, [0, 0])
                    d[0] += fr_ >= THR[c]
                    d[1] += 1
    res["hit_by_box_size"] = {v: {k: f"{h}/{n}" for k, (h, n) in sorted(d.items())} for v, d in band.items()}
    (a.out / "seg_scores.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


# ------------------------------------------------------------------------------------------------------------- det
def iou(a, b):
    x0, y0, x1, y1 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    i = max(0, x1 - x0) * max(0, y1 - y0)
    return i / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - i + 1e-9)


def stage_det(a):
    import cv2
    from pipeline.lite import native
    from pipeline.lite.bakeoff.veh import load_rfdetr
    m, dev = load_rfdetr(a.size)
    cfgs = {"whole724": dict(width=724), "whole1448": dict(width=1448),
            "tile1024+1448": dict(width=1448, tile=1024), "tile768+1448": dict(width=1448, tile=768)}
    stats = {k: dict(tp=0, n=0, det=0, band={}, far_det=0, times=[]) for k in cfgs}
    far_extra = {k: [] for k in cfgs}
    for f in frames():
        i = f["i"]
        gt = LABELS[i].get("vehicle", [])
        if not gt:
            continue
        bgr = cv2.imread(str(GT / f"{i:02d}_raw.jpg"))
        H, W = bgr.shape[:2]
        geom, rng = ground_ranges(f, f["cam"])
        sc = GRID[0] / W

        def dist(b):
            x, y = int(min(GRID[0] - 1, max(0, (b[0] + b[2]) / 2))), int(min(GRID[1] - 1, max(0, b[3] - 2)))
            r = rng[y, x]
            return float(r) if np.isfinite(r) else 999.0     # at/above the horizon: far

        for k, cfg in cfgs.items():
            t = time.time()
            d = native.rfdetr_detect(m, bgr, conf=0.4, **cfg)
            stats[k]["times"].append(time.time() - t)
            db = [[v * sc for v in x["box"]] for x in d]
            stats[k]["det"] += len(db)
            for g in gt:
                r = dist(g)
                bn = "<20 m" if r < 20 else ("20-40 m" if r < 40 else ">40 m")
                hit = any(iou(g, b) >= 0.3 for b in db)
                s = stats[k]
                s["n"] += 1
                s["tp"] += hit
                e = s["band"].setdefault(bn, [0, 0])
                e[0] += hit
                e[1] += 1
            for b in db:
                if dist(b) > 40 and not any(iou(g, b) >= 0.1 for g in gt):
                    stats[k]["far_det"] += 1
    out = {}
    for k, s in stats.items():
        out[k] = dict(recall=round(s["tp"] / max(s["n"], 1), 3), gt_boxes=s["n"], detections=s["det"],
                      recall_by_distance={b: f"{h}/{n}" for b, (h, n) in sorted(s["band"].items())},
                      unlabelled_far_detections=s["far_det"],
                      s_per_frame_median=round(float(np.median(s["times"][1:])), 3))
    out["device"] = dev
    out["peak_rss_gb"] = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e9, 2)
    (a.out / "det_scores.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


# ------------------------------------------------------------------------------------------------------------ depth
DEPTH_CFG = [("da2-s@798", "da2", 798), ("da2-s@1596", "da2", 1596), ("dp2-s@854", "depthpro2-s", 854),
             ("dp2-s@1288", "depthpro2-s", 1288), ("dp2-s@1932", "depthpro2-s", 1932), ("dp2-b@854", "depthpro2-b", 854),
             ("dp2-b@1288", "depthpro2-b", 1288), ("dp2-b@1932", "depthpro2-b", 1932)]


def depth_edge_metrics(logz, mask, thr=0.03):
    """Sharpness of the depth step at a silhouette (canvas px): mean max |grad log z| over the boundary, the same on a
    band 7-13 px away (background texture), share of boundary px with a step >= thr per px, and the mean distance (px,
    capped at 8) from the mask boundary to the nearest depth edge (alignment)."""
    import cv2
    m = mask.astype(np.uint8)
    k3 = np.ones((3, 3), np.uint8)
    bd = (m > 0) & (cv2.erode(m, k3) == 0)
    gy, gx = np.gradient(logz)
    g = np.hypot(gx, gy).astype(np.float32)
    gm = cv2.dilate(g, np.ones((5, 5), np.uint8))
    ring = (cv2.dilate(m, np.ones((27, 27), np.uint8)) > 0) & (cv2.dilate(m, np.ones((15, 15), np.uint8)) == 0)
    dist = cv2.distanceTransform((g < thr).astype(np.uint8), cv2.DIST_L2, 3)   # px to the nearest edge pixel
    return dict(n=int(bd.sum()), edge=float(gm[bd].sum()), ring=float(g[ring].mean()) if ring.any() else 0.0,
                sharp=float((gm[bd] >= thr).sum()), dist=float(np.minimum(dist[bd], 8).sum()))


def stage_depth(a):
    import cv2, torch
    from pipeline.common import rig as crig
    from pipeline.lite import native, perceive
    from pipeline.lite.perceive import GRID as _G
    dev = torch.device("mps")
    rig = crig.load_rig(RS / "calib/rig.json")
    traj = crig.Trajectory(RS / "poses/ego.npz")
    seg = a.out / "seg"
    stats = json.loads((a.out / "seg_stats.json").read_text())
    lut_g = group_lut({int(k): v for k, v in stats["id2label"].items()})
    fr = frames()
    rows = [f for f in fr if f["cam"] != "back"]         # DP2 is pinhole; the fisheye keeps DA2
    res = {k: dict(frames=0, times=[], mem=0, a=[], b=[], resid=[], resid_p90=[], valid=[], edge={}) for k, _, _ in DEPTH_CFG}
    from transformers import AutoModelForDepthEstimation
    da2 = AutoModelForDepthEstimation.from_pretrained(perceive.DEP_REPO, revision=perceive.DEP_REV).to(dev).eval()
    cache = {}
    for f in rows:                                      # images, labels, geometry once
        i = f["i"]
        img = native_img(i)
        city = cv2.imread(str(seg / f"city_{i:02d}.png"), 0)
        cam = rig[f["cam"]]
        geom = perceive.CamGeom(cam)
        lab = np.where(geom.wm, city, 255).astype(np.uint8)
        n_ego, h = traj.ground_plane(np.array(f["t"]))
        g = lut_g[np.load(seg / f"thin_{i:02d}.npy")]
        cache[i] = (img, lab, geom, np.asarray(n_ego, float), float(h), g)
    for name, kind, width in DEPTH_CFG:
        wrap = native.DepthPro2Wrap(kind, dev) if kind != "da2" else None
        for f in rows:
            i = f["i"]
            img, lab, geom, n_ego, h, g = cache[i]
            cam = rig[f["cam"]]
            H, W = img.shape[:2]
            torch.mps.synchronize()
            t = time.time()
            with torch.inference_mode():
                if kind == "da2":
                    hh = int(round(H * width / W / 14)) * 14
                    x = cv2.resize(img, (width // 14 * 14, hh), interpolation=cv2.INTER_AREA).astype(np.float32) / 255
                    x = torch.from_numpy(((x - perceive.MEAN) / perceive.STD).transpose(2, 0, 1)[None].copy()).to(dev)
                    disp = da2(pixel_values=x).predicted_depth[0].float().cpu().numpy()
                    mode = perceive.DISP_MODE[f["cam"]]
                else:
                    z = wrap.z(img, cam.params[0] * W / cam.width, width)
                    disp = np.where(np.isfinite(z) & (z > 0.5), 1.0 / np.maximum(z, 0.5), 0.0).astype(np.float32)
                    mode = "z"
            torch.mps.synchronize()
            dt = time.time() - t
            r = res[name]
            if (f["i"] > 0) or True:
                r["times"].append(dt)
            r["mem"] = max(r["mem"], torch.mps.driver_allocated_memory() / 1e9)
            dg = cv2.resize(disp, GRID_WH, interpolation=cv2.INTER_AREA)
            zg, info = perceive.metric_depth(geom, dg, lab, n_ego, h, mode)
            if zg is None:
                continue
            r["frames"] += 1
            r["a"].append(info["a"]); r["b"].append(info["b"])
            if "resid_med" in info:
                r["resid"].append(info["resid_med"]); r["resid_p90"].append(info["resid_p90"])
            r["valid"].append(float((zg > 0).mean()))
            if f["cam"] == "front":                         # silhouette sharpness on the 1448x938 canvas
                dc = cv2.resize(disp, (1448, 938), interpolation=cv2.INTER_LINEAR if disp.shape[1] < 1448 else cv2.INTER_AREA)
                q = (dc - info["b"]) / info["a"]
                zc = np.where(q > 1 / 150.0, 1.0 / np.maximum(q, 1e-9), 150.0)
                if mode == "range":
                    zc = zc * cv2.resize(geom.rz.astype(np.float32), (1448, 938))
                logz = np.log(np.clip(zc, 1.0, 150.0)).astype(np.float32)
                zgc = cv2.resize(zg, (1448, 938), interpolation=cv2.INTER_NEAREST)
                for cname in ("pole", "sign"):
                    m = (g == G[cname]).astype(np.uint8)
                    n, cc, st, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
                    for k in range(1, n):
                        if st[k, cv2.CC_STAT_AREA] < 40:
                            continue
                        mk = cc == k
                        zz = np.median(zgc[mk][zgc[mk] > 0]) if (zgc[mk] > 0).any() else 0
                        if not 3 < zz < 60:
                            continue
                        e = depth_edge_metrics(logz, mk)
                        acc = r["edge"].setdefault(cname, dict(n=0, edge=0.0, ring=0.0, sharp=0.0, dist=0.0, comps=0))
                        for kk in ("n", "edge", "sharp", "dist"):
                            acc[kk] += e[kk]
                        acc["ring"] += e["ring"] * e["n"]
                        acc["comps"] += 1
        del wrap
        torch.mps.empty_cache()
        print(name, "done", flush=True)
    out = {}
    for k, r in res.items():
        d = dict(frames=r["frames"], s_per_frame_median=round(float(np.median(r["times"])), 3), mps_gb=round(r["mem"], 2),
                 fit_a_median=round(float(np.median(r["a"])), 3), fit_b_median=round(float(np.median(r["b"])), 4),
                 fit_a_iqr=[round(float(np.percentile(r["a"], q)), 3) for q in (25, 75)],
                 flat_ground_resid_med=round(float(np.median(r["resid"])), 4),
                 flat_ground_resid_p90=round(float(np.median(r["resid_p90"])), 4), valid_frac=round(float(np.mean(r["valid"])), 3),
                 silhouette={})
        for cname, e in r["edge"].items():
            d["silhouette"][cname] = dict(comps=e["comps"], boundary_px=int(e["n"]),
                                          mean_edge_step_per_px=round(e["edge"] / max(e["n"], 1), 4),
                                          edge_over_background=round((e["edge"] / max(e["n"], 1)) / max(e["ring"] / max(e["n"], 1), 1e-9), 2),
                                          share_boundary_with_step=round(e["sharp"] / max(e["n"], 1), 3),
                                          mean_dist_to_depth_edge_px=round(e["dist"] / max(e["n"], 1), 2))
        out[k] = d
    (a.out / "depth_scores.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


GRID_WH = GRID


def selection(front_every, side_every, t0=20.0, t1=30.0):
    """The downstream window: {cam: [keyframe rows]} of hf5min t = 20-30 s (same rule as perceive.select)."""
    from pipeline.lite import perceive
    return perceive.select(RS, perceive.CAMS, t0, t1, side_every, front_every)


def stage_mkroot(a):
    """A read-only mirror of $RS (calib, poses, data) with its own masks/ and depth/ so a perceive run or the semantic
    chain can write next to the lite run. --masks-from / --depth-from: link those dirs (e.g. the lite run in $RS or a
    sibling root) instead of leaving them empty; keyframes.json is the window selection (front-every / side-every) when
    --restrict, else the full list."""
    root = a.out / a.name
    root.mkdir(parents=True, exist_ok=True)
    for d in ("calib", "poses", "data"):
        if not (root / d).exists():
            (root / d).symlink_to(RS / d)
    if a.masks_from and not (root / "masks").exists():
        (root / "masks").symlink_to(Path(a.masks_from))
    (root / "depth").mkdir(exist_ok=True)
    if a.depth_from:
        for cam in ("front", "back", "left_pillar", "right_pillar", "left_repeater", "right_repeater"):
            if not (root / "depth" / cam).exists():
                (root / "depth" / cam).symlink_to(Path(a.depth_from) / cam)
    kf = json.loads((RS / "depth/keyframes.json").read_text())
    if a.restrict:
        sel = selection(a.front_every, a.side_every)
        kf["frames"] = sel
    (root / "depth/keyframes.json").write_text(json.dumps(kf))
    print(root, {c: len(v) for c, v in kf["frames"].items()} if a.restrict else "full keyframes")


# ----------------------------------------------------------------------------------------------------------- sheets
CROPS = [(8, (2400, 440, 2880, 1200), "pole + sign, 8"), (8, (1100, 700, 2100, 1100), "lights + far cars, 8"),
         (3, (1150, 850, 2150, 1450), "far lane dashes, 3"), (3, (2000, 780, 2450, 1150), "signs, 3")]
GCOL = {G["pole"]: (0, 0, 255), G["sign"]: (0, 140, 255), G["light"]: (0, 255, 255), G["paint"]: (255, 255, 0),
        G["curb"]: (255, 0, 255), G["vehicle"]: (255, 120, 0)}


def _panel(img_rgb, x0, y0, x1, y1, h, g=None):
    import cv2
    crop = img_rgb[y0:y1, x0:x1][..., ::-1].copy()
    w = int(h * 1.5)    # uniform panels (crops are stretched to 3:2)
    crop = cv2.resize(crop, (w, h), interpolation=cv2.INTER_AREA)
    if g is not None:
        gc = g[y0 // 2:y1 // 2, x0 // 2:x1 // 2]
        gc = cv2.resize(gc, (w, h), interpolation=cv2.INTER_NEAREST)
        ov = crop.copy()
        for k, c in GCOL.items():
            ov[gc == k] = c
        crop = cv2.addWeighted(crop, 0.35, ov, 0.65, 0)
        for k, c in GCOL.items():     # outline only the thin classes at crop res so boundaries stay readable
            if k == G["vehicle"]:
                continue
            m = (gc == k).astype(np.uint8)
            cnt, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
            cv2.drawContours(crop, cnt, -1, c, 1)
    return crop


def stage_sheet_seg(a):
    import cv2
    from pipeline.lite.common import save_small_png
    stats = json.loads((a.out / "seg_stats.json").read_text())
    lut_g = group_lut({int(k): v for k, v in stats["id2label"].items()})
    seg = a.out / "seg"
    cols = ["squash", "s1448", "tiled", "thin"]
    rows = []
    for i, (x0, y0, x1, y1), name in CROPS:
        img = native_img(i)
        h = 280
        ps = [_panel(img, x0, y0, x1, y1, h)] + [_panel(img, x0, y0, x1, y1, h, lut_g[np.load(seg / f"{v}_{i:02d}.npy")]) for v in cols]
        w = max(p.shape[1] for p in ps)
        rows.append(np.hstack([cv2.copyMakeBorder(p, 0, 0, 0, w - p.shape[1], cv2.BORDER_CONSTANT) for p in ps]))
        cv2.putText(rows[-1], name, (4, 16), 0, 0.5, (0, 255, 0), 1)
    W = max(r.shape[1] for r in rows)
    sheet = np.vstack([cv2.copyMakeBorder(r, 0, 0, 0, W - r.shape[1], cv2.BORDER_CONSTANT) for r in rows])
    hdr = np.zeros((22, W, 3), np.uint8)
    for k, t in enumerate(["native crop", "lite (384 squash)", "single 1448x938", "tiled 1024", "tiled + thin max"]):
        cv2.putText(hdr, t, (k * (W // 5) + 4, 15), 0, 0.5, (255, 255, 255), 1)
    leg = "red pole, orange sign, yellow light, cyan paint, magenta curb, blue vehicle"
    cv2.putText(hdr, leg, (4, 15 + 0), 0, 0.01, (0, 0, 0), 1)
    print(save_small_png(np.vstack([hdr, sheet]), a.sheet))


def depth_maps(i, cfgs, dev):
    """{name: (log z canvas 1448x938)} for one bake-off frame (front), same fit as stage_depth."""
    import cv2, torch
    from pipeline.common import rig as crig
    from pipeline.lite import native, perceive
    from transformers import AutoModelForDepthEstimation
    rig = crig.load_rig(RS / "calib/rig.json")
    traj = crig.Trajectory(RS / "poses/ego.npz")
    f = frames()[i]
    img = native_img(i)
    H, W = img.shape[:2]
    cam = rig[f["cam"]]
    geom = perceive.CamGeom(cam)
    lab = np.where(geom.wm, cv2.imread(str(a_out_seg / f"city_{i:02d}.png"), 0), 255).astype(np.uint8)
    n_ego, h = traj.ground_plane(np.array(f["t"]))
    out = {}
    da2 = AutoModelForDepthEstimation.from_pretrained(perceive.DEP_REPO, revision=perceive.DEP_REV).to(dev).eval()
    for name, kind, width in cfgs:
        with torch.inference_mode():
            if kind == "da2":
                hh = int(round(H * width / W / 14)) * 14
                x = cv2.resize(img, (width // 14 * 14, hh), interpolation=cv2.INTER_AREA).astype(np.float32) / 255
                x = torch.from_numpy(((x - perceive.MEAN) / perceive.STD).transpose(2, 0, 1)[None].copy()).to(dev)
                disp, mode = da2(pixel_values=x).predicted_depth[0].float().cpu().numpy(), perceive.DISP_MODE[f["cam"]]
            else:
                z = native.DepthPro2Wrap(kind, dev).z(img, cam.params[0] * W / cam.width, width)
                disp, mode = np.where(np.isfinite(z) & (z > 0.5), 1.0 / np.maximum(z, 0.5), 0.0).astype(np.float32), "z"
        zg, info = perceive.metric_depth(geom, cv2.resize(disp, GRID, interpolation=cv2.INTER_AREA), lab,
                                         np.asarray(n_ego, float), float(h), mode)
        dc = cv2.resize(disp, (1448, 938), interpolation=cv2.INTER_LINEAR if disp.shape[1] < 1448 else cv2.INTER_AREA)
        q = (dc - info["b"]) / info["a"]
        zc = np.where(q > 1 / 150.0, 1.0 / np.maximum(q, 1e-9), 150.0)
        if mode == "range":
            zc = zc * cv2.resize(geom.rz.astype(np.float32), (1448, 938))
        out[name] = np.clip(zc, 1, 150)
        torch.mps.empty_cache()
    return out


def stage_sheet_depth(a):
    import cv2, torch
    from pipeline.lite.common import save_small_png
    global a_out_seg
    a_out_seg = a.out / "seg"
    cfgs = [("DA2-S 798 (lite)", "da2", 798), ("DA2-S 1596", "da2", 1596), ("DP2-S 1288", "depthpro2-s", 1288),
            ("DP2-B 1288", "depthpro2-b", 1288)]
    dev = torch.device("mps")
    rows = []
    for i, box, name in [CROPS[0], CROPS[3]]:
        maps = depth_maps(i, cfgs, dev)
        img = native_img(i)
        x0, y0, x1, y1 = box
        h = 330
        ps = [_panel(img, x0, y0, x1, y1, h)]
        for k, z in maps.items():
            c = z[y0 // 2:y1 // 2, x0 // 2:x1 // 2]
            v = np.clip((np.log(c) - np.log(5)) / (np.log(120) - np.log(5)), 0, 1)
            col = cv2.applyColorMap((255 * (1 - v)).astype(np.uint8), cv2.COLORMAP_TURBO)
            ps.append(cv2.resize(col, (ps[0].shape[1], h), interpolation=cv2.INTER_NEAREST))
            cv2.putText(ps[-1], k, (4, 16), 0, 0.5, (255, 255, 255), 1)
        rows.append(np.hstack(ps))
    W = max(r.shape[1] for r in rows)
    sheet = np.vstack([cv2.copyMakeBorder(r, 0, 0, 0, W - r.shape[1], cv2.BORDER_CONSTANT) for r in rows])
    print(save_small_png(sheet, a.sheet))


def stage_sheet_det(a):
    import cv2
    from pipeline.lite.common import save_small_png
    from pipeline.lite import native
    from pipeline.lite.bakeoff.veh import load_rfdetr
    m, _ = load_rfdetr(a.size)
    rows = []
    for i, (x0, y0, x1, y1) in [(8, (0, 580, 2200, 1000)), (4, (500, 560, 2400, 1000))]:
        bgr = cv2.imread(str(GT / f"{i:02d}_raw.jpg"))
        ps = []
        for lab, cfg in (("whole 1448", dict(width=1448)), ("1448 + tiles 1024", dict(width=1448, tile=1024))):
            d = native.rfdetr_detect(m, bgr, conf=0.4, **cfg)
            im = bgr.copy()
            for x in d:
                b = [int(v) for v in x["box"]]
                cv2.rectangle(im, (b[0], b[1]), (b[2], b[3]), (0, 255, 0), 3)
            for g in LABELS[i].get("vehicle", []):
                cv2.rectangle(im, (int(g[0] * 4), int(g[1] * 4)), (int(g[2] * 4), int(g[3] * 4)), (0, 255, 255), 2)
            crop = im[y0:y1, x0:x1]
            crop = cv2.resize(crop, (960, int(crop.shape[0] * 960 / crop.shape[1])), interpolation=cv2.INTER_AREA)
            cv2.putText(crop, f"{lab}: {len(d)} dets", (6, 20), 0, 0.6, (0, 255, 0), 2)
            ps.append(crop)
        rows.append(np.hstack(ps))
    print(save_small_png(np.vstack(rows), a.sheet))


def stage_down(a):
    """Downstream counts per variant root (voxels per class, static objects, lanes, vehicle tracks)."""
    import collections
    out = {}
    for d in sorted(a.out.glob("root*/maps/semantics/run.json")):
        root = d.parents[2]
        sem = d.parent
        z = np.load(sem / "voxels.npz")
        names = {c["id"]: c["name"] for c in json.loads(str(z["classes"]))}
        cnt = collections.Counter(names.get(int(k), str(k)) for k in z["label"])
        st = json.loads((sem / "static.json").read_text())["objects"]
        ln = json.loads((sem / "lanes.json").read_text())["lines"]
        length = collections.Counter()
        for l in ln:
            pts = np.asarray(l["points"], float)
            if len(pts) > 1:
                length[l["kind"]] += float(np.linalg.norm(np.diff(pts[:, :2], axis=0), axis=1).sum())
        vh = json.loads((sem / "vehicles.json").read_text())
        rec = dict(voxels=int(len(z["label"])), voxels_by_class={k: int(v) for k, v in cnt.most_common() if k in
                   ("pole", "traffic light", "traffic sign", "fence", "wall", "vegetation", "building", "road", "sidewalk")},
                   static_objects=dict(collections.Counter(o["kind"] for o in st)),
                   lanes={k: len([l for l in ln if l["kind"] == k]) for k in sorted({l["kind"] for l in ln})},
                   lane_length_m={k: round(v, 1) for k, v in sorted(length.items())},
                   vehicle_tracks=dict(vh["counts"]["by_class"], total=vh["counts"]["tracks"], detections=vh["counts"]["detections"],
                                       parked=vh["counts"]["parked"]))
        for f in sorted(sem.glob("vehicles-rfdetr-t*.json")):
            v = json.loads(f.read_text())
            rec[f.stem] = dict(v["counts"]["by_class"], total=v["counts"]["tracks"], detections=v["counts"]["detections"],
                               parked=v["counts"]["parked"])
        rec["timings_s"] = json.loads(d.read_text())["timings_s"]
        out[root.name] = rec
    (a.out / "downstream.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--stage", required=True, choices=["seg", "segscore", "det", "depth", "mkroot", "sheet_seg", "sheet_depth", "sheet_det", "down"])
    ap.add_argument("--sheet", type=Path)
    ap.add_argument("--name"); ap.add_argument("--masks-from"); ap.add_argument("--depth-from")
    ap.add_argument("--restrict", action="store_true")
    ap.add_argument("--front-every", type=int, default=4); ap.add_argument("--side-every", type=int, default=12)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--size", default="small")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    {"seg": stage_seg, "segscore": stage_segscore, "det": stage_det, "depth": stage_depth, "mkroot": stage_mkroot,
     "sheet_seg": stage_sheet_seg, "sheet_depth": stage_sheet_depth, "sheet_det": stage_sheet_det, "down": stage_down}[a.stage](a)


if __name__ == "__main__":
    main()
