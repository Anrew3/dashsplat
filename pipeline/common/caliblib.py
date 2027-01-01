"""Calibration library: one entry per vehicle type (calib/library/<key>.json), learned drive by drive.

    python -m pipeline.common.caliblib show  [KEY]
    python -m pipeline.common.caliblib merge KEY --rig calib/rig.json [--sync calib/sync.json] [--residual-px X]
    python -m pipeline.common.caliblib seed  KEY --rig rig.json [--sync sync.json] --profile hw4-modely
                                              [--large] [--description TEXT]

An entry holds, per camera, the mean and sigma of every quantity a rig solve estimates: lens model + params,
T_ego_cam (translation m, rotation vector rad), time_offset_s, rs_readout_s. The builder (--vehicle KEY) uses
the entry instead of pipeline/lite/rig_prior.py, passes the sigmas to pipeline/lite/refine.py as priors, and after
an ACCEPTED refinement merges the refined rig back (merge()). docs/CALIBRATION.md has the format and the maths.

Merge, per scalar parameter: precision-weighted mean with a Huber weight on the innovation, drives beyond 3 sigma
rejected (not merged, the camera is flagged), sigma = 1 / sqrt(accumulated precision) but never below the
realistic floors FLOOR (1 cm, 0.1 deg, 1 ms). The between-drive spread (how much two cars of the type differ) is
tracked as well and enters both the weights and a sigma floor spread / sqrt(n). No imagery, no location, no
names: a drive is only a 12-hex hash.
"""
import argparse
import copy
import datetime
import hashlib
import json
import os
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
FORMAT = "dashsplat-calib-library"

DEG = np.pi / 180.0
FLOOR = dict(pos=0.01, rot=0.1 * DEG, time_offset_s=1e-3, rs_readout_s=1e-3)
# intrinsics floors: focal 0.1 % of f, principal point 0.5 px, distortion 1e-3 (see _param_floor)
# between-drive spread assumed for a one-drive entry (cars of one type differ by this much)
SPREAD0 = dict(pos=0.02, rot=0.3 * DEG, time_offset_s=2e-3, rs_readout_s=2e-3)
# "large" sigmas for a seed from a rig nobody validated (VO rig)
LARGE = dict(pos=0.10, rot=2.0 * DEG, time_offset_s=0.05, rs_readout_s=0.03, f_rel=0.05, c_px=12.0, k=0.2)
HUBER = 1.345
REJECT_SIGMA = 3.0
PARAM_NAMES = ["fx", "fy", "cx", "cy", "k1", "k2", "k3", "k4"]


def library_dir():
    return Path(os.environ.get("DASHSPLAT_CALIB_LIB") or REPO / "calib/library")


def entry_path(key):
    return library_dir() / f"{key}.json"


def keys():
    d = library_dir()
    return sorted(p.stem for p in d.glob("*.json")) if d.is_dir() else []


def load(key):
    p = entry_path(key)
    if not p.is_file():
        raise SystemExit(f"calibration library: no entry '{key}' in {library_dir()} (have: {', '.join(keys()) or 'none'})")
    e = json.loads(p.read_text())
    if e.get("format") != FORMAT:
        raise SystemExit(f"{p}: not a {FORMAT} file")
    return e


def save(entry):
    p = entry_path(entry["key"])
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(entry, indent=1) + "\n")
    tmp.replace(p)
    return p


def digest(entry):
    return hashlib.sha256(json.dumps(entry, sort_keys=True).encode()).hexdigest()[:12]


# ----------------------------------------------------------------------------- rotations (numpy only)
def _skew(w):
    return np.array([[0, -w[2], w[1]], [w[2], 0, -w[0]], [-w[1], w[0], 0]])


def rotvec(R):
    from pipeline.common.rig import _log
    return np.asarray(_log(np.asarray(R, float)), float)


def rot_from_vec(w):
    from pipeline.common.rig import _exp
    return np.asarray(_exp(np.asarray(w, float)), float)


# ----------------------------------------------------------------------------- scalar statistics
def _stat(mean, sigma, floor, spread, info=None, n=1):
    """mean, sigma (what a prior reads) + info (accumulated precision, unfloored) and spread (between drives)."""
    mean, sigma = float(mean), float(max(sigma, floor))
    return dict(mean=mean, sigma=sigma, info=float(info if info is not None else 1.0 / max(sigma, 1e-12) ** 2),
                spread=float(spread), n=int(n))


def _param_floor(i, mean_f):
    return [0.001 * abs(mean_f), 0.001 * abs(mean_f), 0.5, 0.5, 1e-3, 1e-3, 1e-3, 1e-3][i]


def merge_scalar(st, x, sx, floor, reject=REJECT_SIGMA):
    """One observation x (sigma sx) into stat st. Returns (new stat, status) with status ok | outlier.
    Huber weight on the standardised innovation; rejection beyond `reject` combined sigmas."""
    s_pred = float(np.sqrt(st["sigma"] ** 2 + st["spread"] ** 2 + sx ** 2))
    z = abs(x - st["mean"]) / s_pred
    if z > reject:
        return st, "outlier"
    w = 1.0 if z <= HUBER else HUBER / z
    lam = w / (sx ** 2 + st["spread"] ** 2)
    info = st["info"] + lam
    mean = (st["info"] * st["mean"] + lam * x) / info
    n = st["n"] + 1
    # running between-drive spread: pseudo-count prior (the seed spread counts as one drive), Huber weighted
    var = (st["n"] * st["spread"] ** 2 + w * (x - st["mean"]) ** 2) / (st["n"] + w)
    spread = float(np.sqrt(max(var, floor ** 2)))
    sigma = max(floor, 1.0 / np.sqrt(info), spread / np.sqrt(n))
    return dict(mean=float(mean), sigma=float(sigma), info=float(info), spread=spread, n=n), "ok"


# ----------------------------------------------------------------------------- rig <-> entry
def _cam_from_rig(c, sig, large=False):
    """Per-camera entry from a rig.json camera + a dict of sigmas {pos, rot, time_offset_s, rs_readout_s}."""
    T = np.array(c["T_ego_cam"], float)
    w = rotvec(T[:3, :3])
    par = [float(v) for v in c["params"]]
    f = par[0]
    ps = []
    for i, v in enumerate(par):
        if large:
            s = LARGE["f_rel"] * abs(f) if i < 2 else LARGE["c_px"] if i < 4 else LARGE["k"]
        else:
            s = _param_floor(i, f) * (3 if i < 2 else 2)
        ps.append(_stat(v, max(s, _param_floor(i, f)), _param_floor(i, f), _param_floor(i, f) * 2))
    out = dict(
        model=c["model"], width=int(c["width"]), height=int(c["height"]),
        params=dict(names=PARAM_NAMES[:len(par)], stats=ps),
        t_ego_cam=dict(
            translation=[_stat(T[i, 3], sig["pos"][i], FLOOR["pos"], SPREAD0["pos"]) for i in range(3)],
            rotvec=[_stat(w[i], sig["rot"][i], FLOOR["rot"], SPREAD0["rot"]) for i in range(3)]),
        time_offset_s=_stat(c["time_offset_s"], sig["time_offset_s"], FLOOR["time_offset_s"], SPREAD0["time_offset_s"]),
        rs_readout_s=_stat(c.get("rs_readout_s") or 0.0, sig["rs_readout_s"], FLOOR["rs_readout_s"],
                           SPREAD0["rs_readout_s"]))
    if c.get("mask"):
        out["mask"] = c["mask"]
    return out


def estimate_sigmas(rig_cam, sync=None, cam=None):
    """Per-drive measurement sigmas of a refined camera from refine.py's own estimate (rig.json refine_q) and
    the sync report; defaults (1.5x the floors) where the rig carries none."""
    sig = dict(pos=[0.02] * 3, rot=[0.3 * DEG] * 3, time_offset_s=0.005, rs_readout_s=0.005)
    q = (rig_cam.get("refine_q") or {}).get("estimate_sigma") or {}
    r = [q.get(f"rot_{a}_deg") for a in "xyz"]
    if all(v for v in r):
        sig["rot"] = [max(abs(v[1]), 0.1) * DEG for v in r]
    if q.get("rs_readout_ms"):
        sig["rs_readout_s"] = max(abs(q["rs_readout_ms"][1]), 1.0) * 1e-3
    if sync and cam in (sync.get("offsets_ms") or {}):
        sig["time_offset_s"] = max(abs(sync["offsets_ms"][cam][1]), 1.0) * 1e-3
    return sig


def rig_to_entry(rig, key, sync=None, large=False, profile=None, description=None, provenance=None):
    cams = {}
    for name, c in rig["cameras"].items():
        sig = (dict(pos=[LARGE["pos"]] * 3, rot=[LARGE["rot"]] * 3, time_offset_s=LARGE["time_offset_s"],
                    rs_readout_s=LARGE["rs_readout_s"]) if large else estimate_sigmas(c, sync, name))
        cams[name] = _cam_from_rig(c, sig, large)
    return dict(format=FORMAT, version=1, key=key, description=description or "",
                profile=profile or rig.get("profile") or "hw4-modely", n_drives=1,
                cameras=cams, provenance=provenance or [])


def entry_to_rig(entry, cams=None, masks_from=None):
    """dashsplat-rig document (pipeline/common/rig.py) from the entry means. masks_from: an existing rig.json whose
    mask file names are reused (the library holds no imagery; masks come from rig_prior.py --no-refine)."""
    mf = json.loads(Path(masks_from).read_text())["cameras"] if masks_from else {}
    out = {}
    for name, c in entry["cameras"].items():
        if cams is not None and name not in cams:
            continue
        T = np.eye(4)
        T[:3, :3] = rot_from_vec([s["mean"] for s in c["t_ego_cam"]["rotvec"]])
        T[:3, 3] = [s["mean"] for s in c["t_ego_cam"]["translation"]]
        out[name] = dict(model=c["model"], width=c["width"], height=c["height"],
                         params=[s["mean"] for s in c["params"]["stats"]], T_ego_cam=T.tolist(),
                         time_offset_s=c["time_offset_s"]["mean"], rs_readout_s=c["rs_readout_s"]["mean"],
                         mask=(mf.get(name) or {}).get("mask") or c.get("mask") or f"mask_{name}.png",
                         library=dict(key=entry["key"], n_drives=entry["n_drives"]))
    return dict(format="dashsplat-rig", source=f"pipeline/common/caliblib.py ({entry['key']})",
                profile=entry.get("profile"),
                note=f"Calibration library prior '{entry['key']}' ({entry['n_drives']} drive(s)); per-car "
                     f"refinement by pipeline/lite/refine.py.", cameras=out)


def prior_sigma(entry, inflate=3.0, cams=None):
    """Sigmas for refine.py priors (--prior-sigma FILE). The library sigma is the uncertainty of the TYPE mean;
    a given car also differs by the between-drive spread, so sigma_prior = inflate * hypot(sigma, spread),
    which refine.py clips to its own defaults (a library entry only ever tightens, never loosens)."""
    def p(s):
        return inflate * float(np.hypot(s["sigma"], s["spread"]))
    out = {}
    for name, c in entry["cameras"].items():
        if cams is not None and name not in cams:
            continue
        f = abs(c["params"]["stats"][0]["mean"])
        ps = c["params"]["stats"]
        out[name] = dict(
            time_offset_s=p(c["time_offset_s"]), rs_readout_s=p(c["rs_readout_s"]),
            rot=float(np.mean([p(s) for s in c["t_ego_cam"]["rotvec"]])),
            pos=float(np.mean([p(s) for s in c["t_ego_cam"]["translation"]])),
            log_f=p(ps[0]) / f, k1=p(ps[4]) if len(ps) > 4 else None, k2=p(ps[5]) if len(ps) > 5 else None,
            c=float(np.mean([p(ps[2]), p(ps[3])])))
    return dict(format="dashsplat-prior-sigma", key=entry["key"], inflate=inflate, cameras=out)


# ----------------------------------------------------------------------------- merge
def merge(entry, rig, sync=None, drive_id=None, date=None, residual_px=None, accepted=True):
    """Merge a refined rig (dict, rig.json) into the entry in place. Returns a report
    {cam: ok | flagged: [parameter names beyond 3 sigma]}. A camera with any outlier parameter is not merged at
    all (a half-merged camera would mix two solutions). accepted=False records provenance only."""
    drive_id = drive_id or hashlib.sha256(json.dumps(rig, sort_keys=True).encode()).hexdigest()[:12]
    date = date or datetime.date.today().isoformat()
    if any(p["drive_id"] == drive_id and p.get("accepted") for p in entry["provenance"]):
        return {"_skipped": f"drive {drive_id} already merged"}
    rep = {}
    if accepted:
        new = rig_to_entry(rig, entry["key"], sync)
        work = copy.deepcopy(entry)
        for name, nc in new["cameras"].items():
            if name not in work["cameras"]:
                rep[name] = "new camera (added)"
                work["cameras"][name] = nc
                continue
            oc, bad = work["cameras"][name], []
            cand = copy.deepcopy(oc)

            def go(label, st, nst, floor):
                s2, status = merge_scalar(st, nst["mean"], nst["sigma"], floor)
                if status == "outlier":
                    bad.append(label)
                return s2

            f = abs(oc["params"]["stats"][0]["mean"])
            cand["params"]["stats"] = [go(PARAM_NAMES[i], s, nc["params"]["stats"][i], _param_floor(i, f))
                                       for i, s in enumerate(oc["params"]["stats"])]
            # rotation: express the new rotation relative to the library mean so wrap-around cannot bite
            Rm = rot_from_vec([s["mean"] for s in oc["t_ego_cam"]["rotvec"]])
            Rn = rot_from_vec([s["mean"] for s in nc["t_ego_cam"]["rotvec"]])
            d = rotvec(Rn @ Rm.T)
            rv = []
            for i, s in enumerate(oc["t_ego_cam"]["rotvec"]):
                # work in the tangent space at the mean: stat mean = 0 offset, then add back
                tmp = dict(s, mean=0.0)
                s2, status = merge_scalar(tmp, float(d[i]), nc["t_ego_cam"]["rotvec"][i]["sigma"], FLOOR["rot"])
                if status == "outlier":
                    bad.append(f"rot_{'xyz'[i]}")
                rv.append(s2)
            cand["t_ego_cam"]["translation"] = [
                go(f"t_{'xyz'[i]}", s, nc["t_ego_cam"]["translation"][i], FLOOR["pos"])
                for i, s in enumerate(oc["t_ego_cam"]["translation"])]
            cand["time_offset_s"] = go("time_offset_s", oc["time_offset_s"], nc["time_offset_s"], FLOOR["time_offset_s"])
            cand["rs_readout_s"] = go("rs_readout_s", oc["rs_readout_s"], nc["rs_readout_s"], FLOOR["rs_readout_s"])
            if bad:
                rep[name] = dict(flagged=bad)
                continue
            Rmerged = rot_from_vec([s["mean"] for s in rv]) @ Rm
            wv = rotvec(Rmerged)
            cand["t_ego_cam"]["rotvec"] = [dict(s, mean=float(wv[i])) for i, s in enumerate(rv)]
            work["cameras"][name] = cand
            rep[name] = "ok"
        entry["cameras"] = work["cameras"]
        merged = sum(1 for v in rep.values() if v == "ok" or str(v).startswith("new"))
        if merged:
            entry["n_drives"] = entry.get("n_drives", 0) + 1
        accepted = merged > 0
    entry["provenance"].append(dict(drive_id=drive_id, date=date, residual_px=residual_px, accepted=bool(accepted),
                                    **({"flagged": {k: v["flagged"] for k, v in rep.items() if isinstance(v, dict)}}
                                       if any(isinstance(v, dict) for v in rep.values()) else {})))
    return rep


# ----------------------------------------------------------------------------- the refine acceptance gate
def gate(root, entry=None, max_median_px=2.0, min_inlier_pct=85.0, max_offset_sigma_ms=10.0):
    """(ok, reasons): did pipeline/lite/refine.py's result on this build deserve to be learned?
    Needs calib/sync.json + calib/rig.json written by refine.py step write. Rejected when
      * sync.json carries a status starting 'NOT ADOPTED' (refine.py's / the operator's verdict, see POSES.md),
      * a camera's final median reprojection > max_median_px or its inlier share < min_inlier_pct,
      * the final median reprojection is not below the pre-refinement one on every camera,
      * a split-half offset sigma > max_offset_sigma_ms.
    The 3-sigma test against the library itself is merge()'s: a camera beyond it is flagged and not merged."""
    root = Path(root)
    sp, rp = root / "calib/sync.json", root / "calib/rig.json"
    if not sp.is_file() or not rp.is_file():
        return False, ["calib/sync.json or calib/rig.json missing: refine.py did not finish"]
    sync, why = json.loads(sp.read_text()), []
    if str(sync.get("status", "")).upper().startswith("NOT ADOPTED"):
        why.append("sync.json status: NOT ADOPTED")
    if not any("refine_q" in c for c in json.loads(rp.read_text())["cameras"].values()):
        why.append("calib/rig.json carries no refine_q: not refined")
    rounds = sync.get("rounds") or []
    if not rounds:
        why.append("no refinement rounds recorded")
    else:
        last, before = rounds[-1]["reprojection"], sync.get("before") or {}
        for cam, r in last.items():
            if r["median_px"] > max_median_px:
                why.append(f"{cam}: median reprojection {r['median_px']:.2f} px > {max_median_px}")
            if r["inlier_pct"] < min_inlier_pct:
                why.append(f"{cam}: inliers {r['inlier_pct']:.0f} % < {min_inlier_pct:.0f} %")
            # the median, not rms_px: rms_px is an inlier RMS whose 5-sigma cut moves with the fit, so a bad start
            # (few inliers at a tight sigma) looks "better" than a good result (refine.reproj_px)
            k = "median_px" if "median_px" in r and "median_px" in before.get(cam, {}) else "rms_px"
            if cam in before and not r[k] < before[cam][k] * 1.0001:
                why.append(f"{cam}: {k[:-3]} {r[k]:.2f} px not below the pre-refinement {before[cam][k]:.2f}")
    for cam, (v, s) in (sync.get("offsets_ms") or {}).items():
        if s > max_offset_sigma_ms:
            why.append(f"{cam}: offset sigma {s:.1f} ms > {max_offset_sigma_ms}")
    return not why, why


def residual_px(root):
    """Mean over cameras of the final median reprojection residual (px), for the provenance line."""
    sp = Path(root) / "calib/sync.json"
    if not sp.is_file():
        return None
    r = (json.loads(sp.read_text()).get("rounds") or [{}])[-1].get("reprojection") or {}
    return round(float(np.mean([v["median_px"] for v in r.values()])), 3) if r else None


def learn(root, key, accepted_only=True, log=print):
    """Builder hook: gate the refined rig under `root`, merge it into library entry `key`. Nothing is merged when
    the gate rejects (the rejection is not recorded either: provenance lists merged drives and flagged ones)."""
    root = Path(root)
    entry = load(key)
    ok, why = gate(root, entry)
    if not ok:
        log(f"  calibration library '{key}': refinement not accepted, nothing merged:")
        for w in why:
            log(f"    - {w}")
        return dict(merged=False, reasons=why)
    rig = json.loads((root / "calib/rig.json").read_text())
    sync = json.loads((root / "calib/sync.json").read_text())
    rep = merge(entry, rig, sync, residual_px=residual_px(root))
    if "_skipped" in rep:
        log(f"  calibration library '{key}': {rep['_skipped']}")
        return dict(merged=False, reasons=[rep["_skipped"]])
    save(entry)
    flagged = {k: v for k, v in rep.items() if isinstance(v, dict)}
    log(f"  calibration library '{key}': merged ({entry['n_drives']} drives)"
        + (f"; flagged, not merged: {flagged}" if flagged else ""))
    return dict(merged=True, report=rep)


# ----------------------------------------------------------------------------- CLI
def _fmt(c):
    t = c["t_ego_cam"]
    return (f"  {'':14s} t [m]  " + "  ".join(f"{s['mean']:+.3f}±{s['sigma'] * 1000:.0f}mm" for s in t["translation"]) + "\n"
            f"  {'':14s} rv [deg] " + "  ".join(f"{np.degrees(s['mean']):+.2f}±{np.degrees(s['sigma']):.2f}" for s in t["rotvec"]))


def show(entry):
    print(f"{entry['key']}  profile {entry['profile']}  drives merged {entry['n_drives']}  digest {digest(entry)}")
    if entry.get("description"):
        print(f"  {entry['description']}")
    for name, c in entry["cameras"].items():
        ps = c["params"]["stats"]
        print(f"  {name:14s} {c['model']} {c['width']}x{c['height']}  f {ps[0]['mean']:.1f}±{ps[0]['sigma']:.1f}  "
              f"k1 {ps[4]['mean']:+.4f}±{ps[4]['sigma']:.4f}  offset {1000 * c['time_offset_s']['mean']:+.1f}"
              f"±{1000 * c['time_offset_s']['sigma']:.1f} ms  readout {1000 * c['rs_readout_s']['mean']:.1f}"
              f"±{1000 * c['rs_readout_s']['sigma']:.1f} ms")
        print(_fmt(c))
    print(f"  provenance: {len(entry['provenance'])} drive(s), "
          f"{sum(1 for p in entry['provenance'] if p['accepted'])} accepted")
    for p in entry["provenance"]:
        print(f"    {p['drive_id']}  {p['date']}  residual {p.get('residual_px')}  accepted {p['accepted']}"
              + (f"  flagged {p['flagged']}" if p.get("flagged") else ""))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("show")
    s.add_argument("key", nargs="?")
    m = sub.add_parser("merge")
    m.add_argument("key")
    m.add_argument("--rig", type=Path, required=True)
    m.add_argument("--sync", type=Path)
    m.add_argument("--residual-px", type=float)
    m.add_argument("--date")
    m.add_argument("--drive-id")
    s2 = sub.add_parser("seed")
    s2.add_argument("key")
    s2.add_argument("--rig", type=Path, required=True)
    s2.add_argument("--sync", type=Path)
    s2.add_argument("--profile", default=None, choices=["hw4-modely", "hw3-app"])
    s2.add_argument("--large", action="store_true", help="sigmas large: the rig was not refined / validated")
    s2.add_argument("--description", default="")
    s2.add_argument("--residual-px", type=float)
    s2.add_argument("--date")
    s2.add_argument("--force", action="store_true")
    a = ap.parse_args(argv)
    if a.cmd == "show":
        for k in ([a.key] if a.key else keys()):
            show(load(k))
        return 0
    rig = json.loads(a.rig.read_text())
    sync = json.loads(a.sync.read_text()) if a.sync else None
    if a.cmd == "seed":
        if entry_path(a.key).exists() and not a.force:
            raise SystemExit(f"{entry_path(a.key)} exists (use merge, or --force)")
        did = hashlib.sha256(a.rig.read_bytes()).hexdigest()[:12]
        prov = [dict(drive_id=did, date=a.date or datetime.date.today().isoformat(), residual_px=a.residual_px,
                     accepted=True)]
        e = rig_to_entry(rig, a.key, sync, a.large, a.profile, a.description, prov)
        print(f"wrote {save(e)}")
        return 0
    e = load(a.key)
    rep = merge(e, rig, sync, a.drive_id, a.date, a.residual_px)
    print(json.dumps(rep, indent=1))
    if "_skipped" not in rep:
        print(f"wrote {save(e)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
