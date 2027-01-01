"""MACGEN2 before/after sheets (pipeline/lite/report/macgen2-*.png, < 400 KB each):
  real   held-out photo | MACGEN (far ref as photographed, no restore) | MACGEN2 | MACGEN's reference | MACGEN2's
         reference (viewpoint-chosen, movers replaced); rows = the views where MACGEN added the most vehicle pixels
         (mac_vehcheck) and the largest false-paint drop
  chase  chase-clip frames: viewer render | MACGEN settings (m0) | MACGEN2 (stride 2), new-vehicle pixels tinted

    .venv/bin/python -m pipeline.genfill.mac_sheets2 real  $W/genwork2/real --new A-poseclean
    .venv/bin/python -m pipeline.genfill.mac_sheets2 chase $W/genwork2/c14 --frames 130,150,170
"""
import argparse, json, sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from pipeline.lite.common import save_small_png  # noqa: E402

REPORT = Path(__file__).resolve().parents[1] / "lite" / "report"
VEH = (13, 14, 15, 16, 17, 18)


def label(im, text):
    im = np.ascontiguousarray(im.copy())
    cv2.putText(im, text, (6, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 4, cv2.LINE_AA)
    cv2.putText(im, text, (6, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
    return im


def tint_new(d, inp, out, i, im):
    """magenta over output vehicle pixels with no input vehicle within 15 px (mac_vehcheck's cached labels)"""
    a, b = d / "seg-cache" / f"{inp}__{i}.png", d / "seg-cache" / f"{out}__{i}.png"
    if not (a.exists() and b.exists()):
        return im
    vin = np.isin(cv2.imread(str(a), cv2.IMREAD_UNCHANGED), VEH)
    r = max(1, int(round(15 * vin.shape[1] / 724)))
    near = cv2.dilate(vin.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))) > 0
    new = np.isin(cv2.imread(str(b), cv2.IMREAD_UNCHANGED), VEH) & ~near
    im = im.copy()
    im[new] = (0.45 * im[new] + 0.55 * np.array([255, 0, 255])).astype(np.uint8)
    return im


def rgb(p):
    return cv2.imread(str(p))[:, :, ::-1]


def real(a):
    s = a.dir
    views = {v["id"]: v for v in json.loads((s / "views.json").read_text())["views"]}
    old = json.loads((s / "vehcheck-macgen.json").read_text())
    ids = list(old["fix-far-t199"]["ids_with_new"])
    picks = (a.picks.split(",") if a.picks else ids[:3]) + ([] if a.picks else [a.extra] if a.extra else [])
    sm = lambda x: cv2.resize(x, (362, 234), interpolation=cv2.INTER_AREA)  # noqa: E731
    rows = []
    for i in picks[:4]:
        v = views[i]
        newtag = f"fix-{a.new}"
        new = rgb(s / newtag / f"{i}.png")
        rows.append(np.hstack([
            label(sm(rgb(s / "photo" / f"{i}.png")), f"held-out photo {i}"),
            label(sm(tint_new(s, "render", "fix-far-t199", i, rgb(s / "fix-far-t199" / f"{i}.png"))), "MACGEN (magenta = new vehicle)"),
            label(sm(tint_new(s, "render", newtag, i, new)), "MACGEN2"),
            label(sm(rgb(s / "ref-far" / f"{i}.png")), f"MACGEN ref {v['refs']['far']['dist']:.0f} m"),
            label(sm(rgb(s / "ref-pose-clean" / f"{i}.png")), f"MACGEN2 ref {v['refs']['pose-clean']['dist']:.0f} m, movers out")]))
    p, kb = save_small_png(np.vstack(rows)[:, :, ::-1], REPORT / "macgen2-real.png", max_kb=390)
    print(p, round(kb), "kB")


def chase(a):
    d = a.dir
    rows = []
    sm = lambda x: cv2.resize(x, (512, 288), interpolation=cv2.INTER_AREA)  # noqa: E731
    for n in [int(x) for x in a.frames.split(",")]:
        nm = f"{n:04d}"
        t = 14 + n / 30
        tiles = [label(sm(rgb(d / "render" / f"{nm}.png")), f"viewer render {t:.2f} s")]
        for tag, lab in (("m0", "MACGEN (time ref, movers kept)"), (a.new, "MACGEN2 (pose ref, movers out, stride 2)")):
            p = d / tag / f"{nm}.png"
            tiles.append(label(sm(tint_new(d, "render", tag, nm, rgb(p))) if p.exists() else np.zeros((288, 512, 3), np.uint8), lab))
        rows.append(np.hstack(tiles))
    p, kb = save_small_png(np.vstack(rows)[:, :, ::-1], REPORT / "macgen2-chase-before-after.png", max_kb=390)
    print(p, round(kb), "kB")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["real", "chase"])
    ap.add_argument("dir", type=Path)
    ap.add_argument("--new", default="S-poseclean")
    ap.add_argument("--picks")
    ap.add_argument("--extra")
    ap.add_argument("--frames", default="130,150,170")
    a = ap.parse_args()
    dict(real=real, chase=chase)[a.cmd](a)
