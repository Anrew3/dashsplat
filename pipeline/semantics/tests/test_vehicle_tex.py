"""Colour fallback of the vehicle photo atlases (vehicle_tex.py): unobserved texels hold the body colour, never black.

    .venv/bin/python -m pytest pipeline/semantics/tests/test_vehicle_tex.py -q
"""
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from pipeline.semantics import vehicle_tex as vt  # noqa: E402


def test_hex_to_bgr():
    assert vt.hex_to_bgr("#102030") == (0x30, 0x20, 0x10)
    assert vt.hex_to_bgr(None) is None and vt.hex_to_bgr("bad") is None


def test_fill_unseen_keeps_observed_and_paints_the_rest():
    tex = np.zeros((8, 8, 3), np.uint8)
    tex[:, :4] = (10, 200, 30)
    al = np.zeros((8, 8), np.float32)
    al[:, :4] = 1.0
    out = vt.fill_unseen(tex, al, (90, 80, 70))
    assert (out[:, :4] == (10, 200, 30)).all()
    assert (out[:, 4:] == (90, 80, 70)).all()
    assert vt.fill_unseen(tex, al, None) is tex


def test_atlas_has_no_black_texels_under_zero_alpha(tmp_path):
    cell = 32
    seen = np.full((cell, cell, 3), 120, np.uint8)
    # a left face with a hole, a right face never seen, rear / front missing altogether
    al = np.ones((cell, cell), np.float32)
    al[:, cell // 2:] = 0
    faces = {"left": dict(tex=seen, alpha=al, predicted=False)}
    p = tmp_path / "v.webp"
    vt.write_atlas(faces, p, cell, 100, vt.hex_to_bgr("#506070"))
    atlas = cv2.imread(str(p), cv2.IMREAD_UNCHANGED)
    assert atlas.shape == (2 * cell, 2 * cell, 4)
    unseen = atlas[..., 3] == 0
    assert unseen.mean() > 0.5
    lum = atlas[..., :3][unseen].astype(float).mean(1)
    # lossy webp, so a tolerance: the colour under alpha 0 is the paint (~ 0x50..0x70), not 0
    assert lum.min() > 40, "unobserved texels must carry the body colour, not black"


def test_paint_falls_back_to_the_rear_when_no_side():
    tex = np.full((30, 30, 3), (60, 90, 120), np.uint8)
    faces = {"rear": dict(tex=tex, alpha=np.ones((30, 30), np.float32), predicted=False)}
    assert vt.paint_colour(faces) == "#785a3c"
