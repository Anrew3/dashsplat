"""V14: the backdrop fills a mover's hole (no vehicle-shaped window onto the sky), and lens artefact masks load.

    .venv/bin/python -m pytest pipeline/lite/tests/test_v14.py -q
"""
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from pipeline.lite import backdrop as bd  # noqa: E402
from pipeline.lite.common import GRID, lens_artefacts  # noqa: E402


def _pano(W=256, H=64, mover=True):
    p = bd.Pano(W, H)
    C = np.zeros((H, W, 4), np.float32)
    C[..., 0], C[..., 1], C[..., 2], C[..., 3] = 0.3, 0.5, 0.2, 1.0          # green scenery everywhere
    Wf = np.ones((H, W), np.float32)
    Wf[20:56, 100:140] = 0                                                 # a hole where a truck stood
    C[20:56, 100:140] = 0
    p.C[:] = (C * Wf[..., None]).reshape(-1, 4)
    p.Wf[:] = Wf.ravel()
    p.Wv[:] = 1.0
    if mover:
        m = np.zeros(p.vshape, np.float32)
        m[20 // 8:56 // 8, 100 // 8:140 // 8] = 1.0
        p.Wm[:] = m.ravel()
    return p


def test_mover_hole_is_filled():
    C, a = bd.finish(_pano(), 256, 64, 0.35, (-6.0, 36.0))
    assert a[25:50, 108:132].min() > 0.9
    assert np.abs(C[30:45, 110:130] - np.array([0.3, 0.5, 0.2])).max() < 0.08


def test_hole_without_mover_stays_open():
    C, a = bd.finish(_pano(mover=False), 256, 64, 0.35, (-6.0, 36.0))
    assert a[25:35, 112:128].max() < 0.5


def test_lens_artefacts_loader(tmp_path):
    assert lens_artefacts(tmp_path, "front", 3) is None
    d = tmp_path / "masks/lens/front"
    d.mkdir(parents=True)
    m = np.zeros(GRID[::-1], np.uint8)
    m[:10, :20] = 255
    cv2.imwrite(str(d / "000003.png"), m)
    got = lens_artefacts(tmp_path, "front", 3)
    assert got.shape == GRID[::-1] and got.sum() == 200
