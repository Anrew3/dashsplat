"""Small helpers shared by the lite stages (no model code)."""
import io, json, os
from pathlib import Path

import numpy as np

GRID = (724, 469)  # depth / mask grid (W, H) used by every camera


def lens_artefacts(root, cam, n):
    """V14 per-lens static image artefacts (pipeline/lite/lens_artefacts.py): bool mask on GRID, True = raindrop,
    dirt, glare or vignette edge (not the scene); None when the build has no masks/lens for this frame."""
    p = Path(root) / f"masks/lens/{cam}/{int(n):06d}.png"
    if not p.exists():
        return None
    import cv2
    m = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
    return None if m is None else m > 0


def atomic_write_bytes(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".tmp{os.getpid()}")
    tmp.write_bytes(data)
    os.replace(tmp, path)


def atomic_write_json(path, obj, indent=None):
    atomic_write_bytes(path, json.dumps(obj, indent=indent).encode())


def png_bytes(arr):
    import cv2
    ok, buf = cv2.imencode(".png", arr)
    assert ok
    return buf.tobytes()


def atomic_imwrite(path, arr):
    atomic_write_bytes(path, png_bytes(arr))


def atomic_save_npy(path, arr):
    b = io.BytesIO()
    np.save(b, arr)
    atomic_write_bytes(path, b.getvalue())


def save_small_png(img_bgr, path, max_kb=400, colors=192):
    """Palette PNG under max_kb (shrinks the image until it fits). Returns (path, kB)."""
    from PIL import Image
    im = Image.fromarray(np.ascontiguousarray(img_bgr[..., ::-1]))
    while True:
        b = io.BytesIO()
        im.quantize(colors=colors, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE).save(
            b, "PNG", optimize=True)
        if b.tell() <= max_kb * 1024 or im.width < 400:
            break
        im = im.resize((int(im.width * 0.85), int(im.height * 0.85)), Image.LANCZOS)
    atomic_write_bytes(path, b.getvalue())
    return path, b.tell() / 1024
