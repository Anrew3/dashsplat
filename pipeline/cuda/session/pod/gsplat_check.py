"""Smoke check of the GPU-tier render adapter (pipeline/lite/splat_fit.gsplat_render) on the real gsplat + CUDA.

Builds 3 gaussians in front of a pinhole, renders through the adapter, and checks against closed-form expectations:
  - the brightest pixel of each splat lands at its projection (fx X/Z + cx) within 1 px
  - final_T is 1 where nothing is drawn and < 1 under the splats; image finite and in [0, 1] on a black background
  - depth is the alpha-weighted expected depth (metalsplat's convention: divide by 1 - final_T to normalise) and,
    normalised, equals Z within 1 % under a splat
  - backward gives finite, non-zero gradients on means / colours, and post_backward() fills the AbsGS accumulator
    (pixel units, like metalsplat's)
Run by the smoke job (`.venv`); on the Mac the same function runs against a fake gsplat (tests/test_session.py).
"""
from types import SimpleNamespace


def scene(torch, dev):
    means = torch.tensor([[0.0, 0.0, 5.0], [1.0, 0.5, 8.0], [-1.5, -0.4, 6.0]], device=dev, requires_grad=True)
    quats = torch.tensor([[1.0, 0, 0, 0]] * 3, device=dev)
    scales = torch.full((3, 3), 0.08, device=dev)
    opac = torch.full((3,), 0.95, device=dev)
    cols = torch.tensor([[1.0, 0.2, 0.2], [0.2, 1.0, 0.2], [0.2, 0.2, 1.0]], device=dev, requires_grad=True)
    model = SimpleNamespace(means=means, quats=quats, scales=scales, opacities=opac, colors=cols, sh_degree=0)
    cam = SimpleNamespace(R_wc=torch.eye(3, device=dev), t_wc=torch.zeros(3, device=dev), fx=300.0, fy=300.0,
                          cx=160.0, cy=120.0, img_width=320, img_height=240)
    return model, cam


def run(render=None, dev=None):
    import torch
    if render is None:
        from pipeline.lite.splat_fit import gsplat_render as render
    dev = dev or ("cuda" if torch.cuda.is_available() else "cpu")
    model, cam = scene(torch, dev)
    acc = torch.zeros(3, device=dev)
    r = render(model, cam, background=torch.zeros(3, device=dev), return_aux=True, abs_grad_accum=acc)
    img = r.image
    assert img.shape == (240, 320, 3), img.shape
    assert torch.isfinite(img).all() and img.min() >= -1e-4 and img.max() <= 1 + 1e-4
    ft = r.final_T
    assert abs(float(ft[5, 5]) - 1.0) < 1e-3, "final_T should be 1 where nothing is drawn"
    out = {}
    for k in range(3):
        X, Y, Z = [float(v) for v in model.means[k].detach()]
        u, v = cam.fx * X / Z + cam.cx, cam.fy * Y / Z + cam.cy
        lum = img[..., k]
        y0, x0 = int(round(v)), int(round(u))
        win = lum[y0 - 4:y0 + 5, x0 - 4:x0 + 5]
        dy, dx = divmod(int(win.argmax()), win.shape[1])
        err = ((x0 - 4 + dx - u + 0.5) ** 2 + (y0 - 4 + dy - v + 0.5) ** 2) ** 0.5
        assert err <= 1.5, f"splat {k} peak {err:.2f} px from its projection"
        a = 1 - float(ft[y0, x0])
        assert a > 0.3, f"splat {k}: alpha {a:.2f} at its centre"
        z = float(r.depth[y0, x0]) / a
        assert abs(z - Z) / Z < 0.01, f"splat {k}: normalised depth {z:.3f} vs Z {Z}"
        out[f"splat{k}"] = dict(peak_err_px=round(err, 2), alpha=round(a, 3), depth=round(z, 3))
    img.sum().backward()
    if getattr(r, "post_backward", None):
        r.post_backward()
    assert torch.isfinite(model.means.grad).all() and float(model.means.grad.abs().sum()) > 0
    assert float(model.colors.grad.abs().sum()) > 0
    assert float(acc.sum()) > 0, "AbsGS accumulator not filled"
    out["absgrad_sum"] = round(float(acc.sum()), 6)
    return out


if __name__ == "__main__":
    import json
    print(json.dumps(run()))
