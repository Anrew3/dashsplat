"""A tiny pure-torch stand-in for gsplat.rasterization (CPU), with gsplat 1.5's call signature and output layout.

Isotropic EWA approximation: sigma_px = mean(scale) * fx / Z (+ eps2d low-pass), front-to-back alpha compositing in
depth order, "RGB" / "RGB+D" (accumulated depth) / "RGB+ED" (expected depth) modes, backgrounds concatenated with a
zero depth channel, meta["means2d"] (C, N, 2) in pixels with an `absgrad` attribute filled on backward, radii (C, N, 2)
int32. Enough to test the adapter's plumbing and conventions on a Mac; NOT a numerical reference for gsplat.
"""
import torch


def rasterization(means, quats, scales, opacities, colors, viewmats, Ks, width, height, near_plane=0.01, eps2d=0.3,
                  packed=True, absgrad=False, rasterize_mode="classic", render_mode="RGB", backgrounds=None, **_):
    C = viewmats.shape[0]
    assert C == 1, "fake: one camera"
    R, t = viewmats[0, :3, :3], viewmats[0, :3, 3]
    pc = means @ R.T + t
    Z = pc[:, 2].clamp_min(1e-6)
    K = Ks[0]
    u = K[0, 0] * pc[:, 0] / Z + K[0, 2]
    v = K[1, 1] * pc[:, 1] / Z + K[1, 2]
    means2d = torch.stack([u, v], -1)[None]  # (1, N, 2)
    if means2d.requires_grad and absgrad:
        def hook(g):
            means2d.absgrad = g.abs()
            return g
        means2d.register_hook(hook)
    sig2 = (scales.mean(-1) * K[0, 0] / Z) ** 2 + eps2d
    comp = torch.ones_like(sig2)
    if rasterize_mode == "antialiased":
        comp = (sig2 - eps2d).clamp_min(1e-12) / sig2  # isotropic analogue of the Mip-Splatting factor
    ys = torch.arange(height, dtype=means.dtype) + 0.5
    xs = torch.arange(width, dtype=means.dtype) + 0.5
    yy, xx = torch.meshgrid(ys, xs, indexing="ij")
    order = torch.argsort(Z.detach())
    feat = colors
    if render_mode in ("RGB+D", "RGB+ED"):
        feat = torch.cat([colors, Z[:, None]], -1)
    img = torch.zeros(height, width, feat.shape[-1], dtype=means.dtype)
    T = torch.ones(height, width, dtype=means.dtype)
    m2 = means2d[0]
    for i in order.tolist():
        if Z[i] < near_plane:
            continue
        d2 = (xx - m2[i, 0]) ** 2 + (yy - m2[i, 1]) ** 2
        a = (opacities[i] * comp[i] * torch.exp(-0.5 * d2 / sig2[i])).clamp(max=0.999)
        img = img + (T * a)[..., None] * feat[i]
        T = T * (1 - a)
    alpha = 1 - T
    if render_mode == "RGB+ED":
        img = torch.cat([img[..., :3], img[..., 3:] / alpha[..., None].clamp_min(1e-10)], -1)
    if backgrounds is not None:
        bg = backgrounds[0]
        if bg.shape[-1] < img.shape[-1]:
            bg = torch.cat([bg, torch.zeros(img.shape[-1] - bg.shape[-1], dtype=bg.dtype)], -1)
        img = img + T[..., None] * bg
    r = (3 * sig2.sqrt()).ceil().to(torch.int32)
    radii = torch.stack([r, r], -1)[None]
    return img[None], alpha[None, ..., None], dict(means2d=means2d, radii=radii, width=width, height=height)
