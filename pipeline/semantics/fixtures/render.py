"""Vectorised analytic ray-casting of the synthetic world: every pixel of a frame against all primitives."""

import numpy as np

from . import world as W

FAR = 150.0
PALETTE = {
    W.ROAD: (72, 72, 76), W.SIDEWALK: (165, 160, 150), W.BUILDING: (150, 120, 105), W.WALL: (140, 140, 150),
    W.FENCE: (120, 90, 60), W.POLE: (110, 110, 115), W.LIGHT: (40, 40, 45), W.SIGN: (215, 190, 40),
    W.VEG: (62, 110, 52), W.TERRAIN: (100, 120, 70), W.CAR: (60, 80, 150), W.SKY: (140, 180, 225),
}
LIGHT_DIR = np.array([0.4, 0.3, 0.85]) / np.linalg.norm([0.4, 0.3, 0.85])


class Caster:
    def __init__(self, P):
        self.P = P
        items = []  # (kind, data, label, obj, bounding centre, radius)
        for c, h, yaw, label, obj in P.boxes:
            items.append(("box", (c, h, yaw), label, obj, c, float(np.linalg.norm(h))))
        for cx, cy, r, z0, z1, label, obj in P.cyls:
            c = np.array([cx, cy, 0.5 * (z0 + z1)])
            items.append(("cyl", (cx, cy, r, z0, z1), label, obj, c, float(np.hypot(0.5 * (z1 - z0), r))))
        for c, r, label, obj in P.spheres:
            items.append(("sph", (c, r), label, obj, c, float(r)))
        self.items = items
        self.C = np.array([i[4] for i in items])
        self.Rb = np.array([i[5] for i in items])

    def cast(self, o, D, tmax=FAR, chunk=60000):
        """o (3,), D (N,3) unit rays (finite). Returns t, label, normal (N,3), obj. t = inf where nothing is hit."""
        N = len(D)
        t = np.full(N, np.inf)
        lab = np.full(N, W.SKY, np.uint8)
        nrm = np.zeros((N, 3), np.float32)
        obj = np.full(N, -1, np.int32)
        # ground plane z = 0
        dz = D[:, 2]
        down = dz < -1e-9
        tg = np.where(down, -o[2] / np.where(down, dz, -1.0), np.inf)
        g = down & (tg < tmax)
        t[g] = tg[g]
        nrm[g] = (0, 0, 1)
        gp = o + D[g] * tg[g, None]
        lab[g] = W.ground_label(gp[:, 0], gp[:, 1])
        w = self.C - o
        d2 = (w * w).sum(1)
        act = np.nonzero(np.sqrt(d2) - self.Rb < tmax)[0]
        for a in range(0, N, chunk):
            Dc = D[a:a + chunk]
            proj = Dc @ w[act].T
            cand = ((proj > 0) & (d2[act] - proj * proj <= self.Rb[act] ** 2)) | (d2[act] <= self.Rb[act] ** 2)
            for col, b in enumerate(act):
                idx = np.nonzero(cand[:, col])[0]
                if not len(idx):
                    continue
                kind, data, label, ob, _, _ = self.items[b]
                tt, nn = getattr(self, "_" + kind)(o, Dc[idx], data)
                gi = idx + a
                ok = np.isfinite(tt) & (tt < t[gi]) & (tt < tmax)
                gi, tt, nn = gi[ok], tt[ok], nn[ok]
                t[gi], lab[gi], nrm[gi], obj[gi] = tt, label, nn, ob
        return t, lab, nrm, obj

    @staticmethod
    def _box(o, D, data):
        c, h, yaw = data
        cy, sy = np.cos(yaw), np.sin(yaw)
        ol = np.array([cy * (o[0] - c[0]) + sy * (o[1] - c[1]), -sy * (o[0] - c[0]) + cy * (o[1] - c[1]), o[2] - c[2]])
        dl = np.stack([cy * D[:, 0] + sy * D[:, 1], -sy * D[:, 0] + cy * D[:, 1], D[:, 2]], 1)
        dl = np.where(np.abs(dl) < 1e-12, 1e-12, dl)
        t1, t2 = (-h - ol) / dl, (h - ol) / dl
        tn, tf = np.minimum(t1, t2), np.maximum(t1, t2)
        tmin, tmx = tn.max(1), tf.min(1)
        hit = (tmx >= tmin) & (tmin > 1e-4)
        ax = tn.argmax(1)
        nl = np.zeros_like(dl)
        r = np.arange(len(D))
        nl[r, ax] = -np.sign(dl[r, ax])
        n = np.stack([cy * nl[:, 0] - sy * nl[:, 1], sy * nl[:, 0] + cy * nl[:, 1], nl[:, 2]], 1)
        return np.where(hit, tmin, np.inf), n

    @staticmethod
    def _cyl(o, D, data):
        cx, cy, r, z0, z1 = data
        ox, oy = o[0] - cx, o[1] - cy
        a = D[:, 0] ** 2 + D[:, 1] ** 2
        b = ox * D[:, 0] + oy * D[:, 1]
        c = ox * ox + oy * oy - r * r
        disc = b * b - a * c
        with np.errstate(invalid="ignore", divide="ignore"):
            t = (-b - np.sqrt(disc)) / a
        z = o[2] + t * D[:, 2]
        hit = (disc > 0) & (a > 1e-12) & (t > 1e-4) & (z >= z0) & (z <= z1)
        n = np.stack([ox + t * D[:, 0], oy + t * D[:, 1], np.zeros_like(t)], 1) / r
        return np.where(hit, t, np.inf), np.nan_to_num(n)

    @staticmethod
    def _sph(o, D, data):
        c, r = data
        w = o - c
        b = D @ w
        disc = b * b - (w @ w - r * r)
        with np.errstate(invalid="ignore"):
            t = -b - np.sqrt(disc)
        hit = (disc > 0) & (t > 1e-4)
        p = o + D * np.where(hit, t, 0)[:, None]
        return np.where(hit, t, np.inf), np.nan_to_num((p - c) / r)


def shade(label, nrm, t, gcolor):
    """RGB uint8 per ray: class colour (ground uses `gcolor` (N,3) texture colours) with Lambert + haze."""
    pal = np.zeros((256, 3), np.float32)
    for k, v in PALETTE.items():
        pal[k] = v
    col = pal[label]
    ground = np.isin(label, (W.ROAD, W.SIDEWALK, W.TERRAIN)) & np.isfinite(t)
    col[ground] = gcolor[ground]
    lam = 0.55 + 0.45 * np.clip(nrm @ LIGHT_DIR, 0, 1)
    col = np.where((label == W.SKY)[:, None], col, col * lam[:, None])
    fog = 1 - np.exp(-np.where(np.isfinite(t), t, 0) / 220.0)
    col = np.where((label == W.SKY)[:, None], col, col * (1 - fog[:, None]) + np.array(PALETTE[W.SKY]) * fog[:, None])
    return np.clip(col, 0, 255).astype(np.uint8)
