"""Analytic synthetic world: road geometry, ground classes and paint, solid primitives, ground truth.

World is ENU metres, z up. The road centreline runs along +x, then bends left through a circular arc and
straightens again. (s, d) are arc length along the centreline and signed lateral offset (left positive).
Everything here is closed-form numpy, no per-point Python loops over pixels.

Simplifications: the ground is the plane z = 0 everywhere (the 12 cm curb is not modelled, sidewalk is just a
labelled strip), matching the atlas height grid which is all zeros.
"""

import numpy as np

# Cityscapes train ids (pipeline/masks/seg.py)
ROAD, SIDEWALK, BUILDING, WALL, FENCE, POLE, LIGHT, SIGN, VEG, TERRAIN, SKY = range(11)
CAR = 13
NONE = 255
CLASSES = [
    (0, "road", "#804080"), (1, "sidewalk", "#f423e8"), (2, "building", "#464646"), (3, "wall", "#66669c"),
    (4, "fence", "#be9999"), (5, "pole", "#999999"), (6, "traffic light", "#faaa1e"), (7, "traffic sign", "#dcdc00"),
    (8, "vegetation", "#6b8e23"), (9, "terrain", "#98fb98"), (10, "sky", "#4682b4"), (11, "person", "#dc143c"),
    (12, "rider", "#ff0000"), (13, "car", "#00008e"), (14, "truck", "#000046"), (15, "bus", "#003c64"),
    (16, "train", "#005064"), (17, "motorcycle", "#0000e6"), (18, "bicycle", "#770b20"),
]

# Road layout
S1, R_ARC, THETA = 55.0, 250.0, 0.30  # straight length, arc radius, arc angle (left bend)
S_END = S1 + R_ARC * THETA
LANE_W = 3.5
HALF_ROAD = 7.0
HALF_SIDEWALK = 9.5
XS = (32.0, 40.0)  # cross street s interval
EGO_D = -1.75  # ego lane centre (right-hand traffic, inner lane)
STOP_S = 24.5  # stop line (ego direction), then crosswalk, then the intersection
CROSSWALK = (26.0, 29.0)
LANES_END = STOP_S - 0.6  # lane dividers / centre line stop before the stop line
_E = np.array([S1 + R_ARC * np.sin(THETA), R_ARC * (1 - np.cos(THETA))])
_H = np.array([np.cos(THETA), np.sin(THETA)])


def center(s):
    """Centreline position (x, y) and heading at arc length s."""
    s = np.asarray(s, float)
    psi = np.clip((s - S1) / R_ARC, 0, THETA)
    x = np.where(s < S1, s, np.where(s <= S_END, S1 + R_ARC * np.sin(psi), _E[0] + (s - S_END) * _H[0]))
    y = np.where(s < S1, 0.0, np.where(s <= S_END, R_ARC * (1 - np.cos(psi)), _E[1] + (s - S_END) * _H[1]))
    return x, y, psi


def at(s, d):
    """World (x, y) and heading of the road point (s, d)."""
    x, y, psi = center(s)
    return x - d * np.sin(psi), y + d * np.cos(psi), psi


def sd(x, y):
    """Closed-form inverse of `at`: (s, d) for world points."""
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    phi = np.arctan2(x - S1, R_ARC - y)
    rho = np.hypot(x - S1, R_ARC - y)
    s2, d2 = S1 + R_ARC * phi, R_ARC - rho
    u = (x - _E[0]) * _H[0] + (y - _E[1]) * _H[1]
    v = -(x - _E[0]) * _H[1] + (y - _E[1]) * _H[0]
    return (np.where(phi < 0, x, np.where(phi <= THETA, s2, S_END + u)),
            np.where(phi < 0, y, np.where(phi <= THETA, d2, v)))


def ground_label(x, y):
    s, d = sd(x, y)
    a = np.abs(d)
    cross = (s > XS[0]) & (s < XS[1]) & (a < 45.0)
    lab = np.full(np.shape(s), TERRAIN, np.uint8)
    lab[a <= HALF_SIDEWALK] = SIDEWALK
    lab[(a <= HALF_ROAD) | cross] = ROAD
    return lab


def paint(x, y, centre="dashed"):
    """Paint code per point: 0 none, 1 white, 2 yellow."""
    s, d = sd(x, y)
    a = np.abs(d)
    out = np.zeros(np.shape(s), np.uint8)
    dash = np.mod(s, 9.0) < 3.0
    lanes_on = (s < LANES_END) | (s > XS[1])
    near_edge = np.abs(a - 6.6) < 0.075
    out[near_edge & ((s < XS[0] - 0.5) | (s > XS[1] + 0.5))] = 1
    out[(np.abs(a - LANE_W) < 0.075) & dash & lanes_on & (a < HALF_ROAD)] = 1
    if centre == "dashed":
        out[(np.abs(d) < 0.075) & dash & lanes_on] = 2
    else:  # double solid yellow
        out[(np.abs(a - 0.15) < 0.05) & lanes_on] = 2
    cw = (s >= CROSSWALK[0]) & (s <= CROSSWALK[1]) & (a <= 6.5) & (np.mod(d + 6.5, 1.0) < 0.5)
    out[cw] = 1
    out[(np.abs(s - STOP_S) < 0.2) & (d < -0.3) & (d > -6.4)] = 1
    return out


# ------------------------------------------------------------------ primitives
class Prims:
    """Box / vertical cylinder / sphere lists with labels and static-object ids."""

    def __init__(self):
        self.boxes = []  # (centre3, half3, yaw, label, obj)
        self.cyls = []  # (cx, cy, r, z0, z1, label, obj)
        self.spheres = []  # (centre3, r, label, obj)
        self.objects = []  # static truth dicts

    def box(self, c, h, yaw, label, obj=-1):
        self.boxes.append((np.array(c, float), np.array(h, float), float(yaw), label, obj))

    def cyl(self, cx, cy, r, z0, z1, label, obj=-1):
        self.cyls.append((float(cx), float(cy), r, z0, z1, label, obj))

    def sphere(self, c, r, label, obj=-1):
        self.spheres.append((np.array(c, float), r, label, obj))

    def obj(self, kind, x, y, height, yaw, size, **extra):
        self.objects.append(dict(id=len(self.objects), kind=kind, x=float(x), y=float(y), z=0.0, height=float(height),
                                 yaw=float(yaw), size=[float(v) for v in size], conf=1.0, **extra))
        return len(self.objects) - 1


def build_world():
    P = Prims()
    # street lights: pole + a 3 m arm over the road
    for s, side in [(8, -1), (62, -1), (118, -1), (90, 1)]:
        x, y, psi = at(s, side * 8.3)
        o = P.obj("street_light", x, y, 8.5, psi, [0.2, 3.2, 8.5])
        P.cyl(x, y, 0.1, 0.0, 8.5, POLE, o)
        ax, ay, _ = at(s, side * 6.8)
        P.box([ax, ay, 8.4], [0.06, 1.5, 0.06], psi, POLE, o)
    # plain utility poles
    for s, d in [(18, 10.5), (52, 10.5), (100, -10.5), (138, 10.5)]:
        x, y, psi = at(s, d)
        o = P.obj("pole", x, y, 6.5, psi, [0.2, 0.2, 6.5])
        P.cyl(x, y, 0.1, 0.0, 6.5, POLE, o)
    # traffic lights on mast arms at the far side of the intersection
    for d_pole, lights in [(-8.3, [-1.75, -5.25]), (8.3, [4.0])]:
        x, y, psi = at(41.0, d_pole)
        o = P.obj("pole", x, y, 6.2, psi, [0.25, 0.25, 6.2])
        P.cyl(x, y, 0.125, 0.0, 6.2, POLE, o)
        far = min(lights) if d_pole < 0 else max(lights)
        ax, ay, _ = at(41.0, 0.5 * (d_pole + far))
        P.box([ax, ay, 6.0], [0.07, 0.5 * abs(d_pole - far), 0.07], psi, POLE, o)
        for dl in lights:
            lx, ly, _ = at(41.0, dl)
            ol = P.obj("traffic_light", lx, ly, 5.8, psi, [0.35, 0.4, 1.0], z_bottom=4.8)
            P.box([lx, ly, 5.3], [0.175, 0.2, 0.5], psi, LIGHT, ol)
    # signs: post + plate
    for s, d in [(14, -8.2), (72, -8.2), (96, 8.2), (135, -8.2)]:
        x, y, psi = at(s, d)
        o = P.obj("sign", x, y, 2.7, psi, [0.04, 0.75, 0.75], z_bottom=1.9)
        P.cyl(x, y, 0.04, 0.0, 2.6, POLE, o)
        P.box([x, y, 2.3], [0.02, 0.375, 0.375], psi, SIGN, o)
    # buildings
    for s, d, ln, dp, h in [(20, 20, 16, 10, 11), (70, -22, 24, 12, 9), (105, 22, 20, 12, 14), (140, -21, 18, 10, 7)]:
        x, y, psi = at(s, d)
        P.box([x, y, h / 2], [ln / 2, dp / 2, h / 2], psi, BUILDING)
    # fence along the left verge, 5 m segments follow the bend
    for s in np.arange(57.5, 95, 5.0):
        x, y, psi = at(s, 11.8)
        P.box([x, y, 0.7], [2.5, 0.04, 0.7], psi, FENCE)
    # trees: trunk + sphere crown
    for s, d in [(12, 13), (26, -13), (58, 12.5), (80, -12.5), (110, 13), (125, -13.5)]:
        x, y, _ = at(s, d)
        P.cyl(x, y, 0.2, 0.0, 2.6, VEG)
        P.sphere([x, y, 4.6], 2.6, VEG)
    # parked cars in the outer right lane (movable class: left out of the voxel truth)
    for k, s in enumerate((48, 85, 124)):  # obj = -2 - car index
        x, y, psi = at(s, -5.25)
        P.box([x, y, 0.75], [2.25, 0.95, 0.45], psi, CAR, -2 - k)
        cx, cy, _ = at(s - 0.2, -5.25)
        P.box([cx, cy, 1.45], [1.2, 0.85, 0.3], psi, CAR, -2 - k)
    return P


# ------------------------------------------------------------------ ego path
def ego_path(seconds=20.0, speed=8.0, hz=36.0):
    t = np.arange(0, int(round(seconds * hz)) + 1) / hz
    s = speed * t
    x, y, psi = at(s, EGO_D)
    return t, s, x, y, psi


def pose_matrices(x, y, psi, z=0.0):
    T = np.tile(np.eye(4), (len(x), 1, 1))
    c, s_ = np.cos(psi), np.sin(psi)
    T[:, 0, 0], T[:, 0, 1], T[:, 1, 0], T[:, 1, 1] = c, -s_, s_, c
    T[:, 0, 3], T[:, 1, 3], T[:, 2, 3] = x, y, z
    return T


# ------------------------------------------------------------------ ground-truth voxels
VOXEL = 0.25
ORIGIN_Z = -VOXEL / 2  # z = 0 is the middle of voxel layer 0


def _surf_box(c, h, yaw, step, skip_bottom):
    faces = []
    for ax in range(3):
        o1, o2 = [a for a in range(3) if a != ax]
        n1 = max(2, int(np.ceil(2 * h[o1] / step)) + 1)
        n2 = max(2, int(np.ceil(2 * h[o2] / step)) + 1)
        g1, g2 = np.meshgrid(np.linspace(-h[o1], h[o1], n1), np.linspace(-h[o2], h[o2], n2), indexing="ij")
        for sgn in (-1, 1):
            if ax == 2 and sgn < 0 and skip_bottom:
                continue
            p = np.zeros((g1.size, 3))
            p[:, ax] = sgn * h[ax]
            p[:, o1], p[:, o2] = g1.ravel(), g2.ravel()
            faces.append(p)
    p = np.concatenate(faces)
    cy, sy = np.cos(yaw), np.sin(yaw)
    q = np.stack([cy * p[:, 0] - sy * p[:, 1], sy * p[:, 0] + cy * p[:, 1], p[:, 2]], 1)
    return q + c


def _surf_cyl(cx, cy, r, z0, z1, step):
    na = max(8, int(np.ceil(2 * np.pi * r / step)))
    nz = max(2, int(np.ceil((z1 - z0) / step)) + 1)
    a, z = np.meshgrid(np.linspace(0, 2 * np.pi, na, endpoint=False), np.linspace(z0, z1, nz), indexing="ij")
    return np.stack([cx + r * np.cos(a).ravel(), cy + r * np.sin(a).ravel(), z.ravel()], 1)


def _surf_sphere(c, r, step):
    n = max(50, int(4 * np.pi * r * r / step**2))
    k = np.arange(n) + 0.5
    phi = np.arccos(1 - 2 * k / n)
    th = np.pi * (1 + 5**0.5) * k
    return c + r * np.stack([np.cos(th) * np.sin(phi), np.sin(th) * np.sin(phi), np.cos(phi)], 1)


def truth_voxels(P, s_range=(-10.0, 170.0), lat=25.0, vs=VOXEL):
    """Surface voxels of every non-movable primitive plus ground cells near the ego path.
    Returns origin, ijk (N,3) int32, label uint8, n_obs uint16, obj (-1 for ground / unowned)."""
    step = vs / 3
    pts, lab, ob, pr = [], [], [], []

    def add(q, label, obj, prio):
        pts.append(q); lab.append(np.full(len(q), label)); ob.append(np.full(len(q), obj)); pr.append(np.full(len(q), prio))

    for c, h, yaw, label, obj in P.boxes:
        if label != CAR:
            add(_surf_box(c, h, yaw, step, skip_bottom=c[2] - h[2] < 0.05), label, obj, 1)
    for cx, cy, r, z0, z1, label, obj in P.cyls:
        add(_surf_cyl(cx, cy, r, z0, z1, step), label, obj, 1)
    for c, r, label, obj in P.spheres:
        add(_surf_sphere(c, r, step), label, obj, 1)
    # ground cells (voxel centres on z = 0), skipping cells under buildings / cars / fence
    ex, ey, _ = at(np.linspace(s_range[0], s_range[1], 400), EGO_D)
    gx, gy = np.meshgrid(np.arange(np.floor((ex.min() - lat - 5) / vs) * vs, ex.max() + lat + 5, vs) + vs / 2,
                         np.arange(np.floor((ey.min() - lat - 5) / vs) * vs, ey.max() + lat + 5, vs) + vs / 2)
    gx, gy = gx.ravel(), gy.ravel()
    s, d = sd(gx, gy)
    keep = (s > s_range[0]) & (s < s_range[1]) & (np.abs(d - EGO_D) <= lat)
    for c, h, yaw, label, obj in P.boxes:
        if label in (BUILDING, CAR, FENCE):
            dx, dy = gx - c[0], gy - c[1]
            u = np.cos(yaw) * dx + np.sin(yaw) * dy
            v = -np.sin(yaw) * dx + np.cos(yaw) * dy
            keep &= ~((np.abs(u) < h[0] + vs / 2) & (np.abs(v) < h[1] + vs / 2))
    gx, gy = gx[keep], gy[keep]
    pts.append(np.stack([gx, gy, np.zeros_like(gx)], 1))
    lab.append(ground_label(gx, gy)); ob.append(np.full(len(gx), -1)); pr.append(np.zeros(len(gx)))
    pts, lab, ob, pr = map(np.concatenate, (pts, lab, ob, pr))
    origin = np.array([np.floor(pts[:, 0].min() / vs) * vs, np.floor(pts[:, 1].min() / vs) * vs, ORIGIN_Z])
    ijk = np.floor((pts - origin) / vs + 1e-9).astype(np.int64)
    key = (ijk[:, 0] * 4096 + ijk[:, 1]) * 4096 + ijk[:, 2]
    order = np.lexsort((pr, key))  # highest priority last within each key
    key, ijk, lab, ob = key[order], ijk[order], lab[order], ob[order]
    last = np.r_[key[1:] != key[:-1], True]
    cnt = np.diff(np.r_[0, np.nonzero(last)[0] + 1])
    return origin, ijk[last].astype(np.int32), lab[last].astype(np.uint8), np.minimum(cnt, 65535).astype(np.uint16), ob[last]


def static_truth(P, ijk_obj):
    """N3 objects with n_voxels counted from the truth voxel owner array."""
    out = []
    for o in P.objects:
        d = dict(o)
        d["n_voxels"] = int((ijk_obj == o["id"]).sum())
        out.append(d)
    return out


def truth_lanes(centre="dashed"):
    """Truth polylines (N4), z = 0 (flat world). Dashed lines are continuous through the gaps."""
    def line(kind, color, width, pairs, closed=False):
        s, d = np.asarray(pairs, float).T
        x, y, _ = at(s, d)
        pts = np.stack([x, y, np.zeros_like(x)], 1).round(3).tolist()
        if closed:
            pts.append(pts[0])
        return dict(kind=kind, color=color, width_m=width, points=pts)

    def sample(s0, s1, d, step=2.0):
        ss = np.linspace(s0, s1, max(2, int(np.ceil((s1 - s0) / step)) + 1))
        return np.stack([ss, np.full(len(ss), d)], 1)

    out = []
    for a, b in [(-10.0, XS[0] - 0.5), (XS[1] + 0.5, 170.0)]:
        for sg in (-1, 1):
            out.append(line("lane_solid", "white", 0.15, sample(a, b, sg * 6.6)))
            out.append(line("road_edge", "white", 0.15, sample(a, b, sg * HALF_ROAD)))
    for a, b in [(-10.0, LANES_END), (XS[1], 170.0)]:
        if centre == "dashed":
            out.append(line("lane_dashed", "yellow", 0.15, sample(a, b, 0.0)))
        else:
            for sg in (-1, 1):
                out.append(line("lane_solid", "yellow", 0.1, sample(a, b, sg * 0.15)))
        for d in (-LANE_W, LANE_W):
            out.append(line("lane_dashed", "white", 0.15, sample(a, b, d)))
    out.append(line("stop_line", "white", 0.4, [[STOP_S, -6.4], [STOP_S, -0.3]]))
    out.append(line("crosswalk", "white", 0.5, [[CROSSWALK[0], -6.5], [CROSSWALK[1], -6.5],
                                                 [CROSSWALK[1], 6.5], [CROSSWALK[0], 6.5]], closed=True))
    for i, l in enumerate(out):
        l["id"] = i
    return out
