// Clean mode, road markings: the N4 lane lines as flat ribbons just above the ground mesh, in one draw. Solid and
// dashed lane lines (white / yellow), stop lines, zebra stripes inside crosswalk polygons, and road edges as faint
// grey lines. A lane_dashed line comes as one polyline through all its dashes (the painted gaps are not in the
// data), so it is re-dashed with a standard pattern, 3 m paint / 9 m gap, starting at its first point. Ribbon edges
// are anti-aliased in the shader (the renderer has no MSAA).

import * as THREE from "three";
import type { LaneLine } from "../scene/semantics";
import { displayColour, HAZE_GLSL, type HazeUniforms } from "./semanticVoxels";

const LIFT = 0.012;
const DASH = 3.0;
const GAP = 9.0;
const WHITE = displayColour("#f1f3f5");
const YELLOW = displayColour("#e9b949");
const EDGE = displayColour("#cfd3d8");

type P2 = [number, number, number];

class Builder {
  pos: number[] = [];
  col: number[] = [];
  /** across-ribbon coordinate (-1..1) for edge anti-aliasing; 0 for fills */
  across: number[] = [];
  idx: number[] = [];
  private v(p: P2, c: THREE.Color, a: number, u: number) {
    this.pos.push(p[0], p[1], p[2] + LIFT);
    this.col.push(c.r, c.g, c.b, a);
    this.across.push(u);
    return this.pos.length / 3 - 1;
  }

  /** a ribbon of width w along an open polyline (mitred joins, capped at 2x the half width) */
  ribbon(pts: P2[], w: number, c: THREE.Color, a: number) {
    const n = pts.length;
    if (n < 2) return;
    const h = w / 2;
    const base = this.pos.length / 3;
    for (let i = 0; i < n; i++) {
      const p = pts[i];
      const d0 = i > 0 ? norm2(p[0] - pts[i - 1][0], p[1] - pts[i - 1][1]) : null;
      const d1 = i < n - 1 ? norm2(pts[i + 1][0] - p[0], pts[i + 1][1] - p[1]) : null;
      let tx: number, ty: number;
      if (d0 && d1) [tx, ty] = norm2(d0[0] + d1[0], d0[1] + d1[1]) ?? d1;
      else [tx, ty] = (d0 ?? d1)!;
      // left normal, lengthened at a join so the ribbon keeps its width
      let nx = -ty, ny = tx;
      let k = 1;
      if (d0 && d1) k = Math.min(2, 1 / Math.max(0.5, nx * -d1[1] + ny * d1[0]));
      nx *= h * k;
      ny *= h * k;
      this.v([p[0] + nx, p[1] + ny, p[2]], c, a, 1);
      this.v([p[0] - nx, p[1] - ny, p[2]], c, a, -1);
    }
    for (let i = 0; i < n - 1; i++) {
      const a0 = base + i * 2;
      this.idx.push(a0, a0 + 1, a0 + 2, a0 + 1, a0 + 3, a0 + 2);
    }
  }

  /** a filled convex polygon (fan) */
  fill(poly: P2[], c: THREE.Color, a: number) {
    if (poly.length < 3) return;
    const base = this.pos.length / 3;
    for (const p of poly) this.v(p, c, a, 0);
    for (let i = 1; i < poly.length - 1; i++) this.idx.push(base, base + i, base + i + 1);
  }
}

function norm2(x: number, y: number): [number, number] | null {
  const l = Math.hypot(x, y);
  return l > 1e-6 ? [x / l, y / l] : null;
}

/** drop consecutive duplicates (and the closing point of a closed ring) */
function clean(pts: P2[]) {
  const out: P2[] = [];
  for (const p of pts) {
    const q = out[out.length - 1];
    if (!q || Math.hypot(p[0] - q[0], p[1] - q[1]) > 1e-3) out.push(p);
  }
  return out;
}

/** pieces of a polyline lying in [s0, s1) of its arc length */
function slice(pts: P2[], cum: number[], s0: number, s1: number): P2[] {
  const at = (s: number): P2 => {
    let i = 1;
    while (i < cum.length - 1 && cum[i] < s) i++;
    const t = (s - cum[i - 1]) / Math.max(1e-9, cum[i] - cum[i - 1]);
    const a = pts[i - 1], b = pts[i];
    return [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t, a[2] + (b[2] - a[2]) * t];
  };
  const out: P2[] = [at(s0)];
  for (let i = 0; i < pts.length; i++) if (cum[i] > s0 && cum[i] < s1) out.push(pts[i]);
  out.push(at(s1));
  return out;
}

function dashes(pts: P2[]): P2[][] {
  const cum = [0];
  for (let i = 1; i < pts.length; i++) cum.push(cum[i - 1] + Math.hypot(pts[i][0] - pts[i - 1][0], pts[i][1] - pts[i - 1][1]));
  const L = cum[cum.length - 1];
  // a single painted dash (or a short piece) is drawn whole
  if (L <= DASH * 1.5) return [pts];
  const out: P2[][] = [];
  for (let s = 0; s < L; s += DASH + GAP) out.push(slice(pts, cum, s, Math.min(L, s + DASH)));
  return out;
}

/** clip a convex polygon by the half plane a*x + b*y <= c (Sutherland-Hodgman) */
function clipHalf(poly: P2[], a: number, b: number, c: number): P2[] {
  const out: P2[] = [];
  for (let i = 0; i < poly.length; i++) {
    const p = poly[i], q = poly[(i + 1) % poly.length];
    const dp = a * p[0] + b * p[1] - c, dq = a * q[0] + b * q[1] - c;
    if (dp <= 0) out.push(p);
    if (dp * dq < 0) {
      const t = dp / (dp - dq);
      out.push([p[0] + (q[0] - p[0]) * t, p[1] + (q[1] - p[1]) * t, p[2] + (q[2] - p[2]) * t]);
    }
  }
  return out;
}

/** zebra stripes inside a crosswalk polygon: parallel to its short axis (the direction of travel), 0.5 m wide
 *  every 1.1 m along its long axis */
function zebra(poly: P2[], B: Builder) {
  const n = poly.length;
  let cx = 0, cy = 0;
  for (const p of poly) { cx += p[0]; cy += p[1]; }
  cx /= n; cy /= n;
  let sxx = 0, sxy = 0, syy = 0;
  for (const p of poly) {
    const dx = p[0] - cx, dy = p[1] - cy;
    sxx += dx * dx; sxy += dx * dy; syy += dy * dy;
  }
  const th = 0.5 * Math.atan2(2 * sxy, sxx - syy);
  const ux = Math.cos(th), uy = Math.sin(th); // long axis
  let lo = Infinity, hi = -Infinity;
  for (const p of poly) {
    const t = (p[0] - cx) * ux + (p[1] - cy) * uy;
    lo = Math.min(lo, t);
    hi = Math.max(hi, t);
  }
  const W = 0.55, P = 1.1;
  const span = hi - lo;
  const k = Math.max(1, Math.floor((span + P - W) / P));
  const start = lo + (span - ((k - 1) * P + W)) / 2;
  const off = cx * ux + cy * uy;
  for (let i = 0; i < k; i++) {
    const t0 = start + i * P;
    let s = clipHalf(poly, ux, uy, off + t0 + W);
    s = clipHalf(s, -ux, -uy, -(off + t0));
    B.fill(s, WHITE, 0.92);
  }
}

export function buildLanes(lines: LaneLine[], haze: HazeUniforms) {
  const B = new Builder();
  for (const l of lines) {
    const pts = clean(l.points ?? []);
    if (pts.length < 2) continue;
    const c = l.color === "yellow" ? YELLOW : WHITE;
    switch (l.kind) {
      case "crosswalk":
        if (pts.length >= 3) zebra(pts, B);
        break;
      case "stop_line":
        B.ribbon(pts, THREE.MathUtils.clamp(l.width_m || 0.4, 0.3, 0.6), WHITE, 0.95);
        break;
      case "road_edge":
        B.ribbon(pts, 0.12, EDGE, 0.5);
        break;
      case "lane_dashed":
        for (const d of dashes(pts)) B.ribbon(d, THREE.MathUtils.clamp(l.width_m || 0.15, 0.14, 0.22), c, 0.95);
        break;
      default:
        B.ribbon(pts, THREE.MathUtils.clamp(l.width_m || 0.15, 0.14, 0.22), c, 0.95);
    }
  }
  // positions relative to the first point (float precision far from the origin)
  const o = B.pos.length ? new THREE.Vector3(B.pos[0], B.pos[1], B.pos[2]) : new THREE.Vector3();
  const pos = new Float32Array(B.pos.length);
  for (let i = 0; i < pos.length; i += 3) {
    pos[i] = B.pos[i] - o.x;
    pos[i + 1] = B.pos[i + 1] - o.y;
    pos[i + 2] = B.pos[i + 2] - o.z;
  }
  const geo = new THREE.BufferGeometry();
  geo.setAttribute("position", new THREE.BufferAttribute(pos, 3));
  geo.setAttribute("color", new THREE.BufferAttribute(new Float32Array(B.col), 4));
  geo.setAttribute("across", new THREE.BufferAttribute(new Float32Array(B.across), 1));
  geo.setIndex(B.pos.length / 3 > 65535 ? new THREE.Uint32BufferAttribute(B.idx, 1) : new THREE.Uint16BufferAttribute(B.idx, 1));
  geo.computeBoundingSphere();
  const mat = new THREE.ShaderMaterial({
    uniforms: { ...haze },
    vertexShader: /* glsl */ `
      attribute vec4 color;
      attribute float across;
      varying vec4 vCol;
      varying float vAcross;
      varying vec3 vWorld;
      void main() {
        vCol = color;
        vAcross = across;
        vec4 w = modelMatrix * vec4(position, 1.0);
        vWorld = w.xyz;
        gl_Position = projectionMatrix * viewMatrix * w;
      }`,
    fragmentShader: /* glsl */ `
      ${HAZE_GLSL}
      varying vec4 vCol;
      varying float vAcross;
      varying vec3 vWorld;
      void main() {
        float u = abs(vAcross);
        float w = max(fwidth(vAcross), 1e-4);
        // soft edge one pixel wide; a ribbon thinner than a pixel fades instead of breaking up
        float a = vCol.a * clamp((1.0 - u) / w, 0.0, 1.0) * clamp(1.0 / w, 0.25, 1.0);
        if (a < 0.004) discard;
        gl_FragColor = vec4(applyHaze(vCol.rgb, vWorld), a);
      }`,
    transparent: true,
    depthWrite: false,
    polygonOffset: true,
    polygonOffsetFactor: -2,
    polygonOffsetUnits: -4,
  });
  const mesh = new THREE.Mesh(geo, mat);
  mesh.position.copy(o);
  mesh.renderOrder = 5;
  mesh.name = "semantic-lanes";
  return mesh;
}
