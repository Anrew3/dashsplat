// Clean mode, street furniture: procedural stock models for the N3 static objects (poles, street lights with an
// arm, traffic lights on a mast arm with three lamps, signs on a post), merged into one mesh with vertex colours
// and one physically based material, so the whole layer is a single draw lit by the scene's environment. No
// third-party assets.
//
// Placement follows N3: x, y, z is the base (z = ground under the object), yaw points from the post to the arm /
// head (for a sign: the plate's facing), size = [across yaw, along yaw, height]. A traffic light is one object per
// mast: post at the base, an arm along yaw out to `head` (`arm_length` m), and a lamp head at every entry of
// `lamps` (or at `head`). Older files without `head` get a post with an arm of size[1] along yaw, or a post-mounted
// head. Lamps face the drive where it passes nearest (the only approach the footage tells us about).

import * as THREE from "three";
import { mergeGeometries } from "three/examples/jsm/utils/BufferGeometryUtils.js";
import type { StaticObject } from "../scene/semantics";

const C = {
  metal: new THREE.Color("#8c9298"),
  metalDark: new THREE.Color("#6b7177"),
  base: new THREE.Color("#5f646a"),
  housing: new THREE.Color("#2b2e33"),
  backplate: new THREE.Color("#1f2226"),
  red: new THREE.Color("#d8463c"),
  amber: new THREE.Color("#e3a53a"),
  green: new THREE.Color("#3fbf74"),
  lens: new THREE.Color("#f3f0e4"),
  signFace: new THREE.Color("#eceef0"),
  signBack: new THREE.Color("#9aa0a6"),
};

type Part = THREE.BufferGeometry;

function paint(g: THREE.BufferGeometry, c: THREE.Color): Part {
  const ng = g.index ? g.toNonIndexed() : g;
  if (ng !== g) g.dispose();
  ng.deleteAttribute("uv");
  const n = ng.getAttribute("position").count;
  const col = new Float32Array(n * 3);
  for (let i = 0; i < n; i++) col.set([c.r, c.g, c.b], i * 3);
  ng.setAttribute("color", new THREE.BufferAttribute(col, 3));
  return ng;
}

/** a box w (x) x d (y) x h (z) whose bottom centre is at (x, y, z) */
function box(w: number, d: number, h: number, x: number, y: number, z: number, c: THREE.Color) {
  return paint(new THREE.BoxGeometry(w, d, h).translate(x, y, z + h / 2), c);
}

/** a vertical cylinder from z0 to z0 + h at (x, y), radius r0 at the bottom, r1 at the top */
function cyl(r0: number, r1: number, h: number, x: number, y: number, z0: number, c: THREE.Color, seg = 12) {
  return paint(new THREE.CylinderGeometry(r1, r0, h, seg, 1).rotateX(Math.PI / 2).translate(x, y, z0 + h / 2), c);
}

/** a cylinder between two points */
function rod(a: THREE.Vector3, b: THREE.Vector3, r: number, c: THREE.Color, seg = 8) {
  const d = b.clone().sub(a);
  const g = new THREE.CylinderGeometry(r, r, d.length(), seg, 1);
  g.applyQuaternion(new THREE.Quaternion().setFromUnitVectors(new THREE.Vector3(0, 1, 0), d.clone().normalize()));
  g.translate((a.x + b.x) / 2, (a.y + b.y) / 2, (a.z + b.z) / 2);
  return paint(g, c);
}

/** parts built in a local frame (x along the yaw, z up, origin at the base) moved to the world */
function place(parts: Part[], x: number, y: number, z: number, yaw: number) {
  const m = new THREE.Matrix4().makeRotationZ(yaw).setPosition(x, y, z);
  for (const p of parts) p.applyMatrix4(m);
  return parts;
}

function pole(h: number, r: number): Part[] {
  return [box(r * 3.2, r * 3.2, 0.22, 0, 0, 0, C.base), cyl(r, r * 0.8, h, 0, 0, 0, C.metal), cyl(r * 0.8, 0.01, 0.08, 0, 0, h, C.metal)];
}

function streetLight(h: number, reach: number): Part[] {
  const r = 0.11;
  const top = h - 0.25;
  const L = THREE.MathUtils.clamp(reach, 1.2, 3.5);
  return [
    box(0.38, 0.38, 0.25, 0, 0, 0, C.base),
    cyl(r, 0.07, top, 0, 0, 0, C.metal),
    rod(new THREE.Vector3(0, 0, top - 0.05), new THREE.Vector3(L * 0.55, 0, top + 0.2), 0.045, C.metal),
    rod(new THREE.Vector3(L * 0.55, 0, top + 0.2), new THREE.Vector3(L, 0, top + 0.22), 0.045, C.metal),
    box(0.75, 0.3, 0.12, L, 0, top + 0.12, C.metalDark),
    box(0.6, 0.22, 0.02, L, 0, top + 0.1, C.lens),
  ];
}

/** a three-lamp head, lamps facing local +x, its top at z */
function lightHead(z: number): Part[] {
  const H = 1.05;
  const parts = [box(0.34, 0.34, H, 0, 0, z - H, C.housing), box(0.05, 0.58, H + 0.24, -0.19, 0, z - H - 0.12, C.backplate)];
  const lamps = [C.red, C.amber, C.green];
  for (let i = 0; i < 3; i++) {
    const lz = z - 0.2 - i * 0.33;
    const g = new THREE.CylinderGeometry(0.105, 0.105, 0.04, 14, 1).rotateZ(Math.PI / 2).translate(0.18, 0, lz);
    parts.push(paint(g, lamps[i]));
    // visor
    parts.push(box(0.12, 0.26, 0.025, 0.24, 0, lz + 0.12, C.housing));
  }
  return parts;
}

type Ctx = { faceAt: (x: number, y: number) => number };

function trafficLight(o: StaticObject, ctx: Ctx): Part[] {
  const h = Math.max(3, o.height);
  const out: Part[] = [];
  if (o.head && o.head.length === 3) {
    // N3 mast: post + arm along yaw to the farthest head + a lamp head at every lamp centre
    const lamps = o.lamps?.length ? o.lamps : [o.head];
    const L = Math.max(0, o.arm_length ?? Math.hypot(o.head[0] - o.x, o.head[1] - o.y));
    const lampTop = (c: [number, number, number]) => c[2] - o.z + 0.52;    // head ~1.05 m tall around its centre
    if (L < 0.6) {
      // post-mounted: the post stops under the head
      const top = lampTop(o.head);
      out.push(...place(pole(Math.max(1.5, top - 1.1), 0.08), o.x, o.y, o.z, 0));
      out.push(...place(lightHead(top), o.x, o.y, o.z, ctx.faceAt(o.x, o.y)));
      return out;
    }
    const armZ = THREE.MathUtils.clamp(Math.max(...lamps.map(lampTop)) + 0.08, 1.5, h - 0.15);
    out.push(...place([...pole(h, 0.13), rod(new THREE.Vector3(0, 0, armZ - 0.1), new THREE.Vector3(L, 0, armZ), 0.07, C.metal)], o.x, o.y, o.z, o.yaw));
    for (const c of lamps) out.push(...place(lightHead(Math.min(lampTop(c), armZ)), c[0], c[1], o.z, ctx.faceAt(c[0], c[1])));
    return out;
  }
  // older files: no head position, only yaw and the footprint along it
  const face = ctx.faceAt(o.x, o.y);
  const reach = (o.size?.[1] ?? 0) - 0.3;
  if (reach > 1.2) {
    const L = Math.min(reach, 9);
    out.push(...place([...pole(h, 0.13), rod(new THREE.Vector3(0, 0, h - 0.3), new THREE.Vector3(L, 0, h - 0.2), 0.07, C.metal)], o.x, o.y, o.z, o.yaw));
    const hx = o.x + Math.cos(o.yaw) * L, hy = o.y + Math.sin(o.yaw) * L;
    out.push(...place(lightHead(h - 0.25), hx, hy, o.z, face));
    return out;
  }
  out.push(...place(pole(Math.max(1.5, h - 1.1), 0.08), o.x, o.y, o.z, 0));
  out.push(...place(lightHead(h), o.x, o.y, o.z, face));
  return out;
}

function sign(o: StaticObject): Part[] {
  const h = Math.max(1.5, o.height);
  const w = THREE.MathUtils.clamp(o.size?.[0] ?? 0.75, 0.6, 1.2);
  const ph = THREE.MathUtils.clamp(w * 0.95, 0.6, 0.95);
  return place([
    cyl(0.04, 0.04, h - 0.05, 0, 0, 0, C.metal, 8),
    box(0.03, w, ph, 0.05, 0, h - ph, C.signBack),
    box(0.012, w - 0.04, ph - 0.04, 0.072, 0, h - ph + 0.02, C.signFace),
  ], o.x, o.y, o.z, o.yaw);
}

export function buildObjects(objects: StaticObject[], ctx: Ctx) {
  const parts: Part[] = [];
  for (const o of objects) {
    if (!Number.isFinite(o.x) || !Number.isFinite(o.y)) continue;
    const z = Number.isFinite(o.z) ? o.z : 0;
    const ob = { ...o, z };
    if (o.kind === "pole") parts.push(...place(pole(Math.max(1, o.height), 0.09), o.x, o.y, z, 0));
    else if (o.kind === "street_light") parts.push(...place(streetLight(Math.max(3, o.height), (o.size?.[1] ?? 2.2) - 0.25), o.x, o.y, z, o.yaw));
    else if (o.kind === "sign") parts.push(...sign(ob));
    else if (o.kind === "traffic_light") parts.push(...trafficLight(ob, ctx));
  }
  if (!parts.length) return null;
  // positions relative to the first object (float precision far from the origin)
  const o = new THREE.Vector3(objects[0].x, objects[0].y, 0);
  for (const p of parts) p.translate(-o.x, -o.y, 0);
  const geo = mergeGeometries(parts, false);
  for (const p of parts) p.dispose();
  if (!geo) return null;
  geo.computeBoundingSphere();
  const mesh = new THREE.Mesh(geo, new THREE.MeshStandardMaterial({ vertexColors: true, roughness: 0.55, metalness: 0.3, envMapIntensity: 0.9 }));
  mesh.position.copy(o);
  mesh.name = "semantic-objects";
  return mesh;
}
