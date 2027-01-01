// Tree crowns from above (task TOP): semantics/canopy.json + canopy.png + canopy.bin, written by
// pipeline/lite/canopy.py. No camera on the car ever sees a crown from above, so the crown splats (flagged per splat
// at export, packed into the time texel: tileCodec.ts) are only right from road level; looking down they are
// streaky green smears. As the camera pitches down (map view, the crane's top, a high orbit) those splats fade out
// (splatShader.ts, SplatGlobals.topView) and this height field fades in: a soft dome per crown in the crown splats'
// own colours, lit by the overcast sky with a little leaf-clump relief. It is `predicted` content (the tops were
// never seen) and reads that way in Memory mode / with ?predicted=1 (a violet wash, like the atlas's). The chase
// view never shows it: fade 0 below about 38 degrees of pitch. ?canopy=0 turns both off.

import * as THREE from "three";
import { GRADE_GLSL, NIGHT_GLSL, type SplatGlobals } from "./splatShader";

export type CanopyJson = {
  format: "dashsplat-canopy";
  version: number;
  predicted: boolean;
  x0: number;
  y0: number;
  nx: number;
  ny: number;
  cell: number;
  z0: number;
  height: string;
  colour: string;
  crowns: number;
};

/** 0 at the chase view's pitch, 1 looking (nearly) straight down: sin(pitch below the horizon) 0.62 -> 0.87 */
export function topViewFade(cam: THREE.Camera) {
  const d = new THREE.Vector3();
  cam.getWorldDirection(d);
  return THREE.MathUtils.smoothstep(-d.z, 0.62, 0.87);
}

const CHUNK = 64;

const vert = /* glsl */ `
attribute float ao;
varying vec2 vUv;
varying vec3 vW;
varying vec3 vN;
varying float vAo;
void main() {
  vUv = uv;
  vAo = ao;
  vN = normal;
  vec4 w = modelMatrix * vec4(position, 1.0);
  vW = w.xyz;
  gl_Position = projectionMatrix * viewMatrix * w;
}`;

const frag = /* glsl */ `
uniform sampler2D map;
uniform vec4 GR;
uniform vec4 G2;
uniform vec4 P;
uniform vec4 F;
uniform vec4 HC;
uniform vec3 fogColor;
uniform vec4 car;
uniform vec4 lights;
/** x fade 0..1, y 1 = core pass (opaque texels, writes depth), 0 = the soft rim; z predicted wash 0..1 */
uniform vec4 C;
varying vec2 vUv;
varying vec3 vW;
varying vec3 vN;
varying float vAo;
${GRADE_GLSL}
${NIGHT_GLSL}
float h21(vec2 p) { p = fract(p * vec2(123.34, 456.21)); p += dot(p, p + 45.32); return fract(p.x * p.y); }
float vnoise(vec2 p) {
  vec2 i = floor(p), f = fract(p);
  vec2 u = f * f * (3.0 - 2.0 * f);
  return mix(mix(h21(i), h21(i + vec2(1, 0)), u.x), mix(h21(i + vec2(0, 1)), h21(i + vec2(1, 1)), u.x), u.y);
}
void main() {
  vec4 tx = texture2D(map, vUv);
  float a = tx.a;
  if (C.y > 0.5 ? a < 0.9 : (a >= 0.9 || a < 0.01)) discard;
  vec3 rgb = tx.rgb;
  // the side views' foliage is lit from the side and greyed by the sky behind it: a little more colour from above
  float l = dot(rgb, vec3(0.3, 0.59, 0.11));
  rgb = clamp(mix(vec3(l), rgb, 1.25), 0.0, 1.0);
  if (GR.w > 0.0) rgb = rsGrade(rgb, GR, G2);
  // overcast light from above, a soft key from the south-east, leaf clumps at two scales, darker in the hollows
  vec3 n = normalize(vN);
  float clump = 0.6 * vnoise(vW.xy * 1.1) + 0.4 * vnoise(vW.xy * 2.9 + 7.0);
  float sh = (0.66 + 0.34 * n.z) * (0.86 + 0.16 * dot(n, normalize(vec3(0.4, -0.5, 0.75))));
  sh *= mix(0.74, 1.12, clump) * mix(0.78, 1.0, vAo);
  rgb *= sh;
  // predicted (never observed): the atlas's quiet violet wash when asked for
  float lp = dot(rgb, vec3(0.3, 0.59, 0.11));
  rgb = mix(rgb, vec3(lp * 0.55 + 0.22, lp * 0.45 + 0.18, lp * 0.6 + 0.42), 0.55 * C.z);
  if (P.y > 0.0) rgb = rsNight(rgb, vW, car, lights, P.y);
  float dH = length(vW.xy - HC.xy);
  float hz = smoothstep(F.x, F.y, dH);
  float hk = F.z * hz * (2.0 - hz);
  rgb = mix(rgb, fogColor, hk * (1.0 - F.w));
  float alpha = (C.y > 0.5 ? 1.0 : a) * C.x * (1.0 - hk * F.w);
  gl_FragColor = vec4(rgb, alpha);
}`;

type Chunk = { core: THREE.Mesh; rim: THREE.Mesh; cx: number; cy: number };

export class CanopyLayer {
  readonly group = new THREE.Group();
  private readonly chunks: Chunk[] = [];
  private readonly uniforms: Record<string, THREE.IUniform>;
  private readonly C = new THREE.Vector4(0, 1, 0, 0);
  stats = { crowns: 0, chunks: 0, triangles: 0, fade: 0 };

  private constructor(j: CanopyJson, heights: Uint16Array, img: ImageBitmap, G: SplatGlobals) {
    this.group.name = "canopy";
    this.stats.crowns = j.crowns;
    const tex = new THREE.Texture(img);
    tex.flipY = false; // row 0 = the south edge (y0), v = row / ny
    tex.colorSpace = THREE.NoColorSpace;
    tex.minFilter = THREE.LinearMipmapLinearFilter;
    tex.generateMipmaps = true;
    tex.needsUpdate = true;
    this.uniforms = {
      map: { value: tex },
      GR: { value: G.grade.value },
      G2: { value: G.grade2.value },
      P: { value: G.params.value },
      F: { value: G.fog.value },
      HC: { value: G.hazeCentre.value },
      fogColor: { value: G.fogColor.value },
      car: { value: G.car.value },
      lights: { value: G.lights.value },
      C: { value: this.C },
    };
    this.build(j, heights, img);
  }

  static async load(base: string, G: SplatGlobals) {
    try {
      const r = await fetch(base + "semantics/canopy.json");
      if (!r.ok) return null;
      const j = (await r.json()) as CanopyJson;
      if (j.format !== "dashsplat-canopy" || j.version !== 1) return null;
      const [bin, img] = await Promise.all([
        fetch(base + "semantics/" + j.height).then((x) => (x.ok ? x.arrayBuffer() : Promise.reject())),
        fetch(base + "semantics/" + j.colour).then((x) => x.blob()).then((b) => createImageBitmap(b, { colorSpaceConversion: "none", premultiplyAlpha: "none" })),
      ]);
      return new CanopyLayer(j, new Uint16Array(bin), img, G);
    } catch {
      return null;
    }
  }

  private build(j: CanopyJson, H: Uint16Array, img: ImageBitmap) {
    const { nx, ny, cell, x0, y0, z0 } = j;
    // alpha per cell, read back from the colour image
    const cv = new OffscreenCanvas(nx, ny);
    const cx2 = cv.getContext("2d", { willReadFrequently: true })!;
    cx2.drawImage(img, 0, 0);
    const px = cx2.getImageData(0, 0, nx, ny).data;
    const A = (i: number, k: number) => px[(k * nx + i) * 4 + 3];
    // height of a vertex: its own, else the highest neighbour's (rim cells outside the footprint)
    const zAt = (i: number, k: number) => {
      const h = H[k * nx + i];
      if (h > 0) return h;
      let m = 0;
      for (let dk = -1; dk <= 1; dk++) for (let di = -1; di <= 1; di++) {
        const a = i + di, b = k + dk;
        if (a >= 0 && b >= 0 && a < nx && b < ny) m = Math.max(m, H[b * nx + a]);
      }
      return m;
    };
    for (let k0 = 0; k0 < ny - 1; k0 += CHUNK) {
      for (let i0 = 0; i0 < nx - 1; i0 += CHUNK) {
        const k1 = Math.min(ny - 1, k0 + CHUNK), i1 = Math.min(nx - 1, i0 + CHUNK);
        const w = i1 - i0 + 1;
        const quads: number[] = [];
        for (let k = k0; k < k1; k++) for (let i = i0; i < i1; i++) {
          if (A(i, k) || A(i + 1, k) || A(i, k + 1) || A(i + 1, k + 1)) quads.push((k - k0) * w + (i - i0));
        }
        if (!quads.length) continue;
        const nv = w * (k1 - k0 + 1);
        const pos = new Float32Array(nv * 3), uv = new Float32Array(nv * 2), ao = new Float32Array(nv);
        const ox = x0 + (i0 + 0.5) * cell, oy = y0 + (k0 + 0.5) * cell;
        let zmax = -Infinity, zmin = Infinity;
        for (let k = k0; k <= k1; k++) for (let i = i0; i <= i1; i++) {
          const v = (k - k0) * w + (i - i0);
          const z = zAt(i, k) / 100;
          pos[v * 3] = (i - i0) * cell;
          pos[v * 3 + 1] = (k - k0) * cell;
          pos[v * 3 + 2] = z;
          uv[v * 2] = (i + 0.5) / nx;
          uv[v * 2 + 1] = (k + 0.5) / ny;
          if (z > 0) { zmax = Math.max(zmax, z); zmin = Math.min(zmin, z); }
        }
        // hollows read darker: height against the neighbourhood's (2 m) mean
        for (let k = k0; k <= k1; k++) for (let i = i0; i <= i1; i++) {
          const v = (k - k0) * w + (i - i0);
          let s = 0, n = 0;
          for (let d = -5; d <= 5; d += 5) for (let e = -5; e <= 5; e += 5) {
            const a = i + e, b = k + d;
            if (a >= 0 && b >= 0 && a < nx && b < ny && H[b * nx + a] > 0) { s += H[b * nx + a] / 100; n++; }
          }
          ao[v] = n ? THREE.MathUtils.clamp(0.6 + (pos[v * 3 + 2] - s / n) * 0.5, 0, 1) : 1;
        }
        const idx = new Uint32Array(quads.length * 6);
        quads.forEach((q, n) => {
          idx.set([q, q + 1, q + w, q + 1, q + w + 1, q + w], n * 6);
        });
        const g = new THREE.BufferGeometry();
        g.setAttribute("position", new THREE.BufferAttribute(pos, 3));
        g.setAttribute("uv", new THREE.BufferAttribute(uv, 2));
        g.setAttribute("ao", new THREE.BufferAttribute(ao, 1));
        g.setIndex(new THREE.BufferAttribute(idx, 1));
        g.computeVertexNormals();
        g.computeBoundingSphere();
        const core = new THREE.Mesh(g, this.material(true));
        const rim = new THREE.Mesh(g, this.material(false));
        for (const m of [core, rim]) {
          m.position.set(ox, oy, z0);
          // with the ground atlas: before the splats, so movers and poles depth-test against the crowns
          m.renderOrder = -1;
          m.frustumCulled = true;
          this.group.add(m);
        }
        this.chunks.push({ core, rim, cx: ox + (w * cell) / 2, cy: oy + ((k1 - k0) * cell) / 2 });
        this.stats.triangles += quads.length * 2;
      }
    }
    this.stats.chunks = this.chunks.length;
    this.group.visible = false;
  }

  private material(core: boolean) {
    const C = core ? this.C : this.C.clone().setY(0);
    const m = new THREE.ShaderMaterial({
      vertexShader: vert,
      fragmentShader: frag,
      uniforms: { ...this.uniforms, C: { value: C } },
      transparent: true,
      depthWrite: core,
      side: THREE.FrontSide,
    });
    return m;
  }

  /** fade: topViewFade(camera); visible: whether the splats are drawn at all; predicted: the violet wash */
  update(fade: number, visible: boolean, predicted: number) {
    this.stats.fade = fade;
    const on = visible && fade > 0.003;
    this.group.visible = on;
    if (!on) return;
    this.C.x = fade;
    this.C.z = predicted;
    for (const c of this.chunks) {
      const rc = (c.rim.material as THREE.ShaderMaterial).uniforms.C.value as THREE.Vector4;
      rc.x = fade;
      rc.z = predicted;
      // depth only once the crowns are mostly in: while crossfading the splats behind still show
      (c.core.material as THREE.ShaderMaterial).depthWrite = fade > 0.6;
    }
  }

  dispose() {
    for (const c of this.chunks) {
      c.core.geometry.dispose();
      (c.core.material as THREE.Material).dispose();
      (c.rim.material as THREE.Material).dispose();
    }
    (this.uniforms.map.value as THREE.Texture).dispose();
    this.chunks.length = 0;
  }
}
