// Clean mode, occupancy layer: the semantic voxels (N5; every chunk of a v2 map merged into the same instance
// buffers, so a long drive is still one draw call, and three.js culls it as a whole) as one instanced draw of slightly inset unit boxes in a
// calm grey palette, lit by a fixed sun and the sky, with darkened edges (Tesla's occupancy look) and the scene's
// distance haze. Ground classes are left to the textured ground, and poles, lights and signs to the procedural
// models (render/semanticObjects.ts).

import * as THREE from "three";
import type { SemanticClass, Voxels } from "../scene/semantics";

/** display colours by class name; classes not listed fall back to the table's colour, desaturated */
const PALETTE: Record<string, string> = {
  road: "#6a6d72",
  sidewalk: "#a3a6aa",
  building: "#c3c6cb",
  wall: "#b2b6bb",
  fence: "#7c8187",
  pole: "#9aa0a6",
  "traffic light": "#9aa0a6",
  "traffic sign": "#b9bcc0",
  vegetation: "#8e9b91",
  terrain: "#99a094",
};

/** ids drawn by other layers: road, sidewalk, terrain (textured ground), pole, light, sign (models), sky and
 *  movable classes (never static) */
export const GROUND_IDS = new Set([0, 1, 9]);
const SKIP_IDS = new Set([5, 6, 7, 10, 11, 12, 13, 14, 15, 16, 17, 18, 255]);

export type HazeUniforms = {
  fogColor: { value: THREE.Color };
  /** xy haze centre */
  hazeCentre: { value: THREE.Vector2 };
  /** start, end (m), strength */
  haze: { value: THREE.Vector3 };
  night: { value: number };
};

export const HAZE_GLSL = /* glsl */ `
uniform vec3 fogColor;
uniform vec2 hazeCentre;
uniform vec3 haze;
uniform float night;
vec3 applyHaze(vec3 c, vec3 w) {
  c *= mix(1.0, 0.2, night);
  float h = smoothstep(haze.x, haze.y, distance(w.xy, hazeCentre)) * haze.z;
  return mix(c, fogColor, h * (2.0 - h));
}`;

export function hazeUniforms(): HazeUniforms {
  return {
    fogColor: { value: new THREE.Color(0.78, 0.81, 0.83) },
    hazeCentre: { value: new THREE.Vector2() },
    haze: { value: new THREE.Vector3(50, 140, 1) },
    night: { value: 0 },
  };
}

/** a colour in display code values (the layers' shaders work in display space, like the splats and the fog) */
export const displayColour = (hex: string) => new THREE.Color().setStyle(hex, THREE.NoColorSpace);

function classColour(c: SemanticClass) {
  const hex = PALETTE[c.name];
  if (hex) return displayColour(hex);
  // unknown class: the table's colour, most of the way to its own grey
  const col = displayColour(c.color);
  const g = (col.r + col.g + col.b) / 3;
  return col.lerp(new THREE.Color(g, g, g), 0.7);
}

export function buildVoxels(vox: Voxels, classes: SemanticClass[], haze: HazeUniforms, opts: { skipGround: boolean; minConf?: number }) {
  const lut = new Map<number, THREE.Color>();
  for (const c of classes) lut.set(c.id, classColour(c));
  const minConf = Math.round((opts.minConf ?? 0.3) * 255);
  const pos = new Float32Array(vox.count * 3);
  const col = new Uint8Array(vox.count * 4);
  const s = vox.size;
  let n = 0;
  for (let r = 0; r < vox.count; r++) {
    const l = vox.label[r];
    if (SKIP_IDS.has(l) || (opts.skipGround && GROUND_IDS.has(l)) || vox.conf[r] < minConf) continue;
    const c = lut.get(l) ?? new THREE.Color(0.7, 0.7, 0.7);
    pos[n * 3] = (vox.ijk[r * 3] + 0.5) * s;
    pos[n * 3 + 1] = (vox.ijk[r * 3 + 1] + 0.5) * s;
    pos[n * 3 + 2] = (vox.ijk[r * 3 + 2] + 0.5) * s;
    // a faint per-voxel jitter in brightness keeps big facades from reading as one flat sheet
    const j = 0.985 + 0.03 * hash(vox.ijk[r * 3], vox.ijk[r * 3 + 1], vox.ijk[r * 3 + 2]);
    col[n * 4] = Math.min(255, c.r * 255 * j);
    col[n * 4 + 1] = Math.min(255, c.g * 255 * j);
    col[n * 4 + 2] = Math.min(255, c.b * 255 * j);
    col[n * 4 + 3] = vox.conf[r];
    n++;
  }
  const box = new THREE.BoxGeometry(1, 1, 1);
  const geo = new THREE.InstancedBufferGeometry();
  geo.index = box.index;
  geo.setAttribute("position", box.getAttribute("position"));
  geo.setAttribute("normal", box.getAttribute("normal"));
  geo.setAttribute("iPos", new THREE.InstancedBufferAttribute(pos.subarray(0, n * 3), 3));
  geo.setAttribute("iCol", new THREE.InstancedBufferAttribute(col.subarray(0, n * 4), 4, true));
  geo.instanceCount = n;
  // bounds for culling: the whole grid (a chunked N5 v2 map can extend below its first chunk's origin)
  const lo = new THREE.Vector3(Infinity, Infinity, Infinity), hi = new THREE.Vector3(-Infinity, -Infinity, -Infinity);
  for (let i = 0; i < n; i++) {
    lo.x = Math.min(lo.x, pos[i * 3]); hi.x = Math.max(hi.x, pos[i * 3]);
    lo.y = Math.min(lo.y, pos[i * 3 + 1]); hi.y = Math.max(hi.y, pos[i * 3 + 1]);
    lo.z = Math.min(lo.z, pos[i * 3 + 2]); hi.z = Math.max(hi.z, pos[i * 3 + 2]);
  }
  if (!n) lo.set(0, 0, 0), hi.set(0, 0, 0);
  geo.boundingBox = new THREE.Box3(lo.subScalar(s), hi.addScalar(s));
  geo.boundingSphere = geo.boundingBox.getBoundingSphere(new THREE.Sphere());
  box.dispose();

  const mat = new THREE.ShaderMaterial({
    uniforms: { ...haze, vsize: { value: s * 0.92 } },
    vertexShader: /* glsl */ `
      attribute vec3 iPos;
      attribute vec4 iCol;
      uniform float vsize;
      varying vec3 vLocal;
      varying vec3 vN;
      varying vec4 vCol;
      varying vec3 vWorld;
      void main() {
        vLocal = position;
        vN = normal;
        vCol = iCol;
        vec4 w = modelMatrix * vec4(iPos + position * vsize, 1.0);
        vWorld = w.xyz;
        gl_Position = projectionMatrix * viewMatrix * w;
      }`,
    fragmentShader: /* glsl */ `
      ${HAZE_GLSL}
      varying vec3 vLocal;
      varying vec3 vN;
      varying vec4 vCol;
      varying vec3 vWorld;
      void main() {
        vec3 n = normalize(vN);
        float sun = max(dot(n, normalize(vec3(0.42, 0.55, 0.72))), 0.0);
        float shade = 0.82 + 0.10 * n.z + 0.12 * sun;
        // distance of this fragment from the face's edges (1 at an edge); the darkening fades out where a face
        // is only a few pixels across, so distant walls stay calm instead of turning into a moire grid
        vec3 a = abs(vLocal) * 2.0;
        vec2 f = abs(n.x) > 0.5 ? a.yz : abs(n.y) > 0.5 ? a.xz : a.xy;
        float e = max(f.x, f.y);
        float w = fwidth(e);
        float edge = smoothstep(0.82 - w, 1.0 - w, e) * (1.0 - smoothstep(0.06, 0.22, w));
        vec3 c = vCol.rgb * shade * (1.0 - 0.2 * edge);
        // uncertain voxels sink towards the haze a little
        c = mix(fogColor, c, 0.75 + 0.25 * smoothstep(0.3, 0.8, vCol.a));
        gl_FragColor = vec4(applyHaze(c, vWorld), 1.0);
      }`,
  });
  const mesh = new THREE.Mesh(geo, mat);
  mesh.position.set(vox.origin[0], vox.origin[1], vox.origin[2]);
  mesh.name = "semantic-voxels";
  return { mesh, count: n };
}

function hash(i: number, j: number, k: number) {
  let h = Math.imul(i, 374761393) + Math.imul(j, 668265263) + Math.imul(k, 2147483647);
  h = Math.imul(h ^ (h >>> 13), 1274126177);
  return ((h ^ (h >>> 16)) >>> 0) / 4294967296;
}
