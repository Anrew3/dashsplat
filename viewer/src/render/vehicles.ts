// Clean vehicles: every tracked and parked vehicle of objects.json drawn as a smooth 3D model with the ego car's
// look (scene environment light, clear-coated paint, dark glass, turning wheels, brake and running lights, the
// overcast contact shadow), instead of its scanned splat model. One model per kind: saloons and coupes use the
// Highland Model 3; SUVs, off-roaders, minivans, pickups, buses and lorries are procedural bodies (a lofted
// rounded section, glasshouse, lamps and wheel arches as material regions) on the Model 3's wheels. Size comes
// from the track's measured box, clamped to what the kind can be (scanned boxes are often cut short); paint from
// the track's name (the producer names the colour) or, failing that, the scan's body colour, else mid grey.

import * as THREE from "three";
import { AO_HALF_X, AO_HALF_Y, contactShadowTexture, EGO } from "./contactShadow";
import { instantiate, type VehicleCatalog } from "./vehicleCatalog";
import { GRADE_GLSL } from "./splatShader";

export type VehicleKind = "saloon" | "coupe" | "suv" | "offroad" | "van" | "pickup" | "bus" | "lorry";

/** plausible length, width, height per kind (m) */
const DIMS: Record<VehicleKind, [number, number][]> = {
  saloon: [[4.4, 5.0], [1.8, 1.95], [1.38, 1.5]],
  coupe: [[4.4, 4.9], [1.8, 1.95], [1.3, 1.42]],
  suv: [[4.4, 4.95], [1.82, 1.98], [1.6, 1.8]],
  offroad: [[4.6, 5.0], [1.86, 2.0], [1.8, 1.96]],
  van: [[4.9, 5.25], [1.9, 2.0], [1.72, 1.82]],
  pickup: [[5.3, 5.9], [1.92, 2.05], [1.82, 1.95]],
  bus: [[10, 13.5], [2.45, 2.6], [3.0, 3.4]],
  lorry: [[7, 12], [2.4, 2.55], [3.0, 3.9]],
};

export function vehicleKind(name: string, cls: string, size?: number[]): VehicleKind {
  const n = name.toLowerCase();
  const c = cls.toLowerCase();
  if (c === "bus" || /\bbus\b/.test(n)) return "bus";
  if (/pickup/.test(n)) return "pickup";
  if (/lorry|semi|box truck|\bhgv\b/.test(n)) return "lorry";
  // "truck" (the detector's class and the namer's word) is mostly the American pickup: on demo-hf60 22 of the 24
  // photo-textured "truck" tracks are pickups (Super Duty, F-150, Tacoma), drawn as 7 m box lorries before (task
  // TOP: "boxes from above"). Measured under 2.45 m tall -> a pickup; taller (box vans, lorries) stays a lorry
  if (c === "truck" || /\btruck\b/.test(n)) return (size?.[2] ?? 3) < 2.45 ? "pickup" : "lorry";
  if (/minivan|\bvan\b/.test(n)) return "van";
  if (/off-?roader|jeep/.test(n)) return "offroad";
  if (/suv|crossover/.test(n)) return "suv";
  if (/coupe/.test(n)) return "coupe";
  if (/sedan|saloon|tesla|hatch/.test(n)) return "saloon";
  const h = size?.[2] ?? 1.45;
  return h >= 1.85 ? "offroad" : h >= 1.6 ? "suv" : "saloon";
}

export function vehicleDims(kind: VehicleKind, size?: number[]): [number, number, number] {
  const d = DIMS[kind];
  const mid = (i: number) => (d[i][0] + d[i][1]) / 2;
  return [0, 1, 2].map((i) => THREE.MathUtils.clamp(size?.[i] ?? mid(i), d[i][0], d[i][1])) as [number, number, number];
}

export type Paint = { color: THREE.Color; metal: number; rough: number };
// (coloured paints keep most of their diffuse colour: seen side-on a car mostly reflects the dark roadside, so
// a strongly metallic red would read black)
const NAMED: [RegExp, string, number, number][] = [
  [/burgundy|maroon|wine/, "#5c1520", 0.3, 0.32],
  [/\bred\b/, "#9a161f", 0.25, 0.3],
  [/dark blue|navy/, "#1b2848", 0.3, 0.32],
  [/\bblue\b/, "#2a4c86", 0.3, 0.3],
  [/white|pearl/, "#e3e4e1", 0.05, 0.36],
  [/black/, "#111214", 0.35, 0.28],
  [/silver/, "#bcc0c4", 0.75, 0.28],
  [/grey|gray/, "#666b70", 0.45, 0.32],
  [/\bdark\b/, "#2a2d31", 0.35, 0.32],
  [/green/, "#2f4b36", 0.3, 0.33],
  [/beige|tan\b|gold|champagne/, "#b3a486", 0.35, 0.33],
  [/brown/, "#4c3929", 0.3, 0.34],
  [/yellow/, "#caa42b", 0.15, 0.35],
  [/orange/, "#c4591b", 0.2, 0.34],
];
/** the colour the producer named, if any */
export function namedPaint(name: string): Paint | null {
  const n = name.toLowerCase();
  for (const [re, hex, metal, rough] of NAMED) if (re.test(n)) return { color: new THREE.Color(hex), metal, rough };
  return null;
}
export const GREY_PAINT: Paint = { color: new THREE.Color("#7c8186"), metal: 0.45, rough: 0.32 };

// ---------------------------------------------------------------------------------------------------------
// materials: per instance (a fade uniform and lamp levels each), sharing programs

type VUniforms = { ground: { value: number }; fade: { value: number }; ghost: { value: number }; tail: { value: number }; head: { value: number } };
/** a photo-textured vehicle (objects.json `texture`, pipeline/semantics/vehicle_tex.py): its atlas (2 x 2 cells: rear,
 *  front / left, right), which faces it has (1 observed, 0.85 mirrored, 0 none), the vehicle frame (world -> local),
 *  the drawn box size, and an amount that eases in once the atlas has loaded */
type PhotoUniforms = { tex: { value: THREE.Texture | null }; on: { value: THREE.Vector4 }; inv: { value: THREE.Matrix4 }; dims: { value: THREE.Vector3 }; amt: { value: number }; flat: { value: number }; paint: { value: THREE.Vector3 }; night: { value: number } };

/** the Natural grade's uniforms (main.ts points these at SplatGlobals.grade / grade2), so the photo faces are graded
 *  like the splats and the photo layers */
export const VEHICLE_GRADE = { a: { value: new THREE.Vector4(1, 1, 1, 0) }, b: { value: new THREE.Vector4(1, 0, 1, 0) } };

const PHOTO_VERT = /* glsl */ `
  {
    vec4 phW = modelMatrix * vec4(transformed, 1.0);
    vPhP = (vPhInv * phW).xyz;
    vPhN = mat3(vPhInv) * normalize(mat3(modelMatrix) * objectNormal);
  }`;
// the photo face by the surface's direction in the vehicle frame (roof and underside keep the paint), its uv from
// the position across that face of the drawn box; written over the lit colour in display space (the photograph
// already carries the light it was taken in), graded like the photo layers
const PHOTO_FRAG = /* glsl */ `
  if (vPhFlat > 0.0) {
    vec3 n = normalize(vPhN);
    vec3 p = vPhP;
    float dim = 1.0 - 0.8 * vPhNight;
    // the measured body colour (display space) as the base wherever no photo covers: an overcast hemisphere shade
    // (sides a little under the roof, the underside dark) and a darker lower body, never the lit PBR paint (which
    // reads black under an overcast sky); glass regions of a procedural body keep their own colour
    float shade = n.z > 0.0 ? mix(0.88, 1.0, n.z) : mix(0.88, 0.5, -n.z);
    shade *= mix(0.78, 1.0, smoothstep(0.0, 0.7, p.z));
    gl_FragColor.rgb = mix(gl_FragColor.rgb, vPhPaint * shade * dim, vPhFlat * PH_REGION);
    if (vPhAmt > 0.0) {
      vec3 D = vPhDims;
      float ax = abs(n.x), ay = abs(n.y);
      float side = max(ax, ay);
      if (n.z < 0.85 && side > 0.3) {
        vec2 uv; vec2 cell; float on;
        if (ax > ay) {
          if (n.x < 0.0) { uv = vec2((0.5 * D.y - p.y) / D.y, p.z / D.z); cell = vec2(0.0, 0.0); on = vPhOn.x; }
          else { uv = vec2((p.y + 0.5 * D.y) / D.y, p.z / D.z); cell = vec2(1.0, 0.0); on = vPhOn.y; }
        } else {
          if (n.y > 0.0) { uv = vec2((0.5 * D.x - p.x) / D.x, p.z / D.z); cell = vec2(0.0, 1.0); on = vPhOn.z; }
          else { uv = vec2((p.x + 0.5 * D.x) / D.x, p.z / D.z); cell = vec2(1.0, 1.0); on = vPhOn.w; }
        }
        if (on > 0.0) {
          uv = clamp(uv, vec2(0.004), vec2(0.996));
          vec4 ph = texture2D(vPhTex, vec2((cell.x + uv.x) * 0.5, 0.5 - cell.y * 0.5 + uv.y * 0.5));
          float w = ph.a * on * vPhAmt * smoothstep(0.3, 0.6, side);
          vec3 pc = rsGradePhoto(ph.rgb, vGrA, vGrB, vGrA.w) * dim;
          gl_FragColor.rgb = mix(gl_FragColor.rgb, pc, w);
        }
      }
    }
  }`;

// a painted roof on the Model 3 glass (task TOP): only Teslas have a glass roof; any other saloon drawn with the
// Model 3 showed a black roof from above. The near-horizontal glass (world normal within ~20 degrees of up) takes
// the flat measured body colour (display space, like the photo vehicles' base), lit by the overcast sky
const ROOF_FRAG = /* glsl */ `
  {
    vec3 rN = normalize((vec4(normal, 0.0) * viewMatrix).xyz);
    float rf = smoothstep(0.9, 0.955, rN.z) * vRoof.w;
    gl_FragColor.rgb = mix(gl_FragColor.rgb, vRoof.rgb * mix(0.9, 1.0, rN.z), rf);
  }`;

/** over a generated clip (which has no depth): the share of each pixel covered by splats in front of the vehicles
 *  (render/vehicles + main.ts renderGenerative), read softly; x of info = on, yz = 1 / texture size */
export const VEHICLE_OCCLUSION = { tex: { value: null as THREE.Texture | null }, info: { value: new THREE.Vector4(0, 0, 0, 0) } };
const OCC_GLSL = /* glsl */ `
uniform sampler2D vOccTex;
uniform vec4 vOccInfo;
float vOcclusion() {
  if (vOccInfo.x < 0.5) return 0.0;
  vec2 uv = gl_FragCoord.xy * vOccInfo.zw;
  vec2 px = vec2(vOccInfo.y, vOccInfo.y);
  float o = texture2D(vOccTex, uv).a * 0.4;
  o += texture2D(vOccTex, uv + vec2(1.5, 1.5) * px).a * 0.15;
  o += texture2D(vOccTex, uv + vec2(-1.5, 1.5) * px).a * 0.15;
  o += texture2D(vOccTex, uv + vec2(1.5, -1.5) * px).a * 0.15;
  o += texture2D(vOccTex, uv + vec2(-1.5, -1.5) * px).a * 0.15;
  return smoothstep(0.08, 0.85, o);
}`;

/** ground occlusion (as on the ego car), a dithered fade, and for procedural bodies per-vertex regions (aMat:
 *  glass, trim, red lamp, white lamp) that set colour, metalness, roughness, clear coat and lamp light */
function patch(m: THREE.Material, U: VUniforms, regions: boolean, P?: PhotoUniforms, roof?: { value: THREE.Vector4 }) {
  m.onBeforeCompile = (sh) => {
    if (roof) sh.uniforms.vRoof = roof;
    if (P) {
      sh.uniforms.vPhTex = P.tex;
      sh.uniforms.vPhOn = P.on;
      sh.uniforms.vPhInv = P.inv;
      sh.uniforms.vPhDims = P.dims;
      sh.uniforms.vPhAmt = P.amt;
      sh.uniforms.vPhFlat = P.flat;
      sh.uniforms.vPhNight = P.night;
      sh.uniforms.vPhPaint = P.paint;
      sh.uniforms.vGrA = VEHICLE_GRADE.a;
      sh.uniforms.vGrB = VEHICLE_GRADE.b;
    }
    sh.uniforms.vGround = U.ground;
    sh.uniforms.vFade = U.fade;
    sh.uniforms.vGhost = U.ghost;
    sh.uniforms.vTail = U.tail;
    sh.uniforms.vHead = U.head;
    sh.uniforms.vOccTex = VEHICLE_OCCLUSION.tex;
    sh.uniforms.vOccInfo = VEHICLE_OCCLUSION.info;
    sh.vertexShader = sh.vertexShader
      .replace("#include <common>", "#include <common>\nuniform float vGround;\nvarying float vCarH;" + (regions ? "\nattribute vec4 aMat;\nvarying vec4 vMat;" : "") + (P ? "\nuniform mat4 vPhInv;\nvarying vec3 vPhP;\nvarying vec3 vPhN;" : ""))
      .replace("#include <project_vertex>", "#include <project_vertex>\n  vCarH = (modelMatrix * vec4(transformed, 1.0)).z - vGround;" + (regions ? "\n  vMat = aMat;" : "") + (P ? PHOTO_VERT : ""));
    let f = sh.fragmentShader
      .replace("#include <common>", "#include <common>\n" + (roof ? "uniform vec4 vRoof;\n" : "") + "uniform float vFade;\nuniform float vGhost;\nuniform float vTail;\nuniform float vHead;\nvarying float vCarH;" + OCC_GLSL + (regions ? "\nvarying vec4 vMat;" : "") + (P ? "\nuniform sampler2D vPhTex;\nuniform vec4 vPhOn;\nuniform vec3 vPhDims;\nuniform float vPhAmt;\nuniform float vPhFlat;\nuniform float vPhNight;\nuniform vec3 vPhPaint;\nuniform vec4 vGrA;\nuniform vec4 vGrB;\nvarying vec3 vPhP;\nvarying vec3 vPhN;\n" + GRADE_GLSL : ""))
      .replace("#include <dithering_fragment>", "#include <dithering_fragment>" + (roof ? ROOF_FRAG : "") + (P ? PHOTO_FRAG.replace(/PH_REGION/g, regions ? "(1.0 - clamp(vMat.x + vMat.y + vMat.z + vMat.w, 0.0, 1.0))" : "1.0") : "") + "\n  gl_FragColor.a *= (1.0 - vOcclusion()) * vFade;\n  if (vGhost > 0.0) { float gl = dot(gl_FragColor.rgb, vec3(0.3, 0.59, 0.11)); gl_FragColor.rgb = mix(gl_FragColor.rgb, vec3(gl * 0.6 + 0.05, gl * 0.72 + 0.08, gl * 0.95 + 0.16), 0.55 * vGhost); }")
      .replace(
        "#include <clipping_planes_fragment>",
        "#include <clipping_planes_fragment>",
      )
      .replace(
        "#include <aomap_fragment>",
        `{
  vec3 wN = normalize((vec4(normal, 0.0) * viewMatrix).xyz);
  float hOcc = mix(0.3, 1.0, smoothstep(0.03, 0.8, vCarH));
  float down = smoothstep(0.25, -0.75, wN.z) * (1.0 - smoothstep(0.25, 0.95, vCarH));
  float ambientOcclusion = hOcc * (1.0 - 0.6 * down);
  reflectedLight.indirectDiffuse *= ambientOcclusion;
  #if defined( USE_CLEARCOAT )
    clearcoatSpecularIndirect *= ambientOcclusion;
  #endif
  #if defined( USE_ENVMAP ) && defined( STANDARD )
    float dotNV = saturate( dot( geometryNormal, geometryViewDir ) );
    reflectedLight.indirectSpecular *= computeSpecularOcclusion( dotNV, ambientOcclusion, material.roughness );
  #endif
}`,
      );
    if (regions) {
      f = f
        .replace(
          "#include <color_fragment>",
          `#include <color_fragment>
  {
    vec3 c = diffuseColor.rgb;
    c = mix(c, vec3(0.012, 0.014, 0.017), vMat.x);
    c = mix(c, vec3(0.022, 0.023, 0.025), vMat.y);
    c = mix(c, vec3(0.22, 0.015, 0.012), vMat.z);
    c = mix(c, vec3(0.75, 0.76, 0.78), vMat.w);
    diffuseColor.rgb = c;
  }`,
        )
        .replace("#include <metalnessmap_fragment>", "#include <metalnessmap_fragment>\n  metalnessFactor *= 1.0 - clamp(vMat.x + vMat.y + vMat.z + vMat.w, 0.0, 1.0);")
        .replace("#include <roughnessmap_fragment>", "#include <roughnessmap_fragment>\n  roughnessFactor = mix(roughnessFactor, 0.04, vMat.x); roughnessFactor = mix(roughnessFactor, 0.5, vMat.y); roughnessFactor = mix(roughnessFactor, 0.12, vMat.z + vMat.w);")
        .replace("#include <lights_physical_fragment>", "#include <lights_physical_fragment>\n  material.clearcoat *= 1.0 - vMat.y;")
        .replace("#include <emissivemap_fragment>", "#include <emissivemap_fragment>\n  totalEmissiveRadiance += vec3(1.0, 0.07, 0.03) * vMat.z * vTail + vec3(1.0, 0.96, 0.9) * vMat.w * vHead;");
    }
    sh.fragmentShader = f;
  };
  m.customProgramCacheKey = () => (regions ? "veh-regions" : "veh") + (P ? "-photo" : "") + (roof ? "-roof" : "");
  m.needsUpdate = true;
}

// ---------------------------------------------------------------------------------------------------------
// procedural bodies

type Profile = {
  /** top line: [u, height fraction] from the rear (u -0.5) to the front (u 0.5) */
  top: [number, number][];
  belt: [number, number][];
  /** u range of the glasshouse, and of the painted roof */
  glass: [number, number];
  roof: [number, number];
  clear: number;
  /** wheel radius, wheelbase as a fraction of the length, front axle shift (fraction) */
  r: number;
  wb: number;
  shift: number;
  /** section squareness, plan squareness, roof width */
  p: number;
  q: number;
  tumble: number;
  /** lamp bands as height fractions: rear [z0, z1], front [z0, z1] */
  tail: [number, number];
  headL: [number, number];
  /** front face glass (buses, lorry cabs): height fractions */
  frontGlass?: [number, number];
};

const PROFILES: Record<Exclude<VehicleKind, "saloon" | "coupe">, Profile> = {
  suv: { top: [[-0.5, 0.6], [-0.485, 0.84], [-0.44, 0.96], [-0.36, 1.0], [0.08, 1.0], [0.16, 0.96], [0.27, 0.71], [0.42, 0.67], [0.5, 0.58]], belt: [[-0.5, 0.64], [0.3, 0.6]], glass: [-0.455, 0.28], roof: [-0.38, 0.1], clear: 0.2, r: 0.37, wb: 0.61, shift: 0.02, p: 5, q: 7, tumble: 0.8, tail: [0.63, 0.74], headL: [0.56, 0.64] },
  offroad: { top: [[-0.5, 0.62], [-0.492, 0.92], [-0.47, 1.0], [0.1, 1.0], [0.16, 0.98], [0.25, 0.74], [0.45, 0.7], [0.5, 0.62]], belt: [[-0.5, 0.62], [0.3, 0.6]], glass: [-0.475, 0.255], roof: [-0.46, 0.11], clear: 0.25, r: 0.4, wb: 0.6, shift: 0.0, p: 8, q: 10, tumble: 0.86, tail: [0.6, 0.72], headL: [0.56, 0.64] },
  van: { top: [[-0.5, 0.56], [-0.488, 0.88], [-0.45, 0.99], [-0.38, 1.0], [0.02, 1.0], [0.1, 0.96], [0.32, 0.62], [0.42, 0.57], [0.5, 0.5]], belt: [[-0.5, 0.58], [0.3, 0.55]], glass: [-0.465, 0.33], roof: [-0.42, 0.04], clear: 0.16, r: 0.36, wb: 0.6, shift: 0.04, p: 6, q: 8, tumble: 0.84, tail: [0.6, 0.74], headL: [0.5, 0.58] },
  pickup: { top: [[-0.5, 0.56], [-0.497, 0.6], [-0.1, 0.6], [-0.085, 0.95], [-0.06, 1.0], [0.1, 1.0], [0.16, 0.97], [0.25, 0.73], [0.46, 0.7], [0.5, 0.62]], belt: [[-0.5, 0.6], [0.3, 0.6]], glass: [-0.08, 0.255], roof: [-0.06, 0.12], clear: 0.24, r: 0.39, wb: 0.62, shift: 0.0, p: 7, q: 10, tumble: 0.84, tail: [0.46, 0.58], headL: [0.56, 0.64] },
  bus: { top: [[-0.5, 0.25], [-0.497, 0.97], [-0.49, 1.0], [0.49, 1.0], [0.497, 0.97], [0.5, 0.25]], belt: [[-0.5, 0.42], [0.5, 0.42]], glass: [-0.47, 0.5], roof: [-0.49, 0.49], clear: 0.32, r: 0.5, wb: 0.56, shift: -0.04, p: 12, q: 26, tumble: 0.95, tail: [0.18, 0.3], headL: [0.14, 0.22], frontGlass: [0.32, 0.93] },
  lorry: { top: [[-0.5, 0.25], [-0.497, 0.98], [-0.49, 1.0], [0.36, 1.0], [0.38, 0.88], [0.49, 0.86], [0.5, 0.25]], belt: [[-0.5, 0.95], [0.37, 0.95], [0.38, 0.5], [0.5, 0.5]], glass: [0.38, 0.5], roof: [-0.49, 0.37], clear: 0.35, r: 0.52, wb: 0.6, shift: 0.05, p: 14, q: 28, tumble: 0.97, tail: [0.12, 0.2], headL: [0.14, 0.22], frontGlass: [0.52, 0.84] },
};

function lerpProfile(pts: [number, number][], u: number) {
  if (u <= pts[0][0]) return pts[0][1];
  for (let i = 1; i < pts.length; i++) {
    if (u <= pts[i][0]) {
      const [u0, h0] = pts[i - 1], [u1, h1] = pts[i];
      const t = (u - u0) / Math.max(1e-6, u1 - u0);
      // eased between the points: a smooth line, no creases
      const s = t * t * (3 - 2 * t);
      return h0 + (h1 - h0) * (0.35 * t + 0.65 * s);
    }
  }
  return pts[pts.length - 1][1];
}

/** a lofted, rounded body with region attributes; origin on the ground under the centre, x forward */
function buildBody(pr: Profile, L: number, W: number, H: number) {
  const NU = 96, NV = 56;
  const us: number[] = [];
  // denser towards the ends, where the shape turns
  for (let i = 0; i <= NU; i++) us.push(-0.5 * Math.cos((Math.PI * i) / NU));
  const pos: number[] = [];
  const mat: number[] = [];
  const wbx = pr.wb * L / 2, shift = pr.shift * L;
  const wheels = [shift + wbx, shift - wbx];
  const tyre = 0.24;
  for (const u of us) {
    const au = Math.abs(u) / 0.5;
    const plan = Math.pow(Math.max(0, 1 - Math.pow(au, pr.q)), 1 / pr.q);
    const closeH = Math.pow(Math.max(0, 1 - Math.pow(au, pr.q * 1.6)), 1 / (pr.q * 1.6));
    const x = u * L;
    const zt0 = lerpProfile(pr.top, u) * H;
    const endRise = 0.12 * H * Math.pow(au, 6);
    const zb0 = pr.clear + endRise;
    const zm = (zt0 + zb0) / 2;
    const zt = zm + (zt0 - zm) * closeH, zb = zm + (zb0 - zm) * closeH;
    const hz = Math.max(1e-4, (zt - zb) / 2);
    const belt = lerpProfile(pr.belt, u) * H;
    for (let j = 0; j < NV; j++) {
      const th = (j / NV) * Math.PI * 2;
      const c = Math.cos(th), s = Math.sin(th);
      const ny = Math.sign(c) * Math.pow(Math.abs(c), 2 / pr.p);
      const nz = Math.sign(s) * Math.pow(Math.abs(s), 2 / pr.p);
      const z = zm + nz * hz;
      let hw = (W / 2) * plan * (1 - (1 - pr.tumble) * THREE.MathUtils.smoothstep(z, belt, zt));
      // wheel arches: the side dents in round the wheels (dark), so the tyres show
      let arch = 0;
      for (const wx of wheels) {
        const d = Math.hypot(x - wx, z - pr.r);
        arch = Math.max(arch, 1 - THREE.MathUtils.smoothstep(d, pr.r + 0.05, pr.r + 0.11));
      }
      arch *= THREE.MathUtils.smoothstep(Math.abs(ny), 0.25, 0.6);
      hw -= arch * (tyre + 0.05);
      const y = ny * hw;
      pos.push(x, y, z);
      // regions
      const inGlassU = u > pr.glass[0] && u < pr.glass[1];
      const roofTop = nz > 0.8 && u > pr.roof[0] && u < pr.roof[1];
      let glass = inGlassU && z > belt + 0.015 && !roofTop ? 1 : 0;
      if (pr.frontGlass && u > 0.494 && z > pr.frontGlass[0] * H && z < pr.frontGlass[1] * H && Math.abs(ny) < 0.92) glass = 1;
      const trim = Math.max(arch, z < zb + 0.09 ? 1 : 0, au > 0.985 && z < zb + 0.22 ? 1 : 0);
      const tail = u < -0.49 && z > pr.tail[0] * H && z < pr.tail[1] * H && Math.abs(ny) > 0.45 ? 1 : 0;
      const head = u > 0.49 && z > pr.headL[0] * H && z < pr.headL[1] * H && Math.abs(ny) > 0.5 && !glass ? 1 : 0;
      mat.push(glass * (1 - trim), trim, tail, head);
    }
  }
  const idx: number[] = [];
  for (let i = 0; i < NU; i++) for (let j = 0; j < NV; j++) {
    const a = i * NV + j, b = i * NV + ((j + 1) % NV), c2 = (i + 1) * NV + j, d = (i + 1) * NV + ((j + 1) % NV);
    // outward winding (normals out)
    idx.push(a, b, c2, b, d, c2);
  }
  // caps at both ends (the sections close to a line there; fans keep it watertight)
  for (const [ring, flip] of [[0, true], [NU, false]] as [number, boolean][]) {
    let cx = 0, cy = 0, cz = 0;
    for (let j = 0; j < NV; j++) { cx += pos[(ring * NV + j) * 3]; cy += pos[(ring * NV + j) * 3 + 1]; cz += pos[(ring * NV + j) * 3 + 2]; }
    const ci = pos.length / 3;
    pos.push(cx / NV, cy / NV, cz / NV);
    mat.push(0, 0, 0, 0);
    for (let j = 0; j < NV; j++) {
      const a = ring * NV + j, b = ring * NV + ((j + 1) % NV);
      if (flip) idx.push(ci, b, a); else idx.push(ci, a, b);
    }
  }
  const g = new THREE.BufferGeometry();
  g.setAttribute("position", new THREE.Float32BufferAttribute(pos, 3));
  g.setAttribute("aMat", new THREE.Float32BufferAttribute(mat, 4));
  g.setIndex(idx);
  g.computeVertexNormals();
  return { geometry: g, wheels, r: pr.r };
}

// ---------------------------------------------------------------------------------------------------------

/** photo faces from objects.json `texture`: the atlas url and per face (rear, front, left, right) 1 observed, 0.85 mirrored, 0 none */
export type VehiclePhoto = { url: string; faces: [number, number, number, number] };
/** paintedRoof: drawn with the Model 3 but not a Tesla (no glass roof): the roof glass takes the body colour */
export type VehicleSpec = { kind: VehicleKind; dims: [number, number, number]; paint: Paint; parked: boolean; photo?: VehiclePhoto; paintedRoof?: boolean };

/** the darkest a photo vehicle's flat body colour is drawn (display luminance) */
const FLAT_MIN_LUM = 0.13;
/** counters for checks (window.__vehicleStats in the demo tool): vehicles made, with a usable photo atlas, flat
 *  paint only (no texture in objects.json), failed atlas loads */
export const VEHICLE_STATS = { made: 0, photo: 0, flat: 0, failed: 0 };
if (typeof window !== "undefined") (window as unknown as { __vehicleStats: typeof VEHICLE_STATS }).__vehicleStats = VEHICLE_STATS;

const photoCache = new Map<string, Promise<THREE.Texture>>();
function loadPhoto(url: string) {
  let p = photoCache.get(url);
  if (!p) {
    p = new THREE.TextureLoader().loadAsync(url).then((t) => {
      // display values, written after the colour-space conversion like the splats
      t.colorSpace = THREE.NoColorSpace;
      t.anisotropy = 4;
      return t;
    });
    photoCache.set(url, p);
    p.catch(() => photoCache.delete(url));
  }
  return p;
}
export type VehicleState = { x: number; y: number; z: number; yaw: number; speed: number; accel: number; dist: number; yawRate: number; fade: number; ghost?: number };

const TYRE_R = 0.37;

/** shared parts: the Model 3 (body and wheels) to clone */
export class VehicleKit {
  /** curated CC0 / CC-BY models by body type (public/models/vehicles/manifest.json); empty or unset = the original look */
  catalog: VehicleCatalog | null = null;
  constructor(readonly model: THREE.Object3D) {}

  make(spec: VehicleSpec): Vehicle {
    return new Vehicle(this, spec);
  }
}

export class Vehicle {
  readonly root = new THREE.Group();
  private readonly U: VUniforms = { ground: { value: 0 }, fade: { value: 0 }, ghost: { value: 0 }, tail: { value: 0 }, head: { value: 0 } };
  private readonly P: PhotoUniforms | null = null;
  /** the painted roof on the Model 3 glass (display rgb, w = on) and its colour before the night dimming */
  private readonly roof = { value: new THREE.Vector4(0, 0, 0, 0) };
  private readonly roofBase = new THREE.Vector3();
  private photoTarget = 0;
  private readonly wheels: { node: THREE.Object3D; front: boolean; r: number }[] = [];
  private readonly tailMats: THREE.MeshStandardMaterial[] = [];
  private readonly mats: THREE.Material[] = [];
  private readonly shadow: THREE.Mesh;
  private paint!: THREE.MeshPhysicalMaterial;
  private spin = 0;
  private steer = 0;
  private brake = 0;
  private lastDist = NaN;
  readonly wheelbase: number;

  constructor(kit: VehicleKit, readonly spec: VehicleSpec) {
    const [L, W, H] = spec.dims;
    this.root.name = "vehicle";
    this.root.userData.vehicle = this;
    VEHICLE_STATS.made++;
    if (!spec.photo) {
      if (VEHICLE_STATS.flat++ === 0) console.warn("vehicle without a usable photo texture (lit paint only); later ones are counted in window.__vehicleStats");
    }
    const paint = (this.paint = new THREE.MeshPhysicalMaterial({ color: spec.paint.color, metalness: spec.paint.metal, roughness: spec.paint.rough, clearcoat: 1, clearcoatRoughness: 0.05 }));
    const glass = new THREE.MeshPhysicalMaterial({ color: 0x040506, metalness: 0, roughness: 0.02, ior: 2.0, clearcoat: 0 });
    const pick = kit.catalog?.pick(spec.kind, spec.dims) ?? null;
    if (pick) {
      // a curated model of this body type whose proportions fit the measured box, painted to the observed colour
      this.root.add(instantiate(pick, paint, glass, this.mats));
      this.mats.push(paint, glass);
      this.wheelbase = 0.6 * L;
    } else if (spec.kind === "saloon" || spec.kind === "coupe") {
      // the Model 3, scaled uniformly by length (round wheels) and centred on the box
      const s = THREE.MathUtils.clamp(L / (2 * EGO.halfL), 0.92, 1.08);
      const inner = kit.model.clone(true);
      inner.scale.setScalar(s);
      inner.position.set(-EGO.centreX * s, 0, spec.kind === "coupe" ? -0.01 : 0);
      inner.traverse((o) => {
        if (/^wheel_(fl|fr|rl|rr)$/.test(o.name)) this.wheels.push({ node: o, front: o.name.includes("_f"), r: TYRE_R * s });
        const m = o as THREE.Mesh;
        if (!m.isMesh) return;
        m.frustumCulled = true;
        const conv = (mat0: THREE.Material) => {
          const mm = mat0 as THREE.MeshStandardMaterial;
          if (mm.name === "paint") return paint;
          if (mm.name === "glass") return glass;
          const c = mm.clone();
          if (c.name === "Tail_Lamp") this.tailMats.push(c as THREE.MeshStandardMaterial);
          if ((c as THREE.MeshStandardMaterial).transparent) (c as THREE.MeshStandardMaterial).transparent = false;
          return c;
        };
        m.material = Array.isArray(m.material) ? m.material.map(conv) : conv(m.material);
        for (const mm of Array.isArray(m.material) ? m.material : [m.material]) if (!this.mats.includes(mm)) this.mats.push(mm);
      });
      this.root.add(inner);
      this.wheelbase = 2.875 * s;
    } else {
      const pr = PROFILES[spec.kind];
      const b = buildBody(pr, L, W, H);
      const body = new THREE.Mesh(b.geometry, paint);
      body.frustumCulled = true;
      this.root.add(body);
      this.mats.push(paint);
      // the Model 3's wheels, scaled to this vehicle's
      const src = { l: kit.model.getObjectByName("wheel_rl")!, r: kit.model.getObjectByName("wheel_rr")! };
      const k = b.r / TYRE_R;
      for (const [wx, front] of [[b.wheels[0], true], [b.wheels[1], false]] as [number, boolean][]) for (const side of [1, -1]) {
        const w = (side > 0 ? src.l : src.r).clone(true);
        w.position.set(wx, side * (W / 2 - 0.13 * k), b.r);
        w.scale.multiplyScalar(k);
        w.traverse((o) => {
          const m = o as THREE.Mesh;
          if (!m.isMesh) return;
          const conv = (mat0: THREE.Material) => {
            const c = mat0.clone();
            this.mats.push(c);
            return c;
          };
          m.material = Array.isArray(m.material) ? m.material.map(conv) : conv(m.material);
        });
        this.root.add(w);
        this.wheels.push({ node: w, front, r: b.r });
      }
      this.wheelbase = b.wheels[0] - b.wheels[1];
    }
    if (spec.photo) {
      const ph = spec.photo;
      const P: PhotoUniforms = { tex: { value: null }, on: { value: new THREE.Vector4(...ph.faces) }, inv: { value: new THREE.Matrix4() }, dims: { value: new THREE.Vector3(L, W, H) }, amt: { value: 0 }, flat: { value: 0 }, paint: { value: new THREE.Vector3() }, night: { value: 0 } };
      this.P = P;
      this.setFlat(spec.paint);
      loadPhoto(ph.url).then((t) => { P.tex.value = t; this.photoTarget = 1; VEHICLE_STATS.photo++; }).catch((e) => { VEHICLE_STATS.failed++; console.warn("vehicle photo failed (flat measured paint instead)", ph.url, e); });
    }
    const roofed = !pick && !!spec.paintedRoof && (spec.kind === "saloon" || spec.kind === "coupe");
    if (roofed) this.setFlat(spec.paint);
    for (const m of this.mats) patch(m, this.U, !pick && m === paint && spec.kind !== "saloon" && spec.kind !== "coupe", m === paint && this.P ? this.P : undefined, roofed && m === glass ? this.roof : undefined);
    // the contact shadow, the ego car's stretched to this footprint
    this.shadow = new THREE.Mesh(
      new THREE.PlaneGeometry(2 * AO_HALF_X * (L / (2 * EGO.halfL)), 2 * AO_HALF_Y * (W / (2 * EGO.halfW))),
      new THREE.MeshBasicMaterial({ map: contactShadowTexture(), transparent: true, depthWrite: false, color: 0x000000, toneMapped: false, polygonOffset: true, polygonOffsetFactor: -2, polygonOffsetUnits: -4 }),
    );
    const sm = this.shadow.material as THREE.MeshBasicMaterial;
    sm.onBeforeCompile = (sh) => {
      sh.uniforms.vOccTex = VEHICLE_OCCLUSION.tex;
      sh.uniforms.vOccInfo = VEHICLE_OCCLUSION.info;
      sh.fragmentShader = sh.fragmentShader
        .replace("#include <common>", "#include <common>" + OCC_GLSL)
        .replace("#include <dithering_fragment>", "#include <dithering_fragment>\n  gl_FragColor.a *= 1.0 - vOcclusion();");
    };
    sm.customProgramCacheKey = () => "veh-shadow";
    this.shadow.position.z = 0.03;
    this.shadow.renderOrder = 20;
    this.root.add(this.shadow);
  }

  /** over a generated clip the vehicle is blended (its alpha carries the occlusion); otherwise opaque */
  setBlended(on: boolean) {
    this.blended = on;
    this.applyTransparent();
  }
  private blended = false;
  /** a fade in or out is real alpha now (a screen-door dither read as hatching on every parked car at the
   *  edge of its track); opaque the rest of the time */
  private fading = false;
  private applyTransparent() {
    const on = this.blended || this.fading;
    if (this.mats[0] && this.mats[0].transparent === on) return;
    for (const m of this.mats) {
      m.transparent = on;
      m.needsUpdate = true;
    }
  }

  /** a colour found later (the scan's) */
  /** the display-space base colour of a photo vehicle where no photo covers: the measured body colour, lifted off
   *  black (an overcast photograph never has a body darker than this) */
  private setFlat(p: Paint) {
    const c = { r: 0, g: 0, b: 0 };
    p.color.getRGB(c, THREE.SRGBColorSpace);
    const lum = 0.2126 * c.r + 0.7152 * c.g + 0.0722 * c.b;
    const k = lum < FLAT_MIN_LUM ? (FLAT_MIN_LUM - lum) : 0;
    this.roofBase.set(c.r + k, c.g + k, c.b + k);
    this.roof.value.set(c.r + k, c.g + k, c.b + k, 1);
    if (!this.P) return;
    this.P.paint.value.set(c.r + k, c.g + k, c.b + k);
    this.P.flat.value = 1;
    if (lum < 1e-3) console.warn("vehicle paint is black, lifted to the floor", this.spec.kind);
  }

  setPaint(p: Paint) {
    this.spec.paint = p;
    this.setFlat(p);
    this.paint.color.copy(p.color);
    this.paint.metalness = p.metal;
    this.paint.roughness = p.rough;
  }

  update(st: VehicleState, night: number, dt: number) {
    this.root.position.set(st.x, st.y, st.z);
    this.root.rotation.set(0, 0, st.yaw);
    if (this.P) {
      // world -> vehicle frame (yaw about z, then the position); the parent groups are untransformed
      const c = Math.cos(st.yaw), s = Math.sin(st.yaw);
      this.P.inv.value.set(c, s, 0, -(c * st.x + s * st.y), -s, c, 0, s * st.x - c * st.y, 0, 0, 1, -st.z, 0, 0, 0, 1);
      this.P.night.value = night;
      this.P.amt.value += (this.photoTarget - this.P.amt.value) * (1 - Math.exp(-dt / 0.25));
      if (this.P.amt.value > 0.995) this.P.amt.value = this.photoTarget;
    }
    if (this.roof.value.w > 0) this.roof.value.set(this.roofBase.x * (1 - 0.8 * night), this.roofBase.y * (1 - 0.8 * night), this.roofBase.z * (1 - 0.8 * night), 1);
    this.root.visible = st.fade > 0.003;
    this.U.ground.value = st.z;
    this.U.fade.value = st.fade;
    this.fading = st.fade < 0.999;
    this.applyTransparent();
    this.U.ghost.value = st.ghost ?? 0;
    (this.shadow.material as THREE.MeshBasicMaterial).opacity = st.fade;
    // wheels roll with the distance travelled (capped against strobing) and steer with the yaw rate
    const ds = Number.isNaN(this.lastDist) ? 0 : st.dist - this.lastDist;
    this.lastDist = st.dist;
    const r = this.wheels[0]?.r ?? TYRE_R;
    if (Math.abs(ds) > 3) this.spin = st.dist / r;
    else this.spin += THREE.MathUtils.clamp(ds / r, -0.42, 0.42);
    const steerT = st.speed > 0.8 ? THREE.MathUtils.clamp(Math.atan((this.wheelbase * st.yawRate) / st.speed), -0.55, 0.55) : this.steer;
    this.steer += (steerT - this.steer) * (1 - Math.exp(-dt / 0.15));
    for (const w of this.wheels) w.node.rotation.set(0, this.spin, w.front ? this.steer : 0, "ZYX");
    // brake lamps: decelerating, or stopped in traffic (not when parked); running lights at dawn
    const braking = !this.spec.parked && (st.accel < -1.3 || st.speed < 0.3) ? 1 : 0;
    this.brake += (braking - this.brake) * (1 - Math.exp(-dt / 0.08));
    const running = this.spec.parked ? 0 : 0.45;
    this.U.tail.value = Math.max(running, night * 1.1) + this.brake * 2.6;
    this.U.head.value = this.spec.parked ? 0 : 0.5 + night * 2;
    for (const m of this.tailMats) m.emissiveIntensity = this.U.tail.value;
  }

  dispose() {
    for (const m of this.mats) m.dispose();
    // the Model 3's geometries are shared with the kit; only procedural bodies and the shadow own theirs
    this.root.traverse((o) => {
      const m = o as THREE.Mesh;
      if (m.isMesh && (m === this.shadow || m.geometry.getAttribute("aMat"))) m.geometry.dispose();
    });
    (this.shadow.material as THREE.Material).dispose();
  }
}
