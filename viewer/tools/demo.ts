// One-command demo for a scene: a camera tour (MP4), six stills and a real-vs-render comparison sheet, plus a tiny
// static demo/index.html. The tour is chosen from the scene's own drive.json (chase along the drive, elevated orbits
// where it turns or changes speed, a side pass); it is rendered frame by frame in headless Chrome with real WebGL,
// exactly as tools/capture.ts does (same viewer build, same ?capture=1 stepping, camera paths from
// src/camera/paths.ts), then encoded with ffmpeg.
//
//   bun tools/demo.ts <scene> --scenes <scenes dir> [--dist viewer/dist] [--rs <install root>] [--out <dir>]
//                     [--only video,stills,compare] [--lenses front,left_pillar,...] [--fps 30] [--seconds 24] [--mode live] [--hud] [--size 1280x720]
//   bun tools/demo.ts --gallery <demos dir> <scene dir> [<scene dir> ...]      (top-level index.html linking the demo folders)
//   bun tools/demo.ts <scene> --scenes <dir> --genframes <out dir> --t0 <s> --t1 <s> [--fps 30] [--size 1024x576]
//                     (pipeline/genfill/mac.py: the default chase view as a vehicle-free plate, ?bare=1, one PNG per
//                     frame in <out>/render/, the same frames with ?groundMask=1 in <out>/mask/, cameras in frames.json)
//
// <scene> is a folder name under --scenes (served with deploy/serve.ts, started and stopped here). Output goes to
// <scene dir>/demo/ (tour.mp4, stills/*.jpg, compare/*, demo.json, index.html). The comparison sheet needs the
// install root's real frames (<rs>/data/drive/frames/front/*.jpg + cams/front.json; --rs, default the scene's parent
// folder) and a rig.json; it renders the viewer from the front camera's pose (the viewer's "cams" mode) at several
// keyframes next to the photograph. Machine etiquette: run under `nice -n 10` and check the watchdog first.

import { spawn, spawnSync, type ChildProcess } from "node:child_process";
import { appendFileSync, existsSync, mkdirSync, readdirSync, readFileSync, realpathSync, renameSync, rmSync, writeFileSync } from "node:fs";
import path from "node:path";

const HERE = path.dirname(new URL(import.meta.url).pathname);
const VIEWER = path.resolve(HERE, "..");
const REPO = path.resolve(VIEWER, "..");
const CHROME = process.env.RS_CHROME ?? "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome";

// ---------------------------------------------------------------------------------------------- args

const argv = process.argv.slice(2);
const flag = (k: string) => argv.includes(k);
const opt = (k: string) => {
  const i = argv.indexOf(k);
  return i >= 0 ? argv[i + 1] : undefined;
};
const VALUE_FLAGS = new Set(["--scenes", "--dist", "--rs", "--out", "--only", "--fps", "--seconds", "--mode", "--size", "--gallery", "--t0", "--t1", "--roadeval", "--variants", "--query", "--genframes", "--lenses"]);
const positional = argv.filter((a, i) => !a.startsWith("--") && !VALUE_FLAGS.has(argv[i - 1]));

// ---------------------------------------------------------------------------------------------- gallery

type DemoMeta = { scene: string; duration: number; window: [number, number]; video: boolean; stills: number; compare: number };

function galleryPage(demosDir: string, sceneDirs: string[]) {
  const items = sceneDirs
    .map((d) => path.resolve(d))
    .filter((d) => existsSync(path.join(d, "demo", "demo.json")))
    .map((d) => {
      const meta = JSON.parse(readFileSync(path.join(d, "demo", "demo.json"), "utf8")) as DemoMeta;
      const rel = path.relative(demosDir, path.join(d, "demo")).split(path.sep).join("/");
      const first = existsSync(path.join(d, "demo", "stills")) ? readdirSync(path.join(d, "demo", "stills")).filter((f) => f.endsWith(".jpg")).sort()[0] : null;
      return { meta, rel, first };
    });
  const cards = items
    .map(
      ({ meta, rel, first }) => `  <a class="card" href="${rel}/index.html">
    ${first ? `<img src="${rel}/stills/${first}" alt="" loading="lazy">` : ""}
    <h2>${meta.scene}</h2>
    <p>${meta.video ? `${meta.duration.toFixed(0)} s tour` : "no tour"} &middot; ${meta.stills} stills${meta.compare ? ` &middot; ${meta.compare} photo / render pairs` : ""} &middot; drive ${meta.window[0].toFixed(0)}&ndash;${meta.window[1].toFixed(0)} s</p>
  </a>`,
    )
    .join("\n");
  return `<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>dashsplat demos</title>
<style>
:root{color-scheme:dark light;--bg:#101214;--fg:#e8eaed;--mut:#9aa0a6;--card:#1b1e21}
@media (prefers-color-scheme:light){:root{--bg:#f4f5f6;--fg:#1c1e21;--mut:#5f6368;--card:#fff}}
body{margin:0;padding:24px 16px;background:var(--bg);color:var(--fg);font:15px/1.45 -apple-system,system-ui,sans-serif}
h1{font-size:22px;margin:0 0 4px}.sub{color:var(--mut);margin:0 0 20px}
.grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(300px,1fr));gap:16px;max-width:1200px;margin:0 auto}
.card{display:block;background:var(--card);border-radius:10px;overflow:hidden;color:inherit;text-decoration:none}
.card img{width:100%;aspect-ratio:16/9;object-fit:cover;display:block}
.card h2{font-size:16px;margin:10px 12px 2px}.card p{margin:0 12px 12px;color:var(--mut);font-size:13px}
header{max-width:1200px;margin:0 auto}
</style></head><body>
<header><h1>dashsplat demos</h1><p class="sub">Each scene: a camera tour, six stills and photograph-versus-render pairs, drawn by the viewer from the reconstructed drive.</p></header>
<div class="grid">
${cards}
</div>
</body></html>
`;
}

if (flag("--gallery") || opt("--gallery")) {
  const dir = path.resolve(opt("--gallery") ?? positional[0]);
  const dirs = opt("--gallery") ? positional : positional.slice(1);
  mkdirSync(dir, { recursive: true });
  writeFileSync(path.join(dir, "index.html"), galleryPage(dir, dirs));
  console.log("wrote", path.join(dir, "index.html"));
  process.exit(0);
}

// ---------------------------------------------------------------------------------------------- inputs

const sceneName = positional[0];
if (!sceneName) throw new Error("usage: bun tools/demo.ts <scene> --scenes <scenes dir> [...]  (see the header of this file)");
const SCENES = path.resolve(opt("--scenes") ?? process.env.RS_SCENES ?? path.join(REPO, "scenes"));
const sceneDir = realpathSync(path.join(SCENES, sceneName));
const DIST = path.resolve(opt("--dist") ?? path.join(VIEWER, "dist"));
const OUT = path.resolve(opt("--out") ?? path.join(sceneDir, "demo"));
const RS = opt("--rs") ? path.resolve(opt("--rs")!) : path.dirname(sceneDir);
const FPS = Number(opt("--fps") ?? 30);
const [VW, VH] = (opt("--size") ?? "1280x720").split("x").map(Number);
const ONLY = new Set((opt("--only") ?? "video,stills,compare").split(","));
const MODE = opt("--mode");
const HUD = flag("--hud");

const readJson = <T>(p: string): T | null => {
  try {
    return JSON.parse(readFileSync(p, "utf8")) as T;
  } catch {
    return null;
  }
};

type DriveJson = { t: number[]; x: number[]; y: number[]; yaw: number[]; speed: number[]; duration: number };
const drive = readJson<DriveJson>(path.join(sceneDir, "drive.json"));
if (!drive) throw new Error(`${sceneDir}/drive.json missing`);
const rig = readJson<{ cameras: Record<string, { width: number; height: number }> }>(path.join(sceneDir, "rig.json"));
const build = readJson<{ window?: [number, number] }>(path.join(sceneDir, "build.json"));
const map = readJson<{ tiles?: { t_min?: number; t_max?: number }[] }>(path.join(sceneDir, "map.json"));
const instances = readJson<{ origin: number[]; instances: { id: number; kind: string; status: string; bbox: number[] }[] }>(path.join(sceneDir, "semantics", "instances.json"));

/** the drive-time window the scene actually has content for */
function sceneWindow(): [number, number] {
  if (opt("--t0") && opt("--t1")) return [Number(opt("--t0")), Number(opt("--t1"))];
  if (build?.window) return build.window;
  const tm = (map?.tiles ?? []).filter((t) => t.t_min != null && t.t_max != null);
  if (tm.length && Math.min(...tm.map((t) => t.t_max!)) > 0) {
    const a = Math.min(...tm.map((t) => t.t_min!)), b = Math.max(...tm.map((t) => t.t_max!));
    if (b - a > 1 && b - a < drive!.duration - 1) return [a, b];
  }
  return [drive!.t[0], drive!.t[drive!.t.length - 1]];
}

// ---------------------------------------------------------------------------------------------- tour design

const interp = (arr: number[], t: number) => {
  const T = drive!.t;
  if (t <= T[0]) return arr[0];
  if (t >= T[T.length - 1]) return arr[arr.length - 1];
  let lo = 0, hi = T.length - 1;
  while (hi - lo > 1) {
    const m = (lo + hi) >> 1;
    if (T[m] <= t) lo = m;
    else hi = m;
  }
  const u = (t - T[lo]) / (T[hi] - T[lo] || 1);
  return arr[lo] + (arr[hi] - arr[lo]) * u;
};
const wrap = (a: number) => Math.atan2(Math.sin(a), Math.cos(a));

/** how eventful the drive is at t: turning (rad/s over 1 s) and changing speed (m/s per s over 1.5 s) */
function eventfulness(t: number) {
  const yr = Math.abs(wrap(interp(drive!.yaw, t + 0.5) - interp(drive!.yaw, t - 0.5)));
  const ac = Math.abs(interp(drive!.speed, t + 0.75) - interp(drive!.speed, t - 0.75)) / 1.5;
  return yr / 0.08 + ac / 1.2;
}

type Key = { t: number; pos: number[]; look: number[]; fov?: number };
type Path = { kind: "spline"; frame: "car" | "world"; keys: Key[]; linear: true; reach?: number };

const CHASE_POS = [-9.5, 0, 3.7], CHASE_LOOK = [6, 0, 1.1];
const chaseKey = (t: number, fov = 46): Key => ({ t, pos: CHASE_POS, look: CHASE_LOOK, fov });

function plan() {
  const [w0, w1] = sceneWindow();
  const W = w1 - w0;
  // video length and the drive seconds per video second: real time for long windows, slow motion for short ones
  const V = Math.min(40, Number(opt("--seconds") ?? (W >= 24 ? Math.min(W, 36) : 24)));
  const speed = W >= V ? 1 : W / V;
  const D = V * speed;
  // the window of the drive the tour covers: the stretch with the most going on
  let a = w0;
  if (W > D + 0.5) {
    let best = -1;
    for (let s = w0; s + D <= w1 + 1e-6; s += 1) {
      let sc = 0;
      for (let t = s; t < s + D; t += 1) sc += eventfulness(t);
      if (sc > best) { best = sc; a = s; }
    }
  }
  const b = a + D;
  // interesting moments: local maxima of eventfulness, at least 7 video seconds apart, away from the ends
  const cand: { t: number; s: number }[] = [];
  for (let t = a + 2.5 * speed; t <= b - 2.5 * speed; t += 0.25) cand.push({ t, s: eventfulness(t) });
  cand.sort((p, q) => q.s - p.s);
  const picked: number[] = [];
  const sep = 7 * speed;
  for (const c of cand) {
    if (picked.length >= 3) break;
    if (picked.every((p) => Math.abs(p - c.t) >= sep)) picked.push(c.t);
  }
  // a flat drive (no scores worth the name) still gets orbits, spread over the tour
  if (picked.length < 2) {
    picked.length = 0;
    picked.push(a + 0.3 * D, a + 0.62 * D);
  }
  picked.sort((p, q) => p - q);
  return { w0, w1, a, b, V, speed, interesting: picked };
}

/** an elevated half orbit round the car (car frame), centred on drive time tc, video duration 6 s */
function orbitKeys(tc: number, speed: number): Key[] {
  const O = 6 * speed;
  const keys: Key[] = [];
  const N = 7;
  for (let i = 0; i < N; i++) {
    const u = i / (N - 1);
    const phi = ((180 - 215 * u) * Math.PI) / 180;
    const R = 11.5 - 2.5 * Math.sin(Math.PI * u);
    keys.push({ t: tc - O / 2 + O * u, pos: [1.4 + R * Math.cos(phi), R * Math.sin(phi), 6.8 + 1.5 * Math.sin(Math.PI * u)], look: [1.4, 0, 0.9], fov: 46 });
  }
  return keys;
}
/** a side pass: the camera abeam the car at wheel-arch height, drifting forward then back */
function sideKeys(tc: number, speed: number, side: 1 | -1): Key[] {
  const O = 5 * speed;
  return [-1, -0.34, 0.34, 1].map((u) => ({ t: tc + (u * O) / 2, pos: [1.4 + 2.2 * u, side * (7.2 - 0.6 * Math.abs(u)), 1.3], look: [1.4 - 1.6 * u, 0, 0.95], fov: 40 }));
}

function tourPath(p: ReturnType<typeof plan>): Path {
  const events: { start: number; end: number; keys: Key[] }[] = [];
  for (const tc of p.interesting) {
    const k = orbitKeys(tc, p.speed);
    events.push({ start: k[0].t, end: k[k.length - 1].t, keys: k });
  }
  // the side pass in the longest gap between orbits (or the end of the tour)
  const bounds = [p.a, ...events.flatMap((e) => [e.start, e.end]), p.b];
  let gapA = p.a, gapB = p.a, gap = -1;
  for (let i = 0; i < bounds.length; i += 2) if (bounds[i + 1] - bounds[i] > gap) { gap = bounds[i + 1] - bounds[i]; gapA = bounds[i]; gapB = bounds[i + 1]; }
  const sideAt = (gapA + gapB) / 2;
  const side = sideKeys(sideAt, p.speed, 1);
  if (gap > 7 * p.speed) {
    events.push({ start: side[0].t, end: side[side.length - 1].t, keys: side });
    events.sort((x, y) => x.start - y.start);
  }
  // chase in between, with a second of lead in and out of each event
  const keys: Key[] = [chaseKey(p.a)];
  const lead = 1.0 * p.speed;
  for (const e of events) {
    if (e.start - lead > keys[keys.length - 1].t + 0.1) keys.push(chaseKey(e.start - lead));
    keys.push(...e.keys.filter((k) => k.t > keys[keys.length - 1].t + 0.05));
    keys.push(chaseKey(e.end + lead));
  }
  if (p.b > keys[keys.length - 1].t + 0.1) keys.push(chaseKey(p.b));
  keys.push(chaseKey(p.b + 5));
  // (the first key is the chase at a: before it the path holds it)
  return { kind: "spline", frame: "car", keys, linear: true };
}

type Still = { name: string; t: number; path: Path; caption: string };
function stillsPlan(p: ReturnType<typeof plan>): Still[] {
  const one = (k: Omit<Key, "t">, t: number, frame: "car" | "world" = "car"): Path => ({ kind: "spline", frame, keys: [{ t, ...k }], linear: true });
  const tI = p.interesting;
  const t1 = p.a + 0.18 * (p.b - p.a);
  const tElev = tI[0] ?? p.a + 0.4 * (p.b - p.a);
  const tSide = tI[tI.length - 1] ?? p.a + 0.7 * (p.b - p.a);
  const tMid = (p.a + p.b) / 2;
  const out: Still[] = [];
  out.push({ name: "1-chase", t: t1, path: one({ pos: CHASE_POS, look: CHASE_LOOK, fov: 46 }, t1), caption: "Chase view along the drive" });
  out.push({ name: "2-elevated", t: tElev, path: one({ pos: [-13, 7, 11], look: [5, 0, 0.5], fov: 50 }, tElev), caption: "Elevated, from behind and to the left, at an eventful moment" });
  out.push({ name: "3-side", t: tSide, path: one({ pos: [1.4, -7.6, 1.35], look: [1.4, 0, 1.0], fov: 42 }, tSide), caption: "Side pass, level with the car" });
  out.push({ name: "4-oncoming", t: tMid, path: one({ pos: [9.5, 5.5, 2.0], look: [0, 0, 1.0], fov: 46 }, tMid), caption: "Front three-quarter view, looking back at the car" });
  // close-up: the nearest observed pole, sign or light near the path
  let closeup: Still | null = null;
  if (instances) {
    const o = instances.origin ?? [0, 0, 0];
    let best = { d: 1e9, c: [0, 0, 0], t: 0 };
    for (const i of instances.instances) {
      if (i.status !== "observed" || i.kind === "tree") continue;
      const nobs = (i as { n_observed?: number }).n_observed ?? 0;
      const c = [(i.bbox[0] + i.bbox[3]) / 2 + o[0], (i.bbox[1] + i.bbox[4]) / 2 + o[1], (i.bbox[2] + i.bbox[5]) / 2 + o[2]];
      for (let tt = p.a; tt <= p.b; tt += 0.25) {
        const d = Math.hypot(interp(drive!.x, tt) - c[0], interp(drive!.y, tt) - c[1]);
        if (d / (1 + Math.log10(1 + nobs)) < best.d) best = { d: d / (1 + Math.log10(1 + nobs)), c, t: tt };
      }
    }
    if (best.d < 25) {
      const cx = interp(drive!.x, best.t), cy = interp(drive!.y, best.t);
      const dx = cx - best.c[0], dy = cy - best.c[1], dl = Math.hypot(dx, dy) || 1;
      const tt = Math.max(p.a, best.t - 0.8 * p.speed);
      const R = 8.5;
      closeup = { name: "5-closeup", t: tt, caption: "Close-up of a reconstructed roadside pole or sign", path: one({ pos: [best.c[0] + (dx / dl) * R, best.c[1] + (dy / dl) * R, best.c[2] + 1.0], look: best.c, fov: 45 }, tt, "world") };
    }
  }
  out.push(closeup ?? { name: "5-closeup", t: tI[0] ?? tMid, caption: "Low front corner close-up", path: one({ pos: [5.2, -3.6, 0.9], look: [0.8, 0.2, 0.8], fov: 44 }, tI[0] ?? tMid) });
  const tTree = p.a + 0.78 * (p.b - p.a);
  out.push({ name: "6-treeline", t: tTree, path: one({ pos: [0.5, -4.6, 1.5], look: [18, -12, 2.6], fov: 56 }, tTree), caption: "Roadside, looking along the verge" });
  return out;
}

// ---------------------------------------------------------------------------------------------- chrome / CDP

class CDP {
  private id = 0;
  private pending = new Map<number, { res: (v: any) => void; rej: (e: Error) => void }>();
  constructor(private ws: WebSocket) {
    ws.onclose = () => {
      for (const p of this.pending.values()) p.rej(new Error("CDP closed"));
      this.pending.clear();
    };
    ws.onmessage = (ev) => {
      const msg = JSON.parse(String(ev.data));
      if (msg.id && this.pending.has(msg.id)) {
        const p = this.pending.get(msg.id)!;
        this.pending.delete(msg.id);
        if (msg.error) p.rej(new Error(JSON.stringify(msg.error)));
        else p.res(msg.result);
      }
    };
  }
  static async connect(url: string) {
    const ws = new WebSocket(url);
    await new Promise<void>((res, rej) => {
      ws.onopen = () => res();
      ws.onerror = () => rej(new Error("CDP connect failed"));
    });
    return new CDP(ws);
  }
  send(method: string, params: object = {}, sessionId?: string): Promise<any> {
    const id = ++this.id;
    this.ws.send(JSON.stringify({ id, method, params, ...(sessionId ? { sessionId } : {}) }));
    return new Promise((res, rej) => this.pending.set(id, { res, rej }));
  }
  close() {
    this.ws.close();
  }
}

const cleanup: (() => void)[] = [];
function finish(code: number): never {
  for (const f of cleanup.splice(0).reverse()) {
    try { f(); } catch {}
  }
  process.exit(code);
}
for (const sig of ["SIGTERM", "SIGINT", "SIGHUP"] as const) process.on(sig, () => finish(143));

async function startServer(): Promise<string> {
  const port = 8800 + Math.floor(Math.random() * 400);
  const proc = spawn("bun", [path.join(REPO, "deploy", "serve.ts"), DIST, SCENES, String(port), "127.0.0.1"], { stdio: "ignore" });
  cleanup.push(() => proc.kill());
  for (let i = 0; i < 60; i++) {
    await Bun.sleep(150);
    try {
      if ((await fetch(`http://127.0.0.1:${port}/scenes/index.json`)).ok) return `http://127.0.0.1:${port}`;
    } catch {}
  }
  throw new Error("scene server did not start");
}

async function launchChrome(): Promise<{ proc: ChildProcess; cdp: CDP }> {
  const port = 9300 + Math.floor(Math.random() * 500);
  const profile = path.join(process.env.TMPDIR ?? "/tmp", `rs-demo-chrome-${port}`);
  const proc = spawn(CHROME, [
    "--headless=new", `--remote-debugging-port=${port}`, "--remote-debugging-address=127.0.0.1", `--user-data-dir=${profile}`,
    "--use-angle=metal", "--enable-gpu", "--ignore-gpu-blocklist", "--enable-webgl",
    "--disable-background-timer-throttling", "--disable-renderer-backgrounding", "--disable-backgrounding-occluded-windows",
    "--mute-audio", "--hide-scrollbars", "--no-first-run", "--no-default-browser-check", "--window-size=1920,1080", "about:blank",
  ], { stdio: "ignore" });
  cleanup.push(() => {
    proc.kill();
    try { rmSync(profile, { recursive: true, force: true }); } catch {}
  });
  let ws = "";
  for (let i = 0; i < 100 && !ws; i++) {
    await Bun.sleep(150);
    try {
      ws = (await (await fetch(`http://127.0.0.1:${port}/json/version`)).json()).webSocketDebuggerUrl;
    } catch {}
  }
  if (!ws) throw new Error("chrome did not start");
  return { proc, cdp: await CDP.connect(ws) };
}

// in-page helper: step to a drive time with the frame-exact capture handle and wait until everything for it is in
const HELPER = `
window.__demo = {
  frame() { return new Promise((r) => { let done = false; requestAnimationFrame(() => { if (!done) { done = true; r(); } }); setTimeout(() => { if (!done) { done = true; r(); } }, 250); }); },
  // a splat sort counts once it has finished and started after the step's camera was in place (Spark sorts
  // continuously while it regenerates, so its own flag never goes quiet)
  watchSort() {
    const sp = window.__rs && window.__rs.spark;
    if (!sp || sp.__capWrapped || !sp.driveSort) return;
    const orig = sp.driveSort.bind(sp);
    sp.driveSort = async function () {
      const before = sp.lastSortTime;
      await orig();
      if (sp.lastSortTime !== before) sp.__sortedAt = sp.lastSortTime;
    };
    sp.__capWrapped = true;
  },
  sortAfter: 0,
  // (a scene with no splats never sorts: give up waiting for one after 1.5 s)
  sorted() { const sp = window.__rs && window.__rs.spark; return !sp || !sp.__capWrapped || (sp.__sortedAt || 0) > this.sortAfter || performance.now() - this.sortAfter > 1500; },
  busy(s) { return s.tiles > 0 || s.unfaded > 0 || (s.splats !== false && !this.sorted()) || s.atlas > 0 || s.movers > 0 || !s.kit || s.gen > 0 || s.env > 0; },
  async settle(minFrames, maxMs) {
    const t0 = performance.now(); let ok = 0, n = 0, last;
    while (performance.now() - t0 < maxMs) {
      await this.frame(); n++;
      last = window.__capture.state();
      if (this.busy(last)) ok = 0; else ok++;
      if (ok >= minFrames && n >= minFrames + 1) return { ok: true, ms: Math.round(performance.now() - t0) };
    }
    return { ok: false, ms: Math.round(performance.now() - t0), state: last };
  },
  async step(T, dt, path, maxMs) {
    const cap = window.__capture;
    this.watchSort();
    if (path !== undefined) cap.setPath(path);
    cap.step(T, dt);
    await this.frame(); await this.frame();
    this.sortAfter = performance.now();
    let r = await this.settle(3, maxMs || 45000);
    cap.requestEnv();
    await this.frame(); await this.frame();
    this.sortAfter = performance.now();
    const r2 = await this.settle(3, 10000);
    await new Promise((res) => setTimeout(res, 70));
    await this.frame();
    return { ok: r.ok && r2.ok, ms: r.ms + r2.ms, state: r.ok ? r2.state : r.state };
  },
  cams(index) { const c = window.__rs.ctl; c.setMode(index == null ? "chase" : "cams"); if (index != null) c.camIndex = index; },
  hud(on) { window.__capture.hud(on); },
  car(on) { window.__capture.car(on); },
};`;

class Page {
  constructor(readonly cdp: CDP, readonly session: string) {}
  ev(expression: string, awaitPromise = false) {
    return this.cdp.send("Runtime.evaluate", { expression, awaitPromise, returnByValue: true }, this.session).then((r) => {
      if (r.exceptionDetails) throw new Error("page: " + JSON.stringify(r.exceptionDetails).slice(0, 300));
      return r.result?.value;
    });
  }
  async size(w: number, h: number) {
    await this.cdp.send("Emulation.setDeviceMetricsOverride", { width: w, height: h, deviceScaleFactor: 1, mobile: false }, this.session);
  }
  async shot(format: "jpeg" | "png" = "jpeg", quality = 92) {
    const r = await this.cdp.send("Page.captureScreenshot", { format, ...(format === "jpeg" ? { quality } : {}), optimizeForSpeed: true, captureBeyondViewport: false }, this.session);
    return Buffer.from(r.data, "base64");
  }
  step(T: number, dt: number, p?: Path | null, maxMs?: number) {
    return (this.ev(`window.__demo.step(${T}, ${dt}, ${p === undefined ? "undefined" : JSON.stringify(p)}, ${maxMs ?? 45000})`, true) as Promise<{ ok: boolean; ms: number; state?: unknown }>).then((r) => {
      if (process.env.DEMO_DEBUG) console.log("   step", T, JSON.stringify(r));
      return r;
    });
  }
}

async function openPage(base: string, cdp: CDP, t: number, w: number, h: number, extra = opt("--query") ?? ""): Promise<Page> {
  const targets = (await cdp.send("Target.getTargets")).targetInfos as { targetId: string; type: string }[];
  const targetId = targets.find((x) => x.type === "page")?.targetId ?? (await cdp.send("Target.createTarget", { url: "about:blank" })).targetId;
  const { sessionId } = await cdp.send("Target.attachToTarget", { targetId, flatten: true });
  await cdp.send("Page.enable", {}, sessionId);
  await cdp.send("Runtime.enable", {}, sessionId);
  await cdp.send("Page.bringToFront", {}, sessionId);
  await cdp.send("Emulation.setFocusEmulationEnabled", { enabled: true }, sessionId);
  const page = new Page(cdp, sessionId);
  await page.size(w, h);
  const q = new URLSearchParams({ scene: sceneName, t: String(t), paused: "1", dpr: "1", capture: "1", ...(MODE ? { mode: MODE } : {}) });
  for (const [k, v] of new URLSearchParams(extra)) q.set(k, v);
  await cdp.send("Page.navigate", { url: `${base}/?${q}` }, sessionId);
  for (let i = 0; ; i++) {
    await Bun.sleep(250);
    const ok = await page.ev("!!(window.__rs && window.__rs.drive && window.__capture)").catch(() => false);
    if (ok) break;
    if (i > 480) throw new Error("scene did not load");
  }
  await page.ev(HELPER);
  // the scene's own layers (tiles, ground, semantics) arrive after the drive: wait for them to stop changing
  await Bun.sleep(1500);
  await page.ev(`window.__demo.hud(${HUD})`);
  return page;
}

// ---------------------------------------------------------------------------------------------- jobs

function encoder(file: string, w: number, h: number) {
  const ff = spawn("ffmpeg", ["-v", "error", "-y", "-f", "image2pipe", "-framerate", String(FPS), "-c:v", "mjpeg", "-i", "-",
    "-vf", `scale=${w}:${h}:flags=lanczos`, "-c:v", "libx264", "-preset", "medium", "-crf", "19", "-pix_fmt", "yuv420p", "-g", String(FPS * 2), "-movflags", "+faststart", file], { stdio: ["pipe", "inherit", "inherit"] });
  const done = new Promise<number>((res) => ff.on("close", (c) => res(c ?? 1)));
  return {
    async write(buf: Buffer) {
      if (!ff.stdin!.write(buf)) await new Promise((r) => ff.stdin!.once("drain", r));
    },
    end() {
      ff.stdin!.end();
      return done;
    },
  };
}

async function renderVideo(page: Page, p: ReturnType<typeof plan>, tp: Path) {
  const n = Math.round(p.V * FPS);
  const dt = p.speed / FPS;
  const file = path.join(OUT, "tour.mp4");
  const enc = encoder(file + ".part.mp4", VW, VH);
  await page.size(VW, VH);
  await page.ev("window.__demo.cams(null)");
  const t0 = performance.now();
  let unsettled = 0;
  // two lead-in steps before the first frame so the tiles around the start are in
  await page.step(p.a, 0, tp);
  for (let i = 0; i < n; i++) {
    const T = p.a + i * dt;
    const r = await page.step(T, dt, undefined, 20000);
    if (!r.ok) unsettled++;
    await enc.write(await page.shot("jpeg", 92));
    if (i % 60 === 0) console.log(`  tour frame ${i}/${n} T ${T.toFixed(2)} (${((performance.now() - t0) / 1000).toFixed(0)} s)`);
  }
  if ((await enc.end()) !== 0) throw new Error("ffmpeg failed");
  renameSync(file + ".part.mp4", file);
  console.log(`  tour done in ${((performance.now() - t0) / 1000).toFixed(0)} s, ${unsettled} unsettled frames`);
  return { frames: n, unsettled };
}

async function renderStills(page: Page, stills: Still[]) {
  mkdirSync(path.join(OUT, "stills"), { recursive: true });
  await page.size(1920, 1080);
  await page.ev("window.__demo.cams(null)");
  for (const s of stills) {
    await page.step(s.t, 0.033, s.path);
    // a second step at the same time lets the splat sort and any late tile finish
    await page.step(s.t, 0.033, s.path);
    writeFileSync(path.join(OUT, "stills", `${s.name}.jpg`), await page.shot("jpeg", 93));
    console.log("  still", s.name);
  }
}

// The viewer's own camera order is rig.ts CAMERA_ORDER then extras, NOT rig.json key order; ask the page by name.
async function lensIndex(page: Page, lens: string): Promise<number> {
  const names: string[] = await page.ev("window.__rs.rigCams.map((g) => g.name)");
  const i = names.indexOf(lens);
  if (i < 0) throw new Error(`lens ${lens} not in the viewer's rig (${names.join(",")})`);
  return i;
}

type Pair = { n: number; t: number; photo: string; render: string; lens?: string; fov?: number };
async function renderCompare(page: Page, p: ReturnType<typeof plan>): Promise<Pair[]> {
  const lenses = (opt("--lenses") ?? "front").split(",");
  const pairs: Pair[] = [];
  mkdirSync(path.join(OUT, "compare"), { recursive: true });
  await page.ev("window.__demo.car(false)");
  for (const lens of lenses) {
    const frames = path.join(RS, "data", "drive", "frames", lens);
    const table = readJson<{ n: number; t: number }[]>(path.join(RS, "data", "drive", "cams", lens + ".json"));
    const cam = rig?.cameras?.[lens];
    if (!cam || !existsSync(frames) || !table) {
      console.log(`  compare: no rig.json / real frames for ${lens}, skipped`);
      continue;
    }
    const have = new Set(readdirSync(frames).filter((f) => f.endsWith(".jpg")).map((f) => Number(f.slice(0, -4))));
    const cand = table.filter((r) => have.has(r.n) && r.t >= p.w0 + 0.8 && r.t <= p.w1 - 0.8);
    if (!cand.length) continue;
    const K = Math.min(lenses.length > 1 ? 2 : 4, cand.length);
    const picks = Array.from({ length: K }, (_, i) => cand[Math.round(((i + 0.5) / K) * (cand.length - 1))]);
    const W = 960, H = Math.round((W * cam.height) / cam.width);
    await page.size(W, H);
    await page.ev(`window.__demo.cams(${await lensIndex(page, lens)})`);
    const sfx = lens === "front" && lenses.length === 1 ? "" : lens + "-";
    for (const r of picks) {
      await page.step(r.t, 0.033, null);
      await page.step(r.t, 0.033, null);
      const render = `render-${sfx}${String(r.n).padStart(6, "0")}.jpg`;
      const photo = `photo-${sfx}${String(r.n).padStart(6, "0")}.jpg`;
      writeFileSync(path.join(OUT, "compare", render), await page.shot("jpeg", 93));
      const fov = (await page.ev("window.__rs.ctl.camera.fov").catch(() => undefined)) as number | undefined;
      const sc = spawnSync("ffmpeg", ["-v", "error", "-y", "-i", path.join(frames, String(r.n).padStart(6, "0") + ".jpg"), "-vf", `scale=${W}:${H}`, "-q:v", "3", path.join(OUT, "compare", photo)]);
      if (sc.status !== 0) throw new Error("ffmpeg photo scale failed");
      pairs.push({ n: r.n, t: r.t, photo, render, lens, fov });
      console.log("  compare", lens, r.n, r.t.toFixed(2));
    }
  }
  const wb = await page.ev("(() => { const s = window.__rs.getStats(); return { wb: s.wb ?? null, road: s.road ?? null }; })()").catch(() => null);
  console.log("  compare grade:", JSON.stringify(wb));
  if (wb) writeFileSync(path.join(OUT, "compare", "grade.json"), JSON.stringify(wb));
  await page.ev("window.__demo.car(true)");
  await page.ev("window.__demo.cams(null)");
  // sheet: photo | render per row (rows scaled to one width so lenses of different aspect stack)
  const rows: string[] = [];
  for (const pr of pairs) {
    const row = path.join(OUT, "compare", `row-${pr.render.slice(7, -4)}.jpg`);
    spawnSync("ffmpeg", ["-v", "error", "-y", "-i", path.join(OUT, "compare", pr.photo), "-i", path.join(OUT, "compare", pr.render), "-filter_complex", "[0]scale=960:600:force_original_aspect_ratio=decrease,pad=960:600[a];[1]scale=960:600:force_original_aspect_ratio=decrease,pad=960:600[b];[a][b]hstack=inputs=2", "-q:v", "3", row]);
    rows.push(row);
  }
  const args = ["-v", "error", "-y", ...rows.flatMap((r) => ["-i", r]), "-filter_complex", rows.length > 1 ? `vstack=inputs=${rows.length}` : "null", "-q:v", "3", path.join(OUT, "compare", "sheet.jpg")];
  spawnSync("ffmpeg", args);
  for (const r of rows) rmSync(r);
  return pairs;
}

// ---------------------------------------------------------------------------------------------- index page

function indexPage(meta: DemoMeta & { window: [number, number] }, stills: Still[], pairs: Pair[], tourFile: boolean) {
  const stillFigs = stills.map((s) => `    <figure><a href="stills/${s.name}.jpg"><img src="stills/${s.name}.jpg" alt="${s.caption}" loading="lazy"></a><figcaption>${s.caption} (drive time ${s.t.toFixed(1)} s)</figcaption></figure>`).join("\n");
  const pairRows = pairs.map((r) => `    <div class="pair"><figure><img src="compare/${r.photo}" alt="photograph" loading="lazy"><figcaption>Photograph, ${r.lens ?? "front"} camera, ${r.t.toFixed(2)} s</figcaption></figure><figure><img src="compare/${r.render}" alt="render" loading="lazy"><figcaption>Render from the same camera pose</figcaption></figure></div>`).join("\n");
  return `<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>${meta.scene} demo</title>
<style>
:root{color-scheme:dark light;--bg:#101214;--fg:#e8eaed;--mut:#9aa0a6}
@media (prefers-color-scheme:light){:root{--bg:#f4f5f6;--fg:#1c1e21;--mut:#5f6368}}
body{margin:0;padding:20px 16px 48px;background:var(--bg);color:var(--fg);font:15px/1.45 -apple-system,system-ui,sans-serif}
main{max-width:1100px;margin:0 auto}h1{font-size:22px;margin:0 0 4px}h2{font-size:17px;margin:28px 0 8px}
p{color:var(--mut);margin:0 0 12px}a{color:inherit}video,img{width:100%;display:block;border-radius:8px}
.grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(320px,1fr));gap:12px}
.pair{display:grid;grid-template-columns:1fr 1fr;gap:8px;margin-bottom:10px}
figure{margin:0}figcaption{color:var(--mut);font-size:12.5px;margin-top:4px}
@media (max-width:640px){.pair{grid-template-columns:1fr}}
</style></head><body><main>
<h1>${meta.scene}</h1>
<p>Drive ${meta.window[0].toFixed(0)}&ndash;${meta.window[1].toFixed(0)} s, rendered by the dashsplat viewer. <a href="../../../demos/index.html" id="up" hidden>All demos</a></p>
${tourFile ? `<h2>Camera tour</h2>\n<video src="tour.mp4" controls loop muted playsinline preload="metadata"></video>` : ""}
<h2>Stills</h2>
<div class="grid">
${stillFigs}
</div>
${pairs.length ? `<h2>Photograph and render</h2>\n<p>The viewer drawn from the front camera's own pose at keyframes of the drive, beside the photograph. <a href="compare/sheet.jpg">Whole sheet</a></p>\n${pairRows}` : ""}
</main></body></html>
`;
}


// --roadeval <views.json> --variants "name:query;name:query" [--out <dir>]: renders the viewer from held-out camera
// poses (pipeline/lite/road_eval.py scores them) once per variant of URL parameters, to <out>/<variant>/<cam>_<n>.png
async function roadEval(base: string, cdp: CDP, viewsFile: string) {
  const views = readJson<{ cam: string; n: number; t: number }[]>(viewsFile)!;
  const outDir = opt("--out") ?? path.join(sceneDir, "roadeval");
  const variants = (opt("--variants") ?? "base:").split(";").map((v) => [v.slice(0, v.indexOf(":")), v.slice(v.indexOf(":") + 1)]);
  for (const [name, query] of variants) {
    const dir = path.join(outDir, name);
    mkdirSync(dir, { recursive: true });
    const page = await openPage(base, cdp, views[0].t, 724, 469, query);
    await page.ev("window.__demo.car(false)");
    for (const v of views) {
      await page.ev(`window.__demo.cams(${await lensIndex(page, v.cam)})`);
      await page.step(v.t, 0.033, null);
      await page.step(v.t, 0.033, null);
      const fov = await page.ev("window.__rs.ctl.camera.fov");
      writeFileSync(path.join(dir, `${v.cam}_${v.n}.png`), await page.shot("png"));
      writeFileSync(path.join(dir, `${v.cam}_${v.n}.json`), JSON.stringify({ fov, t: v.t, query }));
    }
    console.log("  roadeval", name, views.length, "views");
  }
}

// --genframes <dir> --t0 --t1: the default chase view, frame by frame, for a generated clip (pipeline/genfill/mac.py):
// <dir>/render/NNNN.png (?bare=1: no ego car, ribbon or vehicles), <dir>/mask/NNNN.png (?bare=1&groundMask=1: the
// textured ground as key colours, green observed, red predicted), <dir>/frames.json (time, camera per frame)
async function genFrames(base: string, cdp: CDP, dir: string) {
  const t0 = Number(opt("--t0")), t1 = Number(opt("--t1"));
  const n = Math.floor((t1 - t0) * FPS + 1e-6) + 1;
  const frames: { n: number; t: number; fov: number; pos: number[]; quat: number[]; ok: boolean }[] = [];
  const extra = opt("--query") ?? "";
  if (!flag("--twopass")) {
    // MACGEN2: one pass, both pictures per settled frame (the ground's key colours are a uniform: toggled in place,
    // no second step), and frames.jsonl appended per frame so `mac.py fix --follow` can work alongside the capture
    for (const sub of ["render", "mask"]) mkdirSync(path.join(dir, sub), { recursive: true });
    // mode=live: a scene that already has a generated clip would otherwise switch to it (Generative auto mode) and
    // capture the old clip instead of the 3D render
    const page = await openPage(base, cdp, t0, VW, VH, `bare=1&mode=live${extra ? "&" + extra : ""}`);
    await page.ev("window.__demo.cams(null)");
    await page.step(t0, 0, null);
    console.log("  ground atlas:", await page.ev("(() => { const a = window.__rs.atlas; return a ? { tiles: a.group ? a.group.children.length : null, visible: a.group.visible, stats: a.stats, groundOn: window.__rs.groundOn, mode: window.__rs.mode, memBlend: window.__rs.memBlend, dir: !!window.__rs.director } : null; })()"));
    const live = path.join(dir, "frames.jsonl");
    writeFileSync(live, JSON.stringify({ scene: sceneName, t0, t1, fps: FPS, size: [VW, VH], pose: "chase", n }) + "\n");
    const tic = performance.now();
    for (let i = 0; i < n; i++) {
      const T = t0 + i / FPS;
      const name = `${String(i).padStart(4, "0")}.png`;
      const r = await page.step(T, 1 / FPS, undefined, 20000);
      const c = (await page.ev("(() => { const c = window.__rs.ctl.camera; return { fov: c.fov, pos: c.position.toArray(), quat: c.quaternion.toArray() }; })()")) as { fov: number; pos: number[]; quat: number[] };
      const img = await page.shot("png");
      await page.ev("(async () => { const a = window.__rs.atlas; if (a) { a.__pred = a.predicted; a.maskMode = true; } await window.__demo.frame(); await window.__demo.frame(); })()", true);
      const msk = await page.shot("png");
      await page.ev("(async () => { const a = window.__rs.atlas; if (a) { a.maskMode = false; a.predicted = a.__pred; } await window.__demo.frame(); })()", true);
      for (const [sub, buf] of [["mask", msk], ["render", img]] as const) {
        const file = path.join(dir, sub, name);
        writeFileSync(file + ".tmp", buf);
        renameSync(file + ".tmp", file);
      }
      const f = { n: i, t: +T.toFixed(4), fov: c.fov, pos: c.pos, quat: c.quat, ok: r.ok };
      frames.push(f);
      appendFileSync(live, JSON.stringify(f) + "\n");
      if (i % 30 === 0) console.log(`  frame ${i}/${n} T ${T.toFixed(2)} (${((performance.now() - tic) / 1000).toFixed(0)} s)`);
    }
    writeFileSync(path.join(dir, "frames.json"), JSON.stringify({ scene: sceneName, t0, t1, fps: FPS, size: [VW, VH], pose: "chase", frames }, null, 1));
    console.log("  genframes", n, "frames to", dir, `${((performance.now() - tic) / 1000 / n).toFixed(2)} s per frame (one pass)`);
    return;
  }
  for (const [sub, q] of [["render", "bare=1&mode=live"], ["mask", "bare=1&mode=live&groundMask=1"]] as const) {
    mkdirSync(path.join(dir, sub), { recursive: true });
    const page = await openPage(base, cdp, t0, VW, VH, `${q}${extra ? "&" + extra : ""}`);
    await page.ev("window.__demo.cams(null)");
    await page.step(t0, 0, null);
    const tic = performance.now();
    for (let i = 0; i < n; i++) {
      const T = t0 + i / FPS;
      const file = path.join(dir, sub, `${String(i).padStart(4, "0")}.png`);
      const r = await page.step(T, 1 / FPS, undefined, 20000);
      writeFileSync(file + ".tmp", await page.shot("png"));
      renameSync(file + ".tmp", file);
      if (sub === "render") {
        const c = (await page.ev("(() => { const c = window.__rs.ctl.camera; return { fov: c.fov, pos: c.position.toArray(), quat: c.quaternion.toArray() }; })()")) as { fov: number; pos: number[]; quat: number[] };
        frames.push({ n: i, t: +T.toFixed(4), fov: c.fov, pos: c.pos, quat: c.quat, ok: r.ok });
      }
      if (i % 30 === 0) console.log(`  ${sub} frame ${i}/${n} T ${T.toFixed(2)} (${((performance.now() - tic) / 1000).toFixed(0)} s)`);
    }
  }
  writeFileSync(path.join(dir, "frames.json"), JSON.stringify({ scene: sceneName, t0, t1, fps: FPS, size: [VW, VH], pose: "chase", frames }, null, 1));
  console.log("  genframes", n, "frames to", dir);
}

// ---------------------------------------------------------------------------------------------- main

async function main() {
  const keepAlive = setInterval(() => {}, 1000);
  cleanup.push(() => clearInterval(keepAlive));
  mkdirSync(OUT, { recursive: true });
  const p = plan();
  const tp = tourPath(p);
  const stills = stillsPlan(p);
  console.log(`${sceneName}: window ${p.w0.toFixed(1)}-${p.w1.toFixed(1)} s, tour ${p.a.toFixed(1)}-${p.b.toFixed(1)} s drive in ${p.V} s (x${p.speed.toFixed(2)}), eventful at ${p.interesting.map((t) => t.toFixed(1)).join(", ")} s`);
  if (!existsSync(path.join(DIST, "index.html"))) throw new Error(`no viewer build at ${DIST} (cd viewer && bun run build)`);
  const base = await startServer();
  const { cdp } = await launchChrome();
  cleanup.push(() => cdp.close());
  if (opt("--genframes")) {
    await genFrames(base, cdp, path.resolve(opt("--genframes")!));
    clearInterval(keepAlive);
    finish(0);
  }
  if (opt("--roadeval")) {
    await roadEval(base, cdp, path.resolve(opt("--roadeval")!));
    clearInterval(keepAlive);
    finish(0);
  }
  const page = await openPage(base, cdp, p.a, VW, VH);
  let pairs: Pair[] = [];
  let video = false;
  if (ONLY.has("stills")) await renderStills(page, stills);
  if (ONLY.has("compare")) pairs = await renderCompare(page, p);
  if (ONLY.has("video")) {
    await renderVideo(page, p, tp);
    video = true;
  }
  video = video || existsSync(path.join(OUT, "tour.mp4"));
  const have = existsSync(path.join(OUT, "stills")) ? stills.filter((s) => existsSync(path.join(OUT, "stills", `${s.name}.jpg`))) : [];
  if (!pairs.length && existsSync(path.join(OUT, "compare"))) {
    // a re-run of one part keeps the others' pairs
    pairs = readdirSync(path.join(OUT, "compare")).filter((f) => f.startsWith("render-")).sort().map((f) => {
      const m = /^render-(?:(.+)-)?(\d+)\.jpg$/.exec(f)!;
      const n = Number(m[2]), lens = m[1];
      return { n, t: readJson<{ n: number; t: number }[]>(path.join(RS, "data", "drive", "cams", (lens ?? "front") + ".json"))?.find((r) => r.n === n)?.t ?? 0, photo: f.replace("render-", "photo-"), render: f, lens };
    });
  }
  const meta: DemoMeta = { scene: sceneName, duration: p.V, window: [p.a, p.b], video, stills: have.length, compare: pairs.length };
  writeFileSync(path.join(OUT, "demo.json"), JSON.stringify({ ...meta, scene_window: [p.w0, p.w1], speed: p.speed, fps: FPS, size: [VW, VH], interesting_s: p.interesting, tour: tp.keys.length, stills: have.map((s) => ({ name: s.name, t: s.t, caption: s.caption })), compare: pairs }, null, 1));
  writeFileSync(path.join(OUT, "index.html"), indexPage(meta, have, pairs, video).replace(' <a href="../../../demos/index.html" id="up" hidden>All demos</a>', ""));
  console.log("wrote", path.join(OUT, "index.html"));
  clearInterval(keepAlive);
  finish(0);
}

main().catch((e) => {
  console.error(e);
  finish(1);
});
