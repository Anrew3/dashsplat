"""Find out what kind of footage the user gave us.

  hf         the Hugging Face "tesla-fsd-drive-5min" layout: videos/metadata.jsonl + data/telemetry.parquet
             (pipeline/ingest/hf_dataset.py; telemetry, no GPS)
  teslacam   TeslaCam USB folders: <YYYY-MM-DD_HH-MM-SS>-<camera>.mp4 minute groups. With Tesla SEI in the front
             stream (pipeline/ingest/ingest.py: frame seq, speed, heading, GPS) -> "teslacam"; without SEI ->
             "teslacam-nosei" (video only, camera names from the file names, one group).
  app        Tesla mobile-app exports: unlabelled MP4s named by start time, no SEI, no telemetry
             (pipeline/ingest/video_only.py); cameras are identified from image cues (camid.py) unless --cams.

Privacy: only the video stream's packets / frames are read. Container metadata (QuickTime tags including the
location tag) and TeslaCam event.json files are never opened.
"""
import hashlib
import json
import os
import re
from dataclasses import dataclass, field
from pathlib import Path

from pipeline.common.cameras import HW3_CAMS, HW4_CAMS, profile_of

TESLACAM = re.compile(r"^(\d{4}-\d{2}-\d{2}_\d{2}-\d{2}-\d{2})-(" + "|".join(HW4_CAMS) + r")$")


@dataclass
class Source:
    kind: str                      # hf | teslacam | teslacam-nosei | app
    paths: list                    # what the user passed
    root: Path                     # dataset root (hf) or the common folder
    files: dict = field(default_factory=dict)   # teslacam: group -> {cam: path}; app: cam -> path
    cams: list = field(default_factory=list)
    gps: bool = False
    camera_map: list = None        # app: table rows from camid
    map_margin: float = None
    notes: list = field(default_factory=list)
    stored_fp: str = None          # a source re-loaded from a build root (build/source.json), e.g. on a GPU pod

    def fingerprint(self):
        """sha256 over (relative name, size, mtime) of every input file: a changed source invalidates ingest."""
        if self.stored_fp:
            return self.stored_fp
        h = hashlib.sha256()
        for p in sorted(self.input_files()):
            st = Path(p).stat()
            h.update(f"{Path(p).name}|{st.st_size}|{int(st.st_mtime)}\n".encode())
        h.update(json.dumps(self.camera_assignment(), sort_keys=True).encode())
        return h.hexdigest()

    def input_files(self):
        if self.kind == "hf":
            return [*sorted((self.root / "videos").rglob("*.mp4")), self.root / "data/telemetry.parquet",
                    self.root / "data/camera_frames.parquet", self.root / "videos/metadata.jsonl"]
        if self.kind in ("teslacam", "teslacam-nosei"):
            return [p for g in self.files.values() for p in g.values()]
        return list(self.files.values())

    def camera_assignment(self):
        if self.kind == "app":
            return {c: Path(p).name for c, p in self.files.items()}
        return {}

    def profile(self):
        return profile_of(self.cams) or "?"

    def summary(self):
        if self.kind == "hf":
            return f"Hugging Face dataset layout at {self.root} (6 cameras, telemetry, no GPS)"
        if self.kind == "teslacam":
            return (f"TeslaCam with SEI: {len(self.files)} minute group(s), {self.profile().upper()} cameras "
                    f"{self.cams}, GPS {'yes' if self.gps else 'no'}")
        if self.kind == "teslacam-nosei":
            return f"TeslaCam files without SEI: {len(self.files)} group(s), cameras {self.cams} (video only)"
        return f"Tesla app export: {len(self.files)} unlabelled videos (no SEI, no telemetry, no GPS)"


    def save(self, root):
        """build/source.json: lets a later run (the GPU pod) resume from the build root without the footage."""
        p = Path(root) / "build/source.json"
        p.parent.mkdir(parents=True, exist_ok=True)
        files = ({g: {c: Path(f).name for c, f in v.items()} for g, v in self.files.items()}
                 if self.kind.startswith("teslacam") else {c: Path(f).name for c, f in self.files.items()})
        p.write_text(json.dumps(dict(kind=self.kind, cams=self.cams, gps=self.gps, files=files,
                                     camera_map=self.camera_map, fingerprint=self.fingerprint()), indent=1))


def load_saved(root):
    d = json.loads((Path(root) / "build/source.json").read_text())
    return Source(d["kind"], [Path(root)], Path(root), files=d["files"], cams=d["cams"], gps=d["gps"],
                  camera_map=d.get("camera_map"), stored_fp=d["fingerprint"],
                  notes=[f"resumed from the build root {root} (the footage itself is not needed after ingest)"])


def _mp4s(paths):
    out = []
    for p in map(Path, paths):
        if p.is_dir():
            out += [q for q in sorted(p.rglob("*")) if q.is_file() and q.suffix.lower() == ".mp4"
                    and not q.name.startswith("._")]
        elif p.is_file() and p.suffix.lower() == ".mp4":
            out.append(p)
        elif not p.exists():
            raise SystemExit(f"source not found: {p}")
    return out


def front_sei(path, packets=90):
    """(has the front stream Tesla SEI with a frame seq, has it GPS) from the first packets' SEI NAL units."""
    import av
    from pipeline.ingest.ingest import parse_packet
    seq = gps = False
    with av.open(str(path)) as con:  # packets of the video stream only
        st = con.streams.video[0]
        for i, pkt in enumerate(con.demux(st)):
            if i >= packets:
                break
            if not pkt.size:
                continue
            sei, _ = parse_packet(bytes(pkt))
            if sei and "seq" in sei:
                seq = True
                gps = gps or (abs(sei.get("lat", 0.0)) > 1e-6 or abs(sei.get("lon", 0.0)) > 1e-6)
                if gps:
                    break
    return seq, gps


def parse_cams(s, files):
    """--cams front=FILE,back=FILE,... ; FILE is a path or a file name among the given videos."""
    by_name = {f.name: f for f in files}
    out = {}
    for kv in s.split(","):
        if "=" not in kv:
            raise SystemExit(f"--cams: expected cam=FILE, got {kv!r}")
        cam, f = kv.split("=", 1)
        cam = cam.strip()
        if cam not in HW4_CAMS:
            raise SystemExit(f"--cams: unknown camera {cam!r} (one of {HW4_CAMS})")
        p = Path(f)
        if not p.is_file():
            p = by_name.get(f.strip())
        if p is None:
            raise SystemExit(f"--cams: {f!r} is not one of the videos")
        out[cam] = p
    return out


def detect(paths, cams_override=None, group=None, identify=True, log=print):
    paths = [Path(p).expanduser().resolve() for p in paths]
    if len(paths) == 1 and (paths[0] / "build/source.json").is_file():
        return load_saved(paths[0])
    if len(paths) == 1 and paths[0].is_dir() and (paths[0] / "videos/metadata.jsonl").is_file() \
            and (paths[0] / "data/telemetry.parquet").is_file():
        return Source("hf", paths, paths[0], cams=list(HW4_CAMS))
    files = _mp4s(paths)
    if not files:
        raise SystemExit(f"no MP4 videos in {', '.join(map(str, paths))}")
    root = Path(os.path.commonpath([str(f.parent) for f in files]))
    named = [(f, TESLACAM.match(f.stem)) for f in files]
    if all(m for _, m in named):
        groups = {}
        for f, m in named:
            g = groups.setdefault(m.group(1), {})
            if m.group(2) in g:
                raise SystemExit(f"duplicate {m.group(2)} for {m.group(1)}: {g[m.group(2)]} and {f}")
            g[m.group(2)] = f
        sets = {tuple(sorted(g)) for g in groups.values()}
        if len(sets) != 1 or profile_of(next(iter(sets))) is None:
            raise SystemExit("TeslaCam groups must all have the HW4 six or the HW3 four cameras: "
                             + "; ".join(f"{k}: {sorted(v)}" for k, v in sorted(groups.items())))
        cams = [c for c in HW4_CAMS if c in next(iter(groups.values()))]
        first = groups[sorted(groups)[0]]
        seq, gps = front_sei(first["front"])
        if seq:
            return Source("teslacam", paths, root, files=dict(sorted(groups.items())), cams=cams, gps=gps)
        if group is None and len(groups) > 1:
            raise SystemExit(f"{len(groups)} TeslaCam groups without SEI: video-only ingest takes one recording; "
                             f"pass --group <one of {sorted(groups)}>")
        g = group or sorted(groups)[0]
        if g not in groups:
            raise SystemExit(f"--group {g}: not among {sorted(groups)}")
        if profile_of(cams) != "hw3":
            raise SystemExit("video-only ingest (pipeline/ingest/video_only.py) supports the HW3 four cameras only")
        return Source("teslacam-nosei", paths, root, files={g: groups[g]}, cams=cams,
                      notes=["no SEI: camera names from the file names, clock from motion"])
    # app export: unlabelled
    if cams_override:
        m = parse_cams(cams_override, files)
        rows = [dict(file=Path(p).name, camera=c) for c, p in m.items()]
        src = Source("app", paths, root, files=m, cams=list(m), camera_map=rows, notes=["camera map from --cams"])
    else:
        if not identify:
            return Source("app", paths, root, files={f"?{i}": f for i, f in enumerate(files)}, cams=[],
                          notes=["camera map not identified yet"])
        from pipeline.build import camid
        mapping, rows, margin = camid.identify(files)
        by_name = {f.name: f for f in files}
        src = Source("app", paths, root, files={c: by_name[n] for c, n in mapping.items()}, cams=list(camid.HW3_APP),
                     camera_map=rows, map_margin=margin)
    if set(src.files) != set(HW3_CAMS):
        raise SystemExit(f"app export: need exactly the HW3 cameras {HW3_CAMS}, got {sorted(src.files)}")
    src.cams = list(HW3_CAMS)
    return src
