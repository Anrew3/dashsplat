"""What crosses the wire, in both directions, and the checks on it.

UP (Mac -> pod): only source code. `code_bundle()` tars git-tracked text files (pipeline/, viewer/ sources and its
vehicle models, calib/library, deploy/, tools/, licences) and refuses: any image / video / array outside an
allow-list, any `report*` folder (previews may show private footage), files > 2 MB, and any path that names private
footage. The HF dataset is downloaded ON the pod from Hugging Face at a pinned revision. The owner's HW3 clips, the
work folder (../dashsplat-work) and ~/Downloads are never read by this module.

DOWN (pod -> Mac): only /workspace/out/<job>/ (results: student weights, metrics, small previews, reference
scenes), as one tar stream over SSH, extracted into a staging folder, then every file is checked against the pod's
MANIFEST.json (sha256 + size), against an extension allow-list and size caps; anything unexpected is deleted from
staging and reported, and only then is the folder moved into place. Re-running a pull is safe (idempotent).
rsync over the same SSH works too (`rsync -a --checksum -e "ssh ..." root@ip:/workspace/out/ dest/`), but the
manifest check is what makes the result trustworthy, so pull() always runs it.
"""
import hashlib
import io
import json
import os
import shutil
import subprocess
import tarfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]

UP_ROOTS = ("pipeline", "viewer", "calib", "deploy", "tools", "THIRD_PARTY.md", "LICENSE", "NOTICE")
TEXT_EXT = {".py", ".sh", ".md", ".txt", ".json", ".toml", ".cfg", ".ini", ".yaml", ".yml", ".cpp", ".cc", ".h",
            ".hpp", ".cu", ".c", ".swift", ".ts", ".tsx", ".js", ".mjs", ".css", ".html", ".lock", ".csv", ""}
MEDIA_ALLOW = ("viewer/public/models/",)          # vehicle meshes the viewer build needs (no footage)
PRIVATE_MARKERS = ("hw3_video", "hw3-p", "hw3-video", "downloads/", "dashsplat-work", "savedclips", "teslacam")
UP_MAX_BYTES = 2 * 1024 * 1024

DOWN_EXT = {".safetensors": 2_000_000_000, ".json": 50_000_000, ".md": 1_000_000, ".txt": 5_000_000,
            ".log": 20_000_000, ".csv": 20_000_000, ".png": 400_000, ".jpg": 400_000, ".webp": 400_000,
            ".ply": 400_000_000, ".npz": 200_000_000, ".bin": 200_000_000, ".pt": 1_200_000_000}
DOWN_TOTAL_MAX = 12_000_000_000


class PrivacyError(RuntimeError):
    pass


def git_files(repo=REPO, runner=subprocess.run):
    out = runner(["git", "-C", str(repo), "ls-files", "-z", *UP_ROOTS], capture_output=True, check=True).stdout
    return [p for p in out.decode().split("\0") if p]


def upload_ok(path, size):
    """-> (ok, why). Pure; unit-tested."""
    low = path.lower()
    if any(m in low for m in PRIVATE_MARKERS):
        return False, "names private footage"
    if any(part.startswith("report") for part in Path(path).parts[:-1]):
        return False, "report folder (previews may show footage)"
    ext = Path(path).suffix.lower()
    if ext not in TEXT_EXT and not path.startswith(MEDIA_ALLOW):
        return False, f"not source ({ext})"
    if size > UP_MAX_BYTES and not path.startswith(MEDIA_ALLOW):
        return False, f"too large ({size} B)"
    return True, ""


def code_bundle(out_tar, repo=REPO, files=None, extra=()):
    """Write the source tarball. -> dict(files, bytes, skipped{why: n}). extra: (arcname, bytes) pairs (plan.json)."""
    files = git_files(repo) if files is None else files
    kept, skipped, total = [], {}, 0
    for f in files:
        p = repo / f
        if not p.is_file() or p.is_symlink():
            continue
        ok, why = upload_ok(f, p.stat().st_size)
        if not ok:
            skipped[why] = skipped.get(why, 0) + 1
            continue
        kept.append(f)
        total += p.stat().st_size
    with tarfile.open(out_tar, "w:gz") as t:
        for f in kept:
            t.add(repo / f, arcname=f, recursive=False)
        for name, data in extra:
            ti = tarfile.TarInfo(name)
            ti.size, ti.mode = len(data), 0o644
            t.addfile(ti, io.BytesIO(data))
    return dict(files=len(kept), bytes=total, skipped=skipped)


def audit_bundle(tar_path):
    """Re-open the bundle and check every member again (what is actually sent, not what we meant to send)."""
    bad = []
    with tarfile.open(tar_path) as t:
        for m in t.getmembers():
            if m.name in ("plan.json",):
                continue
            ok, why = upload_ok(m.name, m.size)
            if not ok or not m.isfile():
                bad.append((m.name, why or "not a regular file"))
    if bad:
        raise PrivacyError(f"bundle has {len(bad)} disallowed members, e.g. {bad[:3]}")
    return True


def sha256(p, block=1 << 20):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(block), b""):
            h.update(b)
    return h.hexdigest()


def manifest(root):
    """Pod side: MANIFEST.json for everything under root (relative paths)."""
    root = Path(root)
    files = {}
    for p in sorted(root.rglob("*")):
        if p.is_file() and p.name != "MANIFEST.json":
            files[str(p.relative_to(root))] = dict(sha256=sha256(p), bytes=p.stat().st_size)
    m = dict(files=files, total_bytes=sum(f["bytes"] for f in files.values()))
    (root / "MANIFEST.json").write_text(json.dumps(m, indent=1))
    return m


def verify(staging, man):
    """-> (good list, problems list). Deletes files that are not in the manifest, mismatch, or are not allowed."""
    staging = Path(staging)
    good, problems, total = [], [], 0
    listed = man["files"]
    for p in sorted(staging.rglob("*")):
        if not p.is_file() or p.name == "MANIFEST.json":
            continue
        rel = str(p.relative_to(staging))
        ext = p.suffix.lower()
        why = None
        if p.is_symlink():
            why = "symlink"
        elif rel not in listed:
            why = "not in manifest"
        elif ext not in DOWN_EXT:
            why = f"extension {ext} not allowed"
        elif p.stat().st_size > DOWN_EXT[ext]:
            why = f"too large for {ext}"
        elif p.stat().st_size != listed[rel]["bytes"] or sha256(p) != listed[rel]["sha256"]:
            why = "checksum mismatch"
        if why:
            problems.append((rel, why))
            p.unlink()
        else:
            good.append(rel)
            total += p.stat().st_size
    missing = [r for r in listed if r not in good and not any(r == q for q, _ in problems)]
    problems += [(r, "missing") for r in missing]
    if total > DOWN_TOTAL_MAX:
        problems.append(("*", f"total {total} B over {DOWN_TOTAL_MAX}"))
    return good, problems


def safe_extract(tar_stream, dest):
    """Extract a tar stream refusing absolute paths, '..', links and devices."""
    dest = Path(dest).resolve()
    with tarfile.open(fileobj=tar_stream, mode="r|*") as t:
        for m in t:
            target = (dest / m.name).resolve()
            if not str(target).startswith(str(dest) + os.sep) or not (m.isfile() or m.isdir()):
                continue
            if m.isdir():
                target.mkdir(parents=True, exist_ok=True)
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            with t.extractfile(m) as src, open(target, "wb") as dst:
                shutil.copyfileobj(src, dst)


def pull(ssh_cmd, dest, jobs=None, runner=subprocess.Popen):
    """Mac side: stream /workspace/out (or some jobs) over SSH, verify, move into dest. -> report dict."""
    dest = Path(dest)
    staging = dest.with_name(dest.name + ".staging")
    if staging.exists():
        shutil.rmtree(staging)
    staging.mkdir(parents=True)
    sel = " ".join(jobs) if jobs else "."
    proc = runner(ssh_cmd + [f"cd /workspace/rs && PYTHONPATH=. python3 -m pipeline.cuda.session.sync --manifest-only "
                             f"/workspace/out >&2 && cd /workspace/out && tar cf - MANIFEST.json {sel}"],
                  stdout=subprocess.PIPE)
    safe_extract(proc.stdout, staging)
    if proc.wait(timeout=3600):
        raise RuntimeError("artifact stream failed")
    man = json.loads((staging / "MANIFEST.json").read_text())
    if jobs:
        man = dict(files={k: v for k, v in man["files"].items() if k.split("/")[0] in jobs})
    good, problems = verify(staging, man)
    dest.mkdir(parents=True, exist_ok=True)
    for rel in good:
        (dest / rel).parent.mkdir(parents=True, exist_ok=True)
        os.replace(staging / rel, dest / rel)
    (dest / "MANIFEST.json").write_text(json.dumps(man, indent=1))
    shutil.rmtree(staging, ignore_errors=True)
    rep = dict(files=len(good), problems=problems, dest=str(dest))
    (dest / "pull-report.json").write_text(json.dumps(rep, indent=1))
    return rep


if __name__ == "__main__":
    import sys
    if len(sys.argv) == 3 and sys.argv[1] == "--manifest-only":
        manifest(sys.argv[2])
    else:
        raise SystemExit("usage: python -m pipeline.cuda.session.sync --manifest-only <dir>")
