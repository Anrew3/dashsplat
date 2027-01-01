"""A Difix-ref worker process for callers in the main .venv (pipeline/lite/loop.py DifixImprover): Difix3D pins
diffusers 0.25 / transformers 4.38, which the main venv cannot have, so the model lives in the genfill venv and
is driven over stdin / stdout, one JSON request per line:
    {"render": png, "ref": png, "out": png, "timestep": 199}  ->  {"ok": true, "s": seconds}
"""
import json, sys, time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))


def main():
    import cv2
    from pipeline.genfill.difix_mac import MacDifix
    m = MacDifix()
    print(json.dumps(dict(ready=True, peak=m.peak)), flush=True)
    for line in sys.stdin:
        if not line.strip():
            continue
        q = json.loads(line)
        try:
            t0 = time.perf_counter()
            x = cv2.imread(q["render"])[:, :, ::-1]
            r = cv2.imread(q["ref"])[:, :, ::-1]
            y = m(x.copy(), r.copy(), timestep=int(q.get("timestep", 199)))
            cv2.imwrite(q["out"], y[:, :, ::-1])
            print(json.dumps(dict(ok=True, s=round(time.perf_counter() - t0, 3), peak=m.peak)), flush=True)
        except Exception as e:  # noqa: BLE001  (report and keep serving)
            print(json.dumps(dict(ok=False, error=repr(e)[:300])), flush=True)


if __name__ == "__main__":
    main()
