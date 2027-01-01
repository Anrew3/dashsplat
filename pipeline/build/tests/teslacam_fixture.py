"""A tiny synthetic TeslaCam folder with Tesla-style SEI (for pipeline.build source detection and dry runs).

    python pipeline/build/tests/teslacam_fixture.py <out dir> [--cams hw4|hw3] [--seconds 3]

Writes <out>/<YYYY-MM-DD_HH-MM-SS>-<cam>.mp4: 96x64 H.264 at 36 fps, each access unit preceded by an SEI NAL in
the layout pipeline/ingest/ingest.py parses (payload 0x42... 0x69 + protobuf: ver, seq, speed, lat, lon,
heading). The position is synthetic (a made-up straight line near 0, 0), not a real place.
"""
import argparse
import struct
from fractions import Fraction
from pathlib import Path

import numpy as np

from pipeline.common.cameras import HW3_CAMS, HW4_CAMS


def _varint(v):
    out = bytearray()
    while True:
        b = v & 0x7F
        v >>= 7
        out.append(b | (0x80 if v else 0))
        if not v:
            return bytes(out)


def proto(ver, seq, speed, lat, lon, heading):
    return (_varint(1 << 3) + _varint(ver) + _varint(3 << 3) + _varint(seq) + _varint(4 << 3 | 5)
            + struct.pack("<f", speed) + _varint(11 << 3 | 1) + struct.pack("<d", lat)
            + _varint(12 << 3 | 1) + struct.pack("<d", lon) + _varint(13 << 3 | 1) + struct.pack("<d", heading))


def _escape(b):
    out, z = bytearray(), 0
    for x in b:
        if z >= 2 and x <= 3:
            out.append(3)
            z = 0
        out.append(x)
        z = z + 1 if x == 0 else 0
    return bytes(out)


def sei_nal(payload):
    body = b"\x42" * 3 + b"\x69" + payload
    rbsp = bytes([5, len(body)]) + body + b"\x80"
    nal = b"\x06" + _escape(rbsp)
    return struct.pack(">I", len(nal)) + nal


def write(out, cams="hw4", seconds=3.0, fps=36, stamp="2026-01-02_03-04-05"):
    import av
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    names = HW4_CAMS if cams == "hw4" else HW3_CAMS
    n = int(seconds * fps)
    for ci, cam in enumerate(names):
        path = out / f"{stamp}-{cam}.mp4"
        tmp = out / f".{cam}.tmp.mp4"
        with av.open(str(tmp), "w") as c:
            st = c.add_stream("libx264", rate=fps)
            st.width, st.height, st.pix_fmt = 96, 64, "yuv420p"
            st.options = {"bf": "0", "g": "12"}
            for i in range(n):
                img = np.zeros((64, 96, 3), np.uint8)
                img[:, (i * 2 + ci * 7) % 96] = 255
                img[40:, :] = 90
                for p in st.encode(av.VideoFrame.from_ndarray(img, format="rgb24")):
                    c.mux(p)
            for p in st.encode():
                c.mux(p)
        with av.open(str(tmp)) as src, av.open(str(path), "w") as dst:
            s_in = src.streams.video[0]
            s_out = dst.add_stream_from_template(s_in)
            for i, pkt in enumerate(src.demux(s_in)):
                if not pkt.size:
                    continue
                seq = 1000 + i + ci  # cameras start one frame apart
                t = i / fps
                payload = proto(1, seq, 10.0, 1e-5 * t * 10, 1e-5, 90.0)
                q = av.Packet(sei_nal(payload) + bytes(pkt))
                q.pts, q.dts, q.time_base, q.stream = pkt.pts, pkt.dts, pkt.time_base, s_out
                q.is_keyframe = pkt.is_keyframe
                dst.mux(q)
        tmp.unlink()
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--cams", default="hw4", choices=["hw4", "hw3"])
    ap.add_argument("--seconds", type=float, default=3.0)
    a = ap.parse_args()
    print(write(a.out, a.cams, a.seconds))
