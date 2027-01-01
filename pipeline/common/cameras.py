"""Camera sets (rig profiles) and the fixed orderings the pipeline stages use.

Pure python, no heavy imports, so ingest, runner, depth and viewer-side tooling can all share it.

The orderings below are exact copies of the lists that used to be written out in each stage. They
differ between stages on purpose (positional code indexes by them); do not "tidy" them.
HW4 behaviour must stay byte-identical, see pipeline/common/tests/test_cameras.py.
"""
import json
from pathlib import Path

# ingest.py / raw.py order (file discovery, per-camera tables, meta.json "cams")
HW4_CAMS = ["front", "back", "left_repeater", "right_repeater", "left_pillar", "right_pillar"]
HW3_CAMS = ["front", "back", "left_repeater", "right_repeater"]

# rscommon.py / genfill/views.py / run/stages.py road-pose check: index order of road pairs.npy
HW4_ORDER_DEPTH = ["front", "back", "left_pillar", "right_pillar", "left_repeater", "right_repeater"]
# groundtex/atlas.py
HW4_ORDER_ATLAS = ["front", "left_pillar", "right_pillar", "back", "left_repeater", "right_repeater"]

PROFILES = {"hw4": HW4_CAMS, "hw3": HW3_CAMS}


def profile_of(cams):
    """'hw3' / 'hw4' for exactly that camera set (any order, any iterable of names), else None."""
    s = set(cams)
    for name, lst in PROFILES.items():
        if s == set(lst):
            return name
    return None


def _names(rig):
    if isinstance(rig, (str, Path)):
        rig = json.loads(Path(rig).read_text())
    if isinstance(rig, dict) and "cameras" in rig:
        rig = rig["cameras"]
    return list(rig)


def ordered(cams, order):
    """The members of `order` (a full HW4 ordering) that are in `cams`, keeping the order."""
    s = set(cams)
    return [c for c in order if c in s]


def cams_from_rig(rig, order=None):
    """Camera names of a rig (path, rig.json dict or cameras dict) in the given order.

    order defaults to the ingest order of the matching profile. Raises ValueError when the rig is
    neither the HW3 nor the HW4 set.
    """
    names = _names(rig)
    prof = profile_of(names)
    if prof is None:
        raise ValueError(
            f"unsupported camera set {sorted(names)}; expected HW4 {sorted(HW4_CAMS)} or HW3 {sorted(HW3_CAMS)}"
        )
    return ordered(names, order or PROFILES[prof])


def active_cams(order, rig_path=None):
    """`order` unchanged unless rig_path holds a valid HW3 rig, then its HW3 subset.

    Anything else (no rig, HW4 rig, unknown set) returns a copy of `order`, i.e. the HW4 behaviour.
    """
    try:
        if rig_path is not None and Path(rig_path).is_file() and profile_of(_names(rig_path)) == "hw3":
            return ordered(order, HW3_CAMS)
    except (OSError, ValueError):
        pass
    return list(order)
