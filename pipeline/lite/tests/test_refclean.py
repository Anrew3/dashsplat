"""MACGEN2 helpers (pipeline/genfill/refclean.py): movers out of the reference, viewpoint scoring, key-frame blend."""
import numpy as np

from pipeline.genfill.refclean import blend_between, clean_ref, pose_score, surface_points, vehicle_mask


def test_clean_ref_removes_the_vehicle_and_keeps_the_rest():
    ref = np.full((120, 200, 3), 90, np.uint8)
    ref[40:80, 60:120] = (250, 20, 20)                      # a red "lorry"
    sem = np.zeros((120, 200), np.uint8)
    sem[40:80, 60:120] = 14                                 # truck
    veh = vehicle_mask(sem, dilate=4)
    out, frac = clean_ref(ref, veh)
    assert frac > 0.1
    assert np.abs(out[60, 90].astype(int) - 90).max() < 25   # inpainted from the surroundings
    assert (out[5, 5] == ref[5, 5]).all()                    # far from it: untouched
    plate = np.full_like(ref, 60)
    out2, _ = clean_ref(ref, veh, plate)                     # a plate is colour-matched to the photo around the hole
    assert np.abs(out2[60, 90].astype(int) - 90).max() < 25


def test_blend_between_falls_back_to_the_render():
    R = np.full((10, 10, 3), 100, np.float32)
    D = np.full((10, 10, 3), 20, np.float32)
    m1 = np.zeros((10, 10), np.float32)
    m1[:, :5] = 1
    m2 = np.zeros((10, 10), np.float32)
    m2[:, 3:8] = 1
    out = blend_between(R, [(D, m1), (2 * D, m2)], [1.0, 0.5])
    assert out[0, 0, 0] == 120                              # only the first key frame sees it
    assert abs(out[0, 4, 0] - (120 * 1 + 140 * 0.5) / 1.5) < 1e-3
    assert out[0, 9, 0] == 100                              # neither: the raw render


def test_pose_score_prefers_the_matching_viewpoint():
    K = np.array([[200, 0, 100], [0, 200, 60], [0, 0, 1.0]])
    T = np.eye(4)                                            # camera looks along +z
    z = np.full((120, 200), 20.0)
    X = surface_points(T, K, z, np.ones((120, 200), bool), n=500)
    near = np.eye(4)
    near[:3, 3] = [0, 0, -10]                                # 10 m behind, same direction
    side = np.eye(4)
    side[:3, 3] = [10, 0, 0]                                 # 10 m to the side
    s_near = pose_score(X, T, near, K, (200, 120))
    s_side = pose_score(X, T, side, K, (200, 120))
    assert s_near > s_side
