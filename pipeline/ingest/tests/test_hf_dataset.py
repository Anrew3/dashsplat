import sys, pathlib
import numpy as np
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import hf_dataset as H


def test_dead_reckon_left_turn_circle():
    # quarter circle, radius 20 m, speed 10 m/s, left turn: heading_change (clockwise) goes 0 -> -90
    t = np.linspace(0, 20 * np.pi / 2 / 10, 2000)
    hc = -np.degrees(10 * t / 20)
    x, y, yaw = H.dead_reckon(t, np.full_like(t, 10.0), hc)
    assert abs(np.degrees(yaw[-1]) - 90) < 1e-6
    assert abs(x[-1] - 20) < 0.05 and abs(y[-1] - 20) < 0.05


def test_dead_reckon_unwraps():
    t = np.arange(5) * 1.0
    _, _, yaw = H.dead_reckon(t, np.ones(5), [0, 90, 179, -170, -80])
    assert np.all(np.diff(yaw) < 0) or np.all(np.diff(yaw) > 0)


def test_keyframes_distance_and_stopped():
    t = np.arange(0, 20, 1 / 36)
    v = np.where(t < 5, 10.0, 0.0)
    odo = np.concatenate([[0], np.cumsum(0.5 * (v[1:] + v[:-1]) * np.diff(t))])
    sel = H.select_keyframes(t, odo, v, 0, 20, step=1.0, stopped_hz=1.0)
    dist = [i for i, k in sel if k == 'distance']
    assert abs(len(dist) - 45) <= 2  # 4 frames = 1.11 m
    tk = [t[i] for i, k in sel if k == 'time']
    assert 13 <= len(tk) <= 16 and np.min(np.diff(tk)) >= 0.99


def test_nearest_frame():
    assert H.nearest_frame(np.array([0., 1, 2, 3]), 1.4) == 1
    assert H.nearest_frame(np.array([0., 1, 2, 3]), 99) == 3
    assert H.nearest_frame(np.array([0., 1, 2, 3]), -5) == 0


def test_check_monotonic():
    import pytest
    H.check_monotonic([0, 1, 2], 'x')
    for bad in ([0, 1, 1], [0, 2, 1], [0, np.nan, 2]):
        with pytest.raises(ValueError):
            H.check_monotonic(bad, 'x')


def test_finite_interpolates_isolated_nan_with_warning():
    import pytest
    t = np.arange(1000.0)
    v = t * 2
    v[500] = np.nan
    with pytest.warns(UserWarning):
        out = H._finite(t, v, 'speed')
    assert out[500] == 1000.0 and np.isfinite(out).all()


def test_finite_errors_above_one_percent():
    import pytest
    t = np.arange(100.0)
    v = t.copy()
    v[[3, 40]] = np.inf
    with pytest.raises(ValueError):
        H._finite(t, v, 'speed')


def test_camera_tables_sorted_by_seq_not_clip_id(tmp_path):
    import json
    import pytest
    pd = pytest.importorskip('pandas')
    pytest.importorskip('pyarrow')
    src = tmp_path / 'src'
    (src / 'data').mkdir(parents=True)
    (src / 'videos').mkdir()
    n = 400
    tel = pd.DataFrame(dict(frame_seq_no=np.arange(n), vehicle_speed_mps=np.full(n, 5.0), heading_change_deg=np.zeros(n)))
    for k in ('steering_wheel_angle_deg', 'linear_acceleration_mps2_x', 'linear_acceleration_mps2_y',
              'linear_acceleration_mps2_z', 'accelerator_pedal_position'):
        tel[k] = 0.0
    tel['gear'], tel['autopilot_state'] = 'drive', 'none'
    for k in ('brake_applied', 'blinker_on_left', 'blinker_on_right'):
        tel[k] = False
    tel.to_parquet(src / 'data/telemetry.parquet')
    # "clip-10" sorts before "clip-9" as a string but comes later in time
    rows = [dict(camera=c, clip_id=cl, frame_index=i, frame_seq_no=base + i)
            for c in H.CAMS for cl, base in (('clip-9', 0), ('clip-10', 100)) for i in range(5)]
    pd.DataFrame(rows).to_parquet(src / 'data/camera_frames.parquet')
    (src / 'videos/metadata.jsonl').write_text('')
    try:
        H.build_tables(str(src), str(tmp_path / 'out'))
    except ValueError as e:
        if 'monotonic' in str(e):
            raise
    except Exception:  # later steps need real video metadata; only the table order matters here
        pass
    r = json.load(open(tmp_path / 'out/data/drive/cams/front.json'))
    assert [x['seq'] for x in r] == sorted(x['seq'] for x in r) and r[5]['clip'] == 'clip-10'
