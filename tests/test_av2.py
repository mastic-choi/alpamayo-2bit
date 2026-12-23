import numpy as np
import pandas as pd
import scipy.spatial.transform as spt

from a2b.av2 import DT_NS, FUT, HIST, t0_window, to_ego


def _poses(xy, yaw, ts):
    q = spt.Rotation.from_euler("z", yaw).as_quat()  # x, y, z, w
    return pd.DataFrame({"timestamp_ns": ts, "qx": q[:, 0], "qy": q[:, 1], "qz": q[:, 2], "qw": q[:, 3],
                         "tx_m": xy[:, 0] + 5000, "ty_m": xy[:, 1] - 300, "tz_m": 50.0})


def test_straight_car_heading_city_y_goes_along_plus_x():
    ts = np.arange(0, 12_000_000_000, 10_000_000)
    s = 10 * ts / 1e9  # 10 m/s
    d = to_ego(_poses(np.stack([0 * s, s], 1), np.full(len(ts), np.pi / 2), ts), 4_000_000_000)
    f = d["ego_future_xyz"][0, 0].numpy()
    assert d["ego_history_xyz"].shape == (1, 1, HIST, 3) and f.shape == (FUT, 3)
    assert np.allclose(f[:, 1:], 0, atol=1e-3) and np.isclose(f[-1, 0], 64.0, atol=1e-3)
    assert np.allclose(d["ego_history_xyz"][0, 0, -1], 0) and np.allclose(d["ego_history_rot"][0, 0, -1], np.eye(3))
    assert d["ego_history_xyz"][0, 0, 0, 0] < 0  # history is behind


def test_left_turn_bends_to_plus_y():
    ts = np.arange(0, 12_000_000_000, 10_000_000)
    t = ts / 1e9
    yaw = 0.15 * t  # counter-clockwise = left
    xy = np.stack([np.cumsum(np.cos(yaw)) * 0.1, np.cumsum(np.sin(yaw)) * 0.1], 1)
    f = to_ego(_poses(xy, yaw, ts), 4_000_000_000)["ego_future_xyz"][0, 0].numpy()
    assert f[-1, 1] > 1 and f[-1, 0] > 0 and np.all(np.diff(f[:, 1]) > 0)


def test_window_has_history_and_future():
    ts = np.arange(1_000_000_000, 16_000_000_000, 10_000_000)
    lo, hi = t0_window(ts)
    assert lo - 15 * DT_NS >= ts[0] and hi + 64 * DT_NS <= ts[-1] and (lo - ts[0]) == 1_500_000_000
    poses = _poses(np.zeros((len(ts), 2)), np.zeros(len(ts)), ts)
    to_ego(poses, lo), to_ego(poses, hi)  # both ends are inside the pose range
    for bad in (lo - DT_NS, hi + DT_NS):
        try:
            to_ego(poses, bad)
        except AssertionError:
            continue
        raise AssertionError("window violation not caught")
