import numpy as np

from audit import command_lag, idle_mask, outliers, robust_outliers


def _episode(n=300, lag=0, idle=None, seed=0):
    rng = np.random.default_rng(seed)
    action = np.cumsum(rng.normal(0, 1.0, (n, 6)), axis=0)
    if idle:
        a, b = idle
        action[a:b] = action[a]
    state = np.vstack([np.repeat(action[:1], lag, 0), action[:n - lag]])
    return action, state


def test_known_lag_recovered_exactly():
    for lag in range(0, 6):
        assert command_lag(*_episode(lag=lag)) == lag


def test_known_idle_span_recovered_exactly():
    a, s = _episode(idle=(100, 160))
    m = idle_mask(a, s)
    # state follows action with lag 0: still from frame 101 to 159 (diffs of the held value)
    assert np.flatnonzero(m).tolist() == list(range(101, 160))


def test_short_pause_not_idle():
    a, s = _episode(idle=(100, 110))
    assert not idle_mask(a, s).any()


def test_too_short_episode_has_no_lag():
    a, s = _episode(n=15)
    assert command_lag(a, s) is None
    assert idle_mask(a[:1], s[:1]).tolist() == [False]


def test_idle_min_length_boundary():
    from audit import IDLE_MIN
    # holding action over [100, 100+k+1) gives k still frames
    assert idle_mask(*_episode(idle=(100, 100 + IDLE_MIN + 1))).sum() == IDLE_MIN
    assert idle_mask(*_episode(idle=(100, 100 + IDLE_MIN))).sum() == 0


def test_gripper_range_field():
    from audit import audit
    a, s = _episode()
    s[:, 5] = 7.0
    assert audit({0: (a, s, None)})[0]["gripper_range"] == 0.0


def test_mostly_idle_episode_has_no_lag():
    from audit import audit
    a, s = _episode(n=300, lag=3, idle=(50, 300))
    assert audit({0: (a, s, None)})[0]["lag_frames"] is None
    a, s = _episode(n=300, lag=3)
    assert audit({0: (a, s, None)})[0]["lag_frames"] == 3


def test_action_jerk_sees_a_spike():
    from audit import action_jerk_p99
    a = np.tile(np.linspace(0, 10, 200)[:, None], (1, 6))
    assert action_jerk_p99(a) < 1e-9
    a[100:103, 2] += 50.0          # 3-frame jump: second difference of 50 on 6 frames (> 1 % of 198)
    assert action_jerk_p99(a) == 50.0
    assert action_jerk_p99(a[:2]) is None


def test_fps_ignores_one_frame_first_episode():
    from audit import dataset_fps
    t = np.arange(100) / 30.0
    eps = {0: (None, None, t[:1]), 1: (None, None, t)}
    assert dataset_fps(eps) == 30.0


def test_sensitivity_cell_on_synthetic():
    from sensitivity import one
    eps = {0: (*_episode(lag=2), None), 1: (*_episode(n=20, lag=2), None)}
    c = one(eps, 0.2, 15, 10)
    assert c["flagged"] == [1] and c["lag_mode"] == 2


def test_subframe_lag_recovers_a_half_frame():
    from audit import command_lag_subframe
    t = np.arange(400, dtype=float)
    action = np.stack([np.sin(t / (9 + j)) * 20 for j in range(6)], 1)
    state = np.stack([np.sin((t - 2.5) / (9 + j)) * 20 for j in range(6)], 1)
    assert abs(command_lag_subframe(action, state) - 2.5) < 0.1
    assert command_lag_subframe(action, action) is None          # minimum at the search edge (k = 0)
    late = np.stack([np.sin((t - 12) / (9 + j)) * 20 for j in range(6)], 1)
    assert command_lag_subframe(action, late) is None            # true lag past max_lag: minimum at k = max_lag


def test_load_episodes_orders_frames(tmp_path):
    import pandas as pd

    from audit import load_episodes
    a, s = _episode(n=40, lag=2)
    df = pd.DataFrame({"action": list(a), "observation.state": list(s), "episode_index": 0,
                       "frame_index": np.arange(40), "timestamp": np.arange(40) / 30.0})
    p = tmp_path / "shuffled.parquet"
    df.sample(frac=1.0, random_state=0).to_parquet(p)
    la, ls, ts = load_episodes(p)[0]
    assert np.array_equal(la, a) and np.array_equal(ls, s) and np.all(np.diff(ts) > 0)


def test_nan_episode_reports_no_lag():
    from audit import command_lag, command_lag_subframe
    a, s = _episode(lag=3)
    s[50, 2] = np.nan
    assert command_lag(a, s) is None and command_lag_subframe(a, s) is None


def test_nan_episode_has_no_jerk_and_valid_json():
    import json

    from audit import action_jerk_p99, audit
    a, s = _episode()
    a[10, 0] = np.nan
    assert action_jerk_p99(a) is None
    json.dumps(audit({0: (a, s, None)}), allow_nan=False)      # strict JSON: no bare NaN
    a, s = _episode()
    s[10, 5] = np.nan
    row = audit({0: (a, s, None)})[0]
    assert row["gripper_range"] is None and row["lag_frames"] is None
    json.dumps(row, allow_nan=False)


def test_sensitivity_cell_with_no_defined_lag():
    from sensitivity import one
    a, s = _episode(n=15)                      # too short for any lag
    c = one({0: (a, s, None)}, 0.2, 15, 10)
    assert c["flagged"] == [0] and c["lag_mode"] is None and c["lag_mode_count"] == 0


def test_joint_order_from_dataset_metadata():
    import json
    from pathlib import Path

    from audit import GRIPPER
    meta = json.loads((Path(__file__).resolve().parents[1] / "runs" / "joint_names.json").read_text())
    for name, d in meta["datasets"].items():
        assert d["action"] == d["state"], name                 # lag compares action and state joint by joint
        assert "gripper" in d["state"][GRIPPER] and len(d["state"]) == 6, name


def _rows(lengths, jerks, grips):
    return [{"episode": i, "length": n, "idle_fraction": 0.1, "action_jerk_p99": j, "gripper_range": g}
            for i, (n, j, g) in enumerate(zip(lengths, jerks, grips))]


def test_planted_outliers_recovered():
    rng = np.random.default_rng(0)
    lengths = (400 + rng.normal(0, 20, 40)).round().tolist()
    jerks = (1.7 + rng.normal(0, 0.2, 40)).tolist()
    grips = (28 + rng.normal(0, 2, 40)).tolist()
    lengths[7], jerks[12], grips[3] = 900, 6.0, 2.0
    out = outliers(_rows(lengths, jerks, grips))
    assert out == {"length": [7], "action_jerk_p99": [12], "gripper_never_closes": [3]}


def test_degenerate_rows_excluded_and_zero_mad_flags_nothing():
    rows = _rows([400] * 10 + [5], [1.7] * 11, [28.0] * 11)
    rows[3]["idle_fraction"] = 0.9
    rows[3]["length"] = 2000
    # every kept length equal: MAD 0, no division, no flags; the short and the idle row are not judged here
    assert outliers(rows) == {"length": [], "action_jerk_p99": [], "gripper_never_closes": []}
    assert robust_outliers([1.0, 1.0, 1.0, 9.0]) == []


def test_no_episode_to_judge_gives_empty_flags_without_warnings():
    import warnings
    rows = [{"episode": i, "length": 5, "idle_fraction": 0.1, "action_jerk_p99": None, "gripper_range": None}
            for i in range(3)]
    with warnings.catch_warnings():
        warnings.simplefilter("error")   # numpy's empty-slice RuntimeWarning would fail here
        assert outliers(rows) == {"length": [], "action_jerk_p99": [], "gripper_never_closes": []}
        assert robust_outliers([]) == []
