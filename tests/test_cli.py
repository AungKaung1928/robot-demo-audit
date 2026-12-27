"""audit.py end to end on tiny synthetic parquet files (no dataset download)."""
import json
import sys

import numpy as np
import pandas as pd
import pytest

import audit


def _frame(ep, action, state):
    n = len(action)
    return pd.DataFrame({"action": list(action), "observation.state": list(state), "episode_index": ep,
                         "frame_index": np.arange(n), "timestamp": np.arange(n) / 30.0})


def _moving(n, lag, seed, joints=6):
    a = np.cumsum(np.random.default_rng(seed).normal(0, 1.0, (n, joints)), axis=0)
    return a, np.vstack([np.repeat(a[:1], lag, 0), a[:n - lag]])


def _run(tmp_path, monkeypatch, frames, name="synthetic"):
    (tmp_path / "runs").mkdir(exist_ok=True)
    pd.concat(frames).to_parquet(tmp_path / "d.parquet")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, "argv", ["audit.py", "d.parquet", "--name", name])
    audit.main()
    text = (tmp_path / "runs" / f"{name}_audit.json").read_text()
    assert "NaN" not in text and "Infinity" not in text        # strict JSON, readable outside Python
    return json.loads(text)


def test_planted_defects_end_to_end(tmp_path, monkeypatch):
    frames = [_frame(i, *_moving(200, 3, i)) for i in range(6)]          # 0-5: good demos, command lag 3
    frames.append(_frame(6, *_moving(12, 3, 6)))                         # 6: stub
    a, s = _moving(200, 3, 7)
    a[40:], s[40:] = a[40], s[40]
    frames.append(_frame(7, a, s))                                       # 7: holds from frame 40 (159 still steps of 200)
    frames.append(_frame(8, np.zeros((200, 6)), np.zeros((200, 6))))     # 8: constant action and state
    frames.append(_frame(9, *_moving(1, 0, 9)))                          # 9: one frame
    a, s = _moving(200, 3, 10)
    a[50, 1] = np.nan
    frames.append(_frame(10, a, s))                                      # 10: one NaN command
    j = _run(tmp_path, monkeypatch, frames)
    rows = {r["episode"]: r for r in j["per_episode"]}
    assert j["episodes"] == 11 and j["fps"] == 30.0
    assert sorted(e for e, r in rows.items() if r["length"] < 30 or r["idle_fraction"] > 0.5) == [6, 7, 8, 9]
    assert [rows[e]["lag_frames"] for e in range(6)] == [3] * 6 and j["lag_frames_median"] == 3.0
    assert all(rows[e]["lag_frames"] is None and rows[e]["lag_subframe"] is None for e in (6, 7, 8, 9, 10))
    assert j["lag_undefined_episodes"] == 5
    assert rows[7]["idle_fraction"] == 0.795 and rows[8]["idle_fraction"] == 0.995
    assert rows[8]["gripper_range"] == 0.0 and rows[8]["action_jerk_p99"] == 0.0
    assert rows[9] == {"episode": 9, "length": 1, "idle_fraction": 0.0, "lag_frames": None, "lag_subframe": None,
                       "gripper_range": 0.0, "action_jerk_p99": None}
    assert rows[10]["action_jerk_p99"] is None and rows[10]["idle_fraction"] == 0.0     # NaN: undefined, not flagged
    grip = j["outliers"]["gripper_never_closes"]
    assert {8, 9} <= set(grip) and not set(grip) & set(range(6)) and 10 not in grip
    assert j["length_min_median_max"] == [1, 200.0, 200]


def test_only_one_frame_episodes_have_no_fps_and_no_lag(tmp_path, monkeypatch):
    j = _run(tmp_path, monkeypatch, [_frame(i, *_moving(1, 0, i)) for i in range(3)])
    assert j["fps"] is None and j["lag_frames_median"] is None and j["lag_undefined_episodes"] == 3
    assert j["outliers"] == {"length": [], "action_jerk_p99": [], "gripper_never_closes": []}


def test_all_constant_dataset_flags_idle_not_gripper(tmp_path, monkeypatch):
    z = np.zeros((100, 6))
    j = _run(tmp_path, monkeypatch, [_frame(i, z, z) for i in range(3)])
    assert [r["idle_fraction"] for r in j["per_episode"]] == [0.99] * 3
    assert j["outliers"]["gripper_never_closes"] == []                   # median range 0: no reference to be under


def test_empty_parquet_exits_with_a_message(tmp_path, monkeypatch):
    with pytest.raises(SystemExit, match="no frames"):
        _run(tmp_path, monkeypatch, [_frame(0, *_moving(50, 0, 0)).iloc[:0]])
    assert not (tmp_path / "runs" / "synthetic_audit.json").exists()
    assert audit.dataset_fps({}) is None


def test_fewer_joints_than_the_gripper_index_exits_with_a_message(tmp_path, monkeypatch):
    with pytest.raises(SystemExit, match="5 joints"):
        _run(tmp_path, monkeypatch, [_frame(0, *_moving(50, 0, 0, joints=5))])


def test_two_arm_dataset_exits_instead_of_reading_a_wrist_joint_as_the_gripper(tmp_path, monkeypatch):
    with pytest.raises(SystemExit, match="14 joints"):
        _run(tmp_path, monkeypatch, [_frame(0, *_moving(50, 0, 0, joints=14))])
    assert not (tmp_path / "runs" / "synthetic_audit.json").exists()


def test_radians_are_warned_about(tmp_path, monkeypatch, capsys):
    action, state = _moving(50, 0, 0)
    scale = 1.0 / np.ptp(state, axis=0).max()
    _run(tmp_path, monkeypatch, [_frame(0, action * scale, state * scale)])
    assert "radians" in capsys.readouterr().err
    _run(tmp_path, monkeypatch, [_frame(0, action * scale * 90, state * scale * 90)])
    assert capsys.readouterr().err == ""


def test_missing_column_is_named(tmp_path, monkeypatch):
    with pytest.raises(Exception, match="timestamp"):
        _run(tmp_path, monkeypatch, [_frame(0, *_moving(50, 0, 0)).drop(columns=["timestamp"])])
