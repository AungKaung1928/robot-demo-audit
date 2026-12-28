"""The rules behind the published numbers, each on a case small enough to work out by hand or to compute a second way."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import audit
import draws_check
import drop_test
import nonlinear_check
import sensitivity
from test_drop import _eps

ROOT = Path(__file__).resolve().parents[1]


def _noisy(n_eps=20, seed=0):
    eps, _ = _eps(n_eps=n_eps)
    rng = np.random.default_rng(seed)
    return {i: (a + rng.normal(scale=0.5, size=a.shape), s, t) for i, (a, s, t) in eps.items()}


def _held_out_error(train_eps, train_ids, eps, test_ids, power=1):
    """Ridge on standardized features, written a second time: the penalty as extra rows of a least-squares problem."""
    def table(e, ids):
        s = [e[i][1] for i in ids]
        x = np.vstack([np.hstack([v, np.diff(v, axis=0, prepend=v[:1]), np.ones((len(v), 1))]) for v in s])
        return x, np.vstack([e[i][0] for i in ids])
    X, Y = table(train_eps, train_ids)
    scale = np.append(X[:, :-1].std(0), 1.0)
    extra = np.sqrt(1e-3 * len(X)) * np.eye(X.shape[1])
    W = np.linalg.lstsq(np.vstack([X / scale, extra]), np.vstack([Y, np.zeros((X.shape[1], Y.shape[1]))]), rcond=None)[0]
    Xt, Yt = table(eps, test_ids)
    return float((np.abs(Xt / scale @ W - Yt) ** power).mean())


# audit.py

def test_run_files_were_made_with_the_limits_in_the_code():
    files = sorted((ROOT / "runs").glob("*_audit.json"))
    assert len(files) == 4
    for f in files:
        assert json.loads(f.read_text())["params"] == {
            "idle_thr": audit.IDLE_THR, "idle_min": audit.IDLE_MIN, "max_lag": audit.MAX_LAG,
            "outlier_z": audit.OUTLIER_Z, "grip_frac": audit.GRIP_FRAC}, f.name


def test_idle_needs_every_joint_of_action_and_state_within_the_limit():
    still, t = np.zeros((40, 6)), np.arange(40)[:, None]
    one_joint = t * 0.25 * (np.arange(6) == 2)                      # one joint moves 0.25 per frame, the others stand
    for a, s in ((one_joint, still), (still, one_joint)):
        assert audit.idle_mask(a, s, thr=0.25).sum() == 39          # exactly on the limit counts as idle
        assert audit.idle_mask(a, s, thr=0.24).sum() == 0


def test_lag_is_the_least_absolute_mismatch_over_all_joints():
    t = np.arange(220.0)[:, None]
    action = t * (np.arange(6) != 0)                                # joint 0 never moves
    state = (t - 3) * (np.arange(6) != 0)
    state[50:70, 1:] -= 60                                          # a glitch: squared error would pick another shift
    assert audit.command_lag(action, state) == 3


def test_outliers_are_judged_on_both_sides_and_without_the_flagged_rows():
    rows = [{"episode": i, "length": 400 + i % 5, "idle_fraction": 0.1, "action_jerk_p99": 1.7, "gripper_range": 28.0}
            for i in range(20)]
    rows[3]["length"] = 300                                         # too short for this dataset
    rows[4].update(length=2000, idle_fraction=0.9)                  # idle: already flagged
    rows[5]["length"] = 10                                          # stub: already flagged
    rows[6]["gripper_range"], rows[7]["gripper_range"] = 13.0, 15.0  # half the median is 14
    assert audit.outliers(rows) == {"length": [3], "action_jerk_p99": [], "gripper_never_closes": [6]}


def test_fps_is_not_moved_by_one_gap():
    t = np.arange(100) / 30.0
    t[50:] += 5.0
    assert audit.dataset_fps({0: (None, None, t)}) == 30.0


# drop_test.py

def test_features_are_the_state_its_last_change_and_one():
    assert drop_test.features(np.array([[1.0], [3.0], [6.0]])).tolist() == [[1, 0, 1], [3, 2, 1], [6, 3, 1]]


def test_l1_is_the_mean_absolute_error_per_joint():
    assert drop_test.l1(np.eye(2), np.array([[0.0, 0.0], [0.0, 0.0]]), np.array([[1.0, 0.0], [-3.0, 4.0]])).tolist() == [2, 2]


def test_flag_rule_at_its_limits_is_the_same_in_both_scripts():
    rows = [{"episode": i, "length": n, "idle_fraction": f} for i, (n, f) in enumerate([(29, 0), (30, 0), (90, 0.5), (90, 0.51)])]
    assert drop_test.flagged(rows) == {0, 3} and sensitivity.flagged(rows) == [0, 3]


def test_run_scores_each_arm_as_a_second_implementation_does():
    eps = _noisy()
    for i in (1, 2):
        eps[i] = (-eps[i][0], *eps[i][1:])
    r = drop_test.run(eps, {1, 2})
    assert r["test_episodes"] == [0, 7, 12, 17]                     # every 5th of the 18 good ones
    train = [i for i in range(20) if i not in r["test_episodes"]]
    good = [i for i in train if i not in (1, 2)]
    a, b = _held_out_error(eps, train, eps, r["test_episodes"]), _held_out_error(eps, good, eps, r["test_episodes"])
    assert (r["A_all"]["train_episodes"], r["B_dropped"]["train_episodes"]) == (16, 14)
    assert r["A_all"]["l1_mean"] == pytest.approx(a, abs=1e-4) and r["B_dropped"]["l1_mean"] == pytest.approx(b, abs=1e-4)
    assert r["delta_B_minus_A"] == pytest.approx(b - a, abs=2e-4) and b < a    # negative: dropping helps


def test_null_means_inside_two_of_the_larger_spread(monkeypatch):
    eps = _noisy()
    for i in (1, 2):
        eps[i] = (-eps[i][0], *eps[i][1:])
    gap = abs(drop_test.run(eps, {1, 2})["delta_B_minus_A"])
    for a, b, null in ((0.6, 0.1, True), (0.1, 0.6, True), (0.4, 0.1, False)):
        std = iter((a * gap, b * gap))
        monkeypatch.setattr(drop_test, "boot_l1", lambda *_: np.array([-1.0, 1.0]) * next(std))
        assert drop_test.run(eps, {1, 2})["null"] is null


def test_splits_use_each_clean_episode_once_and_report_two_std(monkeypatch):
    seen = []

    def run(eps, bad, seed, test):
        seen.append(test)
        return {"test_episodes": test, "delta_B_minus_A": 0.0, "null": True,
                "A_all": {"boot_l1_mean_std": [1.0, 0.1]}, "B_dropped": {"boot_l1_mean_std": [1.0, 0.3]}}
    monkeypatch.setattr(drop_test, "run", run)
    out = drop_test.held_out_splits(dict.fromkeys(range(12)), {0, 1}, k=5)
    assert seen == [[2, 7], [3, 8], [4, 9], [5, 10], [6, 11]]
    assert [r["spread_2std"] for r in out["rows"]] == [0.6] * 5


@pytest.mark.parametrize("damage", [drop_test.corrupt, drop_test.pad_idle])
def test_dose_damages_only_clean_training_episodes(damage):
    eps = _noisy()
    test = [0, 7, 12, 17]
    train = [i for i in range(20) if i not in (1, 2, *test)]
    rows = drop_test.dose(eps, {1, 2}, damage=damage)
    assert [r["frac"] for r in rows] == [0.0, 0.1, 0.2, 0.4]
    for r in rows:
        e = damage(eps, train, r["frac"], np.random.default_rng(0))
        assert r["l1_mean"] == pytest.approx(_held_out_error(e, train, eps, test), abs=1e-4)


def test_shift_sweep_applies_each_shift_and_scores_held_out_episodes():
    eps = _noisy()
    test, train = [0, 5, 10, 15], [i for i in range(20) if i % 5]
    out = drop_test.shift_sweep(eps, set())
    assert out["mse_clean"] == pytest.approx(_held_out_error(eps, train, eps, test, 2), abs=1e-4)
    assert [r["shift"] for r in out["rows"]] == [1, 2, 3, 5]
    for r in out["rows"]:
        e = drop_test.corrupt(eps, train, 0.2, np.random.default_rng(0), shift=r["shift"])
        assert r["l1_mean"] == pytest.approx(_held_out_error(e, train, eps, test), abs=1e-4)
        assert r["mse"] == pytest.approx(_held_out_error(e, train, eps, test, 2), rel=1e-4, abs=1e-4)


# draws_check.py

def test_both_arms_of_a_pair_get_the_same_redraw():
    eps = _noisy()
    eps[1] = tuple(x[:0] for x in eps[1])                           # a flagged episode without frames changes nothing
    d = draws_check.paired_drop(eps, {1}, pairs=10)
    assert (d["gap"], d["mean"], d["ci95"]) == (0.0, 0.0, [0.0, 0.0])


def test_paired_interval_is_95_percent_and_the_share_is_of_the_full_arm(monkeypatch):
    count = iter(range(1000))
    monkeypatch.setattr(draws_check, "stack", lambda *_: (None, None))
    monkeypatch.setattr(draws_check, "score", lambda eps, ids, X, Y: 200.0 if 1 in ids else 200.0 + next(count))
    d = draws_check.paired_drop(dict.fromkeys(range(20)), {1}, pairs=101)      # the 101 gaps are 0, 1, ..., 100
    assert (d["mean"], d["ci95"], d["mean_percent_of_l1"]) == (50.0, [2.5, 97.5], 25.0)


def test_delay_draws_count_and_range_over_different_choices():
    eps = _noisy()
    test, train = [0, 5, 10, 15], [i for i in range(20) if i % 5]
    base = _held_out_error(eps, train, eps, test)
    d = draws_check.delay_draws(eps, set(), draws=4)
    Xt, Yt = drop_test.stack(eps, test)
    assert d["band"] == pytest.approx(2 * drop_test.boot_l1(eps, train, Xt, Yt, np.random.default_rng(0)).std(), abs=1e-4)
    for r in d["rows"]:
        gaps = [_held_out_error(drop_test.corrupt(eps, train, 0.2, np.random.default_rng(s), shift=r["shift"]), train, eps, test) - base
                for s in range(4)]
        assert [r["gap_min"], r["gap_mean"], r["gap_max"]] == pytest.approx([min(gaps), np.mean(gaps), max(gaps)], abs=1e-4)
        assert r["above_band"] == sum(g > d["band"] for g in gaps) and r["gap_min"] < r["gap_max"]


# sensitivity.py

def test_every_grid_value_reaches_the_audit(monkeypatch):
    seen = []
    monkeypatch.setattr(audit, "idle_mask", lambda a, s, thr, n: seen.append((thr, n)) or np.zeros(len(a), bool))
    monkeypatch.setattr(audit, "command_lag", lambda a, s, max_lag: seen.append(max_lag) or 4)
    sensitivity.one({0: (np.zeros((50, 6)), np.zeros((50, 6)), None)}, 0.4, 30, 15)
    assert seen == [(0.4, 30), 15]


# nonlinear_check.py, end to end

def test_nonlinear_check_on_a_curved_policy(tmp_path, monkeypatch):
    rng = np.random.default_rng(0)
    frames, rows = [], []
    for ep in range(20):
        s = np.outer(2 * np.sin(np.arange(60) / 8 + rng.uniform(0, 6)), np.arange(1, 7) / 6)      # all joints move together
        a = s ** 2 * (5 if ep in (1, 2) else 1)                     # 1 and 2: wrong commands
        frames.append(pd.DataFrame({"action": list(a), "observation.state": list(s), "episode_index": ep,
                                    "frame_index": np.arange(60), "timestamp": np.arange(60) / 30.0}))
        rows.append({"episode": ep, "length": 10 if ep in (1, 2) else 60, "idle_fraction": 0.0})
    pd.concat(frames).to_parquet(tmp_path / "d.parquet")
    (tmp_path / "runs").mkdir()
    (tmp_path / "runs" / "x_audit.json").write_text(json.dumps({"per_episode": rows}))
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, "argv", ["nonlinear_check.py", "d.parquet", "--name", "x"])
    for name, value in (("BOOT", 3), ("PAIRS", 20)):
        monkeypatch.setattr(nonlinear_check, name, value)
    nonlinear_check.main()
    j = json.loads((tmp_path / "runs" / "x_nonlinear.json").read_text())
    assert j["test_episodes"] == [0, 7, 12, 17] and j["dropped"] == [1, 2]
    assert (j["A_all"]["train_episodes"], j["B_dropped"]["train_episodes"]) == (16, 14)
    assert j["delta_B_minus_A"] < 0 and j["paired_drop"]["ci95"][1] < 0        # dropping wrong commands helps
    eps = audit.load_episodes(tmp_path / "d.parquet")
    good = [i for i in range(20) if i not in (0, 1, 2, 7, 12, 17)]
    assert j["B_dropped"]["l1_mean"] < 0.8 * _held_out_error(eps, good, eps, [0, 7, 12, 17])    # better than the linear policy
