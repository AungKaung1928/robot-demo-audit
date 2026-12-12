import numpy as np

from drop_test import SHIFT, corrupt, features, fit, l1, run


def _eps(n_eps=20, n=120, seed=0):
    rng = np.random.default_rng(seed)
    W = rng.normal(size=(13, 6))
    out = {}
    for i in range(n_eps):
        s = np.cumsum(rng.normal(size=(n, 6)), axis=0)
        out[i] = (features(s) @ W, s, np.arange(n) / 30.0)
    return out, W


def test_fit_recovers_a_linear_policy():
    eps, W = _eps()
    X = np.vstack([features(e[1]) for e in eps.values()])
    Y = np.vstack([e[0] for e in eps.values()])
    assert l1(fit(X, Y, ridge=0.0), X, Y).max() < 1e-8


def test_corrupt_delays_exactly_the_chosen_fraction():
    eps, _ = _eps()
    ids = list(range(10))
    bad = corrupt(eps, ids, 0.4, np.random.default_rng(0))
    changed = [i for i in eps if not np.array_equal(bad[i][0], eps[i][0])]
    assert len(changed) == 4 and set(changed) <= set(ids)
    i = changed[0]
    assert np.array_equal(bad[i][0][SHIFT:], eps[i][0][:-SHIFT])
    assert np.array_equal(bad[i][0][:SHIFT], np.repeat(eps[i][0][:1], SHIFT, 0))


def test_no_flagged_episodes_means_identical_arms():
    eps, _ = _eps()
    r = run(eps, set())
    assert r["delta_B_minus_A"] == 0.0 and r["null"]


def test_pad_idle_appends_held_pose():
    from drop_test import PAD, pad_idle
    eps, _ = _eps()
    out = pad_idle(eps, list(range(10)), 0.2, np.random.default_rng(0))
    changed = [i for i in eps if len(out[i][0]) != len(eps[i][0])]
    assert len(changed) == 2
    a, s, _ = out[changed[0]]
    assert len(a) == 120 + PAD and np.array_equal(a[-PAD:], np.repeat(eps[changed[0]][0][-1:], PAD, 0))
    assert np.array_equal(s[:120], eps[changed[0]][1])


def test_lag_outliers_and_fixed_test_set():
    from drop_test import lag_outliers
    rows = [{"episode": i, "lag_frames": l} for i, l in enumerate([4, 4, 3, None, 4, 10])]
    assert lag_outliers(rows) == {2, 5}
    eps, _ = _eps()
    base = run(eps, {1})
    other = run(eps, {1, 2, 3}, test=base["test_episodes"])
    assert other["test_episodes"] == base["test_episodes"]
    assert other["A_all"]["l1_mean"] == base["A_all"]["l1_mean"]   # same test, same arm A


def test_lag_outliers_with_no_defined_lag():
    from drop_test import lag_outliers
    assert lag_outliers([{"episode": 0, "lag_frames": None}, {"episode": 1, "lag_frames": None}]) == set()


def test_held_out_splits_cover_every_clean_episode_once():
    from drop_test import held_out_splits
    eps, _ = _eps(n_eps=12)
    out = held_out_splits(eps, {0, 1}, k=5)
    assert out["k"] == 5 and len(out["rows"]) == 5
    assert sum(r["test_episodes"] for r in out["rows"]) == 10       # 12 episodes - 2 dropped
    assert out["null_count"] == sum(r["null"] for r in out["rows"])
