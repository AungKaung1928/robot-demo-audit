"""draws_check.py on small made-up datasets."""
import numpy as np

from draws_check import delay_draws, paired_drop, split
from drop_test import SWEEP
from test_drop import _eps


def _noisy(seed=0):
    eps, _ = _eps(n_eps=20)
    rng = np.random.default_rng(seed)
    return {i: (a + rng.normal(scale=0.5, size=a.shape), s, t) for i, (a, s, t) in eps.items()}


def test_split_is_the_one_drop_test_uses():
    from drop_test import run
    eps = _noisy()
    train, test = split(eps, {1, 2})
    assert test == run(eps, {1, 2})["test_episodes"]
    assert not set(train) & set(test) and not {1, 2} & (set(train) | set(test))


def test_dropping_wrong_episodes_helps_and_the_sign_says_so():
    eps = _noisy()
    for i in (1, 2, 3):                                  # commands with the wrong sign
        eps[i] = (-eps[i][0], *eps[i][1:])
    d = paired_drop(eps, {1, 2, 3}, pairs=40)
    assert d["gap"] < 0 and d["ci95"][1] < 0             # dropped minus all: negative = dropping helps


def test_no_flagged_episodes_gives_no_paired_result():
    assert paired_drop(_noisy(), set()) is None


def test_long_delay_is_seen_in_every_draw():
    d = delay_draws(_noisy(), set(), draws=3)
    assert [r["shift"] for r in d["rows"]] == list(SWEEP)
    assert d["rows"][-1]["above_band"] == 3 and d["rows"][-1]["gap_min"] > d["band"]
