"""How sure are the two drop_test.py answers? (1) A paired bootstrap for "dropping the flagged episodes": both arms get
the same redraw of the clean training episodes, so the spread is that of the difference, not of each arm. (2) The delay
sweep on 10 random choices of which demos are delayed, instead of one.

    python draws_check.py PATH/file-000.parquet --name svla_so100_stacking     # ~20 s, 1 core

Limits: it redraws training episodes only, on the one held-out split of drop_test.py, with the same linear policy.
Writes runs/<name>_draws.json.
"""
import argparse
import json

import numpy as np

from audit import load_episodes
from drop_test import SWEEP, SWEEP_FRAC, boot_l1, corrupt, fit, flagged, l1, stack

PAIRS = 1000
DRAWS = 10


def split(eps, bad):
    """The held-out split of drop_test.run: every 5th clean episode is test, the other clean ones train."""
    clean = sorted(set(eps) - bad)
    test = clean[::5]
    return sorted(set(clean) - set(test)), test


def score(eps, ids, Xt, Yt):
    return float(l1(fit(*stack(eps, ids)), Xt, Yt).mean())


def paired_drop(eps, bad, pairs=PAIRS, seed=0):
    """L1(flagged dropped) - L1(all): the plain gap and its 95 % interval over paired redraws. None without flagged episodes."""
    if not bad:
        return None
    train, test = split(eps, bad)
    Xt, Yt = stack(eps, test)
    rng = np.random.default_rng(seed)
    d = []
    for _ in range(pairs):
        clean = list(rng.choice(train, len(train)))
        d.append(score(eps, clean, Xt, Yt) - score(eps, clean + list(rng.choice(sorted(bad), len(bad))), Xt, Yt))
    base = score(eps, train + sorted(bad), Xt, Yt)
    lo, hi = np.percentile(d, [2.5, 97.5])
    return {"pairs": pairs, "gap": round(score(eps, train, Xt, Yt) - base, 4), "mean": round(float(np.mean(d)), 4),
            "ci95": [round(float(lo), 4), round(float(hi), 4)], "mean_percent_of_l1": round(100 * float(np.mean(d)) / base, 2)}


def delay_draws(eps, bad, draws=DRAWS):
    """Per delay: in how many draws the held-out L1 leaves the clean arm's band (2 bootstrap std)."""
    train, test = split(eps, bad)
    Xt, Yt = stack(eps, test)
    base = score(eps, train, Xt, Yt)
    band = 2 * float(boot_l1(eps, train, Xt, Yt, np.random.default_rng(0)).std())
    rows = []
    for k in SWEEP:
        g = [score(corrupt(eps, train, SWEEP_FRAC, np.random.default_rng(s), shift=k), train, Xt, Yt) - base for s in range(draws)]
        rows.append({"shift": k, "above_band": sum(x > band for x in g), "gap_mean": round(float(np.mean(g)), 4),
                     "gap_min": round(min(g), 4), "gap_max": round(max(g), 4)})
    return {"frac": SWEEP_FRAC, "draws": draws, "band": round(band, 4), "rows": rows}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("parquet")
    ap.add_argument("--name", required=True)
    a = ap.parse_args()
    eps = load_episodes(a.parquet)
    bad = flagged(json.load(open(f"runs/{a.name}_audit.json"))["per_episode"])
    out = {"dataset": a.name, "paired_drop": paired_drop(eps, bad), "delay_draws": delay_draws(eps, bad)}
    with open(f"runs/{a.name}_draws.json", "w") as f:
        json.dump(out, f, indent=1, allow_nan=False)
    print(json.dumps(out))


if __name__ == "__main__":
    main()
