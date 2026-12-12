"""Does the drop-test null survive a nonlinear policy? Random Fourier features (RBF kernel approximation) on the same
state features, plus the linear ones, ridge fit; same held-out split, bootstrap spread and lag dose as drop_test.py.

usage: python nonlinear_check.py <parquet> --name <dataset>   ->  runs/<dataset>_nonlinear.json   (~35 s, 1 core)"""
import argparse
import json

import numpy as np

from audit import load_episodes
from drop_test import RIDGE, corrupt, features, flagged

D = 512          # random features
GAMMA = 0.5      # RBF kernel width on standardized features
BOOT = 20
DOSE = (0.0, 0.2, 0.4)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("parquet")
    ap.add_argument("--name", required=True)
    a = ap.parse_args()
    eps = load_episodes(a.parquet)
    bad = flagged(json.load(open(f"runs/{a.name}_audit.json"))["per_episode"])
    clean = sorted(set(eps) - bad)
    test = clean[::5]
    train_a = sorted(set(eps) - set(test))
    train_b = sorted(set(train_a) - bad)
    F = np.vstack([features(eps[i][1]) for i in train_a])[:, :-1]
    mu, sd = F.mean(0), F.std(0) + 1e-8
    rng = np.random.default_rng(0)
    om, b0 = rng.normal(scale=np.sqrt(2 * GAMMA), size=(F.shape[1], D)), rng.uniform(0, 2 * np.pi, D)

    def phi(state):
        z = (features(state)[:, :-1] - mu) / sd
        return np.hstack([z, np.cos(z @ om + b0) * np.sqrt(2 / D), np.ones((len(z), 1))])

    def stack(e, ids):
        ids = [i for i in ids if len(e[i][0])]
        return np.vstack([phi(e[i][1]) for i in ids]), np.vstack([e[i][0] for i in ids])

    Xt, Yt = stack(eps, test)

    def test_l1(e, ids):
        X, Y = stack(e, ids)
        W = np.linalg.solve(X.T @ X + RIDGE * len(X) * np.eye(X.shape[1]), X.T @ Y)
        return float(np.abs(Xt @ W - Yt).mean())

    out = {"dataset": a.name, "model": f"ridge on {D} random Fourier features (gamma {GAMMA}) + linear state features",
           "boot": BOOT, "test_episodes": test, "dropped": sorted(bad)}
    for arm, ids in (("A_all", train_a), ("B_dropped", train_b)):
        r = np.random.default_rng(0)
        b = [test_l1(eps, list(r.choice(ids, len(ids)))) for _ in range(BOOT)]
        out[arm] = {"train_episodes": len(ids), "l1_mean": round(test_l1(eps, ids), 4), "boot_std": round(float(np.std(b)), 4)}
    out["delta_B_minus_A"] = round(out["B_dropped"]["l1_mean"] - out["A_all"]["l1_mean"], 4)
    out["null"] = bool(abs(out["delta_B_minus_A"]) < 2 * max(out["A_all"]["boot_std"], out["B_dropped"]["boot_std"]))
    tr = sorted(set(clean) - set(test))
    out["dose_lag_corrupted"] = [{"frac": f, "l1_mean": round(test_l1(corrupt(eps, tr, f, np.random.default_rng(0)), tr), 4)}
                                 for f in DOSE]
    with open(f"runs/{a.name}_nonlinear.json", "w") as f:
        json.dump(out, f, indent=1, allow_nan=False)
    print({k: out[k] for k in ("A_all", "B_dropped", "delta_B_minus_A", "null", "dose_lag_corrupted")})


if __name__ == "__main__":
    main()
