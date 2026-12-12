"""With/without check for flagged episodes, smallest form: a ridge-regression policy state(t), state(t-1) -> action(t).

    python drop_test.py PATH/file-000.parquet --name svla_so100_stacking

Arm A trains on every non-test episode, arm B drops the flagged ones (runs/<name>_audit.json rule:
< 30 frames or > 50 % idle). Both are scored on the same clean held-out episodes (every 5th clean id),
mean |action error| per joint in dataset units. Linear and state-only: a floor, not an image policy.
Writes runs/<name>_drop.json.
"""
import argparse
import json

import numpy as np

from audit import load_episodes

RIDGE = 1e-3
BOOT = 50        # bootstrap resamples of the training episodes, for the spread


def flagged(rows):
    return {r["episode"] for r in rows if r["length"] < 30 or r["idle_fraction"] > 0.5}


def lag_outliers(rows):
    """Episodes whose lag differs from the dataset's most common lag."""
    lags = [r["lag_frames"] for r in rows if r["lag_frames"] is not None]
    if not lags:
        return set()
    mode = max(set(lags), key=lags.count)
    return {r["episode"] for r in rows if r["lag_frames"] is not None and r["lag_frames"] != mode}


def features(state):
    prev = np.vstack([state[:1], state[:-1]])
    return np.hstack([state, state - prev, np.ones((len(state), 1))])


def stack(eps, ids):
    ids = [i for i in ids if len(eps[i][0]) > 0]
    return (np.vstack([features(eps[i][1]) for i in ids]), np.vstack([eps[i][0] for i in ids]))


def fit(X, Y, ridge=RIDGE):
    s = X.std(0) + 1e-8
    s[-1] = 1.0
    Xs = X / s
    W = np.linalg.solve(Xs.T @ Xs + ridge * len(X) * np.eye(X.shape[1]), Xs.T @ Y)
    return W / s[:, None]


def l1(W, X, Y):
    return np.abs(X @ W - Y).mean(0)


def mse(W, X, Y):
    """Squared error, the loss the ridge fit minimizes (L1 is the reported metric)."""
    return round(float(((X @ W - Y) ** 2).mean()), 4)


def boot_l1(eps, ids, Xt, Yt, rng):
    """l1_mean over BOOT resamples (with replacement) of the training episodes."""
    out = []
    for _ in range(BOOT):
        X, Y = stack(eps, list(rng.choice(ids, len(ids))))
        out.append(float(l1(fit(X, Y), Xt, Yt).mean()))
    return np.array(out)


def run(eps, bad, seed=0, test=None):
    """Arm A trains on every non-test episode, arm B also drops `bad`. test defaults to every 5th episode not in bad;
    pass it to compare drop rules on the same held-out episodes."""
    clean = sorted(set(eps) - bad)
    test = clean[::5] if test is None else list(test)
    train_a = sorted(set(eps) - set(test))
    train_b = sorted(set(train_a) - bad)
    Xt, Yt = stack(eps, test)
    out = {"test_episodes": test, "dropped": sorted(bad)}
    for arm, ids in (("A_all", train_a), ("B_dropped", train_b)):
        X, Y = stack(eps, ids)
        e = l1(fit(X, Y), Xt, Yt)
        out[arm] = {"train_episodes": len(ids), "train_frames": len(X),
                    "l1_per_joint": [round(float(v), 4) for v in e], "l1_mean": round(float(e.mean()), 4)}
        b = boot_l1(eps, ids, Xt, Yt, np.random.default_rng(seed))
        out[arm]["boot_l1_mean_std"] = [round(float(b.mean()), 4), round(float(b.std()), 4)]
    d = out["B_dropped"]["l1_mean"] - out["A_all"]["l1_mean"]
    spread = max(out["A_all"]["boot_l1_mean_std"][1], out["B_dropped"]["boot_l1_mean_std"][1])
    out["delta_B_minus_A"] = round(d, 4)
    out["null"] = bool(abs(d) < 2 * spread)          # research/B_SPEC null rule: inside 2 std
    return out


SPLITS = 5


def held_out_splits(eps, bad, seed=0, k=SPLITS):
    """Repeat run() on the k disjoint held-out sets clean[i::k]: is the drop verdict a property of one split?"""
    clean = sorted(set(eps) - bad)
    rows = []
    for i in range(k):
        r = run(eps, bad, seed=seed, test=clean[i::k])
        rows.append({"split": i, "test_episodes": len(r["test_episodes"]), "delta_B_minus_A": r["delta_B_minus_A"],
                     "spread_2std": round(2 * max(r["A_all"]["boot_l1_mean_std"][1], r["B_dropped"]["boot_l1_mean_std"][1]), 4),
                     "null": r["null"]})
    return {"k": k, "null_count": sum(r["null"] for r in rows), "rows": rows}


DOSE = (0.1, 0.2, 0.4)
SHIFT = 5        # frames the corrupted demos' actions are delayed against their state (lagged operator)


def corrupt(eps, ids, frac, rng, shift=SHIFT):
    """Copy of eps where frac of ids have action[t] replaced by action[t - shift] (first action held)."""
    out = dict(eps)
    for i in rng.choice(ids, int(round(frac * len(ids))), replace=False):
        a, s, ts = eps[i]
        out[i] = (np.vstack([np.repeat(a[:1], shift, 0), a[:-shift]]) if len(a) > shift else a, s, ts)
    return out


PAD = 60         # frames (2 s at 30 fps) of held pose appended to an idle-padded demo


def pad_idle(eps, ids, frac, rng, pad=PAD):
    """Copy of eps where frac of ids end with pad frames holding the last action and state."""
    out = dict(eps)
    for i in rng.choice(ids, int(round(frac * len(ids))), replace=False):
        a, s, ts = eps[i]
        if len(a):
            out[i] = (np.vstack([a, np.repeat(a[-1:], pad, 0)]), np.vstack([s, np.repeat(s[-1:], pad, 0)]), ts)
    return out


def dose(eps, bad, seed=0, damage=corrupt):
    """Clean training set (flagged dropped), then lag-corrupt a growing fraction; same clean test episodes."""
    clean = sorted(set(eps) - bad)
    test = clean[::5]
    train = sorted(set(clean) - set(test))
    Xt, Yt = stack(eps, test)
    rows = []
    for f in (0.0, *DOSE):
        e = damage(eps, train, f, np.random.default_rng(seed))
        X, Y = stack(e, train)
        rows.append({"frac": f, "l1_mean": round(float(l1(fit(X, Y), Xt, Yt).mean()), 4)})
    return rows


SWEEP = (1, 2, 3, 5)   # action delay in frames, applied to SWEEP_FRAC of the clean training demos
SWEEP_FRAC = 0.2


def shift_sweep(eps, bad, seed=0):
    """Held-out L1 when SWEEP_FRAC of clean training demos are delayed by each shift in SWEEP."""
    clean = sorted(set(eps) - bad)
    test = clean[::5]
    train = sorted(set(clean) - set(test))
    Xt, Yt = stack(eps, test)
    X, Y = stack(eps, train)
    mse_clean = mse(fit(X, Y), Xt, Yt)
    rows = []
    for k in SWEEP:
        e = corrupt(eps, train, SWEEP_FRAC, np.random.default_rng(seed), shift=k)
        X, Y = stack(e, train)
        W = fit(X, Y)
        rows.append({"shift": k, "l1_mean": round(float(l1(W, Xt, Yt).mean()), 4), "mse": mse(W, Xt, Yt)})
    return {"frac": SWEEP_FRAC, "mse_clean": mse_clean, "rows": rows}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("parquet")
    ap.add_argument("--name", required=True)
    a = ap.parse_args()
    rows = json.load(open(f"runs/{a.name}_audit.json"))["per_episode"]
    out = {"dataset": a.name, "model": "ridge, state(t) + state(t)-state(t-1) -> action(t)", "ridge": RIDGE, "boot": BOOT,
           **run(eps := load_episodes(a.parquet), bad := flagged(rows)), "lag_shift": SHIFT,
           "dose_lag_corrupted": dose(eps, bad), "idle_pad": PAD,
           "dose_idle_padded": dose(eps, bad, damage=pad_idle)}
    out["shift_sweep"] = shift_sweep(eps, bad)
    out["held_out_splits"] = held_out_splits(eps, bad)
    out["drop_lag_outliers"] = run(eps, bad | lag_outliers(rows), test=out["test_episodes"])
    with open(f"runs/{a.name}_drop.json", "w") as f:
        json.dump(out, f, indent=1, allow_nan=False)
    print({k: out[k] for k in ("delta_B_minus_A", "null", "dose_lag_corrupted", "dose_idle_padded", "drop_lag_outliers", "shift_sweep", "held_out_splits")})


if __name__ == "__main__":
    main()
