"""Per-episode quality audit of a LeRobot v3 dataset, from its parquet only (no video).

    python audit.py PATH/file-000.parquet --name svla_so100_pickplace

Writes runs/<name>_audit.json: per episode length, idle fraction, command-to-state lag; outlier episode ids.
"""
import argparse
import json
import sys

import numpy as np

IDLE_THR = 0.2   # max |per-frame change| of every action and state joint, in dataset units (degrees for SO-100)
IDLE_MIN = 15    # frames; 0.5 s at 30 fps
MAX_LAG = 10     # frames searched for the command-to-state lag
GRIPPER = 5
OUTLIER_Z = 3.5  # modified z-score cut, Iglewicz & Hoaglin (1993)
GRIP_FRAC = 0.5  # gripper "never closes": range below this fraction of the dataset's median range


def idle_mask(action, state, thr=IDLE_THR, min_len=IDLE_MIN):
    """True on frames inside a run of >= min_len frames where neither action nor state moves more than thr."""
    still = np.zeros(len(action), bool)
    if len(action) > 1:
        step = np.maximum(np.abs(np.diff(action, axis=0)).max(1), np.abs(np.diff(state, axis=0)).max(1))
        still[1:] = step <= thr
    mask = np.zeros_like(still)
    t = 0
    while t < len(still):
        if still[t]:
            e = t
            while e < len(still) and still[e]:
                e += 1
            if e - t >= min_len:
                mask[t:e] = True
            t = e
        else:
            t += 1
    return mask


def command_lag(action, state, max_lag=MAX_LAG):
    """Frames k minimising mean |state[t+k] - action[t]|; 1-frame resolution. None if the episode is too short or has NaN/inf."""
    n = len(action)
    if n <= 2 * max_lag or not (np.isfinite(action).all() and np.isfinite(state).all()):
        return None
    err = [np.abs(state[k:n - max_lag + k] - action[:n - max_lag]).mean() for k in range(max_lag + 1)]
    return int(np.argmin(err))


def action_jerk_p99(action):
    """Action acceleration: 99th percentile over frames of the largest |second difference| of any action joint
    (units/frame^2). The name and the output key say "jerk" for old run files; jerk would be the third difference."""
    if len(action) < 3 or not np.isfinite(action).all():
        return None
    return round(float(np.percentile(np.abs(np.diff(action, 2, axis=0)).max(1), 99)), 3)


def command_lag_subframe(action, state, max_lag=MAX_LAG):
    """command_lag refined by a parabola through the error at k-1, k, k+1; None at the search edge or too short."""
    n = len(action)
    if n <= 2 * max_lag or not (np.isfinite(action).all() and np.isfinite(state).all()):
        return None
    err = np.array([np.abs(state[k:n - max_lag + k] - action[:n - max_lag]).mean() for k in range(max_lag + 1)])
    k = int(np.argmin(err))
    if k == 0 or k == max_lag:
        return None
    a, b, c = err[k - 1], err[k], err[k + 1]
    den = a - 2 * b + c
    return round(float(k + 0.5 * (a - c) / den), 2) if den > 0 else float(k)


def robust_outliers(values, z=OUTLIER_Z):
    """Indices whose modified z-score 0.6745 * (x - median) / MAD exceeds z in absolute value; none when there are no values or MAD is 0."""
    v = np.asarray(values, float)
    if v.size == 0:
        return []
    med = np.median(v)
    mad = np.median(np.abs(v - med))
    if mad == 0:
        return []
    return np.flatnonzero(np.abs(0.6745 * (v - med) / mad) > z).tolist()


def outliers(rows, z=OUTLIER_Z, grip_frac=GRIP_FRAC):
    """Episode ids flagged per metric. Length and acceleration use only episodes that are not short (< 30 frames) or mostly
    idle (> 0.5), which the table already flags; otherwise those few rows would set the median they are judged by."""
    ok = [r for r in rows if r["length"] >= 30 and r["idle_fraction"] <= 0.5]
    out = {}
    for key in ("length", "action_jerk_p99"):
        sub = [r for r in ok if r[key] is not None]
        out[key] = sorted(sub[i]["episode"] for i in robust_outliers([r[key] for r in sub], z))
    grip = [r for r in rows if r["gripper_range"] is not None]
    med = np.median([r["gripper_range"] for r in grip]) if grip else 0.0
    out["gripper_never_closes"] = sorted(r["episode"] for r in grip if r["gripper_range"] < grip_frac * med)
    return out


def load_episodes(path):
    import pandas as pd
    d = pd.read_parquet(path, columns=["action", "observation.state", "episode_index", "frame_index", "timestamp"])
    d = d.sort_values(["episode_index", "frame_index"], kind="stable")
    out = {}
    for ep, g in d.groupby("episode_index"):
        out[int(ep)] = (np.stack(g["action"].to_numpy()), np.stack(g["observation.state"].to_numpy()),
                        g["timestamp"].to_numpy())
    return out


def dataset_fps(episodes):
    """Median frame rate over every episode's timestamp steps (a 1-frame episode has none)."""
    steps = [np.diff(ts) for _, _, ts in episodes.values()]
    steps = np.concatenate(steps) if steps else steps
    return round(float(1 / np.median(steps)), 2) if len(steps) else None


def audit(episodes):
    rows = []
    for ep, (a, s, ts) in sorted(episodes.items()):
        idle = float(idle_mask(a, s).mean())
        rows.append({"episode": ep, "length": len(a),
                     "idle_fraction": round(idle, 4),
                     # a mostly still episode has no motion to align: its argmin is noise (stacking ep 39 hit MAX_LAG)
                     "lag_frames": None if idle > 0.5 else command_lag(a, s),
                     "lag_subframe": None if idle > 0.5 else command_lag_subframe(a, s),
                     "gripper_range": round(float(np.ptp(s[:, GRIPPER])), 2) if np.isfinite(s[:, GRIPPER]).all() else None,
                     "action_jerk_p99": action_jerk_p99(a)})
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("parquet")
    ap.add_argument("--name", required=True)
    a = ap.parse_args()
    eps = load_episodes(a.parquet)
    if not eps:
        raise SystemExit(f"{a.parquet}: no frames, nothing to audit")
    width = min(s.shape[1] for _, s, _ in eps.values())
    if width != GRIPPER + 1:
        raise SystemExit(f"{a.parquet}: observation.state has {width} joints, the audit expects {GRIPPER + 1} "
                         f"(the gripper is read at index {GRIPPER})")
    travel = max(float(np.ptp(s[:, j])) for _, s, _ in eps.values() for j in range(width))
    if 0 < travel < 2 * np.pi:
        print(f"warning: no joint moves more than {travel:.2f} in any episode; if the data is in radians, "
              f"the idle limit ({IDLE_THR}, in degrees) calls every episode idle", file=sys.stderr)
    rows = audit(eps)
    lags = [r["lag_frames"] for r in rows if r["lag_frames"] is not None]
    summary = {"dataset": a.name, "episodes": len(rows),
               "fps": dataset_fps(eps),
               "params": {"idle_thr": IDLE_THR, "idle_min": IDLE_MIN, "max_lag": MAX_LAG,
                          "outlier_z": OUTLIER_Z, "grip_frac": GRIP_FRAC},
               "length_min_median_max": [int(min(r["length"] for r in rows)),
                                         float(np.median([r["length"] for r in rows])),
                                         int(max(r["length"] for r in rows))],
               "idle_fraction_median": float(np.median([r["idle_fraction"] for r in rows])),
               "lag_frames_median": float(np.median(lags)) if lags else None,
               "lag_undefined_episodes": len(rows) - len(lags),
               "outliers": outliers(rows),
               "per_episode": rows}
    with open(f"runs/{a.name}_audit.json", "w") as f:
        json.dump(summary, f, indent=1, allow_nan=False)
    print({k: v for k, v in summary.items() if k != "per_episode"})


if __name__ == "__main__":
    main()
