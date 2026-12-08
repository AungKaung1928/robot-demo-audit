"""Do the audit's conclusions depend on its thresholds? Re-runs the per-episode audit on a grid of
idle threshold x idle min-length x lag search range and records, per dataset, the flagged episode set
and the most common lag.

    python sensitivity.py NAME=PATH [NAME=PATH ...]

Writes runs/sensitivity.json.
"""
import itertools
import json
import sys

import numpy as np

import audit

GRID = {"idle_thr": (0.1, 0.2, 0.4), "idle_min": (10, 15, 30), "max_lag": (10, 15)}


def flagged(rows):
    return sorted(r["episode"] for r in rows if r["length"] < 30 or r["idle_fraction"] > 0.5)


def one(eps, idle_thr, idle_min, max_lag):
    rows = []
    for ep, (a, s, _) in sorted(eps.items()):
        idle = float(audit.idle_mask(a, s, idle_thr, idle_min).mean())
        rows.append({"episode": ep, "length": len(a), "idle_fraction": idle,
                     "lag_frames": None if idle > 0.5 else audit.command_lag(a, s, max_lag)})
    lags = [r["lag_frames"] for r in rows if r["lag_frames"] is not None]
    mode = max(set(lags), key=lags.count) if lags else None
    return {"flagged": flagged(rows), "lag_mode": mode, "lag_mode_count": lags.count(mode) if lags else 0}


def main():
    out = {"grid": GRID, "datasets": {}}
    for arg in sys.argv[1:]:
        name, path = arg.split("=", 1)
        eps = audit.load_episodes(path)
        cells = []
        for t, m, L in itertools.product(*GRID.values()):
            cells.append({"idle_thr": t, "idle_min": m, "max_lag": L, **one(eps, t, m, L)})
        out["datasets"][name] = cells
        print(name, sorted({tuple(c["flagged"]) for c in cells}), sorted({c["lag_mode"] for c in cells}))
    with open("runs/sensitivity.json", "w") as f:
        json.dump(out, f, indent=1, allow_nan=False)


if __name__ == "__main__":
    main()
