"""Wall time and peak memory of the audit (parquet read + every per-episode metric) against the number of episodes.

    OMP_NUM_THREADS=2 python scripts/bench_audit.py stacking.parquet --name svla_so100_stacking   ->  runs/audit_bench.json

Each size runs in its own process (peak RSS is per process), REPEATS times; the median wall time is kept.
Sizes up to the dataset's episode count are its first N episodes; larger ones repeat the dataset under new episode ids."""
import argparse
import json
import os
import platform
import resource
import statistics
import subprocess
import sys
import tempfile
import time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

COLS = ["action", "observation.state", "episode_index", "frame_index", "timestamp"]
REPEATS = 5


def one(path):
    import audit
    t1 = time.perf_counter()
    eps = audit.load_episodes(path)
    t2 = time.perf_counter()
    rows = audit.audit(eps)
    audit.outliers(rows)
    t3 = time.perf_counter()
    print(json.dumps({"episodes": len(rows), "frames": sum(r["length"] for r in rows),
                      "load_s": t2 - t1, "audit_s": t3 - t2,
                      "peak_rss_mb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024}))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("parquet")
    ap.add_argument("--name", required=True)
    ap.add_argument("--sizes", default="14,28,56,560")
    ap.add_argument("--one", action="store_true", help="internal: measure this parquet in this process")
    a = ap.parse_args()
    if a.one:
        return one(a.parquet)
    import numpy as np
    import pandas as pd
    d = pd.read_parquet(a.parquet, columns=COLS)
    ids = sorted(d["episode_index"].unique())
    rows = []
    with tempfile.TemporaryDirectory() as tmp:
        for n in map(int, a.sizes.split(",")):
            parts = []
            for rep in range(-(-n // len(ids))):
                p = d[d["episode_index"].isin(ids[:n - rep * len(ids)])].copy()
                p["episode_index"] += rep * (max(ids) + 1)
                parts.append(p)
            path = os.path.join(tmp, f"{n}.parquet")
            pd.concat(parts).to_parquet(path)
            runs = [json.loads(subprocess.run([sys.executable, __file__, path, "--name", a.name, "--one"],
                                              check=True, capture_output=True, text=True).stdout)
                    for _ in range(REPEATS)]
            med = {k: statistics.median(r[k] for r in runs) for k in ("load_s", "audit_s", "peak_rss_mb")}
            rows.append({"episodes": runs[0]["episodes"], "frames": runs[0]["frames"],
                         "source": "first N episodes" if n <= len(ids) else "dataset repeated under new episode ids",
                         "load_s": round(med["load_s"], 3), "audit_s": round(med["audit_s"], 3),
                         "audit_ms_per_episode": round(1000 * med["audit_s"] / runs[0]["episodes"], 2),
                         "peak_rss_mb": round(med["peak_rss_mb"], 1)})
            print(rows[-1])
    out = {"dataset": a.name, "command": f"OMP_NUM_THREADS=2 python scripts/bench_audit.py <parquet> --name {a.name} --sizes {a.sizes}",
           "hardware": "ThinkPad WSL2 CPU, 2 threads", "date": time.strftime("%Y-%m-%d"),
           "python": platform.python_version(), "numpy": np.__version__, "pandas": pd.__version__,
           "repeats": REPEATS, "stat": "median over repeats, one process per repeat",
           "note": "load_s = pandas import + parquet read + per-episode stacking; audit_s = idle, lag, sub-frame lag, action acceleration, gripper range, outlier screen; "
                   "peak RSS includes the Python, numpy and pandas imports",
           "rows": rows}
    with open("runs/audit_bench.json", "w") as f:
        json.dump(out, f, indent=1, allow_nan=False)


if __name__ == "__main__":
    main()
