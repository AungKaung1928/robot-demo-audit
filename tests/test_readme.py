"""README table <-> runs/*_audit.json."""
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def flagged(rows):
    return [r["episode"] for r in rows if r["length"] < 30 or r["idle_fraction"] > 0.5]


def test_table_matches_json():
    readme = (ROOT / "README.md").read_text()
    for name in ("svla_so100_pickplace", "svla_so100_stacking", "svla_so101_pickplace"):
        j = json.loads((ROOT / "runs" / f"{name}_audit.json").read_text())
        rows = j["per_episode"]
        lag = int(j["lag_frames_median"])
        n_lag = sum(r["lag_frames"] == lag for r in rows)
        f = flagged(rows)
        cell = f"{len(f)} (ids {', '.join(map(str, f))})" if f else "0"
        want = f"| lerobot/{name} | {j['episodes']} | {lag} in {n_lag}/{len(rows)} | {cell} |"
        assert want in readme, want
    assert re.search(r"at 30 fps", readme) and j["fps"] == 30.0


def test_gripper_cross_check_matches_json():
    readme = (ROOT / "README.md").read_text()
    for name, n in (("svla_so100_stacking", 5), ("svla_so100_pickplace", 0), ("svla_so101_pickplace", 0)):
        rows = json.loads((ROOT / "runs" / f"{name}_audit.json").read_text())["per_episode"]
        still = [r["episode"] for r in rows if r["gripper_range"] == 0.0]
        assert still == flagged(rows) and len(still) == n
        moving = min(r["gripper_range"] for r in rows if r["gripper_range"] > 0)
        assert f"{moving:.2f}" in readme


def test_jerk_sentence_matches_json():
    import statistics
    readme = (ROOT / "README.md").read_text()
    for name in ("svla_so100_pickplace", "svla_so100_stacking", "svla_so101_pickplace"):
        rows = json.loads((ROOT / "runs" / f"{name}_audit.json").read_text())["per_episode"]
        v = [r["action_jerk_p99"] for r in rows if r["length"] >= 30]
        med = statistics.median(v)
        assert max(v) < 2 * med
        assert f"{max(v):.3f}" in readme and f"{med:.3f}" in readme
