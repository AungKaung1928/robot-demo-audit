# robot-demo-audit

Finds bad demonstrations in public real-robot LeRobot datasets from the parquet alone (no video decode): idle spans and the command-to-state lag per episode.

First result, three public SO-100/SO-101 datasets (Apache-2.0):

| dataset | episodes | lag (frames at 30 fps) | flagged episodes |
|---|---|---|---|
| lerobot/svla_so100_pickplace | 50 | 3 in 50/50 | 0 |
| lerobot/svla_so100_stacking | 56 | 4 in 47/56 | 5 (ids 20, 37, 38, 39, 55) |
| lerobot/svla_so101_pickplace | 50 | 4 in 50/50 | 0 |

Flagged = shorter than 30 frames or idle for more than half the episode. Independent check: the gripper never moves (range 0.0) in exactly the 5 flagged stacking episodes; every other episode opens it by at least 18.09 (stacking) / 22.65 (pick-place) / 15.44 (SO-101 pick-place). Numbers come from `runs/*_audit.json`; `tests/test_readme.py` checks this table against them.

No jerky demos: among episodes of at least 30 frames, the highest p99 action jerk is 2.658 (pick-place) / 3.456 (stacking) / 5.321 (SO-101 pick-place), under 2x the dataset median (1.675 / 2.130 / 4.113).

Open question (not answered yet): does dropping flagged episodes change the success rate of a policy trained on the data?

## Run

```
git clone <this repo> && cd robot-demo-audit
uv venv .venv && uv pip install --python .venv/bin/python -r requirements.txt
curl -sL -o stacking.parquet https://huggingface.co/datasets/lerobot/svla_so100_stacking/resolve/main/data/chunk-000/file-000.parquet
.venv/bin/python audit.py stacking.parquet --name svla_so100_stacking   # rewrites runs/svla_so100_stacking_audit.json; git diff shows no change
.venv/bin/python -m pytest -q tests
```

License: MIT
