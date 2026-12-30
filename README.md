# robot-demo-audit

[![ci](https://github.com/AungKaung1928/robot-demo-audit/actions/workflows/ci.yml/badge.svg)](https://github.com/AungKaung1928/robot-demo-audit/actions/workflows/ci.yml) [![license: MIT](https://img.shields.io/badge/license-MIT-blue)](LICENSE) [![Python 3.10](https://img.shields.io/badge/python-3.10-blue)](.github/workflows/ci.yml)

Finds bad demonstrations in public real-robot LeRobot datasets from the parquet alone (no video decode), then measures whether they hurt a policy.

Runs in the browser: [Kaggle notebook](https://www.kaggle.com/code/kaugmyat/how-good-are-your-robot-demonstrations) on the stacking dataset, CPU only.

Two results on three public SO-100/SO-101 datasets, plus a fourth held out (all Apache-2.0):
- The arm follows its commands 3.4-4.0 frames late, the same in every episode of a dataset. 5 of 56 stacking episodes are bad (stubs or near-static); the other two datasets have none.
- Dropping those 5 does not help: a linear policy's held-out error gets 0.3 % worse (paired bootstrap, 95 % interval of the gap +0.0003 to +0.0058), a random-feature policy's shows no clear change. Delaying a fifth of the demos by 5 frames makes it 10-16 % worse.
- Correction 2026-12-23: this said that dropping them "does not change" the error and that a lag of 2-5 frames does. The first used a test too coarse to see the small loss, the second a single random draw.
- Correction 2026-12-24: the 0.3 % loss belongs to the linear policy only. The paired test now also runs on the random-feature policy, and there the loss does not show up.
- Limit: offline action error of linear, random-feature and small-CNN policies; no ACT or VLA training and no success rate on hardware.

| dataset | episodes | lag (frames at 30 fps) | flagged episodes |
|---|---|---|---|
| lerobot/svla_so100_pickplace | 50 | 3 in 50/50 | 0 |
| lerobot/svla_so100_stacking | 56 | 4 in 47/56 | 5 (ids 20, 37, 38, 39, 55) |
| lerobot/svla_so101_pickplace | 50 | 4 in 50/50 | 0 |

![Held-out L1 vs share of damaged demos: lag rises, idle padding stays in the noise band](docs/dose.png)

## The audit (`audit.py`)

- Flagged = shorter than 30 frames or idle for more than half the episode.
- Lag = the shift that best aligns commanded and measured joints. Sub-frame lag (parabola through the error around its minimum, `lag_subframe`): median 3.36 / 3.57 / 3.97 frames (112 / 119 / 132 ms) for the three rows, every episode within 3.31-3.43 / 3.50-3.70 / 3.95-4.01. The 4 stacking episodes at 3 frames sit at exactly 3.50, on the rounding line: one lag, not two groups.
- Independent check: the gripper never moves (range 0.0) in exactly the 5 flagged stacking episodes; every other episode opens it by at least 18.09 (stacking) / 22.65 (pick-place) / 15.44 (SO-101 pick-place).
- Not a threshold artefact: idle cutoff 0.1 / 0.2 / 0.4, idle span 10 / 15 / 30 frames and lag search 10 / 15 frames (18 settings, `sensitivity.py`) give the same flagged episodes and the same usual lag for every dataset.
- No episode far above the rest: among episodes of at least 30 frames, the highest p99 action acceleration (second difference) is 2.658 (pick-place) / 3.456 (stacking) / 5.321 (SO-101 pick-place), under 2x the dataset median (1.675 / 2.130 / 4.113). Called "jerk" here until 2026-12-31; the run files keep the old key `action_jerk_p99`.
- Stricter outlier screen (`audit.outliers`, modified z-score > 3.5 on length and p99 action acceleration over the same episodes): flags only pick-place episode 31 (575 frames, median 380) and episode 39 (acceleration 2.658, median 1.675); 0 in stacking and SO-101 pick-place. Gripper range under half the median flags exactly the 5 stacking episodes above. On video (start / middle / end frame, `scripts/video_frames.py svla_so100_pickplace 31,39`) neither is a failed demo: both end with the cube off the table, 31 visibly in the bin, so neither flag here means a bad demo.
- Video check of the 5 flagged stacking episodes (start / middle / end top-camera frame, `scripts/video_frames.py`, [contact sheet](docs/svla_so100_stacking_flagged_frames.jpg)): in none of them is a stack built; the arm stays at rest in every sampled frame, episode 55 starts stacked and ends unstacked (a scene reset), and a hand enters episode 39. Reference episode 0 and all 5 randomly drawn unflagged episodes (seed 0: 3, 17, 26, 28, 53) end stacked. 3 frames per episode, 11 of 56 episodes, not a full review.
- Held-out dataset, not used to set any rule (SO-100 sorting, 52 episodes, same rules): flags episodes 8 and 23 (idle 99.7 % / 98.0 %, gripper never moves); on video both sit at rest with nothing sorted. Its 2 acceleration outliers (1, 45) finish the sort (`scripts/video_frames.py svla_so100_sorting 8,23,1,45`). Dropping 8 and 23: gap +0.0009, null on 5 of 5 held-out splits; delaying 10 / 20 / 40 % of demos still raises L1 from 0.7756 to 0.8195 / 0.8924 / 1.1526.

## Does dropping them help? (`drop_test.py`, linear check)

A ridge-regression policy (joint state and its last change -> action), trained with and without the 5 flagged stacking episodes, scored on the same clean held-out episodes:

| training set | episodes | held-out L1 (mean over 6 joints) | bootstrap std (50 resamples) |
|---|---|---|---|
| all | 45 | 0.9276 | 0.0051 |
| flagged dropped | 40 | 0.9303 | 0.0069 |

- No gain: the gap (+0.0027) is inside 2 bootstrap std of each arm. That rule is coarse, because both arms share most of their training data. A paired bootstrap (`draws_check.py`, 1000 redraws, both arms get the same clean episodes) gives +0.0025, 95 % interval +0.0003 to +0.0058: dropping them makes the error slightly worse, about 0.3 %. On held-out sorting: +0.0008, +0.0003 to +0.0015. Limits: it redraws training episodes only, on one held-out split, for the linear policy. Also dropping the 4 episodes whose lag is off the dataset's usual value (9 dropped in total, same held-out episodes): 0.9314, gap +0.0038, still inside 2 bootstrap std.
- Not one lucky split: the same comparison on all 5 disjoint held-out sets (every 5th clean episode, offsets 0-4) gives gaps +0.0027 / +0.0010 / +0.0009 / -0.0002 / +0.0019, each inside 2 bootstrap std (null in 5 of 5); the split above has the largest gap.
- The check does see a real defect: delaying the actions of 10 / 20 / 40 % of the clean training demos by 5 frames raises held-out L1 from 0.9303 to 0.9562 / 1.0382 / 1.2149.
- Idle time, the defect behind the flags, does not: ending 10 / 20 / 40 % of the clean training demos with 60 frames of held pose gives 0.9245 / 0.9274 / 0.9248.
- How small a lag shows: with 20 % of demos delayed, over 10 random choices of which demos (`draws_check.py`), the delay that leaves the noise band in every draw is 2 / 3 / 5 frames (SO-100 pick-place / stacking / SO-101 pick-place; sorting 2). One step earlier depends on the draw: stacking at 2 frames in 4 of 10, SO-101 at 3 frames in 6 of 10. 1 extra frame raises the error above the band on none of them, and on SO-101 1-2 frames even lower it in all 10 draws (by 0.015 / 0.011 on average). That gain is L1 only: squared error, the loss the fit minimizes, rises with every delay on all three (SO-101: 4.1799 clean, 4.2100 / 4.3367 at 1 / 2 frames), so it is no sign that delayed demos help.

- Also no gain with a nonlinear policy (`nonlinear_check.py`, ridge on 512 random Fourier features, ~1 min on 1 core): held-out L1 falls to 0.8351 on stacking (linear 0.9276), yet dropping the flagged episodes still brings no gain (gap +0.0000 on stacking, -0.0004 on held-out sorting, both inside 2 bootstrap std), and delaying 20 / 40 % of the demos still raises it to 0.9606 / 1.1324. The paired bootstrap (400 redraws) gives +0.0003 on stacking, 95 % interval -0.0021 to +0.0025: no clear change, where the linear policy got slightly worse. On sorting it gives -0.0004, -0.0009 to -0.0001: dropping makes the error about 0.06 % better, the opposite sign of the linear policy. Effects this small depend on the model.

- Image policy too (`cnn_check.py`, small CNN on the 48x64 top-camera frame + state, 3 seeds, ~125 s per training run on 1 core): held-out L1 0.7967 with all episodes, 0.8015 with the flagged ones dropped, gap +0.0048 inside 2 seed std; per seed +0.0143 / +0.0091 / -0.0091. Three seeds cannot show a small effect: the 95 % t interval of that gap is -0.0258 to +0.0353, about 4 % of the error either way. It does see lag: delaying 20 / 40 % of the demos raises its L1 from 0.8124 to 1.0487 / 1.3066 (seed 0).

Limit: offline action error only; one small CNN, not ACT or a VLA; a success rate on hardware is not tested.

Seed 0 for every bootstrap and corruption draw (`drop_test.py` defaults), so a rerun rewrites the same `runs/*.json`; CPU only, one core.

Audit cost (`scripts/bench_audit.py`, laptop CPU, 2 threads, median of 5 runs): the 56 stacking episodes (22956 frames) take 0.29 s to read and 0.02 s to score at 171 MB peak RSS; the same data repeated to 560 episodes takes 0.55 s and 0.19 s at 295 MB.

Every number above comes from `runs/*.json`; `tests/test_readme.py` checks the README against them.

## Run

Needs Python 3.10 (the CI version), git and curl; CPU only.

```
git clone <this repo> && cd robot-demo-audit
uv venv --python 3.10 .venv && uv pip install --python .venv/bin/python -r requirements.txt
# without uv: python3 -m venv .venv && .venv/bin/python -m pip install -r requirements.txt
curl -sL -o stacking.parquet https://huggingface.co/datasets/lerobot/svla_so100_stacking/resolve/main/data/chunk-000/file-000.parquet
.venv/bin/python audit.py stacking.parquet --name svla_so100_stacking   # rewrites runs/svla_so100_stacking_audit.json; git diff shows no change
.venv/bin/python drop_test.py stacking.parquet --name svla_so100_stacking   # with/without + lag-corruption rows, a few seconds
.venv/bin/python draws_check.py stacking.parquet --name svla_so100_stacking   # paired bootstrap + 10 delay draws, ~20 s
.venv/bin/python nonlinear_check.py stacking.parquet --name svla_so100_stacking   # nonlinear row, ~1 min
# other datasets, same three scripts: for n in svla_so100_pickplace svla_so101_pickplace svla_so100_sorting; do curl -sL -o $n.parquet https://huggingface.co/datasets/lerobot/$n/resolve/main/data/chunk-000/file-000.parquet; .venv/bin/python audit.py $n.parquet --name $n; .venv/bin/python drop_test.py $n.parquet --name $n; .venv/bin/python draws_check.py $n.parquet --name $n; done
# thresholds (needs those files): .venv/bin/python sensitivity.py svla_so100_pickplace=svla_so100_pickplace.parquet svla_so100_stacking=stacking.parquet svla_so101_pickplace=svla_so101_pickplace.parquet
# image row: uv pip install --python .venv/bin/python -r requirements-cnn.txt && .venv/bin/python cnn_check.py stacking.parquet --name svla_so100_stacking --frames frames.npz   # ~17 min, 1 core; the first run streams the 404 MB top-camera video to build frames.npz
.venv/bin/python -m pytest -q tests
# video frames: uv pip install --python .venv/bin/python -r requirements-video.txt && .venv/bin/python scripts/video_frames.py svla_so100_stacking   # HTTP range reads, no full video download
# audit cost: OMP_NUM_THREADS=2 .venv/bin/python scripts/bench_audit.py stacking.parquet --name svla_so100_stacking   # rewrites runs/audit_bench.json with this machine's timings, ~15 s; git checkout runs/audit_bench.json afterwards or the README test fails
# figure: uv pip install --python .venv/bin/python -r requirements-plot.txt && .venv/bin/python scripts/plot_dose.py
```

License: MIT
