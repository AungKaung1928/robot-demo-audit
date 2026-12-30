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
        assert "the gripper never moves (range 0.0)" in readme
        assert still == flagged(rows) and len(still) == n
        moving = min(r["gripper_range"] for r in rows if r["gripper_range"] > 0)
        assert f"{moving:.2f}" in readme


def test_acceleration_sentence_matches_json():
    import statistics
    # the "No episode far above the rest" line itself: the outlier line below repeats 2.658 / 1.675, so a whole-README search misses edits here
    line = next(l for l in (ROOT / "README.md").read_text().splitlines() if l.startswith("- No episode far above the rest:"))
    maxes, meds = [], []
    for name in ("svla_so100_pickplace", "svla_so100_stacking", "svla_so101_pickplace"):
        rows = json.loads((ROOT / "runs" / f"{name}_audit.json").read_text())["per_episode"]
        v = [r["action_jerk_p99"] for r in rows if r["length"] >= 30]
        med = statistics.median(v)
        assert max(v) < 2 * med
        maxes.append(f"{max(v):.3f}")
        meds.append(f"{med:.3f}")
    assert f"highest p99 action acceleration (second difference) is {maxes[0]} (pick-place) / {maxes[1]} (stacking) / {maxes[2]} (SO-101 pick-place)" in line
    assert f"dataset median ({' / '.join(meds)})" in line


def test_drop_section_matches_json():
    readme = (ROOT / "README.md").read_text()
    j = json.loads((ROOT / "runs" / "svla_so100_stacking_drop.json").read_text())
    for arm, label in (("A_all", "all"), ("B_dropped", "flagged dropped")):
        a = j[arm]
        assert f"| {label} | {a['train_episodes']} | {a['l1_mean']:.4f} | {a['boot_l1_mean_std'][1]:.4f} |" in readme
    assert j["null"] and f"({j['delta_B_minus_A']:+.4f})" in readme
    d = j["dose_lag_corrupted"]
    assert " / ".join(f"{r['l1_mean']:.4f}" for r in d[1:]) in readme and f"from {d[0]['l1_mean']:.4f}" in readme
    assert all(a["l1_mean"] < b["l1_mean"] for a, b in zip(d, d[1:]))


def test_idle_pad_sentence_matches_json():
    readme = (ROOT / "README.md").read_text()
    j = json.loads((ROOT / "runs" / "svla_so100_stacking_drop.json").read_text())
    d = j["dose_idle_padded"]
    assert f"{j['idle_pad']} frames of held pose gives " + " / ".join(f"{r['l1_mean']:.4f}" for r in d[1:]) in readme
    spread = 2 * max(j["A_all"]["boot_l1_mean_std"][1], j["B_dropped"]["boot_l1_mean_std"][1])
    assert all(r["l1_mean"] - d[0]["l1_mean"] < spread for r in d)   # the "do not hurt" claim


def test_lag_outlier_sentence_matches_json():
    readme = (ROOT / "README.md").read_text()
    j = json.loads((ROOT / "runs" / "svla_so100_stacking_drop.json").read_text())
    o = j["drop_lag_outliers"]
    assert o["test_episodes"] == j["test_episodes"] and o["null"]
    want = f"({len(o['dropped'])} dropped in total, same held-out episodes): {o['B_dropped']['l1_mean']:.4f}, gap {o['delta_B_minus_A']:+.4f}"
    assert want in readme, want


def test_sensitivity_sentence_matches_json():
    readme = (ROOT / "README.md").read_text()
    j = json.loads((ROOT / "runs" / "sensitivity.json").read_text())
    g = j["grid"]
    n = len(g["idle_thr"]) * len(g["idle_min"]) * len(g["max_lag"])
    assert f"({n} settings, `sensitivity.py`)" in readme
    assert " / ".join(map(str, g["idle_thr"])) in readme and " / ".join(map(str, g["idle_min"])) in readme
    for name, cells in j["datasets"].items():
        assert len(cells) == n
        audit_ = json.loads((ROOT / "runs" / f"{name}_audit.json").read_text())
        base = [r["episode"] for r in audit_["per_episode"] if r["length"] < 30 or r["idle_fraction"] > 0.5]
        assert all(c["flagged"] == base for c in cells), name
        assert len({c["lag_mode"] for c in cells}) == 1 and cells[0]["lag_mode"] == int(audit_["lag_frames_median"])


def test_subframe_sentence_matches_json():
    import statistics
    readme = (ROOT / "README.md").read_text()
    med, rng, ms = [], [], []
    for name in ("svla_so100_pickplace", "svla_so100_stacking", "svla_so101_pickplace"):
        j = json.loads((ROOT / "runs" / f"{name}_audit.json").read_text())
        v = [r["lag_subframe"] for r in j["per_episode"] if r["lag_subframe"] is not None]
        m = statistics.median(v)
        med.append(f"{m:.2f}")
        rng.append(f"{min(v):.2f}-{max(v):.2f}")
        ms.append(f"{1000 * m / j['fps']:.0f}")
        if name == "svla_so100_stacking":
            at3 = [r["lag_subframe"] for r in j["per_episode"] if r["lag_frames"] == 3]
            assert len(at3) == 4 and all(x == at3[0] for x in at3)
            assert f"The {len(at3)} stacking episodes at 3 frames sit at exactly {at3[0]:.2f}" in readme
    want = (f"median {' / '.join(med)} frames ({' / '.join(ms)} ms) for the three rows, "
            f"every episode within {' / '.join(rng)}")
    assert want in readme, want


def test_shift_sweep_sentence_matches_json():
    readme = (ROOT / "README.md").read_text()
    for name in ("svla_so100_pickplace", "svla_so100_stacking", "svla_so101_pickplace"):
        j = json.loads((ROOT / "runs" / f"{name}_drop.json").read_text())
        band = 2 * max(j["A_all"]["boot_l1_mean_std"][1], j["B_dropped"]["boot_l1_mean_std"][1])
        clean = j["dose_lag_corrupted"][0]["l1_mean"]
        rows = j["shift_sweep"]["rows"]
        assert j["shift_sweep"]["frac"] == 0.2
        assert rows[0]["shift"] == 1 and rows[0]["l1_mean"] - clean < band       # 1 frame never raises the error
        five = next(r for r in rows if r["shift"] == 5)["l1_mean"]
        assert five == next(r for r in j["dose_lag_corrupted"] if r["frac"] == 0.2)["l1_mean"]   # same experiment, two paths
        if name == "svla_so101_pickplace":
            gains = [clean - r["l1_mean"] for r in rows if r["shift"] in (1, 2)]
            assert all(g > band for g in gains)
            m = [j["shift_sweep"]["mse_clean"]] + [r["mse"] for r in rows if r["shift"] in (1, 2)]
            assert "SO-101: {:.4f} clean, {:.4f} / {:.4f} at 1 / 2 frames".format(*m) in readme
        mses = [j["shift_sweep"]["mse_clean"]] + [r["mse"] for r in rows]
        assert all(a < b for a, b in zip(mses, mses[1:]))   # "rises with every delay on all three"


def test_headline_matches_json():
    import statistics
    readme = (ROOT / "README.md").read_text()
    names = ("svla_so100_pickplace", "svla_so100_stacking", "svla_so101_pickplace")
    med = []
    for n in names:
        rows = json.loads((ROOT / "runs" / f"{n}_audit.json").read_text())["per_episode"]
        med.append(statistics.median(r["lag_subframe"] for r in rows if r["lag_subframe"] is not None))
    assert f"commands {min(med):.1f}-{max(med):.1f} frames late" in readme
    st = json.loads((ROOT / "runs" / "svla_so100_stacking_audit.json").read_text())
    assert f"{len(flagged(st['per_episode']))} of {st['episodes']} stacking episodes are bad" in readme
    worse = []
    for n in names + ("svla_so100_sorting",):
        clean = json.loads((ROOT / "runs" / f"{n}_drop.json").read_text())["dose_lag_corrupted"][0]["l1_mean"]
        d = _draws(n)["delay_draws"]
        assert d["frac"] == 0.2      # "a fifth of the demos"
        five = next(r for r in d["rows"] if r["shift"] == 5)
        assert five["above_band"] == d["draws"]
        worse.append(100 * five["gap_mean"] / clean)
    assert f"Delaying a fifth of the demos by 5 frames makes it {min(worse):.0f}-{max(worse):.0f} % worse" in readme


def _draws(name):
    return json.loads((ROOT / "runs" / f"{name}_draws.json").read_text())


def test_paired_bootstrap_sentences_match_json():
    readme = (ROOT / "README.md").read_text()
    st, so = _draws("svla_so100_stacking")["paired_drop"], _draws("svla_so100_sorting")["paired_drop"]
    assert (f"{st['pairs']} redraws, both arms get the same clean episodes) gives {st['mean']:+.4f}, "
            f"95 % interval {st['ci95'][0]:+.4f} to {st['ci95'][1]:+.4f}") in readme
    assert f"On held-out sorting: {so['mean']:+.4f}, {so['ci95'][0]:+.4f} to {so['ci95'][1]:+.4f}" in readme
    assert (f"gets {st['mean_percent_of_l1']:.1f} % worse (paired bootstrap, 95 % interval of the gap "
            f"{st['ci95'][0]:+.4f} to {st['ci95'][1]:+.4f})") in readme
    assert st["ci95"][0] > 0 and so["ci95"][0] > 0      # "worse": both intervals leave out zero
    drop = json.loads((ROOT / "runs" / "svla_so100_stacking_drop.json").read_text())
    assert abs(st["gap"] - drop["delta_B_minus_A"]) < 1.5e-4      # same split and arms; the older field subtracts rounded L1s


def test_delay_draws_sentence_matches_json():
    readme = (ROOT / "README.md").read_text()
    always = {}
    for n in ("svla_so100_pickplace", "svla_so100_stacking", "svla_so101_pickplace", "svla_so100_sorting"):
        d = _draws(n)["delay_draws"]
        assert d["draws"] == 10 and d["rows"][0]["shift"] == 1 and d["rows"][0]["above_band"] == 0
        always[n] = next(r["shift"] for r in d["rows"] if r["above_band"] == d["draws"])
    a = list(always.values())
    assert f"in every draw is {a[0]} / {a[1]} / {a[2]} frames" in readme and f"sorting {a[3]})" in readme
    part = lambda n, k: next(r["above_band"] for r in _draws(n)["delay_draws"]["rows"] if r["shift"] == k)
    assert f"stacking at 2 frames in {part('svla_so100_stacking', 2)} of 10, SO-101 at 3 frames in {part('svla_so101_pickplace', 3)} of 10" in readme
    low = _draws("svla_so101_pickplace")["delay_draws"]["rows"][:2]
    assert [r["shift"] for r in low] == [1, 2] and all(r["gap_max"] < 0 for r in low)
    assert ("1 extra frame raises the error above the band on none of them, and on SO-101 1-2 frames even lower it "
            "in all {} draws (by {:.3f} / {:.3f} on average)".format(10, *(-r["gap_mean"] for r in low))) in readme


def test_outlier_sentence_matches_json():
    import statistics
    readme = (ROOT / "README.md").read_text()
    j = {n: json.loads((ROOT / "runs" / f"{n}_audit.json").read_text())
         for n in ("svla_so100_pickplace", "svla_so100_stacking", "svla_so101_pickplace")}
    pp = j["svla_so100_pickplace"]
    rows = {r["episode"]: r for r in pp["per_episode"]}
    assert pp["outliers"]["length"] == [31] and pp["outliers"]["action_jerk_p99"] == [39]
    assert f"episode 31 ({rows[31]['length']} frames, median {pp['length_min_median_max'][1]:.0f})" in readme
    med = statistics.median(r["action_jerk_p99"] for r in pp["per_episode"] if r["length"] >= 30)
    assert f"episode 39 (acceleration {rows[39]['action_jerk_p99']:.3f}, median {med:.3f})" in readme
    for n in ("svla_so100_stacking", "svla_so101_pickplace"):
        assert j[n]["outliers"]["length"] == [] and j[n]["outliers"]["action_jerk_p99"] == []
    assert j["svla_so100_stacking"]["outliers"]["gripper_never_closes"] == flagged(j["svla_so100_stacking"]["per_episode"])
    assert j["svla_so100_pickplace"]["outliers"]["gripper_never_closes"] == []
    assert j["svla_so101_pickplace"]["outliers"]["gripper_never_closes"] == []


def test_flagged_count_copies_match_json():
    """Two sentences restate the number of flagged stacking episodes; each copy is checked in its own line."""
    rows = json.loads((ROOT / "runs" / "svla_so100_stacking_audit.json").read_text())["per_episode"]
    n = len(flagged(rows))
    lines = (ROOT / "README.md").read_text().splitlines()
    assert any(l.startswith(f"- Dropping those {n} does not help") for l in lines)
    assert any(f"in exactly the {n} flagged stacking episodes" in l for l in lines)


def test_split_sentence_matches_json():
    readme = (ROOT / "README.md").read_text()
    j = json.loads((ROOT / "runs" / "svla_so100_stacking_drop.json").read_text())
    s = j["held_out_splits"]
    gaps = [r["delta_B_minus_A"] for r in s["rows"]]
    assert f"all {s['k']} disjoint held-out sets" in readme
    assert "gives gaps " + " / ".join(f"{g:+.4f}" for g in gaps) in readme
    assert f"(null in {s['null_count']} of {s['k']})" in readme and s["null_count"] == s["k"]
    assert "the split above has the largest gap" in readme
    assert gaps[0] == j["delta_B_minus_A"] and max(gaps) == gaps[0]


def test_outlier_cut_matches_code():
    from audit import OUTLIER_Z
    assert f"modified z-score > {OUTLIER_Z}" in (ROOT / "README.md").read_text()


def test_video_check_covers_exactly_the_flagged_episodes():
    readme = (ROOT / "README.md").read_text()
    rows = json.loads((ROOT / "runs" / "svla_so100_stacking_audit.json").read_text())["per_episode"]
    n = len(flagged(rows))
    assert f"Video check of the {n} flagged stacking episodes" in readme
    assert "docs/svla_so100_stacking_flagged_frames.jpg" in readme
    assert (ROOT / "docs" / "svla_so100_stacking_flagged_frames.jpg").exists()
    import random
    bad = set(flagged(rows))
    clean = sorted(r["episode"] for r in rows if r["episode"] not in bad and r["episode"] != 0)
    sample = sorted(random.Random(0).sample(clean, 5))          # scripts/video_frames.py SAMPLE, seed 0
    assert f"(seed 0: {', '.join(map(str, sample))}) end stacked" in readme
    assert f"{1 + n + len(sample)} of {len(rows)} episodes" in readme


def test_held_out_sorting_sentence_matches_json():
    readme = (ROOT / "README.md").read_text()
    j = json.loads((ROOT / "runs" / "svla_so100_sorting_audit.json").read_text())
    rows = {r["episode"]: r for r in j["per_episode"]}
    bad = sorted(flagged(j["per_episode"]))
    assert f"(SO-100 sorting, {j['episodes']} episodes, same rules): flags episodes {bad[0]} and {bad[1]}" in readme and len(bad) == 2
    assert "(idle " + " / ".join(f"{100 * rows[e]['idle_fraction']:.1f} %" for e in bad) + ", gripper never moves)" in readme
    assert all(rows[e]["gripper_range"] == 0 for e in bad)
    jerk = j["outliers"]["action_jerk_p99"]
    assert f"Its {len(jerk)} acceleration outliers ({', '.join(map(str, jerk))}) finish the sort" in readme
    assert f"svla_so100_sorting {','.join(map(str, bad + jerk))}`" in readme
    d = json.loads((ROOT / "runs" / "svla_so100_sorting_drop.json").read_text())
    sp = d["held_out_splits"]
    assert d["dropped"] == bad and d["null"] and sp["null_count"] == sp["k"]
    assert f"gap {d['delta_B_minus_A']:+.4f}, null on {sp['null_count']} of {sp['k']} held-out splits" in readme
    dose = d["dose_lag_corrupted"]
    assert f"raises L1 from {dose[0]['l1_mean']:.4f} to " + " / ".join(f"{r['l1_mean']:.4f}" for r in dose[1:]) in readme


def test_nonlinear_sentence_matches_json():
    readme = (ROOT / "README.md").read_text()
    st = json.loads((ROOT / "runs" / "svla_so100_stacking_nonlinear.json").read_text())
    so = json.loads((ROOT / "runs" / "svla_so100_sorting_nonlinear.json").read_text())
    lin = json.loads((ROOT / "runs" / "svla_so100_stacking_drop.json").read_text())
    assert f"held-out L1 falls to {st['A_all']['l1_mean']:.4f} on stacking (linear {lin['A_all']['l1_mean']:.4f})" in readme
    assert st["A_all"]["l1_mean"] < lin["A_all"]["l1_mean"]
    assert f"(gap {st['delta_B_minus_A']:+.4f} on stacking, {so['delta_B_minus_A']:+.4f} on held-out sorting" in readme
    assert st["null"] and so["null"]
    p, q = st["paired_drop"], so["paired_drop"]
    assert (f"paired bootstrap ({p['pairs']} redraws) gives {p['mean']:+.4f} on stacking, 95 % interval "
            f"{p['ci95'][0]:+.4f} to {p['ci95'][1]:+.4f}: no clear change") in readme and p["ci95"][0] < 0 < p["ci95"][1]
    assert (f"On sorting it gives {q['mean']:+.4f}, {q['ci95'][0]:+.4f} to {q['ci95'][1]:+.4f}: dropping makes the error "
            f"about {-q['mean_percent_of_l1']:.2f} % better") in readme and q["ci95"][1] < 0
    d = st["dose_lag_corrupted"]
    assert f"raises it to {d[1]['l1_mean']:.4f} / {d[2]['l1_mean']:.4f}" in readme
    assert st["dropped"] == sorted(flagged(json.loads((ROOT / "runs" / "svla_so100_stacking_audit.json").read_text())["per_episode"]))


def test_cnn_sentence_matches_json():
    import statistics
    readme = (ROOT / "README.md").read_text()
    j = json.loads((ROOT / "runs" / "svla_so100_stacking_cnn.json").read_text())
    a, b = j["A_all"], j["B_dropped"]
    assert f"held-out L1 {a['l1_mean']:.4f} with all episodes, {b['l1_mean']:.4f} with the flagged ones dropped, gap {j['delta_B_minus_A']:+.4f} inside 2 seed std" in readme
    assert j["null"] and abs(j["delta_B_minus_A"]) < 2 * max(a["l1_seed_std"], b["l1_seed_std"])
    gaps = [rb["l1_mean"] - ra["l1_mean"] for ra, rb in zip(a["seeds"], b["seeds"])]
    assert f"{len(a['seeds'])} seeds" in readme and "per seed " + " / ".join(f"{g:+.4f}" for g in gaps) in readme
    half = 4.303 * statistics.stdev(gaps) / len(gaps) ** 0.5          # t, 2 degrees of freedom
    m = statistics.mean(gaps)
    assert len(gaps) == 3 and f"95 % t interval of that gap is {m - half:+.4f} to {m + half:+.4f}, about {100 * half / a['l1_mean']:.0f} % of the error" in readme
    assert j["dropped"] == sorted(flagged(json.loads((ROOT / "runs" / "svla_so100_stacking_audit.json").read_text())["per_episode"]))
    d = j["dose_lag_corrupted"]
    assert d[0]["l1_mean"] == b["seeds"][0]["l1_mean"]          # 0 % row is arm B, seed 0 (same training set)
    assert f"raises its L1 from {d[0]['l1_mean']:.4f} to " + " / ".join(f"{r['l1_mean']:.4f}" for r in d[1:]) in readme
    assert all(r["l1_mean"] - d[0]["l1_mean"] > 2 * b["l1_seed_std"] for r in d[1:])   # "it does see lag"


def test_top_summary_matches_json():
    import statistics
    top = (ROOT / "README.md").read_text().split("\n|")[0]
    med = []
    for name in ("svla_so100_pickplace", "svla_so100_stacking", "svla_so101_pickplace"):
        rows = json.loads((ROOT / "runs" / f"{name}_audit.json").read_text())["per_episode"]
        med.append(statistics.median(r["lag_subframe"] for r in rows if r["lag_subframe"] is not None))
    assert f"{min(med):.1f}-{max(med):.1f} frames late" in top
    j = json.loads((ROOT / "runs" / "svla_so100_stacking_audit.json").read_text())
    assert f"{len(flagged(j['per_episode']))} of {j['episodes']} stacking episodes are bad" in top
    assert "no ACT or VLA training and no success rate on hardware" in top


def test_audit_cost_sentence_matches_json():
    readme = (ROOT / "README.md").read_text()
    j = json.loads((ROOT / "runs" / "audit_bench.json").read_text())
    rows = {r["episodes"]: r for r in j["rows"]}
    audit = json.loads((ROOT / "runs" / "svla_so100_stacking_audit.json").read_text())
    a, b = rows[audit["episodes"]], rows[10 * audit["episodes"]]
    assert a["frames"] == sum(r["length"] for r in audit["per_episode"]) and b["frames"] == 10 * a["frames"]
    assert f"median of {j['repeats']} runs" in readme and "2 threads" in j["hardware"]
    assert (f"the {a['episodes']} stacking episodes ({a['frames']} frames) take {a['load_s']:.2f} s to read and "
            f"{a['audit_s']:.2f} s to score at {a['peak_rss_mb']:.0f} MB peak RSS") in readme
    assert (f"repeated to {b['episodes']} episodes takes {b['load_s']:.2f} s and {b['audit_s']:.2f} s "
            f"at {b['peak_rss_mb']:.0f} MB") in readme


def test_settings_and_counts_in_sentences_match_json():
    """The experiment settings and counts quoted in prose (shares of demos, frames, resamples, episode ids) are read
    from the run files too, not only the results next to them."""
    readme = (ROOT / "README.md").read_text()
    load = lambda n: json.loads((ROOT / "runs" / f"{n}.json").read_text())
    pct = lambda rows: " / ".join(f"{100 * r['frac']:.0f}" for r in rows if r["frac"] > 0)
    d = load("svla_so100_stacking_drop")
    n_flag = len(d["dropped"])
    assert f"trained with and without the {n_flag} flagged stacking episodes" in readme
    assert (f"| held-out L1 (mean over {len(d['A_all']['l1_per_joint'])} joints) | bootstrap std ({d['boot']} resamples) |") in readme
    assert (f"delaying the actions of {pct(d['dose_lag_corrupted'])} % of the clean training demos by {d['lag_shift']} frames") in readme
    assert f"ending {pct(d['dose_idle_padded'])} % of the clean training demos with {d['idle_pad']} frames" in readme
    k = d["held_out_splits"]["k"]
    assert f"all {k} disjoint held-out sets (every {k}th clean episode, offsets 0-{k - 1})" in readme
    lag_only = len(d["drop_lag_outliers"]["dropped"]) - n_flag
    assert f"Also dropping the {lag_only} episodes whose lag is off" in readme
    assert f"The {lag_only} stacking episodes at 3 frames" in readme

    g = load("sensitivity")["grid"]
    sl = lambda v: " / ".join(map(str, v))
    assert (f"idle cutoff {sl(g['idle_thr'])}, idle span {sl(g['idle_min'])} frames and lag search {sl(g['max_lag'])} frames") in readme

    dr = load("svla_so100_stacking_draws")
    assert (f"with {100 * dr['delay_draws']['frac']:.0f} % of demos delayed, over {dr['delay_draws']['draws']} random choices") in readme
    assert f"about {dr['paired_drop']['mean_percent_of_l1']:.1f} %." in readme            # the headline's "0.3 %"
    assert f"the {dr['paired_drop']['mean_percent_of_l1']:.1f} % loss belongs to the linear policy" in readme

    nl = load("svla_so100_stacking_nonlinear")
    feats = re.search(r"ridge on (\d+) random Fourier features", nl["model"]).group(1)
    assert f"ridge on {feats} random Fourier features" in readme
    assert f"delaying {pct(nl['dose_lag_corrupted'])} % of the demos still raises it to" in readme
    cnn = load("svla_so100_stacking_cnn")
    assert f"delaying {pct(cnn['dose_lag_corrupted'])} % of the demos raises its L1 from" in readme
    assert "1 thread" in cnn["model"] and "per training run on 1 core" in readme

    out = {n: load(f"{n}_audit")["outliers"] for n in ("svla_so100_pickplace", "svla_so100_stacking", "svla_so101_pickplace", "svla_so100_sorting")}
    (long_ep,), (jerk_ep,) = out["svla_so100_pickplace"]["length"], out["svla_so100_pickplace"]["action_jerk_p99"]
    assert f"flags only pick-place episode {long_ep} (" in readme and f") and episode {jerk_ep} (acceleration" in readme
    assert f"`scripts/video_frames.py svla_so100_pickplace {long_ep},{jerk_ep}`" in readme
    for n in ("svla_so100_stacking", "svla_so101_pickplace"):
        assert out[n]["length"] == [] and out[n]["action_jerk_p99"] == []
    assert "; 0 in stacking and SO-101 pick-place." in readme
    assert f"flags exactly the {len(out['svla_so100_stacking']['gripper_never_closes'])} stacking episodes above" in readme
    s = load("svla_so100_sorting_drop")
    a, b = s["dropped"]
    j1, j2 = out["svla_so100_sorting"]["action_jerk_p99"]
    assert flagged(load("svla_so100_sorting_audit")["per_episode"]) == [a, b]
    assert f"flags episodes {a} and {b} (idle" in readme and f"Dropping {a} and {b}: gap" in readme
    assert f"Its 2 acceleration outliers ({j1}, {j2}) finish the sort (`scripts/video_frames.py svla_so100_sorting {a},{b},{j1},{j2}`)" in readme
    assert f"delaying {pct(s['dose_lag_corrupted'])} % of demos still raises L1 from" in readme

    bench = load("audit_bench")
    threads = re.search(r"OMP_NUM_THREADS=(\d+)", bench["command"]).group(1)
    assert f"laptop CPU, {threads} threads, median of {bench['repeats']} runs" in readme
    first = []                                                                             # smallest delay tried, per dataset
    for n in ("svla_so100_pickplace", "svla_so100_stacking", "svla_so101_pickplace"):
        row = min(load(f"{n}_draws")["delay_draws"]["rows"], key=lambda r: r["shift"])
        first.append(row["shift"])
        assert row["above_band"] == 0, n
    assert set(first) == {1} and f"{first[0]} extra frame raises the error above the band on none of them" in readme


def test_rules_quoted_in_prose_come_from_the_code_and_run_files():
    """Flag rule, the 2-std null rule, the seed default, the two outlier episodes and the CI Python version."""
    import inspect

    import draws_check
    import drop_test
    readme = (ROOT / "README.md").read_text()
    row = lambda n, idle: {"episode": 0, "length": n, "idle_fraction": idle}  # noqa: E731
    shortest_kept = next(n for n in range(1, 200) if not drop_test.flagged([row(n, 0.0)]))
    assert flagged([row(shortest_kept - 1, 0.0)]) and not flagged([row(shortest_kept, 0.0)])     # this file's copy of the rule
    assert not drop_test.flagged([row(100, 0.5)]) and drop_test.flagged([row(100, 0.51)])
    assert f"- Flagged = shorter than {shortest_kept} frames or idle for more than half the episode." in readme
    assert f"among episodes of at least {shortest_kept} frames, the highest p99 action acceleration (second difference)" in readme

    d = json.loads((ROOT / "runs" / "svla_so100_stacking_drop.json").read_text())
    std = lambda r: max(r["A_all"]["boot_l1_mean_std"][1], r["B_dropped"]["boot_l1_mean_std"][1])  # noqa: E731
    k = 2                                                           # the README's "inside 2 bootstrap std"
    split0 = d["held_out_splits"]["rows"][0]
    assert split0["spread_2std"] == round(k * std(d), 4) and split0["delta_B_minus_A"] == d["delta_B_minus_A"]
    for r in (d, d["drop_lag_outliers"]):
        assert r["null"] and abs(r["delta_B_minus_A"]) < k * std(r)
    h = d["held_out_splits"]
    assert all(r["null"] == (abs(r["delta_B_minus_A"]) < r["spread_2std"]) for r in h["rows"])
    assert f"is inside {k} bootstrap std of each arm" in readme and f"still inside {k} bootstrap std." in readme
    assert f"each inside {k} bootstrap std (null in {h['null_count']} of {h['k']})" in readme
    for name in ("svla_so100_stacking", "svla_so100_sorting"):
        n = json.loads((ROOT / "runs" / f"{name}_nonlinear.json").read_text())
        assert n["null"] and abs(n["delta_B_minus_A"]) < k * max(n["A_all"]["boot_std"], n["B_dropped"]["boot_std"]), name
    assert f"both inside {k} bootstrap std)" in readme

    for f in (drop_test.run, drop_test.held_out_splits, drop_test.dose, drop_test.shift_sweep, draws_check.paired_drop):
        assert inspect.signature(f).parameters["seed"].default == 0, f.__name__
    assert "Seed 0 for every bootstrap and corruption draw (`drop_test.py` defaults)" in readme

    a = json.loads((ROOT / "runs" / "svla_so100_pickplace_audit.json").read_text())
    (long_ep,), (jerk_ep,) = a["outliers"]["length"], a["outliers"]["action_jerk_p99"]
    rows = {r["episode"]: r for r in a["per_episode"]}
    assert (f"flags only pick-place episode {long_ep} ({rows[long_ep]['length']} frames, median {a['length_min_median_max'][1]:.0f}) "
            f"and episode {jerk_ep} (acceleration {rows[jerk_ep]['action_jerk_p99']:.3f},") in readme
    assert f"`scripts/video_frames.py svla_so100_pickplace {long_ep},{jerk_ep}`" in readme

    ci = (ROOT / ".github" / "workflows" / "ci.yml").read_text()
    (version,) = re.findall(r'python-version: "([\d.]+)"', ci)
    assert f"Needs Python {version} (the CI version)" in readme
