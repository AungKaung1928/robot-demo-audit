"""docs/dose.png from runs/svla_so100_stacking_drop.json: held-out L1 vs the fraction of damaged training demos.

    python scripts/plot_dose.py
"""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
LAG, IDLE = "#257de0", "#f47230"


def main():
    j = json.loads((ROOT / "runs" / "svla_so100_stacking_drop.json").read_text())
    base = j["dose_lag_corrupted"][0]["l1_mean"]
    band = 2 * max(j["A_all"]["boot_l1_mean_std"][1], j["B_dropped"]["boot_l1_mean_std"][1])
    fig, ax = plt.subplots(figsize=(7, 3.6), dpi=150)
    ax.axhspan(base - band, base + band, color=GRID, lw=0, zorder=0)
    ax.text(0, base - band - 0.008, "grey band: clean ± 2 bootstrap std (noise)", color=INK2, fontsize=8, va="top")
    series = ((j["dose_lag_corrupted"], LAG, "o", f"actions delayed {j['lag_shift']} frames"),
              (j["dose_idle_padded"], IDLE, "s", f"{j['idle_pad']} frames of held pose added"))
    for rows, c, m, label in series:
        x = [100 * r["frac"] for r in rows]
        y = [r["l1_mean"] for r in rows]
        ax.plot(x, y, color=c, lw=2, marker=m, ms=7, mec="white", mew=2, zorder=3)
        ax.annotate(f"{label}\n{y[-1]:.3f}", (x[-1], y[-1]), xytext=(8, 0), textcoords="offset points",
                    va="center", color=INK, fontsize=8)
    ax.set_xlabel("damaged share of clean training demos (%)", color=INK2, fontsize=9)
    ax.set_ylabel("held-out action L1 (dataset units)", color=INK2, fontsize=9)
    ax.set_title("SO-100 stacking, linear policy: lagged demos hurt, idle ones do not", color=INK, fontsize=10, loc="left")
    ax.set_ylim(bottom=base - band - 0.03)
    ax.set_xticks([0, 10, 20, 40])
    ax.set_xlim(-2, 62)
    ax.tick_params(colors=INK2, labelsize=8, length=0)
    ax.grid(axis="y", color=GRID, lw=0.8)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color(INK2)
    fig.tight_layout()
    fig.savefig(ROOT / "docs" / "dose.png", facecolor="white")


if __name__ == "__main__":
    main()
