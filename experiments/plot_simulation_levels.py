"""Figure 1: F1 of PS-Follow and time per pair against the level k, with each pair judged alone.
Usage: python3 plot_simulation_levels.py      (needs matplotlib; run run_simulation_levels.py first)
Reads ../results/results_simulation_levels.csv and writes ../results/figure_levels_simulation.png."""
import csv
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results")
CASES = [("delay 2", "True delay 2 steps", "#257de0"), ("delay 5", "True delay 5 steps", "#f47230"), ("delay 10", "True delay 10 steps", "#00b894"),
         ("delay 30", "True delay 30 steps", "#f2a600"), ("fast-changing delay", "Delay changes, 2 to 18 steps", "#ee7fac")]
INK, INK2, GRID, BLUE = "#191919", "#666666", "#e6e6e6", "#257de0"

if __name__ == "__main__":
    R = list(csv.DictReader(open(os.path.join(HERE, "results_simulation_levels.csv"))))
    ours, base = [r for r in R if r["method"] == "PS-Follow"], [r for r in R if r["method"] != "PS-Follow"]
    levels = sorted({int(r["level"]) for r in ours})
    x = np.arange(len(levels))
    get = lambda case, q: [float(r[q]) for k in levels for r in ours if r["case"] == case and int(r["level"]) == k]
    med = lambda q: [float(np.median([float(r[q]) for r in ours if int(r["level"]) == k])) for k in levels]
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.edgecolor": GRID, "axes.labelcolor": INK2,
                         "xtick.color": INK2, "ytick.color": INK2, "text.color": INK})
    fig, axes = plt.subplots(1, 2, figsize=(11.6, 4.6), dpi=160)
    ax = axes[0]
    for case, name, color in CASES:
        y = get(case, "f1")
        ax.plot(x, y, color=color, lw=2, solid_capstyle="round", solid_joinstyle="round", zorder=3, label=name)
        ax.plot(x, y, ls="none", marker="o", ms=8, mfc=color, mec="white", mew=2, zorder=4)
    d2, d5 = get("delay 2", "f1"), get("delay 5", "f1")
    ax.annotate(f"delay 2 at k = 5: {d2[3]:.2f}\nthe pair looks equivalent", (x[3], d2[3]), xytext=(8, 14), textcoords="offset points", ha="left", color=INK, fontsize=9)
    ax.annotate(f"delay 5 at k = 10: {d5[5]:.2f}", (x[5], d5[5]), xytext=(-10, -4), textcoords="offset points", ha="right", va="top", color=INK, fontsize=9)
    ax.set_ylim(-0.04, 1.04)
    ax.set_ylabel("F1 of PS-Follow")
    ax.set_title("The F1 holds while the delay is above about half of k", loc="left", fontsize=11, color=INK, pad=10)
    ax.legend(loc="lower left", bbox_to_anchor=(0.0, 0.04), frameon=False, fontsize=9, handlelength=1.6)
    ax = axes[1]
    full, alone = med("ms_with_test"), med("ms_searches_alone")
    ax.plot(x, full, color=BLUE, lw=2, solid_capstyle="round", zorder=3)
    ax.plot(x, full, ls="none", marker="o", ms=8, mfc=BLUE, mec="white", mew=2, zorder=4)
    ax.plot(x, alone, color=BLUE, lw=2, ls=(0, (2, 2)), zorder=3)
    ax.plot(x, alone, ls="none", marker="o", ms=8, mfc="white", mec=BLUE, mew=2, zorder=4)
    ax.annotate(f"PS-Follow with\nthe test on the pair\n{full[-1]:.1f} ms", (x[-1], full[-1]), xytext=(10, 0), textcoords="offset points", va="center", color=INK, fontsize=9)
    ax.annotate(f"PS-Follow,\nsearches alone\n{alone[-1]:.1f} ms", (x[-1], alone[-1]), xytext=(10, 8), textcoords="offset points", va="top", color=INK, fontsize=9)
    for name, label, x0, above in [("DTW following relation", "DTW relation", len(levels) - 0.8, True), ("windowed cross correlation", "Cross correlation", -0.2, False)]:
        ref = float(np.median([float(r["ms_with_test"]) for r in base if r["method"] == name]))
        ax.axhline(ref, color=INK2, lw=1.5, ls=(0, (6, 4)), zorder=2)
        ax.annotate(f"{label}: {ref:.1f} ms", (x0, ref), xytext=(0, 5 if above else -5), textcoords="offset points", ha="right" if above else "left",
                    va="bottom" if above else "top", color=INK2, fontsize=9)
    ax.set_yscale("log")
    ax.set_ylim(0.9, 500)
    ax.set_yticks([1, 3, 10, 30, 100, 300])
    ax.set_yticklabels(["1", "3", "10", "30", "100", "300"])
    ax.minorticks_off()
    ax.set_ylabel("Time per pair in ms (log scale)")
    ax.set_title("Time per pair falls with the level", loc="left", fontsize=11, color=INK, pad=10)
    for ax in axes:
        ax.set_xticks(x)
        ax.set_xticklabels([str(k) for k in levels])
        ax.set_xlim(-0.3, len(levels) - 0.7)
        ax.set_xlabel("Level k (number of time steps averaged into one)")
        ax.grid(axis="y", color=GRID, lw=1)
        ax.set_axisbelow(True)
        for s in ("top", "right", "left"):
            ax.spines[s].set_visible(False)
        ax.tick_params(length=0)
    fig.text(0.012, 0.012, "Simulation, each pair judged alone. 4,000 steps, noise 1.0, 60 pairs per case, maximum delay 30 steps at k = 1. \nTime: median over the six cases. Dashed gray lines: the baselines at the exact level.", fontsize=8.5, color=INK2)
    fig.subplots_adjust(left=0.07, right=0.85, top=0.9, bottom=0.22, wspace=0.3)
    fig.savefig(os.path.join(HERE, "figure_levels_simulation.png"), facecolor="white")
    print("with the test", [round(v, 1) for v in full]); print("searches alone", [round(v, 1) for v in alone])
