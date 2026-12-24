"""Figures of the paper, drawn from the data and the result files. Each figure is written as PDF and as PNG to ../results.
Usage, from this folder. Needs numpy and matplotlib (the third figure also needs a C compiler).
  python3 plot_paper_figures.py examples       figure_following_examples: following in position, in shape, and mirrored, on real data
  python3 plot_paper_figures.py sweep          figure_offset_sweep: the offset sweep (run run_offset_sweep.py first)
  python3 plot_paper_figures.py yellowstone    figure_yellowstone_gap: the two searches on the Yellowstone pair, with the gap of
                                               Corollary 4.2 (run "run_vote_gap.py real" first; about one minute)
  python3 plot_paper_figures.py                all three"""
import csv
import datetime as dt
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

RES = os.path.join(HERE, "..", "results")
BLUE, ORANGE, AQUA, RED = "#257de0", "#f47230", "#00b894", "#dc3c3d"
INK, SOFT, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
plt.rcParams.update({"font.size": 7.5, "axes.titlesize": 8, "axes.labelsize": 7.5, "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7,
                     "axes.edgecolor": AXIS, "axes.labelcolor": SOFT, "xtick.color": SOFT, "ytick.color": SOFT, "text.color": INK, "axes.titlecolor": INK,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
                     "pdf.fonttype": 42, "ps.fonttype": 42, "font.family": "DejaVu Sans"})


def style(ax, grid="y"):
    ax.grid(axis=grid, color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    ax.tick_params(length=2.5)


def save(fig, name):
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(RES, f"{name}.{ext}"), facecolor="white", dpi=300)
    plt.close(fig)
    print("written", f"results/{name}.pdf and .png")


def examples():
    """Leader in blue with a solid line, follower in orange with a dashed line, in every panel."""
    import psfollow
    import run_real_shape as R
    fig, axes = plt.subplots(1, 3, figsize=(7.0, 1.95))
    # (a) baboons, first coordinate, seconds 200 to 300
    B = psfollow.load_baboons()
    ids = [int(i) for i in B["ids"]]
    t = np.arange(199, 300)
    u, w = B["positions"][ids.index(1), t, 0], B["positions"][ids.index(6), t, 0]
    ax = axes[0]
    ax.plot(t + 1, u - u[0], color=BLUE, lw=1.6, label="Leader")
    ax.plot(t + 1, w - u[0], color=ORANGE, lw=1.6, ls=(0, (4, 1.5)), label="Follower")
    ax.set_title("(a) Position: two baboons", loc="left")
    ax.set_xlabel("Time (seconds)"); ax.set_ylabel("Position, first coordinate")
    ax.text(0.03, 0.93, "Baboon 1", color=INK, transform=ax.transAxes, va="top")
    ax.text(0.97, 0.05, "Baboon 6:\nsame places, later", color=INK, transform=ax.transAxes, ha="right", va="bottom")
    # (b) Yellowstone, five days of daily waves
    U, W, _ = R.load_yellowstone()
    a = int((dt.datetime(2019, 6, 17) - dt.datetime(2019, 4, 1)) / dt.timedelta(minutes=15))
    k = np.arange(a, a + 5 * 96)
    ax = axes[1]
    ax.plot((k - a) / 96.0, U[k] / 1000.0, color=BLUE, lw=1.6)
    ax.plot((k - a) / 96.0, W[k] / 1000.0, color=ORANGE, lw=1.6, ls=(0, (4, 1.5)))
    ax.set_title("(b) Shape: Yellowstone River", loc="left")
    ax.set_xlabel("Days from 17 June 2019"); ax.set_ylabel("Discharge (1,000 ft$^3$/s)")
    ax.text(0.03, 0.05, "Upstream gauge", color=INK, transform=ax.transAxes, ha="left", va="bottom")
    ax.text(0.97, 0.93, "Downstream gauge:\nsame wave, later and larger", color=INK, transform=ax.transAxes, ha="right", va="top")
    ax.set_ylim(top=W[k].max() / 1000.0 * 1.13)
    # (c) gas furnace, standardized
    x, y = R.load_xy("furnace.csv.gz")[:2]
    k = np.arange(100, 200)
    ax = axes[2]
    ax.plot(k, x[k], color=BLUE, lw=1.6)
    ax.plot(k, y[k], color=ORANGE, lw=1.6, ls=(0, (4, 1.5)))
    ax.set_title("(c) Mirrored shape: gas furnace", loc="left")
    ax.set_xlabel("Time step"); ax.set_ylabel("Standardized value")
    lo, hi = min(x[k].min(), y[k].min()), max(x[k].max(), y[k].max())
    ax.set_ylim(lo - 0.30 * (hi - lo), hi + 0.30 * (hi - lo))
    ax.text(0.03, 0.96, "Gas input", color=INK, transform=ax.transAxes, va="top")
    ax.text(0.97, 0.04, "Carbon dioxide: later and reversed", color=INK, transform=ax.transAxes, ha="right", va="bottom")
    for ax in axes:
        style(ax)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper right", ncol=2, frameon=False, bbox_to_anchor=(0.995, 1.005), handlelength=2.6, labelcolor=SOFT)
    fig.tight_layout(pad=0.4, w_pad=1.0, rect=(0, 0, 1, 0.93))
    save(fig, "figure_following_examples")


def offset_sweep():
    R = list(csv.DictReader(open(os.path.join(RES, "results_offset_sweep.csv"))))
    c = np.array([float(r["offset"]) for r in R])
    get = lambda k: np.array([float(r[k]) for r in R])
    fig, axes = plt.subplots(2, 1, figsize=(3.35, 3.25), sharex=True)
    ax = axes[0]
    cc = np.linspace(c.min(), c.max(), 400)
    ax.plot(cc, np.clip(10 - cc, -20, 20), color=SOFT, lw=1.0, label="Predicted: lag $-$ $c$ / speed")
    ax.errorbar(c, get("position_lag_median"), yerr=[get("position_lag_median") - get("position_lag_low"), get("position_lag_high") - get("position_lag_median")],
                fmt="o", ms=3.4, color=BLUE, mec="white", mew=0.5, elinewidth=0.8, label="Position search, median of 60 pairs")
    ax.axhline(0, color=AXIS, lw=0.6)
    ax.set_ylabel("Estimated lag (steps)")
    ax.legend(frameon=False, loc="lower left", labelcolor=SOFT, handlelength=1.6, borderaxespad=0.2)
    ax = axes[1]
    ax.plot(c, get("ps_right"), color=BLUE, lw=1.6, marker="o", ms=3, mec="white", mew=0.4)
    ax.plot(c, get("ps_zero"), color=AQUA, lw=1.6, ls=(0, (1, 1.2)), marker="s", ms=3, mec="white", mew=0.4)
    ax.plot(c, get("ps_reversed"), color=ORANGE, lw=1.6, ls=(0, (4, 1.5)), marker="^", ms=3.2, mec="white", mew=0.4)
    ax.text(-10, 0.86, "Correct direction", ha="left", va="top")
    ax.text(10.6, 0.52, "Zero lag", ha="left", va="center")
    ax.text(30, 0.86, "Reversed", ha="right", va="top")
    ax.set_ylabel("Share of time steps"); ax.set_xlabel("Offset $c$ added to the follower along the motion")
    ax.set_ylim(-0.04, 1.04)
    for ax in axes:
        ax.axvline(10, color=INK, lw=0.7, ls=(0, (2, 2)))
        style(ax)
    axes[0].text(10.7, 19.5, "boundary:\n$c$ = lag $\\times$ speed", ha="left", va="top", color=SOFT, fontsize=6.5)
    fig.tight_layout(pad=0.4, h_pad=0.6)
    save(fig, "figure_offset_sweep")


def yellowstone():
    import run_real_shape as R
    from psfollow import core as TR
    U, W, _ = R.load_yellowstone()
    delta, T = 96, len(U)
    a = TR.analyze(U, W, delta, np.random.default_rng(24900))
    w = TR.report_windows(a, 10 * delta, delta, TR.SIGMA, True)
    t0 = dt.datetime(2019, 4, 1)
    day = np.arange(T) / 96.0
    G = [r for r in csv.DictReader(open(os.path.join(RES, "results_vote_gap_real.csv"))) if r["data"] == "yellowstone" and r["search"] == "position"]
    fig, axes = plt.subplots(3, 1, figsize=(7.0, 3.55), sharex=True, gridspec_kw=dict(height_ratios=[1.0, 1.15, 1.0]))
    ax = axes[0]
    ax.plot(day, U / 1000.0, color=INK, lw=1.0, label="Upstream gauge")
    ax.plot(day, W / 1000.0, color=SOFT, lw=1.0, ls=(0, (4, 1.5)), label="Downstream gauge")
    ax.set_ylabel("Discharge\n(1,000 ft$^3$/s)")
    ax.legend(frameon=False, loc="upper right", ncol=2, labelcolor=SOFT, handlelength=2.6)
    ax = axes[1]
    ax.axhline(0, color=AXIS, lw=0.6)
    ax.plot(day, a["position"]["delay"] / 4.0, color=BLUE, lw=1.3, label="Position search")
    ax.plot(day, a["shape"]["delay"] / 4.0, color=ORANGE, lw=1.3, ls=(0, (4, 1.5)), label="Shape search")
    wrong = np.asarray(w["direction"]) < 0
    edges = np.flatnonzero(np.diff(np.concatenate([[0], wrong.astype(int), [0]])))
    for s, e in zip(edges[::2], edges[1::2]):
        for x in axes:
            x.axvspan(s / 96.0, e / 96.0, color="#f3f3f3", lw=0, zorder=0)
    ax.set_ylabel("Estimated lag (hours)")
    ax.set_ylim(-27, 27); ax.set_yticks([-24, -12, 0, 12, 24])
    ax.legend(frameon=False, loc="lower right", ncol=2, labelcolor=SOFT, handlelength=2.6)
    ax.text(0.47, 0.30, "negative lag: the downstream gauge would lead", transform=ax.transAxes, color=SOFT, fontsize=6.5)
    ax = axes[2]
    x = np.array([(int(r["start"]) + 0.5 * delta) / 96.0 for r in G])
    g = np.array([float(r["gap"]) / int(r["steps"]) for r in G])
    ok = np.array([int(r["direction"]) == 1 for r in G])
    ax.scatter(x[ok], g[ok], s=9, color=BLUE, lw=0, label="Vote for the upstream lead")
    ax.scatter(x[~ok], g[~ok], s=13, color=RED, marker="x", lw=1.0, label="Vote for the downstream lead (wrong)")
    ax.set_yscale("log"); ax.set_ylim(1e-3, 1.0)
    ax.set_ylabel("Gap per step,\nposition search")
    ax.legend(frameon=False, loc="lower right", ncol=2, labelcolor=SOFT, handletextpad=0.2)
    months = [dt.datetime(2019, m, 1) for m in range(4, 11)]
    ax.set_xticks([(m - t0).days for m in months]); ax.set_xticklabels([m.strftime("%b") for m in months])
    ax.set_xlim(0, T / 96.0)
    ax.set_xlabel("2019")
    for ax in axes:
        style(ax)
    fig.align_ylabels(axes)
    fig.tight_layout(pad=0.4, h_pad=0.5)
    save(fig, "figure_yellowstone_gap")
    print(f"   share of time steps with the reversed direction in the final report (shaded): {wrong.mean():.3f}")


if __name__ == "__main__":
    which = sys.argv[1:] or ["examples", "sweep", "yellowstone"]
    for name in which:
        {"examples": examples, "sweep": offset_sweep, "yellowstone": yellowstone}[name]()
