"""Figures of the paper, drawn from the data and the result files. Each figure is written as PDF and as PNG to ../results.
Usage, from this folder. Needs numpy and matplotlib (the third figure also needs a C compiler).
  python3 plot_paper_figures.py overview       figure_overview: the steps of PS-Follow on one simulated pair, two columns wide
  python3 plot_paper_figures.py examples       figure_following_examples: following in position, in shape, and mirrored, on real data
  python3 plot_paper_figures.py sweep          figure_offset_sweep: the offset sweep (run run_offset_sweep.py first)
  python3 plot_paper_figures.py yellowstone    figure_yellowstone_gap: the two searches on the Yellowstone pair, with the gap of
                                               Corollary 4.2 (run "run_vote_gap.py real" first; about one minute)
  python3 plot_paper_figures.py pvalue         figure_pvalue: the null distribution of each search with 999 shifted copies
  python3 plot_paper_figures.py resolution     figure_resolution: F1 and time against the resolution level k (run
                                               run_simulation_levels.py first)
  python3 plot_paper_figures.py                all six"""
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
    """Leader in blue with a solid line, follower in orange with a dashed line, in every panel. Each label has the color of its line."""
    import psfollow
    import run_real_shape as R
    import run_camels as C
    LEAD, FOLL = "#1b5cab", "#b0470f"      # darker blue and orange for the labels of the leader and of the follower
    fig, axes = plt.subplots(1, 3, figsize=(7.0, 1.95))
    # (a) baboons, first coordinate, seconds 200 to 300. Both series are shifted by the start of baboon 1, and nothing is scaled.
    B = psfollow.load_baboons()
    ids = [int(i) for i in B["ids"]]
    t = np.arange(199, 300)
    u, w = B["positions"][ids.index(1), t, 0], B["positions"][ids.index(6), t, 0]
    ax = axes[0]
    ax.plot(t + 1, u - u[0], color=BLUE, lw=1.6, label="Leader")
    ax.plot(t + 1, w - u[0], color=ORANGE, lw=1.6, ls=(0, (4, 1.5)), label="Follower")
    ax.set_title("(a) Position: two baboons", loc="left")
    ax.set_xlabel("Time (seconds)"); ax.set_ylabel("Raw position, first coordinate")
    ax.text(0.03, 0.93, "Baboon 1", color=LEAD, transform=ax.transAxes, va="top")
    ax.text(0.97, 0.05, "Baboon 6:\nsame places, later", color=FOLL, transform=ax.transAxes, ha="right", va="bottom")
    # (b) rainfall and streamflow of one catchment (USGS gauge 04196800), 70 days, each series standardized over the window
    gauge, a, n = "camels30_observed_04196800", 4080, 70
    rain, flow = C.load(gauge)
    k = np.arange(a, a + n)
    z = lambda v: (v - v.mean()) / v.std()
    day0 = dt.date(1989, 10, 1) + dt.timedelta(days=a)
    ax = axes[1]
    ax.plot(k - a, z(rain[k]), color=BLUE, lw=1.6)
    ax.plot(k - a, z(flow[k]), color=ORANGE, lw=1.6, ls=(0, (4, 1.5)))
    ax.set_title("(b) Shape: rainfall and streamflow", loc="left")
    ax.set_xlabel(f"Days from {day0.day} {day0.strftime('%B %Y')}"); ax.set_ylabel("Standardized value")
    ax.set_ylim(-1.0, 5.6)
    ax.text(0.03, 0.93, "Rainfall", color=LEAD, transform=ax.transAxes, ha="left", va="top")
    ax.text(0.55, 0.93, "Streamflow:\nsame pulses, later,\nin other units", color=FOLL, transform=ax.transAxes, ha="center", va="top")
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
    ax.text(0.03, 0.96, "Gas input", color=LEAD, transform=ax.transAxes, va="top")
    ax.text(0.97, 0.04, "Carbon dioxide: later and reversed", color=FOLL, transform=ax.transAxes, ha="right", va="bottom")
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


def overview():
    """The steps of PS-Follow on one simulated pair with a mirrored follower: W(t) = -2 U(t - 10) + 5 + noise (the pair of
    examples/mirrored.py, delta = 20). Every panel shows numbers of this run. Two columns wide: the columns are the steps, the rows are the two searches."""
    from matplotlib.patches import FancyBboxPatch
    from psfollow import core as TR
    rng = np.random.default_rng(1)
    T, d, delta = 2000, 10, 20
    X = np.convolve(rng.standard_normal(T + d + 14), np.ones(15) / 15, mode="valid")
    U = np.ascontiguousarray(X[d:])
    W = np.ascontiguousarray(-2 * X[:T] + 5 + 0.05 * rng.standard_normal(T))
    state = rng.bit_generator.state
    res = TR.analyze(U, W, delta, rng, distance_test=True)
    # the same test again, with the same random shifts, to keep the statistic of every shifted copy
    rng.bit_generator.state = state
    par, signs = res["params"], res["signs"]
    obs = TR.fit(U, W, delta, par, signs)
    lo = max(T // 4, delta + max(par[r]["h"] for r in TR.RELATIONS))
    shifted = {r: [] for r in TR.RELATIONS}
    for _ in range(19):
        sh = int(rng.integers(lo, T - lo))
        sur = TR.fit(U, np.ascontiguousarray(np.roll(W, sh, axis=0)), delta, par, signs)
        for r in TR.RELATIONS:
            keep = np.abs(obs[r]["k"] - sh) > obs[r]["h"]
            shifted[r].append((float(sur[r]["along"][keep].mean()), float(obs[r]["along"][keep].mean())))
    for r in TR.RELATIONS:
        pv = (1 + sum(a >= b for a, b in shifted[r])) / 20
        assert abs(pv - res[r]["p_value"]) < 1e-12, (r, pv, res[r]["p_value"])
    a, b = 200, 600
    t = np.arange(a, b)
    win, shift = 10 * delta, delta
    names = {"position": "Position", "shape": "Shape"}
    color = {"position": BLUE, "shape": ORANGE}
    FW, FH = 7.0, 2.08
    fig = plt.figure(figsize=(FW, FH))
    # panel edges in inches: the columns are the steps, the rows are the two searches
    COL = {"input": (0.52, 1.42), "table": (1.90, 3.36), "screen": (3.52, 4.36), "vote": (4.70, 5.70), "report": (5.86, 6.92)}
    ROW = {"position": (1.14, 1.76), "shape": (0.36, 0.98)}
    HEAD = 1.88

    def axes(col, y0, y1):
        x0, x1 = COL[col]
        return fig.add_axes([x0 / FW, y0 / FH, (x1 - x0) / FW, (y1 - y0) / FH])

    def head(col, text):
        fig.text((0.06 if col == "input" else COL[col][0]) / FW, HEAD / FH, text, fontsize=7.4, fontweight="bold", va="bottom", ha="left", color=INK)

    # ---- input: the two series with their own values, one above the other
    from matplotlib.ticker import MaxNLocator
    for series, label, (y0, y1), last in ((U, "U", ROW["position"], False), (W, "W", ROW["shape"], True)):
        ax = axes("input", y0, y1)
        ax.plot(t, series[a:b], color=INK, lw=1.0)
        lo_y, hi_y = series[a:b].min(), series[a:b].max()
        ax.set_ylim(lo_y - 0.06 * (hi_y - lo_y), hi_y + 0.06 * (hi_y - lo_y))
        ax.yaxis.set_major_locator(MaxNLocator(3))
        ax.set_xlim(a, b); ax.set_xticks([300, 500]); ax.tick_params(length=2, labelbottom=last)
        fig.text(0.10 / FW, (y0 + y1) / 2 / FH, label, fontsize=7.4, fontweight="bold", ha="center", va="center")
        if last:
            ax.set_xlabel("Time step", labelpad=1)
        style(ax, "x")
    head("input", "Input: U, W, max lag $\\delta$")
    head("table", "1  Score table, lag path")
    head("screen", "2  Shift screen")
    head("vote", "3  Window vote")
    head("report", "4  Report")
    for r in TR.RELATIONS:
        y0, y1 = ROW[r]
        last = r == "shape"
        ok = res[r]["p_value"] <= 0.05
        C, t0, t1 = TR.tables(U, W, delta, par[r]["h"], signs)
        Q = TR.scale(C[r], t0, t1)
        # ---- score table with the lag path
        ax = axes("table", y0, y1)
        ax.imshow(Q[a:b].T, origin="lower", aspect="auto", cmap="Greys", extent=(a, b, -delta - 0.5, delta + 0.5), vmin=np.percentile(Q[a:b], 2), vmax=np.percentile(Q[a:b], 98), interpolation="nearest")
        ax.plot(t, obs[r]["delay"][a:b], color="white", lw=2.0, ls=(0, (2.2, 2.2)))
        ax.plot(t, obs[r]["delay"][a:b], color=color[r], lw=1.3, ls=(0, (3.4, 3.4)))
        ax.set_yticks([-delta, 0, delta]); ax.set_yticklabels(["$-\\delta$", "0", "$\\delta$"])
        ax.set_xticks([300, 500]); ax.tick_params(length=2, labelbottom=last)
        if last:
            ax.set_xlabel("Time step", labelpad=1)
        for sp in ax.spines.values():
            sp.set_visible(True)
        fig.text((COL["table"][0] - 0.36) / FW, (y0 + y1) / 2 / FH, names[r], rotation=90, fontsize=7.4, fontweight="bold", color=color[r], ha="center", va="center")
        # ---- shift screen
        ax = axes("screen", y0, y1)
        sv = np.array([x for x, _ in shifted[r]]); ov = obs[r]["score"]
        span = max(sv.max(), ov) - min(sv.min(), ov)
        ax.vlines(sv, 0.08, 0.50, color=SOFT, lw=0.8)
        ax.plot([ov], [0.29], marker="v", ms=5.5, color=color[r], mec="white", mew=0.5, clip_on=False)
        ax.set_xlim(min(sv.min(), ov) - 0.12 * span, max(sv.max(), ov) + 0.12 * span); ax.set_ylim(0, 1)
        ax.set_yticks([]); ax.set_xticks([]); ax.spines["left"].set_visible(False)
        ax.text(0.5, 0.80, ("above all 19: on" if ok else "not above all 19: off"), transform=ax.transAxes, ha="center", va="center", fontsize=6.6, color=INK if ok else SOFT)
        if last:
            ax.set_xlabel("Mean score on path", labelpad=13.3)
        # ---- window vote
        ax = axes("vote", y0, y1)
        sg = np.sign(obs[r]["delay"])
        starts = np.arange(a, b, shift)
        votes = np.array([np.nanmean(sg[s0:s0 + win]) for s0 in starts])
        ax.bar(starts + shift / 2, votes, width=shift * 0.82, color=color[r] if ok else "#cfcfcf", lw=0)
        ax.axhline(0, color=AXIS, lw=0.6)
        for y in (-TR.SIGMA, TR.SIGMA):
            ax.axhline(y, color=INK, lw=0.6, ls=(0, (2, 2)))
        ax.set_xlim(a, b); ax.set_ylim(-1.12, 1.12)
        ax.set_yticks([-1, -TR.SIGMA, TR.SIGMA, 1]); ax.set_yticklabels(["$-1$", "$-\\sigma$", "$\\sigma$", "1"])
        ax.set_xticks([300, 500]); ax.tick_params(length=2, labelbottom=last)
        if last:
            ax.set_xlabel("Time step", labelpad=1)
        ax.text(0.5, 0.385 if ok else 0.86, ("W follows U" if ok else "not used"), transform=ax.transAxes, ha="center", va="center", fontsize=6.6, color=INK if ok else SOFT)
    # ---- report
    ax = axes("report", ROW["shape"][0], ROW["position"][1]); ax.axis("off")
    ax.add_patch(FancyBboxPatch((0.0, 0.0), 1.0, 1.0, boxstyle="round,pad=0.0,rounding_size=0.05", transform=ax.transAxes, fc="#f6f6f6", ec=AXIS, lw=0.7, clip_on=False))
    w = TR.report_windows(res, win, shift, TR.SIGMA, True)
    rel = {1: "position", 2: "shape", 0: "none"}[int(np.bincount(np.asarray(w["relation"])[a:b].astype(int), minlength=3).argmax())]
    sign = "mirrored" if signs[0] < 0 else "same sign"
    lag = float(np.nanmedian(res[rel]["delay"][a:b])) if rel != "none" else float("nan")
    ax.text(0.5, 0.76, "Position first,\nthen shape,\nelse no relation.", transform=ax.transAxes, ha="center", va="center", fontsize=6.6, color=SOFT, linespacing=1.35)
    ax.plot([0.12, 0.88], [0.545, 0.545], transform=ax.transAxes, color=AXIS, lw=0.6)
    ax.text(0.5, 0.275, f"W follows U\nin {rel}\n({sign}),\nlag {lag:.0f}", transform=ax.transAxes, ha="center", va="center", fontsize=7.0, fontweight="bold", linespacing=1.35)
    save(fig, "figure_overview")
    print(f"   position: p = {res['position']['p_value']:.2f}; shape: p = {res['shape']['p_value']:.2f}; report: {rel}, {sign}, lag {lag:.0f}")


def shift_scores(U, W, delta, rng, K):
    """The p-value of each search with K shifted copies, and the scores behind it: the mean score of the observed pair
    and of every shifted copy along the lag path. The shifts are the shifts that psfollow.analyze draws from rng."""
    from psfollow import core as TR
    state = rng.bit_generator.state
    res = TR.analyze(U, W, delta, rng, K=K, distance_test=True)
    rng.bit_generator.state = state
    par, signs, T = res["params"], res["signs"], len(U)
    obs = TR.fit(U, W, delta, par, signs)
    lo = max(T // 4, delta + max(par[r]["h"] for r in TR.RELATIONS))
    out = {r: dict(shifted=[], above=0) for r in TR.RELATIONS}
    for _ in range(K):
        sh = int(rng.integers(lo, T - lo))
        sur = TR.fit(U, np.ascontiguousarray(np.roll(W, sh, axis=0)), delta, par, signs)
        for r in TR.RELATIONS:
            keep = np.abs(obs[r]["k"] - sh) > obs[r]["h"]
            mu_b, mu = float(sur[r]["along"][keep].mean()), float(obs[r]["along"][keep].mean())
            out[r]["shifted"].append(mu_b)
            out[r]["above"] += mu_b >= mu
    for r in TR.RELATIONS:
        out[r]["observed"] = float(obs[r]["score"])
        out[r]["p"] = (1 + out[r]["above"]) / (K + 1)
        assert abs(out[r]["p"] - res[r]["p_value"]) < 1e-12, (r, out[r]["p"], res[r]["p_value"])
    return out, res


def pvalue():
    """How the p-value of a search comes from its null distribution, with K = 999 shifted copies. Top row: the mirrored
    follower of examples/mirrored.py. Bottom row: U with an independent series. Left: position search. Right: shape search."""
    rng = np.random.default_rng(1)
    T, d, delta, K = 2000, 10, 20, 999
    X = np.convolve(rng.standard_normal(T + d + 14), np.ones(15) / 15, mode="valid")
    U = np.ascontiguousarray(X[d:])
    W = np.ascontiguousarray(-2 * X[:T] + 5 + 0.05 * rng.standard_normal(T))
    V = np.ascontiguousarray(np.convolve(np.random.default_rng(3).standard_normal(T + 14), np.ones(15) / 15, mode="valid"))
    pairs = [("Mirrored follower", shift_scores(U, W, delta, np.random.default_rng(2), K)[0]),
             ("Independent pair", shift_scores(U, V, delta, np.random.default_rng(4), K)[0])]
    names = {"position": "Position search", "shape": "Shape search"}
    color = {"position": BLUE, "shape": ORANGE}
    fig, axes = plt.subplots(2, 2, figsize=(3.35, 2.75))
    for i, (label, out) in enumerate(pairs):
        for j, r in enumerate(("position", "shape")):
            ax = axes[i, j]
            sv, ov = np.array(out[r]["shifted"]), out[r]["observed"]
            lo, hi = min(sv.min(), ov), max(sv.max(), ov)
            pad = 0.06 * (hi - lo)
            ax.hist(sv, bins=np.linspace(lo - pad, hi + pad, 34), color="#c9c9c9", lw=0)
            ax.axvline(ov, color=color[r], lw=1.4)
            ax.set_xlim(lo - pad, hi + pad)
            top = ax.get_ylim()[1]
            ax.set_ylim(0, top * 1.38)
            right = ov > (lo + hi) / 2
            ax.text(0.96 if not right else 0.04, 0.93, f"p = {out[r]['p']:.3f}", transform=ax.transAxes, ha="right" if not right else "left", va="top", fontsize=6.6, color=INK)
            ax.set_yticks([]); ax.set_xticks([])
            ax.spines["left"].set_visible(False)
            if i == 0:
                ax.set_title(names[r], fontsize=7.2, fontweight="bold", color=color[r], pad=4)
            if i == 1:
                ax.set_xlabel("Mean score on the lag path", fontsize=6.6, labelpad=3)
            if j == 0:
                ax.set_ylabel(label, fontsize=6.8, labelpad=4)
            ax.tick_params(length=0)
            for side in ("top", "right"):
                ax.spines[side].set_visible(False)
            print(f"   {label}, {r}: p = {out[r]['p']:.3f} ({out[r]['above']} of {K} shifted copies at or above the observed score)")
    fig.subplots_adjust(left=0.085, right=0.985, top=0.90, bottom=0.115, wspace=0.10, hspace=0.16)
    save(fig, "figure_pvalue")



def resolution():
    """The trade-off of the resolution level k in simulation: F1 of PS-Follow per true lag, and the time per pair.
    Reads results_simulation_levels.csv (run run_simulation_levels.py first). One column wide."""
    R = list(csv.DictReader(open(os.path.join(RES, "results_simulation_levels.csv"))))
    ours, base = [r for r in R if r["method"] == "PS-Follow"], [r for r in R if r["method"] != "PS-Follow"]
    levels = sorted({int(r["level"]) for r in ours})
    x = np.arange(len(levels))
    get = lambda case, q: [float(r[q]) for k in levels for r in ours if r["case"] == case and int(r["level"]) == k]
    med = lambda q: [float(np.median([float(r[q]) for r in ours if int(r["level"]) == k])) for k in levels]
    cases = [("delay 30", "Lag 30", "#8a8a8a"), ("delay 10", "Lag 10", AQUA), ("fast-changing delay", "Lag changes, 2 to 18", "#b089d6"),
             ("delay 5", "Lag 5", ORANGE), ("delay 2", "Lag 2", BLUE)]
    fig, axes = plt.subplots(2, 1, figsize=(3.35, 3.75))
    ax = axes[0]
    for case, name, color in cases:
        y = get(case, "f1")
        ax.plot(x, y, color=color, lw=1.4, marker="o", ms=3.4, mec="white", mew=0.6, label=name, zorder=3)
    ax.set_ylim(-0.05, 1.08); ax.set_yticks([0, 0.5, 1])
    ax.set_ylabel("$\\mathrm{F}_1$ of PS-Follow")
    ax.legend(loc="lower left", frameon=False, fontsize=6.4, handlelength=1.5, labelspacing=0.25, borderaxespad=0.2)
    ax.tick_params(labelbottom=False)
    ax = axes[1]
    full, alone = med("ms_with_test"), med("ms_searches_alone")
    ax.plot(x, full, color=INK, lw=1.4, marker="o", ms=3.4, mec="white", mew=0.6, zorder=3)
    ax.plot(x, alone, color=INK, lw=1.4, ls=(0, (2, 1.5)), marker="o", ms=3.4, mfc="white", mec=INK, mew=0.9, zorder=3)
    ax.text(x[1] + 0.12, full[1] * 1.12, "with the shift screen\non each pair", fontsize=6.4, va="bottom", ha="left", color=INK)
    ax.text(-0.22, 1.02, "the two searches alone (dotted)", fontsize=6.4, va="bottom", ha="left", color=INK)
    ref = {}
    for name, label in (("DTW following relation", "DTW at $k=1$"), ("windowed cross correlation", "XC at $k=1$")):
        ref[name] = float(np.median([float(r["ms_with_test"]) for r in base if r["method"] == name]))
        ax.axhline(ref[name], color=SOFT, lw=0.9, ls=(0, (5, 3)), zorder=2)
        ax.text(x[-1] + 0.28, ref[name] * 1.1, label, fontsize=6.4, va="bottom", ha="right", color=SOFT)
    ax.set_yscale("log"); ax.set_ylim(0.8, 420)
    ax.set_yticks([1, 10, 100]); ax.set_yticklabels(["1", "10", "100"]); ax.minorticks_off()
    ax.set_ylabel("Time per pair (ms)")
    ax.set_xlabel("Resolution level $k$ (time steps averaged into one)")
    for ax in axes:
        ax.set_xticks(x); ax.set_xticklabels([str(k) for k in levels]); ax.set_xlim(-0.3, len(levels) - 0.7)
        style(ax)
    fig.subplots_adjust(left=0.15, right=0.975, top=0.985, bottom=0.115, hspace=0.10)
    save(fig, "figure_resolution")
    f2, f5 = get("delay 2", "f1"), get("delay 5", "f1")
    print("   F1 at lag 2:", [round(v, 2) for v in f2], "| at lag 5:", [round(v, 2) for v in f5])
    print("   ms with the shift screen:", [round(v, 1) for v in full], "| searches alone:", [round(v, 1) for v in alone])
    print("   ms of DTW and XC at k = 1:", {k: round(v, 1) for k, v in ref.items()})
    print("   unrelated pairs, share of time steps with a direction:", [round(v, 2) for v in get("unrelated", "any_direction")])


if __name__ == "__main__":
    which = sys.argv[1:] or ["overview", "examples", "sweep", "yellowstone", "pvalue", "resolution"]
    for name in which:
        {"overview": overview, "examples": examples, "sweep": offset_sweep, "yellowstone": yellowstone, "pvalue": pvalue, "resolution": resolution}[name]()
