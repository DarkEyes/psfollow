"""Example on simulated data: a mirrored follower.
Usage, from the top folder of the repository:  python3 examples/mirrored.py
Needs numpy. With matplotlib, the script also draws docs/figures/mirrored_follower.png.

W does the opposite of U after 10 time steps, with another scale and another level: W(t) = -2 U(t - 10) + 5 + noise."""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
import numpy as np
import psfollow

rng = np.random.default_rng(1)
T, d = 2000, 10
X = np.convolve(rng.standard_normal(T + d + 14), np.ones(15) / 15, mode="valid")   # a smooth random series
U = X[d:]                                              # the leader
W = -2 * X[:T] + 5 + 0.05 * rng.standard_normal(T)     # W(t) = -2 U(t - 10) + 5 + noise

res = psfollow.analyze(U, W, delta=20, rng=rng, distance_test=True)
print("outcome :", res["outcome"])
print("relation:", res["relation"])
print("detail  :", res["detail"])
print("median delay in time steps:", float(np.nanmedian(res["delay"])))
print("scale and level:", res["shape"]["scale"], res["shape"]["level"])

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
except ImportError:
    sys.exit(0)

a, b = 280, 380                                  # the time steps of the plot
t = np.arange(a, b)
low = a + 10 + int(np.argmin(U[a + 10:b - 30]))   # the lowest point of U, away from the borders of the plot
ink, soft, grid = "#191919", "#666666", "#e6e6e6"
fig, ax = plt.subplots(2, 1, figsize=(7.6, 4.6), dpi=160, sharex=True)
for k, (series, color, name) in enumerate([(U, "#257de0", "U (leader)"), (W, "#f47230", "W (follower)")]):
    ax[k].plot(t, series[a:b], color=color, lw=2)
    ax[k].text(b + 1.5, series[b - 1], name, color=ink, va="center", fontsize=10)
    ax[k].grid(axis="y", color=grid, lw=0.8)
    ax[k].set_axisbelow(True)
    ax[k].tick_params(colors=soft, length=0)
    for side in ("top", "right", "left"):
        ax[k].spines[side].set_visible(False)
    ax[k].spines["bottom"].set_color(grid)
    ax[k].set_ylabel("Value", color=soft)
    ax[k].margins(y=0.25)
ax[0].axvline(low, color=soft, lw=1, ls="--")
ax[1].axvline(low + d, color=soft, lw=1, ls="--")
ax[0].plot([low], [U[low]], "o", color="#257de0", ms=8, mec="white", mew=2)
ax[1].plot([low + d], [W[low + d]], "o", color="#f47230", ms=8, mec="white", mew=2)
ax[0].text(low + 2, ax[0].get_ylim()[0], f"a valley of U at step {low}", color=soft, va="bottom", fontsize=9)
ax[1].text(low + d + 2, ax[1].get_ylim()[1], f"a peak of W at step {low + d}, {d} steps later", color=soft, va="top", fontsize=9)
ax[1].set_xlim(a, b + 17)
ax[1].set_xticks(np.arange(a, b + 1, 20))
ax[1].set_xlabel("Time step", color=soft)
ax[0].set_title("W mirrors U after 10 time steps: W(t) = -2 U(t - 10) + 5 + noise", color=ink, fontsize=11, loc="left")
fig.tight_layout()
out = os.path.join(HERE, "..", "docs", "figures", "mirrored_follower.png")
os.makedirs(os.path.dirname(out), exist_ok=True)
fig.savefig(out)
print("figure:", os.path.normpath(out))
