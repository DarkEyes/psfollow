"""Example on real data: PS-Follow on one pair of baboons.
Usage, from the top folder of the repository:  python3 examples/baboons.py
Needs numpy. With matplotlib, the script also draws docs/figures/baboons_id1_id6.png.

The data comes with the package: one event of group movement of 16 wild baboons, with one position per second
(Strandburg-Peshkin, Farine, Couzin, and Crofoot, 2015). In steps 200 to 300 of the event, the others follow ID 1
(Amornbunchornvej et al., 2018, Figure 6). The example takes ID 1 and ID 6."""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
import numpy as np
import psfollow

data = psfollow.load_baboons()
S, ids = data["positions"], data["ids"]          # S has the shape (16, 600, 2)
U = S[ids.index(1)]                              # ID 1, shape (600, 2)
W = S[ids.index(6)]                              # ID 6, shape (600, 2)

delta = 45                                       # the maximum delay, in time steps (here seconds)
rng = np.random.default_rng(1)
res = psfollow.analyze(U, W, delta=delta, rng=rng, distance_test=True)

print("whole event")
print("  outcome :", res["outcome"])
print("  relation:", res["relation"])
print("  p-values: distance search", res["position"]["p_value"], "| correlation search", res["shape"]["p_value"])

steps = slice(199, 300)                          # steps 200 to 300 of the event
w = res["windows"]
print("steps 200 to 300")
print("  share of time steps where ID 6 follows ID 1:", float(np.mean(w["direction"][steps] > 0)))
print("  share of time steps reported as position   :", float(np.mean(w["relation"][steps] == 1)))
print("  median delay in seconds                    :", float(np.nanmedian(res["delay"][steps])))

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
except ImportError:
    sys.exit(0)

t = np.arange(1, len(U) + 1)[steps]
u, v = U[steps, 0], W[steps, 0]
ink, soft, grid = "#191919", "#666666", "#e6e6e6"
fig, ax = plt.subplots(figsize=(7.6, 3.8), dpi=160)
ax.plot(t, u, color="#257de0", lw=2)
ax.plot(t, v, color="#f47230", lw=2)
ax.text(t[-1] + 1.5, u[-1], "ID 1 (leader)", color=ink, va="center", fontsize=10)
ax.text(t[-1] + 1.5, v[-1], "ID 6 (follower)", color=ink, va="center", fontsize=10)
level = 0.0                                      # one position, to show the time gap
ta, tb = t[np.argmax(u >= level)], t[np.argmax(v >= level)]
ax.annotate("", xy=(tb, level), xytext=(ta, level), arrowprops=dict(arrowstyle="<->", color=soft, lw=1))
ax.text(ta - 1.5, level + 4, f"ID 6 reaches this position\n{tb - ta} seconds later", color=soft, ha="right", va="bottom", fontsize=9)
ax.set_xlim(t[0], t[-1] + 26)
ax.set_xticks(np.arange(200, 301, 20))
ax.set_xlabel("Time step (seconds)", color=soft)
ax.set_ylabel("Position, first dimension", color=soft)
ax.set_title("ID 6 follows ID 1 in steps 200 to 300 of the event", color=ink, fontsize=11, loc="left")
ax.grid(axis="y", color=grid, lw=0.8)
ax.set_axisbelow(True)
ax.tick_params(colors=soft, length=0)
for side in ("top", "right", "left"):
    ax.spines[side].set_visible(False)
ax.spines["bottom"].set_color(grid)
fig.tight_layout()
out = os.path.join(HERE, "..", "docs", "figures", "baboons_id1_id6.png")
os.makedirs(os.path.dirname(out), exist_ok=True)
fig.savefig(out)
print("figure:", os.path.normpath(out))
