"""The Moirai baseline (moirai_base.py) on the real pairs with one dimension: the three single pairs and CAMELS.
Usage, from this folder. No path needs editing.
  python3 run_moirai_real.py                                 the base model, no time limit
  python3 run_moirai_real.py --model moirai-1.0-R-large
  python3 run_moirai_real.py --budget 150                    stop after about 150 seconds. Start again to continue.
  python3 run_moirai_real.py --limit 2                       stop after 2 pairs (a quick check)
  python3 run_moirai_real.py --summary                       the table from the result file
The run skips the pairs that are in the result file. The true answer is "y follows x" for the three single pairs and
for the 90 observed CAMELS pairs, and "none" for the 180 shifted CAMELS pairs.
Maximum delays as for the other methods: Yellowstone 96 steps, Potomac 48, gas furnace 6, CAMELS 45.
Reads ../data. Writes ../results/results_moirai_real.csv (or the folder in the environment variable PSFOLLOW_RESULTS)."""
import argparse
import csv
import datetime as dt
import glob
import gzip
import os
import sys
import time
import warnings

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))          # the top folder of the repository
warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd

DATA = os.path.join(HERE, "..", "data")
OUT = os.path.join(os.environ.get("PSFOLLOW_RESULTS") or os.path.join(HERE, "..", "results"), "results_moirai_real.csv")
FIELDS = ["model", "pair", "set", "true_direction", "delta", "direction", "gain_fwd", "p_fwd", "gain_rev", "p_rev", "seconds"]


def load_xy(path):
    a = pd.read_csv(path)
    return a["x"].to_numpy(float), a["y"].to_numpy(float)


def load_yellowstone():
    """The same steps as in run_real_shape.py: a grid of 15 minutes, and missing readings filled by linear interpolation."""
    t0, step = dt.datetime(2019, 4, 1), dt.timedelta(minutes=15)
    n = int((dt.datetime(2019, 11, 1) - t0) / step)
    S = {"06191500": np.full(n, np.nan), "06192500": np.full(n, np.nan)}
    for line in open(os.path.join(DATA, "yellowstone_usgs_2019.txt")):
        f = line.rstrip("\n").split("\t")
        if len(f) < 5 or f[0] != "USGS":
            continue
        k = int((dt.datetime.strptime(f[2], "%Y-%m-%d %H:%M") - t0) / step)
        try:
            S[f[1]][k] = float(f[4])
        except ValueError:
            pass
    for s in S:
        miss = np.isnan(S[s])
        S[s][miss] = np.interp(np.where(miss)[0], np.where(~miss)[0], S[s][~miss])
    return S["06191500"], S["06192500"]


def pairs():
    out = [("yellowstone", "single", "y follows x", 96, load_yellowstone),
           ("potomac", "single", "y follows x", 48, lambda: load_xy(os.path.join(DATA, "potomac.csv.gz"))),
           ("furnace", "single", "y follows x", 6, lambda: load_xy(os.path.join(DATA, "furnace.csv.gz")))]
    for f in sorted(glob.glob(os.path.join(DATA, "camels", "camels*_*.csv.gz"))):
        i = os.path.basename(f)[:-7]
        out.append((i, "camels", "y follows x" if i.split("_")[1] == "observed" else "none", 45, (lambda f=f: load_xy(f))))
    return out


def summary():
    if not os.path.exists(OUT):
        print("no results yet"); return
    R = pd.read_csv(OUT)
    for model, M in R.groupby("model"):
        print(f"== {model}: {len(M)} pairs")
        for _, r in M[M["set"] == "single"].iterrows():
            print(f"   {r['pair']:12s} direction {int(r['direction']):+d} | gain x to y {r['gain_fwd']:+.3f} (p {r['p_fwd']:.3f}), y to x {r['gain_rev']:+.3f} (p {r['p_rev']:.3f}) | {r['seconds']:.0f} s")
        Cm = M[M["set"] == "camels"]
        if len(Cm):
            pos, neg = Cm[Cm["true_direction"] == "y follows x"], Cm[Cm["true_direction"] == "none"]
            right, calls = int(np.sum(pos["direction"] == 1)), int(np.sum(Cm["direction"] != 0))
            p, r = (right / calls if calls else float("nan")), right / max(len(pos), 1)
            print(f"   CAMELS over pairs: precision {p:.2f}, recall {r:.2f}, F1 {(2 * p * r / (p + r) if right else 0.0):.2f} | related: right {right}, wrong {int(np.sum(pos['direction'] == -1))}, "
                  f"none {int(np.sum(pos['direction'] == 0))} of {len(pos)} | unrelated pairs with a call: {int(np.sum(neg['direction'] != 0))} of {len(neg)} | {Cm['seconds'].mean():.1f} s per pair")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="moirai-1.0-R-base")
    ap.add_argument("--budget", type=float, default=0.0)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--summary", action="store_true")
    a = ap.parse_args()
    if a.summary:
        summary(); sys.exit()
    t_start = time.time()
    done = {(r["model"], r["pair"]) for r in csv.DictReader(open(OUT))} if os.path.exists(OUT) else set()
    todo = [p for p in pairs() if (a.model, p[0]) not in done]
    if not todo:
        print("all done"); sys.exit()
    from baselines import moirai_base as MB
    module = MB.load(a.model)
    new = not os.path.exists(OUT)
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    n = 0
    with open(OUT, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        if new:
            w.writeheader()
        for name, kind, truth, delta, loader in todo:
            if (a.budget and time.time() - t_start > a.budget) or (a.limit and n >= a.limit):
                break
            U, W = loader()
            t = time.time()
            r = MB.analyze(U, W, delta, module)
            w.writerow(dict(model=a.model, pair=name, set=kind, true_direction=truth, delta=delta, direction=r["direction"], gain_fwd=round(r["fwd"]["rel_gain"], 4),
                            p_fwd=round(r["fwd"]["p"], 4), gain_rev=round(r["rev"]["rel_gain"], 4), p_rev=round(r["rev"]["p"], 4), seconds=round(time.time() - t, 1)))
            f.flush(); n += 1
    print(f"{n} pairs added, {len(todo) - n} left")
