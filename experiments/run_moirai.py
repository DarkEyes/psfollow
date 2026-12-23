"""The Moirai baseline (moirai_base.py) on the simulated pairs of Tables 1 and 2. One direction per pair.
Usage, from this folder. No path needs editing.
  python3 run_moirai.py                    the base model on 10 test pairs of every case, spread over the noise levels, no time limit
  python3 run_moirai.py --pairs 60         all 60 test pairs of every case
  python3 run_moirai.py --model moirai-1.0-R-small
  python3 run_moirai.py --budget 150       stop after about 150 seconds. Start again to continue.
  python3 run_moirai.py --limit 2          stop after 2 pairs (a quick check)
  python3 run_moirai.py --summary          the table from the result file
The run skips the pairs that are in the result file. Hence, a larger --pairs later only adds the missing pairs.
Needs: numpy, pandas, scipy, torch, and uni2ts (pip install torch uni2ts), and the model folders in ../models.
Reads ../data/simulation. Writes ../results/results_moirai_sim.csv, one row per pair and model.
If the environment variable PSFOLLOW_RESULTS names a folder, the result file goes there (used on Colab)."""
import argparse
import csv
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

DATA = os.path.join(HERE, "..", "data", "simulation")
OUT = os.path.join(os.environ.get("PSFOLLOW_RESULTS") or os.path.join(HERE, "..", "results"), "results_moirai_sim.csv")
FIELDS = ["model", "file", "case", "true_direction", "pair", "direction", "gain_fwd", "p_fwd", "gain_rev", "p_rev", "seconds"]


def summary():
    if not os.path.exists(OUT):
        print("no results yet"); return
    R = pd.read_csv(OUT)
    for model, M in R.groupby("model"):
        print(f"== {model}: {len(M)} pairs")
        for case, C in M.groupby("case", sort=False):
            print(f"   {case:28s} true: {C['true_direction'].iloc[0]:12s} | {len(C):2d} pairs | y follows x {np.mean(C['direction'] == 1):.2f}, "
                  f"x follows y {np.mean(C['direction'] == -1):.2f}, none {np.mean(C['direction'] == 0):.2f} | {C['seconds'].mean():.1f} s per pair")
        pos = M[M["true_direction"] == "y follows x"]
        right, calls = int(np.sum(pos["direction"] == 1)), int(np.sum(M["direction"] != 0))
        p, r = (right / calls if calls else float("nan")), right / max(len(pos), 1)
        print(f"   over pairs: precision {p:.2f}, recall {r:.2f}, F1 {(2 * p * r / (p + r) if right else 0.0):.2f} ({right} right of {calls} calls, {len(pos)} pairs with a true direction)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="moirai-1.0-R-base")
    ap.add_argument("--pairs", type=int, default=10)
    ap.add_argument("--budget", type=float, default=0.0)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--summary", action="store_true")
    a = ap.parse_args()
    if a.summary:
        summary(); sys.exit()
    t_start = time.time()
    man = pd.read_csv(os.path.join(DATA, "manifest.csv"))
    man = man[man["file"].str.startswith("table1_")]
    done = set()
    if os.path.exists(OUT):
        done = {(r["model"], r["file"], r["pair"]) for r in csv.DictReader(open(OUT))}
    order = [j + 20 * b for j in range(20) for b in range(3)][:a.pairs]        # test pairs 0-19, 20-39, and 40-59 have the noise levels 1, 2, and 3
    todo = [(k, m) for k in order for _, m in man.iterrows() if (a.model, m["file"], f"test_{k:02d}") not in done]
    if not todo:
        print("all done"); sys.exit()
    from baselines import moirai_base as MB
    module = MB.load(a.model)
    new = not os.path.exists(OUT)
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    cache, n = {}, 0
    with open(OUT, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        if new:
            w.writeheader()
        for k, m in todo:
            if (a.budget and time.time() - t_start > a.budget) or (a.limit and n >= a.limit):
                break
            if m["file"] not in cache:
                d = pd.read_csv(os.path.join(DATA, m["file"]))
                cache[m["file"]] = {p: g[["x", "y"]].to_numpy() for p, g in d[d["role"] == "test"].groupby("pair")}
            xy = cache[m["file"]][f"test_{k:02d}"]
            t = time.time()
            r = MB.analyze(xy[:, 0], xy[:, 1], int(m["delta"]), module)
            w.writerow(dict(model=a.model, file=m["file"], case=m["case"], true_direction=m["true_direction"], pair=f"test_{k:02d}", direction=r["direction"],
                            gain_fwd=round(r["fwd"]["rel_gain"], 4), p_fwd=round(r["fwd"]["p"], 4), gain_rev=round(r["rev"]["rel_gain"], 4),
                            p_rev=round(r["rev"]["p"], 4), seconds=round(time.time() - t, 1)))
            f.flush(); n += 1
    print(f"{n} pairs added, {len(todo) - n} left")
