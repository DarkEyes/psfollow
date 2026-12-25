"""The VLTE baseline (vlte_pairs.R) on the simulated pairs of Tables 1 and 2. One direction per pair.
Usage, from this folder. No path needs editing.
  python3 run_vlte.py                  20 test pairs of every case, spread over the noise levels
  python3 run_vlte.py --pairs 60       all 60 test pairs of every case (about 17 seconds per pair)
  python3 run_vlte.py --summary        the table from the result file
The run skips the pairs that are in the result file. Hence, a larger --pairs later only adds the missing pairs.
Needs: Python with numpy and pandas, and R (the command Rscript) with the package VLTimeCausality. Without the package,
the R script uses the R files in vlte_src/, which need the packages dtw and RTransferEntropy.
Call per pair (our rule):
  y follows x   if VLTE says "x causes y" and does not say "y causes x"
  x follows y   the reverse
  both          the direction with the larger transfer entropy ratio. With equal ratios: none.
Reads ../data/simulation. Writes ../results/results_vlte_sim.csv, one row per pair."""
import argparse
import csv
import os
import subprocess
import sys
import tempfile

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "..", "data", "simulation")
OUT = os.path.join(HERE, "..", "results", "results_vlte_sim.csv")
FIELDS = ["file", "case", "true_direction", "pair", "vlte_fwd", "vlte_rev", "ratio_fwd", "ratio_rev", "direction", "seconds"]


def decide(fwd, rev, rf, rr):
    if not (fwd or rev):
        return 0
    if fwd != rev:
        return 1 if fwd else -1
    return 1 if rf > rr * (1 + 1e-9) else (-1 if rr > rf * (1 + 1e-9) else 0)


def summary():
    if not os.path.exists(OUT):
        print("no results yet"); return
    R = pd.read_csv(OUT)
    print(f"== VLTE: {len(R)} pairs")
    for case, C in R.groupby("case", sort=False):
        print(f"   {case:28s} true: {C['true_direction'].iloc[0]:12s} | {len(C):2d} pairs | y follows x {np.mean(C['direction'] == 1):.2f}, "
              f"x follows y {np.mean(C['direction'] == -1):.2f}, none {np.mean(C['direction'] == 0):.2f} | {C['seconds'].mean():.1f} s per pair")
    pos = R[R["true_direction"] == "y follows x"]
    right, calls = int(np.sum(pos["direction"] == 1)), int(np.sum(R["direction"] != 0))
    p, r = (right / calls if calls else float("nan")), right / max(len(pos), 1)
    print(f"   over pairs: precision {p:.2f}, recall {r:.2f}, F1 {(2 * p * r / (p + r) if right else 0.0):.2f} ({right} right of {calls} calls, {len(pos)} pairs with a true direction)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--pairs", type=int, default=20)
    ap.add_argument("--summary", action="store_true")
    a = ap.parse_args()
    if a.summary:
        summary(); sys.exit()
    man = pd.read_csv(os.path.join(DATA, "manifest.csv"))
    man = man[man["file"].str.startswith("table1_")]
    done = {(r["file"], r["pair"]) for r in csv.DictReader(open(OUT))} if os.path.exists(OUT) else set()
    order = [f"test_{j + 20 * b:02d}" for j in range(20) for b in range(3)][:a.pairs]      # test pairs 0-19, 20-39, 40-59 have the noise levels 1, 2, 3
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    for _, m in man.iterrows():
        need = [p for p in order if (m["file"], p) not in done]
        if not need:
            continue
        d = pd.read_csv(os.path.join(DATA, m["file"]))
        d = d[d["pair"].isin(need)][["pair", "x", "y"]]
        with tempfile.TemporaryDirectory() as tmp:
            src, res = os.path.join(tmp, "pairs.csv"), os.path.join(tmp, "out.csv")
            d.to_csv(src, index=False, float_format="%.17g")
            subprocess.run(["Rscript", os.path.join(HERE, "..", "baselines", "vlte_pairs.R"), src, str(int(m["delta"])), res], check=True, stdout=subprocess.DEVNULL)
            R = pd.read_csv(res)
        new = not os.path.exists(OUT)
        with open(OUT, "a", newline="") as f:
            w = csv.DictWriter(f, fieldnames=FIELDS)
            if new:
                w.writeheader()
            for _, r in R.iterrows():
                fwd, rev = r["fwd"] == 1, r["rev"] == 1
                w.writerow(dict(file=m["file"], case=m["case"], true_direction=m["true_direction"], pair=r["pair"], vlte_fwd=int(fwd), vlte_rev=int(rev),
                                ratio_fwd=r["ratio_fwd"], ratio_rev=r["ratio_rev"], direction=decide(fwd, rev, r["ratio_fwd"], r["ratio_rev"]), seconds=r["seconds"]))
        print(f"{m['case']}: {len(R)} pairs added", flush=True)
    print("all done")
