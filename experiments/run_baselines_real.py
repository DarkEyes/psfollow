"""The three real pairs with three more baselines (TOPS, PCMCI, and PCMCI+), and one call per pair for every method.
Usage: python3 run_baselines_real.py        (about two minutes; needs numpy, scipy, tigramite, and a C compiler)
       No path needs editing. The script reads ../data and writes ../results/results_baselines_real.csv.

The pairs, the maximum delays, and the settings of PS-Follow, the DTW following relation, and cross correlation are
those of run_real_shape.py. The true answer is "W follows U" for every pair.
  TOPS    tops.py, window 10 delta, shift delta, second test of the paper only. Two scales: "zscore" and "rms".
  PCMCI   pcmci_base.py, lags 1 to delta. One direction and one lag per pair. PCMCI+ also tests lag 0.
  call    for a method with a direction per time step: "W follows U" if this direction covers at least half of the
          time steps, "U follows W" likewise, and "none" otherwise."""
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
from psfollow import ffr
from psfollow import core as TR
from baselines import tops
from baselines import pcmci_base
import run_real_shape as R

NAMES = {1: "W follows U (right)", -1: "U follows W (wrong)", 0: "none"}


def call(d):
    return 1 if np.mean(d > 0) >= 0.5 else (-1 if np.mean(d < 0) >= 0.5 else 0)


if __name__ == "__main__":
    Uy, Wy, _ = R.load_yellowstone()
    pairs = [("yellowstone", Uy, Wy, 96), ("potomac",) + R.load_xy("potomac.csv.gz")[:2] + (48,), ("furnace",) + R.load_xy("furnace.csv.gz")[:2] + (6,)]
    rows = []
    for n, (name, U, W, delta) in enumerate(pairs):
        win, shift = 10 * delta, delta
        a = TR.analyze(U, W, delta, np.random.default_rng(2301 + n), win=win, shift=shift, distance_test=True)
        D = {"PS-Follow": a["windows"]["direction"],
             "DTW following relation": ffr.mflica_following(U, W, win, shift, band_frac=delta / win)["direction"],
             "windowed cross correlation": np.sign(ffr.windowed_cross_correlation(U, W, delta, win, shift)["delay"])}
        sec = {}
        for label, sc in [("TOPS", "zscore"), ("TOPS, scale rms", "rms")]:
            t = time.perf_counter()
            r = tops.analyze(U, W, delta, None, win=win, shift=shift, scale=sc, n_shuffle=0)
            sec[label] = time.perf_counter() - t
            D[label] = r["direction"]
            if sc == "zscore":
                med = float(np.median(r["delay"]))
        print(f"== {name}: {len(U)} steps, delta {delta}")
        for m, d in D.items():
            d = np.asarray(d, float)
            p, rc, f = R.prf(d)
            rows.append(dict(pair=name, method=m, precision=p, recall=rc, f1=f, call=call(d), delay=med if m == "TOPS" else "", seconds=sec.get(m, "")))
            print(f"   {m:27s} precision {p:.2f}  recall {rc:.2f}  F1 {f:.2f} | call: {NAMES[call(d)]}" + (f" | median delay {med:.1f} steps, {sec[m]:.2f} s" if m == "TOPS" else ""))
        t = time.perf_counter()
        pc = pcmci_base.analyze(U, W, delta)
        s = time.perf_counter() - t
        rows.append(dict(pair=name, method="PCMCI", precision="", recall="", f1="", call=pc["direction"], delay=pc["delay"], seconds=s))
        print(f"   {'PCMCI':27s} call: {NAMES[pc['direction']]} | lag {pc['delay']} steps | links U to W: {pc['fwd']}, W to U: {pc['rev']} | {s:.1f} s")
        t = time.perf_counter()
        pc = pcmci_base.analyze_plus(U, W, delta)
        s = time.perf_counter() - t
        rows.append(dict(pair=name, method="PCMCI+", precision="", recall="", f1="", call=pc["direction"], delay=pc["delay"], seconds=s))
        print(f"   {'PCMCI+':27s} call: {NAMES[pc['direction']]} | lag {pc['delay']} steps | links U to W: {pc['fwd']}, W to U: {pc['rev']}, lag 0: '{pc['lag0']}' | {s:.1f} s")
    os.makedirs(R.OUT, exist_ok=True)
    with open(os.path.join(R.OUT, "results_baselines_real.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
