"""The method AC (aligned correlation) of Gupta and Chatterjee (2026), Journal of Forecasting, on our data with one
dimension. Usage, from this folder. No path needs editing. Needs numpy, scipy, and a C compiler.
  python3 run_ac.py            the simulation, CAMELS, and the three real pairs (about 5 minutes on two cores).
                               Writes ../results/results_ac.csv
  python3 run_ac.py summary    the tables from the result file
Data: ../data (generate the simulated pairs first with generate_simulation.py).

The method is in baselines/ac.py and baselines/ac.c, written from the paper. It is for one dimension, so the fish and
the baboons are not run. It has no maximum delay and no test. Its memory grows with the square of the length: the
Yellowstone pair of 20,544 steps needs 3.4 GB.
  direction per time step: from the sign of its lag with the window rule of the other methods (window 10 delta, shift
            delta, threshold 0.5). This rule is ours, since the paper gives a lag and no decision.
  scores    the same cells, time steps, and call over pairs as for the other methods in run_simulation.py,
            run_real_shape.py, and run_camels.py"""
import csv
import os
import sys
from multiprocessing import Pool

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))          # the top folder of the repository
import numpy as np

OUT = os.path.join(HERE, "..", "results", "results_ac.csv")
FIELDS = ["data", "group", "true_direction", "pairs", "right", "wrong", "cells", "calls_right", "calls_wrong", "median_lag", "windows"]


def one(U, W, delta, seg=slice(None)):
    from baselines import ac
    r = ac.analyze(U, W, delta)
    d = r["direction"][seg]
    return np.array([1, np.sum(d > 0), np.sum(d < 0), d.size, np.mean(d > 0) >= 0.5, (np.mean(d < 0) >= 0.5) and not (np.mean(d > 0) >= 0.5)]), float(np.nanmedian(r["delay"][seg])), r["window"]


def row(data, group, truth, parts):
    c = np.sum([p[0] for p in parts], axis=0)
    ks = [p[2] for p in parts]
    return dict(data=data, group=group, true_direction=truth, pairs=int(c[0]), right=int(c[1]), wrong=int(c[2]), cells=int(c[3]), calls_right=int(c[4]), calls_wrong=int(c[5]),
                median_lag=float(np.median([p[1] for p in parts])), windows=" ".join(f"{k}:{ks.count(k)}" for k in sorted(set(ks))))


def sim_case(m):
    import run_simulation as RS
    delta, T = int(m["delta"]), int(m["length"])
    return row("simulation", m["case"], m["true_direction"], [one(U, W, delta, slice(150, T - 150)) for U, W in RS.load(m["file"])["test"]])


def camels_pair(i):
    import run_camels as C
    U, W = C.load(i)
    return i.split("_")[1], one(U, W, C.DELTA)


def prf(right, wrong, n):
    p = right / (right + wrong) if right + wrong else float("nan")
    r = right / n if n else float("nan")
    return p, r, (2 * p * r / (p + r) if right else 0.0)


def show(v):
    return ("no report" if v[0] != v[0] else f"{v[0]:.2f}") + f" / {v[1]:.2f} / {v[2]:.2f}"


def summary():
    R = list(csv.DictReader(open(OUT)))
    for r in R:
        for k in FIELDS[3:9]:
            r[k] = int(r[k])
    S = lambda rs, k: sum(r[k] for r in rs)
    sim = [r for r in R if r["data"] == "simulation"]
    P, N = [r for r in sim if r["true_direction"] != "none"], [r for r in sim if r["true_direction"] == "none"]
    print("== Simulation per case: over time steps (precision / recall / F1) | right calls (wrong calls) of 60 pairs | median lag | windows chosen")
    for r in sim:
        if r["true_direction"] != "none":
            print(f"   {r['group']:24s} {show(prf(r['right'], r['wrong'], r['cells']))} | {r['calls_right']}" + (f" ({r['calls_wrong']} wrong)" if r["calls_wrong"] else "") + f" | {float(r['median_lag']):.0f} | {r['windows']}")
        else:
            print(f"   {r['group']:24s} share with any direction {(r['right'] + r['wrong']) / r['cells']:.2f} | pairs with a call {r['calls_right'] + r['calls_wrong']} | {float(r['median_lag']):.0f} | {r['windows']}")
    avg = np.array([prf(r["right"], r["wrong"], r["cells"]) for r in P])
    print(f"   average of the cases with a direction: {show(tuple(np.nanmean(avg, axis=0)))} | average share on the cases with no direction: {np.mean([(r['right'] + r['wrong']) / r['cells'] for r in N]):.2f}")
    a = prf(S(P, "right"), S(P, "wrong") + S(N, "right") + S(N, "wrong"), S(P, "cells"))
    cr, calls = S(P, "calls_right"), S(sim, "calls_right") + S(sim, "calls_wrong")
    print(f"   all cases as one score over time steps: {show(a)} | calls over the {S(sim, 'pairs')} pairs: {show(prf(cr, calls - cr, S(P, 'pairs')))} ({cr} right of {calls} calls)")
    print("== Three real pairs (precision / recall / F1 over time steps, the call, and the median lag in steps)")
    for r in [r for r in R if r["data"] == "real pairs"]:
        if r["pairs"] == 0:
            print(f"   {r['group']:12s} not run (memory)")
        else:
            print(f"   {r['group']:12s} {show(prf(r['right'], r['wrong'], r['cells']))}, " + ("right" if r["calls_right"] else "wrong" if r["calls_wrong"] else "none") + f", {float(r['median_lag']):.0f}, window {r['windows']}")
    cam = [r for r in R if r["data"] == "camels"]
    if cam:
        rel, un = [r for r in cam if r["group"] == "related"], [r for r in cam if r["group"] != "related"]
        a = prf(S(rel, "right"), S(rel, "wrong") + S(un, "right") + S(un, "wrong"), S(rel, "cells"))
        cr = S(rel, "calls_right")
        b = prf(cr, S(rel, "calls_wrong") + S(un, "calls_right") + S(un, "calls_wrong"), S(rel, "pairs"))
        print("== CAMELS, 90 related and 180 unrelated pairs. Over time steps with the unrelated pairs as the negative class | calls over pairs")
        print(f"   {show(a)} | {show(b)} ({cr} right, {S(rel, 'calls_wrong')} wrong, {S(un, 'calls_right') + S(un, 'calls_wrong')} calls on unrelated pairs) | related pairs alone {show(prf(S(rel, 'right'), S(rel, 'wrong'), S(rel, 'cells')))}, median lag {float(rel[0]['median_lag']):.0f} days")


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "summary":
        summary(); sys.exit()
    import run_simulation as RS
    import run_camels as C
    import run_real_shape as R
    out = []
    with Pool(os.cpu_count()) as pool:
        out += pool.map(sim_case, RS.manifest(), chunksize=1)
        parts = pool.map(camels_pair, C.ids(), chunksize=4)
    out.append(row("camels", "related", "y follows x", [p for kind, p in parts if kind == "observed"]))
    out.append(row("camels", "unrelated", "none", [p for kind, p in parts if kind != "observed"]))
    Uy, Wy, _ = R.load_yellowstone()
    for name, U, W, delta in [("potomac",) + R.load_xy("potomac.csv.gz")[:2] + (48,), ("furnace",) + R.load_xy("furnace.csv.gz")[:2] + (6,), ("yellowstone", Uy, Wy, 96)]:
        try:
            out.append(row("real pairs", name, "y follows x", [one(U, W, delta)]))
        except MemoryError:
            out.append(dict(data="real pairs", group=name, true_direction="y follows x", pairs=0, right=0, wrong=0, cells=0, calls_right=0, calls_wrong=0, median_lag="", windows="not run (memory)"))
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS); w.writeheader(); w.writerows(out)
    summary()
