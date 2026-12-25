"""The baseline FOL of Li, Wu, and Crofoot (2013), "Mining Following Relationships in Movement Data", on all our data.
Usage, from this folder. No path needs editing. Needs numpy and scipy.
  python3 run_fol.py            all data (a few minutes on two cores). Writes ../results/results_fol.csv
  python3 run_fol.py summary    the tables from the result file
Data: ../data (generate the simulated pairs first with generate_simulation.py).

The method is in baselines/fol.py, written from the paper. It needs a distance threshold dmax and a maximum lag lmax.
  lmax      the maximum delay delta of each dataset, the same value as for every other method
  dmax      the paper gives no rule for data without a known interaction range. We set dmax per pair without units, as
            a quantile of all distances between the two series inside the lag range: 5%, 10%, 25%, 50%, 75%, and
            infinity (every time step is valid). The summary shows every level and names the best level per dataset,
            which favors the baseline.
  versions  FOL-2 (with the reverse test, the version that the authors use) and FOL-1
  direction per time step: 1 if the time step is inside a following interval of "W follows U" only, -1 if inside an
            interval of "U follows W" only, and 0 otherwise (ours; the paper gives intervals for one role)
  scores    the same cells, time steps, and call over pairs as for the other methods in run_simulation.py,
            run_simulation_dims.py, run_fish.py, run_real_shape.py, and run_camels.py"""
import csv
import glob
import os
import sys
from multiprocessing import Pool

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))          # the top folder of the repository
import numpy as np

OUT = os.path.join(HERE, "..", "results", "results_fol.csv")
LEVELS = [0.05, 0.10, 0.25, 0.50, 0.75, 1.0]
NAME = {0.05: "5%", 0.10: "10%", 0.25: "25%", 0.50: "50%", 0.75: "75%", 1.0: "infinity"}
FIELDS = ["data", "group", "true_direction", "level", "version", "pairs", "right", "wrong", "cells", "calls_right", "calls_wrong"]


def directions(U, W, lmax):
    """The direction per time step for every dmax level and both versions: {(level, version): array}."""
    from baselines import fol
    a, b = fol.lags(W, U, lmax, True), fol.lags(U, W, lmax)
    cache = ((a[:2], b), (b, a[:2]))
    out = {}
    for q in LEVELS:
        dmax = np.inf if q >= 1 else float(np.quantile(a[2], q))
        for v in (2, 1):
            out[(q, v)] = fol.direction(U, W, dmax, lmax, v, cache)
    return out


def add(acc, key, d):
    c = acc.setdefault(key, np.zeros(6))
    r, w = np.sum(d > 0), np.sum(d < 0)
    c += [1, r, w, d.size, np.mean(d > 0) >= 0.5, (np.mean(d < 0) >= 0.5) and not (np.mean(d > 0) >= 0.5)]


def rows(data, group, truth, acc):
    return [dict(data=data, group=group, true_direction=truth, level=q, version=v, pairs=int(c[0]), right=int(c[1]), wrong=int(c[2]), cells=int(c[3]),
                 calls_right=int(c[4]), calls_wrong=int(c[5])) for (q, v), c in acc.items()]


def sim_case(m):
    import run_simulation as RS
    delta, T = int(m["delta"]), int(m["length"])
    seg, acc = slice(150, T - 150), {}
    for U, W in RS.load(m["file"])["test"]:
        for key, d in directions(U, W, delta).items():
            add(acc, key, d[seg])
    return rows("simulation", m["case"], m["true_direction"], acc)


def dims_case(args):
    import generate_simulation as G
    D, case = args
    seg, acc = slice(150, G.T - 150), {}
    for U, W in G.load_dims(os.path.join(HERE, "..", "data", "simulation"), D, case):
        for key, d in directions(U, W, 20).items():
            add(acc, key, d[seg])
    return rows("several dimensions", f"{D} dimensions, {case}", "none" if case == "unrelated" else "y follows x", acc)


def fish_trial(path):
    import run_fish as F
    S, pairs = F.load_trial(path, 1)
    acc = {}
    for u, w in pairs:
        for key, d in directions(S[u], S[w], 30).items():
            add(acc, key, d)
    return rows("fish", f"trial {F.trial_id(path):02d}", "y follows x", acc)


def baboons():
    from psfollow import load_baboons
    B = load_baboons()
    S, ids = B["positions"], B["ids"]
    out = []
    for name, lead, a, b in [("others follow ID 3, steps 1-100", ids.index(3), 0, 100), ("others follow ID 1, steps 200-300", ids.index(1), 199, 300)]:
        acc = {}
        for w in range(len(S)):
            if w != lead:
                for key, d in directions(S[lead], S[w], 9).items():
                    add(acc, key, d[a:b])
        out += rows("baboons", name, "y follows x", acc)
    return out


def real_pairs():
    import run_real_shape as R
    Uy, Wy, _ = R.load_yellowstone()
    out = []
    for name, U, W, delta in [("yellowstone", Uy, Wy, 96), ("potomac",) + R.load_xy("potomac.csv.gz")[:2] + (48,), ("furnace",) + R.load_xy("furnace.csv.gz")[:2] + (6,)]:
        acc = {}
        for key, d in directions(U, W, delta).items():
            add(acc, key, d)
        out += rows("real pairs", name, "y follows x", acc)
    return out


def camels_pair(i):
    import run_camels as C
    U, W = C.load(i)
    return i.split("_")[1], directions(U, W, C.DELTA)


def prf(right, wrong, n):
    p = right / (right + wrong) if right + wrong else float("nan")
    r = right / n if n else float("nan")
    return p, r, (2 * p * r / (p + r) if right else 0.0)


def show(v):
    return ("no report" if v[0] != v[0] else f"{v[0]:.2f}") + f" / {v[1]:.2f} / {v[2]:.2f}"


def summary():
    R = list(csv.DictReader(open(OUT)))
    for r in R:
        r["level"] = float(r["level"])
        for k in FIELDS[5:]:
            r[k] = int(r[k])
    sel = lambda data, q, v: [r for r in R if r["data"] == data and r["level"] == q and r["version"] == str(v)]
    S = lambda rs, k: sum(r[k] for r in rs)
    for v in (2, 1):
        print(f"\n################ FOL-{v}" + (" (the version that the authors use)" if v == 2 else ""))
        print("== Simulation. Over time steps with the cases with no direction as the negative class | calls over the 840 pairs (precision / recall / F1)")
        for q in LEVELS:
            rs = sel("simulation", q, v)
            P, N = [r for r in rs if r["true_direction"] != "none"], [r for r in rs if r["true_direction"] == "none"]
            a = prf(S(P, "right"), S(P, "wrong") + S(N, "right") + S(N, "wrong"), S(P, "cells"))
            cr, calls = S(P, "calls_right"), S(rs, "calls_right") + S(rs, "calls_wrong")
            b = prf(cr, calls - cr, S(P, "pairs"))
            print(f"   dmax {NAME[q]:8s} {show(a)} | {show(b)} ({cr} right of {calls} calls) | share with any direction on the cases with no direction {(S(N, 'right') + S(N, 'wrong')) / S(N, 'cells'):.2f}")
        best = max(LEVELS, key=lambda q: prf(S([r for r in sel("simulation", q, v) if r["true_direction"] != "none"], "right"),
                   S(sel("simulation", q, v), "wrong") + S([r for r in sel("simulation", q, v) if r["true_direction"] == "none"], "right"),
                   S([r for r in sel("simulation", q, v) if r["true_direction"] != "none"], "cells"))[2])
        print(f"== Simulation per case at the best level, dmax {NAME[best]}: over time steps (precision / recall / F1) and right calls (wrong calls) of the pairs")
        for r in sel("simulation", best, v):
            if r["true_direction"] != "none":
                print(f"   {r['group']:24s} {show(prf(r['right'], r['wrong'], r['cells']))} | {r['calls_right']}" + (f" ({r['calls_wrong']} wrong)" if r["calls_wrong"] else ""))
            else:
                print(f"   {r['group']:24s} share with any direction {(r['right'] + r['wrong']) / r['cells']:.2f} | pairs with a call {r['calls_right'] + r['calls_wrong']}")
        print("== Simulation with two and three dimensions (precision / recall / F1 over time steps | right calls (wrong calls) of 30 pairs)")
        for q in LEVELS:
            print(f"   dmax {NAME[q]:8s} " + " || ".join(
                (f"{r['group']}: {show(prf(r['right'], r['wrong'], r['cells']))} | {r['calls_right']}" + (f" ({r['calls_wrong']} wrong)" if r["calls_wrong"] else "")) if r["true_direction"] != "none"
                else f"{r['group']}: any direction {(r['right'] + r['wrong']) / r['cells']:.2f} | {r['calls_right'] + r['calls_wrong']} calls" for r in sel("several dimensions", q, v)))
        print("== Fish, 24 trials. Median over the trials (precision / recall / F1) | calls over all pairs")
        for q in LEVELS:
            rs = sel("fish", q, v)
            T = np.array([prf(r["right"], r["wrong"], r["cells"]) for r in rs])
            cr, cw = S(rs, "calls_right"), S(rs, "calls_wrong")
            print(f"   dmax {NAME[q]:8s} {show(np.nanmedian(T, axis=0))} | {show(prf(cr, cw, S(rs, 'pairs')))}")
        print("== Baboons (precision / recall / F1 over time steps | calls over the 15 pairs)")
        for q in LEVELS:
            print(f"   dmax {NAME[q]:8s} " + " || ".join(f"{r['group']}: {show(prf(r['right'], r['wrong'], r['cells']))} | {show(prf(r['calls_right'], r['calls_wrong'], r['pairs']))}" for r in sel("baboons", q, v)))
        print("== Three real pairs (precision / recall / F1 over time steps, and the call)")
        for q in LEVELS:
            print(f"   dmax {NAME[q]:8s} " + " || ".join(f"{r['group']}: {show(prf(r['right'], r['wrong'], r['cells']))}, " + ("right" if r["calls_right"] else "wrong" if r["calls_wrong"] else "none") for r in sel("real pairs", q, v)))
        print("== CAMELS, 90 related and 180 unrelated pairs. Over time steps with the unrelated pairs as the negative class | calls over pairs")
        for q in LEVELS:
            rs = sel("camels", q, v)
            rel, un = [r for r in rs if r["group"] == "related"], [r for r in rs if r["group"] != "related"]
            a = prf(S(rel, "right"), S(rel, "wrong") + S(un, "right") + S(un, "wrong"), S(rel, "cells"))
            cr = S(rel, "calls_right")
            b = prf(cr, S(rel, "calls_wrong") + S(un, "calls_right") + S(un, "calls_wrong"), S(rel, "pairs"))
            print(f"   dmax {NAME[q]:8s} {show(a)} | {show(b)} ({cr} right, {S(rel, 'calls_wrong')} wrong, {S(un, 'calls_right') + S(un, 'calls_wrong')} calls on unrelated pairs)")


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "summary":
        summary(); sys.exit()
    import run_simulation as RS
    import run_fish as F
    import run_camels as C
    import generate_simulation as G
    out = []
    with Pool(os.cpu_count()) as pool:
        for part in pool.map(sim_case, RS.manifest(), chunksize=1):
            out += part
        for part in pool.map(dims_case, [(D, case) for D in G.DIMS for case in G.DIM_CASES], chunksize=1):
            out += part
        for part in pool.map(fish_trial, sorted(glob.glob(os.path.join(F.DATA, "fish", "TrajectoryXY*.mat")), key=F.trial_id), chunksize=1):
            out += part
        acc = {}
        for kind, D in pool.map(camels_pair, C.ids(), chunksize=4):
            for key, d in D.items():
                add(acc.setdefault("related" if kind == "observed" else "unrelated", {}), key, d)
        for kind, a in acc.items():
            out += rows("camels", kind, "y follows x" if kind == "related" else "none", a)
    out += baboons() + real_pairs()
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS); w.writeheader(); w.writerows(out)
    summary()
