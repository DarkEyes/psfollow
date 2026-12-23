"""Simulation with two and three dimensions. PS-Follow against the baselines that take several dimensions.
Usage: python3 run_simulation_dims.py          (about ten minutes on two cores; writes ../results/results_simulation_dims.csv)
       python3 run_simulation_dims.py summary

Each pair has 4,000 time steps and D = 2 or 3 dimensions. Maximum delay 20, true delay 10, noise 0.5, 30 pairs per case.
Every dimension of U is white noise smoothed over 15 steps, with mean 0 and size 1.
Cases
  position and shape   W = U(t - 10) + noise, in every dimension
  shape, one mirror    W = a U(t - 10) + c + noise, with its own scale a and level c per dimension, and a = -1.5 in the
                       first dimension (a mirror in one dimension only). a = (-1.5, 2, 0.5), c = (3, -2, 5).
  position only        a trajectory: both series move on the same straight path in D dimensions at speed 1 per step, W is
                       10 steps later, and each series has its own small movements
  unrelated            independent series
Methods: PS-Follow (each pair judged alone; h = delta and lambda = 1), the DTW following
relation, windowed cross correlation with the window 10 delta, and PCMCI+ with vector-valued variables.
TOPS and VLTE are for one dimension and are not run.
The pairs are generated here with fixed seeds. They are not part of generate_simulation.py yet."""
import csv
import os
import sys
import warnings
from multiprocessing import Pool

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))          # the top folder of the repository
warnings.filterwarnings("ignore")
import numpy as np
from generate_simulation import smooth_noise, T, PAD

OUT = os.path.join(HERE, "..", "results", "results_simulation_dims.csv")
DELTA, NOISE, PAIRS = 20, 0.5, 30
CASES = ["position and shape", "shape, one mirror", "position only", "unrelated"]
SCALE, LEVEL = np.array([-1.5, 2.0, 0.5]), np.array([3.0, -2.0, 5.0])
STEP = ["psfollow", "dtw", "cross_corr"]
NAMES = {"psfollow": "PS-Follow", "dtw": "DTW relation", "cross_corr": "cross correlation", "pcmciplus": "PCMCI+"}


def make(case, D, rng):
    Uext = np.column_stack([smooth_noise(T + 2 * PAD, 15, rng) for _ in range(D)])
    U = Uext[PAD:PAD + T].copy()
    lag = Uext[PAD - 10:PAD - 10 + T]                         # U(t - 10)
    e = NOISE * rng.standard_normal((T, D))
    if case == "position and shape":
        W = lag + e
    elif case == "shape, one mirror":
        W = SCALE[:D] * lag + LEVEL[:D] + e
    elif case == "position only":
        path = np.arange(-10, T)[:, None] * np.ones(D) / np.sqrt(D)          # speed 1 per step along the diagonal
        U = path[10:] + np.column_stack([smooth_noise(T, 15, rng) for _ in range(D)])
        W = path[:T] + np.column_stack([smooth_noise(T, 15, rng) for _ in range(D)]) + e
    elif case == "unrelated":
        W = np.column_stack([smooth_noise(T, 15, rng) for _ in range(D)]) + e
    return np.ascontiguousarray(U), np.ascontiguousarray(W)


def call(d):
    return 1 if np.mean(d > 0) >= 0.5 else (-1 if np.mean(d < 0) >= 0.5 else 0)


def run_case(args):
    from psfollow import ffr
    from psfollow import core as TR
    from baselines import pcmci_base
    D, case = args
    i = CASES.index(case)
    rng, rs = np.random.default_rng(41000 + 100 * D + i), np.random.default_rng(42000 + 100 * D + i)
    seg = slice(150, T - 150)
    rows = []
    for k in range(PAIRS):
        U, W = make(case, D, rng)
        a = TR.analyze(U, W, DELTA, rs, distance_test=True)
        dirs = {"psfollow": a["windows"]["direction"], "dtw": ffr.mflica_following(U, W, 10 * DELTA, DELTA)["direction"],
                "cross_corr": np.sign(ffr.windowed_cross_correlation(U, W, DELTA, 10 * DELTA, DELTA)["delay"])}
        pc = pcmci_base.analyze_plus(U, W, DELTA)
        w = a["windows"]
        row = dict(dimensions=D, case=case, true_direction="none" if case == "unrelated" else "y follows x", pair=k, pcmciplus_call=pc["direction"], pcmciplus_delay=pc["delay"],
                   position_steps=float(np.mean((w["relation"][seg] == 1) & (w["direction"][seg] != 0))), shape_steps=float(np.mean((w["relation"][seg] == 2) & (w["direction"][seg] != 0))),
                   signs=" ".join(f"{s:+.0f}" for s in np.ravel(a["signs"])))
        for name, d in dirs.items():
            d = np.asarray(d, float)[seg]
            row[f"{name}_right"], row[f"{name}_wrong"], row[f"{name}_cells"], row[f"{name}_call"] = int(np.sum(d > 0)), int(np.sum(d < 0)), d.size, call(d)
        rows.append(row)
    return rows


def prf(right, wrong, n):
    p = right / (right + wrong) if right + wrong else float("nan")
    r = right / n
    return f"{'no report' if p != p else format(p, '.2f')} / {r:.2f} / {(2 * p * r / (p + r) if right else 0.0):.2f}"


def summary():
    R = list(csv.DictReader(open(OUT)))
    S = lambda rows, k: sum(int(r[k]) for r in rows)
    for D in sorted({r["dimensions"] for r in R}):
        print(f"== {D} dimensions. Over time steps: precision / recall / F1, or the share of time steps with any direction. Then the calls over {PAIRS} pairs.")
        for c in CASES:
            rows = [r for r in R if r["dimensions"] == D and r["case"] == c]
            line = f"   {c:20s}"
            for m in STEP:
                line += f" | {NAMES[m]} " + (prf(S(rows, m + "_right"), S(rows, m + "_wrong"), S(rows, m + "_cells")) if c != "unrelated" else f"{(S(rows, m + '_right') + S(rows, m + '_wrong')) / S(rows, m + '_cells'):.2f}")
            print(line)
            line = f"   {'':20s}"
            for m in STEP + ["pcmciplus"]:
                right, wrong = sum(int(r[m + "_call"]) == 1 for r in rows), sum(int(r[m + "_call"]) == -1 for r in rows)
                line += f" | {NAMES[m]} " + (f"{right} right" + (f", {wrong} wrong" if wrong else "") if c != "unrelated" else f"{right + wrong} calls")
            print(line + f" | PS-Follow reports position on {np.mean([float(r['position_steps']) for r in rows]):.2f} and shape on {np.mean([float(r['shape_steps']) for r in rows]):.2f} of the time steps; signs {rows[0]['signs']}")
        rows = [r for r in R if r["dimensions"] == D]
        P = [r for r in rows if r["true_direction"] != "none"]
        for m in STEP + ["pcmciplus"]:
            right, calls = sum(int(r[m + "_call"]) == 1 for r in P), sum(int(r[m + "_call"]) != 0 for r in rows)
            p, rc = (right / calls if calls else float("nan")), right / len(P)
            print(f"   over pairs, {NAMES[m]:17s} {p:.2f} / {rc:.2f} / {(2 * p * rc / (p + rc) if right else 0.0):.2f}")


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "summary":
        summary(); sys.exit()
    jobs = [(D, case) for D in (2, 3) for case in CASES]
    with Pool(os.cpu_count()) as pool:
        rows = [r for part in pool.map(run_case, jobs, chunksize=1) for r in part]
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
    summary()
