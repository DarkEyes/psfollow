"""The level k of rough resolution in simulation: F1 and time per pair of PS-Follow against k.
Usage, from this folder. No path needs editing.
  python3 run_simulation_levels.py           about three minutes on two cores. Writes ../results/results_simulation_levels.csv
  python3 run_simulation_levels.py summary
  python3 plot_simulation_levels.py          draws ../results/figure_levels_simulation.png (needs matplotlib)

Data: the files rough_*.csv.gz of ../data/simulation (4,000 steps, noise 1.0, maximum delay 30, 60 test pairs per case).
Level k: every k time steps are averaged into one, the maximum delay becomes 30 / k, and PS-Follow runs on the short series.
PS-Follow judges each pair alone, with h = delta and lambda = 1. Two times per pair are stored: with the test on the pair,
and for the two searches alone (this is the time per pair with a gate).
A second score uses one gate per case, from the 20 gate pairs of the case (the setting with the class known).
Baselines at the exact level only: the DTW following relation and windowed cross correlation, window 300, shift 30."""
import csv
import os
import sys
import time
from multiprocessing import Pool

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))          # the top folder of the repository
import numpy as np

OUT = os.path.join(HERE, "..", "results", "results_simulation_levels.csv")
LEVELS = [1, 2, 3, 5, 6, 10]
ON = {"position": dict(on=True), "shape": dict(on=True)}


def coarse(x, k):
    n = len(x) // k
    return np.ascontiguousarray(x[:n * k].reshape(n, k).mean(axis=1))


def counts(d):
    return np.array([np.sum(d > 0), np.sum(d < 0), d.size], dtype=float)


def prf(c):
    right, wrong, cells = c
    p = right / (right + wrong) if right + wrong > 0 else float("nan")
    r = right / cells
    return p, r, (2 * p * r / (p + r) if right > 0 else 0.0), (right + wrong) / cells


def run_case(args):
    from psfollow import ffr
    from psfollow import core as TR
    import run_simulation as RS
    m, index = args
    T, delta = int(m["length"]), int(m["delta"])
    data = RS.load(m["file"])
    test = data["test"]
    rows = []
    for k in LEVELS:
        d = delta // k
        seg = slice(150 // k, T // k - 150 // k)
        rs = np.random.default_rng(27500 + 10 * index + k)
        gate = TR.population_gate([(coarse(U, k), coarse(W, k)) for U, W in data["gate"]], d, TR.default_params(d, T // k), np.random.default_rng(28500 + 10 * index + k))
        c, cg, eq, sec, sec0, pd, pc = np.zeros(3), np.zeros(3), 0.0, 0.0, 0.0, 0, 0
        for U, W in test:
            Uk, Wk = coarse(U, k), coarse(W, k)
            t = time.perf_counter()
            a = TR.analyze(Uk, Wk, d, rs, distance_test=True)
            sec += time.perf_counter() - t
            t = time.perf_counter()
            TR.analyze(Uk, Wk, d, None, gate=ON)
            sec0 += time.perf_counter() - t
            w = a["windows"]
            c += counts(w["direction"][seg]); eq += float(np.mean(w["equivalent"][seg]))
            cg += counts(TR.report_windows(a, 10 * d, d, TR.SIGMA, gate=gate)["direction"][seg])
            pd += a["position"]["p_value"] <= 0.05; pc += a["shape"]["p_value"] <= 0.05
        p, r, f, anyd = prf(c)
        pg, rg, fg, anyg = prf(cg)
        n = len(test)
        rows.append(dict(case=m["case"], true_direction=m["true_direction"], method="PS-Follow", level=k, delta=d, precision=p, recall=r, f1=f, any_direction=anyd, equivalent=eq / n,
                         ms_with_test=1000 * sec / n, ms_searches_alone=1000 * sec0 / n, distance_test_passes=pd / n, correlation_test_passes=pc / n,
                         f1_gate=fg, any_direction_gate=anyg, gate_distance_pass=gate["position"]["pass_rate"], gate_correlation_pass=gate["shape"]["pass_rate"]))
    seg = slice(150, T - 150)
    for name, fn in [("DTW following relation", lambda U, W: ffr.mflica_following(U, W, 10 * delta, delta)["direction"]),
                     ("windowed cross correlation", lambda U, W: np.sign(ffr.windowed_cross_correlation(U, W, delta, 10 * delta, delta)["delay"]))]:
        c, sec = np.zeros(3), 0.0
        for U, W in test:
            t = time.perf_counter(); dd = fn(U, W); sec += time.perf_counter() - t
            c += counts(dd[seg])
        p, r, f, anyd = prf(c)
        rows.append(dict(case=m["case"], true_direction=m["true_direction"], method=name, level=1, delta=delta, precision=p, recall=r, f1=f, any_direction=anyd, equivalent="",
                         ms_with_test=1000 * sec / len(test), ms_searches_alone="", distance_test_passes="", correlation_test_passes="",
                         f1_gate="", any_direction_gate="", gate_distance_pass="", gate_correlation_pass=""))
    return rows


def summary():
    R = list(csv.DictReader(open(OUT)))
    ours = [r for r in R if r["method"] == "PS-Follow"]
    print("F1 of PS-Follow (or the share of time steps with any direction) for k = " + ", ".join(str(k) for k in LEVELS) + " | DTW relation and cross correlation at k = 1")
    for c in dict.fromkeys(r["case"] for r in R):
        key = "any_direction" if next(r for r in R if r["case"] == c)["true_direction"] == "none" else "f1"
        base = " | ".join(f"{float(r[key]):.2f}" for r in R if r["case"] == c and r["method"] != "PS-Follow")
        print(f"   {c:20s} " + "  ".join(f"{float(r[key]):.2f}" for k in LEVELS for r in ours if r["case"] == c and int(r["level"]) == k) + f" | {base}")
    print("The same with one gate per case (class known), and the pass rates of the gate at k = 1 (distance, correlation)")
    for c in dict.fromkeys(r["case"] for r in R):
        key = "any_direction_gate" if next(r for r in R if r["case"] == c)["true_direction"] == "none" else "f1_gate"
        g = next(r for r in ours if r["case"] == c and int(r["level"]) == 1)
        print(f"   {c:20s} " + "  ".join(f"{float(r[key]):.2f}" for k in LEVELS for r in ours if r["case"] == c and int(r["level"]) == k) + f" | {float(g['gate_distance_pass']):.2f}, {float(g['gate_correlation_pass']):.2f}")
    med = lambda q, rows: float(np.median([float(r[q]) for r in rows]))
    print("   time with the test (ms)   " + "  ".join(f"{med('ms_with_test', [r for r in ours if int(r['level']) == k]):.1f}" for k in LEVELS))
    print("   time, searches alone (ms) " + "  ".join(f"{med('ms_searches_alone', [r for r in ours if int(r['level']) == k]):.1f}" for k in LEVELS))
    for name in ("DTW following relation", "windowed cross correlation"):
        print(f"   {name} at k = 1: {med('ms_with_test', [r for r in R if r['method'] == name]):.1f} ms")
    un = [r for r in ours if r["true_direction"] == "none"]
    print("   unrelated pairs, tests pass: distance " + ", ".join(f"{float(r['distance_test_passes']):.2f}" for r in un) + " | correlation " + ", ".join(f"{float(r['correlation_test_passes']):.2f}" for r in un))


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "summary":
        summary(); sys.exit()
    import run_simulation as RS
    man = [r for r in csv.DictReader(open(os.path.join(RS.DATA, "manifest.csv"))) if r["file"].startswith("rough_")]
    with Pool(os.cpu_count()) as pool:
        rows = [r for part in pool.map(run_case, [(m, i) for i, m in enumerate(man)], chunksize=1) for r in part]
    with open(OUT, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
    summary()
