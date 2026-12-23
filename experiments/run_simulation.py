"""All methods on the simulated pairs of Tables 1 and 2, read from the files in ../data/simulation.
Usage, from this folder. No path needs editing.
  python3 generate_simulation.py     first, if the files are not there (it also checks them)
  python3 run_simulation.py          about ten minutes on two cores. Writes ../results/results_simulation_pairs.csv
  python3 run_simulation.py summary  the tables from the result file
Needs: numpy, scipy, tigramite (versions in ../requirements.txt), and a C compiler that answers to the command cc.

Methods, all with the maximum delay of the manifest (20), window 200, shift 20, and sigma 0.5
  PS-Follow          each pair is judged alone (the test of each search on the pair decides). h = delta, lambda = 1.
  PS-Follow, gate    the class is known: one gate per case from the 20 gate pairs of the case (Appendix A of the note)
  DTW                the following relation of mFLICA (C port)
  cross correlation  windowed, the window chosen per pair by the held-out rule
  TOPS               tops.py with its defaults
  PCMCI+             pcmci_base.analyze_plus. One direction per pair.
Scores over the time steps 150 to 3850. Call per pair: the direction that covers at least half of these time steps.
The random numbers of PS-Follow (the shifts of its test) have fixed seeds, so every run gives the same file."""
import csv
import gzip
import os
import sys
import warnings
from multiprocessing import Pool

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))          # the top folder of the repository
warnings.filterwarnings("ignore")
import numpy as np

DATA = os.path.join(HERE, "..", "data", "simulation")
OUT = os.path.join(HERE, "..", "results", "results_simulation_pairs.csv")
STEP = ["psfollow", "dtw", "cross_corr", "tops"]
EXTRA = ["psfollow_gate"]                      # stored per pair, and shown in its own table
NAMES = {"psfollow": "PS-Follow", "dtw": "DTW relation", "cross_corr": "cross correlation", "tops": "TOPS", "pcmciplus": "PCMCI+"}


def manifest():
    rows = [r for r in csv.DictReader(open(os.path.join(DATA, "manifest.csv"))) if r["file"].startswith("table1_")]
    for r in rows:
        r["family"], r["name"] = r["case"].split(", ")
    return rows


def load(name):
    """Returns {role: [(U, W), ...]} with the pairs in the order of the file."""
    out, cur, x, y = {}, None, [], []
    def close():
        if cur is not None:
            out.setdefault(cur[1], []).append((np.ascontiguousarray(x, dtype=float), np.ascontiguousarray(y, dtype=float)))
    with gzip.open(os.path.join(DATA, name), "rt", newline="") as f:
        next(f)
        for line in f:
            p, role, a, b = line.rstrip("\n").split(",")
            if cur is None or p != cur[0]:
                close()
                cur, x, y = (p, role), [], []
            x.append(float(a)); y.append(float(b))
    close()
    return out


def call(d):
    return 1 if np.mean(d > 0) >= 0.5 else (-1 if np.mean(d < 0) >= 0.5 else 0)


def run_case(args):
    from psfollow import ffr
    from psfollow import core as TR
    from baselines import tops
    from baselines import pcmci_base
    m, index = args
    delta, T = int(m["delta"]), int(m["length"])
    seg = slice(150, T - 150)
    rs = np.random.default_rng(21900 + 100 * len(m["family"]) + index)          # fixed seeds for the random shifts of the test
    data = load(m["file"])
    gate = TR.population_gate(data["gate"], delta, TR.default_params(delta, T), np.random.default_rng(21500 + 100 * len(m["family"]) + index))
    rows = []
    for k, (U, W) in enumerate(data["test"]):
        a = TR.analyze(U, W, delta, rs)
        h = ffr.calibrate_window(U, W, delta)["h"]
        dirs = {"psfollow": TR.report_windows(a, 10 * delta, delta, TR.SIGMA, True)["direction"],
                "psfollow_gate": TR.report_windows(a, 10 * delta, delta, TR.SIGMA, gate=gate)["direction"],
                "dtw": ffr.mflica_following(U, W, 10 * delta, delta)["direction"],
                "cross_corr": np.sign(ffr.windowed_cross_correlation(U, W, delta, h, max(1, h // 10))["delay"]),
                "tops": tops.analyze(U, W, delta, None)["direction"]}
        pc = pcmci_base.analyze_plus(U, W, delta)
        w = TR.report_windows(a, 10 * delta, delta, TR.SIGMA, True)
        lab = lambda q: float(np.mean((w["relation"][seg] == q) & ((w["direction"][seg] != 0) | w["equivalent"][seg])))
        row = dict(file=m["file"], case=m["case"], true_direction=m["true_direction"], pair=f"test_{k:02d}", pcmciplus_call=pc["direction"], pcmciplus_delay=pc["delay"],
                   gate_distance_pass=gate["position"]["pass_rate"], gate_correlation_pass=gate["shape"]["pass_rate"], position_steps=lab(1), shape_steps=lab(2),
                   p_distance=a["position"]["p_value"], p_correlation=a["shape"]["p_value"])
        for name, d in dirs.items():
            d = d[seg]
            row[f"{name}_right"], row[f"{name}_wrong"], row[f"{name}_cells"], row[f"{name}_call"] = int(np.sum(d > 0)), int(np.sum(d < 0)), d.size, call(d)
        rows.append(row)
    return rows


def prf(right, wrong, n):
    p = right / (right + wrong) if right + wrong else float("nan")
    r = right / n
    return p, r, (2 * p * r / (p + r) if right else 0.0)


def fmt(v):
    return "no report" if v != v else f"{v:.2f}"


def summary():
    R = list(csv.DictReader(open(OUT)))
    cases = list(dict.fromkeys(r["case"] for r in R))
    pos = [c for c in cases if next(r for r in R if r["case"] == c)["true_direction"] != "none"]
    neg = [c for c in cases if c not in pos]
    S = lambda rows, k: sum(int(r[k]) for r in rows)
    print("== Table 1. Cases with a true direction, over time steps (precision / recall / F1)")
    avg = {m: [] for m in STEP}
    for c in pos:
        rows = [r for r in R if r["case"] == c]
        line = f"   {c:24s}"
        for m in STEP:
            v = prf(S(rows, m + "_right"), S(rows, m + "_wrong"), S(rows, m + "_cells")); avg[m].append(v)
            line += f" | {NAMES[m]} {fmt(v[0])} / {v[1]:.2f} / {v[2]:.2f}"
        print(line)
    print("   " + "average".ljust(24) + "".join(f" | {NAMES[m]} {np.nanmean([v[0] for v in avg[m]]):.2f} / {np.mean([v[1] for v in avg[m]]):.2f} / {np.mean([v[2] for v in avg[m]]):.2f}" for m in STEP))
    print("== Table 2. Cases with no direction, share of time steps with any direction")
    avg = {m: [] for m in STEP}
    for c in neg:
        rows = [r for r in R if r["case"] == c]
        line = f"   {c:24s}"
        for m in STEP:
            v = (S(rows, m + "_right") + S(rows, m + "_wrong")) / S(rows, m + "_cells"); avg[m].append(v)
            line += f" | {NAMES[m]} {v:.2f}"
        print(line)
    print("   " + "average".ljust(24) + "".join(f" | {NAMES[m]} {np.mean(avg[m]):.2f}" for m in STEP))
    P, N = [r for r in R if r["case"] in pos], [r for r in R if r["case"] in neg]
    print("== Both tables as one score over time steps (the cases with no direction are the negative class)")
    for m in STEP:
        v = prf(S(P, m + "_right"), S(P, m + "_wrong") + S(N, m + "_right") + S(N, m + "_wrong"), S(P, m + "_cells"))
        print(f"   {NAMES[m]:17s} {v[0]:.2f} / {v[1]:.2f} / {v[2]:.2f}")
    print("== Table 10. Calls over pairs: right (wrong) of the pairs of a case, or the pairs with a call for a case with no direction")
    methods = STEP + ["pcmciplus"]
    for c in cases:
        rows = [r for r in R if r["case"] == c]
        line = f"   {c:24s}"
        for m in methods:
            right, wrong = sum(int(r[m + "_call"]) == 1 for r in rows), sum(int(r[m + "_call"]) == -1 for r in rows)
            line += f" | {NAMES[m]} " + (f"{right}" + (f" ({wrong} wrong)" if wrong else "") if c in pos else f"{right + wrong} calls")
        print(line)
    for m in methods:
        right, calls = sum(int(r[m + "_call"]) == 1 for r in P), sum(int(r[m + "_call"]) != 0 for r in R)
        v = prf(right, calls - right, len(P))
        print(f"   over the {len(R)} pairs, {NAMES[m]:17s} {v[0]:.2f} / {v[1]:.2f} / {v[2]:.2f}   ({right} right of {calls} calls)")
    print("== Appendix A. PS-Follow with the class known (one gate per case), and the labels of PS-Follow with each pair judged alone")
    for c in cases:
        rows = [r for r in R if r["case"] == c]
        g = "psfollow_gate"
        v = prf(S(rows, g + "_right"), S(rows, g + "_wrong"), S(rows, g + "_cells"))
        body = f"{fmt(v[0])} / {v[1]:.2f} / {v[2]:.2f}" if c in pos else f"any direction {(S(rows, g + '_right') + S(rows, g + '_wrong')) / S(rows, g + '_cells'):.2f}"
        print(f"   {c:24s} gate: distance {float(rows[0]['gate_distance_pass']):.2f}, correlation {float(rows[0]['gate_correlation_pass']):.2f} | with the gate {body} | "
              f"judged alone: position on {np.mean([float(r['position_steps']) for r in rows]):.2f} and shape on {np.mean([float(r['shape_steps']) for r in rows]):.2f} of the time steps, "
              f"tests pass: distance {np.mean([float(r['p_distance']) <= 0.05 for r in rows]):.2f}, correlation {np.mean([float(r['p_correlation']) <= 0.05 for r in rows]):.2f}")
    v = prf(S(P, "psfollow_gate_right"), S(P, "psfollow_gate_wrong") + S(N, "psfollow_gate_right") + S(N, "psfollow_gate_wrong"), S(P, "psfollow_gate_cells"))
    print(f"   with the gate, both tables as one score over time steps: {v[0]:.2f} / {v[1]:.2f} / {v[2]:.2f}")


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "summary":
        summary(); sys.exit()
    man = manifest()
    jobs = []
    for family in dict.fromkeys(m["family"] for m in man):
        jobs += [(m, i) for i, m in enumerate([m for m in man if m["family"] == family])]
    with Pool(os.cpu_count()) as pool:
        rows = [r for part in pool.map(run_case, jobs, chunksize=1) for r in part]
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
    summary()
