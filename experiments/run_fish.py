"""PS-Follow, the DTW following relation, and cross correlation on the fish and the baboons (trajectories, two dimensions).
Usage, from this folder. No path needs editing. Needs numpy, scipy, and a C compiler.
  python3 run_fish.py                  maximum delay 30 steps, exact level (about two minutes on two cores)
  python3 run_fish.py 45               maximum delay 45 steps (also 60)
  python3 run_fish.py 30 5             level k = 5: every 5 time steps are averaged into one, and delta becomes 30 / 5
  python3 run_fish.py summary          the tables from all result files that are there

Fish: 24 trials. In a pair of one trained fish (leader) and one other fish, the true answer is "the other fish follows".
Baboons: the event of Aug 2. Others follow ID 3 in steps 1-100, and others follow ID 1 in steps 200-300. delta = 9.
PS-Follow uses one gate for the experiment: the test of each search runs on 20 random pairs of every trial, chosen with no
label. A search is on for all pairs if the majority of these pairs passes. h = delta and lambda = 1.
All methods get the same window (10 delta), shift (delta), and maximum delay.
Scores per trial over the time steps of all labeled pairs. Call per pair: the direction on at least half of the time steps.
Writes ../results/results_fish_delta<delta>_k<level>.csv (one row per trial) and, at the default settings, results_baboons.csv."""
import csv
import glob
import os
import sys
import time
from multiprocessing import Pool

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))          # the top folder of the repository
import numpy as np
from psfollow import ffr
from psfollow import core as TR

DATA = os.path.join(HERE, "..", "data")
OUT = os.path.join(HERE, "..", "results")
METHODS = ["psfollow", "dtw", "cross_corr"]
NAMES = {"psfollow": "PS-Follow", "dtw": "DTW relation", "cross_corr": "cross correlation"}


def sample_pairs(M, rng, n=20):
    s = set()
    while len(s) < min(n, M * (M - 1) // 2):
        i, j = sorted(rng.choice(M, 2, replace=False).tolist())
        s.add((i, j))
    return sorted(s)


def fill_previous(A):
    A = A.copy()
    for i in range(A.shape[0]):
        for t in range(1, A.shape[1]):
            if np.isnan(A[i, t]):
                A[i, t] = A[i, t - 1]
    return A


def coarse(X, k):
    n = len(X) // k
    return np.ascontiguousarray(X[:n * k].reshape(n, k, -1).mean(axis=1))


def load_trial(path, k):
    from scipy.io import loadmat
    m = loadmat(path)
    X, Y = m["TrajectoryXY"][0, 0].astype(float), m["TrajectoryXY"][0, 1].astype(float)
    X, Y = X - np.nanmean(X), Y - np.nanmean(Y)
    informed = m["InformedFishVec"].ravel().astype(bool)
    S = [coarse(np.column_stack([X[i], Y[i]]), k) for i in range(X.shape[0])]
    return S, [(u, w) for u in np.where(informed)[0] for w in np.where(~informed)[0]]


def trial_id(path):
    return int("".join(c for c in os.path.basename(path) if c.isdigit()))


def votes(args):
    """The tests of both searches on 20 random pairs of one trial. Returns the numbers of pairs that pass."""
    path, delta, k = args
    S, _ = load_trial(path, k)
    rng = np.random.default_rng(trial_id(path))
    d = delta // k
    passed, cp = np.zeros(2), sample_pairs(len(S), rng)
    for i, j in cp:
        a = TR.analyze(S[i], S[j], d, rng)
        passed += [a["position"]["p_value"] <= 0.05, a["shape"]["p_value"] <= 0.05]
    return passed[0], passed[1], len(cp)


def score(S, pairs, d, gate, steps=slice(None), sample=None):
    T = len(S[0])
    win, shift = min(10 * d, T - 2 * d - 2), d
    cnt = {m: np.zeros(3) for m in METHODS}
    calls = {m: np.zeros(len(pairs), dtype=int) for m in METHODS}
    sec = {m: 0.0 for m in METHODS}
    lab = np.zeros(2)
    for n, (u, w) in enumerate(pairs):
        t = time.perf_counter()
        a = TR.analyze(S[u], S[w], d, None, win=win, shift=shift, gate=gate)["windows"]
        sec["psfollow"] += time.perf_counter() - t
        t = time.perf_counter()
        dd = ffr.mflica_following(S[u], S[w], win, shift, band_frac=d / win)["direction"]
        sec["dtw"] += time.perf_counter() - t
        t = time.perf_counter()
        dc = np.sign(ffr.windowed_cross_correlation(S[u], S[w], d, win, shift)["delay"])
        sec["cross_corr"] += time.perf_counter() - t
        lab += [np.mean(a["relation"][steps] == 1), np.mean(a["relation"][steps] == 2)]
        for m, x in (("psfollow", a["direction"]), ("dtw", dd), ("cross_corr", dc)):
            x = np.asarray(x, float)[steps]
            cnt[m] += [np.sum(x > 0), np.sum(x < 0), x.size]
            calls[m][n] = 1 if np.mean(x > 0) >= 0.5 else (-1 if np.mean(x < 0) >= 0.5 else 0)
    row = dict(pairs=len(pairs), steps_position=lab[0] / len(pairs), steps_shape=lab[1] / len(pairs))
    for m in METHODS:
        right, wrong, cells = cnt[m]
        p = right / (right + wrong) if right + wrong else float("nan")
        r = right / cells
        row[f"precision_{m}"], row[f"recall_{m}"], row[f"f_{m}"] = p, r, (2 * p * r / (p + r) if right else 0.0)
        row[f"calls_right_{m}"], row[f"calls_wrong_{m}"] = int(np.sum(calls[m] == 1)), int(np.sum(calls[m] == -1))
        row[f"ms_per_pair_{m}"] = 1000.0 * sec[m] / len(pairs)
        if sample is not None:
            row[f"sample_right_{m}"], row[f"sample_wrong_{m}"] = int(np.sum(calls[m][sample] == 1)), int(np.sum(calls[m][sample] == -1))
    return row


def trial(args):
    path, delta, k, gate = args
    S, pairs = load_trial(path, k)
    pick = np.random.default_rng(9000 + trial_id(path)).choice(len(pairs), size=min(40, len(pairs)), replace=False)   # the sample of the PCMCI+ run
    return dict(trial=trial_id(path), length=len(S[0]), sample=len(pick), **score(S, pairs, delta // k, gate, sample=pick))


def baboons():
    from scipy.io import loadmat
    m = loadmat(os.path.join(DATA, "baboon", "BaboonAug2LeadXY.mat"))
    ids = m["ID16"].ravel().astype(int).tolist()
    st, ed = int(m["st"].squeeze()), int(m["ed"].squeeze())
    X, Y = m["TrajectoryXY"][0, 0].astype(float), m["TrajectoryXY"][0, 1].astype(float)
    if X.shape[1] != ed - st + 1:
        X, Y = X[:, st - 1:ed], Y[:, st - 1:ed]
    X, Y = fill_previous(X), fill_previous(Y)
    X, Y = X - np.nanmean(X), Y - np.nanmean(Y)
    S = [np.ascontiguousarray(np.column_stack([X[i], Y[i]])) for i in range(X.shape[0])]
    rng = np.random.default_rng(2)
    gate = TR.population_gate([(S[i], S[j]) for i, j in sample_pairs(len(S), rng)], 9, TR.default_params(9, len(S[0])), rng)
    rows = []
    for name, lead, a, b in [("others follow ID 3, steps 1-100", ids.index(3), 0, 100), ("others follow ID 1, steps 200-300", ids.index(1), 199, 300)]:
        rows.append(dict(known_answer=name, gate_distance_pass=gate["position"]["pass_rate"], gate_correlation_pass=gate["shape"]["pass_rate"],
                         **score(S, [(lead, w) for w in range(len(S)) if w != lead], 9, gate, slice(a, b))))
    return rows


def save(name, rows):
    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, name), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)


def show(path):
    R = list(csv.DictReader(open(path)))
    f = lambda m, q: np.array([float(r[f"{q}_{m}"]) for r in R])
    name = os.path.basename(path)
    print(f"== {name}: {len(R)} trials, {sum(int(r['pairs']) for r in R)} pairs | gate: distance {float(R[0]['gate_distance_pass']):.2f} {'on' if R[0]['gate_distance_on'] == 'True' else 'off'}, "
          f"correlation {float(R[0]['gate_correlation_pass']):.2f} {'on' if R[0]['gate_correlation_on'] == 'True' else 'off'}")
    for m in METHODS:
        right, wrong, n = f(m, "calls_right").sum(), f(m, "calls_wrong").sum(), sum(int(r["pairs"]) for r in R)
        p, rc = (right / (right + wrong) if right + wrong else float("nan")), right / n
        line = (f"   {NAMES[m]:17s} median over trials {np.nanmedian(f(m, 'precision')):.2f} / {np.median(f(m, 'recall')):.2f} / {np.median(f(m, 'f')):.2f} | "
                f"calls over pairs {p:.2f} / {rc:.2f} / {(2 * p * rc / (p + rc) if right else 0.0):.2f} | {np.median(f(m, 'ms_per_pair')):.2f} ms per pair")
        if "sample_right_" + m in R[0]:
            right, wrong, n = f(m, "sample_right").sum(), f(m, "sample_wrong").sum(), sum(int(r["sample"]) for r in R)
            p, rc = (right / (right + wrong) if right + wrong else float("nan")), right / n
            line += f" | sample of {n} pairs {p:.2f} / {rc:.2f} / {(2 * p * rc / (p + rc) if right else 0.0):.2f}"
        print(line)
    for b in ("dtw", "cross_corr"):
        print(f"   PS-Follow above {NAMES[b]}: precision in {int(np.sum(np.nan_to_num(f('psfollow', 'precision')) > np.nan_to_num(f(b, 'precision'))))}, F1 in {int(np.sum(f('psfollow', 'f') > f(b, 'f')))} of {len(R)} trials")
    for lo, hi in ((1, 6), (7, 24)):
        sub = [r for r in R if lo <= int(r["trial"]) <= hi]
        print(f"   trials {lo} to {hi}: " + " | ".join(f"{NAMES[m]} {np.nanmedian([float(r['precision_' + m]) for r in sub]):.2f} / {np.median([float(r['recall_' + m]) for r in sub]):.2f} / {np.median([float(r['f_' + m]) for r in sub]):.2f}" for m in METHODS))


def summary():
    for path in sorted(glob.glob(os.path.join(OUT, "results_fish_delta*_k*.csv")), key=lambda s: [int(x) for x in os.path.basename(s)[18:-4].split("_k")]):
        show(path)
    path = os.path.join(OUT, "results_baboons.csv")
    if os.path.exists(path):
        for r in csv.DictReader(open(path)):
            print(f"== baboons, {r['known_answer']}: gate distance {float(r['gate_distance_pass']):.2f}, correlation {float(r['gate_correlation_pass']):.2f} | " + " | ".join(
                f"{NAMES[m]} {float(r['precision_' + m]):.2f} / {float(r['recall_' + m]):.2f} / {float(r['f_' + m]):.2f}, calls {r['calls_right_' + m]} right {r['calls_wrong_' + m]} wrong of {r['pairs']}" for m in METHODS))


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "summary":
        summary(); sys.exit()
    delta = int(sys.argv[1]) if len(sys.argv) > 1 else 30
    k = int(sys.argv[2]) if len(sys.argv) > 2 else 1
    files = sorted(glob.glob(os.path.join(DATA, "fish", "TrajectoryXY*.mat")), key=trial_id)
    with Pool(os.cpu_count()) as pool:
        v = np.array(pool.map(votes, [(f, delta, k) for f in files], chunksize=1))
        rate = v[:, :2].sum(axis=0) / v[:, 2].sum()
        gate = {"position": dict(on=bool(rate[0] > 0.5), pass_rate=float(rate[0])), "shape": dict(on=bool(rate[1] > 0.5), pass_rate=float(rate[1]))}
        rows = pool.map(trial, [(f, delta, k, gate) for f in files], chunksize=1)
    for r in rows:
        r.update(gate_distance_pass=gate["position"]["pass_rate"], gate_distance_on=gate["position"]["on"], gate_correlation_pass=gate["shape"]["pass_rate"], gate_correlation_on=gate["shape"]["on"])
    name = f"results_fish_delta{delta}_k{k}.csv"
    save(name, rows)
    show(os.path.join(OUT, name))
    if delta == 30 and k == 1:
        save("results_baboons.csv", baboons())
        summary()
