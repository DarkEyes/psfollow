"""The baselines PCMCI and PCMCI+ on the fish and the baboons (trajectories, two dimensions).
Usage, from this folder. No path needs editing. Needs numpy, scipy, and tigramite.
  python3 run_pcmci_trajectories.py            fish and baboons (about 10 minutes on two cores)
  python3 run_pcmci_trajectories.py all        PCMCI+ on all 9,330 labeled fish pairs (about 30 minutes on two cores)
  python3 run_pcmci_trajectories.py summary    the tables from the result files that are there

PCMCI and PCMCI+ (baselines/pcmci_base.py) give one direction per pair. Each series is one variable with two dimensions.
Fish: lags up to 30 on the whole trial, on 40 labeled pairs per trial chosen at random (seed 9000 + trial). run_fish.py
scores PS-Follow, the DTW following relation, and cross correlation on the same sample (its columns sample_right_* and
sample_wrong_*). The methods take about 0.5 s per pair, so the sample has 960 of the 9,330 pairs.
With the word all, PCMCI+ alone runs on every labeled fish pair, with the same settings.
Baboons: lags up to 9 on the scored interval, all 15 pairs of each known answer.
A right call is "the other follows the leader". A wrong call is the reverse direction.
Writes ../results/results_pcmci_fish.csv (one row per trial) and ../results/results_pcmci_baboons.csv.
With the word all, writes ../results/results_pcmciplus_fish_all_pairs.csv (one row per trial)."""
import csv
import glob
import os
import sys
import warnings
from multiprocessing import Pool

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))          # the top folder of the repository
warnings.filterwarnings("ignore")
import numpy as np
import run_fish as F

DATA = os.path.join(HERE, "..", "data")
OUT = os.path.join(HERE, "..", "results")
METHODS = ["pcmci", "pcmciplus"]


def methods():
    from baselines import pcmci_base
    return [("pcmci", pcmci_base.analyze), ("pcmciplus", pcmci_base.analyze_plus)]


def fish_trial(path, delta=30):
    S, pairs = F.load_trial(path, 1)
    pick = np.random.default_rng(9000 + F.trial_id(path)).choice(len(pairs), size=min(40, len(pairs)), replace=False)
    row = dict(trial=F.trial_id(path), pairs=len(pairs), sample=len(pick))
    for name, fn in methods():
        c = np.array([fn(S[pairs[n][0]], S[pairs[n][1]], delta)["direction"] for n in pick])
        row[f"{name}_right"], row[f"{name}_wrong"] = int(np.sum(c == 1)), int(np.sum(c == -1))
    return row


def fish_trial_all(path, delta=30):
    """PCMCI+ on every labeled pair of one trial."""
    from baselines import pcmci_base
    S, pairs = F.load_trial(path, 1)
    c = np.array([pcmci_base.analyze_plus(S[p[0]], S[p[1]], delta)["direction"] for p in pairs])
    return dict(trial=F.trial_id(path), pairs=len(pairs), pcmciplus_right=int(np.sum(c == 1)), pcmciplus_wrong=int(np.sum(c == -1)))


def baboons(delta=9):
    from scipy.io import loadmat
    m = loadmat(os.path.join(DATA, "baboon", "BaboonAug2LeadXY.mat"))
    ids = m["ID16"].ravel().astype(int).tolist()
    st, ed = int(m["st"].squeeze()), int(m["ed"].squeeze())
    X, Y = m["TrajectoryXY"][0, 0].astype(float), m["TrajectoryXY"][0, 1].astype(float)
    if X.shape[1] != ed - st + 1:
        X, Y = X[:, st - 1:ed], Y[:, st - 1:ed]
    X, Y = F.fill_previous(X), F.fill_previous(Y)
    X, Y = X - np.nanmean(X), Y - np.nanmean(Y)
    S = [np.ascontiguousarray(np.column_stack([X[i], Y[i]])) for i in range(X.shape[0])]
    rows = []
    for name, lead, a, b in [("others follow ID 3, steps 1-100", ids.index(3), 0, 100), ("others follow ID 1, steps 200-300", ids.index(1), 199, 300)]:
        row = dict(known_answer=name, pairs=len(S) - 1)
        for nm, fn in methods():
            c = np.array([fn(S[lead][a:b], S[w][a:b], delta)["direction"] for w in range(len(S)) if w != lead])
            row[f"{nm}_right"], row[f"{nm}_wrong"] = int(np.sum(c == 1)), int(np.sum(c == -1))
        rows.append(row)
    return rows


def save(name, rows):
    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, name), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)


def prf(right, wrong, n):
    p = right / (right + wrong) if right + wrong else float("nan")
    r = right / n
    return f"{p:.2f} / {r:.2f} / {(2 * p * r / (p + r) if right else 0.0):.2f}"


def summary():
    path = os.path.join(OUT, "results_pcmci_fish.csv")
    if os.path.exists(path):
        R = list(csv.DictReader(open(path)))
        n = sum(int(r["sample"]) for r in R)
        print(f"== Fish, calls over pairs (precision / recall / F1): sample of {n} of the {sum(int(r['pairs']) for r in R)} labeled pairs, {len(R)} trials")
        for m in METHODS:
            right, wrong = sum(int(r[m + "_right"]) for r in R), sum(int(r[m + "_wrong"]) for r in R)
            print(f"   {m:10s} {prf(right, wrong, n)}   ({right} right, {wrong} wrong)")
    path = os.path.join(OUT, "results_pcmciplus_fish_all_pairs.csv")
    if os.path.exists(path):
        R = list(csv.DictReader(open(path)))
        n, right, wrong = sum(int(r["pairs"]) for r in R), sum(int(r["pcmciplus_right"]) for r in R), sum(int(r["pcmciplus_wrong"]) for r in R)
        print(f"== Fish, calls over pairs (precision / recall / F1): all {n} labeled pairs, {len(R)} trials")
        print(f"   {'pcmciplus':10s} {prf(right, wrong, n)}   ({right} right, {wrong} wrong)")
    path = os.path.join(OUT, "results_pcmci_baboons.csv")
    if os.path.exists(path):
        for r in csv.DictReader(open(path)):
            print(f"== Baboons, {r['known_answer']}, {r['pairs']} pairs: " + " | ".join(
                f"{m} {prf(int(r[m + '_right']), int(r[m + '_wrong']), int(r['pairs']))} ({r[m + '_right']} right, {r[m + '_wrong']} wrong)" for m in METHODS))


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "summary":
        summary()
        sys.exit(0)
    files = sorted(glob.glob(os.path.join(DATA, "fish", "TrajectoryXY*.mat")), key=F.trial_id)
    if len(sys.argv) > 1 and sys.argv[1] == "all":
        with Pool(min(4, os.cpu_count() or 1)) as pool:
            rows = pool.map(fish_trial_all, files, chunksize=1)
        save("results_pcmciplus_fish_all_pairs.csv", sorted(rows, key=lambda r: r["trial"]))
        summary()
        sys.exit(0)
    with Pool(min(4, os.cpu_count() or 1)) as pool:
        rows = pool.map(fish_trial, files, chunksize=1)
    save("results_pcmci_fish.csv", rows)
    save("results_pcmci_baboons.csv", baboons())
    summary()
