"""The Moirai baseline (moirai_base.py) on the trajectories with two dimensions: the baboons and the fish.
Usage, from this folder. No path needs editing. A GPU is recommended.
  python3 run_moirai_trajectories.py --model moirai-1.0-R-large                 baboons, then a sample of the fish
  python3 run_moirai_trajectories.py --model moirai-1.0-R-large --per-trial 0   baboons, then all labeled fish pairs
  python3 run_moirai_trajectories.py --model moirai-1.0-R-large --limit 2       stop after 2 pairs (a quick check)
  python3 run_moirai_trajectories.py --budget 3000                              stop after about 3000 seconds. Start again to continue.
  python3 run_moirai_trajectories.py --summary                                  the table from the result file

The run skips the pairs that are in the result file, so a stopped run continues where it stopped.
Baboons: all 15 pairs of each known answer, on the scored interval, with a maximum delay of 9 steps.
Fish: a maximum delay of 30 steps on the whole trial. By default, 40 labeled pairs per trial chosen at random
(seed 9000 + trial), 960 pairs in all. run_fish.py scores PS-Follow, the DTW following relation, and cross
correlation on the same sample (its columns sample_right_* and sample_wrong_*). With --per-trial 0, all 9,330
labeled pairs are run.
A right call is "the other follows the leader". A wrong call is the reverse direction.
Reads ../data. Writes ../results/results_moirai_trajectories.csv (or the folder in the environment variable
PSFOLLOW_RESULTS), one row per pair."""
import argparse
import csv
import glob
import os
import sys
import time
import warnings

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))          # the top folder of the repository
warnings.filterwarnings("ignore")
import numpy as np
import run_fish as F

DATA = os.path.join(HERE, "..", "data")
OUT = os.path.join(os.environ.get("PSFOLLOW_RESULTS") or os.path.join(HERE, "..", "results"), "results_moirai_trajectories.csv")
FIELDS = ["model", "set", "trial", "pair", "delta", "direction", "gain_fwd", "p_fwd", "gain_rev", "p_rev", "seconds"]
BABOONS = [("baboons, others follow ID 3, steps 1-100", 3, 0, 100), ("baboons, others follow ID 1, steps 200-300", 1, 199, 300)]


def baboon_pairs(delta=9):
    """The same series and intervals as in run_pcmci_trajectories.py. Each item: (set, trial, pair, delta, loader)."""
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
    out = []
    for name, lead_id, a, b in BABOONS:
        lead = ids.index(lead_id)
        for n, w in enumerate([w for w in range(len(S)) if w != lead]):
            out.append((name, 0, n + 1, delta, (lambda lead=lead, w=w, a=a, b=b: (S[lead][a:b], S[w][a:b]))))
    return out


def fish_pairs(per_trial=40, delta=30):
    """Each item: (set, trial, pair, delta, loader). pair is the number of the labeled pair in the trial, from 1."""
    out = []
    for path in sorted(glob.glob(os.path.join(DATA, "fish", "TrajectoryXY*.mat")), key=F.trial_id):
        cache = {}

        def trial(path=path, cache=cache):
            if "S" not in cache:
                cache["S"], cache["pairs"] = F.load_trial(path, 1)
            return cache["S"], cache["pairs"]

        n_pairs = len(trial()[1])
        if per_trial:
            pick = np.random.default_rng(9000 + F.trial_id(path)).choice(n_pairs, size=min(per_trial, n_pairs), replace=False)
        else:
            pick = np.arange(n_pairs)
        for n in pick:
            out.append(("fish", F.trial_id(path), int(n) + 1, delta,
                        (lambda n=int(n), trial=trial: (trial()[0][trial()[1][n][0]], trial()[0][trial()[1][n][1]]))))
    return out


def prf(right, wrong, n):
    p = right / (right + wrong) if right + wrong else float("nan")
    r = right / n if n else float("nan")
    return f"{p:.2f} / {r:.2f} / {(2 * right / (right + wrong + n) if right else 0.0):.2f}"   # F1 = 2 right / (calls + pairs)


def summary():
    if not os.path.exists(OUT):
        print("no results yet"); return
    R = list(csv.DictReader(open(OUT)))
    for model in sorted({r["model"] for r in R}):
        M = [r for r in R if r["model"] == model]
        print(f"== {model}: {len(M)} pairs in the result file (precision / recall / F1 over pairs)")
        for name in [b[0] for b in BABOONS] + ["fish"]:
            S = [r for r in M if r["set"] == name]
            if not S:
                continue
            right, wrong = sum(r["direction"] == "1" for r in S), sum(r["direction"] == "-1" for r in S)
            sec = np.mean([float(r["seconds"]) for r in S])
            extra = f", {len({r['trial'] for r in S})} trials" if name == "fish" else ""
            print(f"   {name}: {len(S)} pairs{extra} | {prf(right, wrong, len(S))} | right {right}, wrong {wrong}, none {len(S) - right - wrong} | {sec:.1f} s per pair")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="moirai-1.0-R-base")
    ap.add_argument("--per-trial", type=int, default=40, help="labeled fish pairs per trial, chosen at random; 0 means all pairs")
    ap.add_argument("--budget", type=float, default=0.0)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--summary", action="store_true")
    a = ap.parse_args()
    if a.summary:
        summary(); sys.exit()
    t_start = time.time()
    done = {(r["model"], r["set"], r["trial"], r["pair"]) for r in csv.DictReader(open(OUT))} if os.path.exists(OUT) else set()
    todo = [p for p in baboon_pairs() + fish_pairs(a.per_trial) if (a.model, p[0], str(p[1]), str(p[2])) not in done]
    if not todo:
        print("all done"); summary(); sys.exit()
    print(f"{len(todo)} pairs to run, {len(done)} pairs in the result file", flush=True)
    from baselines import moirai_base as MB
    module = MB.load(a.model)
    new = not os.path.exists(OUT)
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    n = 0
    with open(OUT, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        if new:
            w.writeheader()
        for name, trial, pair, delta, loader in todo:
            if (a.budget and time.time() - t_start > a.budget) or (a.limit and n >= a.limit):
                break
            U, W = loader()
            t = time.time()
            r = MB.analyze(U, W, delta, module)
            w.writerow(dict(model=a.model, set=name, trial=trial, pair=pair, delta=delta, direction=r["direction"], gain_fwd=round(r["fwd"]["rel_gain"], 4),
                            p_fwd=round(r["fwd"]["p"], 4), gain_rev=round(r["rev"]["rel_gain"], 4), p_rev=round(r["rev"]["p"], 4), seconds=round(time.time() - t, 1)))
            f.flush(); n += 1
            if n % 50 == 0:
                print(f"{n} pairs added, {(time.time() - t_start) / n:.1f} s per pair, {len(todo) - n} left", flush=True)
    print(f"{n} pairs added, {len(todo) - n} left")
