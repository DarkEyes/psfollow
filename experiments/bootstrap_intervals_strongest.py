"""Intervals of uncertainty for PS-Follow against the strongest baseline of each benchmark. No method is run again.
Usage, from any folder: python3 bootstrap_intervals_strongest.py      (seconds; writes ../results/results_intervals_strongest.csv)

Method: the percentile bootstrap with 2,000 resamples and the level 95%, as in bootstrap_intervals.py. Each interval
of a difference uses the same resamples for both methods.
  fish, time steps    the 24 trials are drawn again. Score: the median F1 over the trials. Baseline: FOL-2 at dmax = infinity.
  fish, whole pairs   the 24 trials are drawn again. Score: precision / recall / F1 of the calls over all pairs of the drawn trials.
  CAMELS, whole pairs the pairs are drawn again within the related and the unrelated pairs. Baseline: PCMCI+.
                      Second version: the 90 basins are drawn again, each with its related pair and its two shifted pairs.
The call of PS-Follow for a CAMELS pair is the rule of the paper: a direction on at least half of the time steps."""
import csv
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "..", "results")
B = 2000
rng = np.random.default_rng(778)


def read(name):
    return list(csv.DictReader(open(os.path.join(RES, name))))


def prf(right, wrong, n):
    p = right / (right + wrong) if right + wrong else np.nan
    r = right / n
    return p, r, (2 * right / (2 * right + wrong + (n - right)) if right else 0.0)


def ci(v):
    return float(np.nanpercentile(v, 2.5)), float(np.nanpercentile(v, 97.5))


out = []


def report(title, point, draws, base="PS-Follow"):
    print("== " + title)
    for m in point:
        lo, hi = ci(draws[m])
        line = f"   {m:14s} F1 {point[m]:.2f} [{lo:.2f}, {hi:.2f}]"
        row = dict(score=title, method=m, f1=round(point[m], 4), low=round(lo, 4), high=round(hi, 4), difference="", difference_low="", difference_high="", share_of_resamples_above="")
        if m != base:
            diff = np.array(draws[base]) - np.array(draws[m])
            dl, dh = ci(diff)
            line += f" | {base} minus {m}: {point[base] - point[m]:+.2f} [{dl:+.2f}, {dh:+.2f}], above 0 in {np.mean(diff > 0):.3f} of the resamples"
            row.update(difference=round(point[base] - point[m], 4), difference_low=round(dl, 4), difference_high=round(dh, 4), share_of_resamples_above=round(float(np.mean(diff > 0)), 4))
        print(line)
        out.append(row)


# ---------------- fish
F = sorted(read("results_fish_delta30_k1.csv"), key=lambda r: int(r["trial"]))
L = {(int(r["group"].split()[1]), int(r["version"])): r for r in read("results_fol.csv") if r["data"] == "fish" and float(r["level"]) == 1.0}
n = len(F)
fol = {v: np.array([[float(L[(int(r["trial"]), v)][k]) for k in ("right", "wrong", "cells", "calls_right", "calls_wrong", "pairs")] for r in F]) for v in (2, 1)}
assert all(int(L[(int(r["trial"]), 2)]["pairs"]) == int(r["pairs"]) for r in F)
X = {"PS-Follow": np.array([float(r["f_psfollow"]) for r in F]), "FOL-2": np.array([prf(a[0], a[1], a[2])[2] for a in fol[2]]), "FOL-1": np.array([prf(a[0], a[1], a[2])[2] for a in fol[1]]),
     "DTW": np.array([float(r["f_dtw"]) for r in F]), "XC": np.array([float(r["f_cross_corr"]) for r in F])}
point = {m: float(np.median(X[m])) for m in X}
draws = {m: [] for m in X}
sels = [rng.integers(0, n, n) for _ in range(B)]
for sel in sels:
    for m in X:
        draws[m].append(float(np.median(X[m][sel])))
report(f"Fish, time steps, median F1 over {n} trials", point, draws)
d = X["PS-Follow"] - X["FOL-2"]
print(f"   per trial, PS-Follow minus FOL-2: above 0 in {int(np.sum(d > 0))} of {n} trials, median {np.median(d):+.2f}, from {d.min():+.2f} to {d.max():+.2f}")
pairs = np.array([float(r["pairs"]) for r in F])
C = {"PS-Follow": np.array([[float(r["calls_right_psfollow"]), float(r["calls_wrong_psfollow"])] for r in F]), "FOL-2": fol[2][:, 3:5], "FOL-1": fol[1][:, 3:5],
     "DTW": np.array([[float(r["calls_right_dtw"]), float(r["calls_wrong_dtw"])] for r in F]), "XC": np.array([[float(r["calls_right_cross_corr"]), float(r["calls_wrong_cross_corr"])] for r in F])}
score = lambda m, sel: prf(C[m][sel, 0].sum(), C[m][sel, 1].sum(), pairs[sel].sum())[2]
point = {m: score(m, np.arange(n)) for m in C}
draws = {m: [score(m, sel) for sel in sels] for m in C}
report(f"Fish, whole pairs, F1 over the {int(pairs.sum())} pairs", point, draws)
for m in ("PS-Follow", "FOL-2"):
    p, r, f = prf(C[m][:, 0].sum(), C[m][:, 1].sum(), pairs.sum())
    print(f"   {m}: precision / recall / F1 = {p:.2f} / {r:.2f} / {f:.2f}")

# ---------------- CAMELS, whole pairs
S = {r["id"]: r for r in read("results_camels_single.csv")}
Bl = {r["id"]: r for r in read("results_camels_baselines.csv")}
ids = sorted(S)
rel = np.array([S[i]["kind"] == "observed" for i in ids])
basin = np.array([i.split("_")[-1] for i in ids])
ps = np.array([1 if float(S[i]["tool_right"]) >= 0.5 else (-1 if float(S[i]["tool_wrong"]) >= 0.5 else 0) for i in ids])
pc = np.array([int(float(Bl[i]["pcmciplus_call"])) for i in ids])
calls = {"PS-Follow": ps, "PCMCI+": pc}


def score_pairs(m, sel):
    c, r = calls[m][sel], rel[sel]
    right = np.sum((c == 1) & r)
    return prf(right, np.sum(c != 0) - right, r.sum())[2]


allidx = np.arange(len(ids))
for m in calls:
    c = calls[m]
    p, r, f = prf(np.sum((c == 1) & rel), np.sum(c != 0) - np.sum((c == 1) & rel), rel.sum())
    print(f"   check, {m} on CAMELS: {p:.2f} / {r:.2f} / {f:.2f} ({int(np.sum((c == 1) & rel))} right, {int(np.sum((c == -1) & rel))} reversed, {int(np.sum((c != 0) & ~rel))} calls on shifted pairs)")
point = {m: score_pairs(m, allidx) for m in calls}
strata = [np.where(rel)[0], np.where(~rel)[0]]
draws = {m: [] for m in calls}
for _ in range(B):
    sel = np.concatenate([s[rng.integers(0, len(s), len(s))] for s in strata])
    for m in calls:
        draws[m].append(score_pairs(m, sel))
report("CAMELS, whole pairs, pairs drawn again within each class", point, draws)
names = sorted(set(basin))
members = {b: np.where(basin == b)[0] for b in names}
assert all(len(v) == 3 for v in members.values())
draws = {m: [] for m in calls}
for _ in range(B):
    sel = np.concatenate([members[names[j]] for j in rng.integers(0, len(names), len(names))])
    for m in calls:
        draws[m].append(score_pairs(m, sel))
report(f"CAMELS, whole pairs, the {len(names)} basins drawn again", point, draws)

with open(os.path.join(RES, "results_intervals_strongest.csv"), "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(out[0].keys())); w.writeheader(); w.writerows(out)
