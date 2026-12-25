"""Intervals of uncertainty for the main tables. No method is run again. The script reads the result files.
Usage: python3 bootstrap_intervals.py        (about one minute; writes ../results/results_intervals.csv)

Method: the percentile bootstrap with 2,000 resamples and the level 95%.
  simulation   the pairs are drawn again within each case. Score: precision / recall / F1 over time steps, with the cases
               with no direction as the negative class.
  CAMELS       the related pairs and the unrelated pairs are drawn again, each within its own class. Same score.
  fish         the 24 trials are drawn again. Score: the median F1 over the trials.
Each interval of a difference (PS-Follow minus a baseline) uses the same resamples for both methods.
A single pair (Yellowstone, Potomac, gas furnace) has no interval of this kind."""
import csv
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "..", "results")
B = 2000
rng = np.random.default_rng(777)


def read(name):
    return list(csv.DictReader(open(os.path.join(RES, name))))


def f1_steps(right_pos, wrong_pos, cells_pos, any_neg):
    """F1 over time steps from sums. any_neg: the time steps with a direction on pairs with no true direction."""
    right, wrong = right_pos.sum(), wrong_pos.sum() + any_neg.sum()
    p = right / (right + wrong) if right + wrong else np.nan
    r = right / cells_pos.sum()
    return 2 * p * r / (p + r) if right else 0.0


def interval(v):
    return np.nanpercentile(v, 2.5), np.nanpercentile(v, 97.5)


def strata_draws(strata):
    """One resample: for every stratum, indices drawn with replacement."""
    return [s[rng.integers(0, len(s), len(s))] for s in strata]


def report(title, methods, point, draws, out, base="PS-Follow"):
    print(f"== {title}")
    for m in methods:
        lo, hi = interval(draws[m])
        print(f"   {m:27s} F1 {point[m]:.2f}  [{lo:.2f}, {hi:.2f}]")
        out.append(dict(data=title, quantity="F1", method=m, value=round(point[m], 4), low=round(lo, 4), high=round(hi, 4)))
    for m in methods:
        if m != base:
            d = np.array(draws[base]) - np.array(draws[m])
            lo, hi = interval(d)
            print(f"   {base} minus {m:15s} {point[base] - point[m]:+.2f}  [{lo:+.2f}, {hi:+.2f}]  share of resamples above 0: {np.mean(d > 0):.3f}")
            out.append(dict(data=title, quantity="F1 difference to PS-Follow", method=m, value=round(point[base] - point[m], 4), low=round(lo, 4), high=round(hi, 4)))


if __name__ == "__main__":
    out = []
    # ---------------- simulation, over time steps
    R = read("results_simulation_pairs.csv")
    names = {"psfollow": "PS-Follow", "dtw": "DTW relation", "cross_corr": "cross correlation", "tops": "TOPS"}
    cases = list(dict.fromkeys(r["case"] for r in R))
    idx = [np.array([i for i, r in enumerate(R) if r["case"] == c]) for c in cases]
    pos = np.array([r["true_direction"] != "none" for r in R])
    A = {m: {q: np.array([float(r[f"{m}_{q}"]) for r in R]) for q in ("right", "wrong", "cells")} for m in names}
    def score(m, sel):
        P, N = sel[pos[sel]], sel[~pos[sel]]
        return f1_steps(A[m]["right"][P], A[m]["wrong"][P], A[m]["cells"][P], A[m]["right"][N] + A[m]["wrong"][N])
    allidx = np.arange(len(R))
    point = {names[m]: score(m, allidx) for m in names}
    draws = {names[m]: [] for m in names}
    for _ in range(B):
        sel = np.concatenate(strata_draws(idx))
        for m in names:
            draws[names[m]].append(score(m, sel))
    report("Simulation, 840 pairs, over time steps", list(names.values()), point, draws, out)
    # ---------------- simulation, over pairs
    names2 = dict(names, pcmciplus="PCMCI+")
    Cc = {m: np.array([int(r[f"{m}_call"]) for r in R]) for m in names2}
    def score2(m, sel):
        right, calls = np.sum((Cc[m][sel] == 1) & pos[sel]), np.sum(Cc[m][sel] != 0)
        p, r = (right / calls if calls else np.nan), right / pos[sel].sum()
        return 2 * p * r / (p + r) if right else 0.0
    point = {names2[m]: score2(m, allidx) for m in names2}
    draws = {names2[m]: [] for m in names2}
    for _ in range(B):
        sel = np.concatenate(strata_draws(idx))
        for m in names2:
            draws[names2[m]].append(score2(m, sel))
    report("Simulation, 840 pairs, calls over pairs", list(names2.values()), point, draws, out)
    # ---------------- CAMELS, over time steps
    S = {r["id"]: r for r in read("results_camels_single.csv")}
    Bl = {r["id"]: r for r in read("results_camels_baselines.csv")}
    ids = sorted(S)
    rel = np.array([S[i]["kind"] == "observed" for i in ids])
    cols = {"PS-Follow": (S, "tool"), "DTW relation": (S, "dtw"), "cross correlation": (S, "cc"), "TOPS": (Bl, "tops")}
    V = {m: (np.array([float(src[i][k + "_right"]) for i in ids]), np.array([float(src[i][k + "_wrong"]) for i in ids])) for m, (src, k) in cols.items()}
    ones = np.ones(len(ids))
    def score3(m, sel):
        P, N = sel[rel[sel]], sel[~rel[sel]]
        return f1_steps(V[m][0][P], V[m][1][P], ones[P], V[m][0][N] + V[m][1][N])
    allidx = np.arange(len(ids))
    strata = [np.where(rel)[0], np.where(~rel)[0]]
    point = {m: score3(m, allidx) for m in V}
    draws = {m: [] for m in V}
    for _ in range(B):
        sel = np.concatenate(strata_draws(strata))
        for m in V:
            draws[m].append(score3(m, sel))
    report("CAMELS, 90 related and 180 unrelated pairs, over time steps", list(V), point, draws, out)
    # ---------------- fish, median F1 over trials
    F = read("results_fish_delta30_k1.csv")
    cols = {"PS-Follow": "f_psfollow", "DTW relation": "f_dtw", "cross correlation": "f_cross_corr"}
    X = {m: np.array([float(r[k]) for r in F]) for m, k in cols.items()}
    point = {m: float(np.median(X[m])) for m in X}
    draws = {m: [] for m in X}
    for _ in range(B):
        sel = rng.integers(0, len(F), len(F))
        for m in X:
            draws[m].append(float(np.median(X[m][sel])))
    report(f"Fish, median F1 over {len(F)} trials", list(X), point, draws, out)
    print(f"   trials with F1 of PS-Follow above the DTW relation: {int(np.sum(X['PS-Follow'] > X['DTW relation']))} of {len(F)}; above cross correlation: {int(np.sum(X['PS-Follow'] > X['cross correlation']))}")
    with open(os.path.join(RES, "results_intervals.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(out[0].keys())); w.writeheader(); w.writerows(out)
