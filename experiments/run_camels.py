"""PS-Follow on the CAMELS pairs: daily rain (x, the known leader) and daily river flow (y) of 90 basins.
Usage, from this folder. No path needs editing.
  python3 run_camels.py single     one pair as the dataset. The run stops after about 150 seconds and can be
                                   started again. It skips the pairs that are done. Repeat until it prints "all done".
  python3 run_camels.py single fresh   the same, but the result file is started again from the first pair
  python3 run_camels.py gate       one gate per dataset: the 90 related pairs, and the 180 unrelated pairs
  python3 run_camels.py summary    the tables from the two result files

Data: ../data/camels/camels<30 or 60>_<kind>_<gauge>.csv.gz with the columns x, y and 6,575 days.
  observed   rain and flow of the same days. True answer: y follows x.
  shift5     the rain series shifted in a circle by 5 years. True answer: no relation.
  shift9     the same with 9 years.
Settings: maximum delay 45 days, window 450 days, shift 45 days, sigma 0.5, level k = 1, h = delta and lambda = 1.
Baselines with the same window, shift, and maximum delay: the DTW following relation of mFLICA (C port) and
windowed cross correlation.
Per pair, the result files hold the share of time steps with the direction "y follows x" (right) and with the
direction "x follows y" (wrong)."""
import csv
import glob
import gzip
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

DATA = os.path.join(HERE, "..", "data", "camels")
OUT = os.path.join(HERE, "..", "results")
DELTA, WIN, SHIFT = 45, 450, 45
BUDGET = 150.0


def ids():
    return sorted(os.path.basename(f)[:-7] for f in glob.glob(os.path.join(DATA, "camels*_*.csv.gz")))


def load(i):
    rows = gzip.open(os.path.join(DATA, i + ".csv.gz"), "rt").read().strip().split("\n")[1:]
    a = np.array([[float(v) for v in r.split(",")] for r in rows])
    return np.ascontiguousarray(a[:, 0]), np.ascontiguousarray(a[:, 1])


def shares(d):
    d = np.asarray(d, dtype=float)
    return float(np.mean(d > 0)), float(np.mean(d < 0))


def baselines(U, W):
    dtw = shares(ffr.mflica_following(U, W, WIN, SHIFT, band_frac=DELTA / WIN)["direction"])
    cc = shares(np.sign(ffr.windowed_cross_correlation(U, W, DELTA, WIN, SHIFT)["delay"]))
    return dict(dtw_right=dtw[0], dtw_wrong=dtw[1], cc_right=cc[0], cc_wrong=cc[1])


def one_single(args):
    i, seed = args
    t = time.time()
    U, W = load(i)
    a = TR.analyze(U, W, DELTA, np.random.default_rng(seed), win=WIN, shift=SHIFT, distance_test=True)
    w = a["windows"]
    rel = w["relation"]
    rep = np.where(rel == 1, a["position"]["delay"], np.where(rel == 2, a["shape"]["delay"], np.nan))
    rep = rep[w["direction"] != 0]
    r, x = shares(w["direction"])
    return dict(id=i, kind=i.split("_")[1], n=len(U), tool_right=r, tool_wrong=x, **baselines(U, W), p_distance=a["position"]["p_value"], p_correlation=a["shape"]["p_value"],
                position_steps=float(np.mean(rel == 1)), shape_steps=float(np.mean(rel == 2)), sign=float(np.ravel(a["signs"])[0]),
                median_delay=float(np.nanmedian(rep)) if np.isfinite(rep).any() else float("nan"), seconds=round(time.time() - t, 2))


def run_single():
    path = os.path.join(OUT, "results_camels_single.csv")
    fresh = "fresh" in sys.argv
    done = {r["id"] for r in csv.DictReader(open(path))} if os.path.exists(path) and not fresh else set()
    todo = [(i, 2400 + n) for n, i in enumerate(ids()) if i not in done]
    t0, new = time.time(), 0
    with Pool(4) as pool:
        for b in range(0, len(todo), 8):
            if time.time() - t0 > BUDGET:
                break
            rows = pool.map(one_single, todo[b:b + 8], chunksize=1)
            first = not os.path.exists(path) or (fresh and new == 0)
            with open(path, "w" if first else "a", newline="") as f:
                w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
                if first:
                    w.writeheader()
                w.writerows(rows)
            new += len(rows)
    left = len(todo) - new
    print(f"{new} pairs in {time.time() - t0:.0f} s, {left} left" + ("" if left else ". all done"))


def fit_gate(args):
    i, p, gate = args
    U, W = load(i)
    w = TR.analyze(U, W, DELTA, np.random.default_rng(1), params=p, win=WIN, shift=SHIFT, gate=gate)["windows"]
    r, x = shares(w["direction"])
    return dict(id=i, kind=i.split("_")[1], n=len(U), tool_right=r, tool_wrong=x, position_steps=float(np.mean(w["relation"] == 1)), shape_steps=float(np.mean(w["relation"] == 2)))


def run_gate():
    rows = []
    for name, kinds, seed in [("related", ("observed",), 2501), ("unrelated", ("shift5", "shift9"), 2502)]:
        t0 = time.time()
        members = [i for i in ids() if i.split("_")[1] in kinds]
        rng = np.random.default_rng(seed)
        sample = [load(members[k]) for k in sorted(rng.choice(len(members), 20, replace=False))]        # 20 pairs, no labels inside a dataset
        p = TR.default_params(DELTA, len(sample[0][0]))
        gate = TR.population_gate(sample, DELTA, p, rng)
        with Pool(4) as pool:
            part = pool.map(fit_gate, [(i, p, gate) for i in members], chunksize=4)
        for r in part:
            r.update(dataset=name, distance_pass=gate["position"]["pass_rate"], distance_on=gate["position"]["on"], correlation_pass=gate["shape"]["pass_rate"], correlation_on=gate["shape"]["on"])
        rows += part
        print(f"{name}: {len(members)} pairs, gate distance {gate['position']['pass_rate']:.2f} {'on' if gate['position']['on'] else 'off'}, "
              f"correlation {gate['shape']['pass_rate']:.2f} {'on' if gate['shape']['on'] else 'off'}, {time.time() - t0:.0f} s")
    with open(os.path.join(OUT, "results_camels_gate.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)


def prf(right, wrong):
    right, wrong = float(np.mean(right)), float(np.mean(wrong))
    p = right / (right + wrong) if right + wrong > 0 else float("nan")
    return p, right, (2 * p * right / (p + right) if right > 0 else 0.0)


def both(rr, rw, ur, uw):
    """Scores with the unrelated pairs as the negative class, from the shares of time steps per pair (right, wrong).
    Call over a pair: a direction on at least half of its time steps. Every call on an unrelated pair is wrong."""
    right, wrong = rr.sum(), rw.sum() + ur.sum() + uw.sum()
    p, r = right / (right + wrong) if right + wrong else float("nan"), right / len(rr)
    cr, cw = int(np.sum(rr >= 0.5)), int(np.sum(rw >= 0.5)) + int(np.sum((ur >= 0.5) | (uw >= 0.5)))
    cp, cc = cr / (cr + cw) if cr + cw else float("nan"), cr / len(rr)
    return (f"{p:.2f} / {r:.2f} / {(2 * p * r / (p + r) if right else 0.0):.2f} | {cp:.2f} / {cc:.2f} / {(2 * cp * cc / (cp + cc) if cr else 0.0):.2f} "
            f"({cr} right and {int(np.sum(rw >= 0.5))} wrong of {len(rr)} related pairs, {int(np.sum((ur >= 0.5) | (uw >= 0.5)))} calls on {len(ur)} unrelated pairs)")


def summary():
    col = lambda rows, k: np.array([float(r[k]) for r in rows])
    S = list(csv.DictReader(open(os.path.join(OUT, "results_camels_single.csv"))))
    print(f"== one pair as the dataset, {len(S)} pairs")
    rel = [r for r in S if r["kind"] == "observed"]
    for m, name in [("tool", "PS-Follow"), ("dtw", "DTW following relation"), ("cc", "windowed cross correlation")]:
        p, r, f = prf(col(rel, m + "_right"), col(rel, m + "_wrong"))
        print(f"   related, {len(rel)} pairs  {name:27s} precision {p:.2f}  recall {r:.2f}  F1 {f:.2f}")
    print(f"   related: distance test passes in {np.mean(col(rel, 'p_distance') <= 0.05):.2f} of the pairs, correlation test in {np.mean(col(rel, 'p_correlation') <= 0.05):.2f} | "
          f"share of time steps: position {col(rel, 'position_steps').mean():.2f}, shape {col(rel, 'shape_steps').mean():.2f} | median delay {np.nanmedian(col(rel, 'median_delay')):.1f} days | "
          f"mirrored sign in {np.mean(col(rel, 'sign') < 0):.2f} of the pairs")
    for kind in ("shift5", "shift9"):
        un = [r for r in S if r["kind"] == kind]
        print(f"   unrelated {kind}, {len(un)} pairs: share of time steps with any direction: PS-Follow {np.mean(col(un, 'tool_right') + col(un, 'tool_wrong')):.2f}, "
              f"DTW {np.mean(col(un, 'dtw_right') + col(un, 'dtw_wrong')):.2f}, cross correlation {np.mean(col(un, 'cc_right') + col(un, 'cc_wrong')):.2f} | "
              f"pairs with any direction from PS-Follow {np.mean(col(un, 'tool_right') + col(un, 'tool_wrong') > 0):.2f} | "
              f"distance test passes {np.mean(col(un, 'p_distance') <= 0.05):.2f}, correlation test {np.mean(col(un, 'p_correlation') <= 0.05):.2f}")
    un = [r for r in S if r["kind"] != "observed"]
    print("   both classes, the unrelated pairs as the negative class (precision / recall / F1): over time steps | calls over pairs")
    for m, name in [("tool", "PS-Follow"), ("dtw", "DTW following relation"), ("cc", "windowed cross correlation")]:
        print(f"      {name:27s} {both(col(rel, m + '_right'), col(rel, m + '_wrong'), col(un, m + '_right'), col(un, m + '_wrong'))}")
    gp = os.path.join(OUT, "results_camels_gate.csv")
    if os.path.exists(gp):
        G = list(csv.DictReader(open(gp)))
        gr, gu = [r for r in G if r["dataset"] == "related"], [r for r in G if r["dataset"] == "unrelated"]
        print(f"      {'PS-Follow, one gate per class':27s} {both(col(gr, 'tool_right'), col(gr, 'tool_wrong'), col(gu, 'tool_right'), col(gu, 'tool_wrong'))}")
        print("== one gate per dataset")
        for name in ("related", "unrelated"):
            g = [r for r in G if r["dataset"] == name]
            p, r, f = prf(col(g, "tool_right"), col(g, "tool_wrong"))
            head = f"   {name}, {len(g)} pairs: gate distance {float(g[0]['distance_pass']):.2f} {'on' if g[0]['distance_on'] == 'True' else 'off'}, correlation {float(g[0]['correlation_pass']):.2f} {'on' if g[0]['correlation_on'] == 'True' else 'off'} | "
            print(head + (f"PS-Follow precision {p:.2f}  recall {r:.2f}  F1 {f:.2f}" if name == "related" else f"share of time steps with any direction {np.mean(col(g, 'tool_right') + col(g, 'tool_wrong')):.2f}"))


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    {"single": run_single, "gate": run_gate, "summary": summary}[sys.argv[1] if len(sys.argv) > 1 else "summary"]()
