"""PS-Follow with one part switched off at a time.
Usage, from this folder. No path needs editing.
  python3 run_ablation.py sim       the simulated pairs of Tables 1 and 2 (about three minutes on two cores)
  python3 run_ablation.py real      the three real pairs
  python3 run_ablation.py camels    CAMELS. It stops after about 150 seconds and can be started again.
                                    "camels fresh" starts the result file again.
  python3 run_ablation.py fish      fish and baboons (needs scipy; about three minutes on two cores)
  python3 run_ablation.py summary   the tables from the result files

Versions
  full              PS-Follow as in the paper
  distance alone    the correlation search is off. The distance search keeps its test.
  correlation alone the distance search is off. The correlation search keeps its test.
  no test           both searches are on for every pair, and sigma alone decides
  shape first       the report asks the correlation search first, and the distance search second
For the simulated pairs, the three real pairs, and CAMELS, "full" judges each pair alone. For the fish and the baboons,
"full" uses the gate of the experiment as in run_fish.py (fish: distance search on, correlation search off; baboons:
both searches on), and two more versions are shown: "both searches on" and "each pair judged alone".
The effect of h and lambda, and of a calibration of them, is in run_fixed_values.py.
Writes ../results/results_ablation_<part>.csv."""
import csv
import glob
import os
import sys
import time
import warnings
from multiprocessing import Pool

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))          # the top folder of the repository
warnings.filterwarnings("ignore")
import numpy as np
from psfollow import core as TR

OUT = os.path.join(HERE, "..", "results")
DATA = os.path.join(HERE, "..", "data")
ON = {"position": dict(on=True, pass_rate=1.0), "shape": dict(on=True, pass_rate=1.0)}
VERSIONS = ["full", "distance_alone", "correlation_alone", "no_test", "shape_first"]


def shape_first(a, win, shift, tested=True):
    """The report with the order turned: shape if the correlation search reports, else position."""
    dp, ep = TR.window_rule(a["position"]["delay"], win, shift)
    ds, es = TR.window_rule(a["shape"]["delay"], win, shift)
    if tested and a["position"]["p_value"] > 0.05:
        dp, ep = np.zeros_like(dp), np.zeros_like(ep)
    if tested and a["shape"]["p_value"] > 0.05:
        ds, es = np.zeros_like(ds), np.zeros_like(es)
    sh = (ds != 0) | es
    return np.where(sh, ds, dp)


def versions(U, W, delta, rng, win=None, shift=None):
    """Direction per time step for every version. One pair is judged alone."""
    win, shift = win or 10 * delta, shift or delta
    a = TR.analyze(U, W, delta, rng, win=win, shift=shift, distance_test=True)
    alone = lambda r: TR.window_rule(a[r]["delay"], win, shift)[0] if a[r]["p_value"] <= 0.05 else np.zeros(len(U))
    return {"full": a["windows"]["direction"], "distance_alone": alone("position"), "correlation_alone": alone("shape"),
            "no_test": TR.report_windows(a, win, shift, TR.SIGMA, gate=ON)["direction"], "shape_first": shape_first(a, win, shift)}


def call(d):
    return 1 if np.mean(d > 0) >= 0.5 else (-1 if np.mean(d < 0) >= 0.5 else 0)


def stats(D, seg=slice(None)):
    row = {}
    for v, d in D.items():
        d = np.asarray(d, float)[seg]
        row[v + "_right"], row[v + "_wrong"], row[v + "_cells"], row[v + "_call"] = int(np.sum(d > 0)), int(np.sum(d < 0)), d.size, call(d)
    return row


def save(name, rows):
    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, name), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)


# ---------------------------------------------------------------- simulated pairs
def sim_case(args):
    import run_simulation as RS
    m, index = args
    delta, T = int(m["delta"]), int(m["length"])
    rs = np.random.default_rng(21900 + 100 * len(m["family"]) + index)          # as in run_simulation.py, so "full" repeats Table 1
    rows = []
    for k, (U, W) in enumerate(RS.load(m["file"])["test"]):
        rows.append(dict(case=m["case"], true_direction=m["true_direction"], pair=f"test_{k:02d}", **stats(versions(U, W, delta, rs), slice(150, T - 150))))
    return rows


def run_sim():
    import run_simulation as RS
    man, jobs = RS.manifest(), []
    for family in dict.fromkeys(m["family"] for m in man):
        jobs += [(m, i) for i, m in enumerate(m for m in man if m["family"] == family)]
    with Pool(os.cpu_count()) as pool:
        rows = [r for part in pool.map(sim_case, jobs, chunksize=1) for r in part]
    save("results_ablation_sim.csv", rows)


# ---------------------------------------------------------------- real pairs
def run_real():
    import run_real_shape as R
    Uy, Wy, _ = R.load_yellowstone()
    pairs = [("yellowstone", Uy, Wy, 96), ("potomac",) + R.load_xy("potomac.csv.gz")[:2] + (48,), ("furnace",) + R.load_xy("furnace.csv.gz")[:2] + (6,)]
    rows = []
    for n, (name, U, W, delta) in enumerate(pairs):
        D = versions(U, W, delta, np.random.default_rng(2301 + n))      # the seed of run_real_shape.py, so "full" repeats its numbers
        rows.append(dict(case=name, true_direction="y follows x", pair=name, **stats(D)))
    save("results_ablation_real.csv", rows)


def camels_one(args):
    import run_camels as C
    i, seed = args
    U, W = C.load(i)
    D = versions(U, W, C.DELTA, np.random.default_rng(seed), win=C.WIN, shift=C.SHIFT)
    return dict(case="camels " + i.split("_")[1], true_direction="y follows x" if i.split("_")[1] == "observed" else "none", pair=i, **stats(D))


def run_camels():
    import run_camels as C
    path = os.path.join(OUT, "results_ablation_camels.csv")
    fresh = len(sys.argv) > 2 and sys.argv[2] == "fresh"                          # "camels fresh" starts the result file again
    done = {r["pair"] for r in csv.DictReader(open(path))} if os.path.exists(path) and not fresh else set()
    todo = [(i, 2400 + n) for n, i in enumerate(C.ids()) if i not in done]      # the seeds of run_camels.py, so "full" repeats its numbers
    t0, n, new = time.time(), 0, fresh or not os.path.exists(path)
    with open(path, "w" if fresh else "a", newline="") as fh, Pool(int(os.environ.get("CORES", os.cpu_count()))) as pool:
        w = None
        for row in pool.imap_unordered(camels_one, todo):
            if w is None:
                w = csv.DictWriter(fh, fieldnames=list(row.keys()))
                if new:
                    w.writeheader()
            w.writerow(row); fh.flush(); n += 1
            if time.time() - t0 > 150:
                pool.terminate(); break
    print("all done" if n == len(todo) else f"{n} pairs added, {len(todo) - n} left")


# ---------------------------------------------------------------- fish and baboons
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


FISH_VERSIONS = ["full", "distance_alone", "correlation_alone", "both_on", "shape_first", "each_pair_alone"]
GATES = {"distance_alone": (True, False), "correlation_alone": (False, True), "both_on": (True, True)}


def group(S, pairs, delta, seed, steps, gate):
    """Time steps right, wrong, and all, per version, for one trial or one interval. The gate is the gate of the experiment."""
    T = len(S[0])
    win, shift = min(10 * delta, T - 2 * delta - 2), delta
    rng = np.random.default_rng(seed)
    cnt = {v: np.zeros(3) for v in FISH_VERSIONS}
    def add(v, d):
        d = np.asarray(d)[steps]
        cnt[v] += [np.sum(d > 0), np.sum(d < 0), d.size]
    for u, w in pairs:
        a = TR.analyze(S[u], S[w], delta, rng, win=win, shift=shift, distance_test=True)
        add("full", TR.report_windows(a, win, shift, TR.SIGMA, gate=gate)["direction"])
        for v, (gp, gs) in GATES.items():
            add(v, TR.report_windows(a, win, shift, TR.SIGMA, gate={"position": dict(on=gp), "shape": dict(on=gs)})["direction"])
        add("shape_first", shape_first(a, win, shift, tested=False))          # both searches on, the correlation search asked first
        add("each_pair_alone", a["windows"]["direction"])
    row = {}
    for v, (right, wrong, cells) in cnt.items():
        pr = right / (right + wrong) if right + wrong else float("nan")
        rc = right / cells
        row[v + "_precision"], row[v + "_recall"], row[v + "_f1"] = pr, rc, (2 * pr * rc / (pr + rc) if right else 0.0)
    return row


def fish_trial(args):
    import run_fish as F
    path, gate = args
    S, pairs = F.load_trial(path, 1)
    return dict(case="fish", group=f"trial {F.trial_id(path)}", pairs=len(pairs), **group(S, pairs, 30, F.trial_id(path), slice(None), gate))


def run_fish():
    from scipy.io import loadmat
    import run_fish as F
    files = sorted(glob.glob(os.path.join(DATA, "fish", "TrajectoryXY*.mat")), key=F.trial_id)
    with Pool(os.cpu_count()) as pool:
        v = np.array(pool.map(F.votes, [(f, 30, 1) for f in files], chunksize=1))          # the gate of the experiment, as in run_fish.py
        rate = v[:, :2].sum(axis=0) / v[:, 2].sum()
        gate = {"position": dict(on=bool(rate[0] > 0.5)), "shape": dict(on=bool(rate[1] > 0.5))}
        rows = pool.map(fish_trial, [(f, gate) for f in files], chunksize=1)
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
    for name, lead, a, b in [("others follow ID 3, steps 1-100", ids.index(3), 0, 100), ("others follow ID 1, steps 200-300", ids.index(1), 199, 300)]:
        pairs = [(lead, w) for w in range(len(S)) if w != lead]
        rows.append(dict(case="baboons", group=name, pairs=len(pairs), **group(S, pairs, 9, 2, slice(a, b), gate)))
    save("results_ablation_fish.csv", rows)


# ---------------------------------------------------------------- tables
def prf(right, wrong, n):
    p = right / (right + wrong) if right + wrong else float("nan")
    r = right / n
    return f"{p:.2f} / {r:.2f} / {(2 * p * r / (p + r) if right else 0.0):.2f}"


def summary():
    S = lambda rows, k: sum(int(r[k]) for r in rows)
    for part, title in [("sim", "simulated pairs"), ("real", "three real pairs"), ("camels", "CAMELS")]:
        path = os.path.join(OUT, f"results_ablation_{part}.csv")
        if not os.path.exists(path):
            continue
        R = list(csv.DictReader(open(path)))
        P, N = [r for r in R if r["true_direction"] != "none"], [r for r in R if r["true_direction"] == "none"]
        print(f"== {title}: {len(R)} pairs. Precision / recall / F1 over time steps, pairs with no direction as the negative class")
        for v in VERSIONS:
            line = f"   {v:18s} {prf(S(P, v + '_right'), S(P, v + '_wrong') + S(N, v + '_right') + S(N, v + '_wrong'), S(P, v + '_cells'))}"
            if N:
                line += f" | share of time steps with a direction on pairs with none: {(S(N, v + '_right') + S(N, v + '_wrong')) / S(N, v + '_cells'):.2f}"
            right, calls = sum(int(r[v + "_call"]) == 1 for r in P), sum(int(r[v + "_call"]) != 0 for r in R)
            print(line + f" | over pairs: {right} right of {calls} calls, {len(P)} pairs with a direction")
        if part in ("sim", "real"):
            print("   F1 over time steps per case (pairs with a direction), or share with any direction:")
            for c in dict.fromkeys(r["case"] for r in R):
                rows = [r for r in R if r["case"] == c]
                if rows[0]["true_direction"] != "none":
                    print(f"      {c:24s} " + " | ".join(f"{v} {prf(S(rows, v + '_right'), S(rows, v + '_wrong'), S(rows, v + '_cells')).split(' / ')[2]}" for v in VERSIONS))
                else:
                    print(f"      {c:24s} " + " | ".join(f"{v} {(S(rows, v + '_right') + S(rows, v + '_wrong')) / S(rows, v + '_cells'):.2f}" for v in VERSIONS))
    path = os.path.join(OUT, "results_ablation_fish.csv")
    if os.path.exists(path):
        R = list(csv.DictReader(open(path)))
        F = [r for r in R if r["case"] == "fish"]
        vs = FISH_VERSIONS
        print(f"== fish: median over {len(F)} trials (precision / recall / F1)")
        for v in vs:
            print(f"   {v:18s} " + " / ".join(f"{np.nanmedian([float(r[v + '_' + q]) for r in F]):.2f}" for q in ("precision", "recall", "f1")))
        for r in [r for r in R if r["case"] == "baboons"]:
            print(f"== baboons, {r['group']}: " + " | ".join(f"{v} {float(r[v + '_precision']):.2f} / {float(r[v + '_recall']):.2f} / {float(r[v + '_f1']):.2f}" for v in vs))


if __name__ == "__main__":
    part = sys.argv[1] if len(sys.argv) > 1 else "summary"
    {"sim": run_sim, "real": run_real, "camels": run_camels, "fish": run_fish, "summary": summary}[part]()
