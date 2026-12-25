"""How much do the results of PS-Follow depend on the fixed values of h and lambda? (The check behind the design h = delta, lambda = 1.)
Usage, from this folder. No path needs editing.
  python3 run_fixed_values.py sim       20 test pairs of every simulated case, spread over the noise levels
  python3 run_fixed_values.py real      the three real pairs
  python3 run_fixed_values.py camels    CAMELS. It stops after about 150 seconds and can be started again.
  python3 run_fixed_values.py fish      fish and baboons, with the gate of the experiment
  python3 run_fixed_values.py summary
Grid: h = delta / 2, delta, and 2 delta (at least 4 steps), and lambda = 0.3, 1, and 3. The same values for both searches.
The design is h = delta and lambda = 1. These values were set before any result of this kind was seen.
Scores: F1 over time steps. Simulation and CAMELS count the pairs with no direction as the negative class.
Writes ../results/results_fixed_values_<part>.csv, one row per pair (or per trial) and grid point."""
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
LAMS = [0.3, 1.0, 3.0]
HS = ["half", "one", "two"]


def grid(delta):
    hs = {"half": max(4, delta // 2), "one": max(4, delta), "two": max(4, 2 * delta)}
    return [(hn, ln, {r: dict(h=int(hs[hn]), lam=float(ln)) for r in TR.RELATIONS}) for hn in HS for ln in LAMS]


def pair_rows(tag, truth, name, U, W, delta, seed, seg=slice(None), win=None, shift=None):
    rows = []
    for g, (hn, ln, p) in enumerate(grid(delta)):
        a = TR.analyze(U, W, delta, np.random.default_rng(seed + 1000 * g), params=p, win=win, shift=shift, distance_test=True)
        d = a["windows"]["direction"][seg]
        rows.append(dict(case=tag, true_direction=truth, pair=name, h=hn, lam=ln, right=int(np.sum(d > 0)), wrong=int(np.sum(d < 0)), cells=d.size))
    return rows


def save(part, rows, mode="w"):
    path = os.path.join(OUT, f"results_fixed_values_{part}.csv")
    new = mode == "w" or not os.path.exists(path)
    with open(path, mode, newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        if new:
            w.writeheader()
        w.writerows(rows)


def sim_case(m):
    import run_simulation as RS
    T, delta = int(m["length"]), int(m["delta"])
    pairs = RS.load(m["file"])["test"]
    order = [j + 20 * b for j in range(20) for b in range(3)][:20]
    return [r for k in order for r in pair_rows(m["case"], m["true_direction"], f"test_{k:02d}", pairs[k][0], pairs[k][1], delta, 51000 + k, slice(150, T - 150))]


def run_sim():
    import run_simulation as RS
    with Pool(os.cpu_count()) as pool:
        save("sim", [r for part in pool.map(sim_case, RS.manifest(), chunksize=1) for r in part])


def run_real():
    import run_real_shape as R
    Uy, Wy, _ = R.load_yellowstone()
    pairs = [("yellowstone", Uy, Wy, 96), ("potomac",) + R.load_xy("potomac.csv.gz")[:2] + (48,), ("furnace",) + R.load_xy("furnace.csv.gz")[:2] + (6,)]
    save("real", [r for n, (name, U, W, d) in enumerate(pairs) for r in pair_rows(name, "y follows x", name, U, W, d, 52000 + n)])


def camels_one(args):
    import run_camels as C
    i, n = args
    U, W = C.load(i)
    k = i.split("_")[1]
    return pair_rows("camels " + k, "y follows x" if k == "observed" else "none", i, U, W, C.DELTA, 53000 + n, win=C.WIN, shift=C.SHIFT)


def run_camels():
    import run_camels as C
    path = os.path.join(OUT, "results_fixed_values_camels.csv")
    done = {r["pair"] for r in csv.DictReader(open(path))} if os.path.exists(path) else set()
    todo = [(i, n) for n, i in enumerate(C.ids()) if i not in done]
    t0, n = time.time(), 0
    with Pool(int(os.environ.get("CORES", os.cpu_count()))) as pool:
        for rows in pool.imap_unordered(camels_one, todo):
            save("camels", rows, "a"); n += 1
            if time.time() - t0 > 150:
                pool.terminate(); break
    print("all done" if n == len(todo) else f"{n} pairs added, {len(todo) - n} left")


def fish_group(case, name, S, pairs, delta, steps):
    T = len(S[0])
    win, shift = min(10 * delta, T - 2 * delta - 2), delta
    gate = {"position": dict(on=True), "shape": dict(on=False)}
    rows = []
    for hn, ln, p in grid(delta):
        c = np.zeros(3)
        for u, w in pairs:
            d = TR.analyze(S[u], S[w], delta, None, params=p, win=win, shift=shift, gate=gate)["windows"]["direction"][steps]
            c += [np.sum(d > 0), np.sum(d < 0), d.size]
        rows.append(dict(case=case, true_direction="y follows x", pair=name, h=hn, lam=ln, right=int(c[0]), wrong=int(c[1]), cells=int(c[2])))
    return rows


def fish_trial(path):
    from scipy.io import loadmat
    m = loadmat(path)
    trial = int("".join(ch for ch in os.path.basename(path) if ch.isdigit()))
    X, Y = m["TrajectoryXY"][0, 0].astype(float), m["TrajectoryXY"][0, 1].astype(float)
    X, Y = X - np.nanmean(X), Y - np.nanmean(Y)
    informed = m["InformedFishVec"].ravel().astype(bool)
    S = [np.ascontiguousarray(np.column_stack([X[i], Y[i]])) for i in range(X.shape[0])]
    return fish_group("fish", f"trial {trial}", S, [(u, w) for u in np.where(informed)[0] for w in np.where(~informed)[0]], 30, slice(None))


def run_fish():
    from scipy.io import loadmat
    from run_ablation import fill_previous
    key = lambda s: int("".join(ch for ch in os.path.basename(s) if ch.isdigit()))
    files = sorted(glob.glob(os.path.join(DATA, "fish", "TrajectoryXY*.mat")), key=key)
    with Pool(os.cpu_count()) as pool:
        rows = [r for part in pool.map(fish_trial, files, chunksize=1) for r in part]
    m = loadmat(os.path.join(DATA, "baboon", "BaboonAug2LeadXY.mat"))
    ids = m["ID16"].ravel().astype(int).tolist()
    st, ed = int(m["st"].squeeze()), int(m["ed"].squeeze())
    X, Y = m["TrajectoryXY"][0, 0].astype(float), m["TrajectoryXY"][0, 1].astype(float)
    if X.shape[1] != ed - st + 1:
        X, Y = X[:, st - 1:ed], Y[:, st - 1:ed]
    X, Y = fill_previous(X), fill_previous(Y)
    X, Y = X - np.nanmean(X), Y - np.nanmean(Y)
    S = [np.ascontiguousarray(np.column_stack([X[i], Y[i]])) for i in range(X.shape[0])]
    for name, lead, a, b in [("baboons ID 3", ids.index(3), 0, 100), ("baboons ID 1", ids.index(1), 199, 300)]:
        rows += fish_group(name, name, S, [(lead, w) for w in range(len(S)) if w != lead], 9, slice(a, b))
    save("fish", rows)


def f1(right, wrong, cells):
    p = right / (right + wrong) if right + wrong else float("nan")
    r = right / cells
    return 2 * p * r / (p + r) if right else 0.0


def table(title, score):
    print(f"== {title}: F1 for h = delta/2, delta, 2 delta (rows) and lambda = 0.3, 1, 3 (columns)")
    vals = []
    for hn in HS:
        row = [score(hn, ln) for ln in LAMS]; vals += row
        print(f"   h {hn:4s} " + "  ".join(f"{v:.2f}" for v in row))
    print(f"   lowest {min(vals):.2f}, highest {max(vals):.2f}, at h = delta and lambda = 1: {score('one', 1.0):.2f}")


def summary():
    S = lambda rows, k: sum(int(r[k]) for r in rows)
    def pooled(R):
        def score(hn, ln):
            g = [r for r in R if r["h"] == hn and float(r["lam"]) == ln]
            P, N = [r for r in g if r["true_direction"] != "none"], [r for r in g if r["true_direction"] == "none"]
            return f1(S(P, "right"), S(P, "wrong") + S(N, "right") + S(N, "wrong"), S(P, "cells"))
        return score
    for part, title in [("sim", "simulation, 280 pairs"), ("camels", "CAMELS")]:
        path = os.path.join(OUT, f"results_fixed_values_{part}.csv")
        if os.path.exists(path):
            table(title, pooled(list(csv.DictReader(open(path)))))
    path = os.path.join(OUT, "results_fixed_values_real.csv")
    if os.path.exists(path):
        R = list(csv.DictReader(open(path)))
        for c in dict.fromkeys(r["case"] for r in R):
            table(c, pooled([r for r in R if r["case"] == c]))
    path = os.path.join(OUT, "results_fixed_values_fish.csv")
    if os.path.exists(path):
        R = list(csv.DictReader(open(path)))
        F = [r for r in R if r["case"] == "fish"]
        table(f"fish, median over {len({r['pair'] for r in F})} trials", lambda hn, ln: float(np.median([f1(int(r["right"]), int(r["wrong"]), int(r["cells"])) for r in F if r["h"] == hn and float(r["lam"]) == ln])))
        for c in ("baboons ID 3", "baboons ID 1"):
            table(c, pooled([r for r in R if r["case"] == c]))


if __name__ == "__main__":
    {"sim": run_sim, "real": run_real, "camels": run_camels, "fish": run_fish, "summary": summary}[sys.argv[1] if len(sys.argv) > 1 else "summary"]()
