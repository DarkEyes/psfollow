"""The competing-path gap of Corollary 4.2 on the windows of real and simulated pairs.
Usage, from this folder. No path needs editing. Needs numpy and a C compiler.
  python3 run_vote_gap.py real       Yellowstone, Potomac, and the gas furnace (about 2 minutes)
  python3 run_vote_gap.py sim        the 840 simulated pairs (about 15 minutes on two cores)
  python3 run_vote_gap.py summary    the tables from ../results/results_vote_gap_real.csv and results_vote_gap_sim.csv.gz
For each pair and each search (position and shape), every report window with a vote for a direction gets its gap:
the optimum of the path objective minus the best objective of a path whose vote fails in this window
(vote_gap.py). The windows, the tables, the penalty, and sigma = 0.5 are those of the package. No screen and no
priority between the searches is applied to the votes. The column "pass" says whether the search passes the shift
screen for the pair.
  gap per step   the gap divided by the number of time steps of the window
  right          the vote equals the reference direction; a vote on a pair with no direction is "false"
  separation     the chance that a random right window has a larger gap than a random wrong or false window (0.5 = none)"""
import csv
import datetime as dt
import gzip
import os
import sys
from multiprocessing import Pool

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))
import numpy as np

RES = os.path.join(HERE, "..", "results")
FIELDS = ["data", "case", "pair", "search", "pass", "reference", "start", "steps", "centers", "direction", "vote", "gap"]
SEARCHES = ("position", "shape")


def pair_rows(data, case, pair, U, W, delta, reference, seed):
    import vote_gap as VG
    from psfollow import core as TR
    T = len(U)
    a = TR.analyze(U, W, delta, np.random.default_rng(seed))
    rows = []
    for r in SEARCHES:
        tab, t0, t1 = VG.search_table(U, W, delta, r, a["params"], a["signs"])
        for w in VG.window_gaps(tab, t0, t1, a[r]["delay"], T, 10 * delta, delta):
            rows.append(dict(data=data, case=case, pair=pair, search=r, **{"pass": int(a[r]["p_value"] <= 0.05)}, reference=reference, start=w["start"],
                             steps=w["last"] - w["first"], centers=tab.n, direction=w["direction"], vote=round(w["vote"], 4), gap=round(w["gap"], 6)))
    return rows


def sim_case(m):
    import run_simulation as RS
    ref = 0 if m["true_direction"] == "none" else 1
    rows = []
    for k, (U, W) in enumerate(RS.load(m["file"])["test"]):
        rows += pair_rows("simulation", m["case"], k, U, W, int(m["delta"]), ref, 24000 + 100 * hash_case(m["case"]) + k)
    return rows


def hash_case(name):
    import run_simulation as RS
    return [x["case"] for x in RS.manifest()].index(name)


def write(name, rows):
    os.makedirs(RES, exist_ok=True)
    with (gzip.open if name.endswith(".gz") else open)(os.path.join(RES, name), "wt", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS); w.writeheader(); w.writerows(rows)


def read(name):
    p = os.path.join(RES, name)
    R = list(csv.DictReader((gzip.open if name.endswith(".gz") else open)(p, "rt", newline=""))) if os.path.exists(p) else []
    for r in R:
        for k in ("pass", "reference", "start", "steps", "centers", "direction"):
            r[k] = int(r[k])
        r["gap"] = float(r["gap"]); r["per_step"] = r["gap"] / r["steps"]
        r["kind"] = "false" if r["reference"] == 0 else ("right" if r["direction"] == r["reference"] else "wrong")
    return R


def separation(good, bad):
    """The chance that a value of good is above a value of bad, with half a point for a tie."""
    if not len(good) or not len(bad):
        return float("nan")
    good, bad = np.sort(np.asarray(good)), np.sort(np.asarray(bad))
    below = np.searchsorted(bad, good, side="left"); ties = np.searchsorted(bad, good, side="right") - below
    return float((below.sum() + 0.5 * ties.sum()) / (len(good) * len(bad)))


def line(label, v):
    v = np.asarray(v)
    if not len(v):
        return f"   {label:44s} no window"
    q = np.percentile(v, [25, 50, 75])
    return f"   {label:44s} windows {len(v):6d} | gap per step: median {q[1]:.3f}, quartiles {q[0]:.3f} to {q[2]:.3f} | gap of zero in {np.mean(v <= 1e-9):.2f} | below 0.01 in {np.mean(v < 0.01):.2f}"


def summary():
    R = read("results_vote_gap_real.csv")
    if R:
        print("== Real pairs. Gap per time step of the window, by search and by the vote against the reference direction")
        for data in ("yellowstone", "potomac", "furnace"):
            for s in SEARCHES:
                rows = [r for r in R if r["data"] == data and r["search"] == s]
                if not rows:
                    print(f"   {data}, {s}: no window with a vote"); continue
                right, wrong = [r["per_step"] for r in rows if r["kind"] == "right"], [r["per_step"] for r in rows if r["kind"] == "wrong"]
                print(line(f"{data}, {s} (pass {rows[0]['pass']}), right votes", right))
                print(line(f"{data}, {s}, wrong votes", wrong) + (f" | separation {separation(right, wrong):.2f}" if right and wrong else ""))
        Y = [r for r in R if r["data"] == "yellowstone" and r["search"] == "position"]
        if Y:
            print("== Yellowstone, position search, by the month of the start of the window: wrong votes of all votes, median gap per step of the right and of the wrong votes")
            t0 = dt.datetime(2019, 4, 1)
            for month in range(4, 11):
                rows = [r for r in Y if (t0 + dt.timedelta(minutes=15 * r["start"])).month == month]
                rg, wg = [r["per_step"] for r in rows if r["kind"] == "right"], [r["per_step"] for r in rows if r["kind"] == "wrong"]
                med = lambda v: f"{np.median(v):.3f}" if v else "none"
                print(f"   month {month:2d}: {len(wg):3d} of {len(rows):3d} | right {med(rg)} | wrong {med(wg)}")
            for thr in (0.01, 0.02, 0.05):
                keep = [r for r in Y if r["per_step"] >= thr]
                print(f"   windows with a gap per step of at least {thr}: {len(keep)} of {len(Y)}, wrong among them {sum(r['kind'] == 'wrong' for r in keep)} (of {sum(r['kind'] == 'wrong' for r in Y)} wrong windows in all)")
    S = read("results_vote_gap_sim.csv.gz")
    if S:
        print("== Simulation, 840 pairs. Votes of each search with no screen and no priority")
        for s in SEARCHES:
            rows = [r for r in S if r["search"] == s]
            g = {k: [r["per_step"] for r in rows if r["kind"] == k] for k in ("right", "wrong", "false")}
            for k in ("right", "wrong", "false"):
                print(line(f"{s}, {k} votes", g[k]))
            print(f"   {s}: separation of right from wrong {separation(g['right'], g['wrong']):.2f}, of right from false {separation(g['right'], g['false']):.2f}, of right from wrong or false {separation(g['right'], g['wrong'] + g['false']):.2f}")
            p = [r for r in rows if r["pass"]]
            gp = {k: [r["per_step"] for r in p if r["kind"] == k] for k in ("right", "wrong", "false")}
            print(f"   {s}, pairs that pass the screen only: right {len(gp['right'])}, wrong {len(gp['wrong'])}, false {len(gp['false'])} windows | separation of right from wrong or false {separation(gp['right'], gp['wrong'] + gp['false']):.2f}")
            for thr in (0.01, 0.05, 0.1):
                keep = [r for r in rows if r["per_step"] >= thr]
                n_bad = sum(r["kind"] != "right" for r in rows)
                print(f"   {s}, gap per step of at least {thr}: keeps {sum(r['kind'] == 'right' for r in keep) / max(1, len(g['right'])):.2f} of the right votes and {sum(r['kind'] != 'right' for r in keep) / max(1, n_bad):.2f} of the wrong or false votes")


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "summary"
    if mode == "real":
        import run_real_shape as R
        Uy, Wy, _ = R.load_yellowstone()
        rows = []
        for n, (name, U, W, delta) in enumerate([("yellowstone", Uy, Wy, 96), ("potomac",) + R.load_xy("potomac.csv.gz")[:2] + (48,), ("furnace",) + R.load_xy("furnace.csv.gz")[:2] + (6,)]):
            rows += pair_rows(name, "", 0, U, W, delta, 1, 24900 + n)
        write("results_vote_gap_real.csv", rows)
    elif mode == "sim":
        import run_simulation as RS
        with Pool(os.cpu_count()) as pool:
            parts = pool.map(sim_case, RS.manifest(), chunksize=1)
        write("results_vote_gap_sim.csv.gz", [r for p in parts for r in p])
    summary()
