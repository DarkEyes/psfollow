"""TOPS with the mixed distance of Zhou and Sornette (2007), next to TOPS with the distance of the 2017 paper.
Usage, from this folder. No path needs editing.
  python3 run_tops_mixed.py sim       the simulated pairs (about one minute)
  python3 run_tops_mixed.py real      the three real pairs
  python3 run_tops_mixed.py camels    CAMELS
  python3 run_tops_mixed.py summary
The mixed distance is min[(X - Y)^2, (X + Y)^2]. It also fits a mirrored follower, so the slope of the test may have any sign.
All other settings are the defaults of tops.py. Writes ../results/results_tops_mixed_<part>.csv."""
import csv
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))          # the top folder of the repository
import numpy as np
from baselines import tops

OUT = os.path.join(HERE, "..", "results")
V = {"tops": "minus", "tops_mixed": "mixed"}


def call(d):
    return 1 if np.mean(d > 0) >= 0.5 else (-1 if np.mean(d < 0) >= 0.5 else 0)


def row(U, W, delta, seg=slice(None), win=None, shift=None):
    r = {}
    for name, dist in V.items():
        d = tops.analyze(U, W, delta, None, win=win, shift=shift, dist=dist)["direction"][seg]
        r[name + "_right"], r[name + "_wrong"], r[name + "_cells"], r[name + "_call"] = int(np.sum(d > 0)), int(np.sum(d < 0)), d.size, call(d)
    return r


def save(part, rows):
    with open(os.path.join(OUT, f"results_tops_mixed_{part}.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)


def run_sim():
    import run_simulation as RS
    rows = []
    for m in RS.manifest():
        T, delta = int(m["length"]), int(m["delta"])
        for k, (U, W) in enumerate(RS.load(m["file"])["test"]):
            rows.append(dict(case=m["case"], true_direction=m["true_direction"], pair=f"test_{k:02d}", **row(U, W, delta, slice(150, T - 150))))
    save("sim", rows)


def run_real():
    import run_real_shape as R
    Uy, Wy, _ = R.load_yellowstone()
    pairs = [("yellowstone", Uy, Wy, 96), ("potomac",) + R.load_xy("potomac.csv.gz")[:2] + (48,), ("furnace",) + R.load_xy("furnace.csv.gz")[:2] + (6,)]
    save("real", [dict(case=n, true_direction="y follows x", pair=n, **row(U, W, d)) for n, U, W, d in pairs])


def run_camels():
    import run_camels as C
    rows = []
    for i in C.ids():
        U, W = C.load(i)
        rows.append(dict(case="camels " + i.split("_")[1], true_direction="y follows x" if i.split("_")[1] == "observed" else "none", pair=i, **row(U, W, C.DELTA, win=C.WIN, shift=C.SHIFT)))
    save("camels", rows)


def prf(right, wrong, n):
    p = right / (right + wrong) if right + wrong else float("nan")
    r = right / n
    return f"{'no report' if p != p else format(p, '.2f')} / {r:.2f} / {(2 * p * r / (p + r) if right else 0.0):.2f}"


def summary():
    S = lambda rows, k: sum(int(r[k]) for r in rows)
    for part in ("sim", "real", "camels"):
        path = os.path.join(OUT, f"results_tops_mixed_{part}.csv")
        if not os.path.exists(path):
            continue
        R = list(csv.DictReader(open(path)))
        P, N = [r for r in R if r["true_direction"] != "none"], [r for r in R if r["true_direction"] == "none"]
        print(f"== {part}: {len(R)} pairs")
        for c in dict.fromkeys(r["case"] for r in R):
            rows = [r for r in R if r["case"] == c]
            if rows[0]["true_direction"] != "none":
                print(f"   {c:24s} " + " | ".join(f"{v} {prf(S(rows, v + '_right'), S(rows, v + '_wrong'), S(rows, v + '_cells'))}, calls {sum(int(r[v + '_call']) == 1 for r in rows)} right {sum(int(r[v + '_call']) == -1 for r in rows)} wrong" for v in V))
            else:
                print(f"   {c:24s} " + " | ".join(f"{v} any direction {(S(rows, v + '_right') + S(rows, v + '_wrong')) / S(rows, v + '_cells'):.2f}, pairs with a call {sum(int(r[v + '_call']) != 0 for r in rows)}" for v in V))
        for v in V:
            right, calls = sum(int(r[v + "_call"]) == 1 for r in P), sum(int(r[v + "_call"]) != 0 for r in R)
            p, rc = (right / calls if calls else float("nan")), right / len(P)
            print(f"   {v:11s} over time steps {prf(S(P, v + '_right'), S(P, v + '_wrong') + S(N, v + '_right') + S(N, v + '_wrong'), S(P, v + '_cells'))} | over pairs {p:.2f} / {rc:.2f} / {(2 * p * rc / (p + rc) if right else 0.0):.2f}")


if __name__ == "__main__":
    {"sim": run_sim, "real": run_real, "camels": run_camels, "summary": summary}[sys.argv[1] if len(sys.argv) > 1 else "summary"]()
