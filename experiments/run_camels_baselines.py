"""Three more baselines on the CAMELS pairs: TOPS, PCMCI, and PCMCI+.
Usage, from this folder. No path needs editing.
  python3 run_camels_baselines.py            run. It stops after about 150 seconds and can be started again.
                                             It skips the pairs that are done. Repeat until it prints "all done".
  python3 run_camels_baselines.py tops       compute the TOPS columns again for every pair (a few seconds)
  python3 run_camels_baselines.py summary    the tables from the result file
Needs: numpy, scipy, tigramite, and a C compiler. The pairs and the settings are those of run_camels.py
(maximum delay 45 days, window 450 days, shift 45 days). The true answer is "y follows x" for the 90 observed pairs
and "no relation" for the 180 shifted pairs.
  TOPS      tops.py with its defaults. Per pair: the share of time steps with each direction.
  PCMCI     pcmci_base.analyze. One direction and one lag per pair.
  PCMCI+    pcmci_base.analyze_plus. One direction and one lag per pair.
Writes ../results/results_camels_baselines.csv."""
import csv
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
import run_camels as C

OUT = os.path.join(C.OUT, "results_camels_baselines.csv")
FIELDS = ["id", "kind", "tops_right", "tops_wrong", "tops_delay", "pcmci_call", "pcmci_delay", "pcmciplus_call", "pcmciplus_delay", "pcmciplus_lag0", "seconds"]


def one(i):
    from baselines import tops
    from baselines import pcmci_base
    t = time.time()
    U, W = C.load(i)
    r = tops.analyze(U, W, C.DELTA, None, win=C.WIN, shift=C.SHIFT)
    a, b = C.shares(r["direction"])
    p, q = pcmci_base.analyze(U, W, C.DELTA), pcmci_base.analyze_plus(U, W, C.DELTA)
    return dict(id=i, kind=i.split("_")[1], tops_right=a, tops_wrong=b, tops_delay=float(np.median(r["delay"])), pcmci_call=p["direction"], pcmci_delay=p["delay"],
                pcmciplus_call=q["direction"], pcmciplus_delay=q["delay"], pcmciplus_lag0=q["lag0"], seconds=round(time.time() - t, 2))


def prf(right, calls, n):
    p = right / calls if calls else float("nan")
    r = right / n
    return f"{p:.2f} / {r:.2f} / {(2 * p * r / (p + r) if right else 0.0):.2f}"


def summary():
    R = list(csv.DictReader(open(OUT)))
    rel, un = [r for r in R if r["kind"] == "observed"], [r for r in R if r["kind"] != "observed"]
    f = lambda rows, k: np.array([float(r[k]) for r in rows])
    print(f"== {len(R)} pairs: {len(rel)} related, {len(un)} unrelated")
    right, wrong = f(rel, "tops_right").mean(), f(rel, "tops_wrong").mean()
    p = right / (right + wrong) if right + wrong else float("nan")
    print(f"TOPS over time steps, related pairs alone: {p:.2f} / {right:.2f} / {(2 * p * right / (p + right) if right else 0):.2f} | median delay {np.median(f(rel, 'tops_delay')):.1f} days")
    anyun = (f(un, "tops_right") + f(un, "tops_wrong")).mean()
    print(f"TOPS, unrelated pairs: share of time steps with any direction {anyun:.2f}")
    rs, ws = f(rel, "tops_right").sum(), f(rel, "tops_wrong").sum() + (f(un, "tops_right") + f(un, "tops_wrong")).sum()
    p = rs / (rs + ws) if rs + ws else float("nan"); rc = rs / len(rel)
    print(f"TOPS over time steps, unrelated pairs as the negative class: {p:.2f} / {rc:.2f} / {(2 * p * rc / (p + rc) if rs else 0):.2f}")
    tc = lambda rows: np.where(f(rows, "tops_right") >= 0.5, 1, np.where(f(rows, "tops_wrong") >= 0.5, -1, 0))
    calls = {"TOPS": (tc(rel), tc(un)), "PCMCI": (f(rel, "pcmci_call"), f(un, "pcmci_call")), "PCMCI+": (f(rel, "pcmciplus_call"), f(un, "pcmciplus_call"))}
    print("Over pairs (precision / recall / F1), a pair is right if the call is 'y follows x':")
    for m, (a, b) in calls.items():
        print(f"   {m:7s} {prf(int(np.sum(a == 1)), int(np.sum(a != 0) + np.sum(b != 0)), len(rel))} | related: right {int(np.sum(a == 1))}, wrong {int(np.sum(a == -1))}, none {int(np.sum(a == 0))} | unrelated pairs with a call: {int(np.sum(b != 0))} of {len(un)}")
    for m, k, c in [("PCMCI", "pcmci_delay", "pcmci_call"), ("PCMCI+", "pcmciplus_delay", "pcmciplus_call")]:
        d = f(rel, k)[f(rel, c) == 1]
        print(f"   {m} lag on the right calls: median {np.median(d) if len(d) else float('nan'):.0f} days")
    print(f"seconds per pair: {f(R, 'seconds').mean():.1f}")


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "summary":
        summary(); sys.exit()
    if len(sys.argv) > 1 and sys.argv[1] == "tops":
        from baselines import tops
        R = list(csv.DictReader(open(OUT)))
        for r in R:
            U, W = C.load(r["id"])
            t = tops.analyze(U, W, C.DELTA, None, win=C.WIN, shift=C.SHIFT)
            r["tops_right"], r["tops_wrong"] = C.shares(t["direction"])
            r["tops_delay"] = float(np.nanmedian(t["delay"]))
        with open(OUT, "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=FIELDS); w.writeheader(); w.writerows(R)
        print("TOPS columns updated for", len(R), "pairs"); sys.exit()
    os.makedirs(C.OUT, exist_ok=True)
    done = {r["id"] for r in csv.DictReader(open(OUT))} if os.path.exists(OUT) else set()
    todo = [i for i in C.ids() if i not in done]
    t0, n = time.time(), 0
    new = not os.path.exists(OUT)
    with open(OUT, "a", newline="") as fh, Pool(int(os.environ.get("CORES", "4"))) as pool:
        w = csv.DictWriter(fh, fieldnames=FIELDS)
        if new:
            w.writeheader()
        for row in pool.imap_unordered(one, todo):
            w.writerow(row); fh.flush(); n += 1
            if time.time() - t0 > 150:
                pool.terminate(); break
    print("all done" if n == len(todo) else f"{n} pairs added, {len(todo) - n} left")
