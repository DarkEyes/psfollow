"""Time of the mFLICA R package on fish pairs, and a check of our C port of its following relation against it.
Usage, from this folder. No path needs editing. Needs numpy, scipy, a C compiler, and R (the command Rscript).
  python3 time_mflica_r.py                       with the installed R package: install.packages("mFLICA") in R
  python3 time_mflica_r.py /path/to/mFLICA/R     with the R files of a clone of https://github.com/DarkEyes/mFLICA
  python3 time_mflica_r.py summary               the table from the result file that is there

Pairs: the first five labeled pairs of fish trial 1 (a trained fish as the leader and another fish), 597 steps, 2 dimensions.
Windows: length 300 and shift 30, as for the fish at the maximum delay 30. The band of the package is 0.1 times the window.
For every window, the R function followingRelation() of the package gives the following value. The time of a pair is the
sum over its windows. The C port (psfollow/ffr.c) runs on the same windows.
Writes ../results/results_mflica_r_timing.csv (one row per pair)."""
import csv
import os
import subprocess
import sys
import tempfile
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))          # the top folder of the repository
import numpy as np

OUT = os.path.join(HERE, "..", "results", "results_mflica_r_timing.csv")
WIN, SHIFT, PAIRS = 300, 30, 5


def summary():
    R = list(csv.DictReader(open(OUT)))
    r, c = np.array([float(x["r_package_ms"]) for x in R]), np.array([float(x["c_port_ms"]) for x in R])
    print(f"== {len(R)} fish pairs, {R[0]['windows']} windows of length {WIN} per pair ({R[0]['r_version']})")
    print(f"   mFLICA R package: median {np.median(r):,.0f} ms per pair (from {r.min():,.0f} to {r.max():,.0f})")
    print(f"   C port          : median {np.median(c):.2f} ms per pair")
    print(f"   largest difference of a following value between the two: {max(float(x['max_abs_difference']) for x in R):.2e}")


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "summary":
        summary(); sys.exit()
    import run_fish as F
    from psfollow import ffr
    S, pairs = F.load_trial(os.path.join(F.DATA, "fish", "TrajectoryXY1.mat"), 1)
    pairs = pairs[:PAIRS]
    port, lines = [], ["pair,win,x1,x2,y1,y2"]
    for n, (u, w) in enumerate(pairs):
        reps = []
        for _ in range(20):
            t = time.perf_counter()
            a = ffr.mflica_following(S[u], S[w], WIN, SHIFT, band_frac=0.1)
            reps.append(time.perf_counter() - t)
        port.append((a["follval"], 1000.0 * float(np.median(reps))))
        for k in range(a["n_windows"]):
            s = slice(k * SHIFT, k * SHIFT + WIN)
            lines += [f"{n},{k},{x[0]!r},{x[1]!r},{y[0]!r},{y[1]!r}" for x, y in zip(S[u][s].tolist(), S[w][s].tolist())]
    with tempfile.TemporaryDirectory() as tmp:
        wcsv, ocsv = os.path.join(tmp, "windows.csv"), os.path.join(tmp, "out.csv")
        open(wcsv, "w").write("\n".join(lines) + "\n")
        cmd = ["Rscript", os.path.join(HERE, "time_mflica_r.R"), wcsv, ocsv] + sys.argv[1:2]
        run = subprocess.run(cmd, capture_output=True, text=True)
        if run.returncode != 0:
            sys.exit("R failed:\n" + run.stderr[-800:])
        version = run.stdout.strip().split("\n")[-1]
        R = list(csv.DictReader(open(ocsv)))
    rows = []
    for n, (u, w) in enumerate(pairs):
        mine = [r for r in R if int(r["pair"]) == n]
        fr = np.array([float(r["follVal"]) for r in mine])
        rows.append(dict(pair=n, leader=int(u), follower=int(w), windows=len(mine), r_package_ms=1000.0 * sum(float(r["seconds"]) for r in mine),
                         c_port_ms=port[n][1], max_abs_difference=float(np.max(np.abs(fr - port[n][0]))), r_version=version))
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0].keys())); wr.writeheader(); wr.writerows(rows)
    summary()
