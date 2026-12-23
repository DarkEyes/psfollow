"""Time for one pair at the exact level: PS-Follow against the DTW following relation and cross correlation.
Usage: python3 run_timing.py     (about one minute; writes ../results/results_timing.csv). No path needs editing.

Three sizes: 600 steps with 2 dimensions and delta 30 (the size of a fish pair), 4,000 steps with 1 dimension and
delta 20 (the size of a simulated pair), and 100,000 steps with 1 dimension and delta 100.
Each pair is W = U(t - delta / 2) + noise, generated here with a fixed seed.
All times are for one pair on one core, the median of several runs, in milliseconds.
  psfollow_searches   both score tables, both searches, and the report (the time per pair with a gate)
  psfollow_with_test  the same with the test of each search on the pair (19 surrogates)
  dtw                 the DTW following relation of mFLICA, C port, window 10 delta, shift delta, band delta
  cross_corr          windowed cross correlation, window 10 delta, shift delta"""
import csv
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))          # the top folder of the repository
import numpy as np
from psfollow import ffr
from psfollow import core as TR

ON = {"position": dict(on=True), "shape": dict(on=True)}


def pair(T, D, delay, rng):
    U, W = [], []
    for _ in range(D):
        ext = ffr.smooth_noise(T + 400, 15, rng)
        U.append(ext[200:200 + T]); W.append(ext[200 - delay:200 - delay + T] + 0.2 * rng.standard_normal(T))
    U, W = np.column_stack(U), np.column_stack(W)
    return (np.ascontiguousarray(U[:, 0]), np.ascontiguousarray(W[:, 0])) if D == 1 else (np.ascontiguousarray(U), np.ascontiguousarray(W))


def med_ms(f, reps):
    out = []
    for _ in range(reps):
        t = time.perf_counter(); f(); out.append(1000.0 * (time.perf_counter() - t))
    return float(np.median(out))


if __name__ == "__main__":
    rng = np.random.default_rng(20001)
    rows = []
    for T, D, delta, reps in [(600, 2, 30, 15), (4000, 1, 20, 9), (100000, 1, 100, 3)]:
        U, W = pair(T, D, delta // 2, rng)
        rs = np.random.default_rng(1)
        TR.analyze(U, W, delta, None, gate=ON)                              # warm up
        r = dict(length=T, dimensions=D, delta=delta,
                 psfollow_searches_ms=med_ms(lambda: TR.analyze(U, W, delta, None, gate=ON), reps),
                 psfollow_with_test_ms=med_ms(lambda: TR.analyze(U, W, delta, rs, distance_test=True), max(1, reps // 3)),
                 dtw_ms=med_ms(lambda: ffr.mflica_following(U, W, 10 * delta, delta), reps),
                 cross_corr_ms=med_ms(lambda: ffr.windowed_cross_correlation(U, W, delta, 10 * delta, delta), reps))
        rows.append(r)
        print(f"{T:>6} steps, {D} dimensions, delta {delta:>3} | PS-Follow, searches and report {r['psfollow_searches_ms']:8.1f} ms | PS-Follow with the test {r['psfollow_with_test_ms']:9.1f} ms | "
              f"DTW relation {r['dtw_ms']:8.1f} ms | cross correlation {r['cross_corr_ms']:7.1f} ms | PS-Follow / DTW = {r['psfollow_searches_ms'] / r['dtw_ms']:.2f}", flush=True)
    out = os.path.join(HERE, "..", "results")
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, "results_timing.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
