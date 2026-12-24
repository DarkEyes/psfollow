"""Offset sweep on a straight path: a test of Theorem 2.1 and Equation (4) of the paper (numbers of the draft of 2026-12-24) on the estimator.
Usage, from this folder. No path needs editing. Needs numpy and a C compiler (plot: matplotlib).
  python3 run_offset_sweep.py            a few minutes on two cores. Writes ../results/results_offset_sweep.csv
  python3 run_offset_sweep.py summary    the table from the result file
  python3 run_offset_sweep.py plot       ../results/figure_offset_sweep.png and .pdf
Data: the 60 test pairs of the simulated case "clear, position_only" (generate them first with generate_simulation.py).
  U(t) = t + own movement and W(t) = (t - 10) + own movement + noise 0.2. Both series move on the same straight
  path at speed 1, and W is 10 steps later. Length 4,000, maximum delay 20.
Sweep: W + c for the offsets c below, along the direction of motion. No new random series is drawn.
Prediction: the mean squared distance at the candidate lag k is (k - 10 + c)^2 plus a constant, so the best lag is
  10 - c (Equation 4), limited to the band of -20 to 20. The direction is right for c < 10 and reversed for
  c > 10. The value c = 10 is the distance that the leader moves during the lag, the boundary of Theorem 2.1
  with no noise. A pair with the offset c > 10 has the same distribution as a pair with the lag 10 - c < 0 and no
  offset, so no method can tell the two apart.
Methods: PS-Follow with the test on each pair (as in run_simulation.py), the DTW following relation, and windowed
  cross correlation. The scores use the time steps 150 to 3,850 and the call over pairs of run_simulation.py."""
import csv
import os
import sys
from multiprocessing import Pool

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))          # the top folder of the repository
import numpy as np

RES = os.path.join(HERE, "..", "results")
OUT = os.path.join(RES, "results_offset_sweep.csv")
OFFSETS = [-10.0, -5.0, 0.0, 2.5, 5.0, 7.5, 9.0, 10.0, 11.0, 12.5, 15.0, 17.5, 20.0, 25.0, 30.0]
LAG, DELTA = 10, 20
FIELDS = ["offset", "predicted_lag", "pairs", "ps_right", "ps_zero", "ps_reversed", "ps_none", "ps_position", "ps_shape", "ps_calls_right", "ps_calls_reversed",
          "position_pass", "shape_pass", "position_lag_median", "position_lag_low", "position_lag_high",
          "dtw_right", "dtw_reversed", "dtw_calls_right", "dtw_calls_reversed", "xc_right", "xc_reversed", "xc_calls_right", "xc_calls_reversed"]


def predicted(c):
    return float(np.clip(LAG - c, -DELTA, DELTA))


def run_offset(n):
    import run_simulation as RS
    from psfollow import ffr
    from psfollow import core as TR
    c = OFFSETS[n]
    m = [x for x in RS.manifest() if x["case"] == "clear, position_only"][0]
    T = int(m["length"])
    seg = slice(150, T - 150)
    acc = {k: [] for k in FIELDS[3:]}
    lags = []
    for k, (U, W) in enumerate(RS.load(m["file"])["test"]):
        Wc = W + c
        a = TR.analyze(U, Wc, DELTA, np.random.default_rng(23000 + 1000 * n + k))           # fixed seeds for the random shifts of the test
        w = TR.report_windows(a, 10 * DELTA, DELTA, TR.SIGMA, True)
        d, rel = w["direction"][seg], w["relation"][seg]
        zero = np.asarray(w["equivalent"][seg], bool) & (d == 0)
        h = ffr.calibrate_window(U, Wc, DELTA)["h"]
        dd = ffr.mflica_following(U, Wc, 10 * DELTA, DELTA)["direction"][seg]
        dx = np.sign(ffr.windowed_cross_correlation(U, Wc, DELTA, h, max(1, h // 10))["delay"])[seg]
        vals = dict(ps_right=np.mean(d > 0), ps_zero=np.mean(zero), ps_reversed=np.mean(d < 0), ps_none=np.mean((d == 0) & ~zero),
                    ps_position=np.mean(rel == 1), ps_shape=np.mean(rel == 2), ps_calls_right=RS.call(d) == 1, ps_calls_reversed=RS.call(d) == -1,
                    position_pass=a["position"]["p_value"] <= 0.05, shape_pass=a["shape"]["p_value"] <= 0.05,
                    dtw_right=np.mean(dd > 0), dtw_reversed=np.mean(dd < 0), dtw_calls_right=RS.call(dd) == 1, dtw_calls_reversed=RS.call(dd) == -1,
                    xc_right=np.mean(dx > 0), xc_reversed=np.mean(dx < 0), xc_calls_right=RS.call(dx) == 1, xc_calls_reversed=RS.call(dx) == -1)
        for key, v in vals.items():
            acc[key].append(float(v))
        lags.append(float(np.nanmedian(a["position"]["delay"][seg])))
    row = dict(offset=c, predicted_lag=predicted(c), pairs=len(lags), position_lag_median=float(np.median(lags)), position_lag_low=float(np.min(lags)), position_lag_high=float(np.max(lags)))
    for key in FIELDS[3:]:
        if key not in row:
            row[key] = int(round(np.sum(acc[key]))) if ("calls" in key or key.endswith("_pass")) else round(float(np.mean(acc[key])), 4)
    return row


def read():
    R = list(csv.DictReader(open(OUT)))
    for r in R:
        for k in FIELDS:
            r[k] = float(r[k])
    return R


def summary():
    R = read()
    print("== Offset sweep on a straight path, 60 pairs per offset, true lag 10 at speed 1 (the boundary of Theorem 2.1 is the offset 10)")
    print("   offset | lag predicted by Equation (4) | median lag of the position search (lowest to highest pair) | PS-Follow, share of time steps: right / zero lag / reversed / none | "
          "PS-Follow calls right, reversed | position passes, shape passes (of 60) | DTW relation, time steps right / reversed | cross correlation, time steps right / reversed")
    for r in R:
        print(f"   {r['offset']:6.1f} | {r['predicted_lag']:6.1f} | {r['position_lag_median']:6.1f} ({r['position_lag_low']:.1f} to {r['position_lag_high']:.1f}) | "
              f"{r['ps_right']:.2f} / {r['ps_zero']:.2f} / {r['ps_reversed']:.2f} / {r['ps_none']:.2f} | {int(r['ps_calls_right'])}, {int(r['ps_calls_reversed'])} | "
              f"{int(r['position_pass'])}, {int(r['shape_pass'])} | {r['dtw_right']:.2f} / {r['dtw_reversed']:.2f} | {r['xc_right']:.2f} / {r['xc_reversed']:.2f}")
    err = max(abs(r["position_lag_median"] - r["predicted_lag"]) for r in R)
    print(f"   largest difference between the median lag and the prediction over the offsets: {err:.2f} steps")
    print(f"   share of time steps reported as position, lowest over the offsets: {min(r['ps_position'] + r['ps_none'] for r in R):.2f} (with the time steps with no report); as shape, highest: {max(r['ps_shape'] for r in R):.2f}")


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "run"
    if mode == "summary":
        summary()
    elif mode == "plot":
        import plot_paper_figures as F
        F.offset_sweep()
    else:
        with Pool(os.cpu_count()) as pool:
            rows = pool.map(run_offset, range(len(OFFSETS)), chunksize=1)
        os.makedirs(RES, exist_ok=True)
        with open(OUT, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=FIELDS); w.writeheader(); w.writerows(rows)
        summary()
