"""PS-Follow on three real pairs with a known direction. Following in shape, with one mirrored pair.
Usage: python3 run_real_shape.py            (about one minute; needs numpy and a C compiler)
       No path needs editing. The script reads ../data and writes ../results, relative to its own folder.

Pairs (U is the known leader, W is the known follower)
  yellowstone  Yellowstone River discharge in cubic feet per second, every 15 minutes, 2019-04-01 to 2019-10-31.
               U = Corwin Springs (USGS 06191500, upstream), W = near Livingston (USGS 06192500, downstream).
               Raw values. Missing readings are filled by linear interpolation. delta = 96 steps (24 hours).
  potomac      Potomac River, hourly change of the logarithm of discharge, 2018 (file of the VL baselines).
               U = Point of Rocks (USGS 01638500, upstream), W = Little Falls (USGS 01646500, downstream).
               delta = 48 hours.
  furnace      Gas furnace series, 296 steps, standardized. U = gas rate, W = carbon dioxide. delta = 6 steps.
               More gas gives less carbon dioxide after a delay, so the follower is mirrored.

Method. PS-Follow with one pair as the dataset: h = delta and lambda = 1, and the test of each
search on this pair decides whether the search is used. Level k = 1. Window 10 delta, shift delta, sigma = 0.5.
Baselines with the same window, shift, and maximum delay: the DTW following relation of mFLICA (C port) and
windowed cross correlation (sign of the lag with the largest correlation).
Measures over all time steps, where the true answer is "W follows U": precision, recall, F1.
Two extra rows show each search of PS-Follow alone (its test on the pair, then sigma), for diagnosis."""
import csv
import datetime as dt
import gzip
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))          # the top folder of the repository
import numpy as np
from psfollow import ffr
from psfollow import core as TR

DATA = os.path.join(HERE, "..", "data")
OUT = os.path.join(HERE, "..", "results")


def load_xy(name):
    rows = gzip.open(os.path.join(DATA, name), "rt").read().strip().split("\n")[1:]
    a = np.array([[float(v) for v in r.split(",")] for r in rows])
    return np.ascontiguousarray(a[:, 0]), np.ascontiguousarray(a[:, 1]), {}


def load_yellowstone():
    t0, step = dt.datetime(2019, 4, 1), dt.timedelta(minutes=15)
    n = int((dt.datetime(2019, 11, 1) - t0) / step)
    S = {"06191500": np.full(n, np.nan), "06192500": np.full(n, np.nan)}
    for line in open(os.path.join(DATA, "yellowstone_usgs_2019.txt")):
        f = line.rstrip("\n").split("\t")
        if len(f) < 5 or f[0] != "USGS":
            continue
        k = int((dt.datetime.strptime(f[2], "%Y-%m-%d %H:%M") - t0) / step)
        try:
            S[f[1]][k] = float(f[4])
        except ValueError:
            pass
    info = {}
    for s in S:
        miss = np.isnan(S[s])
        info[f"missing_{s}"] = int(miss.sum())
        S[s][miss] = np.interp(np.where(miss)[0], np.where(~miss)[0], S[s][~miss])
    return np.ascontiguousarray(S["06191500"]), np.ascontiguousarray(S["06192500"]), info


def prf(d):
    right, rep = float(np.sum(d > 0)), float(np.sum(d != 0))
    p = right / rep if rep else float("nan")
    r = right / d.size
    return p, r, (2 * p * r / (p + r) if right > 0 else 0.0)


def run(name, U, W, delta, seed):
    win, shift = 10 * delta, delta
    a = TR.analyze(U, W, delta, np.random.default_rng(seed), win=win, shift=shift, distance_test=True)
    w = a["windows"]
    rel = w["relation"]
    rep = np.where(rel == 1, a["position"]["delay"], np.where(rel == 2, a["shape"]["delay"], np.nan))
    rep = np.where(w["direction"] != 0, rep, np.nan)
    D = {"PS-Follow": w["direction"], "DTW following relation": ffr.mflica_following(U, W, win, shift, band_frac=delta / win)["direction"],
         "windowed cross correlation": np.sign(ffr.windowed_cross_correlation(U, W, delta, win, shift)["delay"])}
    for label, r in [("part: distance search alone", "position"), ("part: correlation search alone", "shape")]:      # the two parts of PS-Follow, for diagnosis
        D[label] = TR.window_rule(a[r]["delay"], win, shift)[0] if a[r]["p_value"] <= 0.05 else np.zeros(len(U))
    rows = []
    for m, d in D.items():
        p, r, f = prf(np.asarray(d, dtype=float))
        rows.append(dict(pair=name, method=m, length=len(U), delta=delta, precision=p, recall=r, f1=f))
    info = dict(pair=name, length=len(U), delta=delta, position_steps=float(np.mean((rel == 1) & ~w["equivalent"])), shape_steps=float(np.mean((rel == 2) & ~w["equivalent"])),
                equivalent_steps=float(np.mean(w["equivalent"])), none_steps=float(np.mean(rel == 0)), sign=float(np.asarray(a["signs"]).ravel()[0]),
                p_distance=a["position"]["p_value"], p_correlation=a["shape"]["p_value"], h=a["params"]["position"]["h"], median_delay=float(np.nanmedian(rep)) if np.isfinite(rep).any() else float("nan"),
                shape_scale=float(np.ravel(a["shape"]["scale"])[0]), shape_level=float(np.ravel(a["shape"]["level"])[0]))
    return rows, info, rep, w


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    Uy, Wy, miss = load_yellowstone()
    pairs = [("yellowstone", Uy, Wy, 96), ("potomac",) + load_xy("potomac.csv.gz")[:2] + (48,), ("furnace",) + load_xy("furnace.csv.gz")[:2] + (6,)]
    all_rows, infos = [], []
    for n, (name, U, W, delta) in enumerate(pairs):
        rows, info, rep, w = run(name, U, W, delta, 2301 + n)
        all_rows += rows; infos.append(info)
        print(f"== {name}: {len(U)} steps, delta {delta}")
        for r in rows:
            print(f"   {r['method']:27s} precision {r['precision']:.2f}  recall {r['recall']:.2f}  F1 {r['f1']:.2f}")
        print(f"   PS-Follow report, share of time steps: position {info['position_steps']:.2f}, shape {info['shape_steps']:.2f}, equivalent {info['equivalent_steps']:.2f}, none {info['none_steps']:.2f}")
        print(f"   sign {info['sign']:+.0f} ({'mirrored' if info['sign'] < 0 else 'not mirrored'}) | test p-value: distance {info['p_distance']:.2f}, correlation {info['p_correlation']:.2f} | "
              f"median delay where a direction is reported: {info['median_delay']:.1f} steps | fitted scale {info['shape_scale']:.2f}, level {info['shape_level']:.2f}")
        if name == "yellowstone":
            print(f"   filled readings: Corwin Springs {miss['missing_06191500']}, Livingston {miss['missing_06192500']}")
            ok = np.isfinite(rep)
            month = np.array([(dt.datetime(2019, 4, 1) + dt.timedelta(minutes=15 * int(k))).month for k in range(len(U))])
            print("   extra check, median delay in hours by month (mean discharge at Corwin Springs in cubic feet per second):")
            for mth in range(4, 11):
                s, mm = ok & (month == mth), month == mth
                pos, sh = mm & (w["relation"] == 1), mm & (w["relation"] == 2)
                med = lambda q: f"{np.nanmedian(rep[q]) / 4:5.1f} h" if np.isfinite(rep[q]).any() else "   none"
                print(f"      month {mth:>2}: discharge {U[mm].mean():6.0f} | reported as position {pos.sum() / mm.sum():.2f} (delay {med(pos)}), as shape {sh.sum() / mm.sum():.2f} (delay {med(sh)}) | "
                      f"direction right {np.mean(w['direction'][mm] > 0):.2f}, wrong {np.mean(w['direction'][mm] < 0):.2f}")
            if ok.sum() > 10:
                q = np.quantile(U[ok], [1 / 3, 2 / 3])
                for lab, s in [("low third", ok & (U <= q[0])), ("middle third", ok & (U > q[0]) & (U <= q[1])), ("high third", ok & (U > q[1]))]:
                    print(f"      discharge {lab:12s}: median delay {np.median(rep[s]) / 4:5.1f} h")
    with open(os.path.join(OUT, "results_real_shape.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(all_rows[0].keys())); w.writeheader(); w.writerows(all_rows)
    with open(os.path.join(OUT, "results_real_shape_report.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(infos[0].keys())); w.writeheader(); w.writerows(infos)
