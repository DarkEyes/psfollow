"""Checks of our code of the method AC (baselines/ac.py, baselines/ac.c) against the paper of Gupta and Chatterjee
(2026), Journal of Forecasting 45, 1052-1068. Usage, from any folder. Needs numpy and a C compiler. About 30 seconds.
  python3 check_ac.py
Check 1. The C code against a direct Python version of Figures 4 and 5 of the paper, on 60 random pairs.
Check 2. The forecast test of Section 4.2 of the paper on its four synthetic pairs (Section 4), 100 series each:
         X(t) = b X(t-1) + xi and Y(t) = a X(t - g(t)) + eta with a = 0.8, b = 0.7, and f = 0.5, length 300.
         Y(t+1) is predicted by a X(t + 1 - tau(t)), with tau(t) = max(integral part of the lag at t, 0).
         The paper reports one series per pair: STS-3 AC 0.3872, DTW 0.4569, actual path 0.3494, and STS-4 AC 0.5661,
         DTW 0.6948, actual path 0.3585. The paper gives no seed and no variance of xi (here 1)."""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import numpy as np
from baselines import ac


def direct(x, y, k):
    n, psi = len(x), k
    rx = {t: (x[t] - x[t - 1] if 1 <= t <= n - 1 else 0.0) for t in range(-k - 1, n + k + 2)}     # rx_t = x_(t+1) - x_t
    ry = {t: (y[t] - y[t - 1] if 1 <= t <= n - 1 else 0.0) for t in range(-k - 1, n + k + 2)}
    H = range(-k, k + 1)

    def CR(i, j):
        s, a, b = sum(rx[i + h] * ry[j + h] for h in H), sum(rx[i + h] ** 2 for h in H), sum(ry[j + h] ** 2 for h in H)
        return 2.0 if a <= 0 or b <= 0 else 2 * (1 - s / (np.sqrt(a) * np.sqrt(b)))
    D = np.full((n + 1, n + 1), np.inf)
    D[1:psi + 1, 1] = 0
    D[1, 1:psi + 1] = 0
    for i in range(psi + 1, n + 1):
        D[i, 1] = CR(i, 1) + D[i - 1, 1]
        D[1, i] = CR(1, i) + D[1, i - 1]
    for i in range(2, n + 1):
        for j in range(2, n + 1):
            D[i, j] = CR(i, j) + min(D[i - 1, j - 1], D[i - 1, j], D[i, j - 1])
    bi, bj, bv = n, n, D[n, n]
    for h in range(0, min(psi, n - 1) + 1):
        if D[n - h, n] < bv:
            bv, bi, bj = D[n - h, n], n - h, n
        if D[n, n - h] < bv:
            bv, bi, bj = D[n, n - h], n, n - h
    P = [(bi, bj)]
    i, j = bi, bj
    while i > 0 and j > 0:
        m = int(np.argmin([D[i - 1, j - 1], D[i - 1, j], D[i, j - 1]]))
        i, j = (i - 1, j - 1) if m == 0 else (i - 1, j) if m == 1 else (i, j - 1)
        if i > 0 and j > 0:
            P.insert(0, (i, j))
    p, q = np.array([a for a, _ in P]), np.array([b for _, b in P])
    a, b = np.array([rx[t] for t in p]), np.array([ry[t] for t in q])
    return p, q, 2 * (1 - (a @ b) / (np.sqrt(a @ a) * np.sqrt(b @ b)))


def check_code():
    rng = np.random.default_rng(3)
    bad, worst = 0, 0.0
    for trial in range(60):
        n, k = int(rng.integers(40, 130)), int(rng.choice([3, 5, 12]))
        x = np.cumsum(rng.standard_normal(n)) if trial % 2 else rng.standard_normal(n)
        g = int(rng.integers(-8, 9))
        y = 0.8 * np.roll(x, g) + 0.5 * rng.standard_normal(n) if trial % 3 else rng.standard_normal(n)
        p1, q1, s1 = direct(x, y, k)
        p2, q2, s2 = ac.path(x, y, k)
        bad += int(len(p1) != len(p2) or np.any(p1 != p2) or np.any(q1 != q2))
        worst = max(worst, abs(s1 - s2))
    print(f"== Check 1. C code against the direct version: 60 pairs, paths that differ {bad}, largest difference of the score {worst:.1e}")


G = {"STS-1": np.repeat([0, 5, 10, -10, -5, 0], 50), "STS-2": np.repeat([0, 5, 10, 15, 10, 5, -5, -10, -15, -10, -5, 0], 25),
     "STS-3": np.repeat([0, 5, 10, 15, 10, 5], 50), "STS-4": np.repeat([0, 5, 10, 15, 20, 25, 30, 25, 20, 15, 10, 5], 25)}


def series(rng, g, n=300, a=0.8, b=0.7, f=0.5, pad=100):
    xi = rng.standard_normal(n + 2 * pad)
    X = np.zeros(n + 2 * pad)
    for t in range(1, len(X)):
        X[t] = b * X[t - 1] + xi[t]
    Y = a * X[pad + np.arange(n) - g] + f * rng.standard_normal(n)
    return X[pad:pad + n], Y, X, pad


def forecast_error(lag, Xfull, pad, Y, a=0.8):
    tau = np.maximum(np.trunc(np.where(np.isfinite(lag), lag, 0.0)), 0).astype(int)
    t = np.arange(len(Y) - 1)
    return float(np.mean(np.abs(a * Xfull[pad + t + 1 - tau[t]] - Y[1:])))


def check_paper():
    rng = np.random.default_rng(0)
    print("== Check 2. The paper's synthetic pairs, mean of 100 series: forecast error (AC, DTW, actual path) | mean absolute error of the lag in steps (AC, DTW) | windows chosen")
    for name, g in G.items():
        mad, err, ks = {m: [] for m in ("AC", "DTW", "actual")}, {m: [] for m in ("AC", "DTW")}, []
        for _ in range(100):
            x, y, Xfull, pad = series(rng, g)
            p, q, _, k = ac.best_path(x, y)
            ks.append(k)
            lags = {"AC": ac.lag_per_step(p, q, len(x)), "DTW": ac.dtw_lag(x, y), "actual": g.astype(float)}
            for m, l in lags.items():
                mad[m].append(forecast_error(l, Xfull, pad, y))
            for m in err:
                err[m].append(np.nanmean(np.abs(lags[m] - g)))
        print(f"   {name}  {np.mean(mad['AC']):.3f}, {np.mean(mad['DTW']):.3f}, {np.mean(mad['actual']):.3f} | {np.mean(err['AC']):.2f}, {np.mean(err['DTW']):.2f} | " + ", ".join(f"k = {k}: {ks.count(k)}" for k in sorted(set(ks))))


if __name__ == "__main__":
    check_code()
    check_paper()
