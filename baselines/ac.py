"""AC, the aligned correlation method of Gupta and Chatterjee (2026), "Novel Aligned Correlation Method to Estimate
Lead-Lag Relationship Between Time Series", Journal of Forecasting 45, 1052-1068. Our own code, written from the paper.

The paper, for two series x and y of the same length n with one dimension:
  returns        rx_i = x_(i+1) - x_i and ry_i likewise
  distance       CR(p, q, k) = 2 (1 - rho), where rho is the correlation (no means removed) of the two segments of the
                 returns of length 2k + 1 around the time stamps p and q
  path           dynamic programming over the full n x n matrix with the steps (1,0), (0,1), and (1,1), as in dynamic
                 time warping, with a free start and a free end within psi = k time stamps (its Figure 4)
  window         the path is found for k = 5, 12, 25, and 50, and the path with the smallest value of
                 2 (1 - correlation of the returns along the path) is taken (its Figure 5)
  lag            at the time stamp q of y, the series y lags x by q - p
The paper has no maximum delay, no test of the relationship, and no rule for one direction per pair. A mirrored
follower has a negative correlation, which gives the largest distance.

Points that the paper does not state, and the choice of this file:
  flat segment   a segment of returns with no variation has the correlation 0
  several p      a time stamp q with several points on the path takes the mean of q - p
  direction      per time step, from the sign of the lag with the window rule of the other methods (ours)"""
import ctypes
import os
import subprocess
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
_SO = os.path.join(HERE, "libac.so")
WINDOWS = (5, 12, 25, 50)


def _build():
    src = os.path.join(HERE, "ac.c")
    try:
        subprocess.check_call(["cc", "-O3", "-march=native", "-shared", "-fPIC", "-o", _SO, src, "-lm"])
    except subprocess.CalledProcessError:
        subprocess.check_call(["cc", "-O3", "-shared", "-fPIC", "-o", _SO, src, "-lm"])


def _lib():
    src = os.path.join(HERE, "ac.c")
    if not os.path.exists(_SO) or os.path.getmtime(_SO) < os.path.getmtime(src):
        _build()
    try:
        L = ctypes.CDLL(_SO)
    except OSError:                                           # a library from another system is built again
        _build()
        L = ctypes.CDLL(_SO)
    dp = np.ctypeslib.ndpointer(dtype=np.float64, flags="C_CONTIGUOUS")
    lp = np.ctypeslib.ndpointer(dtype=np.int64, flags="C_CONTIGUOUS")
    L.ac_path.argtypes = [dp, dp, ctypes.c_long, ctypes.c_long, lp, lp, ctypes.POINTER(ctypes.c_double)]
    L.ac_path.restype = ctypes.c_long
    L.dtw_path.argtypes = [dp, dp, ctypes.c_long, lp, lp]
    L.dtw_path.restype = ctypes.c_long
    return L


_L = None


def _arrays(x, y):
    global _L
    if _L is None:
        _L = _lib()
    x, y = np.ascontiguousarray(x, float).ravel(), np.ascontiguousarray(y, float).ravel()
    return x, y, np.zeros(2 * len(x) + 2, np.int64), np.zeros(2 * len(x) + 2, np.int64)


def path(x, y, k):
    """The best alignment path for the window k: time stamps p of x and q of y (from 1 to n), and its score."""
    x, y, p, q = _arrays(x, y)
    s = ctypes.c_double(0.0)
    L = _L.ac_path(x, y, len(x), int(k), p, q, ctypes.byref(s))
    if L < 0:
        raise MemoryError(f"AC needs a matrix of {len(x)} x {len(x)} numbers")
    return p[:L].copy(), q[:L].copy(), float(s.value)


def best_path(x, y, windows=WINDOWS):
    """The path over the windows of the paper with the smallest score. Returns p, q, the score, and the window."""
    best = None
    for k in windows:
        if 2 * k + 1 < len(x):
            p, q, s = path(x, y, k)
            if best is None or s < best[2]:
                best = (p, q, s, k)
    return best


def lag_per_step(p, q, n):
    """The lag q - p at every time stamp of y (nan where the path has no point). A positive lag: y lags x."""
    tot, cnt = np.zeros(n), np.zeros(n)
    np.add.at(tot, q - 1, q - p)
    np.add.at(cnt, q - 1, 1)
    return np.where(cnt > 0, tot / np.maximum(cnt, 1), np.nan)


def dtw_lag(x, y):
    """The lag per time step from plain dynamic time warping with no band (for the check against the paper)."""
    x, y, p, q = _arrays(x, y)
    L = _L.dtw_path(x, y, len(x), p, q)
    return lag_per_step(p[:L], q[:L], len(x))


def analyze(U, W, delta, win=None, shift=None, sigma=0.5, windows=WINDOWS):
    """direction per time step: +1 if W follows U, -1 if U follows W, 0 if none. delta sets the windows of the report
    only, since the method has no maximum delay."""
    from psfollow.core import window_rule
    win, shift = win or 10 * delta, shift or delta
    p, q, score, k = best_path(U, W, windows)
    lag = lag_per_step(p, q, len(np.ravel(U)))
    direction, _ = window_rule(lag, win, shift, sigma)
    return dict(direction=direction, delay=lag, score=score, window=k, ac=float(np.sqrt(max(score, 0.0))))
