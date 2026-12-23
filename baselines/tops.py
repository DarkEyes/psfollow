"""Baseline: symmetric thermal optimal path (TOPS).
Meng, Xu, Zhou, and Sornette (2017), Quantitative Finance 17(6), 959-977. The paper gives no code. This is our own code.

What follows the paper
  distance       eps = (X(tX) - Y(tY))^2                                         (Eq. 1)
  weights        G(t+1, x) = [G(t, x-1) + G(t, x+1) + G(t-1, x)] exp(-eps / T)   (Eq. 11)
  path           <x(t)>, the average of the forward and the backward pass         (Eq. 13)
  temperature    T = 2, the value that the paper uses throughout
  second test    the regression Y(t) = c + a X(t - <x(t)>) in moving windows, with a t-test on a at the 95% level (Eq. 20)

Choices that the paper leaves open, or where we differ from it
  scale          "rms": each series is divided by its root mean square, with no mean removed (Eq. 23, the applications).
                 "zscore": zero mean and unit variance (the text of Section 2 of the paper). The paper states both.
  band           only delays up to the maximum delay are used. The paper states no band.
  ends           every start node inside the band enters the sum. The paper selects one start and one end by the cost.
  first test     the paper reads its p-value from a map of simulated signals. Here: the cost of the pair against the
                 costs of pairs with both series reshuffled (plain reshuffling, as in the paper). The pair passes if
                 p <= 0.2, the level that the paper names.
  direction      the paper gives a delay per time step and no rule for a direction. Here: the delay is rounded to a whole
                 step, and the same rule as for the other methods applies (mean sign in a window of 10 * delta, shift
                 delta, threshold sigma = 0.5). A window reports only if the tests pass.
  defaults       scale "zscore", the second test alone (n_shuffle = 0), and a slope a > 0. The distance (X - Y)^2 looks
                 for a positive relation, so a negative slope means that the path does not fit. With any sign allowed,
                 TOPS reports the wrong direction for a mirrored follower. These defaults are the better ones for TOPS.
The method is for one dimension. The C code also takes several dimensions (the distance is summed), but this is not in the paper."""
import ctypes
import os
import subprocess
import numpy as np
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
_SO = os.path.join(HERE, "libtops.so")


def _build():
    src = os.path.join(HERE, "tops.c")
    try:
        subprocess.check_call(["cc", "-O3", "-march=native", "-shared", "-fPIC", "-o", _SO, src, "-lm"])
    except subprocess.CalledProcessError:
        subprocess.check_call(["cc", "-O3", "-shared", "-fPIC", "-o", _SO, src, "-lm"])


def _lib():
    src = os.path.join(HERE, "tops.c")
    if not os.path.exists(_SO) or os.path.getmtime(_SO) < os.path.getmtime(src):
        _build()
    try:
        L = ctypes.CDLL(_SO)
    except OSError:                                           # a library from another system is built again
        _build()
        L = ctypes.CDLL(_SO)
    dp = np.ctypeslib.ndpointer(dtype=np.float64, flags="C_CONTIGUOUS")
    L.tops_path.argtypes = [dp, dp, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_double, ctypes.c_int, ctypes.c_void_p]
    L.tops_path.restype = ctypes.c_double
    return L


LIB = _lib()


def _scale(A, scale):
    A = np.asarray(A, dtype=float)
    A = A[:, None] if A.ndim == 1 else A
    if scale == "zscore":
        A = (A - A.mean(axis=0)) / A.std(axis=0)
    elif scale == "rms":
        A = A / np.sqrt((A ** 2).mean(axis=0))
    return np.ascontiguousarray(A)


MODES = {"minus": 0, "mixed": 1}


def path(X, Y, delta, temp=2.0, scale="rms", dist="minus"):
    """The TOPS delay per time step (delay > 0: Y follows X) and the cost of the path."""
    Xs, Ys = _scale(X, scale), _scale(Y, scale)
    lag = np.zeros(len(Xs))
    cost = LIB.tops_path(Xs, Ys, len(Xs), Xs.shape[1], int(delta), float(temp), MODES[dist], lag.ctypes.data_as(ctypes.c_void_p))
    return lag, cost


def cost_only(Xs, Ys, delta, temp, dist="minus"):
    return LIB.tops_path(Xs, Ys, len(Xs), Xs.shape[1], int(delta), float(temp), MODES[dist], None)


def shuffle_test(X, Y, delta, rng, temp=2.0, scale="rms", n_shuffle=200, dist="minus"):
    """p = (1 + number of reshuffled pairs with a cost at most the cost of the pair) / (n_shuffle + 1)."""
    Xs, Ys = _scale(X, scale), _scale(Y, scale)
    obs = cost_only(Xs, Ys, delta, temp, dist)
    n = len(Xs)
    low = sum(cost_only(np.ascontiguousarray(Xs[rng.permutation(n)]), np.ascontiguousarray(Ys[rng.permutation(n)]), delta, temp, dist) <= obs
              for _ in range(n_shuffle))
    return (1 + low) / (n_shuffle + 1), obs


def window_slope_test(X, Y, lag, win, shift):
    """Regression Y(t) = c + a X(t - lag(t)) in each window (one dimension). Returns a and its two-sided p-value per window."""
    x, y = np.asarray(X, float).ravel(), np.asarray(Y, float).ravel()
    n = len(x)
    src = np.arange(n) - np.rint(lag).astype(int)
    ok = (src >= 0) & (src < n) & np.isfinite(lag)
    xa = np.where(ok, x[np.clip(src, 0, n - 1)], 0.0)
    ya = np.where(ok, y, 0.0)
    c = lambda v: np.concatenate([[0.0], np.cumsum(v)])
    S1, Sx, Sy, Sxx, Syy, Sxy = c(ok.astype(float)), c(xa), c(ya), c(xa * xa), c(ya * ya), c(xa * ya)
    starts = np.arange(0, max(n - win - 1, 1), shift)
    d = lambda S: S[np.minimum(starts + win, n)] - S[starts]
    m, sx, sy, sxx, syy, sxy = d(S1), d(Sx), d(Sy), d(Sxx), d(Syy), d(Sxy)
    with np.errstate(divide="ignore", invalid="ignore"):
        vxx, vyy, vxy = sxx - sx * sx / m, syy - sy * sy / m, sxy - sx * sy / m
        a = vxy / vxx
        rss = np.maximum(vyy - a * vxy, 0.0)
        tstat = a / np.sqrt(rss / (m - 2) / vxx)
        p = 2.0 * stats.t.sf(np.abs(tstat), np.maximum(m - 2, 1))
    p = np.where(np.isfinite(p) & (m > 3), p, 1.0)
    return starts, np.where(np.isfinite(a), a, 0.0), p


def analyze(X, Y, delta, rng, win=None, shift=None, sigma=0.5, temp=2.0, scale="zscore", n_shuffle=0, level=0.2, positive=None, dist="minus"):
    """direction per time step: +1 if Y follows X, -1 if X follows Y, 0 if none.
    n_shuffle = 0 leaves the first test out. positive = True asks for a slope a > 0 in the second test.
    dist = "mixed" uses the mixed distance of Zhou and Sornette (2007), min[(X - Y)^2, (X + Y)^2], which also fits a mirrored
    follower. With it, the slope may have any sign, since a mirrored follower has a negative slope."""
    positive = (dist == "minus") if positive is None else positive
    win, shift = win or 10 * delta, shift or delta
    n = len(X)
    lag, cost = path(X, Y, delta, temp, scale, dist)
    p_pair, _ = shuffle_test(X, Y, delta, rng, temp, scale, n_shuffle, dist) if n_shuffle else (0.0, cost)
    starts, a, p_slope = window_slope_test(X, Y, lag, win, shift)
    sg = np.sign(np.rint(lag))
    cs = np.concatenate([[0.0], np.cumsum(sg)])
    foll = (cs[np.minimum(starts + win, n)] - cs[starts]) / win
    ok = (p_slope <= 0.05) & (p_pair <= level) & ((a > 0) if positive else True)
    wdir = np.where((np.abs(foll) >= sigma) & ok, np.sign(foll), 0.0)
    w = np.clip(np.arange(n) // shift, 0, len(starts) - 1)
    return dict(direction=wdir[w], delay=lag, cost=cost, p_pair=p_pair, follval=foll, slope=a, p_slope=p_slope)
