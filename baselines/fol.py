"""FOL, the following relationship of Li, Wu, and Crofoot (2013), "Mining Following Relationships in Movement Data",
IEEE International Conference on Data Mining (ICDM), pages 458-467. Our own code, written from the paper.

The paper, for two trajectories R and S at the same time steps, a distance threshold dmax, and a maximum lag lmax:
  lag (Definition 2)   Delta(i) = argmin over t in [-lmax, lmax] of ||r_i - s_(i-t)||
  f(i)                 1 if Delta(i) > 0 and the distance at this lag is below dmax       (R follows S at i)
                       0 if Delta(i) <= 0 and the distance is below dmax
                       x if the distance is at least dmax                                  (no interaction; i is not valid)
  FOL-1                score x_i = f(i) - 0.5                                              (Equation 7)
  reverse test         Delta_r(i) = argmin over t of ||s_i - r_(i-t)||, and f_r(i) = 1 if Delta_r(i) < 0, 0 if >= 0
  FOL-2                score g'(i) = 1 if f(i) = 1 and f_r(i - Delta(i)) = 1, 0 if f(i) = 1 and f_r(i - Delta(i)) = 0,
                       and -1 if f(i) = 0                                                  (Equation 9)
  intervals            the series is cut at the time steps that are not valid, and every maximal segment of the scores
                       of a valid run is a following interval (Algorithm 1, the method of Ruzzo and Tompa)
The authors use FOL-2 in their experiments.

Points that the paper does not state, and the choice of this file:
  norm                 Euclidean
  ties of the minimum  the lag nearest to zero; of t and -t, the lag -t (so a tie never counts as following)
  lags outside 1..n    only the lags that stay inside the series are searched
  dmax = infinity      allowed here: then every time step is valid
The paper gives intervals for one role. For a direction per time step, direction() runs both roles (ours)."""
import numpy as np


def lags(R, S, lmax, all_distances=False):
    """For every i: the lag Delta(i) of Definition 2 and the distance at this lag. R and S have the shape (n,) or (n, D).
    With all_distances, the third value holds every distance ||r_i - s_(i-t)|| inside the lag range."""
    R = np.asarray(R, float).reshape(len(R), -1)
    S = np.asarray(S, float).reshape(len(S), -1)
    n = len(R)
    order = [0] + [s * t for t in range(1, lmax + 1) for s in (-1, 1)]      # 0, -1, 1, -2, 2, ...: decides the ties
    D = np.full((len(order), n), np.inf)
    for k, t in enumerate(order):
        i0, i1 = max(0, t), min(n, n + t)                                  # the i with 0 <= i - t < n
        if i1 > i0:
            D[k, i0:i1] = np.sqrt(np.sum((R[i0:i1] - S[i0 - t:i1 - t]) ** 2, axis=1))
    best = np.argmin(D, axis=0)
    if all_distances:
        return np.asarray(order)[best], D[best, np.arange(n)], D[np.isfinite(D)]
    return np.asarray(order)[best], D[best, np.arange(n)]


def maximal_segments(x):
    """All maximal segments of the score sequence x, as (start, end) with both ends included. Algorithm 1 of the paper."""
    I, L, Rr = [], [], []                      # the intervals with their sums before the start (L) and at the end (R)
    total = 0.0
    for i, xi in enumerate(x):
        total += xi
        if xi > 0:
            I.append([i, i]); L.append(total - xi); Rr.append(total)
            while True:
                k = len(I) - 1
                j = k - 1
                while j >= 0 and not L[j] < L[k]:
                    j -= 1
                if j < 0 or Rr[j] >= Rr[k]:
                    break
                I[j][1] = i; Rr[j] = Rr[k]
                del I[j + 1:], L[j + 1:], Rr[j + 1:]
    return [(a, b) for a, b in I]


def scores(R, S, dmax, lmax, version=2, cache=None):
    """The score per time step (nan where the time step is not valid), for 'R follows S'."""
    if cache is None:
        cache = (lags(R, S, lmax), lags(S, R, lmax))
    (delta, dist), (delta_r, dist_r) = cache
    n = len(delta)
    valid = dist < dmax
    f = (delta > 0).astype(float)
    if version == 1:
        x = f - 0.5
    else:
        j = np.arange(n) - delta                                   # the matched point of S
        j = np.clip(j, 0, n - 1)
        fr = (delta_r[j] < 0).astype(float)                        # S leads R at the matched point
        x = np.where(f == 1, fr, -1.0)
    return np.where(valid, x, np.nan)


def following(R, S, dmax, lmax, version=2, cache=None):
    """True at the time steps inside a following interval of 'R follows S'."""
    x = scores(R, S, dmax, lmax, version, cache)
    out = np.zeros(len(x), bool)
    ok = np.isfinite(x)
    edges = np.flatnonzero(np.diff(np.concatenate([[0], ok.astype(int), [0]])))
    for a, b in zip(edges[::2], edges[1::2]):                      # the valid runs [a, b)
        for s, e in maximal_segments(x[a:b]):
            out[a + s:a + e + 1] = True
    return out


def caches(U, W, lmax):
    """The lags of both roles, to try several dmax on one pair."""
    a, b = lags(W, U, lmax), lags(U, W, lmax)
    return (a, b), (b, a)                      # cache for 'W follows U', cache for 'U follows W'


def direction(U, W, dmax, lmax, version=2, cache=None):
    """Direction per time step: 1 if W follows U, -1 if U follows W, 0 if none. A time step inside following intervals
    of both roles gets 0 (our choice)."""
    cw, cu = cache if cache is not None else caches(U, W, lmax)
    w = following(W, U, dmax, lmax, version, cw)
    u = following(U, W, dmax, lmax, version, cu)
    return np.where(w & ~u, 1, np.where(u & ~w, -1, 0))


def dmax_from_quantile(U, W, lmax, q):
    """A dmax without units: the quantile q of all distances ||w_i - u_(i-t)|| inside the lag range. q = 1 gives infinity."""
    if q >= 1:
        return np.inf
    return float(np.quantile(lags(W, U, lmax, True)[2], q))
