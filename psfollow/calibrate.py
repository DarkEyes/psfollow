"""Infer the segment length h and the change penalty lambda from one pair, then reuse them.

calibrate(U, W, delta) -> params        fit h and lambda on one pair
calibrate_many(pairs, delta) -> params  fit h and lambda on several pairs together
apply(U, W, delta, params) -> result    run the method on any pair with these parameters

How the inference works
- Split the time steps into even and odd. The two halves share the signal and have independent noise.
- For each h and lambda, find the delay d(t) from one half.
- Score this delay on the other half: remove the delay and compute the correlation between W(t) and U(t - d(t)).
- Keep the h and lambda with the best held-out correlation.

score = "corr"      local score is the segment correlation c
score = "evidence"  local score is -0.5 * log(1 - c^2) for c > 0, else 0
"""
import numpy as np
from . import ffr

LAM_GRID = np.geomspace(0.003, 30.0, 13)


def h_grid(delta):
    return [max(4, delta // 2), delta, 2 * delta, 5 * delta, 10 * delta]


def transform(C, score):
    if score == "corr":
        return C
    c = np.clip(C, 0.0, 0.999)
    return -0.5 * np.log1p(-c * c)


def aligned_corr(U, W, d, par, e0, e1):
    """Correlation between W(k) and U(k - d(k)) over the time steps k in [e0, e1) with k % 2 == par."""
    k = np.arange(e0, e1)
    k = k[(k % 2 == par) & np.isfinite(d[e0:e1])]
    x, y = U[k - d[k].astype(int)], W[k]
    x, y = x - x.mean(), y - y.mean()
    den = np.sqrt(np.dot(x, x) * np.dot(y, y))
    return float(np.dot(x, y) / den) if den > 0 else 0.0


def criterion(U, W, delta, score="corr"):
    """Held-out correlation for every h (rows) and lambda (columns)."""
    T = len(U)
    hs = h_grid(delta)
    hmax = max(hs)
    e0, e1 = delta + hmax // 2, T - delta - (hmax - hmax // 2) + 1   # common held-out range for every h
    crit = np.zeros((len(hs), len(LAM_GRID)))
    for a, h in enumerate(hs):
        for par in (0, 1):
            C, t0, t1 = ffr.local_scores(U, W, delta, h, par=par)
            S = np.ascontiguousarray(transform(C, score))
            for b, lam in enumerate(LAM_GRID):
                d, _, _, _ = ffr.best_delay(S, t0, t1, delta, lam)
                crit[a, b] += 0.5 * aligned_corr(U, W, d, 1 - par, e0, e1)
    return crit


def pick(crit, delta, score):
    hs = h_grid(delta)
    best = crit.max()
    # among exact ties, take the largest lambda, then the largest h (the simplest delay function)
    cand = [(LAM_GRID[b], hs[a]) for a in range(len(hs)) for b in range(len(LAM_GRID)) if crit[a, b] >= best - 1e-12]
    lam, h = max(cand)
    return dict(h=int(h), lam=float(lam), score=score, heldout_corr=float(best), delta=delta)


def calibrate(U, W, delta, score="corr"):
    """Parameters from one pair."""
    return pick(criterion(U, W, delta, score), delta, score)


def calibrate_many(pairs, delta, score="corr"):
    """Parameters from several pairs: the h and lambda with the best mean held-out correlation."""
    crit = np.mean([criterion(U, W, delta, score) for U, W in pairs], axis=0)
    return pick(crit, delta, score)


def apply(U, W, delta, params):
    C, t0, t1 = ffr.local_scores(U, W, delta, params["h"])
    S = np.ascontiguousarray(transform(C, params["score"]))
    d, obj, _, nchange = ffr.best_delay(S, t0, t1, delta, params["lam"])
    return dict(delay=d, objective=obj, nchange=nchange, t0=t0, t1=t1)
