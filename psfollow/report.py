"""The frozen method with its report: delay, strength, p-value, and one of the outcomes.

analyze(U, W, delta, rng) runs the three parts of the method and the report rule.
  Part 1  local score = segment correlation
  Part 2  change penalty lambda, best delay by dynamic programming
  Part 3  calibration of h and lambda: odd and even time steps (two folds), as in calibrate.py
Report rule (threshold sigma = 0.5, as in mFLICA)
  no small p-value            -> "none"
  s >= sigma                  -> "W_follows_U"      (s = mean sign of the delay)
  s <= -sigma                 -> "U_follows_W"
  z >= sigma                  -> "equivalent"       (z = share of time steps with delay zero)
  otherwise                   -> "changes"          (the leader changes over time)

absolute = True is an option outside the frozen design: the score is |correlation|, for a mirrored follower."""
import numpy as np
from . import ffr
from . import calibrate as cal

SIGMA = 0.5


def h_candidates(delta, T):
    """Segment lengths 0.5, 1, 2, 5, and 10 times delta, but never longer than a quarter of the series."""
    hs = [h for h in cal.h_grid(delta) if h <= T // 4]
    return hs if hs else [max(4, min(cal.h_grid(delta)))]


def criterion(U, W, delta, hs, absolute=False):
    T = len(U)
    hmax = max(hs)
    e0, e1 = delta + hmax // 2, T - delta - (hmax - hmax // 2) + 1
    crit = np.zeros((len(hs), len(cal.LAM_GRID)))
    for a, h in enumerate(hs):
        for par in (0, 1):
            C, t0, t1 = ffr.local_scores(U, W, delta, h, par=par)
            S = np.ascontiguousarray(np.abs(C)) if absolute else C
            for b, lam in enumerate(cal.LAM_GRID):
                d = ffr.best_delay(S, t0, t1, delta, lam)[0]
                r = cal.aligned_corr(U, W, d, 1 - par, e0, e1)
                crit[a, b] += 0.5 * (abs(r) if absolute else r)
    return crit


def calibrate(U, W, delta, absolute=False):
    hs = h_candidates(delta, len(U))
    crit = criterion(U, W, delta, hs, absolute)
    best = crit.max()
    cand = [(cal.LAM_GRID[b], hs[a]) for a in range(len(hs)) for b in range(len(cal.LAM_GRID)) if crit[a, b] >= best - 1e-12]
    lam, h = max(cand)          # among exact ties: the largest lambda, then the largest h
    return dict(h=int(h), lam=float(lam))


def run(U, W, delta, p, absolute=False):
    C, t0, t1 = ffr.local_scores(U, W, delta, p["h"])
    S = np.ascontiguousarray(np.abs(C)) if absolute else C
    d, obj, strength, _ = ffr.best_delay(S, t0, t1, delta, p["lam"])
    return d, obj, strength


def p_value(U, W, delta, p, rng, K=19, absolute=False, recalibrate=False):
    """Surrogate test: shift W in time with wrap-around and rerun. recalibrate = True also repeats the calibration."""
    T = len(U)
    obs = run(U, W, delta, p, absolute)[1]
    cnt = 0
    for _ in range(K):
        Ws = np.ascontiguousarray(np.roll(W, int(rng.integers(T // 4, 3 * T // 4))))
        ps = calibrate(U, Ws, delta, absolute) if recalibrate else p
        cnt += run(U, Ws, delta, ps, absolute)[1] >= obs
    return (1 + cnt) / (K + 1)


def outcome(d, pval, alpha=0.05):
    v = d[np.isfinite(d)]
    s, z = float(np.mean(np.sign(v))), float(np.mean(v == 0))
    if pval > alpha:
        return "none", s, z
    if s >= SIGMA:
        return "W_follows_U", s, z
    if s <= -SIGMA:
        return "U_follows_W", s, z
    if z >= SIGMA:
        return "equivalent", s, z
    return "changes", s, z


def analyze(U, W, delta, rng, absolute=False, recalibrate=False, K=19, params=None):
    U, W = np.ascontiguousarray(U), np.ascontiguousarray(W)
    p = calibrate(U, W, delta, absolute) if params is None else params
    d, obj, strength = run(U, W, delta, p, absolute)
    pv = p_value(U, W, delta, p, rng, K, absolute, recalibrate)
    out, s, z = outcome(d, pv)
    return dict(outcome=out, p_value=pv, s=s, z=z, delay=d, strength=strength, params=p)
