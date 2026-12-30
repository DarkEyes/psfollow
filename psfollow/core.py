"""Two relations of following, from one pass over the data.

Definitions
  W follows U in position with delay d   W(t) = U(t - d), with equal values (Definition 2.1 of the TKDD paper).
                                         This is the level of the series at a single time step.
  shape of X at t                        the segment of length h around t after we subtract its mean and divide by
                                         the root of the total variance
  W follows U in shape with delay d      the shape of W at t equals the shape of U at t - d
                                         (a mirrored coordinate has the negative shape)

Method, the same for both relations
  Part 1  score table. position: minus the mean squared distance between the two segments (the score of
          Design B; the segment averages the noise). shape: the pooled correlation of the two segments, with one
          sign per coordinate.
          Scale step: the scores are centered over the delays at every time step and divided by one number
          (the mean over time of the standard deviation over the delays), so one grid of lambda fits both tables.
  Part 2  change penalty lambda, best delay d(t) by dynamic programming. d(t) > 0 means W follows U.
  Part 3  fixed values (Chai, 2026-12-23): the segment length is h = delta and the penalty is lambda = 1, for both
          searches. An earlier version calibrated h and lambda on held-out time steps (the functions calibrate and
          calibrate_many are kept for comparison). The calibration gave no gain on the data of the paper.
  Sign of a coordinate: the sign of its mean covariance at the delay where the absolute mean covariance is largest
          (segments of length delta).
User input: the maximum delay delta.

Report: nested, per window, with the following threshold sigma of mFLICA (default 0.5).
Position implies shape, and shape never implies position (a mirrored follower is pure shape).
For each window (length 10 delta, shift delta), s is the mean sign of the delay of a search, and z is the share of
time steps with delay zero.
  "position"  the distance search has |s| >= sigma (direction = sign of s), or z >= sigma (equivalent, zero delay)
  "shape"     otherwise, if the correlation search passes its test and has |s| >= sigma or z >= sigma;
              a negative sign of a coordinate means mirrored
  "none"      otherwise
Each time step takes the last window that starts at or before it, as in mFLICA.
Test of the correlation search: the mean raw score along the best delay against surrogates (W shifted in time with
wrap-around, K = 19), without the segments that contain the wrap-around point. The same test is computed for the
distance search and reported, but the report does not use it unless distance_test = True.
A search passes its test if its p-value is at most the level alpha (default 0.05).
Also reported, with no rule on it: the share of mismatch that the chosen delay removes.

Population gate (Chai, 2026-12-23): the pairs of one dataset come from one generator, so the test judges the dataset
and not single pairs. The test of each search runs on a sample of pairs chosen without labels. If the majority
passes, then this search is on for every pair of the dataset, and the direction comes from sigma alone. If not,
then this search is off for every pair. With a gate, the report uses no test per pair (see population_gate)."""
import warnings
import numpy as np
from . import ffr
from . import calibrate as cal
from . import report

RELATIONS = ["position", "shape"]
SIGMA = 0.5               # the following threshold sigma of mFLICA (Chai, 2026-12-23: the right rule, at its default 0.5)


def scale(C, t0, t1):
    S = C[t0:t1] - C[t0:t1].mean(axis=1, keepdims=True)
    sc = float(S.std(axis=1).mean())
    out = np.zeros_like(C)
    if sc > 0:
        out[t0:t1] = S / sc
    return out


def coordinate_signs(U, W, delta):
    """+1 or -1 per coordinate. -1 means that the follower mirrors the leader in this coordinate."""
    av = ffr.two_tables(U, W, delta, max(4, delta))[2]
    return np.array([1.0 if a[np.argmax(np.abs(a))] >= 0 else -1.0 for a in av])


def tables(U, W, delta, h, signs, mask=None):
    Cp, Cs, _, t0, t1 = ffr.two_tables(U, W, delta, h, mask, signs)
    return {"position": Cp, "shape": Cs}, t0, t1


def criterion(U, W, delta, hs, signs):
    """Held-out score for every h (rows) and lambda (columns), for both relations."""
    U2, W2 = np.atleast_2d(U.T).T, np.atleast_2d(W.T).T
    T = len(U2)
    hmax = max(hs)
    e0, e1 = delta + hmax // 2, T - delta - (hmax - hmax // 2) + 1          # common range for every h
    t = np.arange(T)
    sg = np.asarray(signs, dtype=float)
    crit = {r: np.zeros((len(hs), len(cal.LAM_GRID))) for r in RELATIONS}
    for a, h in enumerate(hs):
        for par in (0, 1):
            C, t0, t1 = tables(U, W, delta, h, signs, mask=(t % 2 == par))
            k = np.arange(e0, e1)
            k = k[k % 2 == 1 - par]                                         # held-out time steps
            y = W2[k]
            base = float(np.sum((y - U2[k]) ** 2))
            yc = y - y.mean(axis=0)
            for r in RELATIONS:
                S = scale(C[r], t0, t1)
                for b, lam in enumerate(cal.LAM_GRID):
                    d = ffr.best_delay(S, t0, t1, delta, lam)[0]
                    x = U2[k - d[k].astype(int)]
                    if r == "position":
                        v = 1.0 - float(np.sum((y - x) ** 2)) / base if base > 0 else 0.0
                    else:
                        xc = x - x.mean(axis=0)
                        den = np.sqrt(np.sum(xc * xc) * np.sum(yc * yc))
                        v = float(np.sum(sg * np.sum(xc * yc, axis=0)) / den) if den > 0 else 0.0
                    crit[r][a, b] += 0.5 * v
    return crit


def pick(crit, hs):
    best = crit.max()
    lam, h = max((cal.LAM_GRID[b], hs[a]) for a in range(len(hs)) for b in range(len(cal.LAM_GRID)) if crit[a, b] >= best - 1e-12)
    return dict(h=int(h), lam=float(lam), held_out=float(best))


def default_params(delta, T=None):
    """The fixed values of the method: h = delta (at least 4 steps, at most a quarter of the length) and lambda = 1."""
    h = max(4, int(delta))
    if T is not None:
        h = max(4, min(h, int(T) // 4))
    return {r: dict(h=h, lam=1.0) for r in RELATIONS}


def calibrate(U, W, delta, signs):
    hs = report.h_candidates(delta, len(U))
    crit = criterion(U, W, delta, hs, signs)
    return {r: pick(crit[r], hs) for r in RELATIONS}


def calibrate_many(pairs, delta, signs_list):
    hs = report.h_candidates(delta, len(pairs[0][0]))
    crits = [criterion(U, W, delta, hs, s) for (U, W), s in zip(pairs, signs_list)]
    return {r: pick(np.mean([c[r] for c in crits], axis=0), hs) for r in RELATIONS}


def fit(U, W, delta, params, signs):
    """For each relation: the delay per time step, the raw score along it, and the share of mismatch removed."""
    out = {}
    cache = {}
    for r in RELATIONS:
        h = params[r]["h"]
        if h not in cache:
            cache[h] = tables(U, W, delta, h, signs)
        C, t0, t1 = cache[h]
        d = ffr.best_delay(scale(C[r], t0, t1), t0, t1, delta, params[r]["lam"])[0]
        k = np.arange(t0, t1)
        along = C[r][k, d[k].astype(int) + delta]
        # mismatch = squared distance for position, 1 - correlation for shape
        m_along = -along if r == "position" else 1.0 - along
        m_all = -C[r][k] if r == "position" else 1.0 - C[r][k]
        removed = 1.0 - float(m_along.mean()) / float(m_all.mean()) if m_all.mean() > 0 else 0.0
        out[r] = dict(delay=d, along=along, k=k, score=float(along.mean()), removed=removed, h=h)
    return out


def scale_and_level(U, W, d):
    """Scale a and level c of W = a U(t - d(t)) + c, per coordinate, by least squares over the time steps with a delay."""
    U2, W2 = np.atleast_2d(U.T).T, np.atleast_2d(W.T).T
    k = np.where(np.isfinite(d))[0]
    x, y = U2[k - d[k].astype(int)], W2[k]
    xc, yc = x - x.mean(axis=0), y - y.mean(axis=0)
    a = np.sum(xc * yc, axis=0) / np.maximum(np.sum(xc * xc, axis=0), 1e-300)
    return a, y.mean(axis=0) - a * x.mean(axis=0)


def window_rule(d, win, shift, sigma=SIGMA):
    """The following threshold of mFLICA on a delay. Returns, per time step, the direction (+1: W follows U,
    -1: U follows W, 0: none) and whether the window is equivalent (zero delay)."""
    T = len(d)
    sg = np.sign(d)
    starts = np.arange(0, max(1, T - win + 1), shift)
    direction, equivalent = np.zeros(len(starts)), np.zeros(len(starts), dtype=bool)
    for n, a in enumerate(starts):
        v = sg[a:a + win]
        v = v[np.isfinite(v)]
        if len(v) >= min(win, T) // 2:
            sv = float(v.mean())
            if abs(sv) >= sigma:
                direction[n] = np.sign(sv)
            elif float(np.mean(v == 0)) >= sigma:
                equivalent[n] = True
    w = np.clip(np.arange(T) // shift, 0, len(starts) - 1)
    return direction[w], equivalent[w]


def report_windows(res, win, shift, sigma=SIGMA, distance_test=False, gate=None, alpha=0.05):
    """Nested report per time step: relation (0 none, 1 position, 2 shape), direction, and equivalent.
    gate: the result of population_gate. With a gate, a search is on or off for the whole dataset, and no test per
    pair is used.
    alpha: the level of the test. A search is used if its p-value is at most alpha."""
    dp, ep = window_rule(res["position"]["delay"], win, shift, sigma)
    ds, es = window_rule(res["shape"]["delay"], win, shift, sigma)
    if gate is not None:
        off_p, off_s = not gate["position"]["on"], not gate["shape"]["on"]
    else:
        off_p, off_s = distance_test and res["position"]["p_value"] > alpha + 1e-12, res["shape"]["p_value"] > alpha + 1e-12
    if off_p:
        dp, ep = np.zeros_like(dp), np.zeros_like(ep)
    if off_s:
        ds, es = np.zeros_like(ds), np.zeros_like(es)
    pos = (dp != 0) | ep
    sh = ~pos & ((ds != 0) | es)
    relation = np.where(pos, 1, np.where(sh, 2, 0))
    return dict(relation=relation, direction=np.where(pos, dp, np.where(sh, ds, 0.0)), equivalent=np.where(pos, ep, sh & es),
                shape_direction=ds, shape_equivalent=es)


def coarsen(X, k):
    """Average every k time steps of a series into one. A rest at the end that does not fill a group is dropped."""
    X = np.asarray(X, dtype=float)
    k = int(k)
    if k == 1:
        return np.ascontiguousarray(X)
    n = len(X) // k
    if X.ndim == 1:
        return np.ascontiguousarray(X[:n * k].reshape(n, k).mean(axis=1))
    return np.ascontiguousarray(X[:n * k].reshape(n, k, X.shape[1]).mean(axis=1))


def _whole(x, name, low):
    """x as an int, or an error in plain words."""
    try:
        ok = float(x) == int(x)
    except (TypeError, ValueError, OverflowError):
        ok = False
    if not ok or int(x) < low:
        raise ValueError(f"{name} = {x!r} is not valid: {name} must be a whole number of at least {low}")
    return int(x)


def _check_series(U, W):
    """Stops with a plain message if the two series cannot be compared."""
    try:
        U2, W2 = np.asarray(U, dtype=float), np.asarray(W, dtype=float)
    except (TypeError, ValueError):
        raise ValueError("U and W must be arrays of numbers, with one row per time step") from None
    if U2.ndim not in (1, 2) or W2.ndim not in (1, 2):
        raise ValueError("U and W must have the shape (T,) or (T, D): one row per time step and one column per dimension")
    if len(U2) != len(W2):
        raise ValueError(f"U has {len(U2)} time steps and W has {len(W2)}: the two series need the same number of time steps")
    du, dw = (U2.shape[1] if U2.ndim == 2 else 1), (W2.shape[1] if W2.ndim == 2 else 1)
    if du != dw:
        raise ValueError(f"U has {du} dimensions and W has {dw}: the two series need the same number of dimensions")
    if not (np.isfinite(U2).all() and np.isfinite(W2).all()):
        raise ValueError("U or W has a missing or an infinite value: fill or remove these time steps before the call")


def _settings(delta, T, h, lam, params):
    """h and lambda of the two searches: the fixed values, unless the user gives h, lam, or params."""
    if params is not None:
        if h is not None or lam is not None:
            raise ValueError("give h and lam, or give params, but not both")
        return params
    p = default_params(delta, T)
    if h is not None:
        h = _whole(h, "h", 4)
        if h > max(4, T // 4):
            raise ValueError(f"h = {h} is too long for a series of {T} time steps: h can be at most a quarter of the length, which is {max(4, T // 4)}")
        for r in RELATIONS:
            p[r]["h"] = h
    if lam is not None:
        try:
            ok = float(lam) >= 0 and np.isfinite(float(lam))
        except (TypeError, ValueError):
            ok = False
        if not ok:
            raise ValueError(f"lam = {lam!r} is not valid: lam must be a number of at least 0")
        for r in RELATIONS:
            p[r]["lam"] = float(lam)
    return p


def _can_report(T, delta, p, win, shift, with_signs=True):
    """True if every score table has a time step with a delay and a window of each search can vote.
    A table with the block length h gives a delay on the time steps from delta + h // 2 to T - delta - (h - h // 2),
    and a window votes only if at least half of its time steps have a delay (see window_rule)."""
    hs = [p[r]["h"] for r in RELATIONS] + ([max(4, int(delta))] if with_signs else [])
    if min(T - 2 * delta - h + 1 for h in hs) < 1:
        return False
    starts = np.arange(0, max(1, T - win + 1), shift)
    for r in RELATIONS:
        h = p[r]["h"]
        t0, t1 = delta + h // 2, T - delta - (h - h // 2) + 1
        have = np.minimum(starts + win, t1) - np.maximum(starts, t0)
        if have.max() < max(1, min(win, T) // 2):
            return False
    return True


def _largest_delta(T, delta, h, lam, params, win, shift, with_signs):
    """The largest maximum delay below delta with which the series can give a report, or 0."""
    def ok(d):
        try:
            p = _settings(d, T, h, lam, params)
        except ValueError:
            return False
        return _can_report(T, d, p, 10 * d if win is None else win, d if shift is None else shift, with_signs)
    lo, hi = 0, min(int(delta), T) - 1                  # ok(d) can only turn from True to False as d grows
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if ok(mid):
            lo = mid
        else:
            hi = mid - 1
    return lo


def _level(alpha, K):
    """The level alpha of the test and the number K of shifted copies of W.
    The defaults are alpha = 0.05 and K = 19. If the user gives alpha, then K is the smallest number of shifted copies
    with 1 / (K + 1) <= alpha, so that a search passes only if the pair matches better than all K copies."""
    if alpha is not None and K is not None:
        raise ValueError("give alpha or K, but not both: with alpha, the number of shifted copies follows from alpha")
    if alpha is None:
        if K is None:
            return 0.05, 19
        K = _whole(K, "K", 1)
        if 1.0 / (K + 1) > 0.05 + 1e-12:
            raise ValueError(f"K = {K} is too small for the level 0.05: the smallest p-value would be {1.0 / (K + 1):.3g}, so no search "
                             "could pass its test. K must be at least 19. For another level, give alpha in place of K")
        return 0.05, K
    try:
        ok = 0 < float(alpha) < 1
    except (TypeError, ValueError):
        ok = False
    if not ok:
        raise ValueError(f"alpha = {alpha!r} is not valid: alpha must be a number above 0 and below 1")
    alpha = float(alpha)
    return alpha, max(1, int(np.ceil(1.0 / alpha - 1e-9)) - 1)


def _check_resolution(resolution, delta, params):
    if int(resolution) != resolution or resolution < 1:
        raise ValueError("resolution must be a whole number of at least 1")
    if resolution > 1 and delta // int(resolution) < 1:
        raise ValueError(f"resolution = {resolution} is larger than delta = {delta}: at this resolution, no delay within delta is left")
    if resolution > 1 and params is not None:
        raise ValueError("with resolution > 1, leave params as None: the fixed values are then set for the averaged series")
    return int(resolution)


def _to_time_steps(x, T, resolution, fill):
    """An array per averaged time step, repeated back to the T original time steps. The rest at the end gets `fill`."""
    out = np.full(T, fill, dtype=np.result_type(x.dtype, type(fill)))
    y = np.repeat(x, resolution)
    out[:len(y)] = y
    return out


def population_gate(pairs, delta, params=None, rng=None, signs_list=None, K=None, resolution=1, h=None, lam=None, alpha=None):
    """The test of each search on a sample of pairs of one dataset (chosen without labels).
    Returns, per relation, the share of pairs that pass (p <= alpha) and on = True if the majority passes.
    alpha, K: the level of the test and the number of shifted copies, as in analyze. The defaults are 0.05 and 19.
    resolution: the resolution level, as in analyze. Use the same value for the gate and for the pairs.
    h, lam: the block length and the penalty, as in analyze. Use the same values for the gate and for the pairs."""
    resolution = _check_resolution(resolution, delta, params)
    level = _level(alpha, K)[0]
    passed = {r: 0 for r in RELATIONS}
    for n, (U, W) in enumerate(pairs):
        a = analyze(U, W, delta, rng, K, params=params, signs=None if signs_list is None else signs_list[n], resolution=resolution, h=h, lam=lam,
                    alpha=alpha)
        for r in RELATIONS:
            passed[r] += a[r]["p_value"] <= level + 1e-12
    return {r: dict(pass_rate=passed[r] / len(pairs), on=bool(passed[r] / len(pairs) > 0.5)) for r in RELATIONS}


def analyze(U, W, delta, rng, K=None, params=None, signs=None, sigma=SIGMA, win=None, shift=None, distance_test=False, gate=None, resolution=1,
            h=None, lam=None, alpha=None, _unit=1):
    """Both searches, their tests, and the nested report per window (see the top of this file).
    With a gate (see population_gate), no surrogate runs for this pair, so the cost is the two searches only.
    The keys "relation", "outcome", and "detail" summarize the windows of one pair for tables. They are not part of
    the method: the relation is the label of most time steps; the outcome is equivalent if most of its time steps
    are equivalent, else the majority direction, or "changes" if the other direction has more than 20% of them.
    resolution: the resolution level k. With resolution = k > 1, every k time steps are averaged into one, the method runs with
    the maximum delay delta // k, and the result comes back on the original time steps, with delays in original time
    steps. This is faster. A delay below about k / 2 time steps then looks like zero. win and shift stay in original
    time steps.
    h, lam: the block length in time steps and the penalty for a change of the delay. The defaults are h = delta and
    lam = 1, for both searches. For different values in the two searches, give params (see default_params).
    alpha: the level of the test. A search is used if its p-value is at most alpha. The default is 0.05.
    K: the number of shifted copies of W in the test. The default is 19, so the smallest p-value is 1 / (K + 1) = 0.05.
    If you give alpha, then K follows from alpha: K is the smallest number with 1 / (K + 1) <= alpha, for example 99 for
    alpha = 0.01. Give alpha or K, but not both. K alone gives a finer p-value at the level 0.05.
    The call stops with a ValueError if delta, h, lam, alpha, or K is not valid, if the two series do not fit together or have a
    missing value, or if delta is too large for the series, so that no window could vote."""
    if _unit == 1:
        delta = _whole(delta, "delta", 1)
        _check_series(U, W)
        alpha, K = _level(alpha, K)                                # the inner call of a rough resolution gets both values
    resolution = _check_resolution(resolution, delta, params)
    if resolution > 1:
        T = len(U)
        hk = None
        if h is not None:
            h = _whole(h, "h", 4)
            if h // resolution < 4:
                raise ValueError(f"h = {h} is too short at resolution {resolution}: a block needs at least 4 averaged time steps, so h must be at least {4 * resolution}")
            hk = h // resolution
        low = analyze(coarsen(U, resolution), coarsen(W, resolution), delta // resolution, rng, K, None, signs, sigma,
                      None if win is None else max(1, int(win) // resolution), None if shift is None else max(1, int(shift) // resolution),
                      distance_test, gate, 1, h=hk, lam=lam, alpha=alpha, _unit=resolution)
        low["delay"] = _to_time_steps(low["delay"] * resolution, T, resolution, np.nan)
        for r in RELATIONS:
            low[r]["delay"] = _to_time_steps(low[r]["delay"] * resolution, T, resolution, np.nan)
        w = low["windows"]
        for key, fill in (("relation", 0), ("direction", 0.0), ("equivalent", False), ("shape_direction", 0.0), ("shape_equivalent", False)):
            w[key] = _to_time_steps(np.asarray(w[key]), T, resolution, fill)
        low["resolution"] = resolution
        return low
    U, W = np.ascontiguousarray(U), np.ascontiguousarray(W)
    T = len(U)
    p = _settings(delta, T, h, lam, params)
    need_signs = signs is None and not (gate is not None and not gate["shape"]["on"])
    if not _can_report(T, delta, p, 10 * delta if win is None else win, delta if shift is None else shift, need_signs):
        best = _largest_delta(T, delta, h, lam, params, win, shift, need_signs)
        size = f"delta = {delta * _unit} is too large for a series of {T * _unit} time steps"
        if best < 1:
            raise ValueError(f"{size}: the series is too short for these settings")
        raise ValueError(f"{size}: fewer than half of the time steps of a window would get a delay, so no window could vote. "
                         f"With these settings, delta can be at most {best * _unit}{' (about)' if _unit > 1 else ''}. "
                         "See 'How to choose delta' in the README")
    win = 10 * delta if win is None else win
    shift = delta if shift is None else shift
    if win > T:
        t0, t1 = delta + p["position"]["h"] // 2, T - delta - (p["position"]["h"] - p["position"]["h"] // 2) + 1
        warnings.warn(f"The window of {win * _unit} time steps is longer than the series of {T * _unit} time steps. Hence, one window covers the "
                      f"whole series, and the report cannot change over time. {100 * (t1 - t0) / T:.0f}% of the time steps get a delay. "
                      "A smaller delta gives a shorter window", UserWarning, stacklevel=2 if _unit == 1 else 3)
    if signs is None:                                              # the signs serve the correlation search only
        skip = gate is not None and not gate["shape"]["on"]
        signs = np.ones(1 if np.ndim(U) == 1 else np.shape(U)[1]) if skip else coordinate_signs(U, W, delta)
    obs = fit(U, W, delta, p, signs)
    cnt = {r: 0 for r in RELATIONS}
    used = {r: 0 for r in RELATIONS}
    lo = max(T // 4, delta + max(p[r]["h"] for r in RELATIONS))     # a shift must be longer than the maximum delay
    for _ in range(0 if gate is not None else K):
        s = int(rng.integers(lo, T - lo)) if T - lo > lo else T // 2
        Ws = np.ascontiguousarray(np.roll(W, s, axis=0))
        sur = fit(U, Ws, delta, p, signs)
        for r in RELATIONS:
            keep = np.abs(obs[r]["k"] - s) > obs[r]["h"]            # segments that contain the wrap-around point are left out
            if keep.sum() >= 10:
                used[r] += 1
                cnt[r] += float(sur[r]["along"][keep].mean()) >= float(obs[r]["along"][keep].mean())
    res = dict(signs=signs, params=p)
    for r in RELATIONS:
        pv = (1 + cnt[r]) / (used[r] + 1) if used[r] else 1.0
        if gate is not None:
            pv = 0.0 if gate[r]["on"] else 1.0                     # the dataset decides, not this pair
        out, s_, z = report.outcome(obs[r]["delay"], pv, alpha + 1e-12)
        res[r] = dict(outcome=out, p_value=pv, s=s_, z=z, delay=obs[r]["delay"], score=obs[r]["score"], removed=obs[r]["removed"])
    a, c = scale_and_level(U, W, res["shape"]["delay"])
    res["shape"]["scale"], res["shape"]["level"] = a, c
    w = report_windows(res, win, shift, sigma, distance_test, gate, alpha)
    res["windows"] = w
    # summary of one pair for tables
    valid = np.isfinite(res["position"]["delay"])
    rel = w["relation"][valid]
    counts = [int(np.sum(rel == k)) for k in (0, 1, 2)]
    k = int(np.argmax(counts))
    res["relation"] = ["none", "position", "shape"][k]
    res["outcome"], res["detail"], res["delay"] = "none", "", np.full(T, np.nan)
    if k > 0:
        m = valid & (w["relation"] == k)
        dirs, eq = w["direction"][m], w["equivalent"][m]
        plus, minus = float(np.mean(dirs > 0)), float(np.mean(dirs < 0))
        if float(np.mean(eq)) > 0.5:
            res["outcome"] = "equivalent"
        elif min(plus, minus) > 0.2 * (plus + minus):
            res["outcome"] = "changes"
        else:
            res["outcome"] = "W_follows_U" if plus >= minus else "U_follows_W"
        res["delay"] = res["position" if k == 1 else "shape"]["delay"]
        if k == 1:
            sd, se = w["shape_direction"][m], w["shape_equivalent"][m]
            agree = float(np.mean(((sd == dirs) & (dirs != 0)) | (se & eq)))
            silent = float(np.mean((sd == 0) & ~se))
            res["detail"] = "shape agrees" if agree >= 0.5 else ("shape does not identify the delay" if silent >= 0.5 else "shape disagrees")
        elif np.any(np.asarray(signs) < 0):
            res["detail"] = "mirrored"
    res["resolution"] = 1
    res["alpha"] = alpha
    return res
