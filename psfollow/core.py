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
Also reported, with no rule on it: the share of mismatch that the chosen delay removes.

Population gate (Chai, 2026-12-23): the pairs of one dataset come from one generator, so the test judges the dataset
and not single pairs. The test of each search runs on a sample of pairs chosen without labels. If the majority
passes, then this search is on for every pair of the dataset, and the direction comes from sigma alone. If not,
then this search is off for every pair. With a gate, the report uses no test per pair (see population_gate)."""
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


def report_windows(res, win, shift, sigma=SIGMA, distance_test=False, gate=None):
    """Nested report per time step: relation (0 none, 1 position, 2 shape), direction, and equivalent.
    gate: the result of population_gate. With a gate, a search is on or off for the whole dataset, and no test per
    pair is used."""
    dp, ep = window_rule(res["position"]["delay"], win, shift, sigma)
    ds, es = window_rule(res["shape"]["delay"], win, shift, sigma)
    if gate is not None:
        off_p, off_s = not gate["position"]["on"], not gate["shape"]["on"]
    else:
        off_p, off_s = distance_test and res["position"]["p_value"] > 0.05, res["shape"]["p_value"] > 0.05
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


def population_gate(pairs, delta, params=None, rng=None, signs_list=None, K=19, resolution=1):
    """The test of each search on a sample of pairs of one dataset (chosen without labels).
    Returns, per relation, the share of pairs that pass (p <= 0.05) and on = True if the majority passes.
    resolution: the resolution level, as in analyze. Use the same value for the gate and for the pairs."""
    resolution = _check_resolution(resolution, delta, params)
    passed = {r: 0 for r in RELATIONS}
    for n, (U, W) in enumerate(pairs):
        a = analyze(U, W, delta, rng, K, params=params, signs=None if signs_list is None else signs_list[n], resolution=resolution)
        for r in RELATIONS:
            passed[r] += a[r]["p_value"] <= 0.05
    return {r: dict(pass_rate=passed[r] / len(pairs), on=bool(passed[r] / len(pairs) > 0.5)) for r in RELATIONS}


def analyze(U, W, delta, rng, K=19, params=None, signs=None, sigma=SIGMA, win=None, shift=None, distance_test=False, gate=None, resolution=1):
    """Both searches, their tests, and the nested report per window (see the top of this file).
    With a gate (see population_gate), no surrogate runs for this pair, so the cost is the two searches only.
    The keys "relation", "outcome", and "detail" summarize the windows of one pair for tables. They are not part of
    the method: the relation is the label of most time steps; the outcome is equivalent if most of its time steps
    are equivalent, else the majority direction, or "changes" if the other direction has more than 20% of them.
    resolution: the resolution level k. With resolution = k > 1, every k time steps are averaged into one, the method runs with
    the maximum delay delta // k, and the result comes back on the original time steps, with delays in original time
    steps. This is faster. A delay below about k / 2 time steps then looks like zero. win and shift stay in original
    time steps."""
    resolution = _check_resolution(resolution, delta, params)
    if resolution > 1:
        T = len(U)
        low = analyze(coarsen(U, resolution), coarsen(W, resolution), delta // resolution, rng, K, None, signs, sigma,
                      None if win is None else max(1, int(win) // resolution), None if shift is None else max(1, int(shift) // resolution),
                      distance_test, gate, 1)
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
    win = 10 * delta if win is None else win
    shift = delta if shift is None else shift
    if signs is None:                                              # the signs serve the correlation search only
        skip = gate is not None and not gate["shape"]["on"]
        signs = np.ones(1 if np.ndim(U) == 1 else np.shape(U)[1]) if skip else coordinate_signs(U, W, delta)
    p = default_params(delta, T) if params is None else params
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
        out, s_, z = report.outcome(obs[r]["delay"], pv)
        res[r] = dict(outcome=out, p_value=pv, s=s_, z=z, delay=obs[r]["delay"], score=obs[r]["score"], removed=obs[r]["removed"])
    a, c = scale_and_level(U, W, res["shape"]["delay"])
    res["shape"]["scale"], res["shape"]["level"] = a, c
    w = report_windows(res, win, shift, sigma, distance_test, gate)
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
    return res
