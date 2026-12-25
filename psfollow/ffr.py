"""Python interface to ffr.c, plus the data generator. Builds the C library on first use."""
import ctypes
import os
import subprocess
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
_SO = os.path.join(HERE, "libffr.so")


def _build():
    """Builds ffr.c next to this file with the command cc. Used only in a source folder without an installed package."""
    src = os.path.join(HERE, "ffr.c")
    base = ["cc", "-O3", "-shared", "-fPIC", "-o", _SO, src, "-lm"]
    if subprocess.call(base[:2] + ["-march=native"] + base[2:], stderr=subprocess.DEVNULL) != 0:
        subprocess.check_call(base)                           # some compilers do not know -march=native


def _load():
    """Loads the C library. An installed package (pip) has the library built at install time, as psfollow/_ffr.<tag>.
    A source folder builds the library on first use. A library from another system is built again."""
    from importlib.machinery import EXTENSION_SUFFIXES
    for suffix in EXTENSION_SUFFIXES:
        path = os.path.join(HERE, "_ffr" + suffix)
        if os.path.exists(path):
            return ctypes.CDLL(path)
    src = os.path.join(HERE, "ffr.c")
    if not os.path.exists(_SO) or os.path.getmtime(_SO) < os.path.getmtime(src):
        _build()
    try:
        return ctypes.CDLL(_SO)
    except OSError:                                           # for example a Linux library in a folder that is now used under macOS
        _build()
        return ctypes.CDLL(_SO)


def _lib():
    L = _load()
    dp = np.ctypeslib.ndpointer(dtype=np.float64, flags="C_CONTIGUOUS")
    ip = np.ctypeslib.ndpointer(dtype=np.int32, flags="C_CONTIGUOUS")
    ci, cd = ctypes.c_int, ctypes.c_double
    L.local_scores.argtypes = [dp, dp, ci, ci, ci, ci, ci, dp, ctypes.POINTER(ci), ctypes.POINTER(ci)]
    L.local_scores.restype = None
    L.local_scores_par.argtypes = [dp, dp, ci, ci, ci, ci, dp, ctypes.POINTER(ci), ctypes.POINTER(ci)]
    L.local_scores_par.restype = None
    L.local_scores_mask.argtypes = [dp, dp, ci, ci, ci, ci, np.ctypeslib.ndpointer(dtype=np.uint8, flags="C_CONTIGUOUS"),
                                    dp, ctypes.POINTER(ci), ctypes.POINTER(ci)]
    L.local_scores_mask.restype = None
    L.local_scores_dist.argtypes = [dp, dp, ci, ci, ci, ci, np.ctypeslib.ndpointer(dtype=np.uint8, flags="C_CONTIGUOUS"),
                                    dp, ctypes.POINTER(ci), ctypes.POINTER(ci)]
    L.local_scores_dist.restype = None
    L.local_scores_two.argtypes = [dp, dp, ci, ci, ci, ci, np.ctypeslib.ndpointer(dtype=np.uint8, flags="C_CONTIGUOUS"),
                                   dp, ci, dp, dp, dp, ctypes.POINTER(ci), ctypes.POINTER(ci)]
    L.local_scores_two.restype = None
    L.viterbi.argtypes = [dp, ci, ci, ci, cd, ip, ctypes.POINTER(cd), ctypes.POINTER(ctypes.c_long)]
    L.viterbi.restype = cd
    i8 = np.ctypeslib.ndpointer(dtype=np.int8, flags="C_CONTIGUOUS")
    L.viterbi_forward_block.argtypes = [dp, ci, ci, cd, dp, i8, ci]
    L.viterbi_forward_block.restype = None
    L.viterbi_backtrack.argtypes = [i8, ci, ctypes.c_long, ci, ip]
    L.viterbi_backtrack.restype = None
    L.dtw_pair.argtypes = [dp, dp, ci, ci, ci, dp, ctypes.POINTER(ctypes.c_long)]
    L.dtw_pair.restype = cd
    L.mflica_windows.argtypes = [dp, dp, ci, ci, ci, ci, cd, dp, dp, ctypes.POINTER(ctypes.c_long)]
    L.mflica_windows.restype = ci
    L.dtw2.argtypes = [dp, dp, ci, ci, ci, ip, ip, ctypes.POINTER(ctypes.c_long)]
    L.dtw2.restype = ci
    return L


LIB = _lib()


def _as2d(X):
    """Series as a C-contiguous array with T rows and D columns."""
    X = np.asarray(X, dtype=np.float64)
    return np.ascontiguousarray(X.reshape(len(X), -1))


def local_scores(U, W, delta, h, par=-1, mode="pooled", mask=None):
    """Score matrix C[t, d + delta] and the valid time range [t0, t1).
    U and W have T rows and D columns (or length T for one dimension).
    mode = "pooled": sum of covariances over dimensions / sqrt(total variances).
    mode = "mean": mean of the correlation of each dimension.
    par = 0 or 1 uses only the even or the odd time steps (one dimension only).
    mask = array of 0 and 1 uses only the time steps with 1 (any number of dimensions, pooled score)."""
    U2, W2 = _as2d(U), _as2d(W)
    T, D = U2.shape
    C = np.zeros((T, 2 * delta + 1))
    t0, t1 = ctypes.c_int(), ctypes.c_int()
    if mask is not None:
        LIB.local_scores_mask(U2, W2, T, D, delta, h, np.ascontiguousarray(mask, dtype=np.uint8), C, t0, t1)
    elif par < 0:
        LIB.local_scores(U2, W2, T, D, delta, h, 0 if mode == "pooled" else 1, C, t0, t1)
    else:
        assert D == 1, "the parity split is implemented for one dimension"
        LIB.local_scores_par(U2.ravel(), W2.ravel(), T, delta, h, par, C, t0, t1)
    return C, t0.value, t1.value


def distance_scores(U, W, delta, h, mask=None):
    """Design B. Score matrix C[t, d + delta] = - mean squared distance between the segment of U around t - d
    and the segment of W around t, and the valid time range [t0, t1). The values are taken as they are."""
    U2, W2 = _as2d(U), _as2d(W)
    T, D = U2.shape
    C = np.zeros((T, 2 * delta + 1))
    t0, t1 = ctypes.c_int(), ctypes.c_int()
    m = np.ones(T, dtype=np.uint8) if mask is None else np.ascontiguousarray(mask, dtype=np.uint8)
    LIB.local_scores_dist(U2, W2, T, D, delta, h, m, C, t0, t1)
    return C, t0.value, t1.value


def two_tables(U, W, delta, h, mask=None, signs=None, position="distance"):
    """Two relations. One pass gives the position table and the shape table, C[t, d + delta], on [t0, t1).
    position: minus the mean squared distance between the segment of U around t - d and the segment of W around t
              (position="distance", the score of Design B), or minus the squared distance between the two
              levels (position="level")
    shape:    pooled correlation of the two segments, with one sign per dimension (signs, default +1)
    Also returns avgcov[q, d + delta], the mean covariance of dimension q at every delay."""
    U2, W2 = _as2d(U), _as2d(W)
    T, D = U2.shape
    c = 0.5 * (U2.mean(axis=0) + W2.mean(axis=0))            # one common constant: no score changes
    U2, W2 = np.ascontiguousarray(U2 - c), np.ascontiguousarray(W2 - c)
    nd = 2 * delta + 1
    Cp, Cs, av = np.zeros((T, nd)), np.zeros((T, nd)), np.zeros((D, nd))
    t0, t1 = ctypes.c_int(), ctypes.c_int()
    m = np.ones(T, dtype=np.uint8) if mask is None else np.ascontiguousarray(mask, dtype=np.uint8)
    sg = np.ones(D) if signs is None else np.ascontiguousarray(signs, dtype=np.float64)
    LIB.local_scores_two(U2, W2, T, D, delta, h, m, sg, 0 if position == "distance" else 1, Cp, Cs, av, t0, t1)
    return Cp, Cs, av / max(1, t1.value - t0.value), t0.value, t1.value


def best_delay(C, t0, t1, delta, lam):
    """Delay d(t) on [t0, t1) that maximizes sum of scores - lam * total change. d > 0: W follows U."""
    T, nd = C.shape
    path = np.zeros(T, dtype=np.int32)
    ss, nc = ctypes.c_double(), ctypes.c_long()
    obj = LIB.viterbi(C, nd, t0, t1, float(lam), path, ss, nc)
    d = path.astype(float) - delta
    d[:t0] = np.nan
    d[t1:] = np.nan
    n = t1 - t0
    return d, obj / n, ss.value / n, nc.value


def lag1(x):
    x = x - x.mean()
    return float(np.dot(x[:-1], x[1:]) / np.dot(x, x))


def default_lambda(U, W, delta):
    """Proposed default: lam = delta * (1 - r), r = mean lag-one autocorrelation of the two series."""
    r = 0.5 * (lag1(U) + lag1(W))
    return delta * (1.0 - r)


def to_evidence(C):
    """Evidence per time step for a positive relation: -0.5 * log(1 - c^2) if c > 0, else 0.
    For Gaussian noise this is the gain in log-likelihood when W is explained by the delayed U."""
    c = np.clip(C, 0.0, 0.999999)
    return -0.5 * np.log1p(-c * c)


def planned_method(U, W, delta, h=None, lam=None, lam_mult=1.0, score="correlation", mode="pooled"):
    """score = "correlation": local score is the segment correlation (first design).
    score = "evidence": local score is -0.5 * log(1 - c^2) (second design)."""
    h = 10 * delta if h is None else h
    lam = default_lambda(U, W, delta) * lam_mult if lam is None else lam
    C, t0, t1 = local_scores(U, W, delta, h, mode=mode)
    S = to_evidence(C) if score == "evidence" else C
    d, obj, strength, nchange = best_delay(S, t0, t1, delta, lam)
    return dict(delay=d, objective=obj, strength=strength, nchange=nchange, lam=lam, t0=t0, t1=t1)


def planned_method_blocks(U, W, delta, h, lam, block=50000, mode="pooled"):
    """The same result as planned_method(), for long series. The scores are computed block by block,
    so the memory is one block of scores plus one byte per time step and delay."""
    U2, W2 = _as2d(U), _as2d(W)
    T = len(U2)
    nd, hl = 2 * delta + 1, h // 2
    hr = h - hl
    t0, t1 = delta + hl, T - delta - hr + 1
    n = t1 - t0
    bp = np.zeros((n, nd), dtype=np.int8)
    V = np.zeros(nd)
    for a in range(t0, t1, block):
        b = min(a + block, t1)
        C, c0, c1 = local_scores(U2[a - delta - hl:b + delta + hr - 1], W2[a - delta - hl:b + delta + hr - 1], delta, h, mode=mode)
        assert c1 - c0 == b - a
        LIB.viterbi_forward_block(np.ascontiguousarray(C[c0:c1]), nd, b - a, float(lam), V, bp[a - t0:b - t0], int(a == t0))
    path = np.zeros(n, dtype=np.int32)
    LIB.viterbi_backtrack(bp, nd, n, int(np.argmax(V)), path)
    d = np.full(T, np.nan)
    d[t0:t1] = path - delta
    return dict(delay=d, t0=t0, t1=t1)


# ---------------------------------------------------------------- calibration on one pair
H_FACTORS = [0.5, 1, 2, 5, 10]                       # segment length h = factor * delta
LAM_GRID = [0.0, 0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0, 30.0]


def _align_corr(Ub, Wb, d, k0, k1):
    """Correlation between W and the delay-corrected U on the held-out half."""
    k = np.arange(k0, k1)
    y, x = Wb[k], Ub[k - d[k0:k1].astype(int)]
    if y.ndim == 1:
        return float(np.corrcoef(y, x)[0, 1])
    x, y = x - x.mean(axis=0), y - y.mean(axis=0)
    return float(np.sum(x * y) / np.sqrt(np.sum(x * x) * np.sum(y * y)))


def calibrate(U, W, delta, score="evidence", mode="pooled"):
    """Choose (h, lam) from one pair. The odd samples fit the delay. The even samples judge it.
    Both halves run at half the sampling rate, so delta and h are halved there.
    Returns h and lam for the full-rate series."""
    Ua, Wa = np.ascontiguousarray(U[1::2]), np.ascontiguousarray(W[1::2])
    Ub, Wb = U[0::2], W[0::2]
    n = min(len(Ua), len(Ub))
    Ua, Wa, Ub, Wb = Ua[:n], Wa[:n], Ub[:n], Wb[:n]
    dl = max(1, delta // 2)
    hs = [max(4, int(round(f * delta / 2))) for f in H_FACTORS]
    k0 = dl + max(hs) // 2 + 1
    k1 = n - k0
    best = (-np.inf, None, None)
    G = np.zeros((len(H_FACTORS), len(LAM_GRID)))
    for i, (f, h2) in enumerate(zip(H_FACTORS, hs)):
        C, t0, t1 = local_scores(Ua, Wa, dl, h2, mode=mode)
        S = to_evidence(C) if score == "evidence" else C
        for j, lam in enumerate(LAM_GRID):
            d = best_delay(S, t0, t1, dl, lam)[0]
            crit = _align_corr(Ub, Wb, d, k0, k1)
            G[i, j] = crit
            if crit > best[0]:
                best = (crit, int(round(f * delta)), lam)
    return dict(h=best[1], lam=best[2], held_out_corr=best[0], grid=G)


def choose_from_grid(G, delta, rule="best", tol=0.01):
    """rule = "best": the candidate with the highest held-out score.
    rule = "flexible": among candidates within tol (relative) of the best, the smallest lam, then the shortest h."""
    if rule == "best":
        i, j = np.unravel_index(np.argmax(G), G.shape)
    else:
        ok = G >= G.max() - tol * abs(G.max())
        j = min(jj for ii in range(G.shape[0]) for jj in range(G.shape[1]) if ok[ii, jj])
        i = min(ii for ii in range(G.shape[0]) if ok[ii, j])
    return int(round(H_FACTORS[i] * delta)), LAM_GRID[j]


def calibrate_window(U, W, delta):
    """Same held-out rule for windowed cross correlation: choose the window length."""
    Ua, Wa = np.ascontiguousarray(U[1::2]), np.ascontiguousarray(W[1::2])
    Ub, Wb = U[0::2], W[0::2]
    n = min(len(Ua), len(Ub))
    Ua, Wa, Ub, Wb = Ua[:n], Wa[:n], Ub[:n], Wb[:n]
    dl = max(1, delta // 2)
    hs = [max(4, int(round(f * delta / 2))) for f in H_FACTORS]
    k0 = dl + max(hs) // 2 + 1
    k1 = n - k0
    best = (-np.inf, None)
    for f, h2 in zip(H_FACTORS, hs):
        d = windowed_cross_correlation(Ua, Wa, dl, h2, max(1, h2 // 10))["delay"]
        crit = _align_corr(Ub, Wb, d, k0, k1)
        if crit > best[0]:
            best = (crit, int(round(f * delta)))
    return dict(h=best[1], held_out_corr=best[0])


def windowed_cross_correlation(U, W, delta, win, shift):
    """Best lag per window (largest correlation). Each time step takes the window with the nearest center."""
    T = len(U)
    C, t0, t1 = local_scores(U, W, delta, win)
    centers = np.arange(t0, t1, shift)
    lag = C[centers].argmax(axis=1) - delta
    peak = C[centers].max(axis=1)
    idx = np.clip(np.rint((np.arange(T) - t0) / shift).astype(int), 0, len(centers) - 1)
    return dict(delay=lag[idx].astype(float), peak=peak[idx], n_windows=len(centers))


def mflica_following(U, W, win, shift, sigma=0.5, band_frac=0.1):
    """C port of the mFLICA following relation on sliding windows (leader candidate U, follower candidate W).
    direction: +1 if W follows U, -1 if U follows W, 0 if none. It uses the package rule: each time step
    takes the value of the last window that starts at or before it.
    delay: mean (j - i) on the path, taken from the window with the nearest center (our own derivation;
    the package does not return a delay per time step)."""
    U2, W2 = _as2d(U), _as2d(W)
    T, D = U2.shape
    nmax = T // shift + 2
    foll = np.zeros(nmax)
    lagmat = np.zeros((nmax, win))
    cells = ctypes.c_long(0)
    nw = LIB.mflica_windows(U2, W2, T, D, win, shift, band_frac, foll, lagmat, cells)
    foll, lagmat = foll[:nw], lagmat[:nw]
    t = np.arange(T)
    wdir = np.clip(t // shift, 0, nw - 1)
    direction = np.where(np.abs(foll[wdir]) >= sigma, np.sign(foll[wdir]), 0.0)
    wc = np.clip(np.rint((t - win / 2) / shift).astype(int), 0, nw - 1)
    j = np.clip(t - wc * shift, 0, win - 1)
    delay = lagmat[wc, j]
    return dict(direction=direction, delay=delay, follval=foll, cells=cells.value, n_windows=nw)


def single_dtw(U, W, delta):
    """One banded DTW pass over the full pair, with the DTW routine of the mFLICA port."""
    U2, W2 = _as2d(U), _as2d(W)
    T, D = U2.shape
    lag = np.zeros(T)
    cells = ctypes.c_long(0)
    f = LIB.dtw_pair(U2, W2, T, D, delta, lag, cells)
    return dict(delay=lag, follval=f, cells=cells.value)


# ---------------------------------------------------------------- data generator
def smooth_noise(n, m, rng):
    z = rng.standard_normal(n + m - 1)
    u = np.convolve(z, np.ones(m) / m, mode="valid")
    return (u - u.mean()) / u.std()


def true_delay(case, T):
    t = np.arange(T)
    if case == "constant":
        return np.full(T, 10.0)
    if case == "slow_change":
        return 10.0 + 8.0 * np.sin(2 * np.pi * t / 2000.0)
    if case == "fast_change":
        return 10.0 + 8.0 * np.sin(2 * np.pi * t / 400.0)
    if case == "switch":
        return np.where(t < T // 2, 10.0, -10.0)
    if case == "unrelated":
        return np.full(T, np.nan)
    raise ValueError(case)


def _noise(T, rng, ar):
    """Noise with unit variance. ar = 0: white. ar > 0: each value is ar times the previous value plus a new shock."""
    if ar == 0.0:
        return rng.standard_normal(T)
    from scipy.signal import lfilter
    z = rng.standard_normal(T + 500)
    return lfilter([np.sqrt(1.0 - ar * ar)], [1.0, -ar], z)[500:]


def make_pair(case, T, noise, rng, m=15, pad=64, D=1, scales=None, ar=0.0):
    """U is smoothed white noise with unit variance. W(t) = U(t - d(t)) + noise.
    D > 1 gives T rows and D columns. All dimensions share the delay d(t).
    scales multiplies the signal of each dimension. The noise has the same size in every dimension."""
    d = true_delay(case, T)
    scales = [1.0] * D if scales is None else scales
    Us, Ws = [], []
    for q in range(D):
        Uext = scales[q] * smooth_noise(T + 2 * pad, m, rng)
        U = Uext[pad:pad + T].copy()
        if case == "unrelated":
            W = scales[q] * smooth_noise(T, m, rng)
        else:
            pos = np.arange(T) - d + pad
            W = np.interp(pos, np.arange(T + 2 * pad), Uext)
        W = W + noise * _noise(T, rng, ar)
        Us.append(U); Ws.append(W)
    if D == 1:
        return Us[0], Ws[0], d
    return np.column_stack(Us), np.column_stack(Ws), d
