"""The competing-path gap of a window vote (Corollary 4.2 of the paper), for the searches of PS-Follow.
For a window I and a reported direction g, the gap is the optimum of the path objective minus the best objective of
a path whose vote for g fails in I. The stability radius R of Theorem 4.1 obeys gap / (2 n) <= R <= gap / 2, where n
is the number of centers of the search. A gap of zero means that a path with another vote ties with the optimum."""
import ctypes
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import numpy as np

_SO = os.path.join(HERE, "libvotegap.so")
NEG = -1e300


def _lib():
    src = os.path.join(HERE, "vote_gap.c")
    if not os.path.exists(_SO) or os.path.getmtime(_SO) < os.path.getmtime(src):
        subprocess.check_call(["cc", "-O3", "-shared", "-fPIC", "-o", _SO, src, "-lm"])
    try:
        L = ctypes.CDLL(_SO)
    except OSError:                                           # a library from another system is built again
        subprocess.check_call(["cc", "-O3", "-shared", "-fPIC", "-o", _SO, src, "-lm"])
        L = ctypes.CDLL(_SO)
    dp = np.ctypeslib.ndpointer(dtype=np.float64, flags="C_CONTIGUOUS")
    L.forward_backward.argtypes = [dp, ctypes.c_long, ctypes.c_int, ctypes.c_double, dp, dp]
    L.forward_backward.restype = ctypes.c_double
    L.best_competitor.argtypes = [dp, ctypes.c_long, ctypes.c_int, ctypes.c_double, dp, dp, ctypes.c_long, ctypes.c_long, ctypes.c_int, ctypes.c_double]
    L.best_competitor.restype = ctypes.c_double
    return L


_L = None


class Table:
    """The standardized score table Q (n centers by 2 delta + 1 lags) of one search with its penalty."""
    def __init__(self, Q, lam):
        global _L
        if _L is None:
            _L = _lib()
        self.Q = np.ascontiguousarray(Q, float)
        self.n, self.nd = self.Q.shape
        self.lam = float(lam)
        self.V, self.S = np.zeros_like(self.Q), np.zeros_like(self.Q)
        self.optimum = _L.forward_backward(self.Q, self.n, self.nd, self.lam, self.V, self.S)

    def gap(self, a, b, g, sigma=0.5):
        """The gap for the direction g (+1 or -1) on the window of the centers a..b-1."""
        best = _L.best_competitor(self.Q, self.n, self.nd, self.lam, self.V, self.S, int(a), int(b), int(g), float(sigma) * (b - a))
        if best <= NEG / 2:
            raise MemoryError("the gap needs more memory, or no competing path exists")
        return max(self.optimum - best, 0.0)


def search_table(U, W, delta, relation, params=None, signs=None):
    """The table of one search of PS-Follow ("position" or "shape") as the package builds it, with the first center t0."""
    from psfollow import core as TR
    p = TR.default_params(delta, len(U)) if params is None else params
    signs = TR.coordinate_signs(U, W, delta) if signs is None else signs
    C, t0, t1 = TR.tables(np.ascontiguousarray(U), np.ascontiguousarray(W), delta, p[relation]["h"], signs)
    return Table(TR.scale(C[relation], t0, t1)[t0:t1], p[relation]["lam"]), t0, t1


def window_gaps(table, t0, t1, delay, T, win, shift, sigma=0.5):
    """For every report window of the package (start a multiple of shift) with a vote for a direction: the start, the
    direction g, and the gap. delay is the delay of the search per time step, with nan outside t0..t1."""
    out = []
    sg = np.sign(delay)
    for a in np.arange(0, max(1, T - win + 1), shift):
        lo, hi = max(a, t0), min(a + win, t1)
        if hi - lo < min(win, T) // 2:
            continue
        s = float(sg[lo:hi].mean())
        if abs(s) >= sigma:
            g = int(np.sign(s))
            out.append(dict(start=int(a), first=int(lo), last=int(hi), direction=g, vote=s, gap=table.gap(lo - t0, hi - t0, g, sigma)))
    return out
