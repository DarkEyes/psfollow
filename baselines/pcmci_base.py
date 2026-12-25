"""Baseline: PCMCI (Runge et al., 2019, Science Advances), through the package tigramite.
Settings: partial correlation as the independence test, lags 1 to the maximum delay, pc_alpha = 0.05, and the p-values of
the links corrected by the false discovery rate (Benjamini and Hochberg) at the level 0.05. These are package defaults,
except the correction, which the package offers as an option.
The method gives lagged links. Our rule for a direction (not part of PCMCI):
  W follows U   if a link U(t - lag) -> W(t) is significant and no link W(t - lag) -> U(t) is significant
  U follows W   the reverse
  both          the direction of the link with the largest absolute strength
  none          no significant link between the two series
The delay is the lag of the strongest link of the reported direction.
Several dimensions: each series is one vector-valued variable, with the multivariate partial correlation test.

analyze_plus runs PCMCI+ (Runge, 2020, UAI), the version of the same package that also tests links at lag 0.
Settings: lags 0 to the maximum delay, pc_alpha = 0.01 (the package default). The rule for a direction is the same and
uses the links with a lag of at least 1. A pair with a link at lag 0 alone gets no direction (the two series move together)."""
import numpy as np
from tigramite import data_processing as pp
from tigramite.pcmci import PCMCI
from tigramite.independence_tests.parcorr import ParCorr
from tigramite.independence_tests.parcorr_mult import ParCorrMult


def analyze(U, W, delta, alpha=0.05, pc_alpha=0.05):
    U = np.asarray(U, float); W = np.asarray(W, float)
    U = U[:, None] if U.ndim == 1 else U
    W = W[:, None] if W.ndim == 1 else W
    D = U.shape[1]
    data = np.hstack([U, W])
    if D == 1:
        df, test = pp.DataFrame(data), ParCorr(significance="analytic")
    else:
        vec = {0: [(k, 0) for k in range(D)], 1: [(D + k, 0) for k in range(D)]}
        df, test = pp.DataFrame(data, vector_vars=vec), ParCorrMult(significance="analytic")
    res = PCMCI(dataframe=df, cond_ind_test=test, verbosity=0).run_pcmci(tau_min=1, tau_max=int(delta), pc_alpha=pc_alpha,
                                                                        fdr_method="fdr_bh", alpha_level=alpha)
    q, v = res["p_matrix"], np.abs(res["val_matrix"])
    out = {}
    for name, (i, j) in {"fwd": (0, 1), "rev": (1, 0)}.items():
        sig = q[i, j, 1:] <= alpha
        s = np.where(sig, v[i, j, 1:], 0.0)
        out[name] = (bool(sig.any()), float(s.max()), int(s.argmax()) + 1)
    f, r = out["fwd"], out["rev"]
    direction = 0 if not (f[0] or r[0]) else (1 if (f[0] and not r[0]) or (f[0] and r[0] and f[1] >= r[1]) else -1)
    delay = f[2] if direction == 1 else (r[2] if direction == -1 else 0)
    return dict(direction=direction, delay=delay, fwd=f, rev=r)


def analyze_plus(U, W, delta, pc_alpha=0.01):
    U = np.asarray(U, float); W = np.asarray(W, float)
    U = U[:, None] if U.ndim == 1 else U
    W = W[:, None] if W.ndim == 1 else W
    D = U.shape[1]
    data = np.hstack([U, W])
    if D == 1:
        df, test = pp.DataFrame(data), ParCorr(significance="analytic")
    else:
        vec = {0: [(k, 0) for k in range(D)], 1: [(D + k, 0) for k in range(D)]}
        df, test = pp.DataFrame(data, vector_vars=vec), ParCorrMult(significance="analytic")
    res = PCMCI(dataframe=df, cond_ind_test=test, verbosity=0).run_pcmciplus(tau_min=0, tau_max=int(delta), pc_alpha=pc_alpha)
    g, v = res["graph"], np.abs(res["val_matrix"])
    out = {}
    for name, (i, j) in {"fwd": (0, 1), "rev": (1, 0)}.items():
        sig = g[i, j, 1:] == "-->"
        s = np.where(sig, v[i, j, 1:], 0.0)
        out[name] = (bool(sig.any()), float(s.max()), int(s.argmax()) + 1)
    f, r = out["fwd"], out["rev"]
    direction = 0 if not (f[0] or r[0]) else (1 if (f[0] and not r[0]) or (f[0] and r[0] and f[1] >= r[1]) else -1)
    delay = f[2] if direction == 1 else (r[2] if direction == -1 else 0)
    return dict(direction=direction, delay=delay, fwd=f, rev=r, lag0=str(g[0, 1, 0]))
