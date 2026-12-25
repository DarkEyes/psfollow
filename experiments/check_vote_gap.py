"""Checks of vote_gap.py against a search over all paths, and a numerical check of Theorem 4.1 and Corollary 4.2.
Usage, from any folder: python3 check_vote_gap.py      (about one minute)
Small tables (5 to 7 centers, 3 or 5 lags) with random scores. All paths are listed.
Check 1. The gap of vote_gap.py equals the gap from the list of all paths.
Check 2. Corollary 4.2: gap / (2 n) <= R <= gap / 2, with the radius R of Theorem 4.1 from the list of all paths.
Check 3. Theorem 4.1: the disturbance of its proof with the size R makes a competing path optimal, and 200 random
         disturbances with a size below R leave every optimal path with the vote for g."""
import itertools
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import numpy as np
import vote_gap as VG


def all_paths(n, nd):
    out = []
    def grow(p):
        if len(p) == n:
            out.append(tuple(p)); return
        for e in (p[-1] - 1, p[-1], p[-1] + 1):
            if 0 <= e < nd:
                grow(p + [e])
    for d in range(nd):
        grow([d])
    return np.array(out)


def objective(Q, P, lam):
    return Q[np.arange(Q.shape[0])[None, :], P].sum(axis=1) - lam * np.abs(np.diff(P, axis=1)).sum(axis=1)


rng = np.random.default_rng(5)
bad1 = bad2 = bad3 = cases = 0
worst = 0.0
for trial in range(400):
    n, delta = int(rng.integers(5, 8)), int(rng.integers(1, 3))
    nd, lam, sigma = 2 * delta + 1, float(rng.choice([0.3, 1.0, 3.0])), float(rng.choice([0.5, 0.34, 1.0]))
    Q = rng.standard_normal((n, nd)) * float(rng.choice([0.5, 2.0]))
    if trial % 4 == 0:
        Q = np.round(Q)                                   # ties
    a = int(rng.integers(0, n - 1)); b = int(rng.integers(a + 1, n + 1))
    g = int(rng.choice([-1, 1]))
    P = all_paths(n, nd)
    F = objective(Q, P, lam)
    vote = g * np.sign(P[:, a:b] - delta).mean(axis=1)
    comp = vote < sigma
    gap_list = max(F.max() - F[comp].max(), 0.0)
    T = VG.Table(Q, lam)
    gap_code = T.gap(a, b, g, sigma)
    cases += 1
    worst = max(worst, abs(gap_code - gap_list))
    bad1 += abs(gap_code - gap_list) > 1e-9
    # the radius of Theorem 4.1 from the list of all paths
    H = (P[:, None, :] != P[None, comp, :]).sum(axis=2)            # paths by competitors
    D = F[:, None] - F[None, comp]
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = np.where(H > 0, np.maximum(D, 0.0) / (2.0 * H), 0.0)
    r_pi = ratio.max(axis=0)
    R = float(r_pi.min())
    bad2 += not (gap_list / (2 * n) - 1e-9 <= R <= gap_list / 2 + 1e-9)
    # Theorem 4.1, attainment: plus R on the cells of the best competitor, minus R elsewhere
    pi = P[comp][int(np.argmin(r_pi))]
    E = -R * np.ones_like(Q); E[np.arange(n), pi] = R
    F2 = objective(Q + E, P, lam)
    ok = F2[comp].max() >= F2.max() - 1e-9
    # Theorem 4.1, safety: below R, every optimal path keeps the vote
    for _ in range(200):
        if R <= 1e-12:
            break
        E = rng.uniform(-1, 1, Q.shape) if rng.random() < 0.5 else rng.choice([-1.0, 1.0], Q.shape)
        F3 = objective(Q + 0.999 * R * E, P, lam)
        ok = ok and not np.any(comp & (F3 >= F3.max() - 1e-12))
    bad3 += not ok
print(f"== tables {cases}; check 1, gaps that differ from the list of all paths: {bad1} (largest difference {worst:.1e}); "
      f"check 2, tables outside the bounds of Corollary 4.2: {bad2}; check 3, tables that contradict Theorem 4.1: {bad3}")
