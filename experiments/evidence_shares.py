"""Shares of the evidence about the lag (the table of the section "Where is the evidence about the lag?" of the paper).
Usage, from this folder. No path needs editing. Needs numpy and scipy. About 10 seconds.
  python3 evidence_shares.py            prints the table. The output of our run is ../results/evidence_shares_output.txt
Data: the reference series of the data folder, and 20 simulated references of each kind from generate_simulation.py.
Method: for each reference U, each block of h = delta time steps, and the two opposite lags +k and -k
  (k = delta / 2, rounded up), we split the squared distance of the two blocks of U into three parts:
  level + scale + shape. The script checks this identity on every block. We report the share of each part in the sums."""
import os, sys, glob, gzip, math
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)                       # the top folder of the repository
sys.path.insert(0, HERE)
sys.path.insert(0, REPO)
DATA = os.path.join(REPO, "data")

def shares(U, delta):
    U = np.asarray(U, float)
    if U.ndim == 1: U = U[:, None]
    T = len(U); h = int(min(max(delta, 4), T // 4)); k = math.ceil(delta / 2)
    tot = np.zeros(4); rabs = []
    for t0 in range(k, T - h - k, max(1, h // 2)):
        J = np.arange(t0, t0 + h); X, X2 = U[J - k], U[J + k]        # lag +k and lag -k
        if np.isnan(X).any() or np.isnan(X2).any(): continue
        xb, x2b = X.mean(0), X2.mean(0); Xc, X2c = X - xb, X2 - x2b
        S, S2 = np.sqrt((Xc ** 2).mean(0)), np.sqrt((X2c ** 2).mean(0))
        ok = S * S2 > 0
        r = np.where(ok, (Xc * X2c).mean(0) / np.where(ok, S * S2, 1), 0.0)
        level = h * ((xb - x2b) ** 2).sum(); scale = h * ((r * S - S2) ** 2).sum(); RS = h * (S ** 2 * (1 - r ** 2)).sum()
        RP = ((X - X2) ** 2).sum()
        assert abs(RP - level - scale - RS) <= 1e-8 * (1 + RP)
        tot += [RP, level, scale, RS]; rabs += list(np.abs(r[ok]))
    return tot[1:] / tot[0], h, k, float(np.median(rabs)) if rabs else float("nan")

def pooled(refs, delta):
    out = np.array([shares(U, delta)[0] for U in refs]); _, h, k, _ = shares(refs[0], delta)
    r = np.median([shares(U, delta)[3] for U in refs])
    return out.mean(0), h, k, r, len(refs)

rows = []
import generate_simulation as GS
rng = np.random.default_rng(1)
rows.append(("Simulation, smoothed noise (copy cases)", pooled([GS.make_clear("both", rng)[0] for _ in range(20)], 20)))
rows.append(("Simulation, straight motion", pooled([GS.make_clear("position_only", rng)[0] for _ in range(20)], 20)))

from scipy.io import loadmat
fish = []
for path in sorted(glob.glob(os.path.join(DATA, "fish", "TrajectoryXY*.mat"))):
    m = loadmat(path); X, Y = m["TrajectoryXY"][0, 0].astype(float), m["TrajectoryXY"][0, 1].astype(float)
    inf = m["InformedFishVec"].ravel().astype(bool)
    fish += [np.column_stack([X[i], Y[i]]) for i in np.where(inf)[0]]
rows.append(("Fish, trained fish of 24 trials", pooled(fish, 30)))

m = loadmat(os.path.join(DATA, "baboon", "BaboonAug2LeadXY.mat")); ids = m["ID16"].ravel().astype(int).tolist()
st, ed = int(m["st"].squeeze()), int(m["ed"].squeeze())
X, Y = m["TrajectoryXY"][0, 0].astype(float), m["TrajectoryXY"][0, 1].astype(float)
if X.shape[1] != ed - st + 1: X, Y = X[:, st - 1:ed], Y[:, st - 1:ed]
B = lambda i, a, b: np.column_stack([X[ids.index(i)], Y[ids.index(i)]])[a:b]
rows.append(("Baboons, ID 3, steps 1-100", pooled([B(3, 0, 100)], 9)))
rows.append(("Baboons, ID 1, steps 200-300", pooled([B(1, 199, 300)], 9)))

import run_real_shape as RR
Uy, Wy, _ = RR.load_yellowstone()
rows.append(("Yellowstone River, upstream gauge", pooled([Uy], 96)))
rows.append(("Potomac River, upstream gauge", pooled([RR.load_xy("potomac.csv.gz")[0]], 48)))
rows.append(("Gas furnace, gas rate", pooled([RR.load_xy("furnace.csv.gz")[0]], 6)))
rain = []
for f in sorted(glob.glob(os.path.join(DATA, "camels", "camels*_observed_*.csv.gz"))):
    a = np.array([[float(v) for v in r.split(",")] for r in gzip.open(f, "rt").read().strip().split("\n")[1:]])
    rain.append(a[:, 0])
rows.append(("CAMELS, rainfall of %d catchments" % len(rain), pooled(rain, 45)))

print(f"{'Reference series':42s} {'n':>4s} {'h':>4s} {'k':>3s}  {'level':>6s} {'scale':>6s} {'shape':>6s}  {'median |r|':>10s}")
for name, (sh, h, k, r, n) in rows:
    print(f"{name:42s} {n:4d} {h:4d} {k:3d}  {sh[0]:6.2f} {sh[1]:6.2f} {sh[2]:6.2f}  {r:10.2f}")
