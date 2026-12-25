"""Writes the example dataset of the package, psfollow/data/baboons_aug2.npz, from data/baboon/BaboonAug2LeadXY.mat.
Usage, from this folder:  python3 export_baboons.py        Needs numpy and scipy.

The steps are the ones of run_fish.py: the event of Aug 2 is cut out, a missing position takes the previous position,
and the mean position of the group is subtracted. The file holds
  positions   array of shape (16, 600, 2): 16 baboons, 600 seconds, positions in two dimensions
  ids         the 16 identity numbers of the baboons, in the order of the first axis
Source of the data: Strandburg-Peshkin, Farine, Couzin, and Crofoot (2015), Science 348(6241), 1358-1361."""
import os
import numpy as np
from scipy.io import loadmat

HERE = os.path.dirname(os.path.abspath(__file__))


def fill_previous(A):
    A = A.copy()
    for i in range(A.shape[0]):
        for t in range(1, A.shape[1]):
            if np.isnan(A[i, t]):
                A[i, t] = A[i, t - 1]
    return A


if __name__ == "__main__":
    m = loadmat(os.path.join(HERE, "..", "data", "baboon", "BaboonAug2LeadXY.mat"))
    ids = m["ID16"].ravel().astype(int)
    st, ed = int(m["st"].squeeze()), int(m["ed"].squeeze())
    X, Y = m["TrajectoryXY"][0, 0].astype(float), m["TrajectoryXY"][0, 1].astype(float)
    if X.shape[1] != ed - st + 1:
        X, Y = X[:, st - 1:ed], Y[:, st - 1:ed]
    X, Y = fill_previous(X), fill_previous(Y)
    X, Y = X - np.nanmean(X), Y - np.nanmean(Y)
    positions = np.stack([X, Y], axis=2)
    out = os.path.join(HERE, "..", "psfollow", "data", "baboons_aug2.npz")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    np.savez_compressed(out, positions=positions, ids=ids)
    print(f"wrote {os.path.normpath(out)}: positions {positions.shape}, ids {ids.tolist()}, missing values {int(np.isnan(positions).sum())}")
