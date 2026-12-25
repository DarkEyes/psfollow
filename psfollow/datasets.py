"""Example data that comes with the package."""
import os
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))


def load_baboons():
    """One event of group movement of 16 wild baboons on Aug 2, with one position per second.
    Returns a dictionary with
      positions   array of shape (16, 600, 2): 16 baboons, 600 seconds, positions in two dimensions
      ids         list of the 16 identity numbers of the baboons, in the order of the first axis
    A missing position takes the previous position, and the mean position of the group is subtracted.
    Known answer (Amornbunchornvej et al., 2018, Figure 6): the others follow ID 3 in steps 1 to 100, and the others
    follow ID 1 in steps 200 to 300. A maximum delay of 9 seconds was used there.
    If you use this data, then cite Strandburg-Peshkin, Farine, Couzin, and Crofoot (2015). Shared decision-making
    drives collective movement in wild baboons. Science 348(6241), 1358-1361."""
    z = np.load(os.path.join(HERE, "data", "baboons_aug2.npz"))
    return dict(positions=np.ascontiguousarray(z["positions"]), ids=z["ids"].astype(int).tolist())
