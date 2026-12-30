"""Step 1 of 2 for the dataset `baboons` of the R package. Writes the baboon event of the Python package as plain
binary files, which make_baboons.R turns into data/baboons.rda. Run from the folder r-package:
    python3 data-raw/make_baboons.py
"""
import os
import numpy as np

here = os.path.dirname(os.path.abspath(__file__))
z = np.load(os.path.join(here, "..", "..", "psfollow", "data", "baboons_aug2.npz"))
pos = np.ascontiguousarray(z["positions"], dtype="<f8")          # shape (16, 600, 2), row-major
ids = np.ascontiguousarray(z["ids"], dtype="<i4")
assert pos.shape == (16, 600, 2) and ids.shape == (16,)
pos.tofile(os.path.join(here, "baboons_positions.bin"))
ids.tofile(os.path.join(here, "baboons_ids.bin"))
print("positions", pos.shape, "ids", ids.tolist())
