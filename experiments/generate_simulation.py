"""Generate the simulated pairs of the paper, with fixed seeds, and check them against the stored checksums.
Usage, from this folder. No path needs editing. Needs numpy only (the version in ../requirements.txt).
  python3 generate_simulation.py            write the files to ../data/simulation, then check them
  python3 generate_simulation.py --check    check the files that are there, and write nothing
  python3 generate_simulation.py --out DIR  write to another folder

Output: one file per case, csv.gz with the columns pair, role, x, y. x is the leader U, and y is the follower W.
The rows of one pair are in time order. role is test, gate, or calibration. manifest.csv lists the files.
The files with several dimensions have the columns pair, role, x1 .. xD, y1 .. yD.
The check compares the SHA-256 value of the content of every file with simulation_checksums.csv in this folder.

All series have 4,000 time steps and one dimension. U is white noise smoothed over 15 steps, with mean 0 and size 1.
Cases of Tables 1 and 2 (maximum delay 20, true delay 10)
  clear, noise 0.2
    both            W = U(t - 10) + noise
    shape_only      W = 2 U(t - 10) + 10 + noise
    shape_mirrored  W = -U(t - 10) + 10 + noise
    position_only   U = t + own movement, W = (t - 10) + own movement + noise
    neither         W = an independent series + 10 + noise
    equivalent      W = U(t) + noise
  mixed, noise 0.2, 1.0, and 2.0 (test pairs 0-19, 20-39, and 40-59)
    both_constant, both_fast_change (delay 10 + 8 sin(2 pi t / 400)), scale_offset (W = 2 U(t - 10) + 3 + noise),
    drift_level (a random walk of size 3 is added), mirrored (W = -U(t - 10) + noise),
    position_only (a common path with slowly varying speed, W is 10 steps later), unrelated, zero_delay
Cases of the level k (maximum delay 30, noise 1.0): delay 2, 5, 10, 30, a fast-changing delay, and unrelated.
Cases with D = 2 and D = 3 dimensions (maximum delay 20, true delay 10, noise 0.5, 30 pairs per case)
  position and shape   W = U(t - 10) + noise, in every dimension
  shape, one mirror    W = a U(t - 10) + c + noise, with its own scale a and level c per dimension, and a = -1.5 in the
                       first dimension (a mirror in one dimension only). a = (-1.5, 2, 0.5), c = (3, -2, 5).
  position only        a trajectory: both series move on the same straight path in D dimensions at speed 1 per step, W is
                       10 steps later, and each series has its own small movements
  unrelated            independent series"""
import csv
import gzip
import hashlib
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
SUMS = os.path.join(HERE, "simulation_checksums.csv")
T, PAD = 4000, 64
NOISES = [0.2, 1.0, 2.0]
CLEAR = ["both", "shape_only", "shape_mirrored", "position_only", "neither", "equivalent"]
MIXED = ["both_constant", "both_fast_change", "scale_offset", "drift_level", "mirrored", "position_only", "unrelated", "zero_delay"]
ROUGH = ["delay 2", "delay 5", "delay 10", "delay 30", "fast-changing delay", "unrelated"]
NO_DIRECTION = {"neither", "equivalent", "unrelated", "zero_delay"}
DIMS = [2, 3]
DIM_CASES = ["position and shape", "shape, one mirror", "position only", "unrelated"]
DIM_NOISE, DIM_PAIRS = 0.5, 30
DIM_SCALE, DIM_LEVEL = np.array([-1.5, 2.0, 0.5]), np.array([3.0, -2.0, 5.0])
DIM_DESC = {"position and shape": "W = U(t - 10) + noise in every dimension", "shape, one mirror": "W = a U(t - 10) + c + noise, a = (-1.5, 2, 0.5), c = (3, -2, 5)",
            "position only": "same straight path at speed 1, W is 10 steps later, own small movements", "unrelated": "independent series"}
DESC = {("clear", "both"): "W = U(t - 10) + noise", ("clear", "shape_only"): "W = 2 U(t - 10) + 10 + noise", ("clear", "shape_mirrored"): "W = -U(t - 10) + 10 + noise",
        ("clear", "position_only"): "same straight path at speed 1, W is 10 steps later, own small movements", ("clear", "neither"): "independent series at offset 10",
        ("clear", "equivalent"): "W = U(t) + noise", ("mixed", "both_constant"): "W = U(t - 10) + noise", ("mixed", "both_fast_change"): "W = U(t - d(t)) + noise, d(t) = 10 + 8 sin(2 pi t / 400)",
        ("mixed", "scale_offset"): "W = 2 U(t - 10) + 3 + noise", ("mixed", "drift_level"): "W = U(t - 10) + noise + random walk of size 3",
        ("mixed", "mirrored"): "W = -U(t - 10) + noise", ("mixed", "position_only"): "common path with slowly varying speed, W is 10 steps later",
        ("mixed", "unrelated"): "independent series", ("mixed", "zero_delay"): "W = U(t) + noise"}


def smooth_noise(n, m, rng):
    z = rng.standard_normal(n + m - 1)
    u = np.convolve(z, np.ones(m) / m, mode="valid")
    return (u - u.mean()) / u.std()


def shifted(Uext, d):
    """U(t - d) for t = 0 .. T-1, by linear interpolation. d is a number or one value per time step."""
    return np.interp(np.arange(T) - d + PAD, np.arange(len(Uext)), Uext)


def unit(x):
    return (x - x.mean()) / x.std()


def fast_delay():
    return 10.0 + 8.0 * np.sin(2 * np.pi * np.arange(T) / 400.0)


def make_clear(case, rng):
    Uext = smooth_noise(T + 2 * PAD, 15, rng)
    U = Uext[PAD:PAD + T].copy()
    e = 0.2 * rng.standard_normal(T)
    if case == "both":
        return U, shifted(Uext, 10.0) + e
    if case == "shape_only":
        return U, 2.0 * shifted(Uext, 10.0) + 10.0 + e
    if case == "shape_mirrored":
        return U, -shifted(Uext, 10.0) + 10.0 + e
    if case == "position_only":
        P = np.arange(T, dtype=float)
        return P + smooth_noise(T, 15, rng), (P - 10.0) + smooth_noise(T, 15, rng) + e
    if case == "neither":
        return U, smooth_noise(T, 15, rng) + 10.0 + e
    if case == "equivalent":
        return U, U + e
    raise ValueError(case)


def make_mixed(case, s, rng):
    Uext = smooth_noise(T + 2 * PAD, 15, rng)
    U = Uext[PAD:PAD + T].copy()
    e = s * rng.standard_normal(T)
    if case == "both_constant":
        return U, shifted(Uext, 10.0) + e
    if case == "both_fast_change":
        return U, shifted(Uext, fast_delay()) + e
    if case == "scale_offset":
        return U, 2.0 * shifted(Uext, 10.0) + 3.0 + e
    if case == "drift_level":
        return U, shifted(Uext, 10.0) + e + 3.0 * unit(np.cumsum(rng.standard_normal(T)))
    if case == "mirrored":
        return U, -shifted(Uext, 10.0) + e
    if case == "position_only":
        P = np.cumsum(1.0 + 0.3 * smooth_noise(T + 2 * PAD, 400, rng))
        return P[PAD:PAD + T] + s * smooth_noise(T, 15, rng), P[PAD - 10:PAD - 10 + T] + s * smooth_noise(T, 15, rng)
    if case == "unrelated":
        return U, smooth_noise(T, 15, rng) + e
    if case == "zero_delay":
        return U, U + e
    raise ValueError(case)


def make_rough(case, rng):
    Uext = smooth_noise(T + 2 * PAD, 15, rng)
    U = Uext[PAD:PAD + T].copy()
    e = 1.0 * rng.standard_normal(T)
    if case == "unrelated":
        return U, smooth_noise(T, 15, rng) + e
    d = fast_delay() if case.startswith("fast") else float(case.split()[1])
    return U, shifted(Uext, d) + e


def make_dims(case, D, rng):
    """One pair with D dimensions. U and W have the shape (T, D)."""
    Uext = np.column_stack([smooth_noise(T + 2 * PAD, 15, rng) for _ in range(D)])
    U = Uext[PAD:PAD + T].copy()
    lag = Uext[PAD - 10:PAD - 10 + T]                         # U(t - 10)
    e = DIM_NOISE * rng.standard_normal((T, D))
    if case == "position and shape":
        W = lag + e
    elif case == "shape, one mirror":
        W = DIM_SCALE[:D] * lag + DIM_LEVEL[:D] + e
    elif case == "position only":
        path = np.arange(-10, T)[:, None] * np.ones(D) / np.sqrt(D)          # speed 1 per step along the diagonal
        U = path[10:] + np.column_stack([smooth_noise(T, 15, rng) for _ in range(D)])
        W = path[:T] + np.column_stack([smooth_noise(T, 15, rng) for _ in range(D)]) + e
    elif case == "unrelated":
        W = np.column_stack([smooth_noise(T, 15, rng) for _ in range(D)]) + e
    else:
        raise ValueError(case)
    return np.ascontiguousarray(U), np.ascontiguousarray(W)


def dims_file(D, case):
    return f"dims_{D}d_" + case.replace(",", "").replace(" ", "_") + ".csv.gz"


def text_dims(pairs, D):
    out = ["pair,role," + ",".join(f"x{j + 1}" for j in range(D)) + "," + ",".join(f"y{j + 1}" for j in range(D)) + "\n"]
    for k, (U, W) in enumerate(pairs):
        name = f"test_{k:02d}"
        out.append("".join(f"{name},test," + ",".join(repr(float(v)) for v in u) + "," + ",".join(repr(float(v)) for v in w) + "\n" for u, w in zip(U, W)))
    return "".join(out)


def load_dims(folder, D, case):
    """The pairs of one case with D dimensions, in the order of the file: [(U, W), ...] with arrays of the shape (T, D)."""
    A = np.loadtxt(os.path.join(folder, dims_file(D, case)), delimiter=",", skiprows=1, usecols=range(2, 2 + 2 * D), dtype=float, ndmin=2)
    return [(np.ascontiguousarray(A[k * T:(k + 1) * T, :D]), np.ascontiguousarray(A[k * T:(k + 1) * T, D:])) for k in range(len(A) // T)]


def make(family, case, k, rng):
    """k chooses the noise level of the mixed cases."""
    return make_clear(case, rng) if family == "clear" else make_mixed(case, NOISES[k % 3], rng)


def text(groups):
    out = ["pair,role,x,y\n"]
    for role, pairs in groups:
        for k, (U, W) in enumerate(pairs):
            name = f"{role}_{k:02d}"
            out.append("".join(f"{name},{role},{float(u)!r},{float(w)!r}\n" for u, w in zip(U, W)))
    return "".join(out)


def build():
    """Returns {file name: content} and the rows of the manifest. The seeds are the seeds of the first runs."""
    files, man = {}, []
    for family, cases in [("clear", CLEAR), ("mixed", MIXED)]:
        rng = np.random.default_rng(21000 + len(family))
        cal = {case: [make(family, case, k, rng) for k in range(2)] for case in cases}
        for i, case in enumerate(cases):
            rg = np.random.default_rng(21500 + 100 * len(family) + i)
            gate = [make(family, case, k % 3, rg) for k in range(20)]
            rt = np.random.default_rng(21100 + 100 * len(family) + i)
            test = [make(family, case, k // 20, rt) for k in range(60)]
            name = f"table1_{family}_{case}.csv.gz"
            files[name] = text([("test", test), ("gate", gate), ("calibration", cal[case])])
            man.append(dict(file=name, set="Tables 1 and 2", case=f"{family}, {case}", generator=DESC[(family, case)], length=T, delta=20,
                            noise="0.2" if family == "clear" else "0.2, 1.0, and 2.0 (20 test pairs each)", pairs_test=60, pairs_gate=20, pairs_calibration=2,
                            true_direction="none" if case in NO_DIRECTION else "y follows x"))
    for i, case in enumerate(ROUGH):
        rng = np.random.default_rng(26000 + i)
        cal = [make_rough(case, rng) for _ in range(6)]
        gate = [make_rough(case, rng) for _ in range(20)]
        test = [make_rough(case, rng) for _ in range(60)]
        name = "rough_" + case.replace(" ", "_").replace("-", "_") + ".csv.gz"
        files[name] = text([("test", test), ("gate", gate), ("calibration", cal)])
        man.append(dict(file=name, set="Figure 1, level k", case=case, generator="independent series" if case == "unrelated" else "W = U(t - d) + noise", length=T, delta=30,
                        noise="1.0", pairs_test=60, pairs_gate=20, pairs_calibration=6, true_direction="none" if case == "unrelated" else "y follows x"))
    for D in DIMS:
        for i, case in enumerate(DIM_CASES):
            rng = np.random.default_rng(41000 + 100 * D + i)
            name = dims_file(D, case)
            files[name] = text_dims([make_dims(case, D, rng) for _ in range(DIM_PAIRS)], D)
            man.append(dict(file=name, set="Several dimensions", case=f"{D} dimensions, {case}", generator=DIM_DESC[case], length=T, delta=20,
                            noise=str(DIM_NOISE), pairs_test=DIM_PAIRS, pairs_gate=0, pairs_calibration=0, true_direction="none" if case == "unrelated" else "y follows x"))
    return files, man


def sha(content):
    return hashlib.sha256(content.encode()).hexdigest()


def check(folder):
    want = {r["file"]: r["sha256"] for r in csv.DictReader(open(SUMS))}
    bad = []
    for name, value in want.items():
        path = os.path.join(folder, name)
        if not os.path.exists(path) or sha(gzip.open(path, "rt", newline="").read()) != value:
            bad.append(name)
    print(f"identical: all {len(want)} files match the checksums" if not bad else "NOT identical: " + ", ".join(bad))
    return not bad


if __name__ == "__main__":
    a = sys.argv[1:]
    out = a[a.index("--out") + 1] if "--out" in a else os.path.join(HERE, "..", "data", "simulation")
    if "--check" in a:
        sys.exit(0 if check(out) else 1)
    files, man = build()
    os.makedirs(out, exist_ok=True)
    for name, content in files.items():
        with gzip.GzipFile(os.path.join(out, name), "wb", mtime=0) as f:
            f.write(content.encode())
    with open(os.path.join(out, "manifest.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(man[0].keys())); w.writeheader(); w.writerows(man)
    if "--write-checksums" in a:                 # used once, when the files of the paper were fixed
        with open(SUMS, "w", newline="") as f:
            w = csv.writer(f); w.writerow(["file", "sha256"]); w.writerows([[n, sha(c)] for n, c in files.items()])
    print(f"{len(files)} files written to {os.path.abspath(out)} (numpy {np.__version__})")
    sys.exit(0 if check(out) else 1)
