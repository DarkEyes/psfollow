"""Step 1 of 2 for the reference values of the tests of the R package.

Runs the Python package psfollow on a set of small pairs and writes the inputs, the circular shifts of the test,
and every output as plain binary files. make_reference.R turns these files into tests/testthat/reference.rds.
The tests of the R package then check that R gives the same output for the same pairs and the same shifts.

Run from the folder r-package, with the Python package of this repository:
    PYTHONPATH=.. python3 data-raw/make_reference.py
The cases without alpha and K give the same values with the released version 0.2.2.
"""
import os
import warnings
import numpy as np
import psfollow

here = os.path.dirname(os.path.abspath(__file__))
out_dir = os.path.join(here, "reference_tmp")
os.makedirs(out_dir, exist_ok=True)


class Recorder:
    """A random number generator that keeps the shifts that analyze draws."""
    def __init__(self, seed):
        self.rng, self.shifts = np.random.default_rng(seed), []

    def integers(self, low, high):
        v = int(self.rng.integers(low, high))
        self.shifts.append(v)
        return v


def smooth(rng, n, m):
    return np.convolve(rng.standard_normal(n + m - 1), np.ones(m) / m, mode="valid")


def pairs():
    r = np.random.default_rng(20261230)
    P = {}
    T, d = 600, 6                                             # mirrored follower in one dimension
    X = smooth(r, T + d, 11)
    P["mirror_1d"] = (X[d:], -1.7 * X[:T] + 4 + 0.05 * r.standard_normal(T))
    T, d = 500, 5                                             # position in two dimensions
    X = np.cumsum(np.stack([smooth(r, T + d, 9), smooth(r, T + d, 9)], axis=1), axis=0)
    P["position_2d"] = (X[d:], X[:T] + 0.05 * r.standard_normal((T, 2)))
    T, d = 700, 7                                             # shape in two dimensions, one mirrored
    X = np.stack([smooth(r, T + d, 13), smooth(r, T + d, 13)], axis=1)
    P["shape_2d"] = (X[d:], X[:T] * np.array([2.0, -1.5]) + np.array([3.0, -2.0]) + 0.03 * r.standard_normal((T, 2)))
    T = 500                                                   # two independent series
    P["unrelated_1d"] = (smooth(r, T, 11), smooth(r, T, 11))
    X = smooth(r, T, 11)                                      # zero delay
    P["zero_delay_1d"] = (X, X + 0.05 * r.standard_normal(T))
    T, d = 1200, 9                                            # a longer pair for the rough resolution
    X = smooth(r, T + d, 21)
    P["long_1d"] = (X[d:], X[:T] + 0.02 * r.standard_normal(T))
    return P


P = pairs()
B = psfollow.load_baboons()
S, ids = B["positions"], B["ids"]
P["baboons_1_6"] = (S[ids.index(1)], S[ids.index(6)])

two = psfollow.default_params(15, 600)
two["shape"]["h"], two["shape"]["lam"] = 24, 2.0

CASES = [  # name, pair, delta, arguments
    ("mirror_1d", "mirror_1d", 15, dict(distance_test=True)),
    ("mirror_1d_no_distance_test", "mirror_1d", 15, dict()),
    ("mirror_1d_h_lam", "mirror_1d", 15, dict(distance_test=True, h=24, lam=3.0)),
    ("mirror_1d_params", "mirror_1d", 15, dict(distance_test=True, params=two)),
    ("mirror_1d_win", "mirror_1d", 15, dict(distance_test=True, win=90, shift=30, sigma=0.7)),
    ("position_2d", "position_2d", 12, dict(distance_test=True)),
    ("shape_2d", "shape_2d", 14, dict(distance_test=True)),
    ("unrelated_1d", "unrelated_1d", 12, dict(distance_test=True)),
    ("zero_delay_1d", "zero_delay_1d", 12, dict(distance_test=True)),
    ("long_1d_resolution_3", "long_1d", 18, dict(distance_test=True, resolution=3)),
    ("long_1d_resolution_2_h", "long_1d", 18, dict(distance_test=True, resolution=2, h=24, lam=2.0, win=120, shift=20)),
    ("baboons_1_6", "baboons_1_6", 45, dict(distance_test=True)),
    ("position_2d_gate_on", "position_2d", 12, dict(gate={"position": {"on": True}, "shape": {"on": True}})),
    ("position_2d_gate_shape_off", "position_2d", 12, dict(gate={"position": {"on": True}, "shape": {"on": False}})),
    ("shape_2d_gate_position_off", "shape_2d", 14, dict(gate={"position": {"on": False}, "shape": {"on": True}})),
    # the level alpha of the test and the number K of shifted copies (since version 0.2.3)
    ("mirror_1d_alpha_001", "mirror_1d", 15, dict(distance_test=True, alpha=0.01)),
    ("mirror_1d_alpha_003", "mirror_1d", 15, dict(distance_test=True, alpha=0.03)),
    ("unrelated_1d_alpha_025", "unrelated_1d", 12, dict(distance_test=True, alpha=0.25)),
    ("position_2d_K_99", "position_2d", 12, dict(distance_test=True, K=99)),
    ("long_1d_resolution_3_alpha_01", "long_1d", 18, dict(distance_test=True, resolution=3, alpha=0.1)),
]

blob, manifest = bytearray(), []


def put(case, name, value):
    if isinstance(value, str):
        manifest.append(f"{case}\t{name}\tstr\t{value}\t0\t0")
        return
    a = np.ascontiguousarray(np.asarray(value, dtype="<f8"))
    shape = "x".join(str(n) for n in a.shape) if a.ndim else "1"
    manifest.append(f"{case}\t{name}\tf8\t{shape}\t{len(blob)}\t{a.size}")
    blob.extend(a.tobytes())


for name, (U, W) in P.items():
    if name != "baboons_1_6":                                 # the baboon pair comes from the dataset of the package
        put("pair:" + name, "U", U)
        put("pair:" + name, "W", W)

for case, pair, delta, args in CASES:
    U, W = P[pair]
    rec = Recorder(7)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        res = psfollow.analyze(U, W, delta, rec, **args)
    put(case, "pair", pair)
    put(case, "delta", delta)
    for k, v in args.items():
        if k == "gate":
            put(case, "arg.gate.position", float(v["position"]["on"]))
            put(case, "arg.gate.shape", float(v["shape"]["on"]))
        elif k == "params":
            for r in psfollow.RELATIONS:
                put(case, f"arg.params.{r}.h", v[r]["h"])
                put(case, f"arg.params.{r}.lam", v[r]["lam"])
        else:
            put(case, "arg." + k, float(v))
    put(case, "shifts", rec.shifts)
    for k in ("outcome", "relation", "detail"):
        put(case, "out." + k, res[k])
    put(case, "out.delay", res["delay"])
    put(case, "out.resolution", res["resolution"])
    put(case, "out.alpha", res.get("alpha", 0.05))
    put(case, "out.signs", res["signs"])
    for k in ("relation", "direction", "equivalent", "shape_direction", "shape_equivalent"):
        put(case, "out.windows." + k, res["windows"][k])
    for r in psfollow.RELATIONS:
        put(case, f"out.{r}.outcome", res[r]["outcome"])
        for k in ("p_value", "s", "z", "delay", "score", "removed"):
            put(case, f"out.{r}.{k}", res[r][k])
        put(case, f"out.params.{r}.h", res["params"][r]["h"])
        put(case, f"out.params.{r}.lam", res["params"][r]["lam"])
    put(case, "out.shape.scale", res["shape"]["scale"])
    put(case, "out.shape.level", res["shape"]["level"])
    print(f"{case:32s} {res['outcome']:12s} {res['relation']:9s} {res['detail']:34s} shifts {len(rec.shifts):2d}  "
          f"p {res['position']['p_value']:.2f} {res['shape']['p_value']:.2f}  median delay {np.nanmedian(res['delay']) if np.isfinite(res['delay']).any() else float('nan')}")

# the gate of the baboon example: 6 pairs of baboons
gate_pairs = [(0, 5), (2, 9), (11, 3), (7, 14), (1, 12), (15, 4)]
rec = Recorder(11)
gate = psfollow.population_gate([(S[i], S[j]) for i, j in gate_pairs], 45, rng=rec)
put("gate_baboons", "pairs", np.array(gate_pairs) + 1)
put("gate_baboons", "shifts", rec.shifts)
for r in psfollow.RELATIONS:
    put("gate_baboons", f"out.{r}.pass_rate", gate[r]["pass_rate"])
    put("gate_baboons", f"out.{r}.on", float(gate[r]["on"]))
print("gate", gate, "shifts", len(rec.shifts))

# coarsen
X = P["shape_2d"][0]
put("coarsen", "out.k3", psfollow.coarsen(X, 3))
put("coarsen", "out.k4_1d", psfollow.coarsen(X[:, 0], 4))

open(os.path.join(out_dir, "values.bin"), "wb").write(bytes(blob))
open(os.path.join(out_dir, "manifest.tsv"), "w").write("\n".join(manifest) + "\n")
open(os.path.join(out_dir, "version.txt"), "w").write(f"psfollow {psfollow.__version__}, numpy {np.__version__}\n")
print("psfollow", psfollow.__version__, "from", os.path.dirname(psfollow.__file__), "| bytes", len(blob), "| entries", len(manifest))
