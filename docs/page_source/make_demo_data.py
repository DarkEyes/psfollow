"""Data of the demo "Try it" on the project page: one simulated pair per setting, analyzed with the released package psfollow.

Run:    python3 docs/page_source/make_demo_data.py      (from any folder; it writes demo_data.json next to this file and prints one line per setting)
Then:   python3 docs/page_source/build_page.py          (it writes docs/index.html with these data inside)
Needs:  pip install psfollow==0.2.1 numpy

The page shows these outputs as they are. Nothing on the page computes a report.
The seed is the first of the seeds 1 to 40 for which the report is the same on every time step in all 16 settings (demo_seed_scan.py).
"""
import json, os
import numpy as np
import psfollow
from psfollow import core

T, DELTA, LAG, PAD = 1200, 20, 10, 40          # length, maximum lag, true lag, spare time steps for the shift
W0, W1 = 500, 660                              # time steps drawn on the page
NOISE = {"low": 0.05, "high": 0.4}             # standard deviation of the noise on the later series, before the scale
KINDS = {"copy": (1.0, 0.0, LAG), "units": (2.5, 8.0, LAG), "mirror": (-1.5, 5.0, LAG), "same": (1.0, 0.0, 0), "none": None}   # scale a, level c, lag d
SEED = 5                                       # see the top of this file; compute(seed) sets another seed


def smooth_noise(rng, n, k=15):
    """White noise, averaged twice over k time steps, with zero mean and unit standard deviation. The second pass gives a smooth line."""
    box = np.ones(k) / k
    x = np.convolve(np.convolve(rng.standard_normal(n + 2 * k), box, mode="valid"), box, mode="valid")[:n]
    return (x - x.mean()) / x.std()


def make_pair(kind, noise, later):
    """The blue series U and the orange series W.

    A base series L leads, and its copy B(t) = L(t - d) + noise is later. The orange series always carries the scale a and the level c.
    later = 'orange':  U = L,  W = a B + c.        later = 'blue':  U = B,  W = a L + c.
    For the kind 'none', the two series are independent.
    """
    rng = np.random.default_rng(SEED)
    Lf = smooth_noise(rng, T + 2 * PAD)
    L = Lf[PAD:PAD + T]
    if KINDS[kind] is None:
        return L, smooth_noise(rng, T) + NOISE[noise] * rng.standard_normal(T)
    a, c, d = KINDS[kind]
    B = Lf[PAD - d:PAD - d + T] + NOISE[noise] * rng.standard_normal(T)
    return (L, a * B + c) if later == "orange" else (B, a * L + c)


def shift_screen(U, W, res):
    """The scores behind the two p-values, with the steps of psfollow.analyze and the same random shifts.

    For each shifted copy, the package compares the mean score of the copy with the mean score of the pair on the same time steps
    (the time steps next to the wrap-around point are left out). The value stored for a copy is the score of the pair plus this difference,
    so a copy counts against the pair exactly if its value is at least the score of the pair.
    """
    rng = np.random.default_rng(SEED)
    T_ = len(U)
    p, signs = res["params"], res["signs"]
    obs = core.fit(np.ascontiguousarray(U), np.ascontiguousarray(W), DELTA, p, signs)
    lo = max(T_ // 4, DELTA + max(p[r]["h"] for r in core.RELATIONS))
    shifts, null = [], {r: [] for r in core.RELATIONS}
    for _ in range(19):
        s = int(rng.integers(lo, T_ - lo))
        sur = core.fit(np.ascontiguousarray(U), np.ascontiguousarray(np.roll(W, s, axis=0)), DELTA, p, signs)
        shifts.append(s)
        for r in core.RELATIONS:
            keep = np.abs(obs[r]["k"] - s) > obs[r]["h"]
            null[r].append(float(obs[r]["score"] + sur[r]["along"][keep].mean() - obs[r]["along"][keep].mean()))
    out = {"shifts": shifts}
    for r in core.RELATIONS:
        count = int(sum(v >= obs[r]["score"] for v in null[r]))
        pv = (1 + count) / 20
        assert abs(pv - res[r]["p_value"]) < 1e-12, (r, pv, res[r]["p_value"])          # the same p-value as the package
        ob = round(float(obs[r]["score"]), 4)
        # four decimals for the page; a copy next to the pair keeps its side after the rounding
        nl = [max(round(v, 4), ob) if v >= obs[r]["score"] else min(round(v, 4), round(ob - 1e-4, 4)) for v in null[r]]
        out[r] = {"obs": ob, "null": nl, "count": count}
        assert int(sum(v >= out[r]["obs"] for v in out[r]["null"])) == count                 # rounding does not change the count
    return out


def analyze(U, W):
    res = psfollow.analyze(U, W, delta=DELTA, rng=np.random.default_rng(SEED), distance_test=True)
    w = res["windows"]
    valid = np.isfinite(res["position"]["delay"])
    direction, relation, equivalent = w["direction"], w["relation"], w["equivalent"]
    zero = equivalent & (direction == 0)
    share = {"wfu": float(np.mean(direction[valid] > 0)), "ufw": float(np.mean(direction[valid] < 0)), "zero": float(np.mean(zero[valid]))}
    # one decision for the pair, by the rule of the paper: a direction on at least half of the time steps of the lag path
    call = "wfu" if share["wfu"] >= 0.5 else "ufw" if share["ufw"] >= 0.5 else "zero" if share["zero"] >= 0.5 else "none"
    mirrored = res["detail"] == "mirrored"
    rep = (direction != 0) & valid
    rel = "none"
    if call in ("wfu", "ufw"):
        rel = "position" if np.mean(relation[rep] == 1) >= 0.5 else "shape"
    elif call == "zero":
        rel = "position" if np.mean(relation[zero & valid] == 1) >= 0.5 else "shape"
    code = np.where(zero, 4, np.where(direction == 0, 0, np.where(relation == 1, 1, 3 if mirrored else 2)))   # 0 none, 1 position, 2 shape, 3 mirrored shape, 4 zero lag
    seg, cw = [], code[W0:W1]
    for v in cw:
        if seg and seg[-1][0] == int(v):
            seg[-1][1] += 1
        else:
            seg.append([int(v), 1])
    lag = float(np.nanmedian(res["delay"])) if np.isfinite(res["delay"]).any() else None
    a, c = (1.0, 0.0) if rel == "position" else (float(np.ravel(res["shape"]["scale"])[0]), float(np.ravel(res["shape"]["level"])[0]))
    return dict(call=call, share=round(share.get(call, 1 - share["wfu"] - share["ufw"] - share["zero"]), 3), rel=rel, mir=bool(mirrored and rel == "shape"),
                lag=None if lag is None else int(round(lag)), a=round(a, 2), c=round(c, 2), pp=round(float(res["position"]["p_value"]), 2), ps=round(float(res["shape"]["p_value"]), 2),
                seg=seg, outcome=res["outcome"], test=shift_screen(U, W, res))


def compute(seed=None, verbose=True):
    """All 16 settings for one seed."""
    global SEED
    if seed is not None:
        SEED = int(seed)
    out = {"version": psfollow.__version__, "seed": SEED, "T": T, "delta": DELTA, "t0": W0, "t1": W1, "sets": {}}
    for kind in KINDS:
        for noise in NOISE:
            for later in (("orange", "blue") if KINDS[kind] is not None and KINDS[kind][2] != 0 else ("orange",)):
                U, W = make_pair(kind, noise, later)
                r = analyze(U, W)
                r["u"] = [round(float(v), 2) for v in U[W0:W1]]
                r["w"] = [round(float(v), 2) for v in W[W0:W1]]
                r["wf"] = [round(float(v), 2) for v in W]                # the whole orange series, for the shifted copies
                out["sets"]["%s|%s|%s" % (kind, later, noise)] = r
                if verbose:
                    print("%-7s later=%-6s noise=%-4s | %-4s share %.3f | %-8s mirrored=%-5s | lag %5s | a %5.2f c %5.2f | p_pos %.2f p_shape %.2f | ribbon %s"
                          % (kind, later, noise, r["call"], r["share"], r["rel"], r["mir"], r["lag"], r["a"], r["c"], r["pp"], r["ps"], r["seg"])
                          + " | copies at or above the pair: position %d, shape %d" % (r["test"]["position"]["count"], r["test"]["shape"]["count"]))
    return out


if __name__ == "__main__":
    out = compute()
    for r in out["sets"].values():
        r.pop("outcome", None)                      # the summary key of the package; the page uses the rule of the paper (call)
    here = os.path.dirname(os.path.abspath(__file__))
    json.dump(out, open(os.path.join(here, "demo_data.json"), "w"), separators=(",", ":"))
    print("settings:", len(out["sets"]), "| bytes:", os.path.getsize(os.path.join(here, "demo_data.json")), "| psfollow", psfollow.__version__, "| seed", SEED)
