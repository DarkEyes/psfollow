"""How the seed of the demo was chosen: for each seed from 1 to 40, are all 16 reports the same on every time step, with the expected kind?

Run:  python3 docs/page_source/demo_seed_scan.py        (about 3 minutes; it writes no file)
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import make_demo_data as m

want = {"copy": ("position", False), "units": ("shape", False), "mirror": ("shape", True)}
good = []
for seed in range(1, 41):
    out, why = m.compute(seed, verbose=False), []
    for key, r in out["sets"].items():
        kind, later, noise = key.split("|")
        uniform = len(r["seg"]) == 1 and r["share"] >= 0.999
        if kind in want:
            ok = uniform and r["call"] == ("wfu" if later == "orange" else "ufw") and (r["rel"], r["mir"]) == want[kind] and abs(r["lag"]) == 10
        else:
            ok = uniform and r["call"] == ("zero" if kind == "same" else "none")
        if not ok:
            why.append("%s: %s, %s, %.2f" % (key, r["call"], r["rel"], r["share"]))
    print(seed, "all 16 uniform" if not why else "not uniform | " + "; ".join(why))
    if not why:
        good.append(seed)
print("seeds with the same report on every time step in all 16 settings:", good, "| %d of 40" % len(good))
