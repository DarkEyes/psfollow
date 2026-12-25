"""Quick start: PS-Follow on one pair of time series.
Usage, from the top folder of the repository:  python3 examples/quickstart.py
Needs numpy and a C compiler that answers to the command cc. The C library is built on the first run.

The user sets one value, the maximum delay delta in time steps.
The example makes two pairs with a known answer. In both pairs, W follows U with a delay of 10 steps.
  pair 1   W(t) = U(t - 10) + noise          following in position
  pair 2   W(t) = -U(t - 10) + 5 + noise     following in shape, mirrored"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import numpy as np
import psfollow


def smooth_noise(n, rng, m=15):
    u = np.convolve(rng.standard_normal(n + m - 1), np.ones(m) / m, mode="valid")
    return (u - u.mean()) / u.std()


def show(name, U, W, delta, rng):
    # distance_test=True: one pair is the whole dataset, so the test of each search runs on this pair
    res = psfollow.analyze(U, W, delta, rng, distance_test=True)
    w = res["windows"]                       # one value per time step
    valid = np.isfinite(res["position"]["delay"])
    direction, relation = w["direction"][valid], w["relation"][valid]
    delay = np.where(relation == 1, res["position"]["delay"][valid], res["shape"]["delay"][valid])
    print(f"== {name}")
    print(f"   W follows U on {np.mean(direction > 0):.2f} of the time steps, U follows W on {np.mean(direction < 0):.2f}")
    print(f"   reported as position on {np.mean(relation == 1):.2f} of the time steps, as shape on {np.mean(relation == 2):.2f}, no relation on {np.mean(relation == 0):.2f}")
    print(f"   median delay where a direction is reported: {np.median(delay[direction != 0]):.0f} steps")
    print(f"   sign per dimension: {res['signs']} (a negative sign is a mirrored dimension)")
    print(f"   p-value of the test: distance search {res['position']['p_value']:.2f}, correlation search {res['shape']['p_value']:.2f}")


if __name__ == "__main__":
    rng = np.random.default_rng(1)
    T, delta, d = 2000, 20, 10
    U = smooth_noise(T + d, rng)
    lead, lag = U[d:], U[:T]                                  # lag(t) = lead(t - d)
    show("pair 1, W = U(t - 10) + noise", lead, lag + 0.2 * rng.standard_normal(T), delta, rng)
    show("pair 2, W = -U(t - 10) + 5 + noise", lead, -lag + 5 + 0.2 * rng.standard_normal(T), delta, rng)
    # Several dimensions: pass arrays of shape (T, D). Many pairs of one dataset: see psfollow.population_gate.
