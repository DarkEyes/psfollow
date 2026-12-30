psfollow: Position and Shape Following (PS-Follow) for Time Series
===========================================================
[![PyPI](https://img.shields.io/pypi/v/psfollow.svg)](https://pypi.org/project/psfollow/)
[![Python](https://img.shields.io/badge/python-%3E%3D3.9-6666ff.svg)](https://www.python.org/)
[![License](https://img.shields.io/badge/License-MIT-yellow.svg)](https://spdx.org/licenses/MIT.html)

A framework to infer who follows whom in a pair of time series, with what time delay, and in which sense.

Given two time series U and W, we say that W follows U if W repeats what U did some time steps earlier. PS-Follow separates two senses of following.

- **Following in position.** W takes the same values as U after a delay: W(t) = U(t - d). For example, a baboon walks along the path of another baboon and reaches each place some seconds later.
- **Following in shape.** W repeats the pattern of U after a delay, with another scale or another level: W(t) = a U(t - d) + c. For example, the water level at a downstream gauge rises and falls after the upstream gauge, with larger values. If a is negative, then W is a mirrored follower. For example, more gas in a furnace gives less carbon dioxide some time later.

Position implies shape. Shape never implies position. On data with noise, PS-Follow reports the two relations per time window with the following threshold sigma = 0.5 of mFLICA (Amornbunchornvej and Berger-Wolf, 2018).

The user sets one value, the maximum delay `delta` in time steps. The delay can change over time. The time series can have several dimensions, such as positions in the plane.

Installation
------------

After the first release on PyPI, you can install the package with pip.

```
pip install psfollow
```

For the newest version on GitHub, please call the following commands.

```
git clone https://github.com/DarkEyes/psfollow
cd psfollow
pip install .
```

The package needs numpy only. A part of the package is written in C and is built at install time, so pip needs a C compiler. Linux and macOS are supported. Windows is not supported yet.

**If you prefer R, then we have an R package here.** It is in the folder [`r-package`](https://github.com/DarkEyes/psfollow/tree/main/r-package) of this repository. You can install it from GitHub in R with the following commands.

```r
install.packages("remotes")
remotes::install_github("DarkEyes/psfollow", subdir = "r-package")
```

The R package has the same functions as the Python package, and both packages use the same C code. For the same pair and the same shifts of the test, both packages give the same output. The file [r-package/README.md](https://github.com/DarkEyes/psfollow/blob/main/r-package/README.md) has the examples in R, and `?analyze` in R explains every argument. The examples below are in Python.

Example: who follows whom in a pair of baboons
----------------------------------------------------------------------------------
The package comes with a small dataset: one event of group movement of 16 wild baboons, with one position per second for 600 seconds (Strandburg-Peshkin et al., 2015). In steps 200 to 300 of this event, the group follows the baboon ID 1 (Amornbunchornvej et al., 2018).

In the first step, we load the data and take two baboons, ID 1 and ID 6.

```python
import numpy as np
import psfollow

data = psfollow.load_baboons()
S, ids = data["positions"], data["ids"]     # S has the shape (16, 600, 2): 16 baboons, 600 seconds, 2 dimensions
U = S[ids.index(1)]                         # the baboon ID 1
W = S[ids.index(6)]                         # the baboon ID 6
```

We can plot the first dimension of both positions in steps 200 to 300.

```python
import matplotlib.pyplot as plt

t = np.arange(200, 301)
plt.plot(t, U[199:300, 0], label="ID 1")
plt.plot(t, W[199:300, 0], label="ID 6")
plt.legend()
plt.show()
```

ID 6 reaches each position 24 to 40 seconds after ID 1.

<img src="https://raw.githubusercontent.com/DarkEyes/psfollow/main/docs/figures/baboons_id1_id6.png" width="650">

We use the following function to infer who follows whom. The value `delta = 45` says that we look for delays of at most 45 time steps, which are seconds here.

```python
rng = np.random.default_rng(1)
res = psfollow.analyze(U, W, delta=45, rng=rng, distance_test=True)
```

The result of PS-Follow for the whole event is below.

```python
res["outcome"]
'W_follows_U'

res["relation"]
'position'
```

If `res["outcome"]` is `'W_follows_U'`, then W (ID 6) follows U (ID 1). The value `res["relation"]` says in which sense. Here, ID 6 follows ID 1 in position.

PS-Follow also reports the result for every time step. Below, we read steps 200 to 300.

```python
steps = slice(199, 300)
w = res["windows"]

float(np.mean(w["direction"][steps] > 0))      # the share of time steps where W follows U
1.0

float(np.nanmedian(res["delay"][steps]))       # the delay in time steps
31.0
```

ID 6 follows ID 1 on every time step of the interval, with a delay of 31 seconds. This agrees with the plot. The script `examples/baboons.py` runs this example and draws the figure.

Example: a mirrored follower
----------------------------------------------------------------------------------
In this example, W does the opposite of U after 10 time steps, with another scale and another level.

```python
import numpy as np
import psfollow

rng = np.random.default_rng(1)
T, d = 2000, 10
X = np.convolve(rng.standard_normal(T + d + 14), np.ones(15) / 15, mode="valid")   # a smooth random series
U = X[d:]                                              # the leader
W = -2 * X[:T] + 5 + 0.05 * rng.standard_normal(T)     # W(t) = -2 U(t - 10) + 5 + noise
```

We can plot both series in steps 280 to 380.

```python
import matplotlib.pyplot as plt

t = np.arange(280, 380)
fig, ax = plt.subplots(2, 1, sharex=True)
ax[0].plot(t, U[280:380])
ax[0].set_ylabel("U")
ax[1].plot(t, W[280:380])
ax[1].set_ylabel("W")
plt.show()
```

A valley of U becomes a peak of W 10 time steps later. The values of W are also larger, around 5.

<img src="https://raw.githubusercontent.com/DarkEyes/psfollow/main/docs/figures/mirrored_follower.png" width="650">

We run PS-Follow with a maximum delay of 20 time steps.

```python
res = psfollow.analyze(U, W, delta=20, rng=rng, distance_test=True)
```

The result is below.

```python
res["outcome"]
'W_follows_U'

res["relation"]
'shape'

res["detail"]
'mirrored'

float(np.nanmedian(res["delay"]))
10.0

res["shape"]["scale"], res["shape"]["level"]
(array([-1.99719254]), array([4.9995301]))
```

The values of W are far from the values of U, so W does not follow U in position. W follows U in shape. PS-Follow finds the mirror, the delay of 10 time steps, the scale near -2, and the level near 5. The script `examples/mirrored.py` runs this example and draws the figure.

The p-value of a pair
----------------------------------------------------------------------------------
Each search returns a p-value, as a correlation test does. The p-value answers one question: does the pair match better than a pair with a broken time alignment? We continue the mirrored example.

```python
res["shape"]["p_value"], res["position"]["p_value"]
(0.05, 0.75)
```

The shape search passes at the level 0.05, and the position search does not. Hence, the report comes from the shape search.

**Null and alternative hypothesis.** Each search has its own test.

- **Null hypothesis.** The time alignment between U and W adds nothing to the match. The pair matches no better than a pair where W is shifted in time.
- **Alternative hypothesis.** The pair matches better than a pair where W is shifted in time. W then matches U at some delay within `delta`, in values for the position search and in pattern for the shape search.

The test is one-sided, and a search rejects the null hypothesis if its p-value is at most the level `alpha`, which is 0.05 by default. The alternative hypothesis does not say who follows whom. A pair that matches at zero delay also has a small p-value. The direction comes from `res["outcome"]`.

**How the p-value is computed.** PS-Follow shifts W in time by a random number of time steps, with wrap-around. A shifted copy of W keeps the values of W, but its time alignment with U is broken. PS-Follow runs the same search on K shifted copies. The scores of these copies are the null distribution. The p-value is

    p = (1 + the number of shifted copies that match at least as well as the pair) / (K + 1)

The default is K = 19. Hence, the smallest p-value is 0.05, and a search passes only if the pair matches better than all 19 copies. For a finer p-value, set a larger `K`.

```python
res = psfollow.analyze(U, W, delta=20, rng=np.random.default_rng(2), distance_test=True, K=999)

res["shape"]["p_value"], res["position"]["p_value"]
(0.001, 0.746)
```

**The level of the test.** A search is used if its p-value is at most the level `alpha`. The default is `alpha=0.05`. If you give `alpha`, then the number of shifted copies follows from it: `K` is the smallest number with 1 / (K + 1) at most `alpha`. For example, `alpha=0.01` runs 99 shifted copies. Hence, at every level, a search passes only if the pair matches better than all K copies.

```python
res = psfollow.analyze(U, W, delta=20, rng=np.random.default_rng(2), distance_test=True, alpha=0.01)

res["outcome"], res["relation"], res["shape"]["p_value"], res["position"]["p_value"]
('W_follows_U', 'shape', 0.01, 0.77)
```

The shape search also passes at the level 0.01. Give `alpha` or `K`, but not both. `K` alone, as in `K=999` above, gives a finer p-value at the level 0.05.

For two unrelated series, both p-values are large, and the outcome is `'none'`.

```python
V = np.convolve(np.random.default_rng(3).standard_normal(T + 14), np.ones(15) / 15, mode="valid")   # an independent series
res = psfollow.analyze(U, V, delta=20, rng=np.random.default_rng(4), distance_test=True, K=999)

res["outcome"], res["shape"]["p_value"], res["position"]["p_value"]
('none', 0.789, 0.562)
```

The figure below shows the four null distributions in gray. The line is the score of the pair. The p-value is the share of the scores at or above the line.

<img src="https://raw.githubusercontent.com/DarkEyes/psfollow/main/docs/figures/pvalue_null.png" width="560">

Notes on the p-value:

- **Level.** A search is used if its p-value is at most `alpha`. The default is 0.05. `res["alpha"]` holds the level of the run.
- **Cost.** The test runs each search K more times. With K = 999, the mirrored example takes a few seconds. With `alpha`, the run time grows in proportion to 1 / `alpha`.
- **With a gate.** `analyze` runs no test for the pair. The p-value is then 0.0 for a search that the gate switched on and 1.0 for a search that the gate switched off.
- **What the p-value is not.** It is the p-value of one search against shifted copies. It is not an error rate of the final report, which combines the two searches.
- **How exact it is.** In our tests on unrelated pairs at the level 0.05, the position search passed on about 2% to 3% of the pairs, and the shape search passed on about 8% to 10%. Hence, read the p-value of the shape search with some caution. We did not check other levels.

Many pairs of one dataset
----------------------------------------------------------------------------------
In the examples above, `distance_test=True` runs a statistical test on the pair itself. The test asks whether the pair matches better than a pair with a broken time alignment. It runs each search 19 more times.

If many pairs come from one dataset, then we run the test on a sample of pairs only and decide once for the whole dataset. We call this decision the gate. Below, the gate uses 20 random pairs of baboons. Then, we ask which baboons follow ID 1. The code continues the baboon example, with the same `S` and `ids`.

```python
rng = np.random.default_rng(2)
delta, T = 45, S.shape[1]

sample = [rng.choice(len(S), 2, replace=False) for _ in range(20)]      # 20 random pairs, with no label
gate = psfollow.population_gate([(S[i], S[j]) for i, j in sample], delta, psfollow.default_params(delta, T), rng)
gate
{'position': {'pass_rate': 1.0, 'on': True}, 'shape': {'pass_rate': 1.0, 'on': True}}

leader = ids.index(1)
followers = 0
for j in range(len(S)):
    if j != leader:
        res = psfollow.analyze(S[leader], S[j], delta, None, gate=gate)
        followers += int(np.mean(res["windows"]["direction"][199:300] > 0) >= 0.5)
followers
15
```

All 15 other baboons follow ID 1 in steps 200 to 300. With a gate, `analyze` runs no test for the pair, so it is faster.

Long series at a rough resolution
----------------------------------------------------------------------------------
For a long series, the argument `resolution` makes PS-Follow faster. With `resolution=k`, PS-Follow averages every k time steps into one, runs with the maximum delay `delta // k`, and gives the result back on the original time steps. The delays stay in original time steps.

```python
rng = np.random.default_rng(11)
T, d = 100000, 40
X = np.convolve(rng.standard_normal(T + d + 49), np.ones(50) / 50, mode="valid")   # a smooth random series
U = X[d:]                                      # the leader
W = X[:T] + 0.02 * rng.standard_normal(T)      # W(t) = U(t - 40) + noise

res = psfollow.analyze(U, W, delta=100, rng=np.random.default_rng(3), distance_test=True, resolution=10)

res["outcome"], res["relation"], float(np.nanmedian(res["delay"]))
('W_follows_U', 'position', 40.0)

res["delay"].shape, res["resolution"]
((100000,), 10)
```

In our run, this call took 0.3 seconds. The same call with `resolution=1` took 44 seconds, with the same outcome and the same delay.

Notes on the resolution:

- **How to choose it.** A delay below about k / 2 time steps looks like zero. Hence, choose `resolution` below twice the shortest delay that matters.
- **Limits.** `resolution` is a whole number from 1 to `delta`. The reported delays are multiples of `resolution`.
- **With a gate.** Give the same `resolution` to `population_gate` and to `analyze`, and leave `params` out: `psfollow.population_gate(pairs, delta, rng=rng, resolution=3)`. With `resolution=3`, the baboon example above again finds 15 followers.
- **The averaged series.** `psfollow.coarsen(X, k)` returns the series that PS-Follow uses at the resolution k.

How to read the output
----------------------------------------------------------------------------------
`psfollow.analyze(U, W, delta, rng)` takes two arrays of the same length T. The shape is `(T,)` for one dimension or `(T, D)` for D dimensions. It returns a dictionary.

| Key | Meaning |
|---|---|
| `res["outcome"]` | Summary of the pair: `'W_follows_U'`, `'U_follows_W'`, `'equivalent'` (the pair matches at zero delay), `'changes'` (the leader changes over time), or `'none'` |
| `res["relation"]` | Summary of the pair: `'position'`, `'shape'`, or `'none'` |
| `res["detail"]` | For a shape relation: `'mirrored'` if the follower is mirrored in at least one dimension. For a position relation: whether the shape search agrees |
| `res["delay"]` | The delay per time step. A positive delay means that W follows U. The first and the last time steps have no delay and hold `nan` |
| `res["windows"]["direction"]` | Per time step: `1` if W follows U, `-1` if U follows W, and `0` if none |
| `res["windows"]["relation"]` | Per time step: `1` for position, `2` for shape, and `0` for none |
| `res["windows"]["equivalent"]` | Per time step: `True` if the pair matches at zero delay |
| `res["position"]`, `res["shape"]` | The details of the two searches: `"delay"` per time step and `"p_value"` of the test (see "The p-value of a pair") |
| `res["shape"]["scale"]`, `res["shape"]["level"]` | The fitted a and c of W(t) = a U(t - d) + c, per dimension |
| `res["signs"]` | One sign per dimension. A negative sign is a mirrored dimension |
| `res["resolution"]` | The resolution of the run. `1` is the exact resolution |
| `res["alpha"]` | The level of the test |

How to choose delta
----------------------------------------------------------------------------------
`delta` is the largest delay that you consider possible, in time steps. It has no default, since the right value depends on the data, and not on the length of the series.

- **The rule.** `delta` = the longest plausible delay, divided by the time between two readings.
- **Example.** Two gauges lie on one river. Each gauge gives one reading every 15 minutes. A flood wave needs about 6 to 18 hours from the upper gauge to the lower gauge. Hence, the longest plausible delay is 24 hours. 24 hours has 1,440 minutes, or 96 time steps in this setting (one time step is 15 minutes). Hence, `delta = 96`.
- **Keep it small against the length.** The series should be much longer than `delta`. In the paper, `delta` is between 0.5% and 5% of the number of time steps.
- **Above 10% of the length.** The report uses windows of 10 times `delta`. If this window is longer than the series, then one window covers the whole series, and the report cannot change over time. PS-Follow warns.
- **Above about one sixth of the length.** No window can vote. PS-Follow stops with an error, and the error names the largest `delta` for your series.
- **If most delays sit at `delta` or at `-delta`.** Then the true delay may be larger, and `delta` may be too small. The direction is still reported, but the size of the delay is not informative. For example, with `delta=9`, the baboon pair above has the same direction, with a delay of 9. Run again with a larger `delta`, and check that the direction stays the same. These lines give the share of such time steps: `d = res["delay"]` and `np.mean(np.abs(d[np.isfinite(d)]) == delta)`.
- **Cost.** The run time grows in proportion to `delta`.
- **A short interval.** We run the whole series and read the interval from the output, as in the baboon example.

Settings and their defaults
----------------------------------------------------------------------------------
Only `delta` has no default. The results of the paper use the defaults of all other settings.

| Argument | Default | What it does |
|---|---|---|
| `delta` | none | The maximum delay in time steps (see "How to choose delta") |
| `h` | `delta` | The block length in time steps, from 4 to a quarter of the length. A longer block gives steadier scores, and it leaves fewer time steps with a delay |
| `lam` | `1` | The penalty for each change of the delay by one time step. A larger value gives a delay that changes less over time |
| `K` | `19` | The number of shifted copies of W in the test, at least 19. The smallest p-value is 1 / (K + 1) |
| `alpha` | `0.05` | The level of the test. A search is used if its p-value is at most `alpha`. If you give `alpha`, then `K` follows from it (see "The p-value of a pair") |
| `sigma` | `0.5` | The threshold of the vote of a window |
| `win`, `shift` | `10 * delta`, `delta` | The length of a window, and the step from one window to the next |
| `resolution` | `1` | The resolution level (see "Long series at a rough resolution") |

```python
res = psfollow.analyze(U, W, delta=20, rng=rng, distance_test=True, h=40, lam=3)
```

- **The same values for a dataset.** `population_gate` takes `h` and `lam` too. Give the same values to `population_gate` and to `analyze`.
- **Different values in the two searches.** Give `params` in place of `h` and `lam`. `psfollow.default_params(delta, T)` returns the form.
- **Wrong inputs.** PS-Follow stops with an error in plain words if a setting is not valid, if the two series differ in length or in the number of dimensions, or if a series has a missing value.

Other notes
----------------------------------------------------------------------------------
- **Rough resolution.** For long series, use the argument `resolution` (see "Long series at a rough resolution").
- **Units.** Following in position compares raw values. Hence, the two series and their dimensions need the same units.
- **Missing values.** Fill them before the call. PS-Follow stops with an error if a series has a missing value.
- **Random numbers.** The test shifts W in time at random, so `analyze` takes a random number generator `rng`.
- **Meaning.** PS-Follow reports a time-lagged match of two series. It does not prove causation.

Results of the paper
----------------------------------------------------------------------------------
This repository also holds everything behind the results of PS-Follow: the baselines, the experiments, the data, and the result files. The file [REPRODUCE.md](https://github.com/DarkEyes/psfollow/blob/main/REPRODUCE.md) describes the folders and gives the command for every result.

Citation
----------------------------------------------------------------------------------
If you use PS-Follow, then please cite the paper.

Chainarong Amornbunchornvej (2026). PS-Follow: Inferring Who Follows Whom in Time Series from Position and Shape. alphaXiv. doi:10.83249/bxen-ba81. https://www.alphaxiv.org/abs/2612.ps-follow-time-series-position-shape

```bibtex
@misc{2612.ps-follow-time-series-position-shape,
      title={PS-Follow: Inferring Who Follows Whom in Time Series from Position and Shape},
      author={Chainarong Amornbunchornvej},
      year={2026},
      publisher={alphaXiv},
      doi={10.83249/bxen-ba81},
      url={https://www.alphaxiv.org/abs/2612.ps-follow-time-series-position-shape},
}
```

Related work by the author:

- Chainarong Amornbunchornvej and Tanya Berger-Wolf (2018). Framework for Inferring Leadership Dynamics of Complex Movement from Time Series. SIAM International Conference on Data Mining (SDM).
- Chainarong Amornbunchornvej, Ivan Brugere, Ariana Strandburg-Peshkin, Damien Farine, Margaret Crofoot, and Tanya Berger-Wolf (2018). Coordination Event Detection and Initiator Identification in Time Series Data. ACM Transactions on Knowledge Discovery from Data (TKDD), 12(3). https://doi.org/10.1145/3201406

If you use the baboon data, then cite Strandburg-Peshkin, A., Farine, D. R., Couzin, I. D., and Crofoot, M. C. (2015). Shared decision-making drives collective movement in wild baboons. Science 348(6241), 1358-1361. The sources of all other data are in `data/README.md`.

License
----------------------------------------------------------------------------------
MIT for the code. See `LICENSE`.

Contact
----------------------------------------------------------------------------------
- Developer: C. Amornbunchornvej<div itemscope itemtype="https://schema.org/Person"><a itemprop="sameAs" content="https://orcid.org/0000-0003-3131-0370" href="https://orcid.org/0000-0003-3131-0370" target="orcid.widget" rel="noopener noreferrer" style="vertical-align:top;"><img src="https://orcid.org/sites/default/files/images/orcid_16x16.png" style="width:1em;margin-right:.5em;" alt="ORCID iD icon">https://orcid.org/0000-0003-3131-0370</a></div>
- <a href="https://www.nectec.or.th">Strategic Analytics Networks with Machine Learning and AI (SAI)</a>, <a href="https://www.nectec.or.th/en/">NECTEC</a>, Thailand
- Homepage: <a href="https://sites.google.com/view/amornbunchornvej/home">Link</a>
