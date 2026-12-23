psfollow: Position and Shape Following (PS-Follow) for Time Series
===========================================================
[![Python](https://img.shields.io/badge/python-%3E%3D3.9-6666ff.svg)](https://www.python.org/)
[![License](https://img.shields.io/badge/License-MIT-orange.svg)](https://spdx.org/licenses/MIT.html)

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
| `res["position"]`, `res["shape"]` | The details of the two searches: `"delay"` per time step and `"p_value"` of the test |
| `res["shape"]["scale"]`, `res["shape"]["level"]` | The fitted a and c of W(t) = a U(t - d) + c, per dimension |
| `res["signs"]` | One sign per dimension. A negative sign is a mirrored dimension |

How to choose delta, and other notes
----------------------------------------------------------------------------------
- **The maximum delay.** `delta` is the largest delay that you consider possible, in time steps. If the reported delay sits at `delta` or at `-delta`, then the true delay may be larger. The direction is still reported. For example, with `delta=9`, the baboon pair above has the same direction, with a delay of 9.
- **Length of the series.** The series should be much longer than `delta`. The report uses windows of 10 times `delta`. For a short interval, we run the whole series and read the interval from the output, as in the baboon example.
- **Rough resolution.** For long series, you can average every k time steps into one and use `delta / k`. This is faster. A delay below about k / 2 time steps then looks like zero.
- **Units.** Following in position compares raw values. Hence, the two series and their dimensions need the same units.
- **Missing values.** Fill them before the call.
- **Random numbers.** The test shifts W in time at random, so `analyze` takes a random number generator `rng`.
- **Meaning.** PS-Follow reports a time-lagged match of two series. It does not prove causation.

The repository
----------------------------------------------------------------------------------
This repository also holds everything behind the results of PS-Follow: the baselines, the experiments, the data, and the result files.

| Folder | Content |
|---|---|
| `psfollow/` | The package. `core.py` holds `analyze`, `population_gate`, `report_windows`, and `default_params`. `ffr.c` and `ffr.py` hold the score tables, the search, the DTW (Dynamic Time Warping) following relation of mFLICA as a C port, and windowed cross correlation. `datasets.py` holds `load_baboons` |
| `examples/` | `baboons.py`, `mirrored.py`, and `quickstart.py` |
| `baselines/` | The symmetric thermal optimal path, TOPS (`tops.c`, `tops.py`). The PC algorithm with the momentary conditional independence test, PCMCI and PCMCI+ (`pcmci_base.py`). The forecasting model Moirai (`moirai_base.py`). Variable-Lag Transfer Entropy, VLTE (`vlte_pairs.R`, `vlte_src/`) |
| `experiments/` | The scripts behind every table and figure |
| `notebooks/` | The Moirai baseline on Colab |
| `data/` | All real data, with the sources to cite in `data/README.md`. The simulated pairs are generated |
| `results/` | The result files and the printed tables |
| `docs/figures/` | The figures of this page |

### Reproduce the results

Every script runs from any folder, for example `python3 experiments/run_fish.py`. No path needs editing. Every script prints its tables again with the word `summary`, for example `python3 experiments/run_fish.py summary`. All real data is in `data/`. Only the simulated pairs must be generated first. `pip install -r requirements.txt` gives the versions that produced `results/`.

| Result | Command (in `experiments/`) | Data needed | Time |
|---|---|---|---|
| Simulated pairs | `python3 generate_simulation.py` | none | 2 minutes |
| Simulation: PS-Follow, DTW relation, cross correlation, TOPS, PCMCI+ | `python3 run_simulation.py` | simulation | 5 minutes on two cores |
| Fish and baboons | `python3 run_fish.py` | fish, baboon | 30 seconds |
| Fish with another maximum delay | `python3 run_fish.py 45`, `python3 run_fish.py 60` | fish | 30 seconds each |
| Fish at a level k of rough resolution | `python3 run_fish.py 30 5` | fish | 20 seconds |
| Three real pairs | `python3 run_real_shape.py` | single pairs | 10 seconds |
| CAMELS (Catchment Attributes and Meteorology for Large-sample Studies), rain and river flow | `python3 run_camels.py single fresh`, then `gate`, then `summary` | camels | 1 minute on four cores |
| Level k in simulation, with the figure | `python3 run_simulation_levels.py`, then `python3 plot_simulation_levels.py` | simulation | 3 minutes |
| Time per pair | `python3 run_timing.py` | none | 1 minute |
| Parts switched off | `python3 run_ablation.py sim`, `real`, `camels fresh`, `fish`, then `summary` | all | 8 minutes |
| Two and three dimensions | `python3 run_simulation_dims.py` | none | 10 minutes |
| Intervals of uncertainty | `python3 bootstrap_intervals.py` | result files | 1 minute |
| Other values of h and lambda | `python3 run_fixed_values.py sim`, `real`, `camels`, `fish`, then `summary` | all | 15 minutes |
| TOPS with the mixed distance | `python3 run_tops_mixed.py sim`, `real`, `camels`, then `summary` | all | 5 minutes |
| TOPS, PCMCI, PCMCI+ on the real pairs and CAMELS | `python3 run_baselines_real.py`, `python3 run_camels_baselines.py` | single pairs, camels | 10 minutes |
| VLTE | in R: `source("experiments/run_vlte_all.R")` | simulation, single pairs, camels | hours |
| Moirai | `python3 run_moirai.py`, `python3 run_moirai_real.py`, or the notebook | simulation, single pairs, camels | minutes per 100 pairs on a GPU |
| The example dataset of the package | `python3 export_baboons.py` | baboon | seconds |

- **Fixed values.** The segment length is h = delta and the penalty is lambda = 1, for both searches and for every dataset. No calibration runs.
- **Seeds.** Every script uses fixed seeds.
- **Where the results were produced.** In Linux.

### Baselines

- **DTW following relation.** The rule of mFLICA, as a C port of the R package code.
- **Windowed cross correlation.**
- **TOPS.** The symmetric thermal optimal path (Meng, Xu, Zhou, and Sornette, 2017). Our own code. The choices that the paper leaves open are listed at the top of `baselines/tops.py`.
- **PCMCI and PCMCI+.** Runge et al. (2019) and Runge (2020), through the package tigramite.
- **VLTE.** Variable-Lag Transfer Entropy of the R package VLTimeCausality. It needs R with the packages dtw and RTransferEntropy.
- **Moirai.** Woo et al. (2024), a pretrained forecasting model, used in the Granger way (our recipe). It needs torch and uni2ts.
- **One direction per pair.** The rules that turn the output of PCMCI, VLTE, and Moirai into one direction per pair are ours. They are described at the top of each file.

### Not in the repository yet

- The script for PCMCI and PCMCI+ on the fish and the baboons.
- The script that times the mFLICA R package on a fish pair.
- The pairs with two and three dimensions are generated inside `run_simulation_dims.py`, and not by `generate_simulation.py`.
- The notebook `notebooks/PS_Follow_Moirai_Colab.ipynb` still reads a zip file from Google Drive. It does not clone this repository yet.

Citation
----------------------------------------------------------------------------------
The paper on PS-Follow is in preparation. Until then, please cite this repository.

Chainarong Amornbunchornvej (2026). psfollow: Position and Shape Following (PS-Follow) for Time Series. https://github.com/DarkEyes/psfollow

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
