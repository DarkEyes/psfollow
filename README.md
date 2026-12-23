# PS-Follow (Position and Shape Following)

PS-Follow states who follows whom in a pair of time series, with what delay, and in which sense. The user sets one value, the maximum delay `delta` in time steps.

- **Following in position.** W follows U in position with delay d if W(t) = U(t - d).
- **Following in shape.** W follows U in shape with delay d if W(t) = a U(t - d) + c, for some scale a and some level c. A negative a is a mirrored follower.
- **Hierarchy.** Position implies shape. Shape never implies position.
- **With noise.** The exact relations are the ideal setting. On data, PS-Follow reports the two relations with the following threshold sigma = 0.5 of mFLICA (Amornbunchornvej and Berger-Wolf, 2018), per window.
- **Outputs per time step.** The relation (position, shape, or none), the direction, an equivalent flag for zero delay, and the delay. Series with several dimensions are supported, with a mirror per dimension.

## Install

- **From PyPI, after the first release.** `pip install psfollow`. The package needs numpy only.
- **From a clone of this repository.** `pip install .` in the top folder.
- **The C code is built at install time.** Hence, pip needs a C compiler. Linux and macOS are supported. Windows is not supported yet.
- **Without an install.** The scripts in `examples/` and `experiments/` also run from a clone as they are. The C library is then built on the first run with the command `cc`.
- **For the experiments.** `pip install -r requirements.txt` gives the versions that produced `results/`. scipy reads the fish and baboon files. tigramite and pandas serve the baselines.

## Quick start

```
python3 examples/quickstart.py
```

```python
import numpy as np
import psfollow

rng = np.random.default_rng(1)
res = psfollow.analyze(U, W, delta=20, rng=rng, distance_test=True)   # U and W: arrays of shape (T,) or (T, D)
w = res["windows"]
w["direction"]    # per time step: +1 if W follows U, -1 if U follows W, 0 if none
w["relation"]     # per time step: 1 for position, 2 for shape, 0 for none
w["equivalent"]   # per time step: True if the pair matches at zero delay
res["position"]["delay"], res["shape"]["delay"]    # the delay of each search per time step
res["signs"]      # one sign per dimension; a negative sign is a mirrored dimension
```

- **One pair as the dataset.** `distance_test=True` runs the test of each search on the pair itself.
- **Many pairs of one dataset.** `psfollow.population_gate` runs the tests on a sample of pairs and decides once for the dataset which search is used. Pass its result as `gate=` to `analyze`. `experiments/run_fish.py` shows this use.

## Layout

| Folder | Content |
|---|---|
| `psfollow/` | The method. `core.py` holds `analyze`, `population_gate`, `report_windows`, and `default_params`. `ffr.c` and `ffr.py` hold the score tables, the search, the DTW following relation of mFLICA (C port), and windowed cross correlation |
| `baselines/` | TOPS (`tops.c`, `tops.py`), PCMCI and PCMCI+ (`pcmci_base.py`), Moirai (`moirai_base.py`), and VLTE (`vlte_pairs.R`, `vlte_src/`) |
| `experiments/` | The scripts behind every table and figure |
| `examples/` | `quickstart.py` |
| `notebooks/` | The Moirai baseline on Colab |
| `data/` | All real data of the paper, with the sources to cite in `README.md`. The simulated pairs are generated |
| `results/` | The result files and the printed tables of the current design |
| `pyproject.toml`, `setup.py`, `MANIFEST.in` | The packaging. Only `psfollow/` goes into the package on PyPI |

## Reproduce the results

Every script runs from any folder, for example `python3 experiments/run_fish.py`. No path needs editing. Every script prints its tables again with the word `summary`, for example `python3 experiments/run_fish.py summary`. All real data is in `data/`. Only the simulated pairs must be generated first.

| Result | Command (in `experiments/`) | Data needed | Time |
|---|---|---|---|
| Simulated pairs | `python3 generate_simulation.py` | none | 2 minutes |
| Simulation: PS-Follow, DTW relation, cross correlation, TOPS, PCMCI+ | `python3 run_simulation.py` | simulation | 5 minutes on two cores |
| Fish and baboons | `python3 run_fish.py` | fish, baboon | 30 seconds |
| Fish with another maximum delay | `python3 run_fish.py 45`, `python3 run_fish.py 60` | fish | 30 seconds each |
| Fish at a level k of rough resolution | `python3 run_fish.py 30 5` | fish | 20 seconds |
| Three real pairs | `python3 run_real_shape.py` | single pairs | 10 seconds |
| CAMELS | `python3 run_camels.py single fresh`, then `gate`, then `summary` | camels | 1 minute on four cores |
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

- **Fixed values.** The segment length is h = delta and the penalty is lambda = 1, for both searches and for every dataset. No calibration runs.
- **Seeds.** Every script uses fixed seeds. `requirements.txt` fixes the versions that produced `results/`.
- **Where the results were produced.** In Linux. Nothing was run under macOS or Windows itself.

## Baselines

- **DTW following relation.** The rule of mFLICA, as a C port of the R package code.
- **Windowed cross correlation.**
- **TOPS.** The symmetric thermal optimal path (Meng, Xu, Zhou, and Sornette, 2017). Our own code. The choices that the paper leaves open are listed at the top of `baselines/tops.py`.
- **PCMCI and PCMCI+.** Runge et al. (2019) and Runge (2020), through the package tigramite.
- **VLTE.** Variable-Lag Transfer Entropy of the R package VLTimeCausality. It needs R with the packages dtw and RTransferEntropy.
- **Moirai.** Woo et al. (2024), a pretrained forecasting model, used in the Granger way (our recipe). It needs torch and uni2ts.
- **One direction per pair.** The rules that turn the output of PCMCI, VLTE, and Moirai into one direction per pair are ours. They are described at the top of each file.

## Not in the repository yet

- The script for PCMCI and PCMCI+ on the fish and the baboons.
- The script that times the mFLICA R package on a fish pair.
- The pairs with two and three dimensions are generated inside `run_simulation_dims.py`, and not by `generate_simulation.py`.
- The notebook `notebooks/PS_Follow_Moirai_Colab.ipynb` still reads a zip file from Google Drive. It does not clone this repository yet.

## Related work by the author

- Amornbunchornvej, C., and Berger-Wolf, T. (2018). Framework for Inferring Leadership Dynamics of Complex Movement from Time Series. SIAM International Conference on Data Mining (SDM).
- Amornbunchornvej, C., et al. (2018). Coordination Event Detection and Initiator Identification in Time Series Data. ACM Transactions on Knowledge Discovery from Data 12(3).

## License

MIT for the code. See `LICENSE`. If you use the data, then cite the sources in `data/README.md`.
