Reproduce the results of PS-Follow
===========================================================
This file describes the folders of the repository and gives the command for every result. The manual of the package is in [README.md](README.md).

The repository
----------------------------------------------------------------------------------

| Folder | Content |
|---|---|
| `psfollow/` | The package. `core.py` holds `analyze`, `population_gate`, `report_windows`, and `default_params`. `ffr.c` and `ffr.py` hold the score tables, the search, the DTW (Dynamic Time Warping) following relation of mFLICA as a C port, and windowed cross correlation. `datasets.py` holds `load_baboons` |
| `examples/` | `baboons.py`, `mirrored.py`, and `quickstart.py`, the examples of the manual |
| `baselines/` | The symmetric thermal optimal path, TOPS (`tops.c`, `tops.py`). The PC algorithm with the momentary conditional independence test, PCMCI and PCMCI+ (`pcmci_base.py`). The forecasting model Moirai (`moirai_base.py`). Variable-Lag Transfer Entropy, VLTE (`vlte_pairs.R`, `vlte_src/`). The following relationship of Li, Wu, and Crofoot (2013), FOL (`fol.py`). The aligned correlation of Gupta and Chatterjee (2026), AC (`ac.c`, `ac.py`) |
| `experiments/` | The scripts behind every table and figure |
| `notebooks/` | The Moirai baseline on Colab |
| `data/` | All real data, with the sources to cite in `data/README.md`. The simulated pairs are generated |
| `results/` | The result files and the printed tables |
| `docs/figures/` | The figures of the manual |

Reproduce the results
----------------------------------------------------------------------------------

Every script runs from any folder, for example `python3 experiments/run_fish.py`. No path needs editing. Every script prints its tables again with the word `summary`, for example `python3 experiments/run_fish.py summary`. All real data is in `data/`. Only the simulated pairs must be generated first. `pip install -r requirements.txt` gives the versions that produced `results/`.

| Result | Command (in `experiments/`) | Data needed | Time |
|---|---|---|---|
| Simulated pairs, with one, two, and three dimensions | `python3 generate_simulation.py` | none | 1 minute |
| Simulation: PS-Follow, DTW relation, cross correlation, TOPS, PCMCI+ | `python3 run_simulation.py` | simulation | 5 minutes on two cores |
| Fish and baboons | `python3 run_fish.py` | fish, baboon | 30 seconds |
| PCMCI and PCMCI+ on the fish and the baboons | `python3 run_pcmci_trajectories.py` | fish, baboon | 10 minutes on two cores |
| PCMCI+ on all 9,330 labeled fish pairs | `python3 run_pcmci_trajectories.py all` | fish | 30 minutes on two cores |
| Fish with another maximum delay | `python3 run_fish.py 45`, `python3 run_fish.py 60` | fish | 30 seconds each |
| Fish at a level k of rough resolution | `python3 run_fish.py 30 5` | fish | 20 seconds |
| Three real pairs | `python3 run_real_shape.py` | single pairs | 10 seconds |
| CAMELS (Catchment Attributes and Meteorology for Large-sample Studies), rain and river flow | `python3 run_camels.py single fresh`, then `gate`, then `summary` | camels | 1 minute on four cores |
| Level k in simulation, with the figure | `python3 run_simulation_levels.py`, then `python3 plot_simulation_levels.py` | simulation | 3 minutes |
| Time per pair | `python3 run_timing.py` | none | 1 minute |
| Time of the mFLICA R package on fish pairs, with a check of the C port | `python3 time_mflica_r.py` (needs R with the package mFLICA) | fish | 1 minute |
| Parts switched off | `python3 run_ablation.py sim`, `real`, `camels fresh`, `fish`, then `summary` | all | 8 minutes |
| Two and three dimensions | `python3 run_simulation_dims.py` | simulation | 10 minutes |
| Intervals of uncertainty | `python3 bootstrap_intervals.py` | result files | 1 minute |
| Other values of h and lambda | `python3 run_fixed_values.py sim`, `real`, `camels`, `fish`, then `summary` | all | 15 minutes |
| TOPS with the mixed distance | `python3 run_tops_mixed.py sim`, `real`, `camels`, then `summary` | all | 5 minutes |
| TOPS, PCMCI, PCMCI+ on the real pairs and CAMELS | `python3 run_baselines_real.py`, `python3 run_camels_baselines.py` | single pairs, camels | 10 minutes |
| FOL on the simulation, the fish, the baboons, the real pairs, and CAMELS | `python3 run_fol.py` | all | 1 minute on two cores |
| AC on the simulation, the real pairs, and CAMELS | `python3 run_ac.py` | simulation, single pairs, camels | 5 minutes on two cores, 3.4 GB of memory for the Yellowstone pair |
| Checks of our AC code against its paper | `python3 check_ac.py` | none | 30 seconds |
| Offset sweep on a straight path: the position search against the boundary of the theorem on offset and noise | `python3 run_offset_sweep.py` | simulation | a few minutes on two cores |
| Shares of the evidence about the lag on the reference series (level, scale, and shape) | `python3 evidence_shares.py` | reference series of all datasets, simulation | 10 seconds |
| Intervals against the strongest baselines (FOL-2 on the fish, PCMCI+ on CAMELS) | `python3 bootstrap_intervals_strongest.py` | none, it reads the result files | seconds |
| Competing-path gap of the window votes (the corollary on the stability of a vote) | `python3 run_vote_gap.py real`, `sim`, then `summary` | single pairs, simulation | 2 minutes and 15 minutes on two cores |
| Checks of the gap code and of the stability theorem on small tables | `python3 check_vote_gap.py` | none | one minute |
| Figures of the paper | `python3 plot_paper_figures.py` | baboon, single pairs, camels | one minute, after the two runs above |
| VLTE | in R: `source("experiments/run_vlte_all.R")` | simulation, single pairs, camels | hours |
| Moirai | `python3 run_moirai.py`, `python3 run_moirai_real.py`, or the notebook | simulation, single pairs, camels | minutes per 100 pairs on a GPU |
| Moirai on the baboons and on 960 fish pairs | `python3 run_moirai_trajectories.py --model moirai-1.0-R-large`, or the second notebook | fish, baboon | 3.2 hours on a T4 GPU |
| The example dataset of the package | `python3 export_baboons.py` | baboon | seconds |

- **Fixed values.** The segment length is h = delta and the penalty is lambda = 1, for both searches and for every dataset. No calibration runs.
- **Seeds.** Every script uses fixed seeds.
- **Where the results were produced.** In Linux.
- **The notebook.** `notebooks/PS_Follow_Moirai_Colab.ipynb` takes a zip file of this repository on Colab and runs the Moirai baseline on a GPU.
- **The second notebook.** `notebooks/PS_Follow_Moirai_Trajectories_Colab.ipynb` runs the Moirai baseline on the baboons and on a sample of the fish, in the same way. It runs with Run all.

Baselines
----------------------------------------------------------------------------------

- **DTW following relation.** The rule of mFLICA, as a C port of the R package code.
- **Windowed cross correlation.**
- **TOPS.** The symmetric thermal optimal path (Meng, Xu, Zhou, and Sornette, 2017). Our own code. The choices that the paper leaves open are listed at the top of `baselines/tops.py`.
- **FOL.** The following relationship of Li, Wu, and Crofoot (2013), "Mining Following Relationships in Movement Data", ICDM. Our own code, written from the paper, with both versions FOL-1 and FOL-2. The paper needs a distance threshold dmax. We set it as a quantile of the distances of the pair, and we report every level. The choices that the paper leaves open are listed at the top of `baselines/fol.py`.
- **AC.** The aligned correlation of Gupta and Chatterjee (2026), "Novel Aligned Correlation Method to Estimate Lead-Lag Relationship Between Time Series", Journal of Forecasting 45, 1052-1068. Our own code, written from the paper. The method is for one dimension, so the fish and the baboons are not run. It gives a lag per time step and no decision. We read the direction from the sign of its lag with the window rule of the other methods. The choices that the paper leaves open are listed at the top of `baselines/ac.py`.
- **PCMCI and PCMCI+.** Runge et al. (2019) and Runge (2020), through the package tigramite.
- **VLTE.** Variable-Lag Transfer Entropy of the R package VLTimeCausality. It needs R with the packages dtw and RTransferEntropy.
- **Moirai.** Woo et al. (2024), a pretrained forecasting model, used in the Granger way (our recipe). It needs torch and uni2ts.
- **One direction per pair.** The rules that turn the output of PCMCI, VLTE, and Moirai into one direction per pair are ours. They are described at the top of each file.
