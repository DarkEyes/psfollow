# Data

The scripts in `experiments/` read this folder. No path needs editing. If you use a dataset, then cite its source below.

## Trajectories (following in position)
- `fish/` 24 trials of golden shiners, `TrajectoryXY1.mat` to `TrajectoryXY24.mat`, with the `Readme.txt` of the data. Each trial has the positions of all tracked fish in two dimensions and the list of the trained fish.
- `baboon/BaboonAug2LeadXY.mat` One event of group movement of 16 wild baboons on Aug 2, with one position per second.
- `../psfollow/data/baboons_aug2.npz` The same event as the example dataset of the package (`psfollow.load_baboons()`), written by `experiments/export_baboons.py`.
- The original lab allows the use of both datasets for research and their distribution.
- Cite for the fish: Strandburg-Peshkin, A., et al. (2013). Visual sensory networks and effective information transfer in animal groups. Current Biology 23(17), R709-R711.
- Cite for the baboons: Strandburg-Peshkin, A., Farine, D. R., Couzin, I. D., and Crofoot, M. C. (2015). Shared decision-making drives collective movement in wild baboons. Science 348(6241), 1358-1361.
- The baboon event is the one of Figure 6 in Amornbunchornvej, C., et al. (2018). Coordination Event Detection and Initiator Identification in Time Series Data. ACM Transactions on Knowledge Discovery from Data 12(3).

## Three single pairs (following in shape)
- `yellowstone_usgs_2019.txt` Yellowstone River discharge every 15 minutes, 2019-04-01 to 2019-10-31, at Corwin Springs (USGS 06191500, upstream) and near Livingston (USGS 06192500, downstream). Source: United States Geological Survey (USGS).
- `potomac.csv.gz` Potomac River, hourly change of the logarithm of discharge in 2018, with the columns x and y. x is Point of Rocks (USGS 01638500, upstream), and y is Little Falls (USGS 01646500, downstream). Source: USGS.
- `furnace.csv.gz` Gas furnace series, 296 steps, standardized, with the columns x and y. x is the gas rate, and y is the carbon dioxide. Source: the gas furnace data of Box and Jenkins.

## CAMELS (following in shape, with unrelated pairs)
- `camels/` 270 files: 90 basins in the United States times 3 kinds of pairs.
- **File names.** `camels30_<kind>_<gauge>.csv.gz` for the first 30 basins, and `camels60_<kind>_<gauge>.csv.gz` for the other 60. For example, `camels30_observed_01644000.csv.gz` is the real pair of the gauge 01644000.
- **Inside a file.** Two columns, x and y, with 6,575 rows. x is the daily precipitation in mm per day. y is the daily discharge of the same basin in cubic feet per second. Both are differences from the yearly cycle, so the values can be negative.
- **The three kinds, 90 files each.** `observed` is the real pair, where y follows x. `shift5` has x shifted in a circle by 5 x 365 days, so the true answer is no relation. `shift9` has x shifted by 9 x 365 days, with the same true answer. Column y stays unchanged.
- **Maximum delay.** 45 days for every method.

### How the 270 files are made
- **Raw data.** The CAMELS dataset (Catchment Attributes and Meteorology for Large-sample Studies), version 1.2. The source file is `basin_timeseries_v1p2_metForcing_obsFlow.zip` (3.17 GB). It is too large for this repository.
- **Prepared basin files.** One file per basin, with the daily precipitation and the daily discharge from 1 October 1989 to 30 September 2009. The script `prepare_camels.py` builds them from the two raw text files of each basin.
- **Yearly cycle.** For each of the two series, a constant and three yearly sine and cosine pairs are fitted by least squares, and the fit is subtracted.
- **Ends.** 365 days are dropped at each end. This leaves 6,575 days.
- **Unrelated pairs.** x is shifted in a circle by 5 years or by 9 years.
- **Command.** `python3 export_vl_run.py full` writes the 270 files, with one line per file in a manifest.
- **Where the two scripts are.** `prepare_camels.py` and `export_vl_run.py` belong to another project of the author. They are not in this repository.
- **Same data for every method.** PS-Follow and every baseline read these 270 files.

### Source and citation
- Source file on Zenodo: https://zenodo.org/records/15529996
- Source file at NCAR: https://gdex.ucar.edu/dataset/camels.html (data DOI https://dx.doi.org/10.5065/D6MW2F4D, Creative Commons Attribution 4.0 International License).
- Cite: Newman, A. J., et al. (2015). Development of a large-sample watershed-scale hydrometeorological data set for the contiguous USA. Hydrology and Earth System Sciences 19, 209-223. doi:10.5194/hess-19-209-2015.
- Cite: Addor, N., Newman, A. J., Mizukami, N., and Clark, M. P. (2017). The CAMELS data set: catchment attributes and meteorology for large-sample studies. Hydrology and Earth System Sciences 21, 5293-5313. doi:10.5194/hess-21-5293-2017.

## Simulated pairs (not in the repository)
- `simulation/` About 165 MB, with the pairs of one, two, and three dimensions. Make the files with `python3 experiments/generate_simulation.py`. The script uses fixed seeds and checks the files against `experiments/simulation_checksums.csv`.

## Note on the references
- The CAMELS entries are taken from the Zenodo page and the NCAR page of the dataset. The other references in this file are not yet checked against the publishers' pages.
