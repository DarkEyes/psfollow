psfollow: the R package of PS-Follow
===========================================================

PS-Follow (Position and Shape Following) infers who follows whom in a pair of time series, with what delay, and in which sense.

- **Following in position.** W takes the same values as U after a delay: W(t) = U(t - d).
- **Following in shape.** W repeats the pattern of U after a delay, with another scale or another level: W(t) = a U(t - d) + c. A negative scale a is a mirrored follower.

The user sets one value, the maximum delay `delta`. The package supports time series with several dimensions.

This folder holds the R package. The Python package, the paper, and the experiments are in the same repository: <https://github.com/DarkEyes/psfollow>. Both packages use the same C code and give the same output.

Installation
------------

From GitHub:

```r
install.packages("remotes")
remotes::install_github("DarkEyes/psfollow", subdir = "r-package")
```

The package has C code, so the installation from GitHub needs a C compiler: the Xcode command line tools on macOS, Rtools on Windows, and `r-base-dev` or the like on Linux. The package needs no other R package.

Example: a mirrored follower
----------------------------

In this example, W does the opposite of U after 10 time steps, with another scale and another level.

```r
library(psfollow)

set.seed(1)
n <- 2000
d <- 10
X <- as.numeric(stats::filter(rnorm(n + d + 14), rep(1 / 15, 15)))
X <- X[!is.na(X)]                              # a smooth random series
U <- X[(d + 1):(d + n)]                        # the leader
W <- -2 * X[1:n] + 5 + 0.05 * rnorm(n)         # W(t) = -2 U(t - 10) + 5 + noise

res <- analyze(U, W, delta = 20, distance_test = TRUE)
res
#> PS-Follow result for a pair of time series with 2000 time steps
#>   outcome   : W_follows_U 
#>   relation  : shape (mirrored) 
#>   delay     : median 10 time steps, 97% of the time steps have a delay
#>   p-values  : position 0.95 | shape 0.05 | level 0.05 

res$shape$scale
#> [1] -1.98714

res$shape$level
#> [1] 5.001159
```

W follows U in shape. PS-Follow finds the mirror, the delay of 10 time steps, the scale near -2, and the level near 5.

Example: a pair of baboons
--------------------------

The dataset `baboons` holds one event of group movement of 16 wild baboons, with one position per second for 600 seconds (Strandburg-Peshkin et al., 2015).

```r
U <- baboons$positions[which(baboons$ids == 1), , ]   # the baboon ID 1
W <- baboons$positions[which(baboons$ids == 6), , ]   # the baboon ID 6

set.seed(1)
res <- analyze(U, W, delta = 45, distance_test = TRUE)
res
#> PS-Follow result for a pair of time series with 600 time steps
#>   outcome   : W_follows_U 
#>   relation  : position (shape does not identify the delay) 
#>   delay     : median 31 time steps, 78% of the time steps have a delay
#>   p-values  : position 0.05 | shape 0.05 | level 0.05 
```

The baboon ID 6 follows the baboon ID 1 in position, with a delay of 31 seconds.

Manual
------

- `?analyze` explains every argument and every element of the result, with the level `alpha` of the test.
- `?population_gate` is for many pairs of one dataset.
- The vignette has the examples with plots, the p-value, and how to choose `delta`. An installation from GitHub leaves the vignette out by default. To get it, install with `remotes::install_github("DarkEyes/psfollow", subdir = "r-package", build_vignettes = TRUE)`, which needs the packages `knitr` and `rmarkdown`. Then, call `vignette("psfollow")`.
- The page <https://darkeyes.github.io/psfollow/r.html> shows the examples with their output.

Citation
--------

If you use PS-Follow, then please cite the paper.

Chainarong Amornbunchornvej (2026). PS-Follow: Inferring Who Follows Whom in Time Series from Position and Shape. alphaXiv. <https://doi.org/10.83249/bxen-ba81>

If you use the baboon data, then please cite Strandburg-Peshkin, A., Farine, D. R., Couzin, I. D., and Crofoot, M. C. (2015). Shared decision-making drives collective movement in wild baboons. Science 348(6241), 1358-1361.

License
-------

MIT.
