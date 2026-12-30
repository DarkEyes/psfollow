# psfollow 0.2.3

* New argument `alpha` in `analyze()` and `population_gate()`: the level of the test. The default is 0.05, so results with the default settings do not change. If you give `alpha`, then the number `K` of shifted copies follows from it, for example 99 for `alpha = 0.01`.
* `K` and `alpha` cannot be given together. A `K` below 19 at the level 0.05 now stops with an error, since no search could pass its test.
* The result of `analyze()` has the new element `alpha`.
* First version of the R package. It has the functions of the Python package `psfollow` 0.2.3: `analyze()`, `population_gate()`, `default_params()`, and `coarsen()`, and the dataset `baboons`.
* The R package and the Python package use the same C code for the score tables and for the search. For the same pair and the same shifts of the test, both packages give the same output.
