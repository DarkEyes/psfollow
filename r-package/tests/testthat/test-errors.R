# Wrong inputs stop with an error in plain words, and no input can crash the session.

set.seed(1)
U <- cumsum(stats::rnorm(600))
W <- c(U[596:600], U[1:595])

test_that("delta must be a whole number of at least 1", {
  expect_error(analyze(U, W, delta = 0), "delta = 0 is not valid: delta must be a whole number of at least 1")
  expect_error(analyze(U, W, delta = -3), "must be a whole number of at least 1")
  expect_error(analyze(U, W, delta = 2.5), "must be a whole number of at least 1")
  expect_error(analyze(U, W, delta = "20"), "must be a whole number of at least 1")
  expect_error(analyze(U, W, delta = NA), "must be a whole number of at least 1")
  expect_error(analyze(U, W), "delta")
})

test_that("a delta that is too large stops with the largest allowed value", {
  expect_error(analyze(U, W, delta = 240),
               "delta = 240 is too large for a series of 600 time steps: fewer than half of the time steps of a window would get a delay, so no window could vote. With these settings, delta can be at most 100")
  expect_error(analyze(U, W, delta = 101), "delta can be at most 100")
  expect_error(analyze(U, W, delta = 600), "delta can be at most 100")
  expect_error(analyze(U, W, delta = 100000), "delta can be at most 100")
  expect_error(analyze(U, W, delta = 240, resolution = 2), "delta can be at most 100 \\(about\\)")
  expect_error(analyze(U[1:8], W[1:8], delta = 3), "the series is too short for these settings")
})

test_that("a window that is longer than the series gives a warning", {
  expect_warning(res <- analyze(U, W, delta = 70),
                 "The window of 700 time steps is longer than the series of 600 time steps. Hence, one window covers the whole series, and the report cannot change over time. 65% of the time steps get a delay")
  expect_s3_class(res, "psfollow")
  expect_warning(analyze(U, W, delta = 100), "50% of the time steps get a delay")
  expect_silent(analyze(U, W, delta = 20))
})

test_that("the two series must fit together", {
  expect_error(analyze(U, W[1:500], delta = 20),
               "U has 600 time steps and W has 500: the two series need the same number of time steps")
  expect_error(analyze(cbind(U, U), W, delta = 20),
               "U has 2 dimensions and W has 1: the two series need the same number of dimensions")
  V <- W
  V[100] <- NA
  expect_error(analyze(U, V, delta = 20), "U or W has a missing or an infinite value")
  V[100] <- Inf
  expect_error(analyze(U, V, delta = 20), "U or W has a missing or an infinite value")
  expect_error(analyze(letters, W, delta = 20), "U must be a numeric vector")
  expect_error(analyze(array(0, c(4, 4, 4)), W, delta = 20), "U must be a numeric vector")
})

test_that("h, lam, and params are checked", {
  expect_error(analyze(U, W, delta = 20, h = 3), "h = 3 is not valid: h must be a whole number of at least 4")
  expect_error(analyze(U, W, delta = 20, h = 200),
               "h = 200 is too long for a series of 600 time steps: h can be at most a quarter of the length, which is 150")
  expect_error(analyze(U, W, delta = 20, lam = -1), "lam = -1 is not valid: lam must be a number of at least 0")
  expect_error(analyze(U, W, delta = 20, lam = "a"), "lam must be a number of at least 0")
  expect_error(analyze(U, W, delta = 20, h = 30, params = default_params(20, 600)),
               "give h and lam, or give params, but not both")
  expect_error(analyze(U, W, delta = 20, params = list(h = 20)), "params is not valid")
})

test_that("the other arguments are checked", {
  expect_error(analyze(U, W, delta = 20, resolution = 30),
               "resolution = 30 is larger than delta = 20: at this resolution, no delay within delta is left")
  expect_error(analyze(U, W, delta = 20, resolution = 0), "resolution must be a whole number of at least 1")
  expect_error(analyze(U, W, delta = 20, resolution = 3, h = 8),
               "h = 8 is too short at resolution 3: a block needs at least 4 averaged time steps, so h must be at least 12")
  expect_error(analyze(U, W, delta = 20, resolution = 2, params = default_params(10, 300)), "leave params as NULL")
  expect_error(analyze(U, W, delta = 20, K = 0), "K = 0 is not valid")
  expect_error(analyze(U, W, delta = 20, K = 18),
               "K = 18 is too small for the level 0.05: the smallest p-value would be 0.0526, so no search could pass its test. K must be at least 19")
  expect_error(analyze(U, W, delta = 20, K = 99, alpha = 0.01), "give alpha or K, but not both")
  expect_error(analyze(U, W, delta = 20, alpha = 0), "alpha = 0 is not valid: alpha must be a number above 0 and below 1")
  expect_error(analyze(U, W, delta = 20, alpha = 1), "alpha must be a number above 0 and below 1")
  expect_error(analyze(U, W, delta = 20, alpha = "a"), "alpha must be a number above 0 and below 1")
  expect_error(analyze(U, W, delta = 20, sigma = 0), "sigma must be a number above 0 and at most 1")
  expect_error(analyze(U, W, delta = 20, sigma = 1.5), "sigma must be a number above 0 and at most 1")
  expect_error(analyze(U, W, delta = 20, win = 0), "win = 0 is not valid")
  expect_error(analyze(U, W, delta = 20, shift = 1.5), "shift = 1.5 is not valid")
  expect_error(analyze(U, W, delta = 20, distance_test = NA), "distance_test must be TRUE or FALSE")
  expect_error(analyze(U, W, delta = 20, gate = list(position = TRUE)), "gate is not valid")
  expect_error(analyze(U, W, delta = 20, signs = c(1, -1)), "signs is not valid")
  expect_error(analyze(U, W, delta = 20, signs = 2), "signs is not valid")
})

test_that("population_gate and coarsen check their inputs", {
  expect_error(population_gate(list(U, W), delta = 20), "pairs must be a list of pairs")
  expect_error(population_gate(list(), delta = 20), "pairs must be a list of pairs")
  expect_error(population_gate(list(list(U, W)), delta = 0), "delta = 0 is not valid")
  expect_error(population_gate(list(list(U, W[1:10])), delta = 20), "the same number of time steps")
  expect_error(population_gate(list(list(U, W)), delta = 20, K = 5), "K = 5 is too small for the level 0.05")
  expect_error(population_gate(list(list(U, W)), delta = 20, K = 99, alpha = 0.01), "give alpha or K, but not both")
  expect_error(coarsen(U, 0), "k = 0 is not valid")
  expect_error(coarsen("a", 2), "X must be a numeric vector")
  expect_error(default_params(0), "delta = 0 is not valid")
})
