# analyze() and population_gate() with the random numbers of R.

mirrored_pair <- function(n = 600, d = 10) {
  X <- as.numeric(stats::filter(stats::rnorm(n + d + 14), rep(1 / 15, 15)))
  X <- X[!is.na(X)]
  list(U = X[(d + 1):(d + n)], W = -2 * X[1:n] + 5 + 0.05 * stats::rnorm(n))
}

test_that("analyze finds a mirrored follower", {
  set.seed(1)
  p <- mirrored_pair()
  res <- analyze(p$U, p$W, delta = 20, distance_test = TRUE)
  expect_s3_class(res, "psfollow")
  expect_identical(res$outcome, "W_follows_U")
  expect_identical(res$relation, "shape")
  expect_identical(res$detail, "mirrored")
  expect_equal(stats::median(res$delay, na.rm = TRUE), 10)
  expect_equal(res$shape$scale, -2, tolerance = 0.05)
  expect_equal(res$shape$level, 5, tolerance = 0.05)
  expect_equal(res$shape$p_value, 0.05)
  expect_gt(res$position$p_value, 0.05)
  expect_identical(res$signs, -1)
  expect_length(res$delay, 600)
  expect_named(res, c("outcome", "relation", "detail", "delay", "windows", "position", "shape", "signs", "params",
                      "resolution"))
})

test_that("the direction turns around when the two series change places", {
  set.seed(2)
  p <- mirrored_pair()
  res <- analyze(p$W, p$U, delta = 20, distance_test = TRUE)
  expect_identical(res$outcome, "U_follows_W")
  expect_equal(stats::median(res$delay, na.rm = TRUE), -10)
})

test_that("the same seed gives the same result, and the delays need no random numbers", {
  set.seed(3)
  p <- mirrored_pair(400)
  set.seed(10)
  a <- analyze(p$U, p$W, delta = 20)
  set.seed(10)
  b <- analyze(p$U, p$W, delta = 20)
  set.seed(11)
  c <- analyze(p$U, p$W, delta = 20)
  expect_identical(a, b)
  expect_identical(a$shape$delay, c$shape$delay)
  expect_identical(a$position$delay, c$position$delay)
})

test_that("a matrix, a vector, and a data frame give the same result", {
  set.seed(4)
  p <- mirrored_pair(400)
  set.seed(5)
  a <- analyze(p$U, p$W, delta = 20)
  set.seed(5)
  b <- analyze(matrix(p$U, ncol = 1), data.frame(w = p$W), delta = 20)
  set.seed(5)
  c <- analyze(stats::ts(p$U), stats::ts(p$W), delta = 20)
  expect_identical(a, b)
  expect_identical(a, c)
})

test_that("K sets the smallest p-value", {
  set.seed(6)
  p <- mirrored_pair(400)
  res <- analyze(p$U, p$W, delta = 20, K = 99)
  expect_equal(res$shape$p_value, 0.01)
})

test_that("population_gate and analyze work together on the baboons", {
  S <- baboons$positions
  set.seed(2)
  sampled <- lapply(1:4, function(i) sample(dim(S)[1], 2))
  pairs <- lapply(sampled, function(ij) list(S[ij[1], , ], S[ij[2], , ]))
  gate <- population_gate(pairs, delta = 45)
  expect_named(gate, c("position", "shape"))
  expect_true(gate$position$on)
  expect_gte(gate$position$pass_rate, 0.75)
  leader <- which(baboons$ids == 1)
  res <- analyze(S[leader, , ], S[which(baboons$ids == 6), , ], delta = 45, gate = gate)
  expect_identical(res$outcome, "W_follows_U")
  expect_identical(res$relation, "position")
  expect_identical(res$position$p_value, 0)
  expect_equal(mean(res$windows$direction[200:300] > 0), 1)
  expect_equal(stats::median(res$delay[200:300], na.rm = TRUE), 31)
})

test_that("print shows the summary", {
  set.seed(7)
  p <- mirrored_pair(400)
  res <- analyze(p$U, p$W, delta = 20, distance_test = TRUE)
  expect_output(print(res), "outcome   : W_follows_U")
  expect_output(print(res), "relation  : shape \\(mirrored\\)")
  expect_output(print(res), "median 10 time steps")
})

test_that("default_params gives the fixed values", {
  expect_identical(default_params(20), list(position = list(h = 20L, lam = 1), shape = list(h = 20L, lam = 1)))
  expect_identical(default_params(2)$position$h, 4L)
  expect_identical(default_params(200, 600)$shape$h, 150L)
})
