# The R package gives the same output as the Python package 0.2.3, for the same pairs and the same shifts.

ref <- reference()
cases <- setdiff(names(ref), c(grep("^pair:", names(ref), value = TRUE), "gate_baboons", "coarsen"))

test_that("the reference file has the expected cases", {
  expect_length(cases, 20)
  expect_match(attr(ref, "made_with"), "psfollow 0.2.3")
})

for (case in cases) {
  test_that(paste("analyze agrees with Python:", case), {
    expect_same_as_python(run_case(ref, case), ref[[case]])
  })
}

test_that("the cases cover every kind of report", {
  outcomes <- vapply(cases, function(case) ref[[case]][["out.outcome"]], character(1))
  relations <- vapply(cases, function(case) ref[[case]][["out.relation"]], character(1))
  details <- vapply(cases, function(case) ref[[case]][["out.detail"]], character(1))
  expect_true(all(c("W_follows_U", "equivalent", "changes", "none") %in% outcomes))
  expect_true(all(c("position", "shape", "none") %in% relations))
  expect_true(all(c("mirrored", "shape agrees", "shape does not identify the delay") %in% details))
})

test_that("population_gate agrees with Python on six pairs of baboons", {
  g <- ref[["gate_baboons"]]
  S <- baboons$positions
  pairs <- lapply(seq_len(nrow(g$pairs)), function(i) list(S[g$pairs[i, 1], , ], S[g$pairs[i, 2], , ]))
  shifts <- split(g$shifts, rep(seq_along(pairs), each = 19))
  gate <- .gate(pairs, 45, NULL, NULL, NULL, 1, NULL, NULL, NULL, shifts = shifts)
  expect_equal(gate$position$pass_rate, g[["out.position.pass_rate"]])
  expect_equal(gate$shape$pass_rate, g[["out.shape.pass_rate"]])
  expect_identical(gate$position$on, g[["out.position.on"]] == 1)
  expect_identical(gate$shape$on, g[["out.shape.on"]] == 1)
})

test_that("coarsen agrees with Python", {
  X <- ref[["pair:shape_2d"]]$U
  expect_equal(coarsen(X, 3), ref[["coarsen"]][["out.k3"]], tolerance = 1e-14)
  expect_equal(coarsen(X[, 1], 4), as.numeric(ref[["coarsen"]][["out.k4_1d"]]), tolerance = 1e-14)
  expect_identical(coarsen(X, 1), X)
  expect_equal(coarsen(1:10, 3), c(2, 5, 8))
})
