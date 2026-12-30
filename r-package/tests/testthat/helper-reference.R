# The reference values come from the Python package psfollow 0.2.3 (see data-raw/make_reference.py).
# Each case holds a pair, the arguments, the circular shifts that the test of Python drew, and every output.

reference <- function() readRDS(test_path("reference.rds"))

series_of <- function(ref, name) {
  if (name == "baboons_1_6") {
    return(list(U = baboons$positions[which(baboons$ids == 1), , ], W = baboons$positions[which(baboons$ids == 6), , ]))
  }
  ref[[paste0("pair:", name)]]
}

# Runs one case in R with the arguments and the shifts of the Python run.
run_case <- function(ref, case) {
  r <- ref[[case]]
  arg <- function(name) r[[paste0("arg.", name)]]
  whole <- function(name) if (is.null(arg(name))) NULL else as.integer(arg(name))
  gate <- NULL
  if (!is.null(arg("gate.position"))) {
    gate <- list(position = list(on = arg("gate.position") == 1), shape = list(on = arg("gate.shape") == 1))
  }
  params <- NULL
  if (!is.null(arg("params.position.h"))) {
    params <- list(position = list(h = arg("params.position.h"), lam = arg("params.position.lam")),
                   shape = list(h = arg("params.shape.h"), lam = arg("params.shape.lam")))
  }
  s <- series_of(ref, r[["pair"]])
  pair <- .check_series(s$U, s$W)
  level <- .level(arg("alpha"), arg("K"))
  if (is.null(gate)) expect_identical(level$K, length(r[["shifts"]]))      # R derives the same K as Python
  .analyze(pair$U, pair$W, as.integer(r[["delta"]]), level$K, params, NULL,
           if (is.null(arg("sigma"))) 0.5 else arg("sigma"), whole("win"), whole("shift"),
           isTRUE(arg("distance_test") == 1), gate, if (is.null(arg("resolution"))) 1L else as.integer(arg("resolution")),
           whole("h"), arg("lam"), level$alpha, shifts = r[["shifts"]])
}

# Compares one result of R with the stored output of Python.
expect_same_as_python <- function(res, r) {
  out <- function(name) r[[paste0("out.", name)]]
  expect_identical(res$outcome, out("outcome"))
  expect_identical(res$relation, out("relation"))
  expect_identical(res$detail, out("detail"))
  expect_identical(is.na(res$delay), is.nan(out("delay")))
  expect_equal(res$delay, out("delay"))
  expect_equal(as.numeric(res$resolution), out("resolution"))
  expect_equal(res$alpha, out("alpha"))
  expect_equal(res$signs, out("signs"))
  expect_equal(as.numeric(res$windows$relation), out("windows.relation"))
  expect_equal(res$windows$direction, out("windows.direction"))
  expect_equal(as.numeric(res$windows$equivalent), out("windows.equivalent"))
  expect_equal(res$windows$shape_direction, out("windows.shape_direction"))
  expect_equal(as.numeric(res$windows$shape_equivalent), out("windows.shape_equivalent"))
  for (s in c("position", "shape")) {
    expect_identical(res[[s]]$outcome, out(paste0(s, ".outcome")))
    expect_equal(res[[s]]$p_value, out(paste0(s, ".p_value")), tolerance = 1e-12)
    expect_equal(res[[s]]$s, out(paste0(s, ".s")), tolerance = 1e-12)
    expect_equal(res[[s]]$z, out(paste0(s, ".z")), tolerance = 1e-12)
    expect_identical(is.na(res[[s]]$delay), is.nan(out(paste0(s, ".delay"))))
    expect_equal(res[[s]]$delay, out(paste0(s, ".delay")))
    expect_equal(res[[s]]$score, out(paste0(s, ".score")), tolerance = 1e-9)
    expect_equal(res[[s]]$removed, out(paste0(s, ".removed")), tolerance = 1e-9)
    expect_equal(as.numeric(res$params[[s]]$h), out(paste0("params.", s, ".h")))
    expect_equal(res$params[[s]]$lam, out(paste0("params.", s, ".lam")))
  }
  expect_equal(res$shape$scale, as.numeric(out("shape.scale")), tolerance = 1e-9)
  expect_equal(res$shape$level, as.numeric(out("shape.level")), tolerance = 1e-9)
}
