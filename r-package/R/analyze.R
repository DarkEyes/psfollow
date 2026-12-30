#' Infer who follows whom in a pair of time series
#'
#' @description
#' `analyze()` is the main function of PS-Follow (Position and Shape Following). For two time series `U` and `W`,
#' it infers who follows whom, with what delay, and in which sense.
#'
#' * **Following in position.** `W` takes the same values as `U` after a delay: `W(t) = U(t - d)`.
#' * **Following in shape.** `W` repeats the pattern of `U` after a delay, with another scale or another level:
#'   `W(t) = a U(t - d) + c`. A negative scale `a` is a mirrored follower.
#'
#' The only argument without a default is `delta`, the maximum delay. The paper calls the delay "lag".
#'
#' @details
#' **Method.** The function has four steps.
#'
#' 1. *Score tables.* For every time step and every delay from `-delta` to `delta`, the function compares a block
#'    of `h` time steps of `W` with the block of `U` that lies the delay earlier. The position score is minus the
#'    mean squared distance of the two blocks. The shape score is the correlation of the two blocks, pooled over
#'    the dimensions, with one sign per dimension.
#' 2. *Search.* For each score table, dynamic programming finds one delay per time step. The delay path maximizes
#'    the sum of the scores minus `lam` for each change of the delay by one time step. We call the two searches
#'    the position search and the shape search.
#' 3. *Test.* Each search is repeated on `K` copies of `W` that are shifted in time, with wrap-around. A shifted
#'    copy keeps the values of `W`, but its time alignment with `U` is broken. The p-value of a search is
#'    `(1 + the number of shifted copies that match at least as well as the pair) / (K + 1)`. A search passes
#'    if its p-value is at most the level `alpha`.
#' 4. *Report.* In each window of `win` time steps, a search votes for a direction with the threshold `sigma`.
#'    The report of a time step is "position" if the position search gives a direction or a zero delay there.
#'    Otherwise, it is "shape" if the shape search does. Otherwise, it is "none". Position comes first, since
#'    following in position implies following in shape.
#'
#' **Null and alternative hypothesis of a test.** The null hypothesis says that the time alignment between `U`
#' and `W` adds nothing to the match. The alternative hypothesis says that the pair matches better than a pair
#' where `W` is shifted in time. The test is one-sided. The alternative hypothesis does not say who follows whom.
#' A pair that matches at a zero delay also has a small p-value.
#'
#' **Random numbers.** The test shifts `W` in time at random, with the random number generator of R. Call
#' [set.seed()] before `analyze()` to get the same p-values again. The delays and the scores do not depend on
#' random numbers.
#'
#' **Meaning.** PS-Follow reports a match of two series with a delay. It does not prove causation.
#'
#' @param U,W The two time series of the pair. Each one is a numeric vector with one value per time step, or a
#'   numeric matrix with one row per time step and one column per dimension. A data frame with numeric columns
#'   is taken as a matrix. `U` and `W` need the same number of time steps and the same number of dimensions.
#'   A missing or an infinite value is not allowed. The two roles are open: the result says whether `W` follows
#'   `U` or `U` follows `W`. Following in position compares raw values. Hence, the two series and their
#'   dimensions need the same units.
#' @param delta is the maximum delay, in time steps. A whole number of at least 1. It has no default, since the
#'   right value depends on the data. `delta` is the longest delay that you consider possible, divided by the
#'   time between two readings. For example, two gauges on one river give one reading every 15 minutes, and
#'   the longest plausible delay is 24 hours. 24 hours has 1,440 minutes, or 96 time steps (one time step is
#'   15 minutes). Hence, `delta = 96`. The series should be much longer than `delta`. `delta` also sets the
#'   default block length `h` and the default window of `10 * delta` time steps, and the run time grows in
#'   proportion to `delta`. If the window is longer than the series, then one window covers the whole series,
#'   and the function gives a warning. If `delta` is above about one sixth of the number of time steps, then no
#'   window can vote, and the function stops with an error that names the largest `delta` for the series.
#'   If most delays in the result equal `delta` or `-delta`, then the true delay may be larger than `delta`.
#' @param K is the number of shifted copies of `W` in the test of each search. A whole number of at least 19.
#'   The default is `NULL`, which stands for 19, or for the value that follows from `alpha` if you give `alpha`.
#'   The smallest possible p-value is `1 / (K + 1)`, which is 0.05 for `K = 19`. A larger `K` gives a finer
#'   p-value at the level 0.05: with `K = 99`, the p-value moves in steps of 0.01. The run time grows in
#'   proportion to `K + 1`. Give `K` or `alpha`, but not both. `K` is not used with a `gate`.
#' @param params is an optional list with different values of `h` and `lam` for the two searches, in the form
#'   that [default_params()] returns. The default is `NULL`. Then, `h` and `lam` hold for both searches. Give
#'   `params`, or give `h` and `lam`, but not both. `params` is not allowed with `resolution` above 1.
#' @param signs is an optional numeric vector with one value per dimension, each 1 or -1. The value -1 says
#'   that the follower mirrors the leader in this dimension. The default is `NULL`. Then, the function infers
#'   the signs from the data: for each dimension, it takes the sign of the mean covariance at the delay where
#'   the absolute mean covariance is largest. Only the shape search uses the signs.
#' @param sigma is the threshold of the vote of a window. A number above 0 and at most 1. The default is 0.5.
#'   A window reports that `W` follows `U` if the mean sign of its delays is at least `sigma`, and that `U`
#'   follows `W` if the mean sign is at most `-sigma`. A window reports a zero delay if the share of its time
#'   steps with a zero delay is at least `sigma`. A larger value asks for a clearer vote, so fewer windows
#'   report a direction.
#' @param win,shift are the length of a window and the step from one window to the next, in time steps. Whole
#'   numbers of at least 1. The defaults are `NULL`, which stands for `10 * delta` and `delta`. Each time step
#'   takes the report of the last window that starts at or before it. A shorter window lets the report change
#'   faster over time, and its vote rests on fewer delays. A window votes only if at least half of its time
#'   steps have a delay.
#' @param distance_test is a flag for the test of the position search. If it is `TRUE`, then the report uses
#'   the position search only if the position search passes its test. If it is `FALSE`, then the report uses
#'   the position search without its test. The default is `FALSE`. We recommend `TRUE` for a single pair. The
#'   shape search always has to pass its test. The p-values of both searches are returned in both cases. With
#'   a `gate`, this argument has no effect.
#' @param gate is an optional result of [population_gate()] for the dataset of the pair. The default is `NULL`.
#'   Then, the tests run on the pair itself. With a gate, each search is on or off for the whole dataset, and no
#'   test runs for the pair. Hence, the call is faster. The p-value is then 0 for a search that is on and 1 for
#'   a search that is off.
#' @param resolution is the resolution level. A whole number from 1 to `delta`. The default is 1, the exact
#'   resolution. With `resolution = k` above 1, every `k` time steps are averaged into one, the method runs with
#'   the maximum delay `delta %/% k`, and the result comes back on the original time steps, with delays in
#'   original time steps. This is faster for long series. A delay below about `k / 2` time steps then looks
#'   like a zero delay, and the reported delays are multiples of `k`. Hence, choose `resolution` below twice
#'   the shortest delay that matters. `win` and `shift` stay in original time steps.
#' @param h is the block length in time steps, for both searches. A whole number from 4 to a quarter of the
#'   number of time steps. The default is `NULL`, which stands for `delta`, moved into this range. A longer
#'   block gives steadier scores, and it leaves fewer time steps with a delay: about the first and the last
#'   `delta + h / 2` time steps get no delay. With `resolution = k`, `h` must be at least `4 * k`.
#' @param lam is the penalty for each change of the delay by one time step. A number of at least 0. The default
#'   is `NULL`, which stands for 1. A larger value gives a delay that changes less over time. With 0, each time
#'   step takes its best delay among the delays next to the delay of the time step before.
#' @param alpha is the level of the test of each search. A number above 0 and below 1. The default is `NULL`,
#'   which stands for 0.05. A search is used if its p-value is at most `alpha`. If you give `alpha`, then the
#'   number of shifted copies follows from `alpha`: `K` is the smallest whole number with `1 / (K + 1)` at most
#'   `alpha`. For example, `alpha = 0.01` gives `K = 99`, and `alpha = 0.001` gives `K = 999`. Hence, at every
#'   level, a search passes only if the pair matches better than all `K` shifted copies. A smaller `alpha` asks
#'   for stronger evidence, and the run time grows in proportion to `1 / alpha`. Our checks of the p-value on
#'   unrelated pairs were made at the level 0.05 only. With a `gate`, `alpha` has no effect in `analyze()`,
#'   since the gate has already decided.
#'
#' @return A list of class `"psfollow"` with the following elements. A vector "per time step" has one value for
#'   each row of `U`.
#'   \item{outcome}{The summary of the pair, one of five strings. `"W_follows_U"` and `"U_follows_W"` give the
#'     direction. `"equivalent"` says that the pair matches at a zero delay. `"changes"` says that the leader
#'     changes over time. `"none"` says that no relation is reported.}
#'   \item{relation}{The summary of the pair, one of `"position"`, `"shape"`, and `"none"`: the report of most
#'     time steps.}
#'   \item{detail}{A string. For a shape relation: `"mirrored"` if the follower is mirrored in at least one
#'     dimension, and `""` otherwise. For a position relation: `"shape agrees"`, `"shape disagrees"`, or
#'     `"shape does not identify the delay"`, which say what the shape search reports on the same time steps.}
#'   \item{delay}{The delay per time step, in time steps, from the search that gives the relation. A positive
#'     delay says that `W` follows `U`. The first and the last time steps have no delay and hold `NA`. All values
#'     are `NA` if the relation is `"none"`.}
#'   \item{windows}{A list with the report per time step. `direction` is 1 if `W` follows `U`, -1 if `U` follows
#'     `W`, and 0 if none. `relation` is 1 for position, 2 for shape, and 0 for none. `equivalent` is `TRUE` if
#'     the pair matches at a zero delay. `shape_direction` and `shape_equivalent` hold the vote of the shape
#'     search alone.}
#'   \item{position,shape}{Two lists with the details of the two searches. `delay` is the delay per time step of
#'     this search. `p_value` is the p-value of its test. `score` is the mean score along the delay path: minus
#'     the mean squared distance for position, and the correlation for shape. `removed` is the share of the
#'     mismatch that the delay path removes, against the mean over all delays. `s` is the mean sign of the delay,
#'     and `z` is the share of time steps with a zero delay. `outcome` is the summary of this search alone. The
#'     list `shape` also has `scale` and `level`: the fitted `a` and `c` of `W(t) = a U(t - d) + c`, per
#'     dimension.}
#'   \item{signs}{One sign per dimension. A negative sign is a mirrored dimension.}
#'   \item{params}{The block length `h` and the penalty `lam` of each search, in the form of [default_params()].
#'     With `resolution` above 1, `h` is in averaged time steps.}
#'   \item{resolution}{The resolution level of the run.}
#'   \item{alpha}{The level of the test.}
#'
#' @references
#' Chainarong Amornbunchornvej (2026). PS-Follow: Inferring Who Follows Whom in Time Series from Position and
#' Shape. alphaXiv. \doi{10.83249/bxen-ba81}
#'
#' @seealso [population_gate()] for many pairs of one dataset, [default_params()], [coarsen()], and the dataset
#'   [baboons].
#'
#' @examples
#' # A mirrored follower: W does the opposite of U after 10 time steps,
#' # with another scale and another level
#' set.seed(1)
#' n <- 600
#' d <- 10
#' X <- as.numeric(stats::filter(stats::rnorm(n + d + 14), rep(1 / 15, 15)))
#' X <- X[!is.na(X)]                            # a smooth random series
#' U <- X[(d + 1):(d + n)]                      # the leader
#' W <- -2 * X[1:n] + 5 + 0.05 * stats::rnorm(n)   # W(t) = -2 U(t - 10) + 5 + noise
#'
#' # Run PS-Follow with a maximum delay of 20 time steps
#' res <- analyze(U, W, delta = 20, distance_test = TRUE)
#' res
#'
#' # Who follows whom, and in which sense
#' res$outcome
#' res$relation
#' res$detail
#'
#' # The delay, and the fitted scale and level
#' stats::median(res$delay, na.rm = TRUE)
#' res$shape$scale
#' res$shape$level
#'
#' # The p-values of the two searches, at the default level 0.05
#' res$shape$p_value
#' res$position$p_value
#'
#' # A stricter level: with alpha = 0.01, the test uses 99 shifted copies
#' strict <- analyze(U, W, delta = 20, distance_test = TRUE, alpha = 0.01)
#' strict$shape$p_value
#' strict$outcome
#'
#' @export
analyze <- function(U, W, delta, K = NULL, params = NULL, signs = NULL, sigma = 0.5, win = NULL, shift = NULL,
                    distance_test = FALSE, gate = NULL, resolution = 1, h = NULL, lam = NULL, alpha = NULL) {
  delta <- .whole(delta, "delta", 1L)
  pair <- .check_series(U, W)
  level <- .level(alpha, K)
  if (!(is.numeric(sigma) && length(sigma) == 1L && is.finite(sigma) && sigma > 0 && sigma <= 1)) {
    stop(sprintf("sigma = %s is not valid: sigma must be a number above 0 and at most 1", .show(sigma)), call. = FALSE)
  }
  if (!is.null(win)) win <- .whole(win, "win", 1L)
  if (!is.null(shift)) shift <- .whole(shift, "shift", 1L)
  if (!(is.logical(distance_test) && length(distance_test) == 1L && !is.na(distance_test))) {
    stop("distance_test must be TRUE or FALSE", call. = FALSE)
  }
  gate <- .check_gate(gate)
  signs <- .check_signs(signs, ncol(pair$U))
  res <- .analyze(pair$U, pair$W, delta, level$K, params, signs, sigma, win, shift, distance_test, gate, resolution, h, lam,
                  level$alpha)
  class(res) <- "psfollow"
  res
}

# The work of analyze(), after the checks of the arguments. `unit` is the number of original time steps in one
# time step of this call, and it is above 1 only in the inner call of a run at a rough resolution. `shifts` fixes
# the circular shifts of the test, and it is used by the tests of the package only.
.analyze <- function(U, W, delta, K, params, signs, sigma, win, shift, distance_test, gate, resolution, h, lam,
                     alpha = 0.05, unit = 1L, shifts = NULL) {
  resolution <- .check_resolution(resolution, delta, params)
  n <- nrow(U)
  if (resolution > 1L) {
    hk <- NULL
    if (!is.null(h)) {
      h <- .whole(h, "h", 4L)
      if (h %/% resolution < 4L) {
        stop(sprintf("h = %d is too short at resolution %d: a block needs at least 4 averaged time steps, so h must be at least %d",
                     h, resolution, 4L * resolution), call. = FALSE)
      }
      hk <- h %/% resolution
    }
    low <- .analyze(coarsen(U, resolution), coarsen(W, resolution), delta %/% resolution, K, NULL, signs, sigma,
                    if (is.null(win)) NULL else max(1L, win %/% resolution),
                    if (is.null(shift)) NULL else max(1L, shift %/% resolution),
                    distance_test, gate, 1L, hk, lam, alpha, unit = resolution, shifts = shifts)
    low$delay <- .to_time_steps(low$delay * resolution, n, resolution, NA_real_)
    for (r in .RELATIONS) low[[r]]$delay <- .to_time_steps(low[[r]]$delay * resolution, n, resolution, NA_real_)
    fill <- list(relation = 0L, direction = 0, equivalent = FALSE, shape_direction = 0, shape_equivalent = FALSE)
    for (key in names(fill)) low$windows[[key]] <- .to_time_steps(low$windows[[key]], n, resolution, fill[[key]])
    low$resolution <- resolution
    return(low)
  }
  p <- .settings(delta, n, h, lam, params)
  shape_off <- !is.null(gate) && !gate$shape$on
  need_signs <- is.null(signs) && !shape_off
  if (!.can_report(n, delta, p, if (is.null(win)) 10L * delta else win, if (is.null(shift)) delta else shift, need_signs)) {
    best <- .largest_delta(n, delta, h, lam, params, win, shift, need_signs)
    size <- sprintf("delta = %d is too large for a series of %d time steps", delta * unit, n * unit)
    if (best < 1L) stop(paste0(size, ": the series is too short for these settings"), call. = FALSE)
    stop(sprintf("%s: fewer than half of the time steps of a window would get a delay, so no window could vote. With these settings, delta can be at most %d%s. See the argument delta in the help page of analyze()",
                 size, best * unit, if (unit > 1L) " (about)" else ""), call. = FALSE)
  }
  if (is.null(win)) win <- 10L * delta
  if (is.null(shift)) shift <- delta
  if (win > n) {
    hp <- p$position$h
    t0 <- delta + hp %/% 2L
    t1 <- n - delta - (hp - hp %/% 2L) + 1L
    warning(sprintf("The window of %d time steps is longer than the series of %d time steps. Hence, one window covers the whole series, and the report cannot change over time. %.0f%% of the time steps get a delay. A smaller delta gives a shorter window",
                    win * unit, n * unit, 100 * (t1 - t0) / n), call. = FALSE)
  }
  if (is.null(signs)) {                                   # the signs serve the shape search only
    signs <- if (shape_off) rep(1, ncol(U)) else .coordinate_signs(U, W, delta)
  }
  obs <- .fit(U, W, delta, p, signs)
  cnt <- c(position = 0, shape = 0)
  used <- c(position = 0, shape = 0)
  lo <- max(n %/% 4L, delta + max(p$position$h, p$shape$h))    # a shift must be longer than the maximum delay
  copies <- if (!is.null(gate)) 0L else if (!is.null(shifts)) length(shifts) else K
  for (i in seq_len(copies)) {
    s <- if (!is.null(shifts)) {
      as.integer(shifts[i])
    } else if (n - lo > lo) {
      lo + sample.int(n - 2L * lo, 1L) - 1L
    } else {
      n %/% 2L
    }
    sur <- .fit(U, .roll(W, s), delta, p, signs)
    for (r in .RELATIONS) {
      keep <- abs(obs[[r]]$k - s) > obs[[r]]$h           # blocks that contain the wrap-around point are left out
      if (sum(keep) >= 10L) {
        used[r] <- used[r] + 1
        cnt[r] <- cnt[r] + (mean(sur[[r]]$along[keep]) >= mean(obs[[r]]$along[keep]))
      }
    }
  }
  res <- list(signs = signs, params = p)
  for (r in .RELATIONS) {
    pv <- if (used[r] > 0) (1 + cnt[[r]]) / (used[[r]] + 1) else 1
    if (!is.null(gate)) pv <- if (gate[[r]]$on) 0 else 1    # the dataset decides, not this pair
    o <- .search_outcome(obs[[r]]$delay, pv, alpha = alpha + 1e-12)
    res[[r]] <- list(outcome = o$outcome, p_value = pv, s = o$s, z = o$z, delay = obs[[r]]$delay,
                     score = obs[[r]]$score, removed = obs[[r]]$removed)
  }
  fitted <- .scale_and_level(U, W, res$shape$delay)
  res$shape$scale <- fitted$scale
  res$shape$level <- fitted$level
  w <- .report_windows(res, win, shift, sigma, distance_test, gate, alpha)
  res$windows <- w
  # the summary of the pair
  valid <- is.finite(res$position$delay)
  rel <- w$relation[valid]
  k <- which.max(c(sum(rel == 0L), sum(rel == 1L), sum(rel == 2L))) - 1L
  res$relation <- c("none", "position", "shape")[k + 1L]
  res$outcome <- "none"
  res$detail <- ""
  res$delay <- rep(NA_real_, n)
  if (k > 0L) {
    m <- valid & w$relation == k
    dirs <- w$direction[m]
    eq <- w$equivalent[m]
    plus <- mean(dirs > 0)
    minus <- mean(dirs < 0)
    if (mean(eq) > 0.5) {
      res$outcome <- "equivalent"
    } else if (min(plus, minus) > 0.2 * (plus + minus)) {
      res$outcome <- "changes"
    } else {
      res$outcome <- if (plus >= minus) "W_follows_U" else "U_follows_W"
    }
    res$delay <- if (k == 1L) res$position$delay else res$shape$delay
    if (k == 1L) {
      sd <- w$shape_direction[m]
      se <- w$shape_equivalent[m]
      agree <- mean((sd == dirs & dirs != 0) | (se & eq))
      silent <- mean(sd == 0 & !se)
      res$detail <- if (agree >= 0.5) {
        "shape agrees"
      } else if (silent >= 0.5) {
        "shape does not identify the delay"
      } else {
        "shape disagrees"
      }
    } else if (any(signs < 0)) {
      res$detail <- "mirrored"
    }
  }
  res$resolution <- 1L
  res$alpha <- alpha
  res[c("outcome", "relation", "detail", "delay", "windows", "position", "shape", "signs", "params", "resolution",
        "alpha")]
}

#' @describeIn analyze prints a short summary of the result: the outcome, the relation, the median delay, and
#'   the p-values of the two searches with the level of the test.
#' @param x is a result of `analyze()`.
#' @param ... is not used.
#' @export
print.psfollow <- function(x, ...) {
  n <- length(x$delay)
  cat("PS-Follow result for a pair of time series with", n, "time steps\n")
  cat("  outcome   :", x$outcome, "\n")
  cat("  relation  :", x$relation, if (nzchar(x$detail)) paste0("(", x$detail, ")") else "", "\n")
  if (any(is.finite(x$delay))) {
    cat("  delay     : median", format(stats::median(x$delay, na.rm = TRUE)), "time steps,",
        sprintf("%.0f%%", 100 * mean(is.finite(x$delay))), "of the time steps have a delay\n")
  }
  cat("  p-values  : position", format(x$position$p_value, digits = 3), "| shape",
      format(x$shape$p_value, digits = 3), "| level", format(x$alpha), "\n")
  if (x$resolution > 1L) cat("  resolution:", x$resolution, "\n")
  invisible(x)
}
