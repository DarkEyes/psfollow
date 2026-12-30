# The report of PS-Follow: the vote of a window, the report per time step, and the summary of one search.

# The vote of each window on a delay path. Returns, per time step, the direction (1: W follows U, -1: U follows W,
# 0: none) and whether the window has a zero delay (equivalent). Each time step takes the last window that starts
# at or before it.
.window_rule <- function(d, win, shift, sigma) {
  n <- length(d)
  sg <- sign(d)
  starts <- seq.int(0L, max(1L, n - win + 1L) - 1L, by = shift)
  direction <- numeric(length(starts))
  equivalent <- logical(length(starts))
  for (i in seq_along(starts)) {
    a <- starts[i]
    v <- sg[(a + 1L):min(a + win, n)]
    v <- v[is.finite(v)]
    if (length(v) > 0L && length(v) >= min(win, n) %/% 2L) {
      sv <- mean(v)
      if (abs(sv) >= sigma) {
        direction[i] <- sign(sv)
      } else if (mean(v == 0) >= sigma) {
        equivalent[i] <- TRUE
      }
    }
  }
  w <- pmin((seq_len(n) - 1L) %/% shift, length(starts) - 1L) + 1L
  list(direction = direction[w], equivalent = equivalent[w])
}

# The report per time step: relation (0 none, 1 position, 2 shape), direction, and equivalent.
# With a gate, a search is on or off for the whole dataset, and no test of the pair is used.
# Without a gate, a search is used if its p-value is at most the level alpha.
.report_windows <- function(res, win, shift, sigma, distance_test, gate, alpha) {
  p <- .window_rule(res$position$delay, win, shift, sigma)
  s <- .window_rule(res$shape$delay, win, shift, sigma)
  if (!is.null(gate)) {
    off_p <- !gate$position$on
    off_s <- !gate$shape$on
  } else {
    off_p <- distance_test && res$position$p_value > alpha + 1e-12
    off_s <- res$shape$p_value > alpha + 1e-12
  }
  if (off_p) {
    p$direction[] <- 0
    p$equivalent[] <- FALSE
  }
  if (off_s) {
    s$direction[] <- 0
    s$equivalent[] <- FALSE
  }
  pos <- p$direction != 0 | p$equivalent
  sh <- !pos & (s$direction != 0 | s$equivalent)
  list(relation = ifelse(pos, 1L, ifelse(sh, 2L, 0L)),
       direction = ifelse(pos, p$direction, ifelse(sh, s$direction, 0)),
       equivalent = ifelse(pos, p$equivalent, sh & s$equivalent),
       shape_direction = s$direction,
       shape_equivalent = s$equivalent)
}

# The summary of one search over the whole delay path: s is the mean sign of the delay, and z is the share of
# time steps with a zero delay.
.search_outcome <- function(d, p_value, sigma = 0.5, alpha = 0.05) {
  v <- d[is.finite(d)]
  s <- mean(sign(v))
  z <- mean(v == 0)
  outcome <- if (p_value > alpha) {
    "none"
  } else if (s >= sigma) {
    "W_follows_U"
  } else if (s <= -sigma) {
    "U_follows_W"
  } else if (z >= sigma) {
    "equivalent"
  } else {
    "changes"
  }
  list(outcome = outcome, s = s, z = z)
}
