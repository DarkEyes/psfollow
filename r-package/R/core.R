# The two searches of PS-Follow. This file follows psfollow/core.py of the Python package, function by function.
#
# Conventions inside the package:
#   A series is a numeric matrix with one row per time step and one column per dimension.
#   A score table is a matrix with one row per delay (-delta, ..., delta) and one column per time step.
#   t0 and t1 are counted from 0, as in the C core: the time steps t0, ..., t1 - 1 have a score.
#   A delay d > 0 at the time step t means that W at t matches U at t - d, so W follows U.

.RELATIONS <- c("position", "shape")

# The position table and the shape table of a pair, and the mean covariance per delay and dimension.
.two_tables <- function(U, W, delta, h, signs = NULL) {
  n <- nrow(U)
  D <- ncol(U)
  center <- 0.5 * (colMeans(U) + colMeans(W))            # one common constant: no score changes
  Uc <- U - rep(center, each = n)
  Wc <- W - rep(center, each = n)
  if (is.null(signs)) signs <- rep(1, D)
  out <- .Call(C_two_tables, t(Uc), t(Wc), as.integer(n), as.integer(D), as.integer(delta), as.integer(h),
               as.double(signs))
  names(out) <- c("position", "shape", "av", "t0", "t1")
  out$av <- out$av / max(1L, out$t1 - out$t0)
  out
}

# The delay path that maximizes the sum of the scores minus lam times the number of changes of the delay.
.best_delay <- function(S, t0, t1, delta, lam) {
  out <- .Call(C_best_delay, S, as.integer(t0), as.integer(t1), as.double(lam))
  d <- as.numeric(out[[1L]]) - delta
  step <- seq_len(ncol(S)) - 1L
  d[step < t0 | step >= t1] <- NA_real_
  d
}

# Scale step: center the scores over the delays at every time step, and divide all scores by one number,
# the mean over time of the standard deviation over the delays.
.scale_table <- function(C, t0, t1) {
  cols <- (t0 + 1L):t1
  S <- C[, cols, drop = FALSE]
  S <- S - rep(colMeans(S), each = nrow(S))
  sc <- mean(sqrt(colMeans(S * S)))
  out <- matrix(0, nrow(C), ncol(C))
  if (sc > 0) out[, cols] <- S / sc
  out
}

# +1 or -1 per dimension. -1 means that the follower mirrors the leader in this dimension.
.coordinate_signs <- function(U, W, delta) {
  av <- .two_tables(U, W, delta, max(4L, delta))$av
  vapply(seq_len(ncol(av)), function(q) {
    a <- av[, q]
    if (a[which.max(abs(a))] >= 0) 1 else -1
  }, numeric(1))
}

# For each search: the delay per time step, the score along the delay path, and the share of mismatch removed.
.fit <- function(U, W, delta, params, signs) {
  out <- list()
  cache <- list()
  for (r in .RELATIONS) {
    h <- params[[r]]$h
    key <- as.character(h)
    if (is.null(cache[[key]])) cache[[key]] <- .two_tables(U, W, delta, h, signs)
    tab <- cache[[key]]
    C <- tab[[r]]
    t0 <- tab$t0
    t1 <- tab$t1
    d <- .best_delay(.scale_table(C, t0, t1), t0, t1, delta, params[[r]]$lam)
    cols <- (t0 + 1L):t1
    along <- C[cbind(as.integer(d[cols]) + delta + 1L, cols)]
    # mismatch: the squared distance for position, and 1 - correlation for shape
    m_along <- if (r == "position") -along else 1 - along
    m_all <- if (r == "position") -mean(C[, cols]) else 1 - mean(C[, cols])
    removed <- if (m_all > 0) 1 - mean(m_along) / m_all else 0
    out[[r]] <- list(delay = d, along = along, k = cols - 1L, score = mean(along), removed = removed, h = h)
  }
  out
}

# Scale a and level c of W(t) = a U(t - d(t)) + c, per dimension, by least squares over the time steps with a delay.
.scale_and_level <- function(U, W, d) {
  k <- which(is.finite(d))
  x <- U[k - as.integer(d[k]), , drop = FALSE]
  y <- W[k, , drop = FALSE]
  xc <- x - rep(colMeans(x), each = nrow(x))
  yc <- y - rep(colMeans(y), each = nrow(y))
  a <- colSums(xc * yc) / pmax(colSums(xc * xc), 1e-300)
  list(scale = unname(a), level = unname(colMeans(y) - a * colMeans(x)))
}

# A circular shift of a series by s time steps: row i of the result is row i - s of W, with wrap-around.
.roll <- function(W, s) {
  n <- nrow(W)
  W[((seq_len(n) - 1L - s) %% n) + 1L, , drop = FALSE]
}
