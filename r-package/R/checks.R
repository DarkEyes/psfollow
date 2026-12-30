# Checks of the inputs. Each check stops with an error in plain words.

.show <- function(x) paste(utils::capture.output(dput(x)), collapse = "")

# x as an integer, or an error.
.whole <- function(x, name, low) {
  ok <- is.numeric(x) && length(x) == 1L && is.finite(x) && x == round(x) && abs(x) < .Machine$integer.max
  if (!ok || x < low) {
    stop(sprintf("%s = %s is not valid: %s must be a whole number of at least %d", name, .show(x), name, low),
         call. = FALSE)
  }
  as.integer(x)
}

# A series as a numeric matrix with one row per time step and one column per dimension.
.as_series <- function(X, name) {
  if (is.data.frame(X)) X <- as.matrix(X)
  if (!is.numeric(X) || length(dim(X)) > 2L) {
    stop(sprintf("%s must be a numeric vector with one value per time step, or a numeric matrix with one row per time step and one column per dimension",
                 name), call. = FALSE)
  }
  if (is.null(dim(X))) X <- matrix(as.numeric(X), ncol = 1L)
  X <- unname(X)
  storage.mode(X) <- "double"
  attr(X, "tsp") <- NULL
  attr(X, "class") <- NULL
  X
}

# The two series of a pair, checked.
.check_series <- function(U, W) {
  U <- .as_series(U, "U")
  W <- .as_series(W, "W")
  if (nrow(U) != nrow(W)) {
    stop(sprintf("U has %d time steps and W has %d: the two series need the same number of time steps",
                 nrow(U), nrow(W)), call. = FALSE)
  }
  if (ncol(U) != ncol(W)) {
    stop(sprintf("U has %d dimensions and W has %d: the two series need the same number of dimensions",
                 ncol(U), ncol(W)), call. = FALSE)
  }
  if (!all(is.finite(U)) || !all(is.finite(W))) {
    stop("U or W has a missing or an infinite value: fill or remove these time steps before the call", call. = FALSE)
  }
  list(U = U, W = W)
}

.check_params <- function(params) {
  ok <- is.list(params) && all(.RELATIONS %in% names(params))
  if (ok) {
    for (r in .RELATIONS) {
      p <- params[[r]]
      ok <- ok && is.list(p) && all(c("h", "lam") %in% names(p)) &&
        is.numeric(p$h) && length(p$h) == 1L && is.finite(p$h) && p$h == round(p$h) && p$h >= 1 &&
        is.numeric(p$lam) && length(p$lam) == 1L && is.finite(p$lam) && p$lam >= 0
    }
  }
  if (!ok) {
    stop("params is not valid: it must have the form that default_params() returns, a list with the elements position and shape, each a list with a whole number h of at least 1 and a number lam of at least 0",
         call. = FALSE)
  }
  lapply(params[.RELATIONS], function(p) list(h = as.integer(p$h), lam = as.numeric(p$lam)))
}

# h and lambda of the two searches: the fixed values, unless the user gives h, lam, or params.
.settings <- function(delta, n, h, lam, params) {
  if (!is.null(params)) {
    if (!is.null(h) || !is.null(lam)) stop("give h and lam, or give params, but not both", call. = FALSE)
    return(.check_params(params))
  }
  p <- default_params(delta, n)
  if (!is.null(h)) {
    h <- .whole(h, "h", 4L)
    most <- max(4L, n %/% 4L)
    if (h > most) {
      stop(sprintf("h = %d is too long for a series of %d time steps: h can be at most a quarter of the length, which is %d",
                   h, n, most), call. = FALSE)
    }
    for (r in .RELATIONS) p[[r]]$h <- h
  }
  if (!is.null(lam)) {
    if (!(is.numeric(lam) && length(lam) == 1L && is.finite(lam) && lam >= 0)) {
      stop(sprintf("lam = %s is not valid: lam must be a number of at least 0", .show(lam)), call. = FALSE)
    }
    for (r in .RELATIONS) p[[r]]$lam <- as.numeric(lam)
  }
  p
}

# TRUE if every score table has a time step with a delay and a window of each search can vote.
# A table with the block length h gives a delay on the time steps from delta + h %/% 2 to n - delta - (h - h %/% 2),
# counted from 0, and a window votes only if at least half of its time steps have a delay.
.can_report <- function(n, delta, p, win, shift, with_signs = TRUE) {
  hs <- vapply(.RELATIONS, function(r) p[[r]]$h, integer(1))
  if (with_signs) hs <- c(hs, max(4L, delta))
  if (min(n - 2 * delta - hs + 1) < 1) return(FALSE)
  starts <- seq.int(0, max(1, n - win + 1) - 1, by = shift)
  for (r in .RELATIONS) {
    h <- p[[r]]$h
    t0 <- delta + h %/% 2L
    t1 <- n - delta - (h - h %/% 2L) + 1L
    have <- pmin(starts + win, t1) - pmax(starts, t0)
    if (max(have) < max(1, min(win, n) %/% 2)) return(FALSE)
  }
  TRUE
}

# The largest maximum delay below delta with which the series can give a report, or 0.
.largest_delta <- function(n, delta, h, lam, params, win, shift, with_signs) {
  ok <- function(d) {
    p <- tryCatch(.settings(d, n, h, lam, params), error = function(e) NULL)
    if (is.null(p)) return(FALSE)
    .can_report(n, d, p, if (is.null(win)) 10L * d else win, if (is.null(shift)) d else shift, with_signs)
  }
  lo <- 0L
  hi <- min(delta, n) - 1L                 # ok(d) can only turn from TRUE to FALSE as d grows
  while (lo < hi) {
    mid <- (lo + hi + 1L) %/% 2L
    if (mid >= 1L && ok(mid)) lo <- mid else hi <- mid - 1L
  }
  lo
}

# The level alpha of the test and the number K of shifted copies of W.
# The defaults are alpha = 0.05 and K = 19. If the user gives alpha, then K is the smallest number of shifted copies
# with 1 / (K + 1) <= alpha, so that a search passes only if the pair matches better than all K copies.
.level <- function(alpha, K) {
  if (!is.null(alpha) && !is.null(K)) {
    stop("give alpha or K, but not both: with alpha, the number of shifted copies follows from alpha", call. = FALSE)
  }
  if (is.null(alpha)) {
    if (is.null(K)) return(list(alpha = 0.05, K = 19L))
    K <- .whole(K, "K", 1L)
    if (1 / (K + 1) > 0.05 + 1e-12) {
      stop(sprintf("K = %d is too small for the level 0.05: the smallest p-value would be %.3g, so no search could pass its test. K must be at least 19. For another level, give alpha in place of K",
                   K, 1 / (K + 1)), call. = FALSE)
    }
    return(list(alpha = 0.05, K = K))
  }
  if (!(is.numeric(alpha) && length(alpha) == 1L && is.finite(alpha) && alpha > 0 && alpha < 1)) {
    stop(sprintf("alpha = %s is not valid: alpha must be a number above 0 and below 1", .show(alpha)), call. = FALSE)
  }
  list(alpha = as.numeric(alpha), K = max(1L, as.integer(ceiling(1 / alpha - 1e-9)) - 1L))
}

.check_resolution <- function(resolution, delta, params) {
  ok <- is.numeric(resolution) && length(resolution) == 1L && is.finite(resolution) &&
    resolution == round(resolution) && resolution >= 1
  if (!ok) stop("resolution must be a whole number of at least 1", call. = FALSE)
  resolution <- as.integer(resolution)
  if (resolution > 1L && delta %/% resolution < 1L) {
    stop(sprintf("resolution = %d is larger than delta = %d: at this resolution, no delay within delta is left",
                 resolution, delta), call. = FALSE)
  }
  if (resolution > 1L && !is.null(params)) {
    stop("with resolution > 1, leave params as NULL: the fixed values are then set for the averaged series",
         call. = FALSE)
  }
  resolution
}

.check_gate <- function(gate) {
  if (is.null(gate)) return(NULL)
  ok <- is.list(gate) && all(.RELATIONS %in% names(gate))
  if (ok) {
    for (r in .RELATIONS) {
      on <- gate[[r]]$on
      ok <- ok && is.logical(on) && length(on) == 1L && !is.na(on)
    }
  }
  if (!ok) {
    stop("gate is not valid: it must be the result of population_gate(), a list with the elements position and shape, each with the element on (TRUE or FALSE)",
         call. = FALSE)
  }
  gate
}

.check_signs <- function(signs, D) {
  if (is.null(signs)) return(NULL)
  if (!(is.numeric(signs) && length(signs) == D && all(signs %in% c(-1, 1)))) {
    stop(sprintf("signs is not valid: it must have one value per dimension (%d here), and each value must be 1 or -1",
                 D), call. = FALSE)
  }
  as.numeric(signs)
}

# An array per averaged time step, repeated back to the n original time steps. The rest at the end gets `fill`.
.to_time_steps <- function(x, n, resolution, fill) {
  out <- rep(fill, n)
  y <- rep(x, each = resolution)
  out[seq_along(y)] <- y
  out
}
