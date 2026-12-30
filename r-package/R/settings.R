#' The default block length and penalty of the two searches
#'
#' @description
#' `default_params()` returns the block length `h` and the penalty `lam` that [analyze()] uses by default, for
#' the position search and for the shape search. Change the returned list to give different values to the two
#' searches, and pass it to [analyze()] or to [population_gate()] as the argument `params`.
#'
#' @param delta is the maximum delay, in time steps. A whole number of at least 1. See [analyze()].
#' @param n is the number of time steps of the series. A whole number of at least 1, or `NULL`. The default is
#'   `NULL`. With `n`, the block length is at most a quarter of `n`. Without `n`, this limit is not applied.
#'
#' @return A list with the two elements `position` and `shape`. Each one is a list with two elements.
#'   \item{h}{The block length in time steps: `delta`, but at least 4 and, if `n` is given, at most a quarter
#'     of `n`.}
#'   \item{lam}{The penalty for each change of the delay by one time step: 1.}
#'
#' @seealso [analyze()]
#'
#' @examples
#' # The defaults for a maximum delay of 20 time steps and a series of 600 time steps
#' p <- default_params(delta = 20, n = 600)
#' p$position$h
#' p$position$lam
#'
#' # A longer block and a larger penalty for the shape search only
#' p$shape$h <- 40
#' p$shape$lam <- 3
#'
#' @export
default_params <- function(delta, n = NULL) {
  delta <- .whole(delta, "delta", 1L)
  h <- max(4L, delta)
  if (!is.null(n)) {
    n <- .whole(n, "n", 1L)
    h <- max(4L, min(h, n %/% 4L))
  }
  list(position = list(h = h, lam = 1), shape = list(h = h, lam = 1))
}

#' Average a time series to a rough resolution
#'
#' @description
#' `coarsen()` averages every `k` time steps of a series into one. It returns the series that [analyze()] uses
#' at the resolution level `k`.
#'
#' @param X is a time series: a numeric vector with one value per time step, or a numeric matrix with one row
#'   per time step and one column per dimension.
#' @param k is the number of time steps that are averaged into one. A whole number of at least 1. With
#'   `k = 1`, the series is returned as it is.
#'
#' @return The averaged series, in the form of `X`: a numeric vector, or a numeric matrix with the same number
#'   of columns. It has `length(X) %/% k` values, or `nrow(X) %/% k` rows. A rest at the end that does not fill
#'   a group of `k` time steps is dropped.
#'
#' @seealso The argument `resolution` of [analyze()].
#'
#' @examples
#' # Average every 3 time steps of a series of 10 time steps: the last time step is dropped
#' coarsen(1:10, 3)
#'
#' # A series with two dimensions
#' X <- cbind(1:6, 11:16)
#' coarsen(X, 2)
#'
#' @export
coarsen <- function(X, k) {
  k <- .whole(k, "k", 1L)
  vec <- is.null(dim(X))
  X <- .as_series(X, "X")
  if (k > 1L) {
    m <- nrow(X) %/% k
    D <- ncol(X)
    X <- matrix(colMeans(matrix(X[seq_len(m * k), , drop = FALSE], nrow = k)), nrow = m, ncol = D)
  }
  if (vec) as.numeric(X) else X
}
