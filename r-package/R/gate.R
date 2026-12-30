#' Decide once for a dataset which search is used
#'
#' @description
#' If many pairs come from one dataset, then `population_gate()` runs the test of each search on a sample of
#' pairs and decides once for the whole dataset. We call this decision the gate. A search is on if it passes
#' its test on more than half of the sampled pairs. Pass the result to [analyze()] as the argument `gate`.
#' Then, [analyze()] runs no test for a pair, so it is faster.
#'
#' @details
#' The gate rests on one assumption: the pairs of one dataset come from the same process. Choose the sampled
#' pairs at random and without labels, so that the gate does not use the answer. Give the same `delta`, `h`,
#' `lam`, `params`, and `resolution` to `population_gate()` and to [analyze()]. The level `alpha` and the number `K`
#' of shifted copies are used by `population_gate()` only, since [analyze()] runs no test with a gate.
#'
#' The test shifts one series in time at random. Call [set.seed()] before `population_gate()` to get the same
#' gate again.
#'
#' @param pairs is a list of pairs of time series. Each pair is a list with two elements, the series `U` and
#'   the series `W`, in the form that [analyze()] takes. All pairs need the same `delta`. About 20 pairs are
#'   enough in our experiments.
#' @param signs_list is an optional list with one vector of signs per pair, in the form of the argument `signs`
#'   of [analyze()]. The default is `NULL`. Then, the signs are inferred for each pair.
#' @inheritParams analyze
#'
#' @return A list with the two elements `position` and `shape`. Each one is a list with two elements.
#'   \item{pass_rate}{The share of the sampled pairs on which the search passes its test, with a p-value of at
#'     most `alpha`. A number from 0 to 1.}
#'   \item{on}{`TRUE` if `pass_rate` is above 0.5. Then, the search is used for every pair of the dataset.}
#'
#' @references
#' Chainarong Amornbunchornvej (2026). PS-Follow: Inferring Who Follows Whom in Time Series from Position and
#' Shape. alphaXiv. \doi{10.83249/bxen-ba81}
#'
#' @seealso [analyze()]
#'
#' @examples
#' # The baboon data: 16 baboons, 600 seconds, positions in two dimensions
#' S <- baboons$positions
#'
#' # The gate from 6 random pairs of baboons, with no label
#' # (a larger sample, such as 20 pairs, gives a steadier gate)
#' set.seed(2)
#' sampled <- lapply(1:6, function(i) sample(dim(S)[1], 2))
#' pairs <- lapply(sampled, function(ij) list(S[ij[1], , ], S[ij[2], , ]))
#' gate <- population_gate(pairs, delta = 45)
#' gate$position
#' gate$shape
#'
#' # Which baboons follow the baboon ID 1 in the seconds 200 to 300?
#' leader <- which(baboons$ids == 1)
#' follows <- sapply(setdiff(seq_along(baboons$ids), leader), function(j) {
#'   res <- analyze(S[leader, , ], S[j, , ], delta = 45, gate = gate)
#'   mean(res$windows$direction[200:300] > 0) >= 0.5
#' })
#' sum(follows)
#'
#' @export
population_gate <- function(pairs, delta, params = NULL, signs_list = NULL, K = NULL, resolution = 1,
                            h = NULL, lam = NULL, alpha = NULL) {
  .gate(pairs, delta, params, signs_list, K, resolution, h, lam, alpha)
}

# The work of population_gate(). `shifts` is a list with the circular shifts of the test for each pair, and it
# is used by the tests of the package only.
.gate <- function(pairs, delta, params, signs_list, K, resolution, h, lam, alpha = NULL, shifts = NULL) {
  if (!is.list(pairs) || length(pairs) < 1L ||
      !all(vapply(pairs, function(p) is.list(p) && length(p) == 2L, logical(1)))) {
    stop("pairs must be a list of pairs, and each pair must be a list with two series, U and W", call. = FALSE)
  }
  if (!is.null(signs_list) && !(is.list(signs_list) && length(signs_list) == length(pairs))) {
    stop("signs_list must be a list with one vector of signs per pair", call. = FALSE)
  }
  delta <- .whole(delta, "delta", 1L)
  level <- .level(alpha, K)
  resolution <- .check_resolution(resolution, delta, params)
  passed <- c(position = 0, shape = 0)
  for (i in seq_along(pairs)) {
    pair <- .check_series(pairs[[i]][[1L]], pairs[[i]][[2L]])
    signs <- .check_signs(if (is.null(signs_list)) NULL else signs_list[[i]], ncol(pair$U))
    res <- .analyze(pair$U, pair$W, delta, level$K, params, signs, 0.5, NULL, NULL, FALSE, NULL, resolution, h, lam,
                    level$alpha, shifts = if (is.null(shifts)) NULL else shifts[[i]])
    for (r in .RELATIONS) passed[r] <- passed[r] + (res[[r]]$p_value <= level$alpha + 1e-12)
  }
  out <- lapply(.RELATIONS, function(r) {
    rate <- passed[[r]] / length(pairs)
    list(pass_rate = rate, on = rate > 0.5)
  })
  names(out) <- .RELATIONS
  out
}
