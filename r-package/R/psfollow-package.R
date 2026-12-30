#' psfollow: Inferring Who Follows Whom in Time Series from Position and Shape
#'
#' @description
#' PS-Follow (Position and Shape Following) infers who follows whom in a pair of time series, with what delay,
#' and in which sense.
#'
#' * **Following in position.** The follower takes the same values as the leader after a delay.
#' * **Following in shape.** The follower repeats the pattern of the leader after a delay, with another scale or
#'   another level. A negative scale is a mirrored follower.
#'
#' The user sets one value, the maximum delay `delta`. The package supports time series with several dimensions.
#'
#' @section Functions:
#' * [analyze()] runs PS-Follow on one pair. It returns the direction, the delay per time step, the kind of
#'   following, and a p-value for each of the two searches.
#' * [population_gate()] decides once for a dataset with many pairs which search is used.
#' * [default_params()] returns the default block length and penalty.
#' * [coarsen()] averages a series to a rough resolution.
#' * [baboons] is an example dataset.
#'
#' @section The Python package:
#' The Python package `psfollow` has the same functions. Both packages use the same C code for the score tables
#' and for the search. The paper calls the delay "lag".
#'
#' @references
#' Chainarong Amornbunchornvej (2026). PS-Follow: Inferring Who Follows Whom in Time Series from Position and
#' Shape. alphaXiv. \doi{10.83249/bxen-ba81}
#'
#' @keywords internal
#' @useDynLib psfollow, .registration = TRUE
"_PACKAGE"
