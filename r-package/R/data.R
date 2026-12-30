#' One event of group movement of 16 wild baboons
#'
#' @description
#' The positions of 16 wild baboons during one event of group movement, with one position per second for 600
#' seconds. The data come from the study of Strandburg-Peshkin, Farine, Couzin, and
#' Crofoot (2015). If you use the data, then please cite this study.
#'
#' @details
#' A missing position takes the previous position of the same baboon. The mean position of the group at each
#' second is subtracted, so the positions are relative to the center of the group.
#'
#' Known answer from an earlier analysis (Amornbunchornvej et al., 2018, Figure 6): the other baboons follow
#' the baboon ID 3 in the seconds 1 to 100, and the other baboons follow the baboon ID 1 in the seconds 200 to
#' 300. A maximum delay of 9 seconds was used there.
#'
#' @format A list with two elements.
#' \describe{
#'   \item{positions}{A numeric array with the dimensions 16, 600, and 2: 16 baboons, 600 seconds, and positions
#'     in two dimensions. `positions[i, , ]` is the series of the baboon in row `i`, as a matrix with
#'     one row per second and one column per dimension, which is the form that [analyze()] takes.}
#'   \item{ids}{An integer vector with the 16 identity numbers of the baboons, in the order of the rows of
#'     `positions`. `which(baboons$ids == 1)` gives the row of the baboon ID 1.}
#' }
#'
#' @source
#' Strandburg-Peshkin, A., Farine, D. R., Couzin, I. D., and Crofoot, M. C. (2015). Shared decision-making drives
#' collective movement in wild baboons. Science 348(6241), 1358-1361. \doi{10.1126/science.aaa5099}
#'
#' @references
#' Chainarong Amornbunchornvej, Ivan Brugere, Ariana Strandburg-Peshkin, Damien Farine, Margaret Crofoot, and
#' Tanya Berger-Wolf (2018). Coordination Event Detection and Initiator Identification in Time Series Data. ACM
#' Transactions on Knowledge Discovery from Data 12(5). \doi{10.1145/3201406}
#'
#' @examples
#' # The series of the baboon ID 1 and of the baboon ID 6
#' U <- baboons$positions[which(baboons$ids == 1), , ]
#' W <- baboons$positions[which(baboons$ids == 6), , ]
#' dim(U)
#'
#' # The first dimension of both positions in the seconds 200 to 300
#' matplot(200:300, cbind(U[200:300, 1], W[200:300, 1]), type = "l", lty = 1,
#'         xlab = "Time (seconds)", ylab = "Position, first dimension")
#' legend("topleft", legend = c("ID 1", "ID 6"), col = 1:2, lty = 1)
"baboons"
