# The following relation of the mFLICA R package on windows of pairs, with the time per window.
# Called by time_mflica_r.py. Usage:
#   Rscript time_mflica_r.R <windows.csv> <out.csv>                      uses the installed package mFLICA
#   Rscript time_mflica_r.R <windows.csv> <out.csv> <folder mFLICA/R>    uses the R files of the package from a clone
# windows.csv has the columns pair, win, x1, x2, y1, y2 (one row per time step of each window). x is the leader.
args <- commandArgs(trailingOnly = TRUE)
if (length(args) >= 3) {
  source(file.path(args[3], "TSNANNearestNeighborPropagation.R"))
  source(file.path(args[3], "followingRelation.R"))
  version <- "R files"
} else {
  suppressPackageStartupMessages(library(mFLICA))
  version <- as.character(packageVersion("mFLICA"))
}
dat <- read.csv(args[1])
res <- list()
for (p in unique(dat$pair)) {
  dp <- dat[dat$pair == p, ]
  for (w in unique(dp$win)) {
    d <- dp[dp$win == w, ]
    X <- cbind(d$x1, d$x2)   # leader
    Y <- cbind(d$y1, d$y2)   # follower
    t0 <- proc.time()[3]
    out <- followingRelation(Y = Y, X = X)
    res[[length(res) + 1]] <- data.frame(pair = p, win = w, follVal = out$follVal, seconds = as.numeric(proc.time()[3] - t0))
  }
}
write.csv(do.call(rbind, res), args[2], row.names = FALSE)
cat(sprintf("mFLICA %s, %s\n", version, R.version.string))
