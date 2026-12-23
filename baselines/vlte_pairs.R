# Baseline: Variable-Lag Transfer Entropy (VLTE) of the R package VLTimeCausality.
# Usage:  Rscript vlte_pairs.R <pairs.csv> <max_delay> <out.csv>
#   pairs.csv has the columns pair, x, y (one row per time step; x is the candidate leader, y the candidate follower).
# The call is the call of run_vl.R:  VLTransferEntropy(Y, X, maxLag)$XgCsY_trns, in both directions.
# If the package VLTimeCausality is installed, the script uses it. If not, it sources the R files of version 0.1.5
# in vlte_src/ (the same functions), which need only the packages dtw and RTransferEntropy.
args <- commandArgs(TRUE)
root <- local({
  a <- commandArgs(FALSE); f <- sub("^--file=", "", a[grep("^--file=", a)])
  if (length(f) > 0) dirname(normalizePath(f[1])) else getwd()
})
if (dir.exists("/home/claude/Rlib")) .libPaths(c("/home/claude/Rlib", .libPaths()))
if (requireNamespace("VLTimeCausality", quietly = TRUE)) {
  suppressPackageStartupMessages(library(VLTimeCausality)); src <- paste("VLTimeCausality", packageVersion("VLTimeCausality"))
} else {
  suppressPackageStartupMessages({ library(dtw); library(RTransferEntropy) })
  for (f in list.files(file.path(root, "vlte_src"), full.names = TRUE)) source(f)
  src <- "R files of VLTimeCausality 0.1.5"
}
d <- read.csv(args[1]); H <- as.integer(args[2])
one <- function(Y, X) {
  t0 <- proc.time()[["elapsed"]]
  r <- tryCatch(withCallingHandlers(VLTransferEntropy(Y = Y, X = X, maxLag = H),
                                    warning = function(w) invokeRestart("muffleWarning")), error = function(e) NULL)
  c(yes = if (is.null(r)) NA else as.integer(r$XgCsY_trns), ratio = if (is.null(r)) NA else r$TEratio,
    sec = proc.time()[["elapsed"]] - t0)
}
out <- do.call(rbind, lapply(unique(d$pair), function(p) {
  s <- d[d$pair == p, ]; set.seed(1)
  f <- one(s$y, s$x); r <- one(s$x, s$y)
  data.frame(pair = p, n = nrow(s), max_delay = H, fwd = f[["yes"]], ratio_fwd = f[["ratio"]], rev = r[["yes"]],
             ratio_rev = r[["ratio"]], seconds = f[["sec"]] + r[["sec"]])
}))
write.csv(out, args[3], row.names = FALSE)
cat("source:", src, "\n"); print(out)
