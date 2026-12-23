# VLTE (Variable-Lag Transfer Entropy) on all pairs with one dimension: the simulated pairs, CAMELS, and the three real pairs.
#
# How to run. In R or RStudio:   source("<path to psfollow>/experiments/run_vlte_all.R")
# Or from a terminal:            Rscript run_vlte_all.R
# No path needs editing. The script finds its own folder.
#
# The run can be stopped at any time and started again. It skips the pairs that are in the result files.
# Order: (1) simulated pairs, (2) gas furnace and Potomac, (3) CAMELS, (4) Yellowstone.
# Yellowstone comes last, since VLTE builds a matrix of 20,544 by 20,544 cells for it and may run out of memory.
#
# Method: VLTransferEntropy(Y, X, maxLag)$XgCsY_trns of the package VLTimeCausality, in both directions, as in run_vl.R.
# Call per pair (our rule):
#   y follows x (direction 1)    if VLTE says "x causes y" and does not say "y causes x"
#   x follows y (direction -1)   the reverse
#   both                         the direction with the larger transfer entropy ratio. With equal ratios: none (0).
#
# Reads   ../data/simulation, ../data/camels, ../data/furnace.csv.gz, ../data/potomac.csv.gz, ../data/yellowstone_usgs_2019.txt
# Writes  ../results/results_vlte_sim.csv    one row per simulated pair (rows are added to the file that is there)
#         ../results/results_vlte_real.csv   one row per real pair
#         ../results/vlte_session.txt        R version and package versions
# Optional, for a short test: Sys.setenv(VLTE_PARTS = "real", VLTE_LIMIT = "2") before source(). Parts: sim, real, camels, yellowstone.

root <- local({
  a <- commandArgs(FALSE)
  f <- sub("^--file=", "", a[grep("^--file=", a)])
  if (length(f) > 0) return(dirname(normalizePath(f[1])))
  for (i in rev(seq_len(sys.nframe()))) {
    o <- sys.frame(i)$ofile
    if (!is.null(o)) return(dirname(normalizePath(o)))
  }
  getwd()
})
DATA <- file.path(root, "..", "data")
OUT <- file.path(root, "..", "results")
dir.create(OUT, showWarnings = FALSE)
if (dir.exists("/home/claude/Rlib")) .libPaths(c("/home/claude/Rlib", .libPaths()))

if (!requireNamespace("VLTimeCausality", quietly = TRUE))
  try(suppressWarnings(install.packages("VLTimeCausality", repos = "https://cloud.r-project.org")), silent = TRUE)
if (requireNamespace("VLTimeCausality", quietly = TRUE)) {
  suppressPackageStartupMessages(library(VLTimeCausality))
  src <- paste("VLTimeCausality", as.character(utils::packageVersion("VLTimeCausality")))
} else {
  suppressPackageStartupMessages({ library(dtw); library(RTransferEntropy) })
  for (f in list.files(file.path(root, "..", "baselines", "vlte_src"), full.names = TRUE)) source(f)
  src <- "R files of VLTimeCausality 0.1.5 in vlte_src/"
}
writeLines(c(R.version.string, src, paste("dtw", as.character(utils::packageVersion("dtw"))),
             paste("RTransferEntropy", as.character(utils::packageVersion("RTransferEntropy")))), file.path(OUT, "vlte_session.txt"))
cat("VLTE from:", src, "\n")

parts <- strsplit(Sys.getenv("VLTE_PARTS", "sim,real,camels,yellowstone"), ",")[[1]]
limit <- as.integer(Sys.getenv("VLTE_LIMIT", "0"))
count <- 0
stop_now <- function() limit > 0 && count >= limit

# One question "does X cause Y?". Returns the answer (1, 0, or NA on an error), the ratio, the seconds, and the error text.
ask <- function(Y, X, H) {
  t0 <- proc.time()[["elapsed"]]
  err <- ""
  r <- tryCatch(withCallingHandlers(VLTransferEntropy(Y = Y, X = X, maxLag = H), warning = function(w) invokeRestart("muffleWarning")),
                error = function(e) { err <<- conditionMessage(e); NULL })
  list(yes = if (is.null(r)) NA else as.integer(isTRUE(r$XgCsY_trns)), ratio = if (is.null(r)) NA else r$TEratio,
       sec = proc.time()[["elapsed"]] - t0, err = err)
}
decide <- function(f, r, rf, rr) {
  if (is.na(f) || is.na(r)) return(NA)
  if (f == 0 && r == 0) return(0)
  if (f != r) return(if (f == 1) 1 else -1)
  if (is.na(rf) || is.na(rr)) return(0)
  if (rf > rr * (1 + 1e-9)) 1 else if (rr > rf * (1 + 1e-9)) -1 else 0
}
# x is the candidate leader, and y is the candidate follower.
one_pair <- function(x, y, H) {
  set.seed(1)
  f <- ask(y, x, H); r <- ask(x, y, H)
  list(fwd = f$yes, rev = r$yes, ratio_fwd = f$ratio, ratio_rev = r$ratio, direction = decide(f$yes, r$yes, f$ratio, r$ratio),
       seconds = round(f$sec + r$sec, 2), note = paste0(f$err, r$err))
}
add_row <- function(path, row) {
  write.table(as.data.frame(row, stringsAsFactors = FALSE), path, append = file.exists(path), sep = ",", qmethod = "double",
              col.names = !file.exists(path), row.names = FALSE)
}
done_keys <- function(path, cols) {
  if (!file.exists(path)) return(character(0))
  d <- read.csv(path, stringsAsFactors = FALSE, colClasses = "character")
  do.call(paste, c(d[cols], sep = "|"))
}

# ---------------------------------------------------------------- (1) simulated pairs
if ("sim" %in% parts) {
  out <- file.path(OUT, "results_vlte_sim.csv")
  man <- read.csv(file.path(DATA, "simulation", "manifest.csv"), stringsAsFactors = FALSE)
  man <- man[startsWith(man$file, "table1_"), ]
  done <- done_keys(out, c("file", "pair"))
  order_pairs <- sprintf("test_%02d", as.vector(t(outer(0:19, c(0, 20, 40), "+"))))   # 0, 20, 40, 1, 21, 41, ...: spread over the noise levels
  todo <- sum(!(as.vector(outer(man$file, order_pairs, paste, sep = "|")) %in% done))
  cat("Simulated pairs:", length(done), "done,", todo, "to do\n")
  if (todo > 0) {
    cache <- list()
    for (p in order_pairs) for (i in seq_len(nrow(man))) {
      if (stop_now()) break
      f <- man$file[i]
      if (paste(f, p, sep = "|") %in% done) next
      if (is.null(cache[[f]])) {
        d <- read.csv(file.path(DATA, "simulation", f), stringsAsFactors = FALSE)
        cache[[f]] <- split(d[d$role == "test", c("x", "y")], d$pair[d$role == "test"])
      }
      s <- cache[[f]][[p]]
      r <- one_pair(s$x, s$y, man$delta[i])
      add_row(out, list(file = f, case = man$case[i], true_direction = man$true_direction[i], pair = p, vlte_fwd = r$fwd, vlte_rev = r$rev,
                        ratio_fwd = r$ratio_fwd, ratio_rev = r$ratio_rev, direction = r$direction, seconds = r$seconds))
      count <- count + 1; todo <- todo - 1
      cat(sprintf("  %-26s %s  direction %s  %.0f s  (%d left)\n", man$case[i], p, format(r$direction), r$seconds, todo))
    }
  }
}

# ---------------------------------------------------------------- real pairs
real_out <- file.path(OUT, "results_vlte_real.csv")
real_pair <- function(name, set, truth, H, loader) {
  if (stop_now() || name %in% done_keys(real_out, "pair")) return(invisible())
  xy <- loader()
  r <- one_pair(xy$x, xy$y, H)
  add_row(real_out, list(pair = name, set = set, true_direction = truth, delta = H, n = length(xy$x), vlte_fwd = r$fwd, vlte_rev = r$rev,
                         ratio_fwd = r$ratio_fwd, ratio_rev = r$ratio_rev, direction = r$direction, seconds = r$seconds, note = r$note))
  count <<- count + 1
  cat(sprintf("  %-28s direction %s  %.0f s  %s\n", name, format(r$direction), r$seconds, r$note))
}
load_xy <- function(path) read.csv(path, stringsAsFactors = FALSE)[, c("x", "y")]
# The same steps as in run_real_shape.py: a grid of 15 minutes, and missing readings filled by linear interpolation.
load_yellowstone <- function() {
  L <- readLines(file.path(DATA, "yellowstone_usgs_2019.txt"))
  L <- strsplit(L[startsWith(L, "USGS\t")], "\t", fixed = TRUE)
  L <- L[vapply(L, length, 1L) >= 5]
  site <- vapply(L, `[`, "", 2); when <- vapply(L, `[`, "", 3); val <- suppressWarnings(as.numeric(vapply(L, `[`, "", 5)))
  t0 <- as.POSIXct("2019-04-01 00:00", tz = "UTC")
  n <- as.integer(difftime(as.POSIXct("2019-11-01 00:00", tz = "UTC"), t0, units = "mins")) / 15
  k <- as.integer(round(as.numeric(difftime(as.POSIXct(when, format = "%Y-%m-%d %H:%M", tz = "UTC"), t0, units = "mins")) / 15)) + 1
  series <- function(s) {
    v <- rep(NA_real_, n); ok <- site == s & !is.na(val) & k >= 1 & k <= n
    v[k[ok]] <- val[ok]
    idx <- which(!is.na(v))
    approx(idx, v[idx], xout = seq_len(n), rule = 2)$y
  }
  list(x = series("06191500"), y = series("06192500"))
}

if ("real" %in% parts) {
  cat("Real pairs: gas furnace and Potomac\n")
  real_pair("furnace", "single", "y follows x", 6, function() load_xy(file.path(DATA, "furnace.csv.gz")))
  real_pair("potomac", "single", "y follows x", 48, function() load_xy(file.path(DATA, "potomac.csv.gz")))
}
if ("camels" %in% parts) {
  files <- sort(list.files(file.path(DATA, "camels"), pattern = "^camels.*_.*\\.csv\\.gz$"))
  ids <- sub("\\.csv\\.gz$", "", files)
  left <- sum(!(ids %in% done_keys(real_out, "pair")))
  cat("CAMELS:", length(ids) - left, "done,", left, "to do\n")
  for (j in seq_along(ids)) {
    if (stop_now()) break
    kind <- strsplit(ids[j], "_")[[1]][2]
    real_pair(ids[j], "camels", if (kind == "observed") "y follows x" else "none", 45, function() load_xy(file.path(DATA, "camels", files[j])))
  }
}
if ("yellowstone" %in% parts && !stop_now()) {
  cat("Yellowstone: 20,544 steps. This pair needs several GB of memory. If R cannot get the memory, the row says so.\n")
  real_pair("yellowstone", "single", "y follows x", 96, load_yellowstone)
}
cat("Finished this run.", count, "pairs added. Result files are in", normalizePath(OUT), "\n")
