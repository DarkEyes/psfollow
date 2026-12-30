# Draws the figure of the R page of the project site: docs/figures/r_baboons.png.
# Needs the R package psfollow (see r-package/README.md). Run from any folder:
#     Rscript docs/page_source/make_r_figures.R
library(psfollow)

args <- commandArgs(trailingOnly = FALSE)
here <- dirname(normalizePath(sub("^--file=", "", args[grep("^--file=", args)])))
out <- file.path(here, "..", "figures", "r_baboons.png")

U <- baboons$positions[which(baboons$ids == 1), , ]
W <- baboons$positions[which(baboons$ids == 6), , ]
set.seed(1)
res <- analyze(U, W, delta = 45, distance_test = TRUE)

lead <- "#1b5cab"; follow <- "#b0470f"; ink <- "#16202b"; soft <- "#4a5665"; rule <- "#d5dbe2"
steps <- 150:400
png(out, width = 1500, height = 980, res = 190)
op <- par(mfrow = c(2, 1), mar = c(0.6, 4.3, 0.8, 0.8), oma = c(3.2, 0, 0, 0), mgp = c(2.5, 0.7, 0), las = 1,
          col.axis = soft, col.lab = ink, fg = rule, cex.axis = 0.85, cex.lab = 0.95, family = "sans")
# the two series
yr <- range(U[steps, 1], W[steps, 1])
plot(steps, U[steps, 1], type = "n", ylim = yr + c(-0.04, 0.12) * diff(yr), xaxt = "n", xlab = "",
     ylab = "Position, first dimension", bty = "l")
rect(200, par("usr")[3], 300, par("usr")[4], col = "#f2f5f8", border = NA)
lines(steps, U[steps, 1], col = lead, lwd = 2.4)
lines(steps, W[steps, 1], col = follow, lwd = 2.4)
text(322, U[322, 1] + 22, "Baboon ID 1", col = lead, adj = c(1, 0), cex = 0.9, font = 2)
text(338, W[338, 1] - 24, "Baboon ID 6", col = follow, adj = c(0, 1), cex = 0.9, font = 2)
text(250, par("usr")[4] - 0.06 * diff(par("usr")[3:4]), "seconds 200 to 300", col = soft, cex = 0.8)
box(bty = "l", col = rule)
# the lag that analyze() reports
plot(steps, res$delay[steps], type = "n", ylim = c(0, 50), xlab = "", ylab = "Reported lag (seconds)", bty = "l")
rect(200, par("usr")[3], 300, par("usr")[4], col = "#f2f5f8", border = NA)
abline(h = 45, col = follow, lty = 2, lwd = 1.2)
text(152, 47.3, "maximum lag, delta = 45", col = follow, adj = c(0, 0.5), cex = 0.8)
lines(steps, res$delay[steps], type = "s", col = ink, lwd = 2.4)
box(bty = "l", col = rule)
mtext("Time (seconds)", side = 1, outer = TRUE, line = 1.9, cex = 0.95, col = ink)
par(op)
invisible(dev.off())
cat("written", normalizePath(out), "\n")
cat("lag in the seconds 200 to 300: median", median(res$delay[200:300], na.rm = TRUE), "| range of the plot:",
    range(res$delay[steps], na.rm = TRUE), "\n")
