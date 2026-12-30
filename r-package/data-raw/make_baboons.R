# Step 2 of 2 for the dataset `baboons`. Reads the binary files of make_baboons.py and writes data/baboons.rda.
# Run from the folder r-package:
#     Rscript data-raw/make_baboons.R
x <- readBin("data-raw/baboons_positions.bin", what = "double", n = 16 * 600 * 2, size = 8, endian = "little")
ids <- readBin("data-raw/baboons_ids.bin", what = "integer", n = 16, size = 4, endian = "little")
stopifnot(length(x) == 16 * 600 * 2, length(ids) == 16)
# the file is row-major with the shape (16, 600, 2): the last index runs fastest
positions <- aperm(array(x, dim = c(2, 600, 16)), c(3, 2, 1))
dimnames(positions) <- list(baboon = paste0("ID", ids), second = NULL, dimension = c("dim1", "dim2"))
baboons <- list(positions = positions, ids = ids)
save(baboons, file = "data/baboons.rda", compress = "xz", version = 2)
cat("saved data/baboons.rda,", file.size("data/baboons.rda"), "bytes\n")
