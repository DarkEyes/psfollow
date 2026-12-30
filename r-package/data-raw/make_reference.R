# Step 2 of 2 for the reference values of the tests. Reads the files of make_reference.py and writes
# tests/testthat/reference.rds. Run from the folder r-package:
#     Rscript data-raw/make_reference.R
dir <- "data-raw/reference_tmp"
man <- utils::read.delim(file.path(dir, "manifest.tsv"), header = FALSE, quote = "", stringsAsFactors = FALSE,
                         col.names = c("case", "name", "kind", "shape", "offset", "size"), colClasses = "character")
con <- file(file.path(dir, "values.bin"), "rb")
values <- readBin(con, what = "double", n = file.size(file.path(dir, "values.bin")) / 8, size = 8, endian = "little")
close(con)
ref <- list()
for (i in seq_len(nrow(man))) {
  m <- man[i, ]
  if (m$kind == "str") {
    v <- m$shape
  } else {
    v <- values[as.numeric(m$offset) / 8 + seq_len(as.numeric(m$size))]
    dims <- as.integer(strsplit(m$shape, "x")[[1]])
    if (length(dims) == 2L) v <- matrix(v, nrow = dims[1], ncol = dims[2], byrow = TRUE)   # the file is row-major
  }
  ref[[m$case]][[m$name]] <- v
}
attr(ref, "made_with") <- readLines(file.path(dir, "version.txt"))
saveRDS(ref, "tests/testthat/reference.rds", compress = "xz", version = 2)
cat("saved tests/testthat/reference.rds,", file.size("tests/testthat/reference.rds"), "bytes,", length(ref), "entries,",
    attr(ref, "made_with"), "\n")
