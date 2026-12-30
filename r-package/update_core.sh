#!/bin/sh
# Copies the C core of the Python package into the R package. Run from the folder r-package after a change of
# ../psfollow/ffr.c. The R package must always hold an unchanged copy.
cp ../psfollow/ffr.c src/core/ffr.c && cmp ../psfollow/ffr.c src/core/ffr.c && echo "src/core/ffr.c is identical to ../psfollow/ffr.c"
