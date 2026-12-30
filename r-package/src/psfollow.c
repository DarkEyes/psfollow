/* R interface to the C core of PS-Follow.
 *
 * The core is the file core/ffr.c. It is an unchanged copy of psfollow/ffr.c of the Python package, so the
 * R package and the Python package compute the same score tables and the same delay path.
 *
 * The core asks for memory with malloc and calloc. In this file, these names point to the memory of R.
 * Hence, R stops with an error if memory runs out, and R frees the memory when the call returns.
 */
#include <R.h>
#include <Rinternals.h>
#include <R_ext/Rdynload.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>

static void *psf_malloc(size_t n)
{
    return (void *) R_alloc(n > 0 ? n : 1, 1);
}

static void *psf_calloc(size_t n, size_t size)
{
    size_t bytes = n * size;
    void *p = (void *) R_alloc(bytes > 0 ? bytes : 1, 1);
    memset(p, 0, bytes);
    return p;
}

static void psf_free(void *p)
{
    (void) p;                                   /* R frees the memory at the end of the call */
}

#define malloc(n) psf_malloc(n)
#define calloc(n, size) psf_calloc(n, size)
#define free(p) psf_free(p)
#include "core/ffr.c"
#undef malloc
#undef calloc
#undef free

/* The two score tables of a pair.
 * U and W hold the two series with one column per time step: D rows and T columns.
 * Returns a list: the position table and the shape table (2 * delta + 1 rows, T columns), the mean covariance
 * per delay and dimension (2 * delta + 1 rows, D columns), and the range [t0, t1) of time steps with a score,
 * counted from 0. */
SEXP C_two_tables(SEXP U, SEXP W, SEXP T_, SEXP D_, SEXP delta_, SEXP h_, SEXP sign)
{
    int T = Rf_asInteger(T_), D = Rf_asInteger(D_), dl = Rf_asInteger(delta_), h = Rf_asInteger(h_);
    if (T < 1 || D < 1 || dl < 1 || h < 1)
        Rf_error("internal error: the sizes of the score table are not valid");
    if (!Rf_isReal(U) || !Rf_isReal(W) || !Rf_isReal(sign))
        Rf_error("internal error: the series and the signs must be numbers of type double");
    if (XLENGTH(U) != (R_xlen_t) T * D || XLENGTH(W) != (R_xlen_t) T * D || XLENGTH(sign) != D)
        Rf_error("internal error: the series do not have T time steps and D dimensions");
    if ((double) T - 2.0 * dl - h + 1.0 < 1.0)
        Rf_error("internal error: the series is too short for this maximum delay and this block length");
    int nd = 2 * dl + 1, t0 = 0, t1 = 0;
    SEXP Cp = PROTECT(Rf_allocMatrix(REALSXP, nd, T));
    SEXP Cs = PROTECT(Rf_allocMatrix(REALSXP, nd, T));
    SEXP av = PROTECT(Rf_allocMatrix(REALSXP, nd, D));
    unsigned char *mask = (unsigned char *) R_alloc((size_t) T, 1);
    memset(mask, 1, (size_t) T);
    local_scores_two(REAL(U), REAL(W), T, D, dl, h, mask, REAL(sign), 0, REAL(Cp), REAL(Cs), REAL(av), &t0, &t1);
    SEXP out = PROTECT(Rf_allocVector(VECSXP, 5));
    SET_VECTOR_ELT(out, 0, Cp);
    SET_VECTOR_ELT(out, 1, Cs);
    SET_VECTOR_ELT(out, 2, av);
    SET_VECTOR_ELT(out, 3, Rf_ScalarInteger(t0));
    SET_VECTOR_ELT(out, 4, Rf_ScalarInteger(t1));
    UNPROTECT(4);
    return out;
}

/* The best delay path through a score table S (2 * delta + 1 rows, T columns) on the time steps [t0, t1).
 * Returns a list: the row index of the delay per time step (counted from 0), the value of the objective,
 * the sum of the scores along the path, and the number of changes of the delay. */
SEXP C_best_delay(SEXP S, SEXP t0_, SEXP t1_, SEXP lam_)
{
    if (!Rf_isReal(S) || !Rf_isMatrix(S))
        Rf_error("internal error: the score table must be a matrix of type double");
    int nd = Rf_nrows(S), T = Rf_ncols(S), t0 = Rf_asInteger(t0_), t1 = Rf_asInteger(t1_);
    double lam = Rf_asReal(lam_);
    if (nd < 1 || t0 < 0 || t1 > T || t1 <= t0)
        Rf_error("internal error: the range of time steps of the score table is not valid");
    if (!R_FINITE(lam) || lam < 0)
        Rf_error("internal error: the penalty must be a number of at least 0");
    SEXP path = PROTECT(Rf_allocVector(INTSXP, T));
    memset(INTEGER(path), 0, sizeof(int) * (size_t) T);
    double ss = 0.0;
    long nc = 0;
    double obj = viterbi(REAL(S), nd, t0, t1, lam, INTEGER(path), &ss, &nc);
    SEXP out = PROTECT(Rf_allocVector(VECSXP, 4));
    SET_VECTOR_ELT(out, 0, path);
    SET_VECTOR_ELT(out, 1, Rf_ScalarReal(obj));
    SET_VECTOR_ELT(out, 2, Rf_ScalarReal(ss));
    SET_VECTOR_ELT(out, 3, Rf_ScalarReal((double) nc));
    UNPROTECT(2);
    return out;
}

static const R_CallMethodDef CallEntries[] = {
    {"C_two_tables", (DL_FUNC) &C_two_tables, 7},
    {"C_best_delay", (DL_FUNC) &C_best_delay, 4},
    {NULL, NULL, 0}
};

void R_init_psfollow(DllInfo *dll)
{
    R_registerRoutines(dll, NULL, CallEntries, NULL, NULL);
    R_useDynamicSymbols(dll, FALSE);
}
