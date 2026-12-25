/* AC, the aligned correlation method of Gupta and Chatterjee (2026), "Novel Aligned Correlation Method to Estimate
   Lead-Lag Relationship Between Time Series", Journal of Forecasting 45, 1052-1068. Our own code, written from the
   paper (its Section 3 and its Figures 4 and 5). See ac.py for the points that the paper does not state.

   ac_path: the best alignment path for one window size k (Figure 4 of the paper).
     x, y      the two series, length n
     k         half of the window; the paper sets psi = k
     p, q      output: the path as time stamps from 1 to n, in time order; room for 2 n entries
     score     output: 2 (1 - correlation of the returns along the path), the value that chooses k (Figure 5)
   returns the length of the path, or -1 if the memory is not enough. */
#include <math.h>
#include <stdlib.h>

static double cr_value(double s, double a, double b)
{
    if (a <= 0.0 || b <= 0.0) return 2.0;          /* a flat segment: correlation 0 (not stated in the paper) */
    return 2.0 * (1.0 - s / (sqrt(a) * sqrt(b)));
}

long ac_path(const double *x, const double *y, long n, long k, long *p, long *q, double *score)
{
    long psi = k, i, j, h, m = n + 2 * k + 2;
    double *rx = calloc(m, sizeof(double)), *ry = calloc(m, sizeof(double));   /* returns, with zeros on both sides */
    double *ax = calloc(n + 2, sizeof(double)), *ay = calloc(n + 2, sizeof(double));
    double *sp = calloc(n + 2, sizeof(double)), *sc = calloc(n + 2, sizeof(double));
    double *D = malloc((size_t)(n + 1) * (size_t)(n + 1) * sizeof(double));
    if (!rx || !ry || !ax || !ay || !sp || !sc || !D) { free(rx); free(ry); free(ax); free(ay); free(sp); free(sc); free(D); return -1; }
#define RX(t) rx[(t) + k]                          /* valid for t from -k to n + k + 1 */
#define RY(t) ry[(t) + k]
#define DD(a, b) D[(size_t)(a) * (size_t)(n + 1) + (size_t)(b)]
    for (i = 1; i <= n - 1; i++) { RX(i) = x[i] - x[i - 1]; RY(i) = y[i] - y[i - 1]; }      /* rx_i = x_(i+1) - x_i */
    for (i = 1; i <= n; i++) {                     /* sums of squares of the segments around i */
        double a = 0.0, b = 0.0;
        for (h = -k; h <= k; h++) { a += RX(i + h) * RX(i + h); b += RY(i + h) * RY(i + h); }
        ax[i] = a; ay[i] = b;
    }
    const double INF = 1e300;
    for (i = 0; i <= n; i++) for (j = 0; j <= n; j++) DD(i, j) = INF;
    /* first row and first column: free start within psi, then the sums of CR (Figure 4) */
    for (i = 1; i <= n; i++) {
        double s1 = 0.0, s2 = 0.0;
        for (h = -k; h <= k; h++) { s1 += RX(i + h) * RY(1 + h); s2 += RX(1 + h) * RY(i + h); }
        if (i <= psi) { DD(i, 1) = 0.0; DD(1, i) = 0.0; }
        else { DD(i, 1) = cr_value(s1, ax[i], ay[1]) + DD(i - 1, 1); DD(1, i) = cr_value(s2, ax[1], ay[i]) + DD(1, i - 1); }
    }
    /* cross sums S(i, j) = sum over h of rx_(i+h) ry_(j+h), row by row along the diagonals */
    for (j = 1; j <= n; j++) { double s = 0.0; for (h = -k; h <= k; h++) s += RX(1 + h) * RY(j + h); sp[j] = s; }
    for (i = 2; i <= n; i++) {
        double s = 0.0;
        for (h = -k; h <= k; h++) s += RX(i + h) * RY(1 + h);
        sc[1] = s;
        for (j = 2; j <= n; j++) {
            sc[j] = sp[j - 1] + RX(i + k) * RY(j + k) - RX(i - 1 - k) * RY(j - 1 - k);
            double best = DD(i - 1, j - 1);
            if (DD(i - 1, j) < best) best = DD(i - 1, j);
            if (DD(i, j - 1) < best) best = DD(i, j - 1);
            DD(i, j) = cr_value(sc[j], ax[i], ay[j]) + best;
        }
        double *t = sp; sp = sc; sc = t;
    }
    /* the end of the path: the best cell of the last row and the last column within psi */
    long bi = n, bj = n; double bv = DD(n, n);
    for (h = 0; h <= psi && h < n; h++) {
        if (DD(n - h, n) < bv) { bv = DD(n - h, n); bi = n - h; bj = n; }
        if (DD(n, n - h) < bv) { bv = DD(n, n - h); bi = n; bj = n - h; }
    }
    /* trace back */
    long L = 0; i = bi; j = bj;
    p[L] = i; q[L] = j; L++;
    while (i > 0 && j > 0) {
        double d0 = DD(i - 1, j - 1), d1 = DD(i - 1, j), d2 = DD(i, j - 1);
        if (d0 <= d1 && d0 <= d2) { i--; j--; } else if (d1 <= d2) { i--; } else { j--; }
        if (i > 0 && j > 0) { p[L] = i; q[L] = j; L++; }
    }
    for (h = 0; h < L / 2; h++) { long t = p[h]; p[h] = p[L - 1 - h]; p[L - 1 - h] = t; t = q[h]; q[h] = q[L - 1 - h]; q[L - 1 - h] = t; }
    double sxy = 0.0, sxx = 0.0, syy = 0.0;
    for (h = 0; h < L; h++) { double a = RX(p[h]), b = RY(q[h]); sxy += a * b; sxx += a * a; syy += b * b; }
    *score = (sxx > 0.0 && syy > 0.0) ? 2.0 * (1.0 - sxy / (sqrt(sxx) * sqrt(syy))) : 2.0;
    free(rx); free(ry); free(ax); free(ay); free(sp); free(sc); free(D);
    return L;
}

/* plain DTW with squared differences, the three steps of the paper, and no band: for the check against the paper only */
long dtw_path(const double *x, const double *y, long n, long *p, long *q)
{
    long i, j;
    double *D = malloc((size_t)(n + 1) * (size_t)(n + 1) * sizeof(double));
    if (!D) return -1;
    const double INF = 1e300;
    for (i = 0; i <= n; i++) for (j = 0; j <= n; j++) DD(i, j) = INF;
    DD(0, 0) = 0.0;
    for (i = 1; i <= n; i++) for (j = 1; j <= n; j++) {
        double best = DD(i - 1, j - 1);
        if (DD(i - 1, j) < best) best = DD(i - 1, j);
        if (DD(i, j - 1) < best) best = DD(i, j - 1);
        DD(i, j) = (x[i - 1] - y[j - 1]) * (x[i - 1] - y[j - 1]) + best;
    }
    long L = 0; i = n; j = n;
    p[L] = i; q[L] = j; L++;
    while (i > 1 || j > 1) {
        double d0 = (i > 1 && j > 1) ? DD(i - 1, j - 1) : INF, d1 = i > 1 ? DD(i - 1, j) : INF, d2 = j > 1 ? DD(i, j - 1) : INF;
        if (d0 <= d1 && d0 <= d2) { i--; j--; } else if (d1 <= d2) { i--; } else { j--; }
        p[L] = i; q[L] = j; L++;
    }
    for (i = 0; i < L / 2; i++) { long t = p[i]; p[i] = p[L - 1 - i]; p[L - 1 - i] = t; t = q[i]; q[i] = q[L - 1 - i]; q[L - 1 - i] = t; }
    free(D);
    return L;
}
