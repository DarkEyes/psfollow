/* Fast following relation: quick simulation checks.
 * Series are stored as T rows by D columns (row-major). D = 1 is the one-dimensional case.
 *   local_scores : correlation between a segment of U around t-d and a segment of W around t,
 *                  for every time t and every delay d in [-dl, dl], with running sums.
 *                  mode 0 (pooled): sum of covariances over dimensions / sqrt(total variances).
 *                  mode 1 (mean)  : mean of the correlation of each dimension.
 *   viterbi      : best delay function d(t) with a penalty lam for each one-step change.
 *   dtw2 / mflica_windows : a C port of DTW2() and followingRelation() from the mFLICA R package
 *                  (version 0.1.7), used as the baseline. The port is checked against the R code.
 */
#include <math.h>
#include <stdlib.h>
#include <string.h>

/* C has size T * (2*dl+1). C[t*nd + (d+dl)] is defined for t in [*t0, *t1). Other entries are 0. */
void local_scores(const double *U, const double *W, int T, int D, int dl, int h, int mode,
                  double *C, int *t0_out, int *t1_out)
{
    int nd = 2 * dl + 1, hl = h / 2, hr = h - hl;
    int t0 = dl + hl, t1 = T - dl - hr + 1;
    size_t P = (size_t)(T + 1);
    double *pu = calloc(P * D, sizeof(double)), *puu = calloc(P * D, sizeof(double));
    double *pw = calloc(P * D, sizeof(double)), *pww = calloc(P * D, sizeof(double));
    double *pxy = calloc(P, sizeof(double));
    double *num = malloc(sizeof(double) * T), *vxa = malloc(sizeof(double) * T), *vya = malloc(sizeof(double) * T);
    memset(C, 0, sizeof(double) * (size_t)T * nd);
    for (int q = 0; q < D; q++)
        for (int k = 0; k < T; k++) {
            double u = U[(size_t)k * D + q], w = W[(size_t)k * D + q];
            pu[q * P + k + 1] = pu[q * P + k] + u;
            puu[q * P + k + 1] = puu[q * P + k] + u * u;
            pw[q * P + k + 1] = pw[q * P + k] + w;
            pww[q * P + k + 1] = pww[q * P + k] + w * w;
        }
    for (int d = -dl; d <= dl; d++) {
        for (int t = t0; t < t1; t++) { num[t] = 0.0; vxa[t] = 0.0; vya[t] = 0.0; }
        for (int q = 0; q < D; q++) {
            const double *qu = pu + q * P, *quu = puu + q * P, *qw = pw + q * P, *qww = pww + q * P;
            pxy[0] = 0.0;
            for (int k = 0; k < T; k++) {
                int ku = k - d;
                pxy[k + 1] = pxy[k] + ((ku >= 0 && ku < T) ? U[(size_t)ku * D + q] * W[(size_t)k * D + q] : 0.0);
            }
            for (int t = t0; t < t1; t++) {
                int a = t - hl, b = t + hr;
                double Sy = qw[b] - qw[a], Syy = qww[b] - qww[a];
                double Sx = qu[b - d] - qu[a - d], Sxx = quu[b - d] - quu[a - d];
                double Sxy = pxy[b] - pxy[a];
                double cov = Sxy - Sx * Sy / h, vx = Sxx - Sx * Sx / h, vy = Syy - Sy * Sy / h;
                if (mode == 0) { num[t] += cov; vxa[t] += vx; vya[t] += vy; }
                else if (vx > 1e-12 && vy > 1e-12) num[t] += cov / sqrt(vx * vy);
            }
        }
        for (int t = t0; t < t1; t++) {
            double c;
            if (mode == 0) c = (vxa[t] > 1e-12 && vya[t] > 1e-12) ? num[t] / sqrt(vxa[t] * vya[t]) : 0.0;
            else c = num[t] / D;
            C[(size_t)t * nd + (d + dl)] = c;
        }
    }
    free(pu); free(puu); free(pw); free(pww); free(pxy); free(num); free(vxa); free(vya);
    *t0_out = t0; *t1_out = t1;
}

/* Best delay function on t in [t0, t1). The delay moves by at most one step per time step.
 * path[t] holds the delay index (0..nd-1). Returns the objective: sum of scores - lam * total change.
 * sum_score and nchange report the two parts. */
double viterbi(const double *C, int nd, int t0, int t1, double lam,
               int *path, double *sum_score, long *nchange)
{
    int n = t1 - t0;
    double *V = malloc(sizeof(double) * nd), *Vn = malloc(sizeof(double) * nd);
    signed char *bp = malloc((size_t)n * nd);
    for (int d = 0; d < nd; d++) V[d] = C[(size_t)t0 * nd + d];
    for (int k = 1; k < n; k++) {
        const double *c = C + (size_t)(t0 + k) * nd;
        for (int d = 0; d < nd; d++) {
            double best = V[d]; signed char arg = 0;
            if (d > 0 && V[d - 1] - lam > best) { best = V[d - 1] - lam; arg = -1; }
            if (d < nd - 1 && V[d + 1] - lam > best) { best = V[d + 1] - lam; arg = 1; }
            Vn[d] = best + c[d];
            bp[(size_t)k * nd + d] = arg;
        }
        double *tmp = V; V = Vn; Vn = tmp;
    }
    int dbest = 0;
    for (int d = 1; d < nd; d++) if (V[d] > V[dbest]) dbest = d;
    double obj = V[dbest];
    int d = dbest; double ss = 0.0; long nc = 0;
    for (int k = n - 1; k >= 0; k--) {
        path[t0 + k] = d;
        ss += C[(size_t)(t0 + k) * nd + d];
        if (k > 0) { int a = bp[(size_t)k * nd + d]; if (a != 0) nc++; d += a; }
    }
    *sum_score = ss; *nchange = nc;
    free(V); free(Vn); free(bp);
    return obj;
}

/* Port of DTW2(d1 = x (leader), d2 = y (follower)) from mFLICA 0.1.7.
 * Indices follow the R code (1-based). B is the band in time steps. The local cost is the Euclidean distance.
 * pi, pj receive the path cells in forward time order (the R vector "warp" equals pj - pi).
 * Returns the number of cells on the path. */
static inline double Dget(const double *Dm, int Wd, int B, int i, int j)
{
    int o = j - i + B;
    if (o < 0 || o >= Wd) return INFINITY;
    return Dm[(size_t)i * Wd + o];
}
static inline double edist(const double *x, const double *y, int D, int i, int j)
{
    if (D == 1) return fabs(x[i] - y[j]);
    double s = 0.0;
    for (int q = 0; q < D; q++) { double v = x[(size_t)i * D + q] - y[(size_t)j * D + q]; s += v * v; }
    return sqrt(s);
}
int dtw2(const double *x, const double *y, int s, int D, int B, int *pi, int *pj, long *cells)
{
    int Wd = 2 * B + 1;
    double *Dm = malloc(sizeof(double) * (size_t)(s + 1) * Wd);
    unsigned char *wp = calloc((size_t)(s + 1) * Wd, 1);
    for (size_t k = 0; k < (size_t)(s + 1) * Wd; k++) Dm[k] = INFINITY;
    int blh = (1 + B < s) ? 1 + B : s;
    double acc = 0.0;
    for (int j = 1; j <= blh; j++) { acc += edist(x, y, D, 0, j - 1); Dm[(size_t)1 * Wd + (j - 1 + B)] = acc; }
    acc = 0.0;
    for (int i = 1; i <= blh; i++) { acc += edist(x, y, D, i - 1, 0); Dm[(size_t)i * Wd + (1 - i + B)] = acc; }
    long nc = 0;
    for (int i = 2; i <= s; i++) {
        int st = (i - B > 2) ? i - B : 2, en = (i + B < s) ? i + B : s;
        for (int j = st; j <= en; j++) {
            double a = Dget(Dm, Wd, B, i - 1, j - 1), b = Dget(Dm, Wd, B, i - 1, j), c = Dget(Dm, Wd, B, i, j - 1);
            double m = a; unsigned char w = 1;
            if (b < m) { m = b; w = 2; }
            if (c < m) { m = c; w = 3; }
            Dm[(size_t)i * Wd + (j - i + B)] = m + edist(x, y, D, i - 1, j - 1);
            wp[(size_t)i * Wd + (j - i + B)] = w;
            nc++;
        }
    }
    int i = s, j = s, n = 0;
    int *ri = malloc(sizeof(int) * 2 * s), *rj = malloc(sizeof(int) * 2 * s);
    while (i != 1 && j != 1) {
        unsigned char w = wp[(size_t)i * Wd + (j - i + B)];
        if (w == 1) { i--; j--; } else if (w == 2) { i--; } else if (w == 3) { j--; } else break;
        ri[n] = i; rj[n] = j; n++;
    }
    for (int k = 0; k < n; k++) { pi[k] = ri[n - 1 - k]; pj[k] = rj[n - 1 - k]; }
    free(ri); free(rj); free(Dm); free(wp);
    if (cells) *cells += nc;
    return n;
}

/* Mean delay (j - i) for each follower time j (0-based output index j-1). NAN if j is not on the path. */
static void lag_per_j(const int *pi, const int *pj, int n, int s, double *lag)
{
    double *sum = calloc(s, sizeof(double)); int *cnt = calloc(s, sizeof(int));
    for (int k = 0; k < n; k++) { sum[pj[k] - 1] += pj[k] - pi[k]; cnt[pj[k] - 1]++; }
    for (int j = 0; j < s; j++) lag[j] = cnt[j] ? sum[j] / cnt[j] : NAN;
    free(sum); free(cnt);
}

/* One DTW pass over a whole pair. follval = mean(sign(j - i)). lag has length s. */
double dtw_pair(const double *x, const double *y, int s, int D, int B, double *lag, long *cells)
{
    int *pi = malloc(sizeof(int) * 2 * s), *pj = malloc(sizeof(int) * 2 * s);
    int n = dtw2(x, y, s, D, B, pi, pj, cells);
    double f = 0.0;
    for (int k = 0; k < n; k++) { int w = pj[k] - pi[k]; f += (w > 0) - (w < 0); }
    lag_per_j(pi, pj, n, s, lag);
    free(pi); free(pj);
    return n ? f / n : 0.0;
}

/* Sliding windows as in getDynamicFollNet(): windows start at 0, shift, 2*shift, ... while start + win + 1 < T.
 * follval[w] is the following value of window w. lagmat[w*win + j] is the mean delay at local time j.
 * Returns the number of windows. */
int mflica_windows(const double *x, const double *y, int T, int D, int win, int shift, double band_frac,
                   double *follval, double *lagmat, long *cells)
{
    int B = (int)ceil(band_frac * win), nw = 0;
    for (int a = 0; a + win + 1 < T; a += shift) {
        follval[nw] = dtw_pair(x + (size_t)a * D, y + (size_t)a * D, win, D, B, lagmat + (size_t)nw * win, cells);
        nw++;
    }
    return nw;
}

/* Same local score as local_scores(), but it uses only the time steps k with k % 2 == par.
 * par = 0 or 1. Used to split the data into two halves with independent noise. */
void local_scores_par(const double *U, const double *W, int T, int dl, int h, int par,
                      double *C, int *t0_out, int *t1_out)
{
    int nd = 2 * dl + 1, hl = h / 2, hr = h - hl;
    int t0 = dl + hl, t1 = T - dl - hr + 1;
    double *px = malloc(sizeof(double) * (T + 1)), *pxx = malloc(sizeof(double) * (T + 1));
    double *py = malloc(sizeof(double) * (T + 1)), *pyy = malloc(sizeof(double) * (T + 1));
    double *pxy = malloc(sizeof(double) * (T + 1));
    int *pn = malloc(sizeof(int) * (T + 1));
    memset(C, 0, sizeof(double) * (size_t)T * nd);
    for (int d = -dl; d <= dl; d++) {
        px[0] = pxx[0] = py[0] = pyy[0] = pxy[0] = 0.0; pn[0] = 0;
        for (int k = 0; k < T; k++) {
            int ku = k - d;
            int inc = ((k & 1) == par) && ku >= 0 && ku < T;
            double x = inc ? U[ku] : 0.0, y = inc ? W[k] : 0.0;
            px[k + 1] = px[k] + x; pxx[k + 1] = pxx[k] + x * x;
            py[k + 1] = py[k] + y; pyy[k + 1] = pyy[k] + y * y;
            pxy[k + 1] = pxy[k] + x * y; pn[k + 1] = pn[k] + inc;
        }
        for (int t = t0; t < t1; t++) {
            int a = t - hl, b = t + hr, n = pn[b] - pn[a];
            if (n < 3) continue;
            double Sx = px[b] - px[a], Sxx = pxx[b] - pxx[a], Sy = py[b] - py[a], Syy = pyy[b] - pyy[a];
            double Sxy = pxy[b] - pxy[a];
            double cov = Sxy - Sx * Sy / n, vx = Sxx - Sx * Sx / n, vy = Syy - Sy * Sy / n;
            C[(size_t)t * nd + (d + dl)] = (vx > 1e-12 && vy > 1e-12) ? cov / sqrt(vx * vy) : 0.0;
        }
    }
    free(px); free(pxx); free(py); free(pyy); free(pxy); free(pn);
    *t0_out = t0; *t1_out = t1;
}

/* Same local score as local_scores() (pooled over the D dimensions), but it uses only the time steps k
 * with mask[k] != 0. Used to fit the delay on some time steps and to judge it on the others. */
void local_scores_mask(const double *U, const double *W, int T, int D, int dl, int h, const unsigned char *mask,
                       double *C, int *t0_out, int *t1_out)
{
    int nd = 2 * dl + 1, hl = h / 2, hr = h - hl;
    int t0 = dl + hl, t1 = T - dl - hr + 1;
    double *px = malloc(sizeof(double) * (T + 1)), *pxx = malloc(sizeof(double) * (T + 1));
    double *py = malloc(sizeof(double) * (T + 1)), *pyy = malloc(sizeof(double) * (T + 1));
    double *pxy = malloc(sizeof(double) * (T + 1));
    double *num = malloc(sizeof(double) * T), *vxa = malloc(sizeof(double) * T), *vya = malloc(sizeof(double) * T);
    int *pn = malloc(sizeof(int) * (T + 1));
    memset(C, 0, sizeof(double) * (size_t)T * nd);
    for (int d = -dl; d <= dl; d++) {
        for (int t = (t0 > 0 ? t0 : 0); t < t1; t++) { num[t] = 0.0; vxa[t] = 0.0; vya[t] = 0.0; }
        for (int q = 0; q < D; q++) {
            px[0] = pxx[0] = py[0] = pyy[0] = pxy[0] = 0.0; pn[0] = 0;
            for (int k = 0; k < T; k++) {
                int ku = k - d;
                int inc = mask[k] && ku >= 0 && ku < T;
                double x = inc ? U[(size_t)ku * D + q] : 0.0, y = inc ? W[(size_t)k * D + q] : 0.0;
                px[k + 1] = px[k] + x; pxx[k + 1] = pxx[k] + x * x;
                py[k + 1] = py[k] + y; pyy[k + 1] = pyy[k] + y * y;
                pxy[k + 1] = pxy[k] + x * y; pn[k + 1] = pn[k] + inc;
            }
            for (int t = t0; t < t1; t++) {
                int a = t - hl, b = t + hr, n = pn[b] - pn[a];
                if (n < 3) continue;
                double Sx = px[b] - px[a], Sxx = pxx[b] - pxx[a], Sy = py[b] - py[a], Syy = pyy[b] - pyy[a];
                double Sxy = pxy[b] - pxy[a];
                num[t] += Sxy - Sx * Sy / n; vxa[t] += Sxx - Sx * Sx / n; vya[t] += Syy - Sy * Sy / n;
            }
        }
        for (int t = t0; t < t1; t++)
            C[(size_t)t * nd + (d + dl)] = (vxa[t] > 1e-12 && vya[t] > 1e-12) ? num[t] / sqrt(vxa[t] * vya[t]) : 0.0;
    }
    free(px); free(pxx); free(py); free(pyy); free(pxy); free(pn); free(num); free(vxa); free(vya);
    *t0_out = t0; *t1_out = t1;
}

/* Forward pass of the delay search over n rows of scores, for processing a long series in blocks.
 * V (length nd) carries the best objective for each delay and is updated. first != 0 starts a new series.
 * bp receives n * nd back pointers. */
void viterbi_forward_block(const double *C, int nd, int n, double lam, double *V, signed char *bp, int first)
{
    double *Vn = malloc(sizeof(double) * nd);
    for (int k = 0; k < n; k++) {
        const double *c = C + (size_t)k * nd;
        signed char *b = bp + (size_t)k * nd;
        if (first && k == 0) { for (int d = 0; d < nd; d++) { V[d] = c[d]; b[d] = 0; } continue; }
        for (int d = 0; d < nd; d++) {
            double best = V[d]; signed char arg = 0;
            if (d > 0 && V[d - 1] - lam > best) { best = V[d - 1] - lam; arg = -1; }
            if (d < nd - 1 && V[d + 1] - lam > best) { best = V[d + 1] - lam; arg = 1; }
            Vn[d] = best + c[d];
            b[d] = arg;
        }
        memcpy(V, Vn, sizeof(double) * nd);
    }
    free(Vn);
}

/* Read the best delay function from the back pointers, starting from the delay index dlast at the last row. */
void viterbi_backtrack(const signed char *bp, int nd, long n, int dlast, int *path)
{
    int d = dlast;
    for (long k = n - 1; k >= 0; k--) {
        path[k] = d;
        if (k > 0) d += bp[(size_t)k * nd + d];
    }
}

/* Design B. Distance score with an optional mask of time steps.
   C[t, d + dl] = - mean over the segment around t of |W(k) - U(k - d)|^2 (summed over the D dimensions).
   Only the time steps k with mask[k] = 1 and 0 <= k - d < T are used. No normalization of the values. */
void local_scores_dist(const double *U, const double *W, int T, int D, int dl, int h, const unsigned char *mask,
                       double *C, int *t0_out, int *t1_out)
{
    int nd = 2 * dl + 1, hl = h / 2, hr = h - hl;
    int t0 = dl + hl, t1 = T - dl - hr + 1;
    double *pe = malloc(sizeof(double) * (T + 1));
    int *pn = malloc(sizeof(int) * (T + 1));
    memset(C, 0, sizeof(double) * (size_t)T * nd);
    for (int d = -dl; d <= dl; d++) {
        pe[0] = 0.0; pn[0] = 0;
        for (int k = 0; k < T; k++) {
            int ku = k - d;
            int inc = mask[k] && ku >= 0 && ku < T;
            double e = 0.0;
            if (inc)
                for (int q = 0; q < D; q++) {
                    double z = W[(size_t)k * D + q] - U[(size_t)ku * D + q];
                    e += z * z;
                }
            pe[k + 1] = pe[k] + e; pn[k + 1] = pn[k] + inc;
        }
        for (int t = t0; t < t1; t++) {
            int a = t - hl, b = t + hr, n = pn[b] - pn[a];
            C[(size_t)t * nd + (d + dl)] = n > 0 ? -(pe[b] - pe[a]) / n : 0.0;
        }
    }
    free(pe); free(pn);
    *t0_out = t0; *t1_out = t1;
}

/* Two relations. One pass over the running sums gives two score tables.
   Cpos[t, d + dl] = - mean squared distance between the two segments (pos_kind 0, the score of Design B),
                     or - sum over dimensions of (level of W around t - level of U around t - d)^2 (pos_kind 1)
   Csh [t, d + dl] = sum over dimensions of sign[q] * covariance / sqrt(total variance of U * total variance of W)
   avgcov[q, d + dl] = sum over t of the covariance of dimension q divided by the number of points (for the sign).
   Only the time steps k with mask[k] = 1 and 0 <= k - d < T are used. */
void local_scores_two(const double *U, const double *W, int T, int D, int dl, int h, const unsigned char *mask,
                      const double *sign, int pos_kind, double *Cpos, double *Csh, double *avgcov, int *t0_out, int *t1_out)
{
    int nd = 2 * dl + 1, hl = h / 2, hr = h - hl;
    int t0 = dl + hl, t1 = T - dl - hr + 1;
    double *px = malloc(sizeof(double) * (T + 1)), *pxx = malloc(sizeof(double) * (T + 1));
    double *py = malloc(sizeof(double) * (T + 1)), *pyy = malloc(sizeof(double) * (T + 1));
    double *pxy = malloc(sizeof(double) * (T + 1));
    double *num = malloc(sizeof(double) * T), *vxa = malloc(sizeof(double) * T), *vya = malloc(sizeof(double) * T);
    double *lev = malloc(sizeof(double) * T);
    int *pn = malloc(sizeof(int) * (T + 1));
    memset(Cpos, 0, sizeof(double) * (size_t)T * nd);
    memset(Csh, 0, sizeof(double) * (size_t)T * nd);
    memset(avgcov, 0, sizeof(double) * (size_t)D * nd);
    for (int d = -dl; d <= dl; d++) {
        for (int t = (t0 > 0 ? t0 : 0); t < t1; t++) { num[t] = 0.0; vxa[t] = 0.0; vya[t] = 0.0; lev[t] = 0.0; }
        for (int q = 0; q < D; q++) {
            px[0] = pxx[0] = py[0] = pyy[0] = pxy[0] = 0.0; pn[0] = 0;
            for (int k = 0; k < T; k++) {
                int ku = k - d;
                int inc = mask[k] && ku >= 0 && ku < T;
                double x = inc ? U[(size_t)ku * D + q] : 0.0, y = inc ? W[(size_t)k * D + q] : 0.0;
                px[k + 1] = px[k] + x; pxx[k + 1] = pxx[k] + x * x;
                py[k + 1] = py[k] + y; pyy[k + 1] = pyy[k] + y * y;
                pxy[k + 1] = pxy[k] + x * y; pn[k + 1] = pn[k] + inc;
            }
            double acc = 0.0;
            for (int t = t0; t < t1; t++) {
                int a = t - hl, b = t + hr, n = pn[b] - pn[a];
                if (n < 1) continue;
                double Sx = px[b] - px[a], Sxx = pxx[b] - pxx[a], Sy = py[b] - py[a], Syy = pyy[b] - pyy[a];
                double Sxy = pxy[b] - pxy[a];
                double dm = (Sy - Sx) / n, cov = Sxy - Sx * Sy / n;
                lev[t] += pos_kind ? dm * dm : (Sxx + Syy - 2.0 * Sxy) / n;
                num[t] += sign[q] * cov; vxa[t] += Sxx - Sx * Sx / n; vya[t] += Syy - Sy * Sy / n;
                acc += cov / n;
            }
            avgcov[(size_t)q * nd + (d + dl)] = acc;
        }
        for (int t = t0; t < t1; t++) {
            Cpos[(size_t)t * nd + (d + dl)] = -lev[t];
            Csh[(size_t)t * nd + (d + dl)] = (vxa[t] > 1e-12 && vya[t] > 1e-12) ? num[t] / sqrt(vxa[t] * vya[t]) : 0.0;
        }
    }
    free(px); free(pxx); free(py); free(pyy); free(pxy); free(pn); free(num); free(vxa); free(vya); free(lev);
    *t0_out = t0; *t1_out = t1;
}
