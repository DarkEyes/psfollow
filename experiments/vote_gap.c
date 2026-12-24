/* The competing-path gap of a window vote (Corollary 4.2 of the paper).
   Q is the standardized score table of one search: n centers by nd = 2 delta + 1 lags, row-major.
   A path has one lag per center and moves by at most one lag per center. Its objective is the sum of its scores
   minus lam times the number of moves. All functions use this objective. */
#include <math.h>
#include <stdlib.h>

#define NEG (-1e300)

/* V[i][d]: the best objective of a path over the centers 0..i that ends at lag d.
   S[i][d]: the best objective of the part after center i, given the lag d at center i. Returns the optimum. */
double forward_backward(const double *Q, long n, int nd, double lam, double *V, double *S)
{
    long i; int d, e;
    for (d = 0; d < nd; d++) { V[d] = Q[d]; S[(n - 1) * nd + d] = 0.0; }
    for (i = 1; i < n; i++)
        for (d = 0; d < nd; d++) {
            double best = V[(i - 1) * nd + d];
            if (d > 0 && V[(i - 1) * nd + d - 1] - lam > best) best = V[(i - 1) * nd + d - 1] - lam;
            if (d < nd - 1 && V[(i - 1) * nd + d + 1] - lam > best) best = V[(i - 1) * nd + d + 1] - lam;
            V[i * nd + d] = Q[i * nd + d] + best;
        }
    for (i = n - 2; i >= 0; i--)
        for (d = 0; d < nd; d++) {
            double best = NEG;
            for (e = d - 1; e <= d + 1; e++) {
                if (e < 0 || e >= nd) continue;
                double v = Q[(i + 1) * nd + e] + S[(i + 1) * nd + e] - (e == d ? 0.0 : lam);
                if (v > best) best = v;
            }
            S[i * nd + d] = best;
        }
    double opt = NEG;
    for (d = 0; d < nd; d++) if (V[(n - 1) * nd + d] > opt) opt = V[(n - 1) * nd + d];
    return opt;
}

/* The best objective over all paths whose vote for the direction g fails in the window of the centers a..b-1:
   the sum of g * sign(lag) over the window is below thr = sigma * (b - a). delta = (nd - 1) / 2.
   Returns NEG if the memory is not enough. */
double best_competitor(const double *Q, long n, int nd, double lam, const double *V, const double *S, long a, long b, int g, double thr)
{
    long m = b - a, j, K = 2 * m + 1;
    int delta = (nd - 1) / 2, d, e;
    double *cur = malloc((size_t)nd * K * sizeof(double)), *nxt = malloc((size_t)nd * K * sizeof(double));
    if (!cur || !nxt) { free(cur); free(nxt); return NEG; }
    for (j = 0; j < (long)nd * K; j++) { cur[j] = NEG; nxt[j] = NEG; }
#define SG(d) (g * (((d) > delta) - ((d) < delta)))
    for (d = 0; d < nd; d++) cur[(long)d * K + m + SG(d)] = V[a * nd + d];
    for (j = 1; j < m; j++) {
        long klo = -(j + 1), khi = j + 1, rem = m - 1 - j, k;
        for (d = 0; d < nd; d++) {
            int s = SG(d);
            double q = Q[(a + j) * nd + d];
            double *out = nxt + (long)d * K + m;
            for (k = klo; k <= khi; k++) {
                long kp = k - s;
                if (kp < -j || kp > j || (double)(k - rem) >= thr) { out[k] = NEG; continue; }   /* not reachable, or the vote cannot fail any more */
                double best = cur[(long)d * K + m + kp];
                if (d > 0) { double v = cur[(long)(d - 1) * K + m + kp] - lam; if (v > best) best = v; }
                if (d < nd - 1) { double v = cur[(long)(d + 1) * K + m + kp] - lam; if (v > best) best = v; }
                out[k] = best > NEG / 2 ? q + best : NEG;
            }
        }
        double *t = cur; cur = nxt; nxt = t;
    }
    double best = NEG;
    for (d = 0; d < nd; d++) {
        long k;
        for (k = -m; k <= m; k++) {
            if ((double)k >= thr) break;
            double v = cur[(long)d * K + m + k];
            if (v > NEG / 2 && v + S[(b - 1) * nd + d] > best) best = v + S[(b - 1) * nd + d];
        }
    }
    free(cur); free(nxt);
    return best;
}
