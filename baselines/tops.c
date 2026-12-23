/* Symmetric thermal optimal path (TOPS) of Meng, Xu, Zhou, and Sornette (2017), Quantitative Finance 17(6), 959-977.
 * Lattice (Eq. 8):   t = tX + tY,  x = tY - tX.  A path moves by tX + 1, by tY + 1, or by both.
 * Weights (Eq. 11):  G(t+1, x) = [G(t, x-1) + G(t, x+1) + G(t-1, x)] * exp(-eps(t+1, x) / T)
 * Distance (Eq. 1):  eps = sum over the dimensions of (X(tX) - Y(tY))^2                        (mode 0)
 *                     mode 1: the mixed distance min[(X - Y)^2, (X + Y)^2] of Zhou and Sornette (2007), for a mirrored follower
 * Path:              <x(t)> = sum_x x G(t,x) / sum_x G(t,x), averaged over the forward and the backward pass (Eq. 13).
 * Cost (Eq. 14):     the mean over t of sum_x eps(t,x) G(t,x) / sum_x G(t,x), averaged over the two passes.
 *
 * Choices that the paper leaves open, or where this code differs from it (see tops.py):
 *   band    only nodes with |x| <= B are used.
 *   ends    a path may start at any node on the axes tX = 0 or tY = 0 inside the band. All start nodes enter the sum with
 *           weight 1. The paper selects one start node and one end node by the lowest cost.
 * The weights are kept as logarithms, so they neither overflow nor vanish. */
#include <math.h>
#include <stdlib.h>
#include <string.h>

static inline double lse2(double a, double b)        /* log(exp(a) + exp(b)), safe for -inf */
{
    if (a == -INFINITY) return b;
    if (b == -INFINITY) return a;
    return a > b ? a + log1p(exp(b - a)) : b + log1p(exp(a - b));
}

/* All weights are kept as logarithms, so a layer with very large distances (spikes) cannot lose all its weight. */
static void forward(const double *X, const double *Y, int N, int D, int B, double T, int mode, int rev, double *mx, double *me)
{
    int Wd = 2 * B + 1, L = 2 * N - 1;
    double *a = malloc(sizeof(double) * Wd), *b = malloc(sizeof(double) * Wd), *u = malloc(sizeof(double) * Wd), *tmp;
    for (int k = 0; k < Wd; k++) a[k] = b[k] = -INFINITY;          /* log weights of the layers t - 2 (a) and t - 1 (b) */
    for (int t = 0; t < L; t++) {
        double top = -INFINITY;
        for (int x = -B; x <= B; x++) {
            u[x + B] = -INFINITY;
            if ((t + x) & 1) continue;
            int tX = (t - x) / 2, tY = (t + x) / 2;
            if (tX < 0 || tY < 0 || tX >= N || tY >= N) continue;
            int iX = rev ? N - 1 - tX : tX, iY = rev ? N - 1 - tY : tY;
            double e = 0.0;
            for (int k = 0; k < D; k++) {
                double xv = X[(size_t)iX * D + k], yv = Y[(size_t)iY * D + k];
                double v = (xv - yv) * (xv - yv);
                if (mode == 1) { double p = (xv + yv) * (xv + yv); if (p < v) v = p; }     /* the mixed distance of Zhou and Sornette (2007) */
                e += v;
            }
            double g = a[x + B];                                   /* the step with tX + 1 and tY + 1 */
            if (x - 1 >= -B) g = lse2(g, b[x - 1 + B]);
            if (x + 1 <= B) g = lse2(g, b[x + 1 + B]);
            if (tX == 0 || tY == 0) g = lse2(g, 0.0);              /* a start node, with weight 1 */
            g -= e / T;
            u[x + B] = g;
            if (g > top) top = g;
        }
        double s = 0.0, sx = 0.0, se = 0.0;
        for (int x = -B; x <= B; x++) {
            if (u[x + B] == -INFINITY) continue;
            int tX = (t - x) / 2, tY = (t + x) / 2;
            int iX = rev ? N - 1 - tX : tX, iY = rev ? N - 1 - tY : tY;
            double e = 0.0;
            for (int k = 0; k < D; k++) {
                double xv = X[(size_t)iX * D + k], yv = Y[(size_t)iY * D + k];
                double v = (xv - yv) * (xv - yv);
                if (mode == 1) { double p = (xv + yv) * (xv + yv); if (p < v) v = p; }
                e += v;
            }
            double w = exp(u[x + B] - top);
            s += w; sx += w * x; se += w * e;
        }
        if (s > 0.0 && isfinite(s)) { mx[t] = sx / s; me[t] = se / s; } else { mx[t] = NAN; me[t] = NAN; }
        tmp = a; a = b; b = u; u = tmp;
    }
    free(a); free(b); free(u);
}

/* lag[s] for s = 0 .. N-1 (in time steps; lag > 0 means that Y follows X). Returns the cost of the path. */
double tops_path(const double *X, const double *Y, int N, int D, int B, double T, int mode, double *lag)
{
    int L = 2 * N - 1;
    double *fx = malloc(sizeof(double) * L), *fe = malloc(sizeof(double) * L);
    double *bx = malloc(sizeof(double) * L), *be = malloc(sizeof(double) * L);
    forward(X, Y, N, D, B, T, mode, 0, fx, fe);
    forward(X, Y, N, D, B, T, mode, 1, bx, be);          /* the reversed pass: layer t' = L - 1 - t, and x' = -x */
    double cost = 0.0; int n = 0;
    double *xb = malloc(sizeof(double) * L);
    for (int t = 0; t < L; t++) {
        double x2 = -bx[L - 1 - t], e2 = be[L - 1 - t];
        xb[t] = 0.5 * (fx[t] + x2);
        double e = 0.5 * (fe[t] + e2);
        if (isfinite(e)) { cost += e; n++; }
    }
    if (lag) for (int s = 0; s < N; s++) lag[s] = (2 * s + 1 < L) ? 0.5 * (xb[2 * s] + xb[2 * s + 1]) : xb[2 * s];
    free(fx); free(fe); free(bx); free(be); free(xb);
    return n ? cost / n : NAN;
}
