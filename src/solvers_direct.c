// solvers_direct.c - direct solvers for A x = b
#include "num.h"
#include <stdlib.h>

// Solve a tridiagonal system.
// d is the diagonal; a and c are the off-diagonals; b is the vector on the RHS.
// The result is written into x.
// Returns -2, if a pivot is zero; otherwise 0.
int num_thomas(int n, const double *a, const double *d, const double *c, const double *b,
               double *x) {
    // helper storage (because we dont want to change the input)
    // During gauss-elimination, only the diagonal-part in the matrix changes (and a gets 0).
    double *d_aux = (double *)malloc(sizeof(double) * n);
    num_copy(n, d, d_aux);

    // We also have to do the elimination in the RHS (b-vector). To save memory, we do that in x
    num_copy(n, b, x);

    // first loop: gauss elimination
    for (int i = 0; i < n - 1; i++) {
        if (d_aux[i] == 0) {
            free(d_aux);
            return -2;
        }
        double factor = a[i + 1] / d_aux[i];
        d_aux[i + 1] -= factor * c[i];
        x[i + 1] -= factor * x[i];
    }

    // second loop: calculate the x: from bottom to top
    if (d_aux[n - 1] == 0) {
        free(d_aux);
        return -2;
    }
    x[n - 1] = x[n - 1] / d_aux[n - 1];
    for (int i = n - 2; i >= 0; i--) { x[i] = (x[i] - x[i + 1] * c[i]) / d_aux[i]; }
    free(d_aux);
    return 0;
}
