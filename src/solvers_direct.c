// solvers_direct.c - direct solvers for A x = b
#include "num.h"
#include <math.h>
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

static void swap(double *a, double *b) {
    double tmp = *a;
    *a = *b;
    *b = tmp;
}

// Solve a small dense system A x = b by gauss elimination with pivoting
// A is saved line by line: A[i*n + j].
// x contains b at the beginning, and the solution at the end. A is overwritten.
// Returns -2, if A is singular, otherwise 0.
int num_gauss_inplace(int n, double *A, double *x) {
    // first loop: elimination
    for (int col = 0; col < n; col++) {
        // find the line with the largest entry in this column
        int p = col;
        for (int i = col + 1; i < n; i++) {
            if (fabs(A[i * n + col]) > fabs(A[p * n + col])) p = i;
        }
        if (A[p * n + col] == 0) return -2;
        // swap it with line col
        if (p != col) {
            for (int j = 0; j < n; j++) swap(&A[col * n + j], &A[p * n + j]);
            swap(&x[col], &x[p]);
        }

        // subtract line col from all lines below
        for (int i = col + 1; i < n; i++) {
            double factor = A[i * n + col] / A[col * n + col];
            for (int j = col; j < n; j++) {
                A[i * n + j] -= factor * A[col * n + j];
            }
            x[i] -= factor * x[col];
        }
    }

    // second loop: calculate x from bottom to top
    for (int i = n - 1; i >= 0; i--) {
        for (int j = i + 1; j < n; j++) {
            x[i] -= A[i * n + j] * x[j];
        }
        x[i] /= A[i * n + i];
    }
    return 0;
}

