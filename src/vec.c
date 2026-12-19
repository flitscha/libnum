/* vec.c - level 1 vector kernels. */
#include "num.h"
#include <math.h>

// Some BLAS implementations (basic linear algebra subprograms)
// See https://netlib.org/blas/
// We follow the BLAS naming conventions.

// returns the dot product of x and y
double num_dot(int n, const double *x, const double *y) {
    double s = 0.0;
    #pragma omp parallel for reduction(+ : s) if (n > 50000)
    for (int i = 0; i < n; i++) {
        s += x[i] * y[i];
    }
    return s;
}

// y = a times x plus y
void num_axpy(int n, double a, const double *x, double *y) {
    #pragma omp parallel for if (n > 50000)
    for (int i = 0; i < n; i++) {
        y[i] += a * x[i];
    }
}

// euclidean norm of x
double num_nrm2(int n, const double *x) {
    return sqrt(num_dot(n, x, x));
}

// copy x into y
void num_copy(int n, const double *x, double *y) {
    #pragma omp parallel for if (n > 50000)
    for (int i = 0; i < n; i++) {
        y[i] = x[i];
    }
}

