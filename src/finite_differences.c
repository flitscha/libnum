#include "num.h"
#include <math.h>
#include <stdlib.h>

// goal: finite difference formula for arbitrary derivative and order

// Weights of a finite difference formula for the k-th derivative:
//      u^(k)(x) = sum_j w[j] u(x + offsets[j] h) / h^k
// The n offsets can be any distinct integers.
// The order is n - k (at least). Returns -2 if two offsets are equal (or k >= n), otherwise 0.
int num_fd_weights(int n, const int *offsets, int k, double *w) {
    // offsets is an array of integers (length n)

    // for an offset o, we use taylor expansion of u at the point x:
    // u(x + o h) = sum_i (o h)^i / i! u^(i)(x)
    // Goal:
    // sum_j w[j] offsets[j]^i = k! if i == k, otherwise 0
    // This is a small dense n x n system, that we solve with gauss-elemination.

    if (k >= n) return -2; // not enough points

    // assemble the linear system
    double *A = (double *)malloc(sizeof(double) * n * n);
    for (int j = 0; j < n; j++) {
        double power = 1.0;
        for (int i = 0; i < n; i++) {
            A[i * n + j] = power; // offsets[j]^i
            power *= offsets[j];
        }
    }

    // right-hand side: k! in line k. We solve in place: w is the RHS first, and the solution later.
    double factorial = 1.0;
    for (int i = 2; i <= k; i++) factorial *= i;
    for (int i = 0; i < n; i++) w[i] = (i == k) ? factorial : 0.0;

    // solve the system, using gauss
    int error = num_gauss_inplace(n, A, w);
    free(A);
    return error;
}

// Matrix of the k-th derivative in 1d: one line and one column per grid point.
int num_fd_matrix_1d(int m, double h, int k, int order, int *indptr, int *indices, double *data) {
    // grid points: 0, ..., m+1. The points 0 and m+1 are the boundary
    int s = (order + k - 1) / 2; // the central formula uses the points i-s, ..., i+s
    int n_central = 2 * s + 1;
    int n_side = order + k; // number of points of the one-sided formula
    if (k < 1 || order < 2 || order % 2 != 0 || m + 2 < n_side || m + 2 < n_central) return -1;

    int *offsets = (int *)malloc(sizeof(int) * (n_side + 1));
    double *w_central = (double *)malloc(sizeof(double) * n_central);

    // set the offset-integers and calculate the weights (for the central method)
    for (int j = 0; j < n_central; j++) {
        offsets[j] = j - s;
    }
    num_fd_weights(n_central, offsets, k, w_central);

    double scale = 1.0 / pow(h, k);
    int pos = 0;
    indptr[0] = 0; // line 0 begins at 0
    indptr[1] = 0; // line 0 is empty, because point 0 is on the boundary

    // write the matrix line by line
    for (int i = 1; i <= m; i++) {
        double *w = data + pos; // the weights of this line are written directly into data
        int first, n; // this line uses the n grid points first, first+1, ...

        if (i - s >= 0 && i + s <= m + 1) {
            // the central formula fits into the grid
            first = i - s;
            n = n_central;
            num_copy(n, w_central, w);
        } else {
            // too close to the boundary: use the first (or last) n_side points of the grid
            first = (i - s < 0) ? 0 : m + 2 - n_side;
            n = n_side;
            for (int j = 0; j < n; j++) offsets[j] = first + j - i;
            num_fd_weights(n, offsets, k, w);
        }

        for (int j = 0; j < n; j++) {
            indices[pos + j] = first + j;
            w[j] *= scale;
        }
        pos += n;
        indptr[i + 1] = pos; // end of line i
    }
    indptr[m + 2] = pos; // line m+1 is empty too
    free(offsets);
    free(w_central);
    return 0;
}
