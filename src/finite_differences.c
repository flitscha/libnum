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

// Matrix of the k-th derivative in one direction, on a grid with arbitrary dimension
int num_fd_matrix(int dim, const int *m, double h, int axis, int k, int order, int *indptr,
                  int *indices, double *data) {
    // The derivative in x-direction only uses neighbours in x-direction.
    // So we calculate the 1d matrix for this direction, and copy its lines to the right places.
    int size = m[axis] * (order + k);
    int *indptr_1d = (int *)malloc(sizeof(int) * (m[axis] + 3));
    int *indices_1d = (int *)malloc(sizeof(int) * size);
    double *data_1d = (double *)malloc(sizeof(double) * size);
    int error = num_fd_matrix_1d(m[axis], h, k, order, indptr_1d, indices_1d, data_1d);

    // number of grid points, and the distance (in the numbering) of two neighbours along 'axis'
    int n = 1;
    int stride = 1;
    for (int a = 0; a < dim; a++) {
        if (a > axis) stride *= (m[a] + 2);
        n *= (m[a] + 2);
    }

    // now, we write the big matrix line by line
    int pos = 0;
    for (int p = 0; p < n && !error; p++) { // p is the number of a grid point
        indptr[p] = pos;

        // calculate the position of p in every direction. The last direction is numbered first.
        int remaining = p;
        int boundary = 0; // 0 or 1
        int i = 0; // position along axis
        for (int a = dim - 1; a >= 0; a--) {
            int position = remaining % (m[a] + 2);
            remaining /= (m[a] + 2);
            if (position == 0 || position == m[a] + 1) boundary = 1;
            if (a == axis) i = position;
        }
        if (boundary) continue; // the lines of boundary points stay empty

        // copy line i of the 1d matrix
        for (int e = indptr_1d[i]; e < indptr_1d[i + 1]; e++) {
            int steps = indices_1d[e] - i; // this neighbour is so many steps away from p
            indices[pos] = p + steps * stride;
            data[pos] = data_1d[e];
            pos++;
        }
    }
    if (!error) indptr[n] = pos;

    free(indptr_1d);
    free(indices_1d);
    free(data_1d);
    return error;
}
