#include "num.h"
#include <stdlib.h>

int num_insert_known(const num_csr L, const double *f, const int *known, const double *u,
                     int *indptr, int *indices, double *data, double *b) {
    // The unknown points get new numbers 0, 1, 2, ...
    int *number = (int *)malloc(sizeof(int) * L.n);
    int n = 0;
    for (int i = 0; i < L.n; i++) {
        if (!known[i]) {
            number[i] = n;
            n++;
        }
    }

    // go through L line by line, and write the new matrix
    int pos = 0; // write-position for indices and data
    for (int i = 0; i < L.n; i++) {
        if (known[i]) continue; // u[i] is known, so we need no equation for it

        int line = number[i];
        indptr[line] = pos;
        b[line] = f[i];
        for (int k = L.indptr[i]; k < L.indptr[i + 1]; k++) {
            int j = L.indices[k]; // this entry is multiplied with u[j]
            if (known[j]) {
                b[line] -= L.data[k] * u[j]; // just a number: move it to the right-hand side
            } else {
                indices[pos] = number[j];
                data[pos] = L.data[k];
                pos++;
            }
        }
    }
    indptr[n] = pos;
    free(number);
    return n;
}

int num_poisson_2d_nnz(int mx, int my) {
    // returns the number of nonzero elements of the 2d poisson system with mx*my grid points.
    return 5 * mx * my - 2 * mx - 2 * my;
}

void num_poisson_2d_csr(int mx, int my, double hx, double hy, int *indptr, int *indices,
                        double *data) {
    // 5-point formula, multiplied by hx^2, with r = hx^2 / hy^2:
    // (2 + 2r) u_{i,j} - u_{i-1,j} - u_{i+1,j} - r u_{i,j-1} - r u_{i,j+1} = hx^2 f(x_i, y_j)
    // using mx*my inner grid points (x_i, y_j). (hx = hy gives the usual 4, -1, -1, -1, -1)
    // This function just returns the matrix on the LHS (independent of f)

    double r = (hx * hx) / (hy * hy);
    int pos = 0; // write-poisition for indices and data.

    for (int j = 0; j < my; j++) {
        for (int i = 0; i < mx; i++) {
            // the matrix has mx*my lines: one line per unknown (i,j)
            // we assemble the line (i,j) here.
            int k = j * mx + i; // index of the line
            indptr[k] = pos; // line k begins at pos.

            // u_{i,j-1}
            if (j > 0) {
                indices[pos] = k - mx; // column index of this entry
                data[pos] = -r;
                pos++;
            }
            // u_{i-1,j}
            if (i > 0) {
                indices[pos] = k - 1;
                data[pos] = -1.0;
                pos++;
            }
            // u_{i,j}
            indices[pos] = k;
            data[pos] = 2.0 + 2.0 * r;
            pos++;
            // u_{i+1,j}
            if (i < mx - 1) {
                indices[pos] = k + 1;
                data[pos] = -1.0;
                pos++;
            }
            // u_{i,j+1}
            if (j < my - 1) {
                indices[pos] = k + mx;
                data[pos] = -r;
                pos++;
            }
        }
    }
    indptr[mx * my] = pos;
}

void num_poisson_2d_rhs(int mx, int my, double hx, double hy, const double *f,
                        const double *g_bottom, const double *g_top, const double *g_left,
                        const double *g_right, double *b) {
    // saves the RHS of the 2d poisson system into b. (mx*my vector)
    // g_bottom and g_top have length mx, g_left and g_right have length my (without corners)
    double r = (hx * hx) / (hy * hy);
    for (int i = 0; i < mx * my; i++) { b[i] = hx * hx * f[i]; }

    // add boundary condition for the edge-values
    // (every boundary value has the same factor as its neighbour in the matrix: 1 or r)
    for (int i = 0; i < mx; i++) {
        b[i] += r * g_bottom[i];
        b[mx * (my - 1) + i] += r * g_top[i];
    }
    for (int j = 0; j < my; j++) {
        b[mx * j] += g_left[j];
        b[mx * j + mx - 1] += g_right[j];
    }
    // note, that the corners are incremented twice.
}
