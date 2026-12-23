#include "num.h"

int num_poisson_2d_nnz(int m) {
    // returns the number of nonzero elements of the 2d poisson system with m*m grid points.
    return 5 * m * m - 4 * m;
}

void num_poisson_2d_csr(int m, int *indptr, int *indices, double *data) {
    // 5-point formula: 4 u_{i,j} - u_{i-1,j} - u_{i+1,j} - u{i,j-1} - u_{i,j+1} = h^2 f(x_i, y_i)
    // using m*m inner grid points (x_i, y_i).
    // This function just returns the matrix on the LHS (independent of f, and the grid points)

    int pos = 0; // write-poisition for indices and data.

    for (int j = 0; j < m; j++) {
        for (int i = 0; i < m; i++) {
            // the matrix has m*m lines: one line per unknown (i,j)
            // we assemble the line (i,j) here.
            int k = j * m + i; // index of the line
            indptr[k] = pos; // line k begins at pos.

            // u_{i,j-1}
            if (j > 0) {
                indices[pos] = k - m; // column index of this entry
                data[pos] = -1.0;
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
            data[pos] = 4.0;
            pos++;
            // u_{i+1,j}
            if (i < m - 1) {
                indices[pos] = k + 1;
                data[pos] = -1.0;
                pos++;
            }
            // u_{i,j+1}
            if (j < m - 1) {
                indices[pos] = k + m;
                data[pos] = -1.0;
                pos++;
            }
        }
    }
    indptr[m * m] = pos;
}

void num_poisson_2d_rhs(int m, double h, const double *f, const double *g_bottom,
                        const double *g_top, const double *g_left, const double *g_right,
                        double *b) {}
