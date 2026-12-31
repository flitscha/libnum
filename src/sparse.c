/* sparse.c - kernels for sparse matrices in CSR format. */
#include "num.h"
#include <math.h>

// Sparse Matrix-Vector Multiplication
// y = A x, where A is in CSR format

void num_spmv(const num_csr matrix, const double *x, double *y) {
    int n = matrix.n;
    const double *data = matrix.data; // array of all non-zero entries of the matrix
    const int *indptr = matrix.indptr; // indices in data, where i-th row of the matrix begins
    const int *indices = matrix.indices; // column-indices of each value

    #pragma omp parallel for if (indptr[n] > 50000)
    for (int i = 0; i < n; i++) { // iterate over the rows
        double y_i = 0.0;

        // let k run all indices of data, that correspond to values in line i
        for (int k = indptr[i]; k < indptr[i + 1]; k++) {
            y_i += data[k] * x[indices[k]];
        }
        y[i] = y_i;
    }
}

// extract the diagonal of a matrix in CSR format
// returns the number of 0-entries
int num_diag(const num_csr A, double *d) {
    int num_zeros = 0;
    #pragma omp parallel for reduction(+ : num_zeros) if (A.indptr[A.n] > 50000)
    for (int i = 0; i < A.n; i++) {
        double d_i = 0.0;
        // search the diagonal entry of row i
        for (int k = A.indptr[i]; k < A.indptr[i + 1] && A.indices[k] <= i; k++) {
            if (A.indices[k] == i) {
                d_i = A.data[k];
            }
        }
        if (d_i == 0.0) {
            num_zeros++;
        }
        d[i] = d_i;
    }
    return num_zeros;
}

// Solve L x = b by forward substitution, where L is a lower triangular matrix
// (including the diagonal) in CSR format. Entries above the diagonal are ignored.
int num_lower_solve(const num_csr A, const double *b, double *x) {
    for (int i = 0; i < A.n; i++) {
        double x_i = b[i];

        // subtract the lower x_k * a_ik
        // iterate over the elements in the i-th line, left of the diagonal
        int k = A.indptr[i];
        while (k < A.indptr[i + 1] && A.indices[k] < i) {
            x_i -= A.data[k] * x[A.indices[k]];
            k++;
        }

        // devide the result by the diagonal entry
        // index k should now be exactly the diagonal element
        if (k < A.indptr[i + 1] && A.indices[k] == i) {
            double d = A.data[k];
            if (fabs(d) == 0.0) {
                return -2;
            }
            x_i /= d;
        } else {
            return -1;
        }
        x[i] = x_i;
    }
    return 0;
}

// y = A x, where A is a upper-triangular matrix (with diagonal) in CSR format.
// All other entries are just ignored.
void num_upper_spmv(const num_csr A, const double *x, double *y) {
    #pragma omp parallel for if (A.indptr[A.n] > 50000)
    for (int i = 0; i < A.n; i++) {
        double y_i = 0.0;
        for (int k = A.indptr[i + 1] - 1; k >= A.indptr[i] && A.indices[k] >= i; k--) {
            y_i += A.data[k] * x[A.indices[k]];
        }
        y[i] = y_i;
    }
}

// calculates the residual r := b - A x and returns ||r||^2
double num_residual(const num_csr A, const double *x, const double *b, double *r) {
    num_spmv(A, x, r); // r = A x
    double rr = 0;
    #pragma omp parallel for reduction(+ : rr) if (A.n > 50000)
    for (int i = 0; i < A.n; i++) {
        double r_i = b[i] - r[i];
        r[i] = r_i; // r[i] = b - A x
        rr += r_i * r_i;
    }
    return rr;
}

// C := a*A + b*B, all matrices in CSR format
void num_csr_add(double a, const num_csr A, double b, const num_csr B, int *indptr, int *indices,
                 double *data) {
    int pos = 0; // write-position for indices and data
    for (int i = 0; i < A.n; i++) {
        indptr[i] = pos;

        // The columns of each line are sorted. We go through line i of A and B at the same time,
        // and always take the smallest column that is left.
        int k = A.indptr[i]; // position in A
        int l = B.indptr[i]; // position in B
        while (k < A.indptr[i + 1] || l < B.indptr[i + 1]) {
            // next column of A and B (or n, if this line is finished)
            int column_A = (k < A.indptr[i + 1]) ? A.indices[k] : A.n;
            int column_B = (l < B.indptr[i + 1]) ? B.indices[l] : B.n;
            int column = (column_A < column_B) ? column_A : column_B;

            double value = 0.0;
            if (column_A == column) {
                value += a * A.data[k];
                k++;
            }
            if (column_B == column) {
                value += b * B.data[l];
                l++;
            }
            indices[pos] = column;
            data[pos] = value;
            pos++;
        }
    }
    indptr[A.n] = pos;
}
