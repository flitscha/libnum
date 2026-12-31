#pragma once

// -------- Level 1: vector kernels (vec.c) ----------

// Dot product x . y
double num_dot(int n, const double *x, const double *y);

// y := a*x + y, in place ("a x plus y", BLAS naming)
void num_axpy(int n, double a, const double *x, double *y);

// Euclidean norm ||x||_2
double num_nrm2(int n, const double *x);

// copy x into y
void num_copy(int n, const double *x, double *y);

// ------- Sparse matrices in CSR format (sparse.c) -----------

typedef struct {
    int n;
    const int *indptr;
    const int *indices;
    const double *data;
} num_csr;

// Sparse Matrix-Vector Multiplication
// y = A x, A in CSR format (n x n)
void num_spmv(const num_csr matrix, const double *x, double *y);

// extract the diagonal of a matrix in CSR format
// returns the number of zero-entries
int num_diag(const num_csr A, double *d);

// Solve L x = b by forward substitution, where L is a lower triangular matrix
// (including the diagonal) in CSR format. Entries above the diagonal are ignored.
// returns -1, if a diagonal-entry is missing; returns -2, if a diagonal entry is zero.
int num_lower_solve(const num_csr A, const double *b, double *x);

// calculates the residual r := b - A x and returns ||r||^2
double num_residual(const num_csr A, const double *x, const double *b, double *r);

// C := a*A + b*B, all matrices in CSR format witz same size n
// indptr has length n+1. For indices and data, (entries of A) + (entries of B) are always enough.
void num_csr_add(double a, const num_csr A, double b, const num_csr B, int *indptr, int *indices,
                 double *data);

// ------------ Iterative solvers (solvers_iterative.c) -----------------

// the following functions all return the number of iterations. If not converged, -1 is returned.
// -2 is returned, if the matrix cannot be inverted.

// Solve the system A x = b, using jacobi-iteration. The matrix A is in CSR format
// the input x is the initial guess. The output is written into this same variable.
int num_jacobi(const num_csr A, const double *b, double *x, double tol, int maxit);

// Solve the system A x = b, using sor with the parameter omega.
int num_sor(const num_csr A, const double *b, double *x, double omega, double tol, int maxit);

int num_gauss_seidel(const num_csr A, const double *b, double *x, double tol, int maxit);

// Solve A x = b with the conjugate gradient method. A must be symmetric positive definite.
// the input x is the initial guess. The output is written into this same variable.
// returns the number of iterations, -1 if not converged, -2 if p^T A p <= 0 (A not SPD)
int num_cg(const num_csr A, const double *b, double *x, double tol, int maxit);

// Solve A x = b with BiCGStab. A does not have to be symmetric.
// the input x is the initial guess. The output is written into this same variable.
// returns the number of iterations, -1 if not converged, -2 if it breaks down (division by zero)
int num_bicgstab(const num_csr A, const double *b, double *x, double tol, int maxit);

// ---------------- direct solvers (solvers_direct.c) --------------------------

// Solve a tridiagonal system.
// d is the diagonal; a and c are the off-diagonals; b is the vector on the RHS.
// The result is written into x.
// Returns -2, if a pivot is zero; otherwise 0.
int num_thomas(int n, const double *a, const double *d, const double *c, const double *b,
               double *x);

// Solve a small dense system A x = b by gauss elimination with pivoting.
// A is saved line by line: A[i*n + j].
// x contains b at the beginning, and the solution at the end. A is overwritten.
// Returns -2, if A is singular, otherwise 0.
int num_gauss_inplace(int n, double *A, double *x);

// --------------- finite differences (finite_differences.c) ----------------------------

// Weights of a finite difference formula for the k-th derivative:
//      u^(k)(x) = sum_j w[j] u(x + offsets[j] h) / h^k
// The n offsets can be any distinct integers.
// The order is n - k (at least). Returns -2 if two offsets are equal (or k >= n), otherwise 0.
int num_fd_weights(int n, const int *offsets, int k, double *w);

// Matrix of the k-th derivative in 1d, with error O(h^order), order = 2, 4, 6, ...
// The grid has the points 0, ..., m+1, where 0 and m+1 are the boundary. The matrix is square:
// one line and one column per grid point. The lines 0 and m+1 are empty. Saved in CSR format.
// Central formulas are used where they fit, one-sided formulas next to the boundary.
// indptr has length m+3. For indices and data, m*(order+k) entries are always enough;
// indptr[m+2] is the actual number.
// Returns -1 if the order is not even, or the grid has too few points; otherwise 0.
int num_fd_matrix_1d(int m, double h, int k, int order, int *indptr, int *indices, double *data);

/*
Matrix of the k-th derivative in one direction (axis = 0, 1, 2, ...), on a grid in 'dim' dimensions.
m[a] is the number of inner points in direction a; h is the step size in direction 'axis'.
The points are numbered in lexicographic order.
One line and one column per grid point. The lines of all boundary points are empty.
indptr has length n+1 with n = (m[0]+2) * (m[1]+2) * ...
For indices and data, m[0] * m[1] * ... * (order+k) entries are always enough.
Returns -1 if the order is not even, or the grid has too few points; otherwise 0.
*/
int num_fd_matrix(int dim, const int *m, double h, int axis, int k, int order, int *indptr,
                  int *indices, double *data);

// --------------- assemble linear systems (assemble.c) ----------------------------

// L u = f, where u[i] is already known for all i with known[i] = 1 (e.g. boundary points).
// Writes the smaller system A x = b for the unknown points (A in CSR format).
// The other entries of u are not used.
// indices and data need at most as many entries as L; indptr at most L.n + 1.
// Returns the number of unknowns.
int num_insert_known(const num_csr L, const double *f, const int *known, const double *u,
                     int *indptr, int *indices, double *data, double *b);

// 2d poisson equation -(u_xx + u_yy) = f on a rectangle, 5-point formula, mx*my inner points.
// Unknown k = j*mx + i belongs to the point (x_i, y_j); j = 0 is the bottom row.
// hx, hy are the step sizes.

// number of nonzero entries of the matrix (= length of indices and data)
int num_poisson_2d_nnz(int mx, int my);

// matrix in CSR format; indptr has length mx*my + 1
void num_poisson_2d_csr(int mx, int my, double hx, double hy, int *indptr, int *indices,
                        double *data);

// right-hand side b (length mx*my). f has the same order as the unknowns.
// g_bottom, g_top (length mx) and g_left, g_right (length my) are the boundary values.
void num_poisson_2d_rhs(int mx, int my, double hx, double hy, const double *f,
                        const double *g_bottom, const double *g_top, const double *g_left,
                        const double *g_right, double *b);
