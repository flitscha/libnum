/* solvers_iterative.c - iterative solvers for A x = b (A in CSR format). */
#include "num.h"
#include <math.h>
#include <stdlib.h>

// preconditioner function
// The num_regular_splitting function gets a function with this signature as INPUT.
// This input-function calculates r := P^{-1} r
// The void pointer "ctx" (context) points to precomputed data for P^{-1}.

// returns 0 on success, nonzero on failure.
typedef int (*num_precond_fn)(void *ctx, double *r);

int num_regular_splitting(const num_csr A, const double *b, double *x, double tol, int maxit,
                          num_precond_fn solve_P, void *ctx) {
    // the input-function solve_P calculates: r := P^{-1} r
    // The input of solve_P is the vector r, and a context "ctx".
    // solve_P depends on the scheme, since the P is different. The used context-format is also
    // diffreent per scheme. This is the reason, we use a void-pointer.

    // regular splitting scheme: x_new = x + P^{-1} (b - A x)
    int iteration = 0;
    double error = INFINITY;

    // store the residual  r = b - A * x_old
    double *r = (double *)malloc(A.n * sizeof(double));
    double b_norm = num_nrm2(A.n, b);

    while (error > tol * b_norm && iteration < maxit) {
        double rr = num_residual(A, x, b, r);

        // calculate r = P^{-1} r = P^{-1} (b - A x)
        int e = solve_P(ctx, r);
        if (e != 0) {
            free(r);
            return -2;
        }
        num_axpy(A.n, 1.0, r, x); // x = x + r

        error = sqrt(rr);
        iteration++;
    }
    free(r);

    if (error > tol * b_norm) {
        return -1;
    } else {
        return iteration;
    }
}

// --------------------- JACOBI -------------------------

// in each iteration, the inverse of the diagonal is needed.
// So we calculate that once, and store it as context.
typedef struct {
    int n;
    double *d_inv;
} ctx_jacobi;

static int solve_P_jacobi(void *ctx, double *r) {
    // solve r := P^{-1} r
    // Here, P is just the diagonal. And the entries of P^{-1} are stored in ctx
    ctx_jacobi *context = (ctx_jacobi *)ctx;
    #pragma omp parallel for if (context->n > 50000)
    for (int i = 0; i < context->n; i++) {
        r[i] *= context->d_inv[i];
    }
    return 0;
}

// Solve the system A x = b, using jacobi-iteration. The matrix A is in CSR format
int num_jacobi(const num_csr A, const double *b, double *x, double tol, int maxit) {
    // we use the regular splitting with P = D, and N = L_0 + U_0 (note, that N = D - A)
    // The iterative scheme is: P * x_new = N * x_old + b

    // The regular-splitting-scheme can equivalently be expressed like this:
    // x_new = x_old + P^{-1} (b - A x)

    // allocate helper memory for the diagonal entries, and extract the diagonal.
    double *d_inv = (double *)malloc(A.n * sizeof(double));
    int num_zeros = num_diag(A, d_inv);
    if (num_zeros > 0) {
        free(d_inv);
        return -2;
    }

    #pragma omp parallel for if (A.n > 50000)
    for (int i = 0; i < A.n; i++) {
        d_inv[i] = 1.0 / d_inv[i];
    }

    // store n and d_inv into the context struct
    ctx_jacobi context = {A.n, d_inv};

    // use the general regular splitting function
    int num_iterations = num_regular_splitting(A, b, x, tol, maxit, solve_P_jacobi, &context);
    free(d_inv);
    return num_iterations;
}

// -------------------------- SOR --------------------------------

typedef struct {
    num_csr P;
} ctx_sor;

static int solve_P_sor(void *ctx, double *r) {
    ctx_sor *context = (ctx_sor *)ctx;
    int e = num_lower_solve(context->P, r, r); // solve r := P^{-1} r
    return e;
}

int num_sor(const num_csr A, const double *b, double *x, double omega, double tol, int maxit) {
    // regular splitting: P = 1/w D - L_0, N = (1/w - 1) D + U_0
    // iteration scheme: x_new = x_old + P^{-1} (b - A x)

    // allocate memory to store P
    // To keep it simple, we use the same storage-size as the original matrix.
    int num_elements = A.indptr[A.n];
    double *data_P = (double *)malloc(sizeof(double) * num_elements);
    for (int i = 0; i < A.n; i++) {
        for (int k = A.indptr[i]; k < A.indptr[i + 1] && A.indices[k] <= i; k++) {
            if (A.indices[k] < i) {
                data_P[k] = A.data[k];
            } else { // diagonal entry
                data_P[k] = A.data[k] / omega;
            }
        }
    }

    const num_csr P = {A.n, A.indptr, A.indices, data_P};
    ctx_sor context = {P};

    int num_iterations = num_regular_splitting(A, b, x, tol, maxit, solve_P_sor, &context);
    free(data_P);
    return num_iterations;
}

int num_gauss_seidel(const num_csr A, const double *b, double *x, double tol, int maxit) {
    // P = D - L_0 is the lower triangle of A itself, and num_lower_solve ignores the upper part, so
    // no copy of the matrix is needed.
    ctx_sor context = {A};
    return num_regular_splitting(A, b, x, tol, maxit, solve_P_sor, &context);
}


// -------------------- CG ----------------------------

// Solve A x = b with the conjugate gradient method. A must be symmetric positive definite.
// the input x is the initial guess. The output is written into this same variable.
// returns the number of iterations, -1 if not converged, -2 if p^T A p <= 0 (A not SPD)
int num_cg(const num_csr A, const double *b, double *x, double tol, int maxit) {
    // allocate helper memory
    double *r = (double*)malloc(sizeof(double) * A.n);
    double *p = (double*)malloc(sizeof(double) * A.n);
    double *Ap = (double*)malloc(sizeof(double) * A.n);

    // calculate the initial residual
    double rr = num_residual(A, x, b, r);

    // first direction is the residual: p := r
    num_copy(A.n, r, p);

    // prepare two norms
    double b_norm = num_nrm2(A.n, b);

    int iteration = 0;
    while (sqrt(rr) > tol * b_norm && iteration < maxit) {
        num_spmv(A, p, Ap);
        double pAp = num_dot(A.n, p, Ap);
        if (pAp <= 0) {
            free(r);
            free(p);
            free(Ap);
            return -2;
        }

        // step size, according to exact line-search
        double alpha = rr / pAp;

        // update x and r
        num_axpy(A.n, alpha, p, x); // x := x + alpha p
        num_axpy(A.n, -alpha, Ap, r); // r := r - alpha A p

        // calculate the new norm, to obtain the next direction
        // (gram schmidt algorithm, using the inner product induced by A)
        double rr_new = num_dot(A.n, r, r);
        double beta = rr_new / rr;
        // new direction: p := r + beta p
        #pragma omp parallel for if (A.n > 50000)
        for (int i = 0; i < A.n; i++) {
            p[i] = r[i] + beta * p[i];
        }

        rr = rr_new;
        iteration++;
    }

    free(r);
    free(p);
    free(Ap);

    if (sqrt(rr) > tol * b_norm) {
        return -1;
    } else {
        return iteration;
    }
}

// BiCGStab: like CG, but A does not have to be symmetric
// Each iteration has two steps: a CG-like step in direction p, and a step in direction r,
// that makes the residual as small as possible.
int num_bicgstab(const num_csr A, const double *b, double *x, double tol, int maxit) {
    int n = A.n;
    double *r = (double *)malloc(sizeof(double) * n);
    double *r0 = (double *)malloc(sizeof(double) * n); // the first residual, stays fixed
    double *p = (double *)malloc(sizeof(double) * n);
    double *Ap = (double *)malloc(sizeof(double) * n);
    double *Ar = (double *)malloc(sizeof(double) * n);

    double rr = num_residual(A, x, b, r); // r := b - A x
    num_copy(n, r, r0);
    num_copy(n, r, p);
    double rho = rr; // rho = r0^T r

    double limit = tol * num_nrm2(n, b);
    int iteration = 0;
    int breakdown = 0; // set to 1, if we would divide by zero

    while (sqrt(rr) > limit && iteration < maxit) {
        // direction p
        num_spmv(A, p, Ap); // Ap := A*p
        double r0Ap = num_dot(n, r0, Ap);
        if (r0Ap == 0) {
            breakdown = 1;
            break;
        }
        double alpha = rho / r0Ap;
        num_axpy(n, alpha, p, x); // x := x + alpha p
        num_axpy(n, -alpha, Ap, r); // r := r - alpha A p

        // direction r. This omega minimizes the norm of r - omega A r
        num_spmv(A, r, Ar);
        double ArAr = num_dot(n, Ar, Ar);
        double omega = (ArAr > 0) ? num_dot(n, Ar, r) / ArAr : 0; // ArAr = 0: r is already zero
        num_axpy(n, omega, r, x); // x := x + omega r
        num_axpy(n, -omega, Ar, r); // r := r - omega A r

        rr = num_dot(n, r, r);
        iteration++;
        if (sqrt(rr) <= limit) break;

        // new direction p := r + beta (p - omega A p)
        double rho_new = num_dot(n, r0, r);
        if (omega == 0 || rho_new == 0) {
            breakdown = 1;
            break;
        }
        double beta = rho_new / rho * alpha / omega;
        #pragma omp parallel for if (n > 50000)
        for (int i = 0; i < n; i++) {
            p[i] = r[i] + beta * (p[i] - omega * Ap[i]);
        }
        rho = rho_new;
    }
    free(r);
    free(r0);
    free(p);
    free(Ap);
    free(Ar);

    if (breakdown) return -2;
    return (sqrt(rr) <= limit) ? iteration : -1;
}

