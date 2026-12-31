"""
ctypes bindings for build/libnum.so.

Each C function gets its signature declared and a thin Python wrapper that accepts numpy arrays.
"""

import ctypes as ct
from pathlib import Path

import numpy as np

_LIB_PATH = Path(__file__).resolve().parent.parent / "build" / "libnum.so"
lib = ct.CDLL(str(_LIB_PATH))

# A 1-D contiguous float64 array passed as `double *`.
# ndpointer validates dtype/shape/layout and raises instead of letting C crash.
f64 = np.ctypeslib.ndpointer(dtype=np.float64, ndim=1, flags="C_CONTIGUOUS")
# Same for `int *` (C int is 32 bit on all common platforms).
i32 = np.ctypeslib.ndpointer(dtype=np.int32, ndim=1, flags="C_CONTIGUOUS")


# --------- C signatures ----------------

lib.num_dot.argtypes = [ct.c_int, f64, f64]
lib.num_dot.restype = ct.c_double

lib.num_axpy.argtypes = [ct.c_int, ct.c_double, f64, f64]
lib.num_axpy.restype = None

lib.num_nrm2.argtypes = [ct.c_int, f64]
lib.num_nrm2.restype = ct.c_double

class NumCSR(ct.Structure):
    """Mirror of `num_csr` in num.h (passed by value). Holds no memory of its own."""

    _fields_ = [
        ("n", ct.c_int),
        ("indptr", ct.POINTER(ct.c_int)),
        ("indices", ct.POINTER(ct.c_int)),
        ("data", ct.POINTER(ct.c_double)),
    ]


lib.num_spmv.argtypes = [NumCSR, f64, f64]
lib.num_spmv.restype = None

lib.num_csr_add.argtypes = [ct.c_double, NumCSR, ct.c_double, NumCSR, i32, i32, f64]
lib.num_csr_add.restype = None

lib.num_lower_solve.argtypes = [NumCSR, f64, f64]
lib.num_lower_solve.restype = ct.c_int

lib.num_jacobi.argtypes = [NumCSR, f64, f64, ct.c_double, ct.c_int]
lib.num_jacobi.restype = ct.c_int

lib.num_sor.argtypes = [NumCSR, f64, f64, ct.c_double, ct.c_double, ct.c_int]
lib.num_sor.restype = ct.c_int

lib.num_gauss_seidel.argtypes = [NumCSR, f64, f64, ct.c_double, ct.c_int]
lib.num_gauss_seidel.restype = ct.c_int

lib.num_cg.argtypes = [NumCSR, f64, f64, ct.c_double, ct.c_int]
lib.num_cg.restype = ct.c_int

lib.num_bicgstab.argtypes = [NumCSR, f64, f64, ct.c_double, ct.c_int]
lib.num_bicgstab.restype = ct.c_int

lib.num_thomas.argtypes = [ct.c_int, f64, f64, f64, f64, f64]
lib.num_thomas.restype = ct.c_int

lib.num_gauss_inplace.argtypes = [ct.c_int, f64, f64]
lib.num_gauss_inplace.restype = ct.c_int

lib.num_fd_weights.argtypes = [ct.c_int, i32, ct.c_int, f64]
lib.num_fd_weights.restype = ct.c_int

lib.num_fd_matrix_1d.argtypes = [ct.c_int, ct.c_double, ct.c_int, ct.c_int, i32, i32, f64]
lib.num_fd_matrix_1d.restype = ct.c_int

lib.num_fd_matrix.argtypes = [ct.c_int, i32, ct.c_double, ct.c_int, ct.c_int, ct.c_int, i32, i32, f64]
lib.num_fd_matrix.restype = ct.c_int

lib.num_insert_known.argtypes = [NumCSR, f64, i32, f64, i32, i32, f64, f64]
lib.num_insert_known.restype = ct.c_int


# -------- Python wrappers -------------

def _vec(x):
    """Convert any array-like to a contiguous float64 array"""
    return np.ascontiguousarray(x, dtype=np.float64)


def dot(x, y):
    x, y = _vec(x), _vec(y)
    assert x.shape == y.shape
    return lib.num_dot(x.size, x, y)


def axpy(a, x, y):
    """
    y <- a*x + y, in place.

    y is deliberately not passed through _vec: a conversion would create a
    copy, C would write into the copy and the caller's y would stay unchanged.
    """
    x = _vec(x)
    assert x.shape == y.shape
    lib.num_axpy(x.size, a, x, y)


def norm2(x):
    x = _vec(x)
    return lib.num_nrm2(x.size, x)


def _make_csr(n, indptr, indices, data):
    """Wrap three numpy arrays (int32, int32, float64) as a NumCSR."""
    M = NumCSR(
        n,
        indptr.ctypes.data_as(ct.POINTER(ct.c_int)),
        indices.ctypes.data_as(ct.POINTER(ct.c_int)),
        data.ctypes.data_as(ct.POINTER(ct.c_double)),
    )
    M.arrays = (indptr, indices, data)  # the struct only points into these arrays: keep them alive
    return M


def _csr(A):
    """
    Return A as NumCSR. A is either a NumCSR already (e.g. from fd_matrix),
    or a square scipy CSR matrix (no copy if dtypes already fit).
    """
    if isinstance(A, NumCSR):
        return A
    n = A.shape[0]
    assert A.shape == (n, n) and A.format == "csr"
    # The C code relies on sorted column indices within each row (e.g. num_lower_solve).
    if not A.has_sorted_indices:
        A = A.sorted_indices()
    indptr = np.ascontiguousarray(A.indptr, dtype=np.int32)
    indices = np.ascontiguousarray(A.indices, dtype=np.int32)
    return _make_csr(n, indptr, indices, _vec(A.data))


def spmv(A, x):
    """Return y = A @ x for a square scipy.sparse CSR matrix A."""
    M = _csr(A)
    x = _vec(x)
    assert x.shape == (M.n,)
    y = np.empty(M.n)
    lib.num_spmv(M, x, y)
    return y


def csr_add(a, A, b, B):
    """Return the matrix a*A + b*B (a, b: numbers)."""
    A, B = _csr(A), _csr(B)
    assert A.n == B.n
    size = A.indptr[A.n] + B.indptr[B.n]  # upper bound for the number of entries
    indptr = np.empty(A.n + 1, dtype=np.int32)
    indices = np.empty(size, dtype=np.int32)
    data = np.empty(size)
    lib.num_csr_add(a, A, b, B, indptr, indices, data)
    return _make_csr(A.n, indptr, indices, data)


def jacobi(A, b, x0=None, tol=1e-8, maxit=10_000):
    """
    Solve A x = b with the Jacobi iteration.
    Returns (x, iterations)
    iterations = -1 means not converged within maxit
    """
    M = _csr(A)
    n = M.n
    b = _vec(b)
    assert b.shape == (n,)
    x = np.zeros(n) if x0 is None else np.array(x0, dtype=np.float64)  # always a fresh copy
    it = lib.num_jacobi(M, b, x, tol, maxit)
    return x, it


def lower_solve(A, b):
    """
    Solve L x = b, L = lower triangle of A (including the diagonal)
    entries above the diagonal are ignored.
    """
    M = _csr(A)
    n = M.n
    b = _vec(b)
    assert b.shape == (n,)
    x = np.empty(n)
    status = lib.num_lower_solve(M, b, x)
    if status == -1:
        raise ValueError("missing diagonal entry")
    if status == -2:
        raise ValueError("diagonal entry too small")
    return x


def sor(A, b, omega=1.0, x0=None, tol=1e-8, maxit=10_000):
    """
    Solve A x = b with SOR (omega = 1: Gauss-Seidel).
    Returns (x, iterations)
    iterations = -1: not converged, -2: zero on the diagonal.
    """
    M = _csr(A)
    n = M.n
    b = _vec(b)
    assert b.shape == (n,)
    x = np.zeros(n) if x0 is None else np.array(x0, dtype=np.float64)
    it = lib.num_sor(M, b, x, omega, tol, maxit)
    return x, it


def gauss_seidel(A, b, x0=None, tol=1e-8, maxit=10_000):
    """
    Solve A x = b with Gauss-Seidel (same as SOR with omega = 1, but without copying A).
    Returns (x, iterations)
    iterations = -1: not converged, -2: zero on the diagonal.
    """
    M = _csr(A)
    n = M.n
    b = _vec(b)
    assert b.shape == (n,)
    x = np.zeros(n) if x0 is None else np.array(x0, dtype=np.float64)
    it = lib.num_gauss_seidel(M, b, x, tol, maxit)
    return x, it



def cg(A, b, x0=None, tol=1e-8, maxit=10_000):
    """
    Solve A x = b with the conjugate gradient method (A must be symmetric positive definite).
    Returns (x, iterations)
    iterations = -1: not converged, -2: p^T A p <= 0 (A not SPD).
    """
    M = _csr(A)
    n = M.n
    b = _vec(b)
    assert b.shape == (n,)
    x = np.zeros(n) if x0 is None else np.array(x0, dtype=np.float64)
    it = lib.num_cg(M, b, x, tol, maxit)
    return x, it


def bicgstab(A, b, x0=None, tol=1e-8, maxit=10_000):
    """
    Solve A x = b with BiCGStab (like cg, but A does not have to be symmetric).
    Returns (x, iterations)
    iterations = -1: not converged, -2: breakdown (division by zero).
    """
    M = _csr(A)
    n = M.n
    b = _vec(b)
    assert b.shape == (n,)
    x = np.zeros(n) if x0 is None else np.array(x0, dtype=np.float64)
    it = lib.num_bicgstab(M, b, x, tol, maxit)
    return x, it


def thomas(a, d, c, b):
    """
    Solve a tridiagonal system with the Thomas algorithm.
    d is the diagonal; a and c are the off-diagonals; b is the vector on the RHS.
    a, d, c may also be scalars (constant diagonals)
    """
    b = _vec(b)
    n = b.size
    a, d, c = (_vec(np.broadcast_to(v, (n,))) for v in (a, d, c))
    x = np.empty(n)
    if lib.num_thomas(n, a, d, c, b, x) == -2:
        raise ValueError("zero pivot")
    return x


def gauss(A, b):
    """Solve A x = b for a small dense matrix A (2d array). A and b are not changed."""
    x = np.array(b, dtype=np.float64)
    n = x.size
    A = np.array(A, dtype=np.float64) # copy, because C overwrites it
    assert A.shape == (n, n)
    if lib.num_gauss_inplace(n, A.ravel(), x) != 0:
        raise ValueError("the matrix is singular")
    return x


def fd_weights(offsets, k):
    """
    Weights w of the finite difference formula u^(k)(x) = sum_j w[j] u(x + offsets[j] h) / h^k.
    Example: fd_weights([-1, 0, 1], 2) gives [1, -2, 1].
    """
    offsets = np.array(offsets, dtype=np.int32)
    w = np.empty(offsets.size)
    if lib.num_fd_weights(offsets.size, offsets, k, w) != 0:
        raise ValueError("the offsets must be distinct, and more than k")
    return w


def fd_matrix_1d(m, h, k, order=2):
    """
    Matrix of the k-th derivative on a 1d grid with m inner points, error O(h^order).
    One line and one column per grid point (m+2). The lines of the two boundary points are empty.
    Returns a NumCSR.
    """
    size = m * (order + k)  # upper bound for the number of entries
    indptr = np.empty(m + 3, dtype=np.int32)
    indices = np.empty(size, dtype=np.int32)
    data = np.empty(size)
    if lib.num_fd_matrix_1d(m, h, k, order, indptr, indices, data) != 0:
        raise ValueError("order must be even, and the grid needs at least order + k points")
    return _make_csr(m + 2, indptr, indices, data)


def fd_matrix(m, h, axis, k, order=2):
    """
    Matrix of the k-th derivative in one direction (axis = 0, 1, 2 for x, y, z).
    m: number of inner points in each direction, e.g. (mx, my).
    h: step size in direction axis.
    One line and one column per grid point. The lines of all boundary points are empty.
    The points are numbered in lexicographic order, like the numpy array u[i, j] = u(x_i, y_j).
    Returns a NumCSR.
    """
    m = np.array(m, dtype=np.int32)
    n = int(np.prod(m + 2))  # number of grid points
    size = int(np.prod(m)) * (order + k)  # upper bound for the number of entries
    indptr = np.empty(n + 1, dtype=np.int32)
    indices = np.empty(size, dtype=np.int32)
    data = np.empty(size)
    if lib.num_fd_matrix(m.size, m, h, axis, k, order, indptr, indices, data) != 0:
        raise ValueError("order must be even, and the grid needs at least order + k points")
    return _make_csr(n, indptr, indices, data)


def insert_known(L, f, known, u):
    """
    L u = f, where some values of u are already known (known: array of True/False).
    Returns the system (A, b) for the unknown values.
    """
    n = np.count_nonzero(np.logical_not(known))  # number of unknowns
    nnz = L.indptr[L.n]  # upper bound for the number of entries
    indptr = np.empty(n + 1, dtype=np.int32)
    indices = np.empty(nnz, dtype=np.int32)
    data = np.empty(nnz)
    b = np.empty(n)
    known = np.ascontiguousarray(known, dtype=np.int32)
    lib.num_insert_known(L, _vec(f), known, _vec(u), indptr, indices, data, b)
    return _make_csr(n, indptr, indices, data), b


def pde_matrix(equation, m, h, order=2):
    """
    returns the Matrix L that approximates the differencial operator of the given equation.
    equation: the keys are the derivatives ("x", "xx", "y", "yy", ...), the values are numbers.
    (Attention: mixed derivatives are not yet supported)
    m, h: number of inner points and step size in each direction, e.g. (mx, my) and (hx, hy).
    """
    n = int(np.prod(np.array(m) + 2))
    # start with an empty matrix, and add one derivative after the other
    L = _make_csr(n, np.zeros(n + 1, dtype=np.int32), np.zeros(0, dtype=np.int32), np.zeros(0))
    for name, factor in equation.items():
        if name not in ["x" * len(name), "y" * len(name), "z" * len(name)]:
            raise ValueError("unknown derivative: " + name)
        axis = "xyz".index(name[0]) # 0,1 or 2
        D = fd_matrix(m, h[axis], axis, len(name), order)
        L = csr_add(1, L, factor, D)
    return L


def solve_pde(equation, f, g, box, m, order=2, solver=bicgstab, tol=1e-12, maxit=100_000):
    """
    Solve a linear pde in 1d, 2d or 3d, with u = g on the boundary.
    Example: -(u_xx + u_yy) = f for 0 < x < 2, 0 < y < 1, with 40 * 20 inner points:
        X, Y, u = solve_pde({"xx": -1, "yy": -1}, f, g, [(0, 2), (0, 1)], (40, 20), order=4)

    equation: left-hand side, see pde_matrix.
    f, g: functions of x, or (x, y), or (x, y, z).
    Returns the coordinates and u at all grid points, in 2d with u[i, j] = u(x_i, y_j).
    """
    dim = len(box)

    # create the grid
    lines = [np.linspace(box[a][0], box[a][1], m[a] + 2) for a in range(dim)]
    h = [line[1] - line[0] for line in lines]
    grid = np.meshgrid(*lines, indexing="ij")
    shape = grid[0].shape

    # u is known on the boundary
    known = np.full(shape, True)
    known[(slice(1, -1),) * dim] = False # inner points
    u = np.where(known, g(*grid), 0.0)

    # linear system for the inner points
    L = pde_matrix(equation, m, h, order)
    F = np.broadcast_to(f(*grid), shape) # f may also return a constant
    A, b = insert_known(L, F.ravel(), known.ravel(), u.ravel()) # ravel() flattens the array

    # solve it
    v, iterations = solver(A, b, tol=tol, maxit=maxit)
    if iterations < 0:
        raise RuntimeError("the linear solver did not converge")
    u[~known] = v
    return *grid, u

