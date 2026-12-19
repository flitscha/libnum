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

lib.num_thomas.argtypes = [ct.c_int, f64, f64, f64, f64, f64]
lib.num_thomas.restype = ct.c_int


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


def _csr(A):
    """Build a NumCSR view of a square scipy CSR matrix (no copy if dtypes already fit)."""
    n = A.shape[0]
    assert A.shape == (n, n) and A.format == "csr"
    # The C code relies on sorted column indices within each row (e.g. num_lower_solve).
    if not A.has_sorted_indices:
        A = A.sorted_indices()
    indptr = np.ascontiguousarray(A.indptr, dtype=np.int32)
    indices = np.ascontiguousarray(A.indices, dtype=np.int32)
    data = _vec(A.data)
    M = NumCSR(
        n,
        indptr.ctypes.data_as(ct.POINTER(ct.c_int)),
        indices.ctypes.data_as(ct.POINTER(ct.c_int)),
        data.ctypes.data_as(ct.POINTER(ct.c_double)),
    )
    M._keep_alive = (indptr, indices, data)  # the struct only points into these arrays
    return M


def spmv(A, x):
    """Return y = A @ x for a square scipy.sparse CSR matrix A."""
    M = _csr(A)
    x = _vec(x)
    assert x.shape == (M.n,)
    y = np.empty(M.n)
    lib.num_spmv(M, x, y)
    return y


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
