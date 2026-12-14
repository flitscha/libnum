"""Sparse kernel tests: compare num_spmv against scipy.

Run with `make test`. Every function named test_* is executed.
"""

import sys
from pathlib import Path

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "python"))
import numlib  # noqa: E402
from runner import run_tests  # noqa: E402

rng = np.random.default_rng(0)


def test_spmv_small():
    # The 3x3 example from the explanation.
    A = sp.csr_matrix(np.array([[4.0, -1, 0], [-1, 4, -1], [0, -1, 4]]))
    x = np.array([1.0, 2.0, 3.0])
    assert np.allclose(numlib.spmv(A, x), A @ x)


def test_spmv_empty_row():
    A = sp.csr_matrix(np.array([[4.0, -1, 0], [0, 0, 0], [0, -1, 4]]))
    x = np.array([1.0, 2.0, 3.0])
    assert np.allclose(numlib.spmv(A, x), A @ x)


def test_spmv_empty_last_row():
    A = sp.csr_matrix(np.array([[4.0, -1, 0], [-1, 4, -1], [0, 0, 0]]))
    x = np.array([1.0, 2.0, 3.0])
    assert np.allclose(numlib.spmv(A, x), A @ x)


def test_spmv_random():
    n = 2000
    A = sp.random(n, n, density=0.005, format="csr", random_state=1)
    x = rng.standard_normal(n)
    assert np.allclose(numlib.spmv(A, x), A @ x)


def test_spmv_poisson_2d():
    # 5-point Laplacian on a 50x50 grid: the matrix we will actually solve with.
    m = 50
    T = sp.diags([-1.0, 2.0, -1.0], [-1, 0, 1], shape=(m, m))
    A = (sp.kron(sp.eye(m), T) + sp.kron(T, sp.eye(m))).tocsr()
    x = rng.standard_normal(m * m)
    assert np.allclose(numlib.spmv(A, x), A @ x)


def _check_lower_solve(A):
    b = rng.standard_normal(A.shape[0])
    expected = spla.spsolve_triangular(sp.tril(A, format="csr"), b, lower=True)
    assert np.allclose(numlib.lower_solve(A, b), expected)


def test_lower_solve_poisson():
    T = sp.diags([-1.0, 2.0, -1.0], [-1, 0, 1], shape=(100, 100), format="csr")
    _check_lower_solve(T)


def test_lower_solve_ignores_upper_part():
    n = 300
    A = sp.random(n, n, density=0.02, format="csr", random_state=3) + 5 * sp.eye(n)
    _check_lower_solve(A.tocsr())


def test_lower_solve_unsorted_indices():
    # Same matrix, but column indices inside each row in reverse order.
    A = sp.csr_matrix(np.array([[4.0, 0, 0], [-1, 4, 1], [2, -1, 4]]))
    for i in range(3):
        s, e = A.indptr[i], A.indptr[i + 1]
        A.indices[s:e] = A.indices[s:e][::-1].copy()
        A.data[s:e] = A.data[s:e][::-1].copy()
    A.has_sorted_indices = False
    _check_lower_solve(A)


def test_lower_solve_missing_diagonal():
    A = sp.csr_matrix(np.array([[4.0, 0, 0], [-1, 0, 0], [0, -1, 4]]))
    try:
        numlib.lower_solve(A, np.ones(3))
    except ValueError:
        return
    raise AssertionError("expected ValueError for missing diagonal")


def test_lower_solve_missing_diagonal_last_row():
    # Last row has no diagonal and ends the array: must not read past the end.
    A = sp.csr_matrix(np.array([[4.0, 0, 0], [-1, 4, 0], [1, -1, 0]]))
    try:
        numlib.lower_solve(A, np.ones(3))
    except ValueError:
        return
    raise AssertionError("expected ValueError for missing diagonal")


if __name__ == "__main__":
    run_tests(globals())
