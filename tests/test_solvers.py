"""Solver tests: compare the iterative solvers against scipy's direct solver.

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


def poisson_1d(n):
    """1D finite-difference Laplacian (Dirichlet), tridiag(-1, 2, -1)."""
    return sp.diags([-1.0, 2.0, -1.0], [-1, 0, 1], shape=(n, n), format="csr")


def diag_dominant(n):
    """Random strictly diagonally dominant matrix: Jacobi converges quickly."""
    B = sp.random(n, n, density=0.01, format="csr", random_state=2)
    d = np.asarray(abs(B).sum(axis=1)).ravel() + 1.0
    return (B + sp.diags(d)).tocsr()


def test_jacobi_diagonal_matrix():
    # Exact after one step: x = b / d.
    A = sp.diags([2.0, 4.0, 8.0], format="csr")
    b = np.array([2.0, 4.0, 8.0])
    x, it = numlib.jacobi(A, b)
    assert it > 0
    assert np.allclose(x, [1.0, 1.0, 1.0])


def test_jacobi_diag_dominant():
    A = diag_dominant(500)
    b = rng.standard_normal(500)
    x, it = numlib.jacobi(A, b, tol=1e-10)
    assert it > 0, "did not converge"
    assert np.allclose(x, spla.spsolve(A.tocsc(), b), rtol=1e-6)


def test_jacobi_poisson_1d():
    n = 30
    A = poisson_1d(n)
    b = np.ones(n)
    x, it = numlib.jacobi(A, b, tol=1e-10, maxit=100_000)
    assert it > 0, "did not converge"
    assert np.allclose(x, spla.spsolve(A.tocsc(), b), rtol=1e-6)


def test_jacobi_returns_minus_one():
    A = poisson_1d(100)
    _, it = numlib.jacobi(A, np.ones(100), tol=1e-12, maxit=5)
    assert it == -1


def test_jacobi_zero_diagonal():
    # Row 1 has no diagonal entry -> Jacobi is not applicable.
    A = sp.csr_matrix(np.array([[2.0, 1.0, 0.0], [1.0, 0.0, 1.0], [0.0, 1.0, 2.0]]))
    _, it = numlib.jacobi(A, np.ones(3))
    assert it == -2


def test_jacobi_relative_tolerance():
    # Scaling the problem must not change the iteration count.
    A = diag_dominant(200)
    b = rng.standard_normal(200)
    _, it1 = numlib.jacobi(A, b, tol=1e-8)
    _, it2 = numlib.jacobi(A, 1e6 * b, tol=1e-8)
    assert it1 > 0 and it1 == it2


def test_sor_gauss_seidel_poisson_1d():
    n = 30
    A, b = poisson_1d(n), np.ones(n)
    x, it = numlib.sor(A, b, omega=1.0, tol=1e-10, maxit=100_000)
    assert it > 0, "did not converge"
    assert np.allclose(x, spla.spsolve(A.tocsc(), b), rtol=1e-6)


def test_sor_omega_poisson_1d():
    n = 30
    A, b = poisson_1d(n), np.ones(n)
    x, it = numlib.sor(A, b, omega=1.5, tol=1e-10, maxit=100_000)
    assert it > 0, "did not converge"
    assert np.allclose(x, spla.spsolve(A.tocsc(), b), rtol=1e-6)


def test_sor_diag_dominant():
    A = diag_dominant(500)
    b = rng.standard_normal(500)
    x, it = numlib.sor(A, b, omega=1.0, tol=1e-10)
    assert it > 0, "did not converge"
    assert np.allclose(x, spla.spsolve(A.tocsc(), b), rtol=1e-6)


def test_sor_initial_guess_is_used():
    # Starting from the exact solution, one iteration must be enough.
    A, b = poisson_1d(20), np.ones(20)
    x_exact = spla.spsolve(A.tocsc(), b)
    _, it = numlib.sor(A, b, omega=1.0, x0=x_exact, tol=1e-8)
    assert it == 1


def test_sor_zero_diagonal():
    A = sp.csr_matrix(np.array([[2.0, 1.0, 0.0], [1.0, 0.0, 1.0], [0.0, 1.0, 2.0]]))
    _, it = numlib.sor(A, np.ones(3))
    assert it == -2


def test_gauss_seidel_poisson_1d():
    n = 30
    A, b = poisson_1d(n), np.ones(n)
    x, it = numlib.gauss_seidel(A, b, tol=1e-10, maxit=100_000)
    assert it > 0, "did not converge"
    assert np.allclose(x, spla.spsolve(A.tocsc(), b), rtol=1e-6)


def test_gauss_seidel_diag_dominant_nonsymmetric():
    A = diag_dominant(500)
    b = rng.standard_normal(500)
    x, it = numlib.gauss_seidel(A, b, tol=1e-10)
    assert it > 0, "did not converge"
    assert np.allclose(x, spla.spsolve(A.tocsc(), b), rtol=1e-6)


def test_gauss_seidel_equals_sor_omega_one():
    # Same method, only implemented without copying A: dividing by omega = 1.0 is exact,
    # so x and the iteration count must agree bit for bit.
    A = diag_dominant(300)
    b = rng.standard_normal(300)
    x_gs, it_gs = numlib.gauss_seidel(A, b, tol=1e-10)
    x_sor, it_sor = numlib.sor(A, b, omega=1.0, tol=1e-10)
    assert it_gs == it_sor
    assert np.array_equal(x_gs, x_sor)


def test_gauss_seidel_initial_guess_is_used():
    A, b = poisson_1d(20), np.ones(20)
    x_exact = spla.spsolve(A.tocsc(), b)
    _, it = numlib.gauss_seidel(A, b, x0=x_exact, tol=1e-8)
    assert it == 1


def test_gauss_seidel_does_not_modify_input():
    # P is A itself here, so make sure A's data is only read, never written.
    A = poisson_1d(20)
    data_before = A.data.copy()
    numlib.gauss_seidel(A, np.ones(20))
    assert np.array_equal(A.data, data_before)


def test_gauss_seidel_zero_diagonal():
    A = sp.csr_matrix(np.array([[2.0, 1.0, 0.0], [1.0, 0.0, 1.0], [0.0, 1.0, 2.0]]))
    _, it = numlib.gauss_seidel(A, np.ones(3))
    assert it == -2


def test_gauss_seidel_not_converged():
    A, b = poisson_1d(30), np.ones(30)
    _, it = numlib.gauss_seidel(A, b, tol=1e-12, maxit=5)
    assert it == -1


def test_iteration_counts_jacobi_gs_sor():
    # Theory for the 1D Poisson matrix: GS needs about half the Jacobi iterations,
    # SOR with optimal omega far fewer.
    n = 30
    A, b = poisson_1d(n), np.ones(n)
    h = 1.0 / (n + 1)
    omega_opt = 2.0 / (1.0 + np.sin(np.pi * h))
    _, it_j = numlib.jacobi(A, b, tol=1e-8, maxit=100_000)
    _, it_gs = numlib.gauss_seidel(A, b, tol=1e-8, maxit=100_000)
    _, it_sor = numlib.sor(A, b, omega=omega_opt, tol=1e-8, maxit=100_000)
    print(f"        iterations: Jacobi {it_j}, GS {it_gs}, SOR {it_sor}")
    assert 0 < it_sor < it_gs < it_j
    assert abs(it_gs / it_j - 0.5) < 0.1


if __name__ == "__main__":
    run_tests(globals())
