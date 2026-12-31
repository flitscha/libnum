from pathlib import Path

import matplotlib.pyplot as plt
import numlib
import numpy as np

# goal: solve the 2d poisson equation -(u_xx + u_yy) = f on a rectangle, u = g on the boundary

PLOT_DIR = Path(__file__).resolve().parent.parent / "plots"


# left-hand side: -(u_xx + u_yy)
POISSON = {"xx": -1, "yy": -1}
UNIT_SQUARE = [(0, 1), (0, 1)]


# test problems

# known solution: u = exp(x) sin(pi y). The boundary values are taken from u.
def f1(x, y):
    return (np.pi ** 2 - 1) * np.exp(x) * np.sin(np.pi * y)

def u1(x, y):
    return np.exp(x) * np.sin(np.pi * y)


# f = 0, u = 1 on the top edge, u = 0 on the other edges
def f2(x, y):
    return 0.0

def g2(x, y):
    return np.where(y == 1, 1.0, 0.0)


# f = 1, u = 0 on the boundary
def f3(x, y):
    return 1.0

def g3(x, y):
    return 0.0


# experiment 1: does the error decrease like h^2?

def error_plot():
    ms = [5, 10, 20, 40, 80, 160, 320]
    hs = np.array([1 / (m + 1) for m in ms])
    errors = []
    for m in ms:
        X, Y, u = numlib.solve_pde(POISSON, f1, u1, UNIT_SQUARE, (m, m), solver=numlib.cg)
        errors.append(np.max(np.abs(u - u1(X, Y))))

    plt.figure()
    plt.loglog(hs, errors, "o-", label="exp(x) sin(pi y)")
    plt.loglog(hs, hs ** 2, "k--", label="h^2")
    plt.gca().invert_xaxis() # large h on the left, small h on the right
    plt.xlabel("h")
    plt.ylabel("max error")
    plt.legend()
    plt.savefig(PLOT_DIR / "poisson_2d_error.png", dpi=150)


# experiment 2: plot the solutions of problems 2 and 3

def solution_plot():
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    X, Y, u = numlib.solve_pde(POISSON, f2, g2, UNIT_SQUARE, (100, 100), solver=numlib.cg)
    image = axes[0].contourf(X, Y, u, 20)
    axes[0].set_title("f = 0, u = 1 on the top edge")
    fig.colorbar(image)

    X, Y, u = numlib.solve_pde(POISSON, f3, g3, [(0, 2), (0, 1)], (200, 100), solver=numlib.cg)
    image = axes[1].contourf(X, Y, u, 20)
    axes[1].set_title("f = 1, u = 0 on the boundary")
    fig.colorbar(image)

    for ax in axes:
        ax.set_aspect("equal")
    fig.savefig(PLOT_DIR / "poisson_2d_solution.png", dpi=150)


# experiment 3: which solver needs how many iterations?

def solver_plot():
    # problem 3 (f = 1, u = 0 on the boundary) on the unit square, same system for every solver
    ms = [10, 20, 40, 80]
    plt.figure()
    for name, solver in [("Jacobi", numlib.jacobi), ("Gauss-Seidel", numlib.gauss_seidel),
                         ("CG", numlib.cg)]:
        iterations = []
        for m in ms:
            h = 1 / (m + 1)
            L = numlib.pde_matrix(POISSON, (m, m), (h, h))
            known = np.full((m + 2, m + 2), True)
            known[1:-1, 1:-1] = False # inner points
            f = np.ones((m + 2) ** 2)
            u = np.zeros((m + 2) ** 2)
            A, b = numlib.insert_known(L, f, known.ravel(), u)
            v, its = solver(A, b, maxit=100_000)
            iterations.append(its)
        print(name, iterations)
        plt.loglog(ms, iterations, "o-", label=name)

    plt.xticks(ms, [str(m) for m in ms])
    plt.minorticks_off()
    plt.xlabel("m (the system has m^2 unknowns)")
    plt.ylabel("iterations")
    plt.legend()
    plt.savefig(PLOT_DIR / "poisson_2d_solvers.png", dpi=150)


if __name__ == "__main__":
    PLOT_DIR.mkdir(exist_ok=True)
    error_plot()
    solution_plot()
    solver_plot()
    print("plots saved to", PLOT_DIR)
    plt.show()

