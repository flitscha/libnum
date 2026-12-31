from pathlib import Path

import matplotlib.pyplot as plt
import numlib
import numpy as np


# goal: solve -u''(x) = f(x) on [0, 1] with order 2, 4, 6, ...

def second_derivative(m, order):
    # derivative matrix: one line and one column per grid point (m+2)
    indptr, indices, data = numlib.fd_matrix_1d(m, 1 / (m + 1), 2, order).arrays

    # transform the CSR matrix into a dense matrix for now,
    # because we dont have a suitable solver yet.
    D = np.zeros((m + 2, m + 2))
    for i in range(m + 2):
        for k in range(indptr[i], indptr[i + 1]):
            D[i, indices[k]] = data[k]
    return D


def solve_poisson(f, alpha, beta, m, order):
    # boundary conditions: u(0) = alpha, u(1) = beta
    x = np.linspace(0, 1, m + 2)[1:-1]
    D = second_derivative(m, order)
    D = D[1:-1] # only the lines of the inner points
    A = -D[:, 1:-1]
    b = f(x) + D[:, 0] * alpha + D[:, -1] * beta # the boundary values are known
    return x, numlib.gauss(A, b)


# test problem with known solution

def u(x):
    return np.sin(10 * x)

def f(x):
    return 100 * np.sin(10 * x)


# plots

PLOT_DIR = Path(__file__).resolve().parent.parent / "plots"


def error_plot():
    ms = [10, 20, 40, 80, 160, 320, 640]
    hs = [1 / (m + 1) for m in ms]
    plt.figure()
    for order in [2, 4, 6]:
        errors = []
        for m in ms:
            x, v = solve_poisson(f, u(0), u(1), m, order)
            errors.append(np.max(np.abs(v - u(x))))
        plt.loglog(hs, errors, "o-", label="order " + str(order))
    plt.gca().invert_xaxis() # large h on the left, small h on the right
    plt.xlabel("h")
    plt.ylabel("max error")
    plt.legend()
    plt.savefig(PLOT_DIR / "poisson_1d_high_order_error.png", dpi=150)


def matrix_plot():
    # nonzero entries of the system matrix
    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
    for ax, order in zip(axes, [2, 4, 6]):
        ax.spy(second_derivative(15, order)[1:-1, 1:-1], markersize=6)
        ax.set_title("order " + str(order))
    fig.savefig(PLOT_DIR / "poisson_1d_high_order_matrix.png", dpi=150)


if __name__ == "__main__":
    PLOT_DIR.mkdir(exist_ok=True)
    error_plot()
    matrix_plot()
    print("plots saved to", PLOT_DIR)
    plt.show()

