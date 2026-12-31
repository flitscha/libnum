from pathlib import Path

import matplotlib.pyplot as plt
import numlib
import numpy as np


# goal: solve -u''(x) = f(x) on [0, 1] with order 2, 4, 6, ...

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
            x, v = numlib.solve_pde({"xx": -1}, f, u, [(0, 1)], [m], order, tol=1e-13)
            errors.append(np.max(np.abs(v - u(x))))
        plt.loglog(hs, errors, "o-", label="order " + str(order))
    plt.gca().invert_xaxis() # large h on the left, small h on the right
    plt.xlabel("h")
    plt.ylabel("max error")
    plt.legend()
    plt.savefig(PLOT_DIR / "poisson_1d_high_order_error.png", dpi=150)


def matrix_plot():
    # nonzero entries of the derivative matrix (first and last line/column: boundary points)
    m = 15
    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
    for ax, order in zip(axes, [2, 4, 6]):
        indptr, indices, data = numlib.fd_matrix_1d(m, 1 / (m + 1), 2, order).arrays
        M = np.zeros((m + 2, m + 2))
        for i in range(m + 2):
            M[i, indices[indptr[i]:indptr[i + 1]]] = 1
        ax.spy(M, markersize=6)
        ax.set_title("order " + str(order))
    fig.savefig(PLOT_DIR / "poisson_1d_high_order_matrix.png", dpi=150)


if __name__ == "__main__":
    PLOT_DIR.mkdir(exist_ok=True)
    error_plot()
    matrix_plot()
    print("plots saved to", PLOT_DIR)
    plt.show()

