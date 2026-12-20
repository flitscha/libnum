from pathlib import Path

import matplotlib.pyplot as plt
import numlib
import numpy as np


# goal: solve the 1d poisson equation u''(x) = -f(x)

# to check the solution, we start with an function for u and calculate the corresponding f.
# The solver gets f as input, and we compare the output with the exact solution.

def solve_poisson(f, x_min, x_max, N, alpha=0, beta=0):
    # solve u''(x) = -f(x) in the interval [x_min, x_max] using N intermediate points
    # boundary conditions: u(x_min) = alpha, u(x_max) = beta
    h = (x_max - x_min) / (N + 1)
    grid_points = np.linspace(x_min, x_max, N + 2)[1:-1] # drop the two boundary points
    b = f(grid_points) * h * h
    b[0] += alpha
    b[-1] += beta
    u = numlib.thomas(-1, 2, -1, b)
    return grid_points, u


def max_error(result, expected):
    return np.max(np.abs(result - expected))


# test problems (pairs f, exact u)

# 1) smooth: u = sin(pi x)
def f1(x):
    return np.pi ** 2 * np.sin(np.pi * x)

def u1(x):
    return np.sin(np.pi * x)


# 2) constant f = 1: u = x (1 - x) / 2 is a parabola.
def f2(x):
    return np.ones_like(x)

def u2(x):
    return x * (1 - x) / 2


# 3) steep boundary layer at x = 0: u = exp(-x / 0.05)
def f3(x):
    return -np.exp(-x / 0.05) / 0.05 ** 2

def u3(x):
    return np.exp(-x / 0.05)


TESTS = [
    ("sin(pi x)", f1, u1),
    ("f = 1 (parabola)", f2, u2),
    ("exp(-x/0.05)", f3, u3),
]


# ---------------- plots (written by Claude) -----------------

PLOT_DIR = Path(__file__).resolve().parent.parent / "plots"


def error_plot():
    # max error against h, for every test problem
    Ns = [10 * 2 ** k for k in range(21)]  # 10 ... 10 million
    hs = [1 / (N + 1) for N in Ns]
    plt.figure()
    for name, f, u in TESTS:
        errors = []
        for N in Ns:
            x, v = solve_poisson(f, 0, 1, N, u(0), u(1))
            errors.append(max_error(v, u(x)))
        plt.loglog(hs, errors, "o-", label=name)

    hs = np.array(hs)
    plt.loglog(hs, hs ** 2, "k--", label="h^2")
    plt.gca().invert_xaxis()  # large h on the left, small h on the right
    plt.xlabel("h")
    plt.ylabel("max error")
    plt.legend()
    plt.savefig(PLOT_DIR / "poisson_1d_error.png", dpi=150)


def solution_plot():
    # plot solutions for problem 3
    Ns = [5, 10, 20]
    x_fine = np.linspace(0, 1, 1000)
    fig, axes = plt.subplots(1, len(Ns), figsize=(12, 4))
    for ax, N in zip(axes, Ns):
        x, v = solve_poisson(f3, 0, 1, N, u3(0), u3(1))
        ax.plot(x_fine, u3(x_fine), "k-", label="exact")
        ax.plot(x, v, "o", color="tab:red", label="numerical")
        ax.set_title("N = " + str(N))
        ax.legend()
    fig.savefig(PLOT_DIR / "poisson_1d_solution.png", dpi=150)


if __name__ == "__main__":
    PLOT_DIR.mkdir(exist_ok=True)
    error_plot()
    solution_plot()
    print("plots saved to", PLOT_DIR)
    plt.show()

