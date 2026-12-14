"""Level 1 tests: compare the C kernels against numpy.

Run with `make test`. Every function named test_* is executed.
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "python"))
import numlib  # noqa: E402
from runner import run_tests  # noqa: E402

rng = np.random.default_rng(0)


def test_dot():
    x, y = rng.standard_normal(1000), rng.standard_normal(1000)
    assert np.isclose(numlib.dot(x, y), x @ y)


def test_axpy():
    x, y = rng.standard_normal(1000), rng.standard_normal(1000)
    expected = 2.5 * x + y
    numlib.axpy(2.5, x, y)  # in place
    assert np.allclose(y, expected)


def test_norm2():
    x = rng.standard_normal(1000)
    assert np.isclose(numlib.norm2(x), np.linalg.norm(x))


if __name__ == "__main__":
    run_tests(globals())
