# Finite difference weights

Code: `num_fd_weights` in `src/finite_differences.c`

**Goal:** given the points $x + o_j h$ (the integers $o_j$ are the *offsets*), find weights $w_j$ with

$$
\sum_j w_j \, u(x + o_j h) \approx h^k u^{(k)}(x)
$$

**Derivation:** write down one Taylor series per point,

$$
u(x + o_j h) = \sum_i o_j^i \, \frac{h^i}{i!} \, u^{(i)}(x),
$$

multiply by $w_j$, add them up, and sort by derivatives:

$$
\sum_i \Big( \sum_j w_j \, o_j^i \Big) \frac{h^i}{i!} \, u^{(i)}(x)
$$

Only $h^k u^{(k)}$ should be left. This gives one linear equation per derivative:

$$
\sum_j w_j \, o_j^i = \begin{cases} k! & i = k \\ 0 & i \neq k \end{cases}
\qquad i = 0, \dots, n-1
$$

With $n$ points, we can satisfy $n$ equations. The remaining terms ($i \geq n$) are the error.

**Example:** offsets $0, 1, 2$ and $k = 1$. One column per point, one line per derivative:

$$
\begin{pmatrix} 1 & 1 & 1 \\ 0 & 1 & 2 \\ 0 & 1 & 4 \end{pmatrix}
\begin{pmatrix} w_0 \\ w_1 \\ w_2 \end{pmatrix}
=
\begin{pmatrix} 0 \\ 1 \\ 0 \end{pmatrix}
\quad \Rightarrow \quad
u'(x) \approx \frac{-3u(x) + 4u(x+h) - u(x+2h)}{2h}
$$

**Order:** at least $n - k$. Symmetric offsets gain one order if $n - k$ is odd,
e.g. $(-1, 0, 1)$ with $k = 2$ has order 2.


# Derivative matrix in 1d

Code: `num_fd_matrix_1d` in `src/finite_differences.c`

Applies such a formula at every inner point: (matrix) · (values of $u$ on the grid) ≈ $u^{(k)}$ at the inner points.

- **One line and one column per grid point** ($m+2$, including the boundary). The lines of the two boundary points are empty.
- **Central formula** where it fits, i.e. if the points $i-s, \dots, i+s$ are all on the grid.
- **One-sided formula** next to the boundary: the first (or last) `order + k` points of the grid.
- All entries are divided by $h^k$, because the weights only give $h^k u^{(k)}$.

**Example:** $k = 2$, order 4, $m = 6$ (times $12h^2$):

```
  0   0   0   0   0   0   0   0    boundary (empty)
 10 -15  -4  14  -6   1   0   0    one-sided
 -1  16 -30  16  -1   0   0   0
  0  -1  16 -30  16  -1   0   0
  0   0  -1  16 -30  16  -1   0
  0   0   0  -1  16 -30  16  -1
  0   0   1  -6  14  -4 -15  10    one-sided
  0   0   0   0   0   0   0   0    boundary (empty)
```

The one-sided lines make the matrix unsymmetric, so CG is not suitable for order > 2.


# Derivative matrix in 2d and 3d

Code: `num_fd_matrix` in `src/finite_differences.c`

A derivative in $x$-direction only uses neighbours in $x$-direction, so we can reuse the lines of the 1d matrix. Only the column numbers change.

**Example:** a grid with 5 × 4 points. The neighbours of point 9 are 5, 13 (in $x$) and 8, 10 (in $y$).

```
y
^   3  7 11 15 19
|   2  6 10 14 18
|   1  5  9 13 17
|   0  4  8 12 16
 ----------------> x
```

One step in $y$-direction changes the number by 1, one step in $x$-direction by 4 (the *stride*). This is the order of a numpy array `u[i, j]` $= u(x_i, y_j)$.
