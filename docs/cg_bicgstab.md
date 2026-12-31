# CG and BiCGStab

Code: `num_cg` and `num_bicgstab` in `src/solvers_iterative.c`

Both solve $Ax = b$ step by step. They only need products $A \cdot$ vector, so $A$ can be large and sparse.

- `x`: the current guess
- `r` $= b - Ax$: the residual. It tells us how wrong `x` is. We stop when it is small.
- `p`: the direction of the next step

## CG

**For symmetric positive definite $A$.** Then solving $Ax = b$ is the same as finding the minimum of

$$
F(x) = \frac{1}{2} x^T A x - b^T x
$$

Picture a valley: $x$ is our position, and $r$ points downhill (it is $-\nabla F$). We start with $p = r$ and repeat:

**1. How far do we go?** Walk along $p$ to the lowest point on this line:

$$
\alpha = \frac{r^T r}{p^T A p}, \qquad x \leftarrow x + \alpha p, \qquad r \leftarrow r - \alpha A p
$$

This is "exact line search" from optimization.
Since we are optimizing a quadratic form, a single step brings us to the minimum along that direction.

**2. Where do we go next?** Going straight downhill ($p = r$) would zigzag. So we add a bit of the old direction:

$$
\beta = \frac{r_{new}^T r_{new}}{r_{old}^T r_{old}}, \qquad p \leftarrow r + \beta p
$$

This $\beta$ makes the new direction *conjugate* to the old one: $p_{new}^T A \, p_{old} = 0$.
It means that the new step does not destroy what the old step has achieved.
Because $A$ is symmetric, this then holds for *all* old directions.

**Why does conjugate prevent the zigzag?** After the step along $p_1$, we are at the lowest point in this direction:
$p_1^T r = 0$. Now we take a step along $p_2$:

$$
p_1^T r_{new} = p_1^T (r - \alpha A p_2) = 0 - \alpha \, p_1^T A \, p_2
$$

If $p_1^T A \, p_2 = 0$, this stays zero: direction $p_1$ is finished forever.
Otherwise we have to correct direction $p_1$ again, then $p_2$ again, and so on. This is the zigzag.

With $n$ unknowns, CG needs at most $n$ steps (without rounding errors). Usually far fewer are enough.

## BiCGStab

**For matrices that are not symmetric.** The valley $F$ does not help anymore: its lowest point is no longer the
solution of $Ax = b$. So we need another way to choose the step sizes. Each iteration has two steps:

- Step 1 along $p$ makes the progress, like in CG.
- Step 2 along $r$ makes the residual small.

**1. A step along $p$.** In CG, each new residual is orthogonal to all old residuals. After $n$ steps, only $r = 0$ is
possible. Without symmetry we cannot get this. Instead, we only ask for one thing: after the step, the residual is
orthogonal to the very first residual $r_0$ (standard dot product).

$$
r_0^T (r - \alpha A p) = 0
\quad \Rightarrow \quad
\alpha = \frac{r_0^T r}{r_0^T A p}, \qquad x \leftarrow x + \alpha p, \qquad r \leftarrow r - \alpha A p
$$

*Why is the same $r_0$ enough?* Each iteration multiplies $r$ by $A$ again. So testing with the same $r_0$ checks
something new each time. After at most $n$ iterations, only $r = 0$ is left, like in CG (without rounding errors).

**2. A step along $r$.** Step 1 does not minimize anything, so the residual can jump up. We repair this with a new
valley, that works for every matrix: the length of the residual, $\|b - Ax\|^2$. Its lowest point is the solution. After a step $\omega$, the squared length is a parabola in $\omega$:

$$
\|r - \omega A r\|^2 = r^T r - 2 \omega \, (Ar)^T r + \omega^2 (Ar)^T (Ar)
$$

Its lowest point is

$$
\omega = \frac{(Ar)^T r}{(Ar)^T (Ar)}, \qquad x \leftarrow x + \omega r, \qquad r \leftarrow r - \omega A r
$$

This is the "Stab" (stabilized): this step never makes the residual larger.

**3. The next direction.** Like in CG, we add a bit of the old direction to $r$:

$$
\beta = \frac{r_0^T r_{new}}{r_0^T r_{old}} \cdot \frac{\alpha}{\omega}, \qquad p \leftarrow r + \beta \, (p - \omega A p)
$$

The term $-\omega A p$ is there because step 2 changed $r$, and the old $p$ has to be changed in the same way.

## Comparison

| | CG | BiCGStab |
|---|---|---|
| matrix | symmetric positive definite | any invertible matrix |
| products with $A$ per iteration | 1 | 2 |
| helper vectors | 3 | 5 |
| guarantee | yes | no, it can break |

We use CG for the FD method of order 2. From order 4 on, the one-sided formulas at the boundary make $A$ unsymmetric, so we use BiCGStab.
