r"""Linear algebraic systems :math:`[A]\{X\} = \{B\}` (Lectures 8–10, Chapra Part Three).

Readable implementations of the methods of the course: elementary row operations,
Jacobi and Gauss–Seidel iteration, naive Gauss elimination, partial pivoting,
Gauss–Jordan elimination, LU decomposition with forward/back substitution, the
matrix inverse via LU, and condition numbers.

The elimination loops over the pivot rows are explicit; the operations on whole
rows use NumPy, so that systems with a few hundred equations can be solved in
the browser.  For production work use :func:`numpy.linalg.solve` (LAPACK).

Row-operation helpers use **row numbers starting at 1**, as in the lecture notes
(``row_replace(M, 2, 1, 0.5)`` means :math:`r_2 \to r_2 + 0.5\,r_1`).
"""
from __future__ import annotations

import math

import numpy as np

from .errors import ConvergenceError, InputError, NumericalError

__all__ = [
    "augment", "system_latex", "row_swap", "row_scale", "row_replace",
    "iteration_formulas", "jacobi_step", "gauss_seidel_step", "jacobi", "gauss_seidel",
    "back_substitution", "forward_substitution", "naive_gauss", "gauss_pivot", "gauss_jordan",
    "elimination_flops", "random_system",
    "lu_decompose", "lu_solve", "inverse_lu", "row_sum_norm", "scale_rows", "condition_number",
]

__lectures__ = {
    "augment": [8, 9], "system_latex": [8], "row_swap": [8], "row_scale": [8, 9], "row_replace": [8, 9, 10],
    "iteration_formulas": [8], "jacobi_step": [8], "gauss_seidel_step": [8], "jacobi": [8],
    "gauss_seidel": [8], "back_substitution": [8, 10], "forward_substitution": [10],
    "naive_gauss": [8, 9], "gauss_pivot": [9], "gauss_jordan": [9], "elimination_flops": [9],
    "random_system": [9, 10], "lu_decompose": [10], "lu_solve": [10], "inverse_lu": [10],
    "row_sum_norm": [10], "scale_rows": [10], "condition_number": [10],
}


def _square(A):
    A = np.array(A, dtype=float)
    if A.ndim != 2 or A.shape[0] != A.shape[1]:
        raise InputError(f"[A] must be a square matrix, got shape {A.shape}")
    return A


def _system(A, b):
    A = _square(A)
    b = np.array(b, dtype=float).reshape(-1)
    if b.size != A.shape[0]:
        raise InputError(f"{{B}} has {b.size} entries but [A] has {A.shape[0]} rows")
    return A, b


# ---------------------------------------------------------------------------
# representation and row operations (Lecture 8)
# ---------------------------------------------------------------------------

def augment(A, b):
    """Augmented matrix ``[A | B]``.

    Examples
    --------
    >>> augment([[2, -1], [1, 3]], [1, 2]).tolist()
    [[2.0, -1.0, 1.0], [1.0, 3.0, 2.0]]
    """
    A = np.array(A, dtype=float)
    b = np.array(b, dtype=float).reshape(A.shape[0], -1)
    return np.hstack([A, b])


def system_latex(aug, names=None, digits=6) -> str:
    r"""LaTeX of the linear system represented by an augmented matrix (for display)."""
    aug = np.asarray(aug, dtype=float)
    n = aug.shape[1] - 1
    names = names or [f"x_{{{j + 1}}}" for j in range(n)]
    rows = []
    for r in aug:
        terms = ""
        for c, name in zip(r[:-1], names):
            if abs(c) < 1e-14:
                continue
            mag = f"{abs(c):.{digits}g}"
            sign = ("-" if c < 0 else "") if not terms else (" - " if c < 0 else " + ")
            terms += f"{sign}{'' if mag == '1' else mag}\\,{name}"
        rows.append(f"{terms or '0'} &= {r[-1]:.{digits}g}")
    return r"\begin{aligned}" + r"\\ ".join(rows) + r"\end{aligned}"


def row_swap(M, order):
    """Reorder the rows: ``order`` lists the old row numbers (1-based) in their new order.

    Examples
    --------
    >>> row_swap([[1, 1], [2, 2], [3, 3]], [3, 1, 2]).tolist()
    [[3.0, 3.0], [1.0, 1.0], [2.0, 2.0]]
    """
    M = np.array(M, dtype=float)
    idx = [int(k) - 1 for k in order]
    if sorted(idx) != list(range(M.shape[0])):
        raise InputError(f"{order} is not a permutation of the row numbers 1..{M.shape[0]}")
    return M[idx]


def row_scale(M, factors):
    """Multiply row *i* by ``factors[i]`` (scaling / normalization).

    Examples
    --------
    >>> row_scale([[1, 2], [3, 4]], [2, 0.5]).tolist()
    [[2.0, 4.0], [1.5, 2.0]]
    """
    M = np.array(M, dtype=float)
    f = np.asarray(factors, dtype=float).reshape(-1, 1)
    if np.any(f == 0):
        raise InputError("a row may not be multiplied by zero")
    return M * f


def row_replace(M, passive: int, active: int, coeff: float):
    r"""Row replacement :math:`r_p \to r_p + c\,r_a` (row numbers start at 1).

    Examples
    --------
    >>> row_replace([[20, -10, 19.62], [-10, 20, 29.43]], 2, 1, 0.5).tolist()
    [[20.0, -10.0, 19.62], [0.0, 15.0, 39.24]]
    """
    M = np.array(M, dtype=float)
    M[passive - 1] = M[passive - 1] + coeff * M[active - 1]
    return M


# ---------------------------------------------------------------------------
# iterative methods (Lecture 8)
# ---------------------------------------------------------------------------

def iteration_formulas(A, b):
    r"""Coefficients of the iteration formulas :math:`x_i = (b_i - \sum_{j\ne i} a_{ij}x_j)/a_{ii}`.

    Returns ``(c, T)`` with :math:`x_i = c_i + \sum_j T_{ij}x_j` (``T`` has a zero diagonal).

    Examples
    --------
    >>> c, T = iteration_formulas([[20, -10, 0], [-10, 20, -10], [0, -10, 10]], [19.62, 29.43, 24.525])
    >>> c.round(4).tolist(), T[1].tolist()
    ([0.981, 1.4715, 2.4525], [0.5, 0.0, 0.5])
    """
    A, b = _system(A, b)
    d = np.diag(A)
    if np.any(d == 0):
        raise NumericalError("a diagonal element is zero: reorder the equations first")
    T = -A / d[:, None]
    np.fill_diagonal(T, 0.0)
    return b / d, T


def jacobi_step(A, b, x):
    """One Jacobi iteration: all components are updated from the **old** values.

    Examples
    --------
    >>> A, b = [[20, -10, 0], [-10, 20, -10], [0, -10, 10]], [19.62, 29.43, 24.525]
    >>> jacobi_step(A, b, [0, 0, 0]).round(4).tolist()
    [0.981, 1.4715, 2.4525]
    """
    c, T = iteration_formulas(A, b)
    return c + T @ np.asarray(x, dtype=float)


def gauss_seidel_step(A, b, x):
    """One Gauss–Seidel iteration: each new component is used immediately.

    Examples
    --------
    >>> A, b = [[20, -10, 0], [-10, 20, -10], [0, -10, 10]], [19.62, 29.43, 24.525]
    >>> gauss_seidel_step(A, b, [0, 0, 0]).round(4).tolist()
    [0.981, 1.962, 4.4145]
    """
    c, T = iteration_formulas(A, b)
    x = np.array(x, dtype=float)
    for i in range(x.size):
        x[i] = c[i] + T[i] @ x
    return x


def _iterate(step, A, b, x0, es, max_iter, raise_on_failure):
    x = np.zeros(len(b)) if x0 is None else np.array(x0, dtype=float)
    history = [x.copy()]
    ea = math.inf
    for _ in range(int(max_iter)):
        new = step(A, b, x)
        with np.errstate(divide="ignore", invalid="ignore"):
            rel = np.where(new != 0, np.abs((new - x) / new), np.abs(new - x))
        ea = float(np.max(rel))
        history.append(new)
        x = new
        if not np.all(np.isfinite(x)):
            break
        if ea <= es:
            return x, np.array(history)
    if raise_on_failure:
        raise ConvergenceError(f"no convergence to es = {es} in {max_iter} iterations", np.array(history))
    return x, np.array(history)


def jacobi(A, b, x0=None, es: float = 1e-8, max_iter: int = 500, raise_on_failure: bool = False):
    """Jacobi iteration; returns ``(x, history)`` (``history[k]`` = estimate after k iterations)."""
    return _iterate(jacobi_step, A, b, x0, es, max_iter, raise_on_failure)


def gauss_seidel(A, b, x0=None, es: float = 1e-8, max_iter: int = 500, raise_on_failure: bool = False):
    """Gauss–Seidel iteration; returns ``(x, history)``.

    Examples
    --------
    >>> A, b = [[20, -10, 0], [-10, 20, -10], [0, -10, 10]], [19.62, 29.43, 24.525]
    >>> gauss_seidel(A, b, es=1e-10)[0].round(4).tolist()
    [7.3575, 12.753, 15.2055]
    """
    return _iterate(gauss_seidel_step, A, b, x0, es, max_iter, raise_on_failure)


# ---------------------------------------------------------------------------
# elimination methods (Lectures 8–9)
# ---------------------------------------------------------------------------

def back_substitution(U, d):
    r"""Solve an upper-triangular system :math:`[U]\{X\} = \{D\}`.

    Examples
    --------
    >>> back_substitution([[20, -10, 0], [0, 15, -10], [0, 0, 10/3]], [19.62, 39.24, 50.685]).round(4).tolist()
    [7.3575, 12.753, 15.2055]
    """
    U, d = _system(U, d)
    n = d.size
    x = np.zeros(n)
    for i in range(n - 1, -1, -1):
        if U[i, i] == 0:
            raise NumericalError(f"zero diagonal element in row {i + 1} during back substitution")
        x[i] = (d[i] - U[i, i + 1:] @ x[i + 1:]) / U[i, i]
    return x


def forward_substitution(L, b):
    r"""Solve a lower-triangular system :math:`[L]\{D\} = \{B\}` (Eq. 10.8).

    Examples
    --------
    >>> forward_substitution([[1, 0, 0], [-0.5, 1, 0], [0, -2/3, 1]], [19.62, 29.43, 24.525]).round(4).tolist()
    [19.62, 39.24, 50.685]
    """
    L, b = _system(L, b)
    n = b.size
    d = np.zeros(n)
    for i in range(n):
        if L[i, i] == 0:
            raise NumericalError(f"zero diagonal element in row {i + 1} during forward substitution")
        d[i] = (b[i] - L[i, :i] @ d[:i]) / L[i, i]
    return d


def naive_gauss(A, b, return_upper: bool = False):
    r"""Naive Gauss elimination (no pivoting) followed by back substitution (Chapra §9.2).

    Fails with :class:`NumericalError` on a zero pivot and gives wrong results for tiny pivots.

    Examples
    --------
    >>> A, b = [[20, -10, 0], [-10, 20, -10], [0, -10, 10]], [19.62, 29.43, 24.525]
    >>> naive_gauss(A, b).round(4).tolist()
    [7.3575, 12.753, 15.2055]
    >>> naive_gauss([[1e-17, 2], [1, -1]], [4, 1]).tolist()      # round-off disaster
    [0.0, 2.0]
    """
    A, b = _system(A, b)
    n = b.size
    for k in range(n - 1):
        if A[k, k] == 0:
            raise NumericalError(f"zero pivot a[{k + 1},{k + 1}]: naive Gauss elimination divides by zero")
        for i in range(k + 1, n):
            factor = A[i, k] / A[k, k]
            A[i, k:] -= factor * A[k, k:]
            b[i] -= factor * b[k]
    x = back_substitution(A, b)
    return (x, A, b) if return_upper else x


def gauss_pivot(A, b):
    r"""Gauss elimination with **partial pivoting** (Chapra §9.4).

    Before eliminating column *k*, the row with the largest :math:`|a_{ik}|`
    (:math:`i \ge k`) is swapped into the pivot position.

    Examples
    --------
    >>> gauss_pivot([[1e-17, 2], [1, -1]], [4, 1]).round(12).tolist()
    [3.0, 2.0]
    >>> gauss_pivot([[0, 2, 3], [4, 6, 7], [2, -3, 6]], [8, -3, 5]).round(6).tolist()
    [-5.423913, 0.021739, 2.652174]
    """
    A, b = _system(A, b)
    n = b.size
    for k in range(n - 1):
        p = k + int(np.argmax(np.abs(A[k:, k])))
        if A[p, k] == 0:
            raise NumericalError("the matrix is singular")
        if p != k:
            A[[k, p]] = A[[p, k]]
            b[[k, p]] = b[[p, k]]
        factors = A[k + 1:, k] / A[k, k]
        A[k + 1:, k:] -= np.outer(factors, A[k, k:])
        b[k + 1:] -= factors * b[k]
    if A[-1, -1] == 0:
        raise NumericalError("the matrix is singular")
    return back_substitution(A, b)


def gauss_jordan(A, b, return_matrix: bool = False):
    r"""Gauss–Jordan elimination with partial pivoting: reduces ``[A | B]`` to ``[I | X]``.

    Examples
    --------
    >>> A, b = [[20, -10, 0], [-10, 20, -10], [0, -10, 10]], [19.62, 29.43, 24.525]
    >>> gauss_jordan(A, b).round(4).tolist()
    [7.3575, 12.753, 15.2055]
    """
    M = augment(*_system(A, b))
    n = M.shape[0]
    for k in range(n):
        p = k + int(np.argmax(np.abs(M[k:, k])))
        if M[p, k] == 0:
            raise NumericalError("the matrix is singular")
        if p != k:
            M[[k, p]] = M[[p, k]]
        M[k] /= M[k, k]                                  # normalize the pivot row
        others = np.arange(n) != k
        M[others] -= np.outer(M[others, k], M[k])        # eliminate above AND below
    return (M[:, -1].copy(), M) if return_matrix else M[:, -1].copy()


def elimination_flops(n: int) -> dict:
    r"""Approximate flop counts (Chapra §9.2.1, §9.7, §10.1.2) for ``n`` equations.

    Examples
    --------
    >>> elimination_flops(10)["gauss"]
    805.0
    """
    n = float(n)
    return {"gauss": 2 * n ** 3 / 3 + 3 * n ** 2 / 2 - 7 * n / 6,
            "elimination": 2 * n ** 3 / 3 + n ** 2 / 2 - 7 * n / 6, "back_substitution": n ** 2,
            "gauss_jordan": n ** 3 + n ** 2 - n, "lu_substitution": 2 * n ** 2}


def random_system(n: int, seed: int | None = None):
    """Random ``n``×``n`` system with entries in [0, 1): returns ``(A, b)``."""
    rng = np.random.default_rng(seed)
    return rng.random((n, n)), rng.random(n)


# ---------------------------------------------------------------------------
# LU decomposition, inverse, condition (Lecture 10)
# ---------------------------------------------------------------------------

def lu_decompose(A):
    r"""LU decomposition :math:`[A] = [L][U]` by naive Gauss elimination (Doolittle, no pivoting).

    :math:`[U]` is the result of forward elimination, :math:`[L]` holds the
    elimination factors :math:`f_{ij} = a_{ij}/a_{jj}` below a unit diagonal.

    Examples
    --------
    >>> L, U = lu_decompose([[20, -10, 0], [-10, 20, -10], [0, -10, 10]])
    >>> L.round(4).tolist()
    [[1.0, 0.0, 0.0], [-0.5, 1.0, 0.0], [0.0, -0.6667, 1.0]]
    >>> U.round(4).tolist()
    [[20.0, -10.0, 0.0], [0.0, 15.0, -10.0], [0.0, 0.0, 3.3333]]
    """
    U = _square(A)
    n = U.shape[0]
    L = np.eye(n)
    for k in range(n - 1):
        if U[k, k] == 0:
            raise NumericalError(f"zero pivot in row {k + 1}: LU without pivoting fails")
        f = U[k + 1:, k] / U[k, k]
        L[k + 1:, k] = f
        U[k + 1:, k:] -= np.outer(f, U[k, k:])
    return L, U


def lu_solve(L, U, b):
    r"""Substitution step: :math:`[L]\{D\} = \{B\}`, then :math:`[U]\{X\} = \{D\}`."""
    return back_substitution(U, forward_substitution(L, b))


def inverse_lu(A):
    r"""Matrix inverse column by column: :math:`[A]\{x_j\} = \{e_j\}` with one LU decomposition.

    Examples
    --------
    >>> inverse_lu([[20, -10, 0], [-10, 20, -10], [0, -10, 10]]).round(4).tolist()
    [[0.1, 0.1, 0.1], [0.1, 0.2, 0.2], [0.1, 0.2, 0.3]]
    """
    L, U = lu_decompose(A)
    n = L.shape[0]
    return np.column_stack([lu_solve(L, U, e) for e in np.eye(n)])


def row_sum_norm(A) -> float:
    r"""Row-sum (uniform) norm :math:`\|A\|_\infty = \max_i \sum_j |a_{ij}|` (Eq. 10.11).

    Examples
    --------
    >>> row_sum_norm([[1, -2], [3, 4]])
    7.0
    """
    return float(np.max(np.sum(np.abs(np.asarray(A, dtype=float)), axis=1)))


def scale_rows(A):
    """Scale every row so that its largest element (by magnitude) is 1.

    Examples
    --------
    >>> scale_rows([[20, -10, 0], [-10, 20, -10]]).tolist()
    [[1.0, -0.5, 0.0], [-0.5, 1.0, -0.5]]
    """
    A = np.array(A, dtype=float)
    m = np.max(np.abs(A), axis=1, keepdims=True)
    if np.any(m == 0):
        raise InputError("a row of zeros cannot be scaled")
    return A / m


def condition_number(A, scaled: bool = True) -> float:
    r"""Condition number :math:`\mathrm{Cond}[A] = \|A\|\cdot\|A^{-1}\|` with the row-sum norm (Eq. 10.12).

    With ``scaled=True`` the rows are first scaled so that their largest element is 1.

    Examples
    --------
    >>> round(condition_number([[1, 1/2, 1/3], [1/2, 1/3, 1/4], [1/3, 1/4, 1/5]]), 1)
    451.2
    """
    A = scale_rows(A) if scaled else _square(A)
    return row_sum_norm(A) * row_sum_norm(inverse_lu(A))
