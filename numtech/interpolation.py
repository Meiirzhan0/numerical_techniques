r"""Polynomial interpolation: Newton and Lagrange polynomials (Lecture 16, Chapra §18.1–18.2).

Conventions used throughout the course
--------------------------------------
* A data point is a pair ``(x_i, f_i)``; a data set is given either as two
  sequences ``xs, ys`` or as a list of pairs ``[(x0, f0), (x1, f1), ...]``.
* The points do **not** have to be equally spaced or sorted.
* Newton coefficients are called :math:`b_0, b_1, \dots, b_n`
  (:math:`b_k = f[x_k, \dots, x_0]`, the finite divided differences).
* Relative errors are returned as fractions (``0.483`` means 48.3 %).

Symbolic (SymPy) versions of the same formulas live in :mod:`numtech.symbolic`.
"""
from __future__ import annotations

from typing import Callable, Sequence

import numpy as np

from .errors import InputError, NumericalError, check_distinct

__all__ = [
    "relative_error",
    "zero_order_coeff",
    "first_order_coeff",
    "second_order_coeff",
    "linear_interp",
    "quadratic_coeffs",
    "quadratic_interp",
    "divided_difference_table",
    "newton_coefficients",
    "newton_eval",
    "newton_interp",
    "newton_to_monomial",
    "newton_error_estimate",
    "lagrange_basis",
    "lagrange_interp",
    "data_from_function",
]

__lectures__ = {name: [16] for name in __all__}


def _split(points):
    pts = np.asarray(points, dtype=float)
    if pts.ndim != 2 or pts.shape[1] != 2:
        raise InputError("points must be a list of (x, f(x)) pairs")
    return pts[:, 0], pts[:, 1]


def _xy(xs, ys):
    xs = np.asarray(xs, dtype=float).reshape(-1)
    ys = np.asarray(ys, dtype=float).reshape(-1)
    if xs.size != ys.size:
        raise InputError(f"xs and ys must have the same length ({xs.size} != {ys.size})")
    if xs.size == 0:
        raise InputError("at least one data point is required")
    if not (np.all(np.isfinite(xs)) and np.all(np.isfinite(ys))):
        raise InputError("data must be finite numbers")
    check_distinct(xs)
    return xs, ys


def relative_error(true_value: float, estimate: float) -> float:
    r"""True fractional relative error :math:`\varepsilon_t = (\text{true}-\text{estimate})/\text{true}`.

    Examples
    --------
    >>> round(relative_error(2.0, 1.5), 3)
    0.25
    """
    if true_value == 0:
        raise NumericalError("relative error is undefined when the true value is 0")
    return (true_value - estimate) / true_value


# ---------------------------------------------------------------------------
# Linear and quadratic Newton interpolation
# ---------------------------------------------------------------------------

def zero_order_coeff(f0: float) -> float:
    """:math:`b_0 = f(x_0)`."""
    return float(f0)


def first_order_coeff(p0, p1) -> float:
    r"""First divided difference :math:`b_1 = \dfrac{f(x_1)-f(x_0)}{x_1-x_0}`.

    Parameters
    ----------
    p0, p1 : (x, f(x)) pairs
    """
    (x0, f0), (x1, f1) = p0, p1
    if x1 == x0:
        raise InputError("the two x values must be different")
    return (f1 - f0) / (x1 - x0)


def second_order_coeff(p0, p1, p2) -> float:
    r"""Second divided difference
    :math:`b_2 = \dfrac{\frac{f(x_2)-f(x_1)}{x_2-x_1}-\frac{f(x_1)-f(x_0)}{x_1-x_0}}{x_2-x_0}`."""
    x0, x2 = p0[0], p2[0]
    if x2 == x0:
        raise InputError("x0 and x2 must be different")
    return (first_order_coeff(p1, p2) - first_order_coeff(p0, p1)) / (x2 - x0)


def linear_interp(p0, p1, x):
    r"""Linear (first-order Newton) interpolation

    .. math:: f_1(x) = f(x_0) + \frac{f(x_1)-f(x_0)}{x_1-x_0}(x - x_0)

    Examples
    --------
    >>> round(float(linear_interp((1, 0.0), (6, np.log(6)), 2.0)), 6)
    0.358352
    """
    return zero_order_coeff(p0[1]) + first_order_coeff(p0, p1) * (np.asarray(x, dtype=float) - p0[0])


def quadratic_coeffs(p0, p1, p2):
    """Return the Newton coefficients ``(b0, b1, b2)`` of the quadratic through 3 points."""
    return zero_order_coeff(p0[1]), first_order_coeff(p0, p1), second_order_coeff(p0, p1, p2)


def quadratic_interp(p0, p1, p2, x, verbose: bool = False):
    r"""Quadratic (second-order Newton) interpolation

    .. math:: f_2(x) = b_0 + b_1 (x-x_0) + b_2 (x-x_0)(x-x_1)

    If ``verbose`` is true, the coefficients are printed (``Echo`` in the
    original slides).

    Examples
    --------
    >>> round(float(quadratic_interp((1, 0), (4, np.log(4)), (6, np.log(6)), 2.0)), 7)
    0.5658443
    """
    b0, b1, b2 = quadratic_coeffs(p0, p1, p2)
    if verbose:
        print(f"b0 = {float(b0)!r}\nb1 = {float(b1)!r}\nb2 = {float(b2)!r}")
    x = np.asarray(x, dtype=float)
    return b0 + b1 * (x - p0[0]) + b2 * (x - p0[0]) * (x - p1[0])


# ---------------------------------------------------------------------------
# General Newton divided-difference polynomial
# ---------------------------------------------------------------------------

def divided_difference_table(xs, ys) -> np.ndarray:
    r"""Table of finite divided differences.

    ``T[i, k]`` is the k-th divided difference :math:`f[x_{i+k}, \dots, x_i]`
    built with the recursion

    .. math:: f[x_{i+k},\dots,x_i] =
              \frac{f[x_{i+k},\dots,x_{i+1}] - f[x_{i+k-1},\dots,x_i]}{x_{i+k}-x_i}

    Entries with ``i + k > n`` are ``nan``.  The first row ``T[0, :]`` holds the
    Newton coefficients :math:`b_0, \dots, b_n`.

    Examples
    --------
    >>> divided_difference_table([0, 1, 2], [1, 3, 7])
    array([[ 1.,  2.,  1.],
           [ 3.,  4., nan],
           [ 7., nan, nan]])
    """
    xs, ys = _xy(xs, ys)
    n = xs.size
    table = np.full((n, n), np.nan)
    table[:, 0] = ys
    for k in range(1, n):
        for i in range(n - k):
            table[i, k] = (table[i + 1, k - 1] - table[i, k - 1]) / (xs[i + k] - xs[i])
    return table


def newton_coefficients(xs, ys) -> np.ndarray:
    """Newton coefficients :math:`b_k = f[x_k, ..., x_0]`, ``k = 0..n``."""
    return divided_difference_table(xs, ys)[0].copy()


def newton_eval(xs, b, x):
    r"""Evaluate the Newton polynomial with coefficients ``b`` at ``x``.

    .. math:: f_n(x) = b_0 + b_1(x-x_0) + b_2(x-x_0)(x-x_1) + \dots
              + b_n(x-x_0)\cdots(x-x_{n-1})

    The brackets are accumulated one factor at a time (``xBrackets``).
    ``x`` may be a scalar or an array.
    """
    xs = np.asarray(xs, dtype=float)
    b = np.asarray(b, dtype=float)
    if b.size > xs.size:
        raise InputError("need at least as many nodes as coefficients")
    x = np.asarray(x, dtype=float)
    total = np.zeros_like(x) + b[0]
    bracket = np.ones_like(x)
    for k in range(1, b.size):
        bracket = bracket * (x - xs[k - 1])
        total = total + b[k] * bracket
    return total if total.ndim else float(total)


def newton_interp(xs, ys, x, order: int | None = None):
    """Newton divided-difference interpolation of order ``order`` (default: n).

    Uses the first ``order + 1`` data points.

    Examples
    --------
    >>> round(float(newton_interp([1, 4, 6, 5], np.log([1, 4, 6, 5]), 2.0)), 7)
    0.6287686
    """
    xs, ys = _xy(xs, ys)
    m = xs.size - 1 if order is None else int(order)
    if not 0 <= m <= xs.size - 1:
        raise InputError(f"order must be between 0 and {xs.size - 1}")
    b = newton_coefficients(xs[:m + 1], ys[:m + 1])
    return newton_eval(xs, b, x)


def newton_to_monomial(xs, b) -> np.ndarray:
    """Expand a Newton polynomial into ``a_0 + a_1 x + ... + a_n x^n``.

    Returns the coefficients ``[a_0, a_1, ..., a_n]`` (ascending powers).
    """
    xs = np.asarray(xs, dtype=float)
    b = np.asarray(b, dtype=float)
    coeffs = np.zeros(b.size)
    bracket = np.array([1.0])                 # polynomial 1, ascending powers
    for k in range(b.size):
        coeffs[:bracket.size] += b[k] * bracket
        if k < b.size - 1:                     # bracket *= (x - x_k)
            bracket = np.concatenate([[0.0], bracket]) - xs[k] * np.concatenate([bracket, [0.0]])
    return coeffs


def newton_error_estimate(xs, ys, x, order: int):
    r"""Estimate the error of the order-``n`` Newton polynomial using one extra point.

    .. math:: R_n \approx f[x_{n+1}, x_n, \dots, x_0]\,(x-x_0)(x-x_1)\cdots(x-x_n)

    Requires at least ``order + 2`` data points (the ``(n+2)``-th one is the
    additional point).
    """
    xs, ys = _xy(xs, ys)
    n = int(order)
    if xs.size < n + 2:
        raise InputError(f"an order-{n} error estimate needs {n + 2} data points")
    b = newton_coefficients(xs[:n + 2], ys[:n + 2])
    x = np.asarray(x, dtype=float)
    bracket = np.ones_like(x)
    for k in range(n + 1):
        bracket = bracket * (x - xs[k])
    r = b[n + 1] * bracket
    return r if r.ndim else float(r)


# ---------------------------------------------------------------------------
# Lagrange polynomial
# ---------------------------------------------------------------------------

def lagrange_basis(xs, i: int, x):
    r"""Lagrange basis polynomial :math:`L_i(x) = \prod_{j\ne i}\dfrac{x-x_j}{x_i-x_j}`.

    :math:`L_i(x_i) = 1` and :math:`L_i(x_j) = 0` for every other node.
    """
    xs = check_distinct(xs)
    if not 0 <= i < xs.size:
        raise InputError(f"i must be between 0 and {xs.size - 1}")
    x = np.asarray(x, dtype=float)
    L = np.ones_like(x)
    for j in range(xs.size):
        if j != i:
            L = L * (x - xs[j]) / (xs[i] - xs[j])
    return L if L.ndim else float(L)


def lagrange_interp(xs, ys, x, order: int | None = None):
    r"""Lagrange interpolating polynomial :math:`f_n(x) = \sum_{i=0}^{n} L_i(x)\,f(x_i)`.

    Uses the first ``order + 1`` points (all of them by default).

    Examples
    --------
    >>> round(float(lagrange_interp([1, 4], np.log([1, 4]), 2.0)), 7)
    0.4620981
    """
    xs, ys = _xy(xs, ys)
    m = xs.size - 1 if order is None else int(order)
    if not 0 <= m <= xs.size - 1:
        raise InputError(f"order must be between 0 and {xs.size - 1}")
    xs, ys = xs[:m + 1], ys[:m + 1]
    total = 0.0
    for i in range(m + 1):
        total = total + lagrange_basis(xs, i, x) * ys[i]
    return total


def data_from_function(fun: Callable, xs: Sequence[float]) -> np.ndarray:
    """Tabulate a function: ``[(x, fun(x)) for x in xs]`` (``dataFromFun``)."""
    return np.array([(float(x), float(fun(x))) for x in xs])
