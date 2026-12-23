r"""Spline interpolation (Lecture 17, Chapra §18.6) and helpers for the dangers of
high-order interpolation (Runge's function).

The splines are built exactly as in the lecture: on each of the ``n`` intervals a
polynomial :math:`s_i(x) = \sum_{j=0}^{m} a_{ij}x^j` of order ``m`` (1, 2 or 3), and the
:math:`(m+1)n` coefficients follow from a linear system of conditions:

1. equal function values at the interior knots (:math:`2n - 2` conditions);
2. the first and last splines pass through the end points (2);
3. equal first derivatives at the interior knots (:math:`n - 1`; orders 2 and 3);
4. equal second derivatives at the interior knots (:math:`n - 1`; order 3);
5. zero second derivative at the end points – *natural* splines (2 for order 3;
   only at the first point for order 2).
"""
from __future__ import annotations

import numpy as np

from .errors import InputError

__all__ = ["spline_system", "spline_coefficients", "spline_eval", "runge", "runge_dataset"]

__lectures__ = {name: [17] for name in __all__}


def _knots(xs, ys):
    xs, ys = np.asarray(xs, dtype=float), np.asarray(ys, dtype=float)
    if xs.size != ys.size or xs.size < 2:
        raise InputError("at least two points with matching x and y are needed")
    if np.any(np.diff(xs) <= 0):
        raise InputError("the x values must be strictly increasing")
    return xs, ys


def _row(x, order, i, n, deriv=0):
    """Row of the system for d^deriv s_i/dx^deriv evaluated at x (coefficients of interval i)."""
    r = np.zeros((order + 1) * n)
    for j in range(deriv, order + 1):
        c = 1.0
        for k in range(deriv):
            c *= j - k
        r[i * (order + 1) + j] = c * x ** (j - deriv)
    return r


def spline_system(xs, ys, order: int = 3):
    r"""Linear system ``(A, b, labels)`` for the spline coefficients (conditions 1–5 above).

    Examples
    --------
    >>> A, b, labels = spline_system([3, 4.5, 7, 9], [2.5, 1, 2.5, 0.5], 3)
    >>> A.shape, labels[0]
    ((12, 12), 'value of s1 at x = 4.5')
    """
    if order not in (1, 2, 3):
        raise InputError("the spline order must be 1, 2 or 3")
    xs, ys = _knots(xs, ys)
    n = xs.size - 1
    rows, rhs, labels = [], [], []
    for i in range(1, n):                                     # 1. interior function values
        rows += [_row(xs[i], order, i - 1, n), _row(xs[i], order, i, n)]
        rhs += [ys[i], ys[i]]
        labels += [f"value of s{i} at x = {xs[i]:g}", f"value of s{i + 1} at x = {xs[i]:g}"]
    rows += [_row(xs[0], order, 0, n), _row(xs[-1], order, n - 1, n)]          # 2. end points
    rhs += [ys[0], ys[-1]]
    labels += [f"value of s1 at x = {xs[0]:g}", f"value of s{n} at x = {xs[-1]:g}"]
    if order >= 2:
        for i in range(1, n):                                 # 3. interior first derivatives
            rows.append(_row(xs[i], order, i - 1, n, 1) - _row(xs[i], order, i, n, 1))
            rhs.append(0.0)
            labels.append(f"s{i}' = s{i + 1}' at x = {xs[i]:g}")
    if order == 3:
        for i in range(1, n):                                 # 4. interior second derivatives
            rows.append(_row(xs[i], order, i - 1, n, 2) - _row(xs[i], order, i, n, 2))
            rhs.append(0.0)
            labels.append(f"s{i}'' = s{i + 1}'' at x = {xs[i]:g}")
        rows += [_row(xs[0], order, 0, n, 2), _row(xs[-1], order, n - 1, n, 2)]   # 5. natural ends
        rhs += [0.0, 0.0]
        labels += [f"s1'' = 0 at x = {xs[0]:g}", f"s{n}'' = 0 at x = {xs[-1]:g}"]
    elif order == 2:
        rows.append(_row(xs[0], order, 0, n, 2))
        rhs.append(0.0)
        labels.append(f"s1'' = 0 at x = {xs[0]:g}")
    return np.array(rows), np.array(rhs), labels


def spline_coefficients(xs, ys, order: int = 3):
    r"""Coefficients :math:`a_{ij}` of the splines: array of shape ``(n, order + 1)``,
    row *i* = :math:`(a_{i0}, a_{i1}, \dots)` of :math:`s_{i+1}(x) = \sum_j a_{ij}x^j`.

    Examples
    --------
    >>> np.round(spline_coefficients([3, 4.5, 7, 9], [2.5, 1, 2.5, 0.5], 1), 6).tolist()
    [[5.5, -1.0], [-1.7, 0.6], [9.5, -1.0]]
    """
    A, b, _ = spline_system(xs, ys, order)
    return np.linalg.solve(A, b).reshape(-1, order + 1)


def spline_eval(xs, coeffs, x, deriv: int = 0):
    r"""Evaluate the piecewise spline (or its ``deriv``-th derivative) at ``x``.

    Points outside the data range use the first/last spline (extrapolation).

    Examples
    --------
    >>> xs, ys = [3, 4.5, 7, 9], [2.5, 1, 2.5, 0.5]
    >>> [round(float(spline_eval(xs, spline_coefficients(xs, ys, m), 5.0)), 6) for m in (1, 2, 3)]
    [1.3, 0.66, 1.10289]
    """
    xs = np.asarray(xs, dtype=float)
    coeffs = np.asarray(coeffs, dtype=float)
    x = np.asarray(x, dtype=float)
    idx = np.clip(np.searchsorted(xs, x, side="right") - 1, 0, len(xs) - 2)
    order = coeffs.shape[1] - 1
    out = np.zeros_like(x)
    for j in range(deriv, order + 1):
        c = 1.0
        for k in range(deriv):
            c *= j - k
        out = out + c * coeffs[idx, j] * x ** (j - deriv)
    return out


def runge(x):
    r"""Runge's function :math:`1/(1 + 25x^2)`."""
    x = np.asarray(x, dtype=float)
    return 1.0 / (1.0 + 25.0 * x * x)


def runge_dataset(n: int):
    """``n`` equally spaced samples of Runge's function on [−1, 1]: arrays ``x, y``."""
    x = np.linspace(-1, 1, int(n))
    return x, runge(x)
