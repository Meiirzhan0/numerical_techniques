r"""Least-squares regression (Lectures 14–15, Chapra Ch. 17).

Simple statistics of a sample, linear least-squares regression with its error
measures (:math:`S_t`, :math:`S_r`, :math:`s_{y/x}`, :math:`r^2`), Cook's distances,
polynomial and multiple linear regression via the **normal equations**, and a general
least-squares fit of any SymPy model – linear or nonlinear in its coefficients – by
setting :math:`\partial S_r/\partial a_k = 0` (the approach of the lectures).
"""
from __future__ import annotations

import math

import numpy as np
import sympy as sp

from .errors import InputError, NumericalError

__all__ = [
    "mean", "std", "variance", "coefficient_of_variation", "normal_pdf",
    "sum_sq_total", "sum_sq_residuals", "r_squared", "standard_error",
    "linear_regression", "linear_fit_stats", "cooks_distance",
    "normal_equations", "least_squares", "polynomial_regression", "multiple_linear_regression",
]

__lectures__ = {name: [14] for name in __all__}
__lectures__.update({"normal_equations": [14, 15], "least_squares": [14, 15], "r_squared": [14, 15],
                     "sum_sq_total": [14, 15], "sum_sq_residuals": [14, 15],
                     "polynomial_regression": [15], "multiple_linear_regression": [15]})


def _xy(x, y):
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    if x.shape[0] != y.shape[0]:
        raise InputError("x and y must have the same number of data points")
    return x, y


# ---------------------------------------------------------------------------
# simple statistics (Lecture 14)
# ---------------------------------------------------------------------------

def mean(y) -> float:
    r"""Arithmetic mean :math:`\bar y = \sum y_i / n` (Eq. PT5.1)."""
    return float(np.mean(np.asarray(y, dtype=float)))


def std(y) -> float:
    r"""Sample standard deviation :math:`s_y = \sqrt{S_t/(n-1)}` (Eq. PT5.2).

    Examples
    --------
    >>> round(std([6.395, 6.435, 6.485, 6.495, 6.505, 6.515, 6.555, 6.555, 6.565, 6.575, 6.595,
    ...            6.605, 6.615, 6.625, 6.625, 6.635, 6.655, 6.655, 6.665, 6.685, 6.715, 6.715,
    ...            6.755, 6.775]), 6)
    0.097133
    """
    y = np.asarray(y, dtype=float)
    return math.sqrt(sum_sq_total(y) / (y.size - 1))


def variance(y) -> float:
    r"""Sample variance :math:`s_y^2 = S_t/(n-1)` (Eq. PT5.4)."""
    return std(y) ** 2


def coefficient_of_variation(y) -> float:
    r"""Coefficient of variation :math:`s_y/\bar y` (fraction; Eq. PT5.5)."""
    return std(y) / mean(y)


def normal_pdf(y, ybar: float, s: float):
    r"""Normal distribution density :math:`\frac{1}{s\sqrt{2\pi}}e^{-(y-\bar y)^2/(2s^2)}`."""
    y = np.asarray(y, dtype=float)
    return np.exp(-(y - ybar) ** 2 / (2 * s * s)) / (s * math.sqrt(2 * math.pi))


# ---------------------------------------------------------------------------
# error measures
# ---------------------------------------------------------------------------

def sum_sq_total(y) -> float:
    r""":math:`S_t = \sum (y_i - \bar y)^2` (Eq. PT5.3)."""
    y = np.asarray(y, dtype=float)
    return float(np.sum((y - y.mean()) ** 2))


def sum_sq_residuals(y, y_model) -> float:
    r""":math:`S_r = \sum (y_i - \hat y_i)^2` (Eq. 17.8)."""
    y, ym = np.asarray(y, dtype=float), np.asarray(y_model, dtype=float)
    return float(np.sum((y - ym) ** 2))


def r_squared(y, y_model) -> float:
    r"""Coefficient of determination :math:`r^2 = (S_t - S_r)/S_t` (Eq. 17.10).

    Examples
    --------
    >>> x = [1, 2, 3, 4, 5, 6, 7]; y = [0.5, 2.5, 2.0, 4.0, 3.5, 6.0, 5.5]
    >>> a0, a1 = linear_regression(x, y)
    >>> round(r_squared(y, a0 + a1 * np.array(x)), 6)
    0.868318
    """
    st = sum_sq_total(y)
    if st == 0:
        raise NumericalError("all y values are equal: S_t = 0")
    return (st - sum_sq_residuals(y, y_model)) / st


def standard_error(y, y_model, n_params: int = 2) -> float:
    r"""Standard error of the estimate :math:`s_{y/x} = \sqrt{S_r/(n - p)}` (Eqs. 17.9, 17.20)."""
    n = len(y)
    if n <= n_params:
        raise InputError("more data points than parameters are needed")
    return math.sqrt(sum_sq_residuals(y, y_model) / (n - n_params))


# ---------------------------------------------------------------------------
# linear regression (Lecture 14)
# ---------------------------------------------------------------------------

def linear_regression(x, y):
    r"""Least-squares straight line :math:`y = a_0 + a_1 x` (Eqs. 17.6–17.7).

    .. math:: a_1 = \frac{n\sum x_iy_i - \sum x_i\sum y_i}{n\sum x_i^2 - (\sum x_i)^2},\qquad a_0 = \bar y - a_1\bar x

    Examples
    --------
    >>> [round(v, 6) for v in linear_regression([1, 2, 3, 4, 5, 6, 7], [0.5, 2.5, 2.0, 4.0, 3.5, 6.0, 5.5])]
    [0.071429, 0.839286]
    """
    x, y = _xy(x, y)
    n = x.size
    den = n * np.sum(x * x) - np.sum(x) ** 2
    if den == 0:
        raise NumericalError("all x values are equal: the slope is undefined")
    a1 = (n * np.sum(x * y) - np.sum(x) * np.sum(y)) / den
    return float(y.mean() - a1 * x.mean()), float(a1)


def linear_fit_stats(x, y) -> dict:
    """All quantities of a straight-line fit: coefficients, residuals, S_t, S_r, s_y, s_y/x, r², r."""
    x, y = _xy(x, y)
    a0, a1 = linear_regression(x, y)
    ym = a0 + a1 * x
    r2 = r_squared(y, ym)
    return {"a0": a0, "a1": a1, "residuals": y - ym, "St": sum_sq_total(y), "Sr": sum_sq_residuals(y, ym),
            "sy": std(y), "syx": standard_error(y, ym, 2), "r2": r2, "r": math.copysign(math.sqrt(r2), a1)}


def cooks_distance(x, y):
    r"""Cook's distances of a straight-line fit:
    :math:`D_i = \dfrac{\sum_j (\hat y_j - \hat y_{j(i)})^2}{p\,s_{y/x}^2}`, :math:`p = 2`.

    :math:`\hat y_{j(i)}` are the predictions of the line fitted **without** point *i*.

    Examples
    --------
    >>> [round(v, 3) for v in cooks_distance([1, 2, 3, 4, 5, 6, 7], [0.5, 2.5, 2.0, 4.0, 3.5, 6.0, 5.5])]
    [0.228, 0.263, 0.077, 0.053, 0.13, 0.373, 0.269]
    """
    x, y = _xy(x, y)
    a0, a1 = linear_regression(x, y)
    full = a0 + a1 * x
    s2 = standard_error(y, full, 2) ** 2
    out = []
    for i in range(x.size):
        keep = np.arange(x.size) != i
        b0, b1 = linear_regression(x[keep], y[keep])
        out.append(float(np.sum((full - (b0 + b1 * x)) ** 2) / (2 * s2)))
    return out


# ---------------------------------------------------------------------------
# general least squares via the normal equations (Lectures 14–15)
# ---------------------------------------------------------------------------

def normal_equations(model, coeffs, variables, data):
    r"""Normal equations :math:`\partial S_r/\partial a_k = 0` of a SymPy ``model``.

    ``data`` rows are ``(x_1, …, x_m, y)``; ``variables`` the independent variable(s).
    Returns ``(S_r, [equations])``.
    """
    variables = list(variables) if isinstance(variables, (list, tuple)) else [variables]
    data = np.asarray(data, dtype=float)
    if data.ndim != 2 or data.shape[1] != len(variables) + 1:
        raise InputError("each data row must contain the independent variable(s) followed by y")
    Sr = sum((sp.Float(row[-1]) - model.subs(dict(zip(variables, map(sp.Float, row[:-1]))))) ** 2
             for row in data)
    return Sr, [sp.Eq(sp.diff(Sr, a), 0) for a in coeffs]


def least_squares(model, coeffs, variables, data, guess=None) -> dict:
    r"""Least-squares coefficients of a SymPy model (the ``regression`` function of the lectures).

    Without ``guess`` the normal equations are assumed **linear** in the coefficients and are
    solved exactly; with ``guess`` they are solved numerically (``nsolve``, Newton's method) –
    this also works for models that are nonlinear in their coefficients.

    Examples
    --------
    >>> a0, a1, x = sp.symbols("a0 a1 x")
    >>> r = least_squares(a0 + a1*x, [a0, a1], x, [(1, 0.5), (2, 2.5), (3, 2.0), (4, 4.0), (5, 3.5), (6, 6.0), (7, 5.5)])
    >>> {k: round(v, 6) for k, v in r.items()}
    {a0: 0.071429, a1: 0.839286}
    >>> r = least_squares(a0*(1 - sp.exp(-a1*x)), [a0, a1], x,
    ...                   [(0.25, 0.28), (0.75, 0.57), (1.25, 0.68), (1.75, 0.74), (2.25, 0.79)], guess=[1, 1])
    >>> {k: round(v, 6) for k, v in r.items()}
    {a0: 0.791868, a1: 1.675139}
    """
    _, eqs = normal_equations(model, coeffs, variables, data)
    if guess is None:
        sol = sp.linsolve(eqs, list(coeffs))
        if not sol:
            raise NumericalError("the normal equations have no solution")
        values = next(iter(sol))
        if any(v.free_symbols for v in values):
            raise NumericalError("the normal equations are singular (not enough independent data)")
    else:
        lhs = [e.lhs for e in eqs]
        values = sp.nsolve(lhs, list(coeffs), list(guess), maxsteps=200)
        res = [float(abs(e.subs(dict(zip(coeffs, values))))) for e in lhs]
        if not all(math.isfinite(r) for r in res) or max(res) > 1e-6 * (1 + max(abs(float(v)) for v in values)):
            raise NumericalError("Newton's method did not converge for the normal equations: try other guesses")
    return {a: float(v) for a, v in zip(coeffs, values)}


def polynomial_regression(x, y, m: int):
    r"""Coefficients :math:`a_0, \dots, a_m` of the least-squares polynomial of order ``m``,
    from the normal equations :math:`[Z^TZ]\{a\} = [Z^T]\{y\}` (Eq. 17.19).

    Examples
    --------
    >>> np.round(polynomial_regression([0, 1, 2, 3, 4, 5], [2.1, 7.7, 13.6, 27.2, 40.9, 61.1], 2), 6).tolist()
    [2.478571, 2.359286, 1.860714]
    """
    x, y = _xy(x, y)
    if x.size <= m:
        raise InputError(f"a polynomial of order {m} needs more than {m} points")
    Z = np.vander(x, m + 1, increasing=True)
    return np.linalg.solve(Z.T @ Z, Z.T @ y)


def multiple_linear_regression(X, y):
    r"""Coefficients :math:`a_0, a_1, \dots` of :math:`y = a_0 + a_1x_1 + a_2x_2 + \dots` (Eq. 17.22).

    ``X`` has one column per independent variable.

    Examples
    --------
    >>> X = [[0, 0], [2, 1], [2.5, 2], [1, 3], [4, 6], [7, 2]]
    >>> np.round(multiple_linear_regression(X, [5, 10, 9, 0, 3, 27]), 6).tolist()
    [5.0, 4.0, -3.0]
    """
    X = np.asarray(X, dtype=float)
    X = X.reshape(-1, 1) if X.ndim == 1 else X
    y = np.asarray(y, dtype=float)
    Z = np.column_stack([np.ones(X.shape[0]), X])
    return np.linalg.solve(Z.T @ Z, Z.T @ y)
