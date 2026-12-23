r"""Errors in numerical computations (Lectures 2–3, Chapra §3.3–3.4, 4.1–4.2).

* error definitions: true error, true and approximate relative errors,
  stopping criterion for ``n`` significant figures;
* series approximations and their error tables (Maclaurin series of
  :math:`e^x`, Taylor series of :math:`\cos x`);
* finite-difference approximations of the first derivative;
* computer number representation (integer words, floating-point parts).

Relative errors are **fractions** (``0.05`` = 5 %); use ``f"{e:.3%}"`` to print
them as percentages.
"""
from __future__ import annotations

import math
from typing import Callable, Sequence

import numpy as np
import sympy as sp

from .errors import InputError, NumericalError

__all__ = [
    "true_error", "true_relative_error", "approx_relative_error", "stopping_criterion",
    "significant_figures_correct", "series_until_converged", "exp_maclaurin_term",
    "taylor_polynomial", "taylor_table", "forward_difference", "backward_difference",
    "central_difference", "signed_magnitude_word", "float_parts",
]

__lectures__ = {
    "true_error": [2, 3], "true_relative_error": [2, 3], "approx_relative_error": [2, 3, 4],
    "stopping_criterion": [2], "significant_figures_correct": [2],
    "series_until_converged": [2], "exp_maclaurin_term": [2], "taylor_polynomial": [3],
    "taylor_table": [3], "forward_difference": [3], "backward_difference": [3],
    "central_difference": [3], "signed_magnitude_word": [3], "float_parts": [3],
}


# ---------------------------------------------------------------------------
# error definitions (Chapra Eqs. 3.2–3.7)
# ---------------------------------------------------------------------------

def true_error(true_value: float, approx: float) -> float:
    r"""True error :math:`E_t = \text{true value} - \text{approximation}` (Eq. 3.2)."""
    return true_value - approx


def true_relative_error(true_value: float, approx: float) -> float:
    r"""True fractional relative error :math:`\varepsilon_t = E_t / \text{true value}` (Eq. 3.3).

    Examples
    --------
    >>> round(true_relative_error(1.648721270700128, 1.5), 4)
    0.0902
    """
    if true_value == 0:
        raise NumericalError("the relative error is undefined for a true value of 0")
    return true_error(true_value, approx) / true_value


def approx_relative_error(previous: float, current: float) -> float:
    r"""Approximate relative error :math:`\varepsilon_a = (\text{current} - \text{previous})/\text{current}` (Eq. 3.5).

    Examples
    --------
    >>> round(approx_relative_error(1.0, 1.5), 4)
    0.3333
    """
    if current == 0:
        raise NumericalError("the approximate relative error is undefined when the current value is 0")
    return (current - previous) / current


def stopping_criterion(n_sig_figs: int) -> float:
    r"""Scarborough criterion :math:`\varepsilon_s = 0.5\times10^{2-n}\,\%` (Eq. 3.7), as a fraction.

    If :math:`|\varepsilon_a| < \varepsilon_s` the result is correct to at least
    ``n`` significant figures.

    Examples
    --------
    >>> stopping_criterion(3)
    0.0005
    """
    if int(n_sig_figs) < 1:
        raise InputError("the number of significant figures must be at least 1")
    return 0.5 * 10 ** (2 - int(n_sig_figs)) / 100


def significant_figures_correct(ea: float) -> int:
    """Largest ``n`` for which ``|ea| < stopping_criterion(n)``."""
    if ea == 0:
        return 16
    return max(0, int(math.floor(2 - math.log10(abs(ea) * 100 / 0.5))))


# ---------------------------------------------------------------------------
# series approximations
# ---------------------------------------------------------------------------

def exp_maclaurin_term(k: int, x: float) -> float:
    r"""k-th term :math:`x^k/k!` of the Maclaurin series of :math:`e^x` (k = 0, 1, ...)."""
    return x ** k / math.factorial(k)


def series_until_converged(term: Callable[[int, float], float], x: float, es: float,
                           true_value: float | None = None, max_terms: int = 100):
    r"""Add series terms one at a time until :math:`|\varepsilon_a| < \varepsilon_s`.

    Parameters
    ----------
    term : callable
        ``term(k, x)`` returns the k-th term (``k = 0, 1, ...``).
    x : float
        Argument of the series.
    es : float
        Stopping criterion (fraction), e.g. ``stopping_criterion(3)``.
    true_value : float, optional
        If given, the true relative error is reported too.

    Returns
    -------
    list of dict
        One row per number of terms: ``terms``, ``value``, ``et`` (or ``None``) and
        ``ea`` (``None`` for the first row).

    Examples
    --------
    >>> rows = series_until_converged(exp_maclaurin_term, 0.5, stopping_criterion(3))
    >>> len(rows), round(rows[-1]["value"], 9)
    (6, 1.648697917)
    """
    rows, total, previous = [], 0.0, None
    for k in range(int(max_terms)):
        total += term(k, x)
        ea = None if previous is None else approx_relative_error(previous, total)
        et = None if true_value is None else true_relative_error(true_value, total)
        rows.append({"terms": k + 1, "value": total, "et": et, "ea": ea})
        if ea is not None and abs(ea) < es:
            return rows
        previous = total
    raise NumericalError(f"the series did not converge to {es} within {max_terms} terms")


def taylor_polynomial(expr: sp.Expr, var: sp.Symbol, a, n: int) -> sp.Expr:
    r"""Taylor polynomial of order ``n`` of ``expr`` about ``a``:
    :math:`\sum_{k=0}^{n} f^{(k)}(a)(x-a)^k/k!`."""
    return sp.series(expr, var, a, n + 1).removeO()


def taylor_table(expr: sp.Expr, var: sp.Symbol, xi, xi1, orders: Sequence[int]):
    r"""Approximate ``expr`` at ``xi1`` from its Taylor series about ``xi``.

    Returns a list of dicts with ``order``, ``value``, ``et`` (true relative
    error) and ``Rn`` (true error = truncation error).

    Examples
    --------
    >>> x = sp.Symbol("x")
    >>> rows = taylor_table(sp.cos(x), x, sp.pi / 4, sp.pi / 3, [0, 1])
    >>> [round(r["value"], 9) for r in rows]
    [0.707106781, 0.521986659]
    """
    true_value = float(expr.subs(var, xi1))
    rows = []
    for n in orders:
        value = float(taylor_polynomial(expr, var, xi, n).subs(var, xi1))
        rows.append({"order": n, "value": value,
                     "et": true_relative_error(true_value, value),
                     "Rn": true_error(true_value, value)})
    return rows


# ---------------------------------------------------------------------------
# finite differences (first derivative)
# ---------------------------------------------------------------------------

def forward_difference(f: Callable[[float], float], x: float, h: float) -> float:
    r"""Forward difference :math:`f'(x_i) \approx \dfrac{f(x_{i+1}) - f(x_i)}{h}`, error :math:`O(h)`."""
    if h <= 0:
        raise InputError("the step size h must be positive")
    return (f(x + h) - f(x)) / h


def backward_difference(f: Callable[[float], float], x: float, h: float) -> float:
    r"""Backward difference :math:`f'(x_i) \approx \dfrac{f(x_i) - f(x_{i-1})}{h}`, error :math:`O(h)`."""
    if h <= 0:
        raise InputError("the step size h must be positive")
    return (f(x) - f(x - h)) / h


def central_difference(f: Callable[[float], float], x: float, h: float) -> float:
    r"""Centered difference :math:`f'(x_i) \approx \dfrac{f(x_{i+1}) - f(x_{i-1})}{2h}`, error :math:`O(h^2)`.

    Examples
    --------
    >>> f = lambda x: -0.1*x**4 - 0.15*x**3 - 0.5*x**2 - 0.25*x + 1.25
    >>> round(central_difference(f, 0.5, 0.25), 6)
    -0.934375
    """
    if h <= 0:
        raise InputError("the step size h must be positive")
    return (f(x + h) - f(x - h)) / (2 * h)


# ---------------------------------------------------------------------------
# computer number representation
# ---------------------------------------------------------------------------

def signed_magnitude_word(n: int, bits: int = 16) -> str:
    """Signed-magnitude binary word of an integer: sign bit + magnitude.

    Examples
    --------
    >>> signed_magnitude_word(-173)
    '1000000010101101'
    """
    n = int(n)
    if abs(n) >= 2 ** (bits - 1):
        raise InputError(f"{n} does not fit into a {bits}-bit signed-magnitude word")
    return ("1" if n < 0 else "0") + format(abs(n), f"0{bits - 1}b")


def float_parts(x: float, base: int = 2):
    r"""Mantissa ``m`` (``1/b <= |m| < 1``) and exponent ``e`` with ``x = m * base**e``.

    Examples
    --------
    >>> float_parts(156.78, 10)
    (0.15678, 3)
    """
    if x == 0:
        return 0.0, 0
    if base == 2:
        m, e = math.frexp(x)
        return m, e
    e = int(math.floor(math.log(abs(x), base))) + 1
    m = x / base ** e
    return round(m, 15), e
