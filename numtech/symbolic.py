r"""Symbolic (SymPy) counterparts of the lecture formulas.

These functions reproduce the symbolic computations of the original
Mathematica slides (recursive divided differences, Newton and Lagrange
polynomials in general form, substitution of data, analytic gradients...).
Everything runs in the browser through Pyodide and is rendered as LaTeX by
Jupyter.

Notation
--------
* ``x`` – the independent variable (a SymPy symbol).
* ``X(i)`` – the node :math:`x_i`; ``F(i)`` – the value :math:`f(x_i)`.
"""
from __future__ import annotations

from functools import lru_cache
from typing import Callable, Sequence

import sympy as sp

from .errors import InputError

__all__ = [
    "x", "h", "f", "X", "F",
    "fdd", "x_brackets", "newton_poly", "lagrange_L", "lagrange_poly",
    "error_estimate", "data_rules", "data_from_function",
    "gradient", "line_function", "stationary_points",
]

__lectures__ = {**{name: [16] for name in ("X", "F", "fdd", "x_brackets", "newton_poly",
                                         "lagrange_L", "lagrange_poly", "error_estimate",
                                         "data_rules", "data_from_function")},
                **{name: [12] for name in ("gradient", "line_function", "stationary_points")}}

x, h = sp.symbols("x h")
f = sp.Function("f")


def X(i: int) -> sp.Symbol:
    """Node symbol :math:`x_i`."""
    return sp.Symbol(f"x_{i}")


def F(i: int) -> sp.Expr:
    """Function value :math:`f(x_i)` (an unevaluated function applied to ``X(i)``)."""
    return f(X(i))


@lru_cache(maxsize=None)
def fdd(n: int, i: int = 0) -> sp.Expr:
    r"""Recursive finite divided difference :math:`f[x_{i+n}, \dots, x_i]`.

    .. math::
        f[x_{i+n},\dots,x_i] = \frac{f[x_{i+n},\dots,x_{i+1}] - f[x_{i+n-1},\dots,x_i]}
                                     {x_{i+n} - x_i},\qquad f[x_i] = f(x_i)

    Examples
    --------
    >>> fdd(1)
    (-f(x_0) + f(x_1))/(-x_0 + x_1)
    """
    if n < 0 or i < 0:
        raise InputError("n and i must be non-negative")
    if n == 0:
        return F(i)
    return (fdd(n - 1, i + 1) - fdd(n - 1, i)) / (X(i + n) - X(i))


def x_brackets(n: int, var: sp.Symbol = x) -> sp.Expr:
    r"""Product :math:`(x-x_0)(x-x_1)\cdots(x-x_{n-1})` (equal to 1 for ``n = 0``)."""
    expr = sp.Integer(1)
    for k in range(n):
        expr = expr * (var - X(k))
    return expr


def newton_poly(n: int, var: sp.Symbol = x) -> sp.Expr:
    r"""General Newton divided-difference polynomial of order ``n``

    .. math:: f_n(x) = \sum_{k=0}^{n} f[x_k,\dots,x_0]\,(x-x_0)\cdots(x-x_{k-1})
    """
    return sp.Add(*[fdd(k) * x_brackets(k, var) for k in range(n + 1)])


def lagrange_L(n: int, i: int, var: sp.Symbol = x) -> sp.Expr:
    r"""Lagrange basis :math:`L_i(x) = \prod_{j=0, j\ne i}^{n} \dfrac{x - x_j}{x_i - x_j}`."""
    if not 0 <= i <= n:
        raise InputError("i must satisfy 0 <= i <= n")
    return sp.Mul(*[(var - X(j)) / (X(i) - X(j)) for j in range(n + 1) if j != i])


def lagrange_poly(n: int, var: sp.Symbol = x) -> sp.Expr:
    r"""General Lagrange polynomial :math:`f_n(x) = \sum_{i=0}^{n} L_i(x)\,f(x_i)`."""
    return sp.Add(*[lagrange_L(n, i, var) * F(i) for i in range(n + 1)])


def error_estimate(n: int, var: sp.Symbol = x) -> sp.Expr:
    r"""Error estimate of the order-``n`` polynomial using an extra point:
    :math:`R_n \approx f[x_{n+1},\dots,x_0]\,(x-x_0)\cdots(x-x_n)`."""
    return fdd(n + 1) * x_brackets(n + 1, var)


def data_rules(points: Sequence[Sequence[float]]) -> dict:
    """Substitution dictionary ``{x_0: .., f(x_0): .., x_1: .., ...}`` for a data set.

    Equivalent of ``intDataRules`` in the original slides; use it with
    ``expr.subs(rules)``.
    """
    rules = {}
    for i, (xi, fi) in enumerate(points):
        rules[X(i)] = sp.Float(xi) if isinstance(xi, float) else sp.nsimplify(xi)
        rules[F(i)] = sp.Float(fi) if isinstance(fi, float) else sp.nsimplify(fi)
    return rules


def data_from_function(fun: Callable, xs: Sequence[float]) -> list:
    """``[(x, fun(x)) for x in xs]`` (``dataFromFun``)."""
    return [(xi, fun(xi)) for xi in xs]


# ---------------------------------------------------------------------------
# Optimization helpers
# ---------------------------------------------------------------------------

def gradient(expr: sp.Expr, variables: Sequence[sp.Symbol]) -> sp.Matrix:
    r"""Analytic gradient :math:`\nabla f = (\partial f/\partial x, \partial f/\partial y, \dots)^T`."""
    return sp.Matrix([sp.diff(expr, v) for v in variables])


def line_function(expr: sp.Expr, variables: Sequence[sp.Symbol], point, direction,
                  var: sp.Symbol = h) -> sp.Expr:
    r""":math:`g(h) = f(\mathbf p + h\,\mathbf d)` as a symbolic expression in ``h``."""
    subs = {v: p + var * d for v, p, d in zip(variables, point, direction)}
    return expr.subs(subs, simultaneous=True)


def stationary_points(expr: sp.Expr, variables: Sequence[sp.Symbol], real: bool = True):
    """Solve :math:`\\nabla f = 0` and classify each solution with the Hessian.

    Returns a list of ``(point_dict, value, kind)`` where ``kind`` is
    ``'maximum'``, ``'minimum'``, ``'saddle'`` or ``'undetermined'``.
    Numerical root finding (``nroots``) is used for polynomial equations that
    do not have simple closed-form roots.
    """
    grad = gradient(expr, variables)
    H = sp.hessian(expr, variables)
    sols = sp.solve(list(grad), list(variables), dict=True)
    out = []
    for s in sols:
        vals = {k: complex(sp.N(v)) for k, v in s.items()}
        if real and any(abs(v.imag) > 1e-12 for v in vals.values()):
            continue
        point = {k: sp.Float(v.real) for k, v in vals.items()}
        Hn = H.subs(point)
        eig = [complex(sp.N(e)).real for e in Hn.eigenvals(multiple=True)]
        if all(e < 0 for e in eig):
            kind = "maximum"
        elif all(e > 0 for e in eig):
            kind = "minimum"
        elif any(e < 0 for e in eig) and any(e > 0 for e in eig):
            kind = "saddle"
        else:
            kind = "undetermined"
        out.append((point, sp.N(expr.subs(point)), kind))
    return out
