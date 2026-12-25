r"""Symbolic (SymPy) versions of the lecture formulas.

The interpolation functions take the **nodes** ``xs = [x_0, ..., x_n]`` and the **values**
``fs = [f(x_0), ..., f(x_n)]`` as ordinary Python lists. The same function works for

* symbols – the general formula, e.g. ``xs, fs = node_symbols(2)``;
* numbers – the polynomial through a data set, e.g. ``newton_poly([1, 4, 6], np.log([1, 4, 6]))``.

The optimization helpers (gradient, line function, stationary points) work on SymPy expressions.
"""
from __future__ import annotations

from typing import Sequence

import sympy as sp

from .errors import InputError

__all__ = [
    "x", "h", "node_symbols", "divided_difference", "node_product", "newton_poly",
    "lagrange_basis", "lagrange_poly", "error_estimate",
    "gradient", "line_function", "stationary_points",
]

__lectures__ = {**{name: [16] for name in ("node_symbols", "divided_difference", "node_product", "newton_poly",
                                         "lagrange_basis", "lagrange_poly", "error_estimate")},
                **{name: [12] for name in ("gradient", "line_function", "stationary_points")}}

x, h = sp.symbols("x h")


def node_symbols(n: int):
    r"""Symbols for ``n + 1`` nodes and values: :math:`x_0, \dots, x_n` and :math:`f_0, \dots, f_n`
    (:math:`f_i` stands for :math:`f(x_i)`).

    Examples
    --------
    >>> node_symbols(2)
    ([x_0, x_1, x_2], [f_0, f_1, f_2])
    """
    if n < 0:
        raise InputError("n must be non-negative")
    return list(sp.symbols(f"x_0:{n + 1}")), list(sp.symbols(f"f_0:{n + 1}"))


def divided_difference(xs: Sequence, fs: Sequence):
    r"""Finite divided difference :math:`f[x_n, \dots, x_0]` of the nodes ``xs`` and values ``fs``
    (recursive definition).

    .. math::
        f[x_n,\dots,x_0] = \frac{f[x_n,\dots,x_1] - f[x_{n-1},\dots,x_0]}{x_n - x_0},\qquad f[x_0] = f(x_0)

    Examples
    --------
    >>> xs, fs = node_symbols(1)
    >>> divided_difference(xs, fs)
    (-f_0 + f_1)/(-x_0 + x_1)
    >>> round(divided_difference([1, 4, 6], [0, 1.386294, 1.791759]), 7)
    -0.0518731
    """
    if len(xs) != len(fs) or not len(xs):
        raise InputError("xs and fs must be non-empty and of equal length")
    if len(xs) == 1:
        return fs[0]
    return (divided_difference(xs[1:], fs[1:]) - divided_difference(xs[:-1], fs[:-1])) / (xs[-1] - xs[0])


def node_product(xs: Sequence, var: sp.Symbol = x):
    r"""Product :math:`(x - x_0)(x - x_1)\cdots(x - x_{n})` over the given nodes (1 for no nodes)."""
    product = sp.Integer(1)
    for xk in xs:
        product *= var - xk
    return product


def newton_poly(xs: Sequence, fs: Sequence, var: sp.Symbol = x):
    r"""Newton divided-difference polynomial through the points ``(xs[i], fs[i])``

    .. math:: f_n(x) = \sum_{k=0}^{n} f[x_k,\dots,x_0]\,(x-x_0)\cdots(x-x_{k-1})

    Examples
    --------
    >>> import math
    >>> p = newton_poly([1, 4, 6], [math.log(1), math.log(4), math.log(6)])
    >>> round(float(p.subs(x, 2)), 6)
    0.565844
    """
    return sp.Add(*[divided_difference(xs[:k + 1], fs[:k + 1]) * node_product(xs[:k], var)
                    for k in range(len(xs))])


def lagrange_basis(xs: Sequence, i: int, var: sp.Symbol = x):
    r"""Lagrange basis polynomial :math:`L_i(x) = \prod_{j \ne i} \dfrac{x - x_j}{x_i - x_j}`."""
    if not 0 <= i < len(xs):
        raise InputError("i must be a valid node index")
    return sp.Mul(*[(var - xj) / (xs[i] - xj) for j, xj in enumerate(xs) if j != i])


def lagrange_poly(xs: Sequence, fs: Sequence, var: sp.Symbol = x):
    r"""Lagrange polynomial :math:`f_n(x) = \sum_{i=0}^{n} L_i(x)\,f(x_i)`."""
    return sp.Add(*[lagrange_basis(xs, i, var) * fi for i, fi in enumerate(fs)])


def error_estimate(xs: Sequence, fs: Sequence, var: sp.Symbol = x):
    r"""Error estimate of the polynomial through all but the **last** point, using the last point:
    :math:`R_n \approx f[x_{n+1},\dots,x_0]\,(x-x_0)\cdots(x-x_n)`."""
    return divided_difference(xs, fs) * node_product(xs[:-1], var)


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
