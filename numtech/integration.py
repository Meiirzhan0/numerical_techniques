r"""Numerical integration and differentiation (Lectures 20–21, Chapra Chs. 21–23).

Newton–Cotes closed formulas (trapezoidal rule, Simpson's 1/3 and 3/8 rules) in
single and multiple application, a general equal-segment integrator (1/3 rule for an
even number of segments, 3/8 + 1/3 for an odd number), integration of unequally
spaced data (trapezoidal rule, or Simpson's rules on groups of equal-width segments),
Richardson extrapolation for integrals and derivatives, and the high-accuracy
finite-difference formulas for the first derivative.

``f`` arguments are functions of one variable; with ``samples=True`` the integrators
accept arrays of function values instead (tabulated data).
"""
from __future__ import annotations

import numpy as np

from .errors import InputError

__all__ = [
    "trapezoid_single", "trapezoid", "simpson13_single", "simpson13", "simpson38_single",
    "equal_segments", "trapezoid_unequal", "group_equal_widths", "integrate_unequal",
    "richardson", "richardson_level", "forward_diff_h2", "backward_diff_h2", "central_diff_h4",
    "central_diff_h2",
]

__lectures__ = {name: [20] for name in __all__}
__lectures__.update({name: [21] for name in ("richardson", "richardson_level", "forward_diff_h2",
                                             "backward_diff_h2", "central_diff_h4", "central_diff_h2")})
__lectures__["trapezoid"] = [20, 21]


def _points(a, b, n):
    n = int(n)
    if n < 1:
        raise InputError("the number of segments n must be at least 1")
    return np.linspace(float(a), float(b), n + 1)


def _f(f, x):
    return np.array([float(f(t)) for t in np.atleast_1d(x)])


# ---------------------------------------------------------------------------
# Newton–Cotes formulas (Lecture 20)
# ---------------------------------------------------------------------------

def trapezoid_single(f, a: float, b: float) -> float:
    r"""Single trapezoidal rule :math:`I \approx (b - a)\dfrac{f(a) + f(b)}{2}` (Eq. 21.3).

    Examples
    --------
    >>> f = lambda x: 0.2 + 25*x - 200*x**2 + 675*x**3 - 900*x**4 + 400*x**5
    >>> round(trapezoid_single(f, 0, 0.8), 6)
    0.1728
    """
    return (b - a) * (f(a) + f(b)) / 2


def trapezoid(f, a: float, b: float, n: int) -> float:
    r"""Multiple-application trapezoidal rule with ``n`` equal segments (Eq. 21.9):

    .. math:: I \approx (b - a)\frac{f(x_0) + 2\sum_{i=1}^{n-1}f(x_i) + f(x_n)}{2n}

    Examples
    --------
    >>> f = lambda x: 0.2 + 25*x - 200*x**2 + 675*x**3 - 900*x**4 + 400*x**5
    >>> [round(trapezoid(f, 0, 0.8, n), 6) for n in (1, 2, 4, 10)]
    [0.1728, 1.0688, 1.4848, 1.615043]
    """
    y = _f(f, _points(a, b, n))
    return float((b - a) * (y[0] + 2 * y[1:-1].sum() + y[-1]) / (2 * n))


def simpson13_single(f, a: float, b: float) -> float:
    r"""Single Simpson's 1/3 rule :math:`I \approx (b - a)\dfrac{f(x_0) + 4f(x_1) + f(x_2)}{6}` (Eq. 21.15).

    Examples
    --------
    >>> f = lambda x: 0.2 + 25*x - 200*x**2 + 675*x**3 - 900*x**4 + 400*x**5
    >>> round(simpson13_single(f, 0, 0.8), 6)
    1.367467
    """
    return (b - a) * (f(a) + 4 * f((a + b) / 2) + f(b)) / 6


def simpson13(f, a: float, b: float, n: int) -> float:
    r"""Multiple-application Simpson's 1/3 rule, ``n`` even (Eq. 21.18):

    .. math:: I \approx (b - a)\frac{f(x_0) + 4\sum_{odd}f(x_i) + 2\sum_{even}f(x_j) + f(x_n)}{3n}

    Examples
    --------
    >>> f = lambda x: 0.2 + 25*x - 200*x**2 + 675*x**3 - 900*x**4 + 400*x**5
    >>> round(simpson13(f, 0, 0.8, 4), 6)
    1.623467
    """
    if int(n) % 2:
        raise InputError("Simpson's 1/3 rule needs an even number of segments")
    y = _f(f, _points(a, b, n))
    return float((b - a) * (y[0] + 4 * y[1:-1:2].sum() + 2 * y[2:-1:2].sum() + y[-1]) / (3 * n))


def simpson38_single(f, a: float, b: float) -> float:
    r"""Simpson's 3/8 rule :math:`I \approx (b - a)\dfrac{f(x_0) + 3f(x_1) + 3f(x_2) + f(x_3)}{8}` (Eq. 21.20).

    Examples
    --------
    >>> f = lambda x: 0.2 + 25*x - 200*x**2 + 675*x**3 - 900*x**4 + 400*x**5
    >>> round(simpson38_single(f, 0, 0.8), 6)
    1.51917
    """
    h = (b - a) / 3
    return (b - a) * (f(a) + 3 * f(a + h) + 3 * f(a + 2 * h) + f(b)) / 8


def equal_segments(f, a: float, b: float, n: int) -> float:
    r"""General equal-segment integrator: trapezoid for 1 segment, multiple Simpson 1/3 for an
    even ``n``; for an odd ``n`` the 3/8 rule on the first three segments plus the 1/3 rule on the rest.

    Examples
    --------
    >>> f = lambda x: 0.2 + 25*x - 200*x**2 + 675*x**3 - 900*x**4 + 400*x**5
    >>> [round(float(equal_segments(f, 0, 0.8, n)), 6) for n in (1, 4, 5, 41)]
    [0.1728, 1.623467, 1.611523, 1.640531]
    """
    n = int(n)
    if n == 0:
        return 0.0
    if n == 1:
        return trapezoid_single(f, a, b)
    if n % 2 == 0:
        return simpson13(f, a, b, n)
    x = _points(a, b, n)
    return simpson38_single(f, x[0], x[3]) + equal_segments(f, x[3], b, n - 3)


def trapezoid_unequal(x, y) -> float:
    r"""Trapezoidal rule for unequal segments :math:`\sum h_i\,(f_{i-1} + f_i)/2` (Eq. 21.22).

    ``y`` may be an array of values or a function.

    Examples
    --------
    >>> f = lambda x: 0.2 + 25*x - 200*x**2 + 675*x**3 - 900*x**4 + 400*x**5
    >>> pts = [0, 0.12, 0.22, 0.32, 0.36, 0.4, 0.44, 0.54, 0.64, 0.7, 0.8]
    >>> round(trapezoid_unequal(pts, f), 6)
    1.594801
    """
    x = np.asarray(x, dtype=float)
    y = _f(y, x) if callable(y) else np.asarray(y, dtype=float)
    return float(np.sum(np.diff(x) * (y[:-1] + y[1:]) / 2))


def group_equal_widths(x, tol: float = 1e-9):
    """Split a list of points into runs of consecutive equal-width segments.

    Examples
    --------
    >>> group_equal_widths([0, 0.12, 0.22, 0.32, 0.36, 0.4, 0.44, 0.54, 0.64, 0.7, 0.8])
    [[0.0, 0.12], [0.12, 0.22, 0.32], [0.32, 0.36, 0.4, 0.44], [0.44, 0.54, 0.64], [0.64, 0.7], [0.7, 0.8]]
    """
    x = [float(v) for v in x]
    groups, current = [], [x[0], x[1]]
    for k in range(2, len(x)):
        if abs((x[k] - x[k - 1]) - (current[-1] - current[-2])) < tol:
            current.append(x[k])
        else:
            groups.append(current)
            current = [current[-1], x[k]]
    groups.append(current)
    return groups


def integrate_unequal(x, f) -> float:
    """Unequal segments, exploiting local equal-width runs with Simpson's rules (Chapra §21.3)."""
    if not callable(f):
        raise InputError("pass a function so that the rules can evaluate it at the points")
    return float(sum(equal_segments(f, g[0], g[-1], len(g) - 1) for g in group_equal_widths(x)))


# ---------------------------------------------------------------------------
# Richardson extrapolation and differentiation (Lecture 21)
# ---------------------------------------------------------------------------

def richardson(estimate_h: float, estimate_h2: float, order: int = 2) -> float:
    r"""Richardson extrapolation for two estimates with steps :math:`h` and :math:`h/2` and error
    :math:`O(h^{order})`: :math:`\dfrac{2^{order}I(h/2) - I(h)}{2^{order} - 1}`.

    ``order=2`` gives Eq. (22.5) :math:`\tfrac43I_m - \tfrac13I_l` (also Eq. 23.8 for derivatives),
    ``order=4`` gives Eq. (22.6) :math:`\tfrac{16}{15}I_m - \tfrac1{15}I_l`.

    Examples
    --------
    >>> round(richardson(0.1728, 1.0688), 6), round(richardson(1.0688, 1.4848), 6)
    (1.367467, 1.623467)
    >>> round(richardson(1.3674666666666666, 1.6234666666666666, order=4), 6)
    1.640533
    """
    k = 2 ** order
    return (k * estimate_h2 - estimate_h) / (k - 1)


def richardson_level(estimates, order: int = 2):
    """Apply :func:`richardson` to each consecutive pair of estimates (step halved each time)."""
    return [richardson(a, b, order) for a, b in zip(estimates[:-1], estimates[1:])]


def central_diff_h2(f, x: float, h: float) -> float:
    r"""Centered difference :math:`\dfrac{f(x+h) - f(x-h)}{2h}`, :math:`O(h^2)`."""
    return (f(x + h) - f(x - h)) / (2 * h)


def forward_diff_h2(f, x: float, h: float) -> float:
    r"""High-accuracy forward difference :math:`\dfrac{-f(x+2h) + 4f(x+h) - 3f(x)}{2h}`, :math:`O(h^2)`.

    Examples
    --------
    >>> f = lambda x: -0.1*x**4 - 0.15*x**3 - 0.5*x**2 - 0.25*x + 1.2
    >>> round(forward_diff_h2(f, 0.5, 0.25), 6)
    -0.859375
    """
    return (-f(x + 2 * h) + 4 * f(x + h) - 3 * f(x)) / (2 * h)


def backward_diff_h2(f, x: float, h: float) -> float:
    r"""High-accuracy backward difference :math:`\dfrac{3f(x) - 4f(x-h) + f(x-2h)}{2h}`, :math:`O(h^2)`.

    Examples
    --------
    >>> f = lambda x: -0.1*x**4 - 0.15*x**3 - 0.5*x**2 - 0.25*x + 1.2
    >>> round(backward_diff_h2(f, 0.5, 0.25), 6)
    -0.878125
    """
    return (3 * f(x) - 4 * f(x - h) + f(x - 2 * h)) / (2 * h)


def central_diff_h4(f, x: float, h: float) -> float:
    r"""High-accuracy centered difference :math:`\dfrac{-f(x+2h) + 8f(x+h) - 8f(x-h) + f(x-2h)}{12h}`, :math:`O(h^4)`.

    Examples
    --------
    >>> f = lambda x: -0.1*x**4 - 0.15*x**3 - 0.5*x**2 - 0.25*x + 1.2
    >>> round(central_diff_h4(f, 0.5, 0.25), 10)
    -0.9125
    """
    return (-f(x + 2 * h) + 8 * f(x + h) - 8 * f(x - h) + f(x - 2 * h)) / (12 * h)
