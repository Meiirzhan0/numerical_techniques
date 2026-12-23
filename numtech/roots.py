r"""Roots of equations (Lectures 4–7, Chapra Part Two).

Bracketing methods keep an interval :math:`[x_l, x_u]` with
:math:`f(x_l)f(x_u) < 0`.  Every iterative driver returns a :class:`RootResult`;
the single-step *core* functions (``*_step``) return plain tuples so that
they can be iterated by hand or with :func:`numtech.functional.nest_list`.

Relative errors are fractions (``1e-6`` = 0.0001 %).
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Callable

from .accuracy import approx_relative_error
from .errors import ConvergenceError, InputError, NumericalError, check_finite

__all__ = [
    "RootResult", "bisection_step", "bisection", "bisection_error_bound",
    "bisection_iterations_needed",
]

__lectures__ = {
    "RootResult": [4], "bisection_step": [4], "bisection": [4],
    "bisection_error_bound": [4], "bisection_iterations_needed": [4],
}


@dataclass
class RootResult:
    """Result of an iterative root-finding method.

    Attributes
    ----------
    root : float
        Final estimate of the root.
    n_iter : int
        Number of iterations performed.
    ea : float
        Last approximate relative error (fraction).
    converged : bool
        Whether the stopping criterion was met.
    history : list
        Method-specific record of every iteration (e.g. ``(xl, xr, xu)`` triples).
    message : str
    """

    root: float
    n_iter: int
    ea: float
    converged: bool = True
    history: list = field(default_factory=list)
    message: str = ""

    def __repr__(self) -> str:
        return (f"RootResult(root={self.root:.12g}, n_iter={self.n_iter}, ea={self.ea:.3g}, "
                f"converged={self.converged})")


def _value(f, x):
    try:
        y = float(f(x))
    except (ZeroDivisionError, ValueError) as exc:
        raise NumericalError(f"f cannot be evaluated at x = {x}") from exc
    return check_finite(y, f"f({x})")


def _check_bracket(f, xl, xu):
    if not xl < xu:
        raise InputError(f"the lower bound must be smaller than the upper bound, got [{xl}, {xu}]")
    if _value(f, xl) * _value(f, xu) > 0:
        raise InputError(f"f(xl) and f(xu) have the same sign on [{xl}, {xu}]: "
                         "the interval does not bracket a root")


# ---------------------------------------------------------------------------
# bisection
# ---------------------------------------------------------------------------

def bisection_step(f: Callable[[float], float], state):
    r"""One bisection iteration ("core" function).

    Parameters
    ----------
    f : callable
    state : (xl, xr, xu)
        Lower bound, current root estimate, upper bound.

    Returns
    -------
    (xl, xr, xu)
        The new triple: :math:`x_r = (x_l + x_u)/2`; if :math:`f(x_l)f(x_r) > 0`
        the root is in the upper half (:math:`x_l = x_r`), if it is negative in
        the lower half (:math:`x_u = x_r`), and if it is zero :math:`x_r` is the root.

    Examples
    --------
    >>> import math
    >>> f = lambda x: x - 0.1 * math.sin(x) - 0.5
    >>> bisection_step(f, (0.5, 0.5, 0.6))
    (0.55, 0.55, 0.6)
    """
    xl, _, xu = state
    xr = (xl + xu) / 2
    test = _value(f, xl) * _value(f, xr)
    if test > 0:
        return (xr, xr, xu)
    if test < 0:
        return (xl, xr, xr)
    return (xr, xr, xr)


def bisection(f: Callable[[float], float], xl: float, xu: float, es: float = 1e-6,
              max_iter: int = 100, raise_on_failure: bool = False) -> RootResult:
    r"""Bisection method.

    Iterates :func:`bisection_step` from ``(xl, xl, xu)`` until the approximate
    relative error between successive estimates satisfies
    :math:`|\varepsilon_a| \le \varepsilon_s`.

    Parameters
    ----------
    f : callable
        Continuous function with :math:`f(x_l)f(x_u) < 0`.
    xl, xu : float
        Initial bracket.
    es : float
        Stopping criterion (fraction).
    max_iter : int
        Maximum number of iterations.
    raise_on_failure : bool
        Raise :class:`ConvergenceError` if ``es`` is not reached.

    Returns
    -------
    RootResult
        ``history`` holds the ``(xl, xr, xu)`` triple of every iteration,
        starting with the initial one.

    Examples
    --------
    >>> import math
    >>> r = bisection(lambda x: x - 0.1 * math.sin(x) - 0.5, 0.5, 0.6, 1e-6)
    >>> r.n_iter, round(r.root, 9)
    (18, 0.552479935)
    """
    _check_bracket(f, xl, xu)
    state = (float(xl), float(xl), float(xu))
    history = [state]
    ea = math.inf
    for _ in range(int(max_iter)):
        new = bisection_step(f, state)
        ea = abs(approx_relative_error(state[1], new[1])) if new[1] != 0 else 0.0
        history.append(new)
        state = new
        if ea <= es or new[0] == new[2]:
            return RootResult(state[1], len(history) - 1, ea, True, history,
                              f"|ea| <= {es} after {len(history) - 1} iterations")
    result = RootResult(state[1], len(history) - 1, ea, False, history,
                        f"es = {es} not reached in {max_iter} iterations")
    if raise_on_failure:
        raise ConvergenceError(result.message, result)
    return result


def bisection_error_bound(xl: float, xu: float) -> float:
    r"""Upper bound of the true error of the midpoint: :math:`\Delta x/2 = (x_u - x_l)/2`."""
    return abs(xu - xl) / 2


def bisection_iterations_needed(xl: float, xu: float, ead: float) -> int:
    r"""Iterations needed for an absolute error :math:`E_{a,d}`: :math:`n = \lceil\log_2(\Delta x^0/E_{a,d})\rceil`.

    Examples
    --------
    >>> bisection_iterations_needed(0.5, 0.6, 0.001 * 0.55248)
    8
    """
    if ead <= 0:
        raise InputError("the desired error must be positive")
    return max(0, math.ceil(math.log2(abs(xu - xl) / ead) - 1e-12))
