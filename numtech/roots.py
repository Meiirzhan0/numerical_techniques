r"""Roots of equations (Lectures 4–7, Chapra Part Two).

Bracketing methods keep an interval :math:`[x_l, x_u]` with
:math:`f(x_l)f(x_u) < 0`.  Every iterative driver returns a :class:`RootResult`;
the single-step functions (``*_step``) return plain tuples so that one
iteration can be shown and checked on its own (or repeated in a ``for`` loop).

Relative errors are fractions (``1e-6`` = 0.0001 %).
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Callable

from .accuracy import approx_relative_error
from .errors import ConvergenceError, InputError, NumericalError, check_finite

__all__ = [
    "RootResult", "CountingFunction", "bisection_step", "bisection_step_fewer_calls", "bisection",
    "bisection_error_bound", "bisection_iterations_needed",
    "false_position_step", "false_position",
    "fixed_point", "newton_step", "newton_raphson", "secant_step", "secant",
    "modified_secant_step", "modified_secant", "modified_newton_step", "modified_newton",
    "newton_system_step", "newton_system", "convergence_ratios",
]

__lectures__ = {
    "RootResult": [4, 5, 6, 7], "bisection_step": [4, 5], "bisection": [4], "bisection_error_bound": [4],
    "bisection_iterations_needed": [4], "CountingFunction": [5], "bisection_step_fewer_calls": [5],
    "false_position_step": [5], "false_position": [5],
    "fixed_point": [6], "newton_step": [6, 7], "newton_raphson": [6, 7], "secant_step": [6],
    "secant": [6], "modified_secant_step": [6], "modified_secant": [6, 11],
    "convergence_ratios": [6, 7], "modified_newton_step": [7], "modified_newton": [7],
    "newton_system_step": [7, 9], "newton_system": [7, 9],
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


# ---------------------------------------------------------------------------
# counting function evaluations (Lecture 5)
# ---------------------------------------------------------------------------

class CountingFunction:
    """Wrap ``f`` and count how often it is called (``.calls``).

    Used to compare methods by the number of function evaluations – the
    relevant cost when ``f`` is expensive.

    Examples
    --------
    >>> f = CountingFunction(lambda x: x * x)
    >>> f(2.0) + f(3.0), f.calls
    (13.0, 2)
    """

    def __init__(self, f: Callable[[float], float]):
        self.f, self.calls = f, 0

    def __call__(self, x):
        self.calls += 1
        return self.f(x)

    def reset(self):
        self.calls = 0


def bisection_step_fewer_calls(f: Callable[[float], float], state):
    r"""Bisection step that evaluates ``f`` only **once** per iteration.

    ``state = (f_l, x_l, x_r, x_u)`` stores :math:`f(x_l)` so that it is not recomputed.

    Examples
    --------
    >>> import math
    >>> f = lambda x: x - 0.1 * math.sin(x) - 0.5
    >>> s = bisection_step_fewer_calls(f, (f(0.5), 0.5, 0.5, 0.6))
    >>> [round(v, 6) for v in s]
    [-0.002269, 0.55, 0.55, 0.6]
    """
    fl, xl, _, xu = state
    xr = (xl + xu) / 2
    fr = _value(f, xr)
    if fl * fr > 0:
        return (fr, xr, xr, xu)
    if fl * fr < 0:
        return (fl, xl, xr, xr)
    return (fr, xr, xr, xr)


# ---------------------------------------------------------------------------
# false position (Lecture 5)
# ---------------------------------------------------------------------------

def false_position_step(f: Callable[[float], float], state):
    r"""One false-position iteration with one function evaluation.

    ``state = (f_l, x_l, x_r, x_u, f_u)``; the new estimate is Eq. (5.7)

    .. math:: x_r = x_u - \frac{f(x_u)(x_l - x_u)}{f(x_l) - f(x_u)}

    Examples
    --------
    >>> import math
    >>> f = lambda x: x - 0.1 * math.sin(x) - 0.5
    >>> round(false_position_step(f, (f(0.5), 0.5, 0.5, 0.6, f(0.6)))[2], 10)
    0.5524086591
    """
    fl, xl, _, xu, fu = state
    if fl == fu:
        raise NumericalError("f(xl) = f(xu): the false-position line is horizontal")
    xr = xu - fu * (xl - xu) / (fl - fu)
    fr = _value(f, xr)
    if fl * fr > 0:
        return (fr, xr, xr, xu, fu)
    if fl * fr < 0:
        return (fl, xl, xr, xr, fr)
    return (fr, xr, xr, xr, fr)


def false_position(f: Callable[[float], float], xl: float, xu: float, es: float = 1e-6,
                   max_iter: int = 100, modified: bool = False,
                   raise_on_failure: bool = False) -> RootResult:
    r"""False-position (regula falsi) method, optionally *modified*.

    With ``modified=True`` the function value at a bound that stays fixed for two
    consecutive iterations is halved, which cures the one-sidedness of the method.

    ``history`` holds the states ``(f_l, x_l, x_r, x_u, f_u)``.

    Examples
    --------
    >>> import math
    >>> r = false_position(lambda x: x - 0.1 * math.sin(x) - 0.5, 0.5, 0.6)
    >>> r.n_iter, round(r.root, 9)
    (3, 0.552479987)
    >>> g = lambda x: x ** 10 - 1
    >>> round(false_position(g, 0, 1.3, max_iter=5).root, 4)
    0.4079
    >>> round(false_position(g, 0, 1.3, max_iter=5, modified=True).root, 4)
    1.0669
    """
    _check_bracket(f, xl, xu)
    state = (_value(f, xl), float(xl), float(xl), float(xu), _value(f, xu))
    history, ea = [state], math.inf
    for _ in range(int(max_iter)):
        new = false_position_step(f, state)
        if modified and len(history) >= 1:
            fl, a, xr, b, fu = new
            if fl == state[0]:          # lower bound stuck
                fl = fl / 2
            if fu == state[4]:          # upper bound stuck
                fu = fu / 2
            new = (fl, a, xr, b, fu)
        ea = abs(approx_relative_error(state[2], new[2])) if new[2] != 0 else 0.0
        history.append(new)
        state = new
        if ea <= es or new[1] == new[3]:
            return RootResult(state[2], len(history) - 1, ea, True, history,
                              f"|ea| <= {es} after {len(history) - 1} iterations")
    result = RootResult(state[2], len(history) - 1, ea, False, history,
                        f"es = {es} not reached in {max_iter} iterations")
    if raise_on_failure:
        raise ConvergenceError(result.message, result)
    return result


# ---------------------------------------------------------------------------
# open methods (Lectures 6–7)
# ---------------------------------------------------------------------------

def _iterate(step, x0, es, max_iter, raise_on_failure, estimate=lambda s: s):
    """Generic driver for open methods: stops on |ea| <= es, divergence or max_iter."""
    state = x0
    history = [state]
    ea = math.inf
    for _ in range(int(max_iter)):
        try:
            new = step(state)
            est = float(estimate(new))
        except (ZeroDivisionError, OverflowError, NumericalError) as exc:
            result = RootResult(float(estimate(state)), len(history) - 1, ea, False, history,
                                f"iteration broke down: {exc}")
            if raise_on_failure:
                raise ConvergenceError(result.message, result) from exc
            return result
        history.append(new)
        if not math.isfinite(est):
            result = RootResult(est, len(history) - 1, math.nan, False, history, "the iteration diverged")
            if raise_on_failure:
                raise ConvergenceError(result.message, result)
            return result
        prev = float(estimate(state))
        ea = abs(approx_relative_error(prev, est)) if est != 0 else (0.0 if prev == 0 else 1.0)
        state = new
        if ea <= es:
            return RootResult(est, len(history) - 1, ea, True, history,
                              f"|ea| <= {es} after {len(history) - 1} iterations")
    result = RootResult(float(estimate(state)), len(history) - 1, ea, False, history,
                        f"es = {es} not reached in {max_iter} iterations")
    if raise_on_failure:
        raise ConvergenceError(result.message, result)
    return result


def fixed_point(g: Callable[[float], float], x0: float, es: float = 1e-6, max_iter: int = 100,
                raise_on_failure: bool = False) -> RootResult:
    r"""Simple fixed-point iteration :math:`x_{i+1} = g(x_i)` (Eq. 6.2).

    Converges (linearly) if :math:`|g'(x)| < 1` near the root.

    Examples
    --------
    >>> import math
    >>> r = fixed_point(lambda x: math.exp(-x), 0.0, es=1e-4)
    >>> [round(v, 6) for v in r.history[:4]]
    [0.0, 1.0, 0.367879, 0.692201]
    >>> round(r.root, 3)
    0.567
    """
    return _iterate(lambda x: _value(g, x), float(x0), es, max_iter, raise_on_failure)


def newton_step(f: Callable[[float], float], df: Callable[[float], float], x: float) -> float:
    r"""Newton–Raphson step :math:`x_{i+1} = x_i - f(x_i)/f'(x_i)` (Eq. 6.6).

    Examples
    --------
    >>> import math
    >>> newton_step(lambda x: math.exp(-x) - x, lambda x: -math.exp(-x) - 1, 0.0)
    0.5
    """
    d = _value(df, x)
    if d == 0:
        raise NumericalError(f"f'(x) = 0 at x = {x}: division by zero in the Newton-Raphson formula")
    return x - _value(f, x) / d


def newton_raphson(f, df, x0: float, es: float = 1e-10, max_iter: int = 50,
                   raise_on_failure: bool = False) -> RootResult:
    r"""Newton–Raphson method (quadratically convergent for simple roots).

    Examples
    --------
    >>> import math
    >>> r = newton_raphson(lambda x: math.exp(-x) - x, lambda x: -math.exp(-x) - 1, 0.0)
    >>> [round(v, 10) for v in r.history[:4]]
    [0.0, 0.5, 0.5663110032, 0.567143165]
    """
    return _iterate(lambda x: newton_step(f, df, x), float(x0), es, max_iter, raise_on_failure)


def secant_step(f: Callable[[float], float], pair):
    r"""Secant step on the pair :math:`(x_{i-1}, x_i)` → :math:`(x_i, x_{i+1})` (Eq. 6.7).

    Examples
    --------
    >>> import math
    >>> round(secant_step(lambda x: math.exp(-x) - x, (0.0, 1.0))[1], 10)
    0.6126998368
    """
    xm1, xi = pair
    fm1, fi = _value(f, xm1), _value(f, xi)
    if fm1 == fi:
        raise NumericalError("f(x_{i-1}) = f(x_i): division by zero in the secant formula")
    return (xi, xi - fi * (xm1 - xi) / (fm1 - fi))


def secant(f, x_prev: float, x0: float, es: float = 1e-10, max_iter: int = 50,
           raise_on_failure: bool = False) -> RootResult:
    """Secant method from two initial estimates (``history`` holds the pairs)."""
    return _iterate(lambda p: secant_step(f, p), (float(x_prev), float(x0)), es, max_iter,
                    raise_on_failure, estimate=lambda p: p[1])


def modified_secant_step(f: Callable[[float], float], x: float, delta: float = 0.01) -> float:
    r"""Modified secant step :math:`x_{i+1} = x_i - \dfrac{\delta x_i f(x_i)}{f(x_i + \delta x_i) - f(x_i)}` (Eq. 6.8).

    Examples
    --------
    >>> import math
    >>> round(modified_secant_step(lambda x: math.exp(-x) - x, 1.0, 0.01), 10)
    0.5372626655
    """
    if x == 0:
        raise NumericalError("the modified secant method cannot start from x = 0")
    fx = _value(f, x)
    d = _value(f, x + delta * x) - fx
    if d == 0:
        raise NumericalError("zero denominator in the modified secant formula")
    return x - delta * x * fx / d


def modified_secant(f, x0: float, delta: float = 0.01, es: float = 1e-10, max_iter: int = 50,
                    raise_on_failure: bool = False) -> RootResult:
    """Modified secant method (one initial guess and a perturbation fraction ``delta``)."""
    return _iterate(lambda x: modified_secant_step(f, x, delta), float(x0), es, max_iter,
                    raise_on_failure)


def modified_newton_step(f, df, d2f, x: float) -> float:
    r"""Modified Newton–Raphson step for multiple roots (Eq. 6.16):

    .. math:: x_{i+1} = x_i - \frac{f(x_i)f'(x_i)}{[f'(x_i)]^2 - f(x_i)f''(x_i)}

    Examples
    --------
    >>> f = lambda x: (x - 3) * (x - 1) ** 2
    >>> df = lambda x: 3 * x ** 2 - 10 * x + 7
    >>> d2f = lambda x: 6 * x - 10
    >>> round(modified_newton_step(f, df, d2f, 0.0), 10)
    1.1052631579
    """
    fx, d1 = _value(f, x), _value(df, x)
    den = d1 * d1 - fx * _value(d2f, x)
    if den == 0:
        raise NumericalError(f"zero denominator in the modified Newton-Raphson formula at x = {x}")
    return x - fx * d1 / den


def modified_newton(f, df, d2f, x0: float, es: float = 1e-10, max_iter: int = 50,
                    raise_on_failure: bool = False) -> RootResult:
    """Modified Newton–Raphson method (quadratic convergence also for multiple roots)."""
    return _iterate(lambda x: modified_newton_step(f, df, d2f, x), float(x0), es, max_iter,
                    raise_on_failure)


def newton_system_step(F, J, x):
    r"""One Newton–Raphson step for a system :math:`\mathbf f(\mathbf x) = 0`:

    solve :math:`J(\mathbf x_i)\,\Delta\mathbf x = -\mathbf f(\mathbf x_i)`,
    :math:`\mathbf x_{i+1} = \mathbf x_i + \Delta\mathbf x`. For two equations this is
    Eq. (6.24) (Cramer's rule).

    Examples
    --------
    >>> F = lambda p: [p[0]**2 + p[0]*p[1] - 10, p[1] + 3*p[0]*p[1]**2 - 57]
    >>> J = lambda p: [[2*p[0] + p[1], p[0]], [3*p[1]**2, 1 + 6*p[0]*p[1]]]
    >>> [round(float(v), 6) for v in newton_system_step(F, J, [1.5, 3.5])]
    [2.036029, 2.843875]
    """
    import numpy as np
    x = np.asarray(x, dtype=float)
    Jx = np.asarray(J(x), dtype=float)
    Fx = np.asarray(F(x), dtype=float)
    if abs(np.linalg.det(Jx)) < 1e-300:
        raise NumericalError(f"the Jacobian is singular at x = {x.tolist()}")
    return x + np.linalg.solve(Jx, -Fx)


def newton_system(F, J, x0, es: float = 1e-10, max_iter: int = 50,
                  raise_on_failure: bool = False) -> RootResult:
    r"""Newton–Raphson for nonlinear systems; ``ea`` is the largest relative change of a component.

    Examples
    --------
    >>> F = lambda p: [p[0]**2 + p[0]*p[1] - 10, p[1] + 3*p[0]*p[1]**2 - 57]
    >>> J = lambda p: [[2*p[0] + p[1], p[0]], [3*p[1]**2, 1 + 6*p[0]*p[1]]]
    >>> r = newton_system(F, J, [1.5, 3.5])
    >>> [round(float(v), 9) for v in r.root], r.converged
    ([2.0, 3.0], True)
    """
    import numpy as np
    x = np.asarray(x0, dtype=float)
    history, ea = [x.copy()], math.inf
    for _ in range(int(max_iter)):
        try:
            new = newton_system_step(F, J, x)
        except NumericalError as exc:
            res = RootResult(x, len(history) - 1, ea, False, history, str(exc))
            if raise_on_failure:
                raise ConvergenceError(res.message, res) from exc
            return res
        history.append(new)
        with np.errstate(divide="ignore", invalid="ignore"):
            ea = float(np.max(np.abs(np.where(new != 0, (new - x) / new, new - x))))
        x = new
        if ea <= es:
            return RootResult(x, len(history) - 1, ea, True, history,
                              f"|ea| <= {es} after {len(history) - 1} iterations")
    res = RootResult(x, len(history) - 1, ea, False, history, f"es = {es} not reached")
    if raise_on_failure:
        raise ConvergenceError(res.message, res)
    return res


def convergence_ratios(errors, order: int = 1):
    r"""Ratios :math:`E_{i+1}/E_i^{\,order}` of successive true errors.

    Roughly constant ratios with ``order=1`` indicate linear convergence, with
    ``order=2`` quadratic convergence. Zero errors end the list.

    Examples
    --------
    >>> [round(r, 3) for r in convergence_ratios([0.1, 0.01, 0.0001], order=2)]
    [1.0, 1.0]
    """
    out = []
    for a, b in zip(errors[:-1], errors[1:]):
        if a == 0:
            break
        out.append(abs(b) / abs(a) ** order)
    return out
