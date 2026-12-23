r"""Ordinary differential equations (Lectures 1, 13, 22, 23).

Euler's method and the falling parachutist (Lecture 1); Runge–Kutta methods
defined by their coefficients :math:`a_i, p_i, q_{ij}` (Chapra Eq. 25.28),
step-halving error estimates and adaptive step-size control (Lectures 22–23);
systems of ODEs (vector ``y``) and a projectile with quadratic drag (Lecture 13).

The model of the course introduction: a parachutist of mass :math:`m` falls
from rest with a drag force :math:`b v^2`,

.. math:: m\frac{dv}{dt} = m g - b v^2, \qquad v(0) = 0,

with the exact solution :math:`v(t) = \sqrt{gm/b}\,\tanh\!\left(\sqrt{gb/m}\,t\right)`.
"""
from __future__ import annotations

import math
from typing import Callable

import numpy as np

from .errors import InputError, check_finite

__all__ = ["euler", "parachutist_rhs", "parachutist_exact", "terminal_velocity",
           "RK_METHODS", "rk_step", "rk_solve", "step_halving_error", "rk_adaptive_step", "rk_adaptive",
           "projectile_drag_rhs", "integrate_until"]

__lectures__ = {"euler": [1, 22], "parachutist_rhs": [1, 23], "parachutist_exact": [1, 23],
                "terminal_velocity": [1], "RK_METHODS": [22, 23], "rk_step": [22, 23], "rk_solve": [22, 23],
                "step_halving_error": [23], "rk_adaptive_step": [23], "rk_adaptive": [23],
                "projectile_drag_rhs": [13, 23], "integrate_until": [13]}


def euler(f: Callable[[float, float], float], t0: float, y0: float, h: float, t_end: float):
    r"""Explicit Euler method :math:`y_{i+1} = y_i + f(t_i, y_i)\,h`.

    Parameters
    ----------
    f : callable
        Right-hand side ``f(t, y)`` of :math:`dy/dt = f(t, y)`.
    t0, y0 : float
        Initial condition.
    h : float
        Step size (> 0).
    t_end : float
        Final time; ``round((t_end - t0)/h)`` steps are taken.

    Returns
    -------
    t, y : ndarray
        Times and solution values (first entries = initial condition).

    Examples
    --------
    >>> t, v = euler(parachutist_rhs(80, 20, 10), 0, 0, 0.5, 1.0)
    >>> v.tolist()
    [0.0, 5.0, 6.875]
    """
    if h <= 0:
        raise InputError("the step size h must be positive")
    n = int(round((t_end - t0) / h))
    if n < 1:
        raise InputError("t_end must be at least one step after t0")
    t = t0 + h * np.arange(n + 1)
    y = np.empty(n + 1)
    y[0] = y0
    for i in range(n):
        y[i + 1] = y[i] + f(t[i], y[i]) * h
    check_finite(y, "Euler solution")
    return t, y


def parachutist_rhs(m: float, b: float, g: float = 9.81) -> Callable[[float, float], float]:
    r"""Right-hand side :math:`dv/dt = g - (b/m)v^2` of the parachutist model."""
    if m <= 0 or b <= 0:
        raise InputError("mass m and drag coefficient b must be positive")
    return lambda t, v: g - b / m * v ** 2


def parachutist_exact(t, m: float, b: float, g: float = 9.81):
    r"""Exact solution :math:`v(t) = \sqrt{gm/b}\,\tanh(\sqrt{gb/m}\,t)`."""
    t = np.asarray(t, dtype=float)
    return np.sqrt(g * m / b) * np.tanh(np.sqrt(g * b / m) * t)


def terminal_velocity(m: float, b: float, g: float = 9.81) -> float:
    r"""Terminal velocity :math:`\sqrt{gm/b}` (the limit of :math:`v(t)` as :math:`t\to\infty`)."""
    return float(np.sqrt(g * m / b))


# ---------------------------------------------------------------------------
# Runge–Kutta methods (Lectures 22–23)
# ---------------------------------------------------------------------------

#: Coefficients of explicit RK methods: ``a`` (weights), ``p`` (nodes p_1..p_{n-1}),
#: ``q`` (rows q_{k,1..k}), see Chapra Eq. (25.28):
#: :math:`y_{i+1} = y_i + h\sum a_j k_j`, :math:`k_1 = f(x_i, y_i)`,
#: :math:`k_{j+1} = f(x_i + p_j h,\; y_i + h\sum_{l\le j} q_{jl}k_l)`.
RK_METHODS = {
    "euler": {"order": 1, "a": [1.0], "p": [], "q": []},
    "heun": {"order": 2, "a": [0.5, 0.5], "p": [1.0], "q": [[1.0]]},
    "midpoint": {"order": 2, "a": [0.0, 1.0], "p": [0.5], "q": [[0.5]]},
    "ralston": {"order": 2, "a": [1 / 3, 2 / 3], "p": [0.75], "q": [[0.75]]},
    "rk3": {"order": 3, "a": [1 / 6, 2 / 3, 1 / 6], "p": [0.5, 1.0], "q": [[0.5], [-1.0, 2.0]]},
    "rk4": {"order": 4, "a": [1 / 6, 1 / 3, 1 / 3, 1 / 6], "p": [0.5, 0.5, 1.0],
            "q": [[0.5], [0.0, 0.5], [0.0, 0.0, 1.0]]},
}


def _method(method):
    if isinstance(method, dict):
        return method
    try:
        return RK_METHODS[str(method).lower()]
    except KeyError:
        raise InputError(f"unknown RK method {method!r}; choose one of {sorted(RK_METHODS)}") from None


def rk_step(f, x: float, y, h: float, method="rk4"):
    r"""One Runge–Kutta step :math:`y_{i+1} = y_i + \phi(x_i, y_i, h)\,h` (Eq. 25.1).

    ``y`` may be a number or a vector (system of ODEs); ``f(x, y)`` returns the slope(s).
    ``method`` is a name from :data:`RK_METHODS` or a dict with ``a``, ``p``, ``q``.

    Examples
    --------
    >>> f = lambda x, y: -2*x**3 + 12*x**2 - 20*x + 8.5
    >>> [round(rk_step(f, 0, 1, 0.5, m), 10) for m in ("euler", "midpoint", "rk4")]
    [5.25, 3.109375, 3.21875]
    >>> rk_step(lambda x, y: [-0.5*y[0], 4 - 0.3*y[1] - 0.1*y[0]], 0, [4, 6], 0.5, "euler").tolist()
    [3.0, 6.9]
    """
    m = _method(method)
    scalar = np.ndim(y) == 0
    y = np.asarray(y, dtype=float)
    ks = [np.asarray(f(x, y if not scalar else float(y)), dtype=float)]
    for j, (pj, qrow) in enumerate(zip(m["p"], m["q"])):
        yj = y + h * sum(qjl * kl for qjl, kl in zip(qrow, ks))
        ks.append(np.asarray(f(x + pj * h, yj if not scalar else float(yj)), dtype=float))
    phi = sum(a * k for a, k in zip(m["a"], ks))
    new = y + phi * h
    return float(new) if scalar else new


def rk_solve(f, x0: float, y0, h: float, x_end: float, method="rk4"):
    """Integrate with a constant step from ``x0`` to ``x_end`` (``round((x_end-x0)/h)`` steps).

    Returns ``x`` (shape (n+1,)) and ``y`` (shape (n+1,) or (n+1, m) for systems).

    Examples
    --------
    >>> f = lambda x, y: -2*x**3 + 12*x**2 - 20*x + 8.5
    >>> x, y = rk_solve(f, 0, 1, 0.5, 4, "rk4")
    >>> round(float(y[-1]), 10)      # exact: the solution is a quartic
    3.0
    """
    if h <= 0:
        raise InputError("the step size h must be positive")
    n = int(round((x_end - x0) / h))
    if n < 1:
        raise InputError("x_end must be at least one step after x0")
    xs = x0 + h * np.arange(n + 1)
    ys = [np.asarray(y0, dtype=float) if np.ndim(y0) else float(y0)]
    for i in range(n):
        ys.append(rk_step(f, xs[i], ys[-1], h, method))
    ys = np.array(ys, dtype=float)
    check_finite(ys, "RK solution")
    return xs, ys


def step_halving_error(f, x: float, y, h: float, method="rk4") -> dict:
    """Local error estimate by step halving: one step of size ``h`` vs two steps of ``h/2``.

    Returns ``{"y_worse", "y_better", "delta"}`` (``delta`` = |difference|, max norm for systems).

    Examples
    --------
    >>> f = lambda x, y: -2*x**3 + 12*x**2 - 20*x + 8.5
    >>> step_halving_error(f, 0, 0.5, 0.5, "euler")
    {'y_worse': 4.75, 'y_better': 3.6796875, 'delta': 1.0703125}
    >>> round(step_halving_error(f, 0, 0.5, 0.5, "ralston")["delta"], 8)
    0.04443359
    """
    worse = rk_step(f, x, y, h, method)
    better = rk_step(f, x + h / 2, rk_step(f, x, y, h / 2, method), h / 2, method)
    delta = float(np.max(np.abs(np.asarray(better) - np.asarray(worse))))
    return {"y_worse": worse, "y_better": better, "delta": delta}


def rk_adaptive_step(f, state, method="rk4", eps: float = 5e-5, safety: float = 0.9):
    r"""One step of the adaptive algorithm of the lecture (Chapra §25.5.2).

    ``state = (x, y, h)``. The step-halving error :math:`\Delta_{present}` is compared with
    the desired accuracy :math:`\Delta_{new} = \varepsilon\,y_{scale}`,
    :math:`y_{scale} = |y| + |h f(x, y)|`; the new step is
    :math:`h_{new} = 0.9\,h\,|\Delta_{new}/\Delta_{present}|^{0.25}` (enlarge, at least
    :math:`0.25h`) or :math:`0.9\,h\,|\Delta_{new}/\Delta_{present}|^{0.2}` (shrink), and the
    RK step is then taken with :math:`h_{new}`. Returns the new ``(x, y, h_new)``.
    """
    x, y, h = state
    est = step_halving_error(f, x, y, h, method)
    present = est["delta"]
    yscale = max(float(np.max(np.abs(est["y_worse"]))), float(np.max(np.abs(est["y_better"])))) \
        + float(np.max(np.abs(h * np.asarray(f(x, y), dtype=float))))
    desired = eps * yscale
    emax = math.inf if present == 0 else abs(desired / present)
    if emax > 1:
        h_new = max(safety * h * emax ** 0.25, 0.25 * abs(h)) if math.isfinite(emax) else 4 * h
    elif emax > 2e-4:
        h_new = safety * h * emax ** 0.2
    else:
        h_new = 4 * h
    return (x + h_new, rk_step(f, x, y, h_new, method), h_new)


def rk_adaptive(f, x0: float, y0, h0: float, x_end: float, method="rk4", eps: float = 5e-5,
                max_steps: int = 100000):
    """Adaptive integration up to ``x_end`` with :func:`rk_adaptive_step`.

    Returns arrays ``x``, ``y``, ``h`` (step used to reach each point; ``h[0] = h0``).
    The last step is shortened to end exactly at ``x_end``.
    """
    xs, ys, hs = [float(x0)], [y0], [float(h0)]
    state = (float(x0), y0, float(h0))
    for _ in range(int(max_steps)):
        if state[0] >= x_end - 1e-12:
            break
        x, y, h = state
        new = rk_adaptive_step(f, (x, y, min(h, x_end - x)), method, eps)
        if new[0] > x_end:                       # do not overshoot the end
            hl = x_end - x
            new = (x_end, rk_step(f, x, y, hl, method), new[2])
        xs.append(new[0]); ys.append(new[1]); hs.append(new[2])
        state = new
    return np.array(xs), np.array(ys, dtype=float), np.array(hs)




def projectile_drag_rhs(m: float = 0.1, c: float = 0.02, g: float = 9.81):
    r"""Right-hand side for a projectile with quadratic drag, state ``(x, y, vx, vy)``:

    .. math:: \dot v_x = -\frac{c}{m}v_x|v|,\qquad \dot v_y = -g - \frac{c}{m}v_y|v|
    """
    def f(t, s):
        x, y, vx, vy = s
        v = math.hypot(vx, vy)
        return np.array([vx, vy, -c / m * vx * v, -g - c / m * vy * v])
    return f


def integrate_until(f, t0: float, y0, h: float, event, t_max: float = 100.0, method="rk4"):
    """Integrate with constant ``h`` until ``event(t, y)`` changes sign from positive to ≤ 0.

    The last point is placed on the event by linear interpolation.
    Returns ``t`` and ``y`` arrays.

    Examples
    --------
    >>> f = projectile_drag_rhs(c=0.0)
    >>> t, s = integrate_until(f, 0, [0, 0, 10, 10], 0.01, lambda t, s: s[1] if t > 0 else 1)
    >>> round(float(s[-1][0]), 2)       # range without drag: 2 v^2 sin cos / g
    20.39
    """
    ts, ys = [float(t0)], [np.asarray(y0, dtype=float)]
    while ts[-1] < t_max:
        y_new = rk_step(f, ts[-1], ys[-1], h, method)
        t_new = ts[-1] + h
        e_old, e_new = event(ts[-1], ys[-1]), event(t_new, y_new)
        if e_old > 0 >= e_new:
            w = e_old / (e_old - e_new)
            ts.append(ts[-1] + w * h)
            ys.append(ys[-1] + w * (y_new - ys[-1]))
            break
        ts.append(t_new)
        ys.append(y_new)
    return np.array(ts), np.array(ys)
