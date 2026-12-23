r"""Ordinary differential equations: Euler's method and the falling parachutist (Lecture 1).

The model of the course introduction: a parachutist of mass :math:`m` falls
from rest with a drag force :math:`b v^2`,

.. math:: m\frac{dv}{dt} = m g - b v^2, \qquad v(0) = 0,

with the exact solution :math:`v(t) = \sqrt{gm/b}\,\tanh\!\left(\sqrt{gb/m}\,t\right)`.
"""
from __future__ import annotations

from typing import Callable

import numpy as np

from .errors import InputError, check_finite

__all__ = ["euler", "parachutist_rhs", "parachutist_exact", "terminal_velocity"]

__lectures__ = {name: [1] for name in __all__}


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
