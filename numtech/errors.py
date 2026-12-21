"""Exceptions and small input-validation helpers shared by all modules.

The numerical modules raise these exceptions instead of silently returning
``nan`` so that students get a readable message that explains *what* went
wrong (bad input, division by zero inside an algorithm, no convergence, ...).
"""
from __future__ import annotations

import math
from typing import Iterable, Sequence

import numpy as np

__all__ = [
    "NumtechError",
    "InputError",
    "NumericalError",
    "ConvergenceError",
    "as_point",
    "check_finite",
    "check_positive",
    "check_bounds",
    "check_distinct",
]


class NumtechError(Exception):
    """Base class for every error raised by :mod:`numtech`."""


class InputError(NumtechError, ValueError):
    """The arguments passed to a function are invalid (wrong shape, empty, ...)."""


class NumericalError(NumtechError, ArithmeticError):
    """A numerical failure inside an algorithm (division by ~0, overflow, nan)."""


class ConvergenceError(NumtechError, RuntimeError):
    """An iterative method did not reach the requested tolerance.

    The partially computed result (if any) is stored in ``self.result``.
    """

    def __init__(self, message: str, result=None):
        super().__init__(message)
        self.result = result


def as_point(p, dim: int | None = None, name: str = "point") -> np.ndarray:
    """Convert ``p`` to a 1-D float array and optionally check its length."""
    try:
        arr = np.asarray(p, dtype=float).reshape(-1)
    except (TypeError, ValueError) as exc:  # pragma: no cover - defensive
        raise InputError(f"{name} must be a sequence of numbers, got {p!r}") from exc
    if arr.size == 0:
        raise InputError(f"{name} must not be empty")
    if dim is not None and arr.size != dim:
        raise InputError(f"{name} must have {dim} components, got {arr.size}")
    if not np.all(np.isfinite(arr)):
        raise InputError(f"{name} must contain finite numbers, got {arr}")
    return arr


def check_finite(value, what: str = "value"):
    """Raise :class:`NumericalError` if ``value`` contains nan/inf; return it otherwise."""
    if not np.all(np.isfinite(np.asarray(value, dtype=float))):
        raise NumericalError(f"{what} is not finite ({value!r}); the method has diverged "
                             "or the function cannot be evaluated there")
    return value


def check_positive(value, name: str):
    if not (isinstance(value, (int, float, np.integer, np.floating)) and value > 0
            and math.isfinite(value)):
        raise InputError(f"{name} must be a positive finite number, got {value!r}")
    return value


def check_bounds(bounds: Sequence[Sequence[float]], dim: int | None = None):
    """Validate a list of ``(lower, upper)`` pairs, one per variable."""
    try:
        b = np.asarray(bounds, dtype=float)
    except (TypeError, ValueError) as exc:
        raise InputError(f"bounds must be a list of (lower, upper) pairs, got {bounds!r}") from exc
    if b.ndim != 2 or b.shape[1] != 2:
        raise InputError(f"bounds must be a list of (lower, upper) pairs, got {bounds!r}")
    if dim is not None and b.shape[0] != dim:
        raise InputError(f"expected {dim} (lower, upper) pairs, got {b.shape[0]}")
    if np.any(b[:, 1] <= b[:, 0]):
        raise InputError(f"every lower bound must be smaller than the upper bound: {bounds!r}")
    return b


def check_distinct(xs: Iterable[float], name: str = "x"):
    xs = np.asarray(list(xs), dtype=float)
    if len(np.unique(xs)) != len(xs):
        raise InputError(f"the {name} values of the data points must be distinct, got {xs}")
    return xs
