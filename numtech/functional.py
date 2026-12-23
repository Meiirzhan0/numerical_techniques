"""Functional-programming helpers (Lecture 2).

Python versions of the Wolfram Language functions ``Nest``, ``NestList``,
``NestWhile`` and ``NestWhileList`` used throughout the course: a *core*
function that performs **one** step of a numerical method is applied
repeatedly to its own output.

Examples
--------
>>> nest(lambda x: 1.05 * x, 1000, 2)
1102.5
>>> nest_list(lambda x: x + 1, 0, 3)
[0, 1, 2, 3]
>>> nest_while_list(lambda x: x / 2, 10.0, lambda x: x > 1)
[10.0, 5.0, 2.5, 1.25, 0.625]
"""
from __future__ import annotations

from typing import Any, Callable, List

from .errors import InputError

__all__ = ["nest", "nest_list", "nest_while", "nest_while_list"]

__lectures__ = {name: [2] for name in __all__}


def nest(f: Callable[[Any], Any], x: Any, n: int) -> Any:
    """Apply ``f`` to ``x`` ``n`` times: ``f(f(...f(x)))`` (``Nest[f, x, n]``)."""
    if int(n) < 0:
        raise InputError("n must be non-negative")
    for _ in range(int(n)):
        x = f(x)
    return x


def nest_list(f: Callable[[Any], Any], x: Any, n: int) -> List[Any]:
    """``[x, f(x), f(f(x)), ...]`` with ``n + 1`` elements (``NestList[f, x, n]``)."""
    if int(n) < 0:
        raise InputError("n must be non-negative")
    out = [x]
    for _ in range(int(n)):
        x = f(x)
        out.append(x)
    return out


def nest_while_list(f: Callable[[Any], Any], x: Any, test: Callable[..., bool], m: int = 1,
                    max_iter: int = 10_000) -> List[Any]:
    """Apply ``f`` repeatedly while ``test`` is true (``NestWhileList[f, x, test, m, max]``).

    ``test`` receives the **last m results** as separate arguments, e.g. with
    ``m = 2`` it is called as ``test(previous, current)`` – convenient for
    stopping criteria based on the change between iterations.  At most
    ``max_iter`` applications of ``f`` are made.

    Returns the whole list of results, starting with ``x``.
    """
    if int(m) < 1:
        raise InputError("m must be at least 1")
    out = [x]
    for _ in range(int(max_iter)):
        if len(out) >= m and not test(*out[-m:]):
            break
        out.append(f(out[-1]))
    return out


def nest_while(f: Callable[[Any], Any], x: Any, test: Callable[..., bool], m: int = 1,
               max_iter: int = 10_000) -> Any:
    """Last element of :func:`nest_while_list` (``NestWhile``)."""
    return nest_while_list(f, x, test, m, max_iter)[-1]
