"""Curve fitting (Lectures 14–19 and 21): regression, interpolation, splines and Fourier approximation.

One namespace for the whole topic, used in the lectures as ``curvefit.<function>``.  The functions
live in the modules :mod:`numtech.regression`, :mod:`numtech.interpolation`,
:mod:`numtech.splines` and :mod:`numtech.fourier`.
"""
from . import fourier, interpolation, regression, splines
from .fourier import *          # noqa: F401,F403
from .interpolation import *    # noqa: F401,F403
from .regression import *       # noqa: F401,F403
from .splines import *          # noqa: F401,F403

__all__ = [*regression.__all__, *interpolation.__all__, *splines.__all__, *fourier.__all__]
__lectures__ = {}
for _m in (regression, interpolation, splines, fourier):
    __lectures__.update(getattr(_m, "__lectures__", {}))
del _m
