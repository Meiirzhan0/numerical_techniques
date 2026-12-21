"""numtech – shared numerical library of the *Numerical Techniques* course.

Modules
-------
optimization   multidimensional unconstrained optimization (Lecture 1)
interpolation  Newton and Lagrange interpolating polynomials (Lecture 2)
symbolic       SymPy versions of the lecture formulas
plotting       consistently styled figures
widgets        reusable interactive demonstrations (ipywidgets)
tools          no-code calculators for students
exercises      answer checking, hints and solutions for exercises
style          centralized notebook / slide / plot styling
errors         exceptions and input validation

Numerical algorithms (``optimization``, ``interpolation``, ``symbolic``) do not
import any plotting or widget code, so they can be used in plain scripts.
"""
from . import errors, interpolation, optimization  # noqa: F401  (light, always available)

__version__ = "1.0.0"

#: Lecture in which each module is introduced (used by the function index).
LECTURES = {
    "optimization": (1, "Multidimensional unconstrained optimization"),
    "interpolation": (2, "Polynomial interpolation: Newton and Lagrange polynomials"),
}
