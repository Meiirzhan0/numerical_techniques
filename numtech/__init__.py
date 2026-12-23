"""numtech – shared numerical library of the *Numerical Techniques* course.

Modules
-------
odes           ordinary differential equations: Euler's method, parachutist model (Lecture 1)
functional     nest / nest_list / nest_while_list – Mathematica-style iteration (Lecture 2)
accuracy       error definitions, series, Taylor polynomials, finite differences (Lectures 2–3)
roots          roots of equations: bisection (Lecture 4)
optimization   multidimensional unconstrained optimization (Lecture 12)
interpolation  Newton and Lagrange interpolating polynomials (Lecture 14)
symbolic       SymPy versions of the lecture formulas
plotting       consistently styled figures
widgets        reusable interactive demonstrations (ipywidgets)
tools          no-code calculators for students
exercises      answer checking, hints and solutions for exercises
style          centralized notebook / slide / plot styling
errors         exceptions and input validation

Numerical algorithms (``odes``, ``functional``, ``accuracy``, ``roots``, ``optimization``,
``interpolation``, ``symbolic``) do not
import any plotting or widget code, so they can be used in plain scripts.
"""
from . import errors, interpolation, optimization  # noqa: F401  (light, always available)
from . import accuracy, functional, odes, roots  # noqa: F401

__version__ = "1.1.0"

#: Lecture in which each module is introduced (used by the function index).
LECTURES = {
    "odes": (1, "Course introduction: mathematical modeling, Euler's method"),
    "functional": (2, "Programming styles in Python"),
    "accuracy": (2, "Error definitions; round-off and truncation errors, Taylor series"),
    "roots": (4, "Root finding: bracketing methods, bisection"),
    "optimization": (12, "Multidimensional unconstrained optimization"),
    "interpolation": (14, "Polynomial interpolation: Newton and Lagrange polynomials"),
}
