"""numtech – shared numerical library of the *Numerical Techniques* course.

Modules
-------
odes           ordinary differential equations: Euler's method (Lecture 1), Runge–Kutta methods (Lectures 22–23)
functional     nest / nest_list / nest_while_list – Mathematica-style iteration (Lecture 2)
accuracy       error definitions, series, Taylor polynomials, finite differences (Lectures 2–3)
roots          roots of equations: bracketing and open methods, nonlinear systems (Lectures 4–7, 9)
linalg         linear algebraic systems: iteration, Gauss elimination, LU, condition (Lectures 8–10)
optimization   one- and multidimensional optimization (Lectures 11–13)
regression     statistics and least-squares regression (Lectures 14–15)
interpolation  Newton and Lagrange interpolating polynomials (Lecture 16)
splines        spline interpolation (Lecture 17)
fourier        Fourier approximation, DFT and FFT (Lectures 18–19)
integration    numerical integration and differentiation (Lectures 20–21)
symbolic       SymPy versions of the lecture formulas
plotting       consistently styled figures
widgets        reusable interactive demonstrations (ipywidgets)
tools          no-code calculators for students
exercises      answer checking, hints and solutions for exercises
style          centralized notebook / slide / plot styling
errors         exceptions and input validation

Numerical algorithms (``odes``, ``functional``, ``accuracy``, ``roots``, ``linalg``, ``optimization``,
``regression``, ``interpolation``, ``splines``, ``fourier``, ``integration``, ``symbolic``) do not
import any plotting or widget code, so they can be used in plain scripts.
"""
from . import errors, interpolation, optimization  # noqa: F401  (light, always available)
from . import accuracy, functional, odes, roots  # noqa: F401
from . import fourier, integration, linalg, regression, splines  # noqa: F401

__version__ = "1.2.0"

#: Lecture in which each module is introduced (used by the function index).
LECTURES = {
    "odes": (1, "Course introduction: mathematical modeling, Euler's method"),
    "functional": (2, "Programming styles in Python"),
    "accuracy": (2, "Error definitions; round-off and truncation errors, Taylor series"),
    "roots": (4, "Root finding: bracketing methods, bisection"),
    "linalg": (8, "Linear algebraic systems"),
    "optimization": (11, "Optimization"),
    "regression": (14, "Curve fitting: statistics and least-squares regression"),
    "interpolation": (16, "Polynomial interpolation: Newton and Lagrange polynomials"),
    "splines": (17, "Spline interpolation"),
    "fourier": (18, "Fourier approximation and transform"),
    "integration": (20, "Numerical integration and differentiation"),
}
