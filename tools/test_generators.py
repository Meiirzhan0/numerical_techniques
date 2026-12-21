"""Generators of parameterized test questions.

A bank entry ``{"generator": "<name>", "variants": 8, "seed": 1}`` is expanded by
``tools/build_tests.py`` into 8 variants with different numbers.  Every
generator computes the correct answer **with the shared library** (`numtech`)
and builds the distractors from typical mistakes, so the answer keys are
correct by construction (and re-checked by the build).

A generator returns a dict with ``prompt``, ``options`` (list of
``{"text", "correct", "feedback"}``) and ``explanation``.
"""
from __future__ import annotations

import numpy as np

from numtech import interpolation as I
from numtech import optimization as O

GENERATORS = {}


def generator(fn):
    GENERATORS[fn.__name__] = fn
    return fn


def fmt(v, digits=4):
    return f"{v:.{digits}f}"


def poly(*terms):
    """LaTeX for a sum of terms given as (coefficient, monomial); zero terms are dropped."""
    out = ""
    for c, m in terms:
        if c == 0:
            continue
        mag = abs(c)
        body = (f"{mag:g}" if (mag != 1 or not m) else "") + m
        sign = ("-" if c < 0 else "") if not out else (" - " if c < 0 else " + ")
        out += sign + body
    return out.strip() or "0"


def _options(correct, distractors, digits=4):
    """Numeric options with unique displayed values (the correct one first)."""
    seen, opts = set(), []
    for value, ok, fb in [correct] + distractors:
        text = fmt(value, digits)
        if text in seen or text in ("-0.0000",):
            continue
        seen.add(text)
        opts.append({"text": text, "correct": ok, "feedback": fb})
    return opts


@generator
def central_difference_gradient(rng):
    a, b = rng.integers(1, 4, 2)
    c, d = rng.integers(-3, 4, 2)
    x0, y0 = rng.integers(-2, 3, 2).astype(float)
    delta = 0.1
    f = lambda p: -a * p[0] ** 2 - b * p[1] ** 2 + c * p[0] * p[1] + d * p[0]
    g = O.gradient(f, [x0, y0], delta)
    forward = (f([x0 + delta, y0]) - f([x0, y0])) / delta
    prompt = (f"For $f(x,y) = {poly((-a, 'x^2'), (-b, 'y^2'), (c, 'xy'), (d, 'x'))}$, estimate "
              f"$\\partial f/\\partial x$ at $({x0:g}, {y0:g})$ by the **central** difference with "
              f"$\\Delta = {delta}$.")
    opts = _options((g[0], True, "Correct – central differences are exact for quadratics."), [
        (forward, False, "This is the forward difference $(f(x+\\Delta)-f(x))/\\Delta$."),
        (g[1], False, "This is $\\partial f/\\partial y$, not $\\partial f/\\partial x$."),
        (-g[0], False, "Sign error: the difference is $f(x+\\Delta)-f(x-\\Delta)$."),
        (g[0] / 2, False, "You divided by $4\\Delta$ instead of $2\\Delta$."),
    ], 3)
    expl = (f"$\\dfrac{{f({x0 + delta:g},{y0:g}) - f({x0 - delta:g},{y0:g})}}{{2({delta})}} = "
            f"\\dfrac{{{f([x0 + delta, y0]):.4f} - ({f([x0 - delta, y0]):.4f})}}{{{2 * delta:g}}} = {g[0]:.3f}$. "
            f"Analytically $\\partial f/\\partial x = {poly((-2 * a, 'x'), (c, 'y'), (d, ''))} = {g[0]:.3f}$.")
    return {"prompt": prompt, "options": opts, "explanation": expl}


@generator
def steepest_ascent_hstar(rng):
    a, b = rng.integers(1, 4, 2)
    c, d = rng.integers(1, 6, 2)
    f = lambda p: -a * p[0] ** 2 - b * p[1] ** 2 + c * p[0] + d * p[1]
    p1, grad, h = O.steepest_ascent_step(f, [0.0, 0.0], 1e-3)
    h_naive = 1 / (2 * (a + b))  # common mistake: ignore the gradient components
    prompt = (f"Steepest ascent for $f(x,y) = -{a}x^2 - {b}y^2 + {c}x + {d}y$ starts at $(0, 0)$. "
              f"What is the optimal step $h^*$ along the gradient?")
    opts = _options((h, True, "Correct."), [
        (h_naive, False, "This ignores the gradient components in $g(h)$."),
        (2 * h, False, "You set $g'(h) = 0$ with a missing factor 2."),
        (1.0, False, "$h$ is not fixed: it maximizes $g(h)$."),
        (h * (a + b), False, "Check the derivative of $g(h)$."),
    ], 4)
    expl = (f"$\\nabla f(0,0) = ({c}, {d})$, so $g(h) = f({c}h, {d}h) = "
            f"-({a * c * c + b * d * d})h^2 + ({c * c + d * d})h$. "
            f"$g'(h) = 0 \\Rightarrow h^* = {c * c + d * d}/{2 * (a * c * c + b * d * d)} = {h:.4f}$; "
            f"the new point is $({p1[0]:.4f}, {p1[1]:.4f})$.")
    return {"prompt": prompt, "options": opts, "explanation": expl}


@generator
def linear_interpolation_value(rng):
    x0, x1 = sorted(rng.choice(np.arange(1, 11), 2, replace=False).astype(float))
    f0, f1 = np.round(rng.uniform(0, 20, 2), 1)
    x = float(np.round(rng.uniform(x0 + 0.2, x1 - 0.2), 1))
    v = I.linear_interp((x0, f0), (x1, f1), x)
    prompt = (f"Using linear interpolation between $(x_0, f_0) = ({x0:g}, {f0:g})$ and "
              f"$(x_1, f_1) = ({x1:g}, {f1:g})$, estimate $f({x:g})$.")
    opts = _options((v, True, "Correct."), [
        (f0 + (f1 - f0) / (x1 - x0) * (x - x1), False, "The bracket must be $(x - x_0)$ when the base value is $f_0$."),
        ((f0 + f1) / 2, False, "This is just the average of the two values."),
        (f0 + (f1 - f0) * (x - x0), False, "You forgot to divide by $x_1 - x_0$."),
        (f1 - (f1 - f0) / (x1 - x0) * (x - x0), False, "Sign / base-point mix-up."),
    ], 3)
    expl = (f"$f_1({x:g}) = {f0:g} + \\dfrac{{{f1:g} - {f0:g}}}{{{x1:g} - {x0:g}}}({x:g} - {x0:g}) = {v:.3f}$.")
    return {"prompt": prompt, "options": opts, "explanation": expl}


@generator
def second_divided_difference(rng):
    xs = np.sort(rng.choice(np.arange(0, 9), 3, replace=False)).astype(float)
    ys = np.round(rng.uniform(-5, 10, 3), 1)
    T = I.divided_difference_table(xs, ys)
    b2 = T[0, 2]
    wrong_den = (T[1, 1] - T[0, 1]) / (xs[1] - xs[0])
    prompt = ("Compute the second finite divided difference $f[x_2, x_1, x_0]$ for the points "
              + ", ".join(f"$({x:g}, {y:g})$" for x, y in zip(xs, ys)) + ".")
    opts = _options((b2, True, "Correct."), [
        (T[1, 1] - T[0, 1], False, "You forgot to divide by $x_2 - x_0$."),
        (wrong_den, False, "The denominator is $x_2 - x_0$, not $x_1 - x_0$."),
        (T[0, 1], False, "This is the first divided difference $f[x_1, x_0]$."),
        (-b2, False, "Sign error in the numerator."),
    ], 4)
    expl = (f"$f[x_1,x_0] = {T[0, 1]:.4f}$, $f[x_2,x_1] = {T[1, 1]:.4f}$, so "
            f"$f[x_2,x_1,x_0] = ({T[1, 1]:.4f} - ({T[0, 1]:.4f}))/({xs[2]:g} - {xs[0]:g}) = {b2:.4f}$.")
    return {"prompt": prompt, "options": opts, "explanation": expl}


@generator
def lagrange_quadratic_value(rng):
    xs = rng.permutation(np.sort(rng.choice(np.arange(0, 7), 3, replace=False)).astype(float))
    ys = rng.integers(-4, 9, 3).astype(float)
    x = float(np.round(rng.uniform(xs.min() + 0.3, xs.max() - 0.3), 1))
    v = I.lagrange_interp(xs, ys, x)
    lin = I.lagrange_interp(xs, ys, x, order=1)
    Ls = [I.lagrange_basis(xs, i, x) for i in range(3)]
    prompt = ("Evaluate the second-order Lagrange interpolating polynomial through "
              + ", ".join(f"$({a:g}, {b:g})$" for a, b in zip(xs, ys)) + f" at $x = {x:g}$.")
    opts = _options((v, True, "Correct."), [
        (lin, False, "This uses only the first two points (first-order polynomial)."),
        (sum(Ls), False, "This is $\\sum L_i(x)$ (always 1) – you forgot the $f(x_i)$ factors."),
        (sum(L * y for L, y in zip(Ls[::-1], ys)), False, "Each $L_i$ must multiply its own $f(x_i)$."),
        (float(np.mean(ys)), False, "This is just the mean of the data."),
    ], 4)
    expl = ("$L_0 = {:.4f}$, $L_1 = {:.4f}$, $L_2 = {:.4f}$; ".format(*Ls)
            + f"$f_2({x:g}) = \\sum L_i f(x_i) = {v:.4f}$ (Newton's form gives the same value).")
    return {"prompt": prompt, "options": opts, "explanation": expl}


@generator
def newton_error_estimate(rng):
    xs = rng.permutation(np.sort(rng.choice(np.arange(1, 10), 4, replace=False)).astype(float))
    ys = np.round(np.log(xs), 4)
    x = float(np.round(rng.uniform(xs[:3].min() + 0.2, xs[:3].max() - 0.2), 1))
    R = I.newton_error_estimate(xs, ys, x, 2)
    b3 = I.newton_coefficients(xs, ys)[3]
    prompt = ("A second-order Newton polynomial is built from the first three points of "
              + ", ".join(f"$({a:g}, {b:g})$" for a, b in zip(xs, ys))
              + f". Use the fourth point to estimate the error $R_2$ at $x = {x:g}$.")
    opts = _options((R, True, "Correct."), [
        (b3, False, "You forgot the product $(x-x_0)(x-x_1)(x-x_2)$."),
        (b3 * (x - xs[0]) * (x - xs[1]), False, "The product has $n+1 = 3$ factors."),
        (b3 * (x - xs[0]) * (x - xs[1]) * (x - xs[2]) * (x - xs[3]), False,
         "The factor $(x - x_3)$ must not be included."),
        (-R, False, "Sign error."),
    ], 5)
    expl = (f"$R_2 \\approx f[x_3,x_2,x_1,x_0](x-x_0)(x-x_1)(x-x_2) = {b3:.6f}\\cdot"
            f"({x:g}-{xs[0]:g})({x:g}-{xs[1]:g})({x:g}-{xs[2]:g}) = {R:.5f}$.")
    return {"prompt": prompt, "options": opts, "explanation": expl}
