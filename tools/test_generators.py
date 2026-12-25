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

import math

from numtech import accuracy as A
from numtech import interpolation as I
from numtech import linalg as LA
from numtech import odes as D
from numtech import optimization as O
from numtech import roots as R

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
        text = fmt(value + 0.0, digits)
        if text.startswith("-") and float(text) == 0:
            text = text[1:]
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


# ---------------------------------------------------------------------------
# Lectures 1–4
# ---------------------------------------------------------------------------

@generator
def euler_parachutist_step(rng):
    m = float(rng.choice([60, 70, 80, 90, 100]))
    b = float(rng.choice([10, 15, 20, 25]))
    g = 9.81
    h = float(rng.choice([0.5, 1.0]))
    v0 = float(rng.choice([2.0, 3.0, 4.0, 5.0]))
    t, v = D.euler(D.parachutist_rhs(m, b, g), 0.0, v0, h, h)
    v1 = float(v[-1])
    prompt = (f"A parachutist ($m = {m:g}$ kg, drag $bv^2$ with $b = {b:g}$ kg/m, $g = 9.81$ m/s²) has "
              f"$v(t_i) = {v0:g}$ m/s. Using Euler's method with $\\Delta t = {h:g}$ s, what is $v(t_{{i+1}})$ (m/s)?")
    opts = _options((v1, True, "Correct."), [
        (v0 + h * (g - b * v0 / m), False, "The drag is proportional to $v^2$, not $v$."),
        (v0 + (g - b / m * v0 ** 2), False, "You forgot to multiply the slope by $\\Delta t$."),
        (v0 + h * (g + b / m * v0 ** 2), False, "Drag acts against the motion: its sign is negative."),
        (v0 + h * g, False,
         "This ignores the drag force."),
    ], 3)
    expl = (f"$v_{{i+1}} = v_i + \\left(g - \\tfrac{{b}}{{m}}v_i^2\\right)\\Delta t = {v0:g} + "
            f"\\left(9.81 - \\tfrac{{{b:g}}}{{{m:g}}}\\cdot{v0:g}^2\\right)\\cdot{h:g} = {v1:.3f}$ m/s.")
    return {"prompt": prompt, "options": opts, "explanation": expl}


@generator
def approx_error_value(rng):
    prev = float(np.round(rng.uniform(1, 5), 3))
    cur = float(np.round(prev * (1 + rng.choice([-1, 1]) * rng.uniform(0.01, 0.2)), 3))
    ea = A.approx_relative_error(prev, cur) * 100
    prompt = (f"Two successive iterations give the approximations {prev:g} (previous) and {cur:g} (current). "
              f"What is the approximate percent relative error $\\varepsilon_a$ (%)?")
    opts = _options((ea, True, "Correct."), [
        ((cur - prev) / prev * 100, False, "Normalize by the **current** approximation."),
        (-ea, False, "Sign: $\\varepsilon_a$ = (current − previous)/current."),
        (cur - prev, False, "This is the absolute change, not the relative error in %."),
        (ea / 100, False, "This is the fraction; multiply by 100 % for the percentage."),
    ], 3)
    expl = (f"$\\varepsilon_a = \\dfrac{{{cur:g} - {prev:g}}}{{{cur:g}}}\\,100\\,\\% = {ea:.3f}\\,\\%$ (Eq. 3.5).")
    return {"prompt": prompt, "options": opts, "explanation": expl}


@generator
def finite_difference_value(rng):
    a, b, c = (int(v) for v in rng.integers(-3, 4, 3))
    a = a or 1
    x0 = float(rng.choice([0.5, 1.0, 1.5, 2.0]))
    h = float(rng.choice([0.1, 0.25, 0.5]))
    f = lambda x: a * x ** 3 + b * x ** 2 + c * x
    kind = rng.choice(["forward", "backward", "centered"])
    vals = {"forward": A.forward_difference(f, x0, h), "backward": A.backward_difference(f, x0, h),
            "centered": A.central_difference(f, x0, h)}
    true = 3 * a * x0 ** 2 + 2 * b * x0 + c
    others = [(vals[k], False, f"This is the {k} difference.") for k in vals if k != kind]
    opts = _options((vals[kind], True, "Correct."), others + [
        (true, False, "This is the exact derivative $f'(x)$."),
        ((f(x0 + h) - f(x0 - h)) / h, False, "The centered difference divides by $2h$."),
    ], 4)
    formula = {"forward": "\\dfrac{f(x+h)-f(x)}{h}", "backward": "\\dfrac{f(x)-f(x-h)}{h}",
               "centered": "\\dfrac{f(x+h)-f(x-h)}{2h}"}[kind]
    prompt = (f"Estimate $f'({x0:g})$ for $f(x) = {poly((a, 'x^3'), (b, 'x^2'), (c, 'x'))}$ with the "
              f"**{kind}** difference and $h = {h:g}$.")
    expl = (f"${formula} = {vals[kind]:.4f}$; the exact value is $f'({x0:g}) = {true:.4f}$ "
            f"(forward/backward errors are $O(h)$, the centered error is $O(h^2)$).")
    return {"prompt": prompt, "options": opts, "explanation": expl}


@generator
def bisection_next_bracket(rng):
    r = 2.5
    while min(abs(r - m) for m in (1.75, 2.5, 3.25)) < 0.05:
        r = float(np.round(rng.uniform(1.2, 3.8), 2))
    xl, xu = 1.0, 4.0
    f = lambda x: x ** 2 - r ** 2
    states = [(xl, xl, xu)]
    for _ in range(2):
        states.append(R.bisection_step(f, states[-1][0], states[-1][2]))
    l2, x2, u2 = states[2]
    prompt = (f"Bisection is applied to $f(x) = x^2 - {r * r:.4f}$ with $x_l = 1$, $x_u = 4$. "
              f"What is the root estimate $x_r$ after the **second** iteration?")
    alt = (states[1][0] + states[1][2]) / 2
    opts = _options((x2, True, "Correct."), [
        (2.5, False, "This is the first estimate."),
        (1.75 if abs(x2 - 1.75) > 1e-9 else 3.25, False, "You kept the wrong subinterval."),
        (r, False, "This is the true root, not the second bisection estimate."),
        ((states[1][1] + 4.0) / 2 if abs(alt - (states[1][1] + 4.0) / 2) > 1e-9 else 2.0, False,
         "Check the sign of $f(x_l)f(x_r)$ to choose the subinterval."),
    ], 4)
    expl = (f"$x_r^{{(1)}} = 2.5$, $f(1)f(2.5) {'<' if f(1) * f(2.5) < 0 else '>'} 0$ → bracket "
            f"$[{states[1][0]:g}, {states[1][2]:g}]$; $x_r^{{(2)}} = {x2:g}$.")
    return {"prompt": prompt, "options": opts, "explanation": expl}


@generator
def bisection_iterations(rng):
    dx = float(rng.choice([1, 2, 4, 5, 10]))
    ead = float(rng.choice([1e-2, 1e-3, 1e-4, 5e-4]))
    n = R.bisection_iterations_needed(0.0, dx, ead)
    prompt = (f"The initial bracket has width $\\Delta x^0 = {dx:g}$. How many bisection iterations "
              f"guarantee an absolute error $E_a \\le {ead:g}$?")
    opts = [{"text": str(k), "correct": k == n,
             "feedback": "Correct." if k == n else
             ("Round $\\log_2(\\Delta x^0/E_{a,d})$ **up**." if k == n - 1 else "Use $n = \\log_2(\\Delta x^0/E_{a,d})$.")}
            for k in sorted({n, n - 1, n + 1, n + 3})]
    expl = (f"$n = \\log_2\\left(\\dfrac{{{dx:g}}}{{{ead:g}}}\\right) = {math.log2(dx / ead):.2f}$ → "
            f"$n = {n}$ (Eq. 5.5).")
    return {"prompt": prompt, "options": opts, "explanation": expl}


@generator
def stopping_criterion_value(rng):
    n = int(rng.integers(2, 7))
    es = A.stopping_criterion(n) * 100
    cands = [(es, True, "Correct."),
             (0.5 * 10 ** (1 - n), False, "The exponent is $2 - n$."),
             (10 ** (2 - n), False, "Don't forget the factor 0.5."),
             (0.5 * 10 ** (2 - n) / 100, False, "This is the fraction; the question asks for percent.")]
    opts = [{"text": f"{v:g} %", "correct": ok, "feedback": fb} for v, ok, fb in cands]
    prompt = f"Which stopping criterion $\\varepsilon_s$ (in %) guarantees a result correct to at least {n} significant figures?"
    expl = f"$\\varepsilon_s = (0.5\\times10^{{2-{n}}})\\,\\% = {es:g}\\,\\%$ (Eq. 3.7)."
    return {"prompt": prompt, "options": opts, "explanation": expl}


# ---------------------------------------------------------------------------
# Lectures 5–7
# ---------------------------------------------------------------------------

@generator
def false_position_estimate(rng):
    a, b, c = int(rng.integers(1, 4)), int(rng.integers(-4, 2)), int(rng.integers(-9, -2))
    f = lambda x: a * x ** 2 + b * x + c
    xl = 0.0
    xu = float(next(k for k in range(1, 10) if f(k) > 0))
    fl, fu = f(xl), f(xu)
    xr = R.false_position_step(f, xl, xu, fl, fu)[1]
    opts = _options((xr, True, "Correct."), [
        ((xl + xu) / 2, False, "This is the bisection estimate."),
        (xu - fu / (fl - fu), False, "You dropped the factor $(x_l - x_u)$."),
        (xu + fu * (xl - xu) / (fl - fu), False, "Sign error in Eq. (5.7)."),
        (xl - fl * (xu - xl) / (fl - fu), False, "Sign error when starting from $x_l$."),
], 4)
    prompt = (f"For $f(x) = {poly((a, 'x^2'), (b, 'x'), (c, ''))}$ with $x_l = {xl:g}$, $x_u = {xu:g}$, "
              f"what is the first **false-position** estimate $x_r$?")
    expl = (f"$f(x_l) = {fl:g}$, $f(x_u) = {fu:g}$; $x_r = x_u - \\dfrac{{f(x_u)(x_l - x_u)}}{{f(x_l) - f(x_u)}} = {xr:.4f}$.")
    return {"prompt": prompt, "options": opts, "explanation": expl}


@generator
def newton_step_value(rng):
    c = int(rng.integers(2, 30))
    x0 = float(rng.integers(1, 6))
    if abs(x0 * x0 - c) < 2:
        c += 3
    f, df = (lambda x: x ** 2 - c), (lambda x: 2 * x)
    x1 = R.newton_step(f, df, x0)
    opts = _options((x1, True, "Correct."), [
        (x0 + f(x0) / df(x0), False, "The correction is **subtracted**: $x_{i+1} = x_i - f/f'$."),
        (x0 - df(x0) / f(x0) if f(x0) != 0 else x0 + 1, False, "The formula is $f/f'$, not $f'/f$."),
        (x0 - f(x0), False, "You forgot to divide by $f'(x_i)$."),
        (math.sqrt(c), False, "This is the root itself, not one Newton step."),
    ], 4)
    prompt = f"One Newton–Raphson step for $f(x) = x^2 - {c}$ from $x_0 = {x0:g}$ gives $x_1 =$"
    expl = f"$x_1 = {x0:g} - \\dfrac{{{x0:g}^2 - {c}}}{{2\\cdot{x0:g}}} = {x1:.4f}$."
    return {"prompt": prompt, "options": opts, "explanation": expl}


@generator
def secant_step_value(rng):
    a = int(rng.integers(1, 4))
    c = int(rng.integers(3, 12))
    f = lambda x: a * x ** 3 - c
    xm1, x0 = float(rng.integers(0, 2)), float(rng.integers(2, 4))
    x1 = R.secant_step(f, xm1, x0)
    opts = _options((x1, True, "Correct."), [
        (x0 - f(x0) * (x0 - xm1) / (f(xm1) - f(x0)), False, "The two differences must be taken in the same order."),
        ((xm1 + x0) / 2, False, "This is a bisection step."),
        (x0 - f(x0) / (3 * a * x0 ** 2), False, "This is the Newton–Raphson step (exact derivative)."),
    ], 4)
    prompt = (f"Secant method for $f(x) = {a if a > 1 else ''}x^3 - {c}$ with $x_{{-1}} = {xm1:g}$, "
              f"$x_0 = {x0:g}$. What is $x_1$?")
    expl = (f"$x_1 = x_0 - \\dfrac{{f(x_0)(x_{{-1}} - x_0)}}{{f(x_{{-1}}) - f(x_0)}} = {x0:g} - "
            f"\\dfrac{{{f(x0):g}\\,({xm1:g} - {x0:g})}}{{{f(xm1):g} - {f(x0):g}}} = {x1:.4f}$.")
    return {"prompt": prompt, "options": opts, "explanation": expl}


# ---------------------------------------------------------------------------
# Lectures 8–10
# ---------------------------------------------------------------------------

def _mat_tex(M):
    return "\\begin{bmatrix}" + "\\\\ ".join(" & ".join(f"{v:g}" for v in row) for row in M) + "\\end{bmatrix}"


@generator
def gauss_seidel_first_step(rng):
    A = rng.integers(-3, 4, (3, 3)).astype(float)
    np.fill_diagonal(A, rng.integers(5, 10, 3))
    b = rng.integers(-15, 16, 3).astype(float)
    s = LA.gauss_seidel_step(A, b, [0, 0, 0])
    j = LA.jacobi_step(A, b, [0, 0, 0])
    opts = _options((s[2], True, "Correct."), [
        (j[2], False, "This is the Jacobi value (old values used)."),
        (b[2], False, "Divide by the diagonal element and include the other terms."),
        (-s[2], False, "Sign error."),
    ], 4)
    prompt = (f"For $[A] = {_mat_tex(A)}$, $\\{{B\\}} = ({b[0]:g}, {b[1]:g}, {b[2]:g})^T$ and the start "
              f"$(0, 0, 0)$, what is $x_3$ after **one Gauss–Seidel** iteration?")
    expl = (f"$x_1 = {s[0]:.4f}$, $x_2 = {s[1]:.4f}$ (with the new $x_1$), "
            f"$x_3 = ({b[2]:g} - ({A[2, 0]:g})x_1 - ({A[2, 1]:g})x_2)/{A[2, 2]:g} = {s[2]:.4f}$.")
    return {"prompt": prompt, "options": opts, "explanation": expl}


@generator
def lu_factor_value(rng):
    A = rng.integers(-5, 6, (3, 3)).astype(float)
    np.fill_diagonal(A, rng.integers(4, 9, 3))
    L, U = LA.lu_decompose(A)
    opts = _options((L[1, 0], True, "Correct."), [
        (-L[1, 0], False, "$l_{21} = a_{21}/a_{11}$ – no minus sign."),
        (A[0, 0] / A[1, 0] if A[1, 0] else 1.0, False, "Inverted ratio."),
        (U[1, 1], False, "This is $u_{22}$."),
    ], 4)
    prompt = f"In the LU decomposition (no pivoting) of $[A] = {_mat_tex(A)}$, what is $l_{{21}}$?"
    expl = f"$l_{{21}} = f_{{21}} = a_{{21}}/a_{{11}} = {A[1, 0]:g}/{A[0, 0]:g} = {L[1, 0]:.4f}$."
    return {"prompt": prompt, "options": opts, "explanation": expl}


@generator
def row_sum_norm_value(rng):
    A = rng.integers(-9, 10, (3, 3)).astype(float)
    n = LA.row_sum_norm(A)
    col = float(np.max(np.sum(np.abs(A), axis=0)))
    opts = _options((n, True, "Correct."), [
        (float(np.max(np.sum(A, axis=1))), False, "Take absolute values before summing."),
        (col, False, "This is the column-sum norm."),
        (float(np.max(np.abs(A))), False, "This is the largest element, not the largest row sum."),
        (float(np.sum(np.abs(A))), False, "Sum each row separately and take the largest row sum."),
        (float(np.min(np.sum(np.abs(A), axis=1))), False, "The norm is the **largest** row sum."),
    ], 1)
    prompt = f"What is the row-sum norm $\\|A\\|_\\infty$ of $[A] = {_mat_tex(A)}$?"
    expl = "Row sums of absolute values: " + ", ".join(f"{v:g}" for v in np.sum(np.abs(A), axis=1)) + f"; the largest is {n:g}."
    return {"prompt": prompt, "options": opts, "explanation": expl}
