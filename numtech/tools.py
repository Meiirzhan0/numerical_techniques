"""No-code computational tools: calculators built on the shared library.

Students can solve problems by filling in forms – no programming needed::

    from numtech.tools import interpolation_calculator, optimization_calculator
    interpolation_calculator()
    optimization_calculator()
"""
from __future__ import annotations

import warnings

import re
import numpy as np
import sympy as sp
import matplotlib.pyplot as plt
import ipywidgets as W
from IPython.display import HTML, Math, display
from sympy.parsing.sympy_parser import (convert_xor, implicit_multiplication_application,
                                        parse_expr, standard_transformations)

from . import interpolation as itp
from . import optimization as opt
from . import plotting as P
from .errors import NumtechError

__all__ = ["capitalize_label", "show_source", "parse_numbers", "parse_function_xy", "interpolation_calculator",
           "optimization_calculator", "html_table"]

_TRANSFORMS = standard_transformations + (convert_xor, implicit_multiplication_application)
_STYLE = {"description_width": "120px"}


def parse_numbers(text: str) -> np.ndarray:
    """Parse ``"1, 4, 6, 5"`` (commas, spaces or semicolons) into a float array."""
    parts = [t for t in text.replace(";", " ").replace(",", " ").split() if t]
    if not parts:
        raise ValueError("no numbers given")
    return np.array([float(sp.N(parse_expr(t, transformations=_TRANSFORMS))) for t in parts])


def parse_function_xy(text: str):
    """Parse an expression in ``x`` and ``y`` (``^`` allowed) into ``(expr, f(p))``."""
    x, y = sp.symbols("x y")
    expr = parse_expr(text, local_dict={"x": x, "y": y, "e": sp.E, "pi": sp.pi},
                      transformations=_TRANSFORMS)
    extra = expr.free_symbols - {x, y}
    if extra:
        raise ValueError(f"unknown symbols {sorted(map(str, extra))}; use only x and y")
    fn = sp.lambdify((x, y), expr, "numpy")
    return expr, (lambda p: fn(p[0], p[1]))


def capitalize_label(text: str) -> str:
    """Capitalize a table label that starts with an ordinary word ("order 2" -> "Order 2").

    Labels that start with a symbol or a variable name ("x<sub>i</sub>", "f(x)", "n", "x_new")
    are left unchanged.
    """
    m = re.match(r"([a-z]{3,})(?=$|[\s,:;.\-–])", text)
    return text[0].upper() + text[1:] if m else text


def html_table(header, rows, fmt="{:.8g}") -> str:
    """Small HTML table in the course style (headers and text cells start with a capital letter)."""
    def cell(v):
        if isinstance(v, (float, np.floating)):
            return "" if np.isnan(v) else fmt.format(v)
        return capitalize_label(v) if isinstance(v, str) else str(v)
    head = "".join(f"<th>{capitalize_label(str(h))}</th>" for h in header)
    body = "".join("<tr>" + "".join(f"<td>{cell(v)}</td>" for v in r) + "</tr>" for r in rows)
    return f"<table class='nt-table'><tr>{head}</tr>{body}</table>"


def interpolation_calculator(xs="1, 4, 6, 5", ys="0, 1.386294, 1.791759, 1.609438", x=2.0):
    """Form-based Newton / Lagrange interpolation calculator."""
    tx = W.Text(value=xs, description="x values", style=_STYLE, layout=W.Layout(width="520px"))
    ty = W.Text(value=ys, description="f(x) values", style=_STYLE, layout=W.Layout(width="520px"))
    tq = W.FloatText(value=x, description="evaluate at x", style=_STYLE)
    order = W.IntText(value=-1, description="order (−1 = max)", style=_STYLE)
    method = W.ToggleButtons(options=["Newton", "Lagrange"], value="Newton")
    btn = W.Button(description="Compute", button_style="primary", icon="calculator")
    out = W.Output()

    def run(_=None):
        out.clear_output()
        with out:
            try:
                X, Y = parse_numbers(tx.value), parse_numbers(ty.value)
                n = len(X) - 1 if order.value < 0 else order.value
                if n > len(X) - 1:
                    raise ValueError(f"order {n} needs {n + 1} points, only {len(X)} given")
                xq = tq.value
                if method.value == "Newton":
                    T = itp.divided_difference_table(X[:n + 1], Y[:n + 1])
                    display(HTML("<b>Finite divided differences</b> (first row = Newton "
                                 "coefficients b<sub>k</sub>)"))
                    display(HTML(html_table(["i", "x<sub>i</sub>"] +
                                            [f"order {k}" for k in range(n + 1)],
                                            [[i, X[i], *T[i]] for i in range(n + 1)])))
                    value = itp.newton_eval(X[:n + 1], T[0], xq)
                else:
                    terms = [itp.lagrange_basis(X[:n + 1], i, xq) for i in range(n + 1)]
                    display(HTML(html_table(["i", "x<sub>i</sub>", "f(x<sub>i</sub>)",
                                             "L<sub>i</sub>(x)", "L<sub>i</sub>(x) f(x<sub>i</sub>)"],
                                            [[i, X[i], Y[i], terms[i], terms[i] * Y[i]]
                                             for i in range(n + 1)])))
                    value = itp.lagrange_interp(X, Y, xq, order=n)
                a = itp.newton_to_monomial(X[:n + 1], itp.newton_coefficients(X[:n + 1], Y[:n + 1]))
                t = sp.Symbol("x")
                poly = sum(sp.Float(c, 10) * t**k for k, c in enumerate(a))
                display(Math(f"f_{{{n}}}(x) = {sp.latex(poly)}"))
                display(Math(f"f_{{{n}}}({xq:g}) = {value:.10g}"))
                if len(X) > n + 1:
                    R = itp.newton_error_estimate(X, Y, xq, n)
                    display(Math(f"R_{{{n}}} \\approx {R:.4g}\\quad"
                                 f"\\text{{(uses the extra point }}x_{{{n + 1}}}={X[n + 1]:g})"))
                P.plot_interpolants(np.c_[X, Y], {f"$f_{n}(x)$": lambda s: itp.lagrange_interp(
                    X, Y, s, order=n)}, x_eval=xq)
                plt.show()
            except (ValueError, NumtechError, SyntaxError, TypeError) as exc:
                print("⚠", exc)

    btn.on_click(run)
    ui = W.VBox([tx, ty, W.HBox([tq, order]), method, btn, out])
    ui.run, ui.method, ui.order, ui.out = run, method, order, out
    display(ui)
    run()
    return ui


def optimization_calculator(expr="-x^4 + 2x^2 - y^4 + 2(y + 1/2)^2 + x + y - 1"):
    """Form-based 2-D optimizer (steepest ascent, univariate, random search, GA)."""
    tf = W.Text(value=expr, description="f(x, y) =", style=_STYLE, layout=W.Layout(width="560px"))
    goal = W.ToggleButtons(options=["maximize", "minimize"], value="maximize")
    method = W.Dropdown(options=["steepest ascent", "univariate search", "random search",
                                 "genetic algorithm"], value="steepest ascent",
                        description="method", style=_STYLE)
    x0 = W.FloatText(value=0.7, description="x₀", style=_STYLE)
    y0 = W.FloatText(value=0.8, description="y₀", style=_STYLE)
    box = W.Text(value="-2, 2, -2, 2", description="box xl,xu,yl,yu", style=_STYLE)
    iters = W.IntText(value=10, description="iterations", style=_STYLE)
    delta = W.FloatText(value=1e-3, description="Δ (fin. diff.)", style=_STYLE)
    seed = W.IntText(value=0, description="seed", style=_STYLE)
    btn = W.Button(description="Run", button_style="primary", icon="play")
    out = W.Output()

    def run(_=None):
        out.clear_output()
        with out:
            try:
                e, fun = parse_function_xy(tf.value)
                sign = 1.0 if goal.value == "maximize" else -1.0
                F = lambda p: sign * fun(p)
                xl, xu, yl, yu = parse_numbers(box.value)
                bounds = [(xl, xu), (yl, yu)]
                p0 = [x0.value, y0.value]
                xs, ys = sp.symbols("x y")
                display(Math(f"\\nabla f = \\left({sp.latex(sp.diff(e, xs))},\\;"
                             f"{sp.latex(sp.diff(e, ys))}\\right)"))
                m = method.value
                if m == "steepest ascent":
                    with warnings.catch_warnings():      # convergence is reported in r.message
                        warnings.simplefilter("ignore")
                        r = opt.steepest_ascent(F, p0, delta.value, iters.value, tol=1e-8)
                elif m == "univariate search":
                    r = opt.univariate_search(F, p0, delta.value, iters.value)
                elif m == "random search":
                    r = opt.random_search(F, bounds, p0, iters.value, seed=seed.value)
                else:
                    r = opt.genetic_algorithm(F, bounds, 20, iters.value, seed=seed.value)
                rows = [[k, *pt, sign * F(pt)] for k, pt in enumerate(r.path[-12:],
                                                                         len(r.path) - min(12, len(r.path)))]
                display(HTML(html_table(["step", "x", "y", "f(x, y)"], rows)))
                print(f"Result: x = {r.x[0]:.8g}, y = {r.x[1]:.8g}, f = {sign * r.fx:.10g}   "
                      f"({r.message})")
                fig = plt.figure(figsize=(11, 4.5))
                ax1 = fig.add_subplot(1, 2, 1, projection="3d")
                ax2 = fig.add_subplot(1, 2, 2)
                P.plot_surface_path(fun, r.path, bounds[0], bounds[1], ax=ax1, show_value=False)
                P.plot_contour_path(fun, r.path, bounds[0], bounds[1], ax=ax2,
                                    arrows=m != "random search")
                plt.show()
            except Exception as exc:  # show any parsing/numerical problem to the student
                print("⚠", type(exc).__name__, exc)

    btn.on_click(run)
    ui = W.VBox([tf, goal, method, W.HBox([x0, y0]), box, W.HBox([iters, delta, seed]), btn, out])
    ui.run, ui.method, ui.goal, ui.expr, ui.out = run, method, goal, tf, out
    display(ui)
    run()
    return ui


def show_source(func):
    """Print the Python source of a library function without its docstring (to show it on a slide).

    """
    import ast
    import inspect
    import textwrap
    source = textwrap.dedent(inspect.getsource(func))
    tree = ast.parse(source)
    node = tree.body[0]
    lines = source.splitlines()
    doc = node.body[0] if node.body and isinstance(node.body[0], ast.Expr) and \
        isinstance(getattr(node.body[0], "value", None), ast.Constant) and isinstance(node.body[0].value.value, str) else None
    if doc is not None:
        lines = lines[:doc.lineno - 1] + lines[doc.end_lineno:]
    print("\n".join(lines))
