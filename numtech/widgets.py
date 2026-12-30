"""Reusable interactive demonstrations (ipywidgets) used by lectures and exercises.

Each function returns a widget (``VBox``) – just leave it as the last
expression of a cell, or ``display()`` it.  The functions combine the
algorithms of :mod:`numtech.optimization` / :mod:`numtech.interpolation`
with the plots of :mod:`numtech.plotting`; they contain no numerics of their
own.  All of them work in JupyterLite (Pyodide) and in classic Jupyter.
"""
from __future__ import annotations

from typing import Callable

import numpy as np
import matplotlib.pyplot as plt
import ipywidgets as W
from IPython.display import display

from . import optimization as opt
from . import interpolation as itp
from . import plotting as P

__all__ = [
    "player", "view_controls", "surface_viewer", "surface_path_player", "population_player",
    "convergence_player", "gradient_explorer", "steepest_ascent_explorer",
    "random_search_explorer", "interpolation_explorer", "lagrange_basis_explorer",
    "random_example", "evolution_explorer",
]

_LAYOUT = W.Layout(width="420px")
_STYLE = {"description_width": "110px"}


def player(n: int, description: str = "i", value: int = 1, interval: int = 350):
    """A Play button linked to an integer slider (``1..n``) that animates a plot."""
    n = max(1, int(n))
    play = W.Play(min=1, max=n, step=1, value=value, interval=interval)
    slider = W.IntSlider(min=1, max=n, value=value, description=description,
                         continuous_update=False, layout=_LAYOUT, style=_STYLE)
    W.jslink((play, "value"), (slider, "value"))
    return play, slider


def view_controls(elev: float = 28, azim: float = -60):
    """Sliders that rotate a 3-D plot (elevation and azimuth angles)."""
    e = W.IntSlider(value=elev, min=-10, max=90, step=5, description="elevation",
                    continuous_update=False, style=_STYLE)
    a = W.IntSlider(value=azim, min=-180, max=180, step=10, description="azimuth",
                    continuous_update=False, style=_STYLE)
    return e, a


def surface_viewer(f, xlim, ylim, zlim=None, optimum=None, elev=28, azim=-60):
    """Rotatable 3-D view of the surface ``z = f(x, y)``."""
    e, a = view_controls(elev, azim)

    def draw(elev, azim):
        P.plot_surface(f, xlim, ylim, zlim, optimum=optimum, elev=elev, azim=azim)
        plt.show()

    return W.VBox([W.HBox([e, a]), W.interactive_output(draw, {"elev": e, "azim": a})])


def surface_path_player(f, path, xlim, ylim, zlim=None, optimum=None, description="i",
                        contour=False, interval=300):
    """Animate the path of an iterative method on the surface (and contour map)."""
    path = np.asarray(path, dtype=float)
    play, slider = player(len(path), description, interval=interval)
    elev, azim = view_controls()

    def draw(i, elev, azim):
        if contour:
            fig = plt.figure(figsize=(11, 4.6))
            ax1 = fig.add_subplot(1, 2, 1, projection="3d")
            ax2 = fig.add_subplot(1, 2, 2)
            P.plot_surface_path(f, path, xlim, ylim, zlim, optimum, ax=ax1, upto=i,
                                elev=elev, azim=azim)
            P.plot_contour_path(f, path, xlim, ylim, optimum, ax=ax2, upto=i)
        else:
            P.plot_surface_path(f, path, xlim, ylim, zlim, optimum, upto=i, elev=elev, azim=azim)
        plt.show()

    out = W.interactive_output(draw, {"i": slider, "elev": elev, "azim": azim})
    return W.VBox([W.HBox([play, slider]), W.HBox([elev, azim]), out])


def population_player(f, populations, xlim, ylim, zlim=None, optimum=None, interval=500):
    """Animate the generations of the genetic algorithm."""
    n = len(populations)
    play, slider = player(n, "generation", interval=interval)
    elev, azim = view_controls()

    def draw(g, elev, azim):
        P.plot_population(f, populations[g - 1], xlim, ylim, zlim, optimum, elev=elev, azim=azim,
                          title=f"Generation {g - 1}")
        plt.show()

    out = W.interactive_output(draw, {"g": slider, "elev": elev, "azim": azim})
    return W.VBox([W.HBox([play, slider]), W.HBox([elev, azim]), out])


def convergence_player(values, true_value=None, ylim=None, xlabel="Generation",
                       ylabel="Max value estimate"):
    """Animate a convergence history."""
    play, slider = player(len(values), xlabel.lower())

    def draw(i):
        P.plot_convergence(values, true_value, upto=i, xlabel=xlabel, ylabel=ylabel, ylim=ylim)
        plt.show()

    out = W.interactive_output(draw, {"i": slider})
    return W.VBox([W.HBox([play, slider]), out])


def gradient_explorer(f, x0, y0, xlim=(0, 2), ylim=(0, 2), zlim=(-10, 7), optimum=None,
                      delta=1e-3):
    """Move the point (x0, y0) and watch the gradient direction and the slice g(h)."""
    sx = W.FloatSlider(value=x0, min=xlim[0], max=xlim[1], step=0.05, description="$x_0$",
                       continuous_update=False, style=_STYLE)
    sy = W.FloatSlider(value=y0, min=ylim[0], max=ylim[1], step=0.05, description="$y_0$",
                       continuous_update=False, style=_STYLE)
    elev, azim = view_controls(30, -60)

    def draw(px, py, elev, azim):
        P.plot_gradient_view(f, (px, py), xlim, ylim, zlim, optimum, delta, elev=elev,
                             azim=azim)
        plt.show()

    out = W.interactive_output(draw, {"px": sx, "py": sy, "elev": elev, "azim": azim})
    return W.VBox([W.HBox([sx, sy]), W.HBox([elev, azim]), out])


def steepest_ascent_explorer(f, result, xlim, ylim, optimum=None, h_range=(-0.05, 0.25)):
    """Step through a steepest-ascent run: path on the contour map + current g(h)."""
    grads, hs = result.history["gradients"], result.history["h"]
    play, slider = player(len(hs), "iteration", interval=900)

    def draw(i):
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.4))
        P.plot_contour_path(f, result.path, xlim, ylim, optimum, ax=ax1, upto=i + 1,
                            title=f"Path after {i} iteration(s)")
        p = result.path[i - 1]
        span = max(abs(hs[i - 1]) * 1.6, 1e-3)
        P.plot_line_search(f, p, grads[i - 1], hs[i - 1], (-0.3 * span, span), ax=ax2,
                           title=f"Iteration {i}: $g(h)=f(\\mathbf{{x}}_{{{i - 1}}}+h\\nabla f)$")
        plt.show()

    out = W.interactive_output(draw, {"i": slider})
    return W.VBox([W.HBox([play, slider]), out])


def random_search_explorer(f, bounds, p0, optimum=None, max_iter=20000):
    """Run the random search with your own number of trials and seed."""
    n = W.IntSlider(value=2000, min=10, max=max_iter, step=10, description="trials",
                    continuous_update=False, style=_STYLE, layout=_LAYOUT)
    seed = W.IntSlider(value=0, min=0, max=50, description="seed", continuous_update=False,
                       style=_STYLE)

    def draw(n, seed):
        res = opt.random_search(f, bounds, p0, n_iter=n, seed=seed)
        fig, ax = P.plot_contour_path(f, res.path, bounds[0], bounds[1], optimum, arrows=False,
                                      title=f"{len(res.path) - 1} improvements")
        ax.plot(res.path[:, 0], res.path[:, 1], color=P.COLORS["path"], lw=1)
        plt.show()
        msg = f"best point = {np.round(res.x, 5)},  f = {res.fx:.6f}"
        if optimum is not None:
            msg += f",  error = {abs(optimum[2] - res.fx):.2e}"
        print(msg)

    out = W.interactive_output(draw, {"n": n, "seed": seed})
    return W.VBox([W.HBox([n, seed]), out])


def interpolation_explorer(fun: Callable, nodes, xlim, x_eval=None, fun_label="f(x)"):
    """Choose the order of the Newton polynomial and the evaluation point.

    Shows the interpolant, the true error at ``x`` and the error estimate that
    uses the next node (when available).
    """
    nodes = np.asarray(nodes, dtype=float)
    values = fun(nodes)
    order = W.IntSlider(value=1, min=1, max=len(nodes) - 1, description="order $n$",
                        continuous_update=False, style=_STYLE)
    xe = W.FloatSlider(value=x_eval if x_eval is not None else float(np.mean(xlim)),
                       min=xlim[0], max=xlim[1], step=0.05, description="$x$",
                       continuous_update=False, style=_STYLE)

    def draw(n, x):
        xs, ys = nodes[:n + 1], values[:n + 1]
        b = itp.newton_coefficients(xs, ys)
        fig, ax = P.plot_interpolants(np.c_[xs, ys],
                                      {f"Newton $f_{n}(x)$": lambda t: itp.newton_eval(xs, b, t)},
                                      true_f=fun, xlim=xlim, x_eval=x, true_label=fun_label)
        ax.plot(nodes[n + 1:], values[n + 1:], "x", color="#888", ms=8, label="unused points")
        ax.plot(x, itp.newton_eval(xs, b, x), "o", color=P.COLORS["accent"], ms=9)
        ax.legend(loc="best")
        plt.show()
        est = itp.newton_eval(xs, b, x)
        true = float(fun(x))
        line = f"f_{n}({x:.3f}) = {est:.7f}   true = {true:.7f}   true error = {true - est:.3e}"
        if n + 1 < len(nodes):
            line += f"   estimated error R_{n} = {itp.newton_error_estimate(nodes, values, x, n):.3e}"
        print(line)

    out = W.interactive_output(draw, {"n": order, "x": xe})
    return W.VBox([W.HBox([order, xe]), out])


def lagrange_basis_explorer(xs, ys=None):
    """Show one Lagrange basis polynomial L_i(x): 1 at x_i, 0 at the other nodes.

    The check box switches to all products L_i(x) f(x_i) together with their sum, the
    interpolating polynomial f_n(x).  The axes stay fixed while i changes.
    """
    xs = np.asarray(xs, dtype=float)
    ys = np.ones_like(xs) if ys is None else np.asarray(ys, dtype=float)
    span = np.ptp(xs)
    xx = np.linspace(xs.min() - 0.1 * span, xs.max() + 0.1 * span, 400)
    basis = [itp.lagrange_basis(xs, k, xx) for k in range(len(xs))]
    lo = min(min(b.min() for b in basis), 0.0)
    hi = max(max(b.max() for b in basis), 1.0)
    pad = 0.08 * (hi - lo)
    ylim = (lo - pad, hi + pad)                       # one range for every i: no jumping axes
    i = W.IntSlider(value=0, min=0, max=len(xs) - 1, description="$i$", continuous_update=False,
                    style=_STYLE)
    show_all = W.Checkbox(value=False, indent=False, layout=W.Layout(width="auto"),
                          description="show all products Lᵢ(x)·f(xᵢ) and their sum fₙ(x)")

    def draw(i, show_all):
        if show_all:
            P.plot_lagrange_terms(xs, ys)
        else:
            fig, ax = plt.subplots(figsize=(7, 3.6))
            ax.plot(xx, basis[i], color=P.COLORS["primary"], label=f"$L_{i}(x)$")
            ax.plot(xs, [itp.lagrange_basis(xs, i, t) for t in xs], "o", color="k",
                    ms=8, label="values at the nodes (1 at $x_i$, 0 elsewhere)")
            ax.axhline(0, color="#999", lw=0.8)
            ax.axhline(1, color="#999", lw=0.8, ls=":")
            ax.set_xlim(xx[0], xx[-1])
            ax.set_ylim(*ylim)
            ax.set_xlabel("$x$")
            ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1.0))
        plt.show()

    out = W.interactive_output(draw, {"i": i, "show_all": show_all})
    return W.VBox([W.HBox([i, show_all]), out])


def random_example(make, draw, seed=None, button="New random example", first=None):
    """Show a random example with a button that draws a new one.

    ``make(rng)`` creates the example from a NumPy random generator; ``draw(example)`` plots it.
    The first picture shows ``first`` if given, otherwise an example made with ``seed``
    (``None``: different on every run).
    """
    out = W.Output()
    btn = W.Button(description=button, layout=W.Layout(width="auto"))

    def show(example):
        with out:
            out.clear_output(wait=True)
            draw(example)
            plt.show()

    btn.on_click(lambda _: show(make(np.random.default_rng())))
    show(first if first is not None else make(np.random.default_rng(seed)))
    return W.VBox([btn, out])


def evolution_explorer(evolve, draw, seed=None, description="generation",
                       button="New random population"):
    """Step through an evolution (e.g. a genetic algorithm) and restart it from a new random population.

    ``evolve(rng)`` returns a list with one item per generation (e.g. the best individual);
    ``draw(item)`` plots one item.  The slider starts at the first generation.  The first run uses ``seed`` (``None``: a different run every
    time); the button reruns the evolution from a new random population.
    """
    history = evolve(np.random.default_rng(seed))
    n = len(history)
    slider = W.IntSlider(value=0, min=0, max=n - 1, description=description,
                         continuous_update=False, style=_STYLE, layout=_LAYOUT)
    btn = W.Button(description=button, layout=W.Layout(width="auto"))
    out = W.Output()

    def redraw(*_):
        with out:
            out.clear_output(wait=True)
            draw(history[slider.value])
            plt.show()

    def restart(_):
        btn.disabled, btn.description = True, "Running…"
        history[:] = evolve(np.random.default_rng())
        btn.disabled, btn.description = False, button
        if slider.value == 0:
            redraw()
        else:
            slider.value = 0                # triggers redraw

    slider.observe(redraw, "value")
    btn.on_click(restart)
    redraw()
    return W.VBox([W.HBox([slider, btn]), out])


__lectures__ = {"random_example": [13], "evolution_explorer": [13]}
