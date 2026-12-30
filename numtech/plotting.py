"""Reusable, consistently styled plots for lectures, tests and exercises.

Every function draws into an existing Matplotlib ``ax`` (if given) or creates
a new figure, and returns ``(fig, ax)``.  The numerical work is done in
:mod:`numtech.optimization` / :mod:`numtech.interpolation`; this module only
visualizes.
"""
from __future__ import annotations

from typing import Callable, Mapping, Sequence

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

from .style import COLORS, SURFACE_CMAP
from . import optimization as _opt
from . import interpolation as _int

__all__ = [
    "evaluate_grid", "plot_surface", "plot_surface_path", "plot_contour_path",
    "plot_population", "plot_convergence", "plot_gradient_view", "plot_line_search",
    "plot_interpolants", "plot_lagrange_terms", "plot_unique_polynomials",
    "plot_linear_interp_geometry", "plot_divided_difference_diagram", "plot_univariate_idea",
]


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------

def evaluate_grid(f: Callable, xlim, ylim, n: int = 60):
    """Evaluate ``f(p)`` on an ``n × n`` grid; returns ``X, Y, Z``."""
    X, Y = np.meshgrid(np.linspace(*xlim, n), np.linspace(*ylim, n))
    try:
        Z = np.asarray(f(np.array([X, Y])), dtype=float)
        if Z.shape != X.shape:
            raise ValueError
    except Exception:  # objective not vectorized: evaluate point by point
        Z = np.array([[f(np.array([xx, yy])) for xx, yy in zip(rx, ry)] for rx, ry in zip(X, Y)])
    return X, Y, Z


def _ax3d(ax=None, figsize=(6.4, 5.0)):
    if ax is None:
        fig = plt.figure(figsize=figsize)
        ax = fig.add_subplot(projection="3d")
    return ax.figure, ax


def _ax2d(ax=None, figsize=None):
    if ax is None:
        fig, ax = plt.subplots(figsize=figsize)
    return ax.figure, ax


def _finish3d(ax, zlim, elev, azim):
    if zlim is not None:
        ax.set_zlim(*zlim)
    ax.set_xlabel("$x$")
    ax.set_ylabel("$y$")
    ax.set_zlabel("$z$")
    ax.view_init(elev=elev, azim=azim)
    ax.set_box_aspect(None, zoom=0.88)


# ---------------------------------------------------------------------------
# optimization
# ---------------------------------------------------------------------------

def plot_surface(f, xlim, ylim, zlim=None, ax=None, alpha=0.75, n=60, elev=28, azim=-60,
                 optimum=None, title=None):
    """3-D surface ``z = f(x, y)``; ``optimum`` (x, y, z) is marked in red."""
    fig, ax = _ax3d(ax)
    X, Y, Z = evaluate_grid(f, xlim, ylim, n)
    if zlim is not None:
        Z = np.where((Z < zlim[0]) | (Z > zlim[1]), np.nan, Z)
    ax.plot_surface(X, Y, Z, cmap=SURFACE_CMAP, alpha=alpha, linewidth=0, antialiased=True,
                    rstride=1, cstride=1)
    if optimum is not None:
        ax.scatter(*optimum, color=COLORS["optimum"], marker="*", s=220, edgecolor="k",
                   linewidth=0.6, depthshade=False, zorder=40, label="true maximum")
    if title:
        ax.set_title(title)
    _finish3d(ax, zlim, elev, azim)
    return fig, ax


def plot_surface_path(f, path, xlim, ylim, zlim=None, optimum=None, ax=None, upto=None,
                      elev=28, azim=-60, alpha=0.45, label="estimate", title=None,
                      show_value=True):
    """Surface plus the path of an iterative method (first ``upto`` points)."""
    path = np.asarray(path, dtype=float)
    k = len(path) if upto is None else max(1, min(int(upto), len(path)))
    fig, ax = plot_surface(f, xlim, ylim, zlim, ax=ax, alpha=alpha, elev=elev, azim=azim,
                           optimum=optimum, title=title)
    pts = path[:k]
    z = np.array([f(p) for p in pts])
    ax.plot(pts[:, 0], pts[:, 1], z, color=COLORS["path"], lw=2.5, marker="o", ms=3.5,
            label="path", zorder=20)
    ax.scatter(*pts[-1], z[-1], color=COLORS["gold"], edgecolor="k", s=70, depthshade=False,
               zorder=30, label=label)
    if show_value:
        ax.text2D(0.02, 0.95, f"max estimate = {z[-1]:.6f}", transform=ax.transAxes,
                  fontsize=11, color=COLORS["primary"])
    return fig, ax


def plot_contour_path(f, path, xlim, ylim, optimum=None, ax=None, upto=None, levels=25,
                      title=None, arrows=True):
    """Top view: contour lines of ``f`` with the iteration path."""
    fig, ax = _ax2d(ax, figsize=(5.6, 5.0))
    X, Y, Z = evaluate_grid(f, xlim, ylim, 120)
    cs = ax.contour(X, Y, Z, levels=levels, cmap=SURFACE_CMAP, linewidths=1.0)
    ax.clabel(cs, cs.levels[::4], fontsize=8)
    path = np.asarray(path, dtype=float)
    k = len(path) if upto is None else max(1, min(int(upto), len(path)))
    pts = path[:k]
    if arrows and k > 1:
        for a, b in zip(pts[:-1], pts[1:]):
            ax.annotate("", xy=b, xytext=a,
                        arrowprops=dict(arrowstyle="->", color=COLORS["path"], lw=2))
    ax.plot(pts[:, 0], pts[:, 1], "o", color=COLORS["path"], ms=4)
    ax.plot(*pts[0], "s", color=COLORS["primary"], ms=8, label="start")
    if optimum is not None:
        ax.plot(optimum[0], optimum[1], "*", color=COLORS["optimum"], ms=15, label="true maximum")
    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    ax.set_aspect("equal")
    ax.set_xlabel("$x$")
    ax.set_ylabel("$y$")
    ax.legend(loc="lower right")
    if title:
        ax.set_title(title)
    return fig, ax


def plot_population(f, population, xlim, ylim, zlim=None, optimum=None, ax=None, elev=28,
                    azim=-60, title=None):
    """Surface with every individual of a GA population as a green dot."""
    fig, ax = plot_surface(f, xlim, ylim, zlim, ax=ax, alpha=0.4, elev=elev, azim=azim,
                           optimum=optimum, title=title)
    pop = np.asarray(population, dtype=float)
    z = np.array([f(p) for p in pop])
    ax.scatter(pop[:, 0], pop[:, 1], z, color=COLORS["green"], edgecolor="k", s=40,
               depthshade=False, zorder=20)
    best = int(np.argmax(z))
    ax.text2D(0.02, 0.95, f"best = {z[best]:.6f}", transform=ax.transAxes, fontsize=11,
              color=COLORS["primary"])
    return fig, ax


def plot_convergence(values, true_value=None, ax=None, upto=None, xlabel="Iteration",
                     ylabel="Max value estimate", ylim=None, xlim=None, title=None):
    """Line plot of an estimate vs iteration, with the exact value as a dashed line."""
    fig, ax = _ax2d(ax, figsize=(6.0, 3.8))
    v = np.asarray(values, dtype=float)
    k = len(v) if upto is None else max(1, min(int(upto), len(v)))
    ax.plot(np.arange(1, k + 1), v[:k], color=COLORS["primary"], marker="o", ms=3)
    if true_value is not None:
        ax.axhline(true_value, color=COLORS["green"], ls="--", label="exact maximum")
        ax.legend(loc="lower right")
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    if ylim:
        ax.set_ylim(*ylim)
    ax.set_xlim(*(xlim if xlim else (0, len(v) + 1)))
    if title:
        ax.set_title(title)
    return fig, ax


def plot_gradient_view(f, p, xlim, ylim, zlim=None, optimum=None, delta=1e-3, ax=None,
                       elev=30, azim=-60, show_plane=True, h_range=None):
    """Meaning of the gradient at ``p``.

    * black arrow – horizontal direction of :math:`\\nabla f(p)`;
    * blue translucent plane – vertical plane through ``p`` along the gradient;
    * blue curve – :math:`g(h) = f(p + h\\nabla f)`, the 1-D slice used by steepest ascent;
    * red segment – tangent to the surface in the gradient direction (steepest ascent).
    """
    p = np.asarray(p, dtype=float)
    grad = _opt.gradient(f, p, delta)
    fig, ax = plot_surface(f, xlim, ylim, zlim, ax=ax, alpha=0.35, elev=elev, azim=azim,
                           optimum=optimum)
    z0 = f(p)
    ax.scatter(*p, z0, color=COLORS["primary"], s=50, depthshade=False, zorder=30)
    norm = np.linalg.norm(grad)
    if norm > 0:
        u = grad / norm
        # range of h that keeps the slice inside the plotting box
        if h_range is None:
            ts = []
            for k, lim in enumerate((xlim, ylim)):
                if abs(grad[k]) > 1e-14:
                    ts += [(lim[0] - p[k]) / grad[k], (lim[1] - p[k]) / grad[k]]
            ts = np.sort(ts)
            h_range = (max(t for t in ts if t <= 0), min(t for t in ts if t >= 0))
        hs = np.linspace(*h_range, 200)
        pts = p[None, :] + hs[:, None] * grad[None, :]
        zs = np.array([f(q) for q in pts])
        if zlim is not None:
            zs = np.where((zs < zlim[0]) | (zs > zlim[1]), np.nan, zs)
        ax.plot(pts[:, 0], pts[:, 1], zs, color=COLORS["primary"], lw=2.5, zorder=25)
        if show_plane:
            zlo, zhi = zlim if zlim is not None else (np.nanmin(zs), np.nanmax(zs))
            P0, P1 = pts[0], pts[-1]
            xx = np.array([[P0[0], P1[0]], [P0[0], P1[0]]])
            yy = np.array([[P0[1], P1[1]], [P0[1], P1[1]]])
            zz = np.array([[zlo, zlo], [zhi, zhi]])
            ax.plot_surface(xx, yy, zz, color=COLORS["primary"], alpha=0.15, linewidth=0)
        L = 0.5
        ax.quiver(p[0], p[1], z0, u[0] * L, u[1] * L, 0, color="k", lw=2,
                  arrow_length_ratio=0.25)
        slope = norm  # directional derivative along u equals |grad f|
        ax.plot([p[0] - u[0] * L, p[0] + u[0] * L], [p[1] - u[1] * L, p[1] + u[1] * L],
                [z0 - slope * L, z0 + slope * L], color=COLORS["accent"], lw=2.5, zorder=26)
    ax.text2D(0.02, 0.95, f"grad f = ({grad[0]:.2f}, {grad[1]:.2f})", transform=ax.transAxes,
              fontsize=11, color=COLORS["primary"])
    return fig, ax


def plot_line_search(f, p, grad, h_star=None, h_range=(-0.05, 0.25), ax=None, title=None):
    """2-D plot of :math:`g(h) = f(p + h\\nabla f)` with its maximum :math:`h^*`."""
    fig, ax = _ax2d(ax, figsize=(5.6, 3.8))
    g = _opt.line_function(f, p, grad)
    hs = np.linspace(*h_range, 300)
    ax.plot(hs, [g(t) for t in hs], color=COLORS["primary"], label="$g(h)$")
    ax.plot(0, g(0), "s", color=COLORS["grey"], label="$h = 0$ (current point)")
    if h_star is not None:
        ax.plot(h_star, g(h_star), "o", color=COLORS["green"], ms=9,
                label=f"$h^* = {h_star:.4f}$")
    ax.set_xlabel("$h$")
    ax.set_ylabel("$g(h)$")
    ax.legend(loc="lower center")
    if title:
        ax.set_title(title)
    return fig, ax


def plot_univariate_idea(ax=None):
    """Original sketch: univariate search moves parallel to the coordinate axes."""
    fig, ax = _ax2d(ax, figsize=(5.0, 4.4))
    fq = lambda p: -(1.3 * (p[0] - 2) ** 2 + 1.6 * (p[0] - 2) * (p[1] - 2) + 1.0 * (p[1] - 2) ** 2)
    X, Y, Z = evaluate_grid(fq, (0, 4), (0, 4), 120)
    ax.contour(X, Y, Z, levels=np.linspace(-6, -0.05, 10), cmap=SURFACE_CMAP, linewidths=1)
    p = np.array([0.4, 3.6])
    pts = [p.copy()]
    for _ in range(4):
        p[0] = 2 - 0.8 / 1.3 * (p[1] - 2)          # exact 1-D maximum along x
        pts.append(p.copy())
        p[1] = 2 - 0.8 * (p[0] - 2)                 # exact 1-D maximum along y
        pts.append(p.copy())
    pts = np.array(pts)
    for a, b in zip(pts[:-1], pts[1:]):
        ax.annotate("", xy=b, xytext=a, arrowprops=dict(arrowstyle="->", color=COLORS["accent"],
                                                        lw=2))
    for i, q in enumerate(pts[:4]):
        ax.text(q[0] + 0.06, q[1] + 0.08, str(i + 1), color=COLORS["accent"], fontsize=12)
    ax.plot(2, 2, "*", color=COLORS["primary"], ms=14)
    ax.set_aspect("equal")
    ax.set_xlabel("$x$")
    ax.set_ylabel("$y$")
    ax.set_title("Univariate search: one variable at a time")
    return fig, ax


# ---------------------------------------------------------------------------
# interpolation
# ---------------------------------------------------------------------------

def plot_interpolants(points, curves: Mapping[str, Callable] | None = None, true_f=None,
                      xlim=None, x_eval=None, ax=None, true_label="true function",
                      ylim=None, title=None):
    """Data points, interpolating curves and (optionally) the true function.

    ``curves`` maps a legend label to a callable ``p(x)`` (vectorized).
    ``x_eval`` draws a vertical guide line at the evaluation point.
    """
    fig, ax = _ax2d(ax)
    pts = np.asarray(points, dtype=float)
    if xlim is None:
        span = np.ptp(pts[:, 0]) or 1.0
        xlim = (pts[:, 0].min() - 0.1 * span, pts[:, 0].max() + 0.1 * span)
    xx = np.linspace(*xlim, 400)
    if true_f is not None:
        ax.plot(xx, true_f(xx), color=COLORS["true"], lw=1.6, ls="--", label=true_label)
    palette = [COLORS["primary"], COLORS["accent"], COLORS["green"], COLORS["purple"],
               COLORS["gold"]]
    for (label, c), col in zip((curves or {}).items(), palette):
        ax.plot(xx, c(xx), color=col, label=label)
    ax.plot(pts[:, 0], pts[:, 1], "o", color="k", mfc="white", mew=2, ms=8, zorder=5,
            label="data points")
    if x_eval is not None:
        ax.axvline(x_eval, color=COLORS["grey"], lw=1, ls=":")
    ax.set_xlim(*xlim)
    if ylim:
        ax.set_ylim(*ylim)
    ax.set_xlabel("$x$")
    ax.set_ylabel("$f(x)$")
    ax.legend(loc="best")
    if title:
        ax.set_title(title)
    return fig, ax


def plot_lagrange_terms(xs, ys, xlim=None, ax=None, title=None):
    """Each term :math:`L_i(x) f(x_i)` and their sum (the interpolating polynomial)."""
    fig, ax = _ax2d(ax, figsize=(7, 3.6))
    xs = np.asarray(xs, dtype=float)
    ys = np.asarray(ys, dtype=float)
    if xlim is None:
        span = np.ptp(xs)
        xlim = (xs.min() - 0.1 * span, xs.max() + 0.1 * span)
    xx = np.linspace(*xlim, 400)
    palette = [COLORS["primary"], COLORS["accent"], COLORS["green"], COLORS["purple"],
               COLORS["gold"], COLORS["grey"]]
    total = np.zeros_like(xx)
    for i in range(xs.size):
        term = _int.lagrange_basis(xs, i, xx) * ys[i]
        total += term
        ax.plot(xx, term, lw=1.6, ls="--", color=palette[i % len(palette)],
                label=f"$L_{i}(x)\\,f(x_{i})$")
        ax.plot(xs[i], ys[i], "o", color=palette[i % len(palette)], ms=8)
    ax.plot(xx, total, color="k", lw=2.6, label="sum $f_n(x)$")
    ax.axhline(0, color="#999", lw=0.8)
    ax.set_xlim(*xlim)
    ax.set_xlabel("$x$")
    ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1.0), fontsize=9)
    if title:
        ax.set_title(title)
    return fig, ax


def plot_unique_polynomials(fig=None):
    """Original figure: one line through 2 points, one parabola through 3, one cubic through 4."""
    fig = fig or plt.figure(figsize=(10, 3.2))
    data = [np.array([[0.5, 1.0], [3.0, 2.6]]),
            np.array([[0.5, 1.0], [1.8, 2.9], [3.2, 1.6]]),
            np.array([[0.4, 1.2], [1.3, 2.7], [2.4, 1.1], [3.4, 2.4]])]
    titles = ["(a) first order", "(b) second order", "(c) third order"]
    for k, (pts, t) in enumerate(zip(data, titles)):
        ax = fig.add_subplot(1, 3, k + 1)
        xx = np.linspace(0.2, 3.6, 200)
        ax.plot(xx, _int.newton_interp(pts[:, 0], pts[:, 1], xx), color=COLORS["primary"])
        ax.plot(pts[:, 0], pts[:, 1], "o", color=COLORS["accent"], ms=8)
        ax.set_title(t)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_ylim(0, 3.6)
    return fig


def plot_linear_interp_geometry(ax=None):
    """Original sketch of linear interpolation by similar triangles."""
    fig, ax = _ax2d(ax, figsize=(6.0, 4.2))
    f = lambda t: 1.0 + 1.6 * np.log(t)
    x0, x1, xq = 1.0, 5.0, 2.6
    xx = np.linspace(0.6, 6, 300)
    ax.plot(xx, f(xx), color=COLORS["true"], ls="--", lw=1.5, label="$f(x)$")
    f1 = lambda t: f(x0) + (f(x1) - f(x0)) / (x1 - x0) * (t - x0)
    ax.plot([x0, x1], [f(x0), f(x1)], color=COLORS["primary"], label="$f_1(x)$")
    ax.plot([x0, x1], [f(x0), f(x0)], color=COLORS["grey"], lw=1)
    ax.plot([x1, x1], [f(x0), f(x1)], color=COLORS["grey"], lw=1)
    ax.plot([xq, xq], [f(x0), f1(xq)], color=COLORS["accent"], lw=1.5)
    ax.fill([x0, x1, x1], [f(x0), f(x0), f(x1)], color=COLORS["primary"], alpha=0.08)
    ax.fill([x0, xq, xq], [f(x0), f(x0), f1(xq)], color=COLORS["accent"], alpha=0.15)
    for xv, lab in [(x0, "$x_0$"), (xq, "$x$"), (x1, "$x_1$")]:
        ax.annotate(lab, (xv, 0.55), ha="center", fontsize=13)
    ax.plot([x0, x1], [f(x0), f(x1)], "o", color="k", mfc="white", mew=2, ms=8)
    ax.plot(xq, f1(xq), "o", color=COLORS["accent"], ms=8)
    ax.annotate("$f_1(x)$", (xq, f1(xq)), (xq - 0.9, f1(xq) + 0.6), fontsize=12,
                arrowprops=dict(arrowstyle="->", color=COLORS["accent"]))
    ax.text(x1 + 0.1, (f(x0) + f(x1)) / 2, "$f(x_1)-f(x_0)$", fontsize=11)
    ax.text(xq + 0.08, (f(x0) + f1(xq)) / 2 - 0.15, "$f_1(x)-f(x_0)$", fontsize=11,
            color=COLORS["accent"])
    ax.set_ylim(0.35, 4.6)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.legend(loc="upper left")
    ax.set_title("Linear interpolation – similar triangles")
    return fig, ax


def plot_divided_difference_diagram(n: int = 3, ax=None):
    """Original diagram of the recursive structure of finite divided differences."""
    fig, ax = _ax2d(ax, figsize=(9.0, 3.8))
    ax.axis("off")
    ax.grid(False)
    w, hgt = 1.9, 0.55
    pos = {}
    for k in range(n + 1):                 # column = order of the difference
        for i in range(n + 1 - k):         # row = starting index
            cx = k * 2.4
            cy = -(i + k / 2) * 1.0
            pos[i, k] = (cx, cy)
            nodes = ",".join(f"x_{j}" for j in range(i + k, i - 1, -1))
            label = f"$f(x_{i})$" if k == 0 else f"$f[{nodes}]$"
            col = COLORS["primary"] if i == 0 else COLORS["grey"]
            ax.add_patch(FancyBboxPatch((cx - w / 2, cy - hgt / 2), w, hgt,
                                        boxstyle="round,pad=0.05", fc="white", ec=col, lw=1.8))
            ax.text(cx, cy, label, ha="center", va="center", fontsize=14,
                    color=COLORS["primary"] if i == 0 else "k")
    for k in range(1, n + 1):
        for i in range(n + 1 - k):
            for src in ((i, k - 1), (i + 1, k - 1)):
                (x0, y0), (x1, y1) = pos[src], pos[i, k]
                ax.annotate("", xy=(x1 - w / 2, y1), xytext=(x0 + w / 2, y0),
                            arrowprops=dict(arrowstyle="->", color=COLORS["grey"], lw=1.3))
    for k, name in enumerate(["values", "first", "second", "third", "fourth", "fifth"][:n + 1]):
        ax.text(k * 2.4, 0.75, name, ha="center", fontsize=14, color=COLORS["muted"]
                if "muted" in COLORS else "#5d6b7a")
    ax.text(-1.3, -0.0, "$b_k$ →", fontsize=14, color=COLORS["primary"], va="center")
    ax.set_xlim(-1.6, n * 2.4 + 1.2)
    ax.set_ylim(-(n + 0.6), 1.1)
    ax.set_title("Recursive computation of finite divided differences "
                 "(top diagonal = Newton coefficients)", fontsize=14)
    return fig, ax


# ---------------------------------------------------------------------------
# Lectures 1–4: modelling, errors, Taylor series, bisection
# ---------------------------------------------------------------------------

def _box(ax, xy, w, h, text, fc="white", ec=None, fontsize=10.5, weight="normal"):
    x, y = xy
    ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle="round,pad=0.04",
                                fc=fc, ec=ec or COLORS["primary"], lw=1.6))
    ax.text(x, y, text, ha="center", va="center", fontsize=fontsize, weight=weight)


def plot_modeling_process(ax=None):
    """Original diagram: the engineering problem-solving process (Lecture 1), drawn left to right."""
    fig, ax = _ax2d(ax, figsize=(12.0, 4.0))
    ax.axis("off")
    ax.grid(False)
    y = 2.0
    steps = [(1.45, "Problem\ndefinition"),
             (4.85, "Mathematical\nmodel"),
             (8.25, "Problem-solving\ntools:\ncomputers,\nnumerical methods,\nstatistics, graphics"),
             (11.65, "Numerical or\ngraphical\nresults"),
             (15.05, "Interpretation\nand\nimplementation\n(design,\noptimization,\ncommunication)")]
    w, h = 2.95, 2.3
    for x, t in steps:
        model = t.startswith("Mathematical")
        _box(ax, (x, y), w, h, t, fc=COLORS["primary"] if model else "white", fontsize=11.5)
        if model:
            ax.texts[-1].set_color("white")
    for (x0, _), (x1, _) in zip(steps[:-1], steps[1:]):
        ax.annotate("", xy=(x1 - w / 2 - 0.08, y), xytext=(x0 + w / 2 + 0.08, y),
                    arrowprops=dict(arrowstyle="-|>", lw=2.0, color=COLORS["grey"], mutation_scale=18))
    xm = steps[1][0]
    _box(ax, (xm - 0.8, 4.3), 1.4, 0.65, "Theory", fc="#eef3f8", fontsize=13)
    _box(ax, (xm + 0.8, 4.3), 1.4, 0.65, "Data", fc="#eef3f8", fontsize=13)
    for dx in (-0.8, 0.8):
        ax.annotate("", xy=(xm + dx * 0.6, y + h / 2 + 0.08), xytext=(xm + dx, 4.3 - 0.4),
                    arrowprops=dict(arrowstyle="-|>", lw=2.0, color="k", mutation_scale=18))
    ax.set_xlim(-0.2, 16.75)
    ax.set_ylim(0.75, 4.7)
    return fig, ax


def plot_parachutist_forces(ax=None):
    """Original sketch: forces on a falling parachutist (Lecture 1)."""
    fig, ax = _ax2d(ax, figsize=(3.4, 4.6))
    ax.axis("off")
    ax.grid(False)
    ax.add_patch(plt.Circle((0, 1.25), 0.22, fc=COLORS["primary"]))
    ax.plot([0, 0], [1.02, 0.1], color=COLORS["primary"], lw=7, solid_capstyle="round")
    ax.plot([-0.75, 0, 0.75], [0.95, 0.75, 0.95], color=COLORS["primary"], lw=5, solid_capstyle="round")
    ax.plot([-0.45, 0, 0.45], [-0.75, 0.1, -0.75], color=COLORS["primary"], lw=5, solid_capstyle="round")
    ax.annotate("", xy=(0, 2.45), xytext=(0, 1.55),
                arrowprops=dict(arrowstyle="-|>", lw=2.5, color=COLORS["green"], mutation_scale=22))
    ax.text(0.15, 2.15, r"$F_U = b v^2$  (drag)", color=COLORS["green"], fontsize=12)
    ax.annotate("", xy=(0, -1.95), xytext=(0, -0.95),
                arrowprops=dict(arrowstyle="-|>", lw=2.5, color=COLORS["accent"], mutation_scale=22))
    ax.text(0.15, -1.65, r"$F_D = m g$  (weight)", color=COLORS["accent"], fontsize=12)
    ax.set_xlim(-1.2, 3.2)
    ax.set_ylim(-2.1, 2.6)
    ax.set_aspect("equal")
    return fig, ax


def plot_finite_difference_slope(ax=None):
    """Original figure: a finite difference approximates the derivative (Lecture 1)."""
    fig, ax = _ax2d(ax, figsize=(6.0, 4.2))
    v = lambda t: 6.3 * np.tanh(0.71 * t)
    t0, t1 = 0.6, 2.0
    tt = np.linspace(0, 2.8, 300)
    ax.plot(tt, v(tt), color=COLORS["true"], lw=2.2, label="$v(t)$")
    dv0 = 6.3 * 0.71 / np.cosh(0.71 * t0) ** 2
    ax.plot(tt, v(t0) + dv0 * (tt - t0), color=COLORS["green"], lw=1.6,
            label=r"true slope $dv/dt$ at $t_i$")
    s = (v(t1) - v(t0)) / (t1 - t0)
    ax.plot(tt, v(t0) + s * (tt - t0), color=COLORS["accent"], lw=1.6, ls="--",
            label=r"approximate slope $\Delta v/\Delta t$")
    ax.plot([t0, t1], [v(t0), v(t1)], "o", color="k")
    ax.plot([t0, t1, t1], [v(t0), v(t0), v(t1)], color=COLORS["grey"], lw=1)
    ax.text((t0 + t1) / 2, v(t0) - 0.45, r"$\Delta t = t_{i+1} - t_i$", ha="center")
    ax.text(t1 + 0.05, (v(t0) + v(t1)) / 2, r"$\Delta v$", va="center")
    ax.set_xlim(0, 2.8)
    ax.set_ylim(0, 8)
    ax.set_xticks([t0, t1], ["$t_i$", "$t_{i+1}$"])
    ax.set_yticks([v(t0), v(t1)], ["$v(t_i)$", "$v(t_{i+1})$"])
    ax.legend(loc="upper left")
    return fig, ax


def plot_euler_vs_exact(steps, m=80.0, b=20.0, g=10.0, t_end=6.0, ax=None):
    """Euler solutions of the parachutist problem for several step sizes vs the exact one."""
    from . import odes
    fig, ax = _ax2d(ax, figsize=(6.4, 4.0))
    tt = np.linspace(0, t_end, 400)
    ax.plot(tt, odes.parachutist_exact(tt, m, b, g), color=COLORS["true"], lw=2.6, label="Analytical")
    palette = [COLORS["gold"], COLORS["accent"], COLORS["green"], COLORS["purple"]]
    for h, col in zip(np.atleast_1d(steps), palette):
        t, v = odes.euler(odes.parachutist_rhs(m, b, g), 0.0, 0.0, float(h), t_end)
        ax.plot(t, v, "o-" if len(t) < 40 else "-", color=col, ms=4, lw=1.6,
                label=f"Euler, $\\Delta t$ = {h:g} s")
    ax.set_xlabel("$t$ [s]")
    ax.set_ylabel("$v$ [m/s]")
    ax.legend(loc="lower right")
    return fig, ax


def plot_speedometer(value=48.5, ax=None):
    """Original sketch of an analog speedometer scale (significant figures, Lecture 2)."""
    fig, ax = _ax2d(ax, figsize=(6.2, 3.4))
    ax.axis("off")
    ax.grid(False)
    vmin, vmax = 0, 120
    ang = lambda v: np.pi * (1 - (v - vmin) / (vmax - vmin))
    th = np.linspace(0, np.pi, 200)
    ax.plot(np.cos(th), np.sin(th), color=COLORS["primary"], lw=3)
    for v in range(0, 121, 5):
        a = ang(v)
        r0 = 0.86 if v % 20 == 0 else (0.91 if v % 10 == 0 else 0.94)
        ax.plot([r0 * np.cos(a), np.cos(a)], [r0 * np.sin(a), np.sin(a)], color="k",
                lw=1.6 if v % 20 == 0 else 0.9)
        if v % 20 == 0:
            ax.text(0.74 * np.cos(a), 0.74 * np.sin(a), str(v), ha="center", va="center", fontsize=11)
    a = ang(value)
    ax.plot([0, 0.97 * np.cos(a)], [0, 0.97 * np.sin(a)], color=COLORS["accent"], lw=3)
    ax.add_patch(plt.Circle((0, 0), 0.05, color=COLORS["accent"]))
    ax.text(0, -0.18, "km/h", ha="center", fontsize=11)
    ax.set_xlim(-1.1, 1.1)
    ax.set_ylim(-0.25, 1.1)
    ax.set_aspect("equal")
    return fig, ax


def plot_accuracy_precision(seed=3):
    """Original figure: accuracy vs precision illustrated by shots on targets (Lecture 2)."""
    rng = np.random.default_rng(seed)
    fig, axes = plt.subplots(2, 2, figsize=(6.4, 6.4))
    cases = [("(a) inaccurate and imprecise", (0.9, 0.6), 0.55),
             ("(b) accurate and imprecise", (0.0, 0.0), 0.55),
             ("(c) inaccurate and precise", (-1.0, -0.8), 0.12),
             ("(d) accurate and precise", (0.0, 0.0), 0.12)]
    for ax, (title, c, s) in zip(axes.ravel(), cases):
        for r in (0.4, 0.8, 1.2, 1.6):
            ax.add_patch(plt.Circle((0, 0), r, fill=False, color=COLORS["grey"], lw=1))
        pts = rng.normal(c, s, size=(14, 2))
        ax.plot(pts[:, 0], pts[:, 1], "o", color=COLORS["accent"], ms=5)
        ax.plot(0, 0, "+", color="k", ms=10)
        ax.set_xlim(-1.8, 1.8)
        ax.set_ylim(-1.8, 1.8)
        ax.set_aspect("equal")
        ax.axis("off")
        ax.set_title(title, fontsize=11)
    fig.text(0.5, 0.01, "→ increasing accuracy (left to right)", ha="center", fontsize=10)
    fig.text(0.0, 0.5, "increasing precision (top to bottom) →", rotation=90, va="center", fontsize=10)
    return fig


def plot_taylor_approximations(expr, var, a, orders, xlim, ax=None, ylim=None):
    """A function and its Taylor polynomials of several orders about ``a`` (Lecture 3)."""
    import sympy as sp
    from .accuracy import taylor_polynomial
    fig, ax = _ax2d(ax)
    xx = np.linspace(*xlim, 400)
    ax.plot(xx, sp.lambdify(var, expr, "numpy")(xx) * np.ones_like(xx), color=COLORS["true"],
            lw=2.4, label=f"${sp.latex(expr)}$")
    palette = [COLORS["accent"], COLORS["gold"], COLORS["green"], COLORS["purple"], COLORS["primary"]]
    for n, col in zip(orders, palette):
        p = taylor_polynomial(expr, var, a, n)
        ax.plot(xx, sp.lambdify(var, p, "numpy")(xx) * np.ones_like(xx), color=col, lw=1.6,
                ls="--", label=f"order {n}")
    ax.axvline(float(a), color=COLORS["grey"], lw=1, ls=":")
    ax.set_xlim(*xlim)
    if ylim:
        ax.set_ylim(*ylim)
    ax.set_xlabel(f"${sp.latex(var)}$")
    ax.legend(loc="best", fontsize=9)
    return fig, ax


def plot_total_error(f, df, x, h_values=None, ax=None):
    """Measured error of forward and centered differences vs step size (log–log).

    Shows the truncation error (falling with h) and the round-off error (rising as h → 0):
    the point of diminishing returns (Lecture 3).
    """
    from .accuracy import central_difference, forward_difference
    fig, ax = _ax2d(ax, figsize=(6.4, 4.2))
    h = np.logspace(-15, -0.5, 120) if h_values is None else np.asarray(h_values)
    true = df(x)
    ef = np.array([abs(forward_difference(f, x, hh) - true) for hh in h])
    ec = np.array([abs(central_difference(f, x, hh) - true) for hh in h])
    ax.loglog(h, np.where(ef > 0, ef, np.nan), "o", ms=3, color=COLORS["accent"],
              label="forward difference, $O(h)$")
    ax.loglog(h, np.where(ec > 0, ec, np.nan), "o", ms=3, color=COLORS["primary"],
              label="centered difference, $O(h^2)$")
    k = int(np.nanargmin(np.where(ec > 0, ec, np.nan)))
    ax.annotate("point of diminishing returns", xy=(h[k], ec[k]), xytext=(1e-14, ec[k] * 1e-2),
                arrowprops=dict(arrowstyle="->"), fontsize=10)
    ax.set_ylim(ec[k] * 1e-3, None)
    ax.set_xlabel("Step size $h$")
    ax.set_ylabel("Absolute error of $f'(x)$")
    ax.legend(loc="upper center")
    return fig, ax


def x_axis_at_zero(ax):
    """Draw the x-axis line (with its ticks) on y = 0 when that line is in view.

    The tick labels and the axis label stay at the bottom of the plot, so the curve never
    runs over the numbers.
    """
    lo, hi = ax.get_ylim()
    if lo < 0 < hi:
        ax.set_ylim(lo, hi)
        ax.spines["bottom"].set_position(("data", 0))
        ax.spines["top"].set_visible(False)
        ax.tick_params(axis="x", labelbottom=False)
        labels = ax.secondary_xaxis("bottom")
        labels.spines["bottom"].set_visible(False)
        labels.tick_params(axis="x", length=0)
        labels.set_xlabel(ax.get_xlabel())
        ax.set_xlabel("")
    return ax


def plot_bracket(f, xl, xu, ax=None, estimate=None, root=None, n=400, title=None):
    """Bisection plot: function on [xl, xu], area below/above the axis shaded.

    ``estimate`` draws an arrow at the current estimate x_r; ``root`` marks the
    true root (blue dot) (Lecture 4).
    """
    fig, ax = _ax2d(ax, figsize=(8.0, 3.2))
    xx = np.linspace(xl, xu, n)
    yy = np.array([f(t) for t in xx])
    ax.plot(xx, yy, color=COLORS["true"], lw=2)
    ax.fill_between(xx, yy, 0, where=yy < 0, color=COLORS["accent"], alpha=0.45, interpolate=True)
    ax.fill_between(xx, yy, 0, where=yy >= 0, color=COLORS["green"], alpha=0.45, interpolate=True)
    if root is not None and xl <= root <= xu:
        ax.plot(root, 0, "o", color=COLORS["primary"], ms=9, zorder=5, label="root")
    if estimate is not None:
        lo, hi = float(yy.min()), float(yy.max())
        start = 0.85 * hi if hi >= -lo else 0.85 * lo      # arrow from the side with more room
        ax.annotate("", xy=(estimate, 0), xytext=(estimate, start),
                    arrowprops=dict(arrowstyle="-|>", color="k", lw=1.8))
        ax.text(estimate, start, f"  $x_r$ = {estimate:.6g}", ha="left", va="center", fontsize=12)
    ax.set_xlim(xl, xu)
    ax.set_xlabel("$x$")
    ax.set_ylabel("$f(x)$")
    x_axis_at_zero(ax)
    if title:
        ax.set_title(title)
    return fig, ax


def plot_error_history(true_errors=None, approx_errors=None, ax=None, logy=False,
                       xlabel="Iteration", title=None):
    """True vs approximate relative errors per iteration (absolute values, in %)."""
    fig, ax = _ax2d(ax, figsize=(6.0, 3.8))
    if true_errors is not None:
        e = 100 * np.abs(np.asarray(true_errors, float))
        ax.plot(np.arange(1, len(e) + 1), e, "o-", color=COLORS["primary"], label=r"true $|\varepsilon_t|$")
    if approx_errors is not None:
        e = 100 * np.abs(np.asarray(approx_errors, float))
        ax.plot(np.arange(1, len(e) + 1), e, "s--", color=COLORS["accent"],
                label=r"approximate $|\varepsilon_a|$")
    if logy:
        ax.set_yscale("log")
    ax.xaxis.set_major_locator(plt.MaxNLocator(integer=True))
    ax.set_xlabel(xlabel)
    ax.set_ylabel("Relative error [%]")
    ax.legend()
    if title:
        ax.set_title(title)
    return fig, ax


__all__ += ["plot_modeling_process", "plot_parachutist_forces", "plot_finite_difference_slope",
            "plot_euler_vs_exact", "plot_speedometer", "plot_accuracy_precision",
            "plot_taylor_approximations", "plot_total_error", "plot_bracket", "plot_error_history",
            "x_axis_at_zero"]

__lectures__ = {
    **{n: [12] for n in ("evaluate_grid", "plot_surface", "plot_surface_path", "plot_contour_path",
                         "plot_population", "plot_convergence", "plot_gradient_view",
                         "plot_line_search", "plot_univariate_idea")},
    **{n: [16] for n in ("plot_interpolants", "plot_lagrange_terms", "plot_unique_polynomials",
                         "plot_linear_interp_geometry", "plot_divided_difference_diagram")},
    "plot_modeling_process": [1], "plot_parachutist_forces": [1],
    "plot_finite_difference_slope": [1], "plot_euler_vs_exact": [1, 2],
    "plot_speedometer": [2], "plot_accuracy_precision": [2], "plot_taylor_approximations": [3],
    "plot_total_error": [3], "plot_bracket": [4], "plot_error_history": [2, 4],
    "x_axis_at_zero": [4, 5, 6, 7],
}


# ---------------------------------------------------------------------------
# Lectures 5–7: open methods
# ---------------------------------------------------------------------------

def plot_false_position_line(f, xl, xu, ax=None, root=None):
    """Bracket with the straight line joining (x_l, f(x_l)) and (x_u, f(x_u)) (Lecture 5)."""
    fig, ax = plot_bracket(f, xl, xu, ax=ax, root=root)
    fl, fu = f(xl), f(xu)
    xr = xu - fu * (xl - xu) / (fl - fu)
    ax.plot([xl, xu], [fl, fu], color=COLORS["primary"], lw=2.2, ls="--", label="false-position line",
            zorder=5)
    for xb, fb in ((xl, fl), (xu, fu)):                 # the two similar triangles
        ax.plot([xb, xb], [0, fb], color=COLORS["grey"], lw=1.4, ls=":", zorder=4)
        ax.plot([xb], [fb], "o", color=COLORS["primary"], ms=6, zorder=6)
    ax.plot([xr], [0], "s", color="k", ms=7, label=f"$x_r$ = {xr:.6g}", zorder=7)
    ax.legend(loc="upper left")
    return fig, ax


def plot_cobweb(g, history, xlim, ax=None, root=None):
    """Fixed-point iteration as a cobweb between y = x and y = g(x) (Lecture 6)."""
    fig, ax = _ax2d(ax, figsize=(5.6, 4.6))
    xx = np.linspace(*xlim, 300)
    ax.plot(xx, xx, color=COLORS["grey"], lw=1.5, label="$y_1 = x$")
    ax.plot(xx, [g(t) for t in xx], color=COLORS["primary"], lw=2.2, label="$y_2 = g(x)$")
    pts = [(history[0], 0.0)]
    for a, b in zip(history[:-1], history[1:]):
        pts += [(a, b), (b, b)]
    px, py = zip(*pts)
    ax.plot(px, py, color=COLORS["accent"], lw=1.3)
    ax.plot(history, [0] * len(history), "o", color=COLORS["accent"], ms=5)
    if root is not None:
        ax.plot([root], [root], "o", color=COLORS["green"], ms=9, label="root")
    ax.set_xlim(*xlim)
    ax.set_xlabel("$x$")
    x_axis_at_zero(ax)
    ax.legend(loc="best")
    return fig, ax


def plot_newton_steps(f, df, history, xlim, ax=None, root=None, ylim=None):
    """Newton–Raphson tangents: from (x_i, f(x_i)) along the tangent to the axis (Lecture 6)."""
    fig, ax = _ax2d(ax, figsize=(6.4, 4.0))
    xx = np.linspace(*xlim, 400)
    ax.plot(xx, [f(t) for t in xx], color=COLORS["true"], lw=2.2, label="$f(x)$")
    for a, b in zip(history[:-1], history[1:]):
        if not (np.isfinite(a) and np.isfinite(b)):
            break
        ax.plot([a, a], [0, f(a)], color=COLORS["grey"], ls=":", lw=1)
        ax.annotate("", xy=(b, 0), xytext=(a, f(a)),
                    arrowprops=dict(arrowstyle="->", color=COLORS["accent"], lw=1.6))
    finite = [h for h in history if np.isfinite(h) and xlim[0] <= h <= xlim[1]]
    ax.plot(finite, [0] * len(finite), "o", color=COLORS["accent"], ms=5, label="$x_i$")
    if root is not None:
        ax.plot([root], [0], "o", color=COLORS["primary"], ms=9, label="root")
    ax.set_xlim(*xlim)
    if ylim:
        ax.set_ylim(*ylim)
    ax.set_xlabel("$x$")
    x_axis_at_zero(ax)
    ax.legend(loc="best")
    return fig, ax


def plot_iterates(series: Mapping[str, Sequence[float]], true_value=None, ax=None,
                  ylabel="$x_r$", xlabel="Iteration", linestyles=None):
    """Estimates vs iteration number for several methods (Lectures 6–7, 11).

    ``linestyles`` optionally maps a series name to a Matplotlib line style, e.g. ``{"Secant": "--"}``.
    """
    fig, ax = _ax2d(ax, figsize=(6.4, 3.8))
    markers = "osD^v<>"
    linestyles = linestyles or {}
    for k, (name, vals) in enumerate(series.items()):
        ax.plot(range(len(vals)), vals, marker=markers[k % len(markers)], label=name,
                ls=linestyles.get(name, "-"))
    if true_value is not None:
        ax.axhline(true_value, color="k", lw=1, ls="--", label="true value")
    ax.xaxis.set_major_locator(plt.MaxNLocator(integer=True))
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.legend(loc="best")
    return fig, ax


__all__ += ["plot_false_position_line", "plot_cobweb", "plot_newton_steps", "plot_iterates"]
__lectures__.update({"plot_false_position_line": [5], "plot_cobweb": [6],
                     "plot_newton_steps": [6, 7], "plot_iterates": [6, 7, 11],
                     "plot_bracket": [4, 5]})


# ---------------------------------------------------------------------------
# Lectures 8–10: linear systems
# ---------------------------------------------------------------------------

def plot_mass_spring_chain(masses=(2, 3, 2.5), ax=None):
    """Original sketch: masses hanging from a ceiling by identical springs (Lectures 8–10)."""
    fig, ax = _ax2d(ax, figsize=(2.8, 5.2))
    ax.axis("off")
    ax.grid(False)
    ax.fill_between([-1, 1], 10, 10.4, color=COLORS["grey"], hatch="///", alpha=0.4)
    y = 10.0
    for k, m in enumerate(masses, start=1):
        zz = np.linspace(y, y - 1.6, 15)
        xs = np.where(np.arange(15) % 2 == 0, -0.25, 0.25)
        xs[0] = xs[-1] = 0
        ax.plot(xs, zz, color="k", lw=1.4)
        ax.text(0.45, y - 0.8, f"$k$", fontsize=12)
        y -= 1.6
        ax.add_patch(plt.Rectangle((-0.6, y - 1.0), 1.2, 1.0, fc=COLORS["primary"], ec="k"))
        ax.text(0, y - 0.5, f"$m_{k}$", color="white", ha="center", va="center", fontsize=13)
        ax.annotate("", xy=(1.25, y - 0.5), xytext=(1.25, y + 0.3),
                    arrowprops=dict(arrowstyle="->", color=COLORS["accent"]))
        ax.text(1.35, y - 0.1, f"$x_{k}$", color=COLORS["accent"], fontsize=12)
        y -= 1.0
    ax.set_xlim(-1.2, 2.0)
    ax.set_ylim(y - 0.3, 10.6)
    return fig, ax


def plot_component_history(history, names=None, ax=None, title=None):
    """Each component of an iterative solution vs iteration number (Lecture 8)."""
    fig, ax = _ax2d(ax, figsize=(6.0, 3.6))
    h = np.asarray(history)
    names = names or [f"$x_{i + 1}$" for i in range(h.shape[1])]
    for j in range(h.shape[1]):
        ax.plot(range(h.shape[0]), h[:, j], ".-", label=names[j])
    ax.set_xlabel("Iteration")
    ax.legend()
    if title:
        ax.set_title(title)
    return fig, ax


__all__ += ["plot_mass_spring_chain", "plot_component_history"]
__lectures__.update({"plot_mass_spring_chain": [8, 9, 10], "plot_component_history": [8]})


# ---------------------------------------------------------------------------
# Lectures 11 and 13: one-dimensional and constrained optimization
# ---------------------------------------------------------------------------

def plot_golden_state(f, state, xlim, ax=None, true_x=None):
    """Golden-section state: x_l, x_2, x_1, x_u with the distances d (Lecture 11)."""
    fig, ax = _ax2d(ax, figsize=(9.0, 3.0))
    xl, fl, x2, f2, x1, f1, xu, fu, d = state
    xx = np.linspace(*xlim, 400)
    yy = np.array([f(t) for t in xx])
    ax.plot(xx, yy, color=COLORS["true"], lw=2)
    top, bot = yy.max() + 0.6, yy.min() - 0.3
    for x, lab in [(xl, "$x_l$"), (x2, "$x_2$"), (x1, "$x_1$"), (xu, "$x_u$")]:
        ax.plot([x, x], [bot, f(x)], ls="--", color=COLORS["grey"], lw=1)
        ax.text(x, bot - 0.35, lab, ha="center", va="top", fontsize=12)
    ax.plot([x2, x1], [f2, f1], "o", color="k", ms=6)
    ax.annotate("", xy=(x1, top), xytext=(xl, top), arrowprops=dict(arrowstyle="<->", color="#5d6b7a"))
    ax.text((xl + x1) / 2, top + 0.1, "$d$", color="#5d6b7a", ha="center")
    ax.annotate("", xy=(x2, bot + 0.2), xytext=(xu, bot + 0.2),
                arrowprops=dict(arrowstyle="<->", color="#5d6b7a"))
    ax.text((x2 + xu) / 2, bot + 0.3, "$d$", color="#5d6b7a", ha="center")
    best = (x2, f2) if f2 > f1 else (x1, f1)
    ax.plot(*best, "o", color=COLORS["primary"], ms=10, label=f"best: f({best[0]:.5f}) = {best[1]:.5f}")
    if true_x is not None:
        ax.plot([true_x], [f(true_x)], "*", color="k", ms=12, label="true maximum")
    ax.set_xlim(*xlim)
    ax.set_ylim(bot - 1.0, top + 0.5)
    ax.legend(loc="lower left", fontsize=9)
    return fig, ax


def plot_chain_polygon(angles, ax=None, title=None, lim=5):
    """A chain of unit segments (Lecture 13): filled polygon, closing segment dashed."""
    from .optimization import chain_points, polygon_area
    fig, ax = _ax2d(ax, figsize=(4.0, 4.0))
    p = chain_points(angles)
    ax.fill(p[:, 0], p[:, 1], color=COLORS["green"], alpha=0.35)
    ax.plot(p[:, 0], p[:, 1], "o-", color=COLORS["primary"], ms=3)
    ax.plot([p[-1, 0], 0], [p[-1, 1], 0], "--", color=COLORS["accent"], lw=2)
    c = p.mean(axis=0)
    ax.set_xlim(c[0] - lim, c[0] + lim)
    ax.set_ylim(c[1] - lim, c[1] + lim)
    ax.set_aspect("equal")
    ax.set_title(title or f"area = {polygon_area(p):.4f}, $l_n$ = {np.hypot(*p[-1]):.3f}", fontsize=10)
    return fig, ax


__all__ += ["plot_golden_state", "plot_chain_polygon"]
__lectures__.update({"plot_golden_state": [11], "plot_chain_polygon": [13]})
