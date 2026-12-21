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
    fig, ax = _ax2d(ax)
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
    ax.legend(loc="best", fontsize=9)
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
            ax.text(cx, cy, label, ha="center", va="center", fontsize=10.5,
                    color=COLORS["primary"] if i == 0 else "k")
    for k in range(1, n + 1):
        for i in range(n + 1 - k):
            for src in ((i, k - 1), (i + 1, k - 1)):
                (x0, y0), (x1, y1) = pos[src], pos[i, k]
                ax.annotate("", xy=(x1 - w / 2, y1), xytext=(x0 + w / 2, y0),
                            arrowprops=dict(arrowstyle="->", color=COLORS["accent"], lw=1.3))
    for k, name in enumerate(["values", "first", "second", "third", "fourth", "fifth"][:n + 1]):
        ax.text(k * 2.4, 0.75, name, ha="center", fontsize=11, color=COLORS["muted"]
                if "muted" in COLORS else "#5d6b7a", fontweight="bold")
    ax.text(-1.3, -0.0, "$b_k$ →", fontsize=11, color=COLORS["primary"], va="center")
    ax.set_xlim(-1.6, n * 2.4 + 1.2)
    ax.set_ylim(-(n + 0.6), 1.1)
    ax.set_title("Recursive computation of finite divided differences "
                 "(top diagonal = Newton coefficients)", fontsize=11)
    return fig, ax
