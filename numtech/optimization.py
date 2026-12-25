r"""Multidimensional unconstrained optimization (Lecture 12, Chapra 8th ed. §14.1–14.2).

All methods in this module **maximize** an objective function, exactly as in
the lecture ("climbing a mountain").  To minimize :math:`f`, maximize
:math:`-f`.

Conventions used throughout the course
--------------------------------------
* An objective function takes **one argument, a point** ``p = np.array([x, y])``
  and returns a float, e.g. ``f(p) = -p[0]**4 + ...``.
* ``delta`` (:math:`\Delta`) is the step of the central finite differences.
* Iterative drivers return an :class:`OptimizationResult`; the single-step
  functions (``*_step``) return plain arrays so that one iteration can be
  shown and checked on its own in class.
* Random methods take a ``seed`` (or a :class:`numpy.random.Generator`) so that
  every run can be reproduced.

The algorithms are written out explicitly (loops, central differences, ...)
because the goal is to *read* them, not just call a library solver.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import NamedTuple, Callable, Sequence
import warnings

import math

import numpy as np

from .errors import (ConvergenceError, InputError, NumericalError, as_point,
                     check_bounds, check_finite, check_positive)

__all__ = [
    "OptimizationResult",
    "GOLDEN_R",
    "GoldenState",
    "golden_section_init",
    "golden_section_step",
    "golden_section_error",
    "golden_section",
    "newton_opt_step",
    "newton_optimize",
    "chain_points",
    "polygon_area",
    "chain_area_fitness",
    "regular_polygon_area",
    "mod_secant_step",
    "mod_secant_optimize",
    "random_search_step",
    "random_search",
    "crossover",
    "mutate",
    "genetic_step",
    "genetic_algorithm",
    "gradient",
    "univariate_step",
    "univariate_search",
    "point_along",
    "line_function",
    "steepest_ascent_step",
    "steepest_ascent",
]

__lectures__ = {name: [12] for name in __all__}
__lectures__.update({name: [11] for name in ("GOLDEN_R", "GoldenState", "golden_section_init", "golden_section_step",
                                             "golden_section_error", "golden_section", "newton_opt_step",
                                             "newton_optimize")})
__lectures__.update({"mod_secant_step": [11, 12], "mod_secant_optimize": [11, 12], "golden_section": [11, 13],
                     "crossover": [12, 13], "mutate": [12, 13], "genetic_step": [12, 13],
                     "genetic_algorithm": [12, 13], "OptimizationResult": [11, 12, 13]})
__lectures__.update({name: [13] for name in ("chain_points", "polygon_area", "chain_area_fitness",
                                             "regular_polygon_area")})

Objective = Callable[[np.ndarray], float]


@dataclass
class OptimizationResult:
    """Result of an iterative optimization method.

    Attributes
    ----------
    x : ndarray
        Best point found (the estimate of the maximizer).
    fx : float
        Objective value at ``x``.
    path : ndarray, shape (k, n)
        Sequence of points visited by the method (first row = starting point).
    n_iter : int
        Number of iterations (steps / generations) performed.
    n_eval : int
        Number of objective-function evaluations (``-1`` if not counted).
    converged : bool
        ``True`` if the stopping criterion was met (always ``True`` when the
        method is run for a fixed number of iterations without a tolerance).
    message : str
        Human-readable description of how the method stopped.
    history : dict
        Method-specific extra information (gradients, step sizes, populations...).
    """

    x: np.ndarray
    fx: float
    path: np.ndarray
    n_iter: int
    n_eval: int = -1
    converged: bool = True
    message: str = ""
    history: dict = field(default_factory=dict)

    def __repr__(self) -> str:  # compact, readable in notebooks
        return (f"OptimizationResult(x={np.array2string(self.x, precision=8)}, "
                f"fx={self.fx:.10g}, n_iter={self.n_iter}, converged={self.converged}, "
                f"message={self.message!r})")


def _rng(seed):
    return seed if isinstance(seed, np.random.Generator) else np.random.default_rng(seed)


def _evaluate(f: Objective, p: np.ndarray) -> float:
    try:
        value = float(f(p))
    except ZeroDivisionError as exc:
        raise NumericalError(f"the objective function cannot be evaluated at {p}") from exc
    return check_finite(value, f"f({np.array2string(p, precision=6)})")


# ---------------------------------------------------------------------------
# 1-D building block (from the previous lecture on 1-D optimization)
# ---------------------------------------------------------------------------

def mod_secant_step(g: Callable[[float], float], xi: float, delta: float = 1e-3) -> float:
    r"""One step of the modified-secant (Newton) method for a 1-D optimum.

    .. math::
        x_{i+1} = x_i - \frac{g'(x_i)}{g''(x_i)},\qquad
        g'(x_i) \approx \frac{g(x_i+\Delta)-g(x_i-\Delta)}{2\Delta},\quad
        g''(x_i) \approx \frac{g(x_i+\Delta)-2g(x_i)+g(x_i-\Delta)}{\Delta^2}

    Parameters
    ----------
    g : callable
        Function of one real variable.
    xi : float
        Current estimate.
    delta : float
        Finite-difference step :math:`\Delta > 0`.

    Returns
    -------
    float
        The new estimate :math:`x_{i+1}`.

    Raises
    ------
    NumericalError
        If the second-derivative estimate is zero (flat region / inflection),
        or the function returns a non-finite value.

    Notes
    -----
    The step moves toward a stationary point, which can be a maximum **or** a
    minimum: the sign of :math:`g''` tells which one.

    Examples
    --------
    >>> round(mod_secant_step(lambda x: -(x - 2.0)**2, 0.0), 6)
    2.0
    """
    check_positive(delta, "delta")
    xi = float(xi)
    g_plus, g_0, g_minus = float(g(xi + delta)), float(g(xi)), float(g(xi - delta))
    check_finite([g_plus, g_0, g_minus], "g near x_i")
    g_prime = (g_plus - g_minus) / (2 * delta)
    g_double_prime = (g_plus - 2 * g_0 + g_minus) / delta**2
    if g_double_prime == 0.0:
        raise NumericalError(f"g''(x) is zero at x = {xi}: the modified secant step is undefined")
    return xi - g_prime / g_double_prime


def mod_secant_optimize(g: Callable[[float], float], x0: float, delta: float = 1e-3,
                        n_iter: int = 5) -> float:
    """Apply :func:`mod_secant_step` ``n_iter`` times starting from ``x0``.

    Equivalent to ``Nest[modSecantOptimizationCore[g, Δ], x0, n_iter]``.

    Examples
    --------
    >>> round(mod_secant_optimize(lambda x: 2*x - x**2, 0.0), 6)
    1.0
    """
    if int(n_iter) < 0:
        raise InputError("n_iter must be non-negative")
    x = float(x0)
    for _ in range(int(n_iter)):
        x = mod_secant_step(g, x, delta)
    return x


# ---------------------------------------------------------------------------
# Direct methods: random search
# ---------------------------------------------------------------------------

def random_search_step(f: Objective, bounds, p, rng=None) -> np.ndarray:
    """One step of the random search: try a random point, keep the better one.

    A candidate is drawn uniformly inside ``bounds``; it replaces the current
    point ``p`` if ``f(candidate) >= f(p)``.

    Parameters
    ----------
    f : callable
        Objective ``f(p)`` to maximize.
    bounds : sequence of (lower, upper)
        Search box, one pair per variable.
    p : array_like
        Current best point.
    rng : numpy.random.Generator or int, optional
        Random generator or seed.

    Returns
    -------
    ndarray
        The (possibly unchanged) best point.
    """
    rng = _rng(rng)
    p = as_point(p)
    b = check_bounds(bounds, p.size)
    candidate = rng.uniform(b[:, 0], b[:, 1])
    return candidate if _evaluate(f, candidate) >= _evaluate(f, p) else p


def random_search(f: Objective, bounds, p0, n_iter: int = 20000, seed=None) -> OptimizationResult:
    """Random search for the maximum of ``f`` inside a box.

    Repeats :func:`random_search_step` ``n_iter`` times.  The returned ``path``
    keeps only the points where the estimate changed (``DeleteDuplicates`` in
    the original slides).

    Parameters
    ----------
    f : callable
        Objective ``f(p)`` to maximize.
    bounds : sequence of (lower, upper)
        Box in which random candidates are generated.
    p0 : array_like
        Starting point.
    n_iter : int
        Number of random trials (the method needs MANY of them).
    seed : int or Generator, optional
        For reproducible runs.

    Returns
    -------
    OptimizationResult
        ``history['n_improvements']`` holds how many times the estimate improved.

    Limitations
    -----------
    Converges very slowly (the error decreases roughly like ``n_iter**(-1/n)``
    in ``n`` dimensions) and cannot detect convergence by itself.

    Examples
    --------
    >>> res = random_search(lambda p: -(p[0]**2 + p[1]**2), [(-1, 1), (-1, 1)], [0.9, 0.9],
    ...                     n_iter=2000, seed=1)
    >>> bool(res.fx > -0.01)
    True
    """
    if int(n_iter) < 1:
        raise InputError("n_iter must be a positive integer")
    rng = _rng(seed)
    p = as_point(p0)
    b = check_bounds(bounds, p.size)
    fp = _evaluate(f, p)
    path = [p.copy()]
    for _ in range(int(n_iter)):
        candidate = rng.uniform(b[:, 0], b[:, 1])
        fc = _evaluate(f, candidate)
        if fc >= fp:
            p, fp = candidate, fc
            path.append(p.copy())
    return OptimizationResult(x=p, fx=fp, path=np.array(path), n_iter=int(n_iter),
                              n_eval=int(n_iter) + 1, converged=True,
                              message=f"{n_iter} random trials performed",
                              history={"n_improvements": len(path) - 1})


# ---------------------------------------------------------------------------
# Direct methods: a simple genetic algorithm
# ---------------------------------------------------------------------------

def crossover(parent1, parent2, rng=None) -> np.ndarray:
    """Interbreed two individuals and return their two offspring.

    Each component of a child is a random number between the corresponding
    components of the parents (``RandomReal[{x1, x2}]``).

    Returns
    -------
    ndarray, shape (2, n)
    """
    rng = _rng(rng)
    a, b = as_point(parent1, name="parent1"), as_point(parent2, name="parent2")
    if a.size != b.size:
        raise InputError("parents must have the same number of components")
    # a + (b - a)·U(0, 1) works whichever parent component is larger (RandomReal[{x1, x2}])
    return np.array([a + (b - a) * rng.random(a.size), a + (b - a) * rng.random(a.size)])


def mutate(individual, rng=None, probability: float = 0.5, size: float = 0.2) -> np.ndarray:
    """Random mutation that maintains genetic diversity.

    With the given ``probability`` each component gets a random increment
    uniformly distributed in ``[-size, size]``.
    """
    if not 0 <= probability <= 1:
        raise InputError("probability must be in [0, 1]")
    rng = _rng(rng)
    x = as_point(individual, name="individual").copy()
    for k in range(x.size):
        if rng.random() < probability:
            x[k] += rng.uniform(-size, size)
    return x


def genetic_step(f: Objective, population, rng=None, n_elite: int = 2,
                 mutation_probability: float = 0.5, mutation_size: float = 0.2):
    """One generation of the simple genetic algorithm from the lecture.

    1. evaluate the fitness ``f`` of every individual and sort (best first);
    2. the ``n_elite`` best individuals survive unchanged;
    3. the best ``N - n_elite`` individuals are paired at random;
    4. each pair is replaced by two offspring (:func:`crossover`), which are
       then mutated (:func:`mutate`);
    5. new population = elite + offspring.

    Parameters
    ----------
    population : array_like, shape (N, n)
        ``N - n_elite`` must be even and positive.

    Returns
    -------
    new_population : ndarray, shape (N, n)
    best : ndarray
        Best individual of the new population.
    best_value : float
        Its fitness.
    """
    rng = _rng(rng)
    pop = np.asarray(population, dtype=float)
    if pop.ndim != 2:
        raise InputError("population must be a 2-D array (individuals × variables)")
    n_pop = pop.shape[0]
    n_parents = n_pop - n_elite
    if n_elite < 0 or n_parents <= 0 or n_parents % 2:
        raise InputError("population size minus n_elite must be a positive even number")

    fitness = np.array([_evaluate(f, ind) for ind in pop])
    order = np.argsort(-fitness, kind="stable")           # best first
    ranked = pop[order]
    elite = ranked[:n_elite]
    selected = ranked[:n_parents]
    shuffled = selected[rng.permutation(n_parents)]
    pairs = shuffled.reshape(n_parents // 2, 2, -1)
    children = []
    for parent1, parent2 in pairs:
        for child in crossover(parent1, parent2, rng):
            children.append(mutate(child, rng, mutation_probability, mutation_size))
    new_population = np.vstack([elite, np.array(children)])

    new_fitness = np.array([_evaluate(f, ind) for ind in new_population])
    k = int(np.argmax(new_fitness))
    return new_population, new_population[k].copy(), float(new_fitness[k])


def genetic_algorithm(f: Objective, bounds, pop_size: int = 20, n_generations: int = 30,
                      seed=None, n_elite: int = 2, initial_population=None,
                      mutation_probability: float = 0.5,
                      mutation_size: float = 0.2) -> OptimizationResult:
    """Maximize ``f`` with the simple genetic algorithm (see :func:`genetic_step`).

    Parameters
    ----------
    bounds : sequence of (lower, upper)
        Box used to generate the random initial population.
    pop_size : int
        Number of individuals (``pop_size - n_elite`` must be even).
    n_generations : int
        Number of generations.
    seed : int or Generator, optional
    initial_population : array_like, optional
        Use this population instead of a random one.

    Returns
    -------
    OptimizationResult
        ``path`` = best individual of every generation;
        ``history['populations']`` = all generations (starting population first);
        ``history['best_values']`` = best fitness of every generation.

    Examples
    --------
    >>> res = genetic_algorithm(lambda p: -(p[0]-1)**2 - (p[1]+1)**2, [(-3, 3), (-3, 3)],
    ...                         n_generations=40, seed=0)
    >>> bool(abs(res.x[0] - 1) < 0.1 and abs(res.x[1] + 1) < 0.1)
    True
    """
    rng = _rng(seed)
    if initial_population is None:
        b = check_bounds(bounds)
        pop = rng.uniform(b[:, 0], b[:, 1], size=(int(pop_size), b.shape[0]))
    else:
        pop = np.asarray(initial_population, dtype=float)
    populations, best_points, best_values = [pop.copy()], [], []
    for _ in range(int(n_generations)):
        pop, best, best_value = genetic_step(f, pop, rng, n_elite, mutation_probability,
                                             mutation_size)
        populations.append(pop.copy())
        best_points.append(best)
        best_values.append(best_value)
    if not best_points:
        raise InputError("n_generations must be at least 1")
    return OptimizationResult(x=best_points[-1], fx=best_values[-1], path=np.array(best_points),
                              n_iter=int(n_generations), n_eval=-1, converged=True,
                              message=f"{n_generations} generations evolved",
                              history={"populations": populations,
                                       "best_values": np.array(best_values)})


# ---------------------------------------------------------------------------
# Gradient methods
# ---------------------------------------------------------------------------

def gradient(f: Objective, p, delta: float = 1e-3) -> np.ndarray:
    r"""Central finite-difference approximation of the gradient :math:`\nabla f(p)`.

    .. math::
        \frac{\partial f}{\partial x_k} \approx
        \frac{f(\mathbf p + \Delta\,\mathbf e_k) - f(\mathbf p - \Delta\,\mathbf e_k)}{2\Delta}

    Parameters
    ----------
    f : callable
        Objective ``f(p)``.
    p : array_like
        Point at which the gradient is evaluated.
    delta : float
        Finite-difference step.

    Returns
    -------
    ndarray
        Gradient vector (same length as ``p``).

    Examples
    --------
    >>> gradient(lambda p: p[0]**2 + 3*p[1], [1.0, 2.0]).round(6)
    array([2., 3.])
    """
    check_positive(delta, "delta")
    p = as_point(p)
    grad = np.empty_like(p)
    for k in range(p.size):
        e_k = np.zeros_like(p)
        e_k[k] = delta
        grad[k] = (_evaluate(f, p + e_k) - _evaluate(f, p - e_k)) / (2 * delta)
    return grad


def univariate_step(f: Objective, p, delta: float = 1e-3):
    """One cycle of the naive univariate search (one variable at a time).

    For each coordinate in turn, the other coordinates are frozen and **one**
    modified-secant step (:func:`mod_secant_step`) is taken along that
    coordinate.  This is *not* a gradient method yet; it is the motivating
    example of the lecture.

    Returns
    -------
    points : ndarray, shape (n, n)
        The point after each 1-D move (``Sow`` in the original code); the last
        row is the result of the cycle.
    """
    p = as_point(p).copy()
    points = []
    for k in range(p.size):
        def g(t, k=k, base=p.copy()):
            q = base.copy()
            q[k] = t
            return f(q)
        p[k] = mod_secant_step(g, p[k], delta)
        points.append(p.copy())
    return np.array(points)


def univariate_search(f: Objective, p0, delta: float = 1e-3, n_iter: int = 5) -> OptimizationResult:
    """Repeat :func:`univariate_step` ``n_iter`` times.

    ``path`` contains the starting point followed by the point after every
    single 1-D move (so it zig-zags parallel to the axes).
    """
    p = as_point(p0)
    path = [p.copy()]
    for _ in range(int(n_iter)):
        moves = univariate_step(f, p, delta)
        path.extend(moves)
        p = moves[-1]
    return OptimizationResult(x=p, fx=_evaluate(f, p), path=np.array(path), n_iter=int(n_iter),
                              message=f"{n_iter} univariate cycles performed")


def point_along(p, direction, h: float) -> np.ndarray:
    r"""Point reached by moving a distance ``h`` along ``direction`` from ``p``.

    .. math:: x = x_0 + \frac{\partial f}{\partial x} h,\qquad
              y = y_0 + \frac{\partial f}{\partial y} h

    (``xyFromh`` in the original slides; the gradient is used as direction.)
    """
    return as_point(p) + float(h) * as_point(direction, name="direction")


def line_function(f: Objective, p, direction) -> Callable[[float], float]:
    r"""Return the 1-D function :math:`g(h) = f(\mathbf p + h\,\nabla f)`.

    ``g`` is the intersection of the surface with the vertical plane that
    contains ``p`` and the search ``direction`` (``gradDirFunction``).
    """
    p = as_point(p)
    d = as_point(direction, name="direction")
    return lambda h: f(point_along(p, d, h))


def steepest_ascent_step(f: Objective, p, delta: float = 1e-3, n_line: int = 5):
    r"""One iteration of the steepest-ascent method.

    1. compute the gradient :math:`\nabla f(\mathbf p)` (:func:`gradient`);
    2. build :math:`g(h) = f(\mathbf p + h\,\nabla f)` (:func:`line_function`);
    3. maximize :math:`g` with ``n_line`` modified-secant steps from
       :math:`h = 0`, giving :math:`h^*`;
    4. move to :math:`\mathbf p + h^*\,\nabla f`.

    Returns
    -------
    new_point : ndarray
    grad : ndarray
        Gradient at the old point.
    h_star : float
        Optimal step along the gradient.
    """
    p = as_point(p)
    grad = gradient(f, p, delta)
    if np.allclose(grad, 0.0, atol=1e-15):
        return p.copy(), grad, 0.0
    g = line_function(f, p, grad)
    try:
        h_star = mod_secant_optimize(g, 0.0, delta, n_line)
    except NumericalError:
        # Near the optimum |grad f| is tiny, so a step Δ in h moves the point by only
        # Δ·|grad f| and g''(h) is lost in round-off.  Retry with a step that moves
        # the point by about Δ in the (x, y) plane.
        h_star = mod_secant_optimize(g, 0.0, delta / np.linalg.norm(grad), n_line)
    return point_along(p, grad, h_star), grad, h_star


def steepest_ascent(f: Objective, p0, delta: float = 1e-3, n_iter: int = 6,
                    n_line: int = 5, tol: float | None = None,
                    raise_on_failure: bool = False) -> OptimizationResult:
    r"""Maximize ``f`` with the steepest-ascent (optimal gradient) method.

    Parameters
    ----------
    f : callable
        Objective ``f(p)`` to maximize.
    p0 : array_like
        Starting point.
    delta : float
        Finite-difference step used for the gradient and the line search.
    n_iter : int
        Number of iterations (maximum number if ``tol`` is given).
    n_line : int
        Modified-secant steps used to locate :math:`h^*` on each line.
    tol : float, optional
        If given, stop as soon as the gradient norm is below ``tol``.
    raise_on_failure : bool
        If ``True`` and ``tol`` is not reached, raise :class:`ConvergenceError`;
        otherwise return a result with ``converged=False`` and a warning.

    Returns
    -------
    OptimizationResult
        ``history['gradients']`` – gradient at each visited point;
        ``history['h']`` – optimal step lengths :math:`h^*`.

    Assumptions / limitations
    -------------------------
    ``f`` should be smooth.  The attainable accuracy is limited by the
    finite-difference gradient (truncation error :math:`\sim f'''\Delta^2/6`), so
    ``tol`` must not be smaller than that.  The 1-D line search finds a *stationary* point of
    :math:`g(h)`, which may be a minimum if the start is poor; successive steps
    are perpendicular, which makes the method zig-zag in narrow valleys.

    Examples
    --------
    >>> f = lambda p: -p[0]**4 + 2*p[0]**2 - p[1]**4 + 2*(p[1] + 0.5)**2 + p[0] + p[1] - 1
    >>> steepest_ascent(f, [0.7, 0.8]).x.round(5)
    array([1.10715, 1.26254])
    """
    p = as_point(p0)
    path, grads, hs = [p.copy()], [], []
    converged = tol is None
    message = f"{n_iter} iterations performed"
    for i in range(int(n_iter)):
        if tol is not None:
            g_now = gradient(f, p, delta)
            if np.linalg.norm(g_now) < tol:
                converged, message = True, f"|grad f| < {tol} after {i} iterations"
                break
        p, grad, h_star = steepest_ascent_step(f, p, delta, n_line)
        check_finite(p, "steepest-ascent iterate")
        path.append(p.copy())
        grads.append(grad)
        hs.append(h_star)
    else:
        if tol is not None:
            g_now = gradient(f, p, delta)
            converged = bool(np.linalg.norm(g_now) < tol)
            message = (f"|grad f| < {tol} after {n_iter} iterations" if converged else
                       f"tolerance {tol} not reached in {n_iter} iterations "
                       f"(|grad f| = {np.linalg.norm(g_now):.3g})")
    result = OptimizationResult(x=p, fx=_evaluate(f, p), path=np.array(path), n_iter=len(hs),
                                converged=converged, message=message,
                                history={"gradients": np.array(grads), "h": np.array(hs)})
    if not converged:
        if raise_on_failure:
            raise ConvergenceError(message, result)
        warnings.warn(message, RuntimeWarning, stacklevel=2)
    return result


# ---------------------------------------------------------------------------
# One-dimensional optimization: golden-section search, Newton (Lecture 11)
# ---------------------------------------------------------------------------

#: The golden ratio :math:`R = (\sqrt5 - 1)/2 \approx 0.618`.
GOLDEN_R = (math.sqrt(5) - 1) / 2


class GoldenState(NamedTuple):
    """Golden-section bracket: the four points (in increasing order) and their function values."""
    xl: float
    fl: float
    x2: float
    f2: float
    x1: float
    f1: float
    xu: float
    fu: float
    d: float

    @property
    def best(self):
        """The better interior point ``(x, f(x))``."""
        return (self.x2, self.f2) if self.f2 > self.f1 else (self.x1, self.f1)


def golden_section_init(f: Callable[[float], float], xl: float, xu: float) -> GoldenState:
    r"""Initial golden-section bracket with :math:`d = R(x_u - x_l)`, :math:`x_1 = x_l + d`,
    :math:`x_2 = x_u - d`.

    Examples
    --------
    >>> s = golden_section_init(lambda x: 2*math.sin(x) - x**2/10, 0.5, 4.0)
    >>> round(s.x2, 6), round(s.x1, 6), round(s.f2, 6), round(s.f1, 6)
    (1.836881, 2.663119, 1.592202, 0.211629)
    """
    if not xl < xu:
        raise InputError("xl must be smaller than xu")
    d = GOLDEN_R * (xu - xl)
    x1, x2 = xl + d, xu - d
    return GoldenState(float(xl), float(f(xl)), x2, float(f(x2)), x1, float(f(x1)), float(xu), float(f(xu)), d)


def golden_section_step(f: Callable[[float], float], s: GoldenState) -> GoldenState:
    r"""One golden-section iteration for a **maximum** (one new function evaluation).

    If :math:`f(x_2) > f(x_1)` the part :math:`[x_1, x_u]` is discarded (:math:`x_1` becomes
    :math:`x_u`, the old :math:`x_2` becomes the new :math:`x_1`); otherwise :math:`[x_l, x_2]` is
    discarded (:math:`x_2` becomes :math:`x_l`, the old :math:`x_1` becomes the new :math:`x_2`).

    Examples
    --------
    >>> f = lambda x: 2*math.sin(x) - x**2/10
    >>> s = golden_section_step(f, golden_section_init(f, 0.5, 4.0))
    >>> round(s.xl, 6), round(s.x2, 6), round(s.x1, 6), round(s.xu, 6)
    (0.5, 1.326238, 1.836881, 2.663119)
    """
    if s.f2 > s.f1:
        d = GOLDEN_R * (s.x1 - s.xl)
        x2 = s.x1 - d
        return GoldenState(s.xl, s.fl, x2, float(f(x2)), s.x2, s.f2, s.x1, s.f1, d)
    d = GOLDEN_R * (s.xu - s.x2)
    x1 = s.x2 + d
    return GoldenState(s.x2, s.f2, s.x1, s.f1, x1, float(f(x1)), s.xu, s.fu, d)


def golden_section_error(s: GoldenState) -> float:
    r"""Approximate relative error :math:`\varepsilon_a = (1 - R)\left|\dfrac{x_u - x_l}{x_{opt}}\right|`,
    :math:`x_{opt}` being the best interior point."""
    xopt = s.best[0]
    return (1 - GOLDEN_R) * abs((s.xu - s.xl) / xopt) if xopt != 0 else math.inf


def golden_section(f: Callable[[float], float], xl: float, xu: float, es: float = 1e-4,
                   max_iter: int = 100, maximize: bool = True) -> OptimizationResult:
    r"""Golden-section search for the maximum (or minimum) of a unimodal function on ``[xl, xu]``.

    ``history['states']`` holds all states; ``path`` the best point of each iteration.

    Examples
    --------
    >>> r = golden_section(lambda x: 2*math.sin(x) - x**2/10, 0, 4, es=1e-8)
    >>> round(r.x, 5), round(r.fx, 5)
    (1.42755, 1.77573)
    """
    g = f if maximize else (lambda x: -f(x))
    state = golden_section_init(g, xl, xu)
    states = [state]
    for k in range(int(max_iter)):
        state = golden_section_step(g, state)
        states.append(state)
        if golden_section_error(state) < es:
            break
    best = [s.best for s in states]
    x, gx = best[-1]
    return OptimizationResult(x=x, fx=gx if maximize else -gx, path=np.array([b[0] for b in best]),
                              n_iter=len(states) - 1, n_eval=len(states) + 3,
                              converged=golden_section_error(state) < es,
                              message=f"golden-section search: {len(states) - 1} iterations",
                              history={"states": states, "errors": [golden_section_error(s) for s in states]})


def newton_opt_step(df: Callable[[float], float], d2f: Callable[[float], float], x: float) -> float:
    r"""Newton's method for an optimum: :math:`x_{i+1} = x_i - f'(x_i)/f''(x_i)`.

    Examples
    --------
    >>> round(newton_opt_step(lambda x: 2*math.cos(x) - x/5, lambda x: -2*math.sin(x) - 0.2, 2.5), 6)
    0.995082
    """
    d2 = float(d2f(x))
    if d2 == 0:
        raise NumericalError(f"f''(x) = 0 at x = {x}")
    return x - float(df(x)) / d2


def newton_optimize(df, d2f, x0: float, n_iter: int = 5):
    """Iterates of Newton's method for an optimum (list starting with ``x0``)."""
    xs = [float(x0)]
    for _ in range(int(n_iter)):
        xs.append(newton_opt_step(df, d2f, xs[-1]))
    return xs


# ---------------------------------------------------------------------------
# Constrained optimization with penalty functions (Lecture 13)
# ---------------------------------------------------------------------------

def chain_points(angles, length: float = 1.0) -> np.ndarray:
    """Vertices of a chain of equal segments with the given direction angles (starts at the origin).

    Examples
    --------
    >>> chain_points([0, math.pi / 2]).round(12).tolist()
    [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0]]
    """
    a = np.asarray(angles, dtype=float)
    steps = length * np.column_stack([np.cos(a), np.sin(a)])
    return np.vstack([[0.0, 0.0], np.cumsum(steps, axis=0)])


def polygon_area(points) -> float:
    """Area of a simple polygon (shoelace formula; vertices in order, closed automatically).

    Examples
    --------
    >>> polygon_area([[0, 0], [1, 0], [1, 1], [0, 1]])
    1.0
    """
    p = np.asarray(points, dtype=float)
    x, y = p[:, 0], p[:, 1]
    return float(abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))) / 2)


def _self_intersecting(p) -> bool:
    n = len(p)
    segs = [(p[i], p[(i + 1) % n]) for i in range(n)]

    def cross(o, a, b):
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])

    for i in range(n):
        for j in range(i + 2, n):
            if i == 0 and j == n - 1:
                continue
            a, b = segs[i]
            c, d = segs[j]
            if (cross(a, b, c) * cross(a, b, d) < 0) and (cross(c, d, a) * cross(c, d, b) < 0):
                return True
    return False


def chain_area_fitness(angles, k: float = 3.0, length: float = 1.0) -> float:
    r"""Fitness of a closed chain: polygon area minus the penalty :math:`k\,|l_n - l|`.

    The ``n - 1`` angles fix ``n - 1`` segments; the closing segment :math:`l_n` (back to the
    origin) generally has the wrong length – the penalty discourages this. Self-intersecting
    polygons get a very low fitness.
    """
    p = chain_points(angles, length)
    closing = float(np.hypot(*p[-1]))
    if _self_intersecting(p):
        return -100.0
    return polygon_area(p) - k * abs(closing - length)


def regular_polygon_area(n: int, side: float = 1.0) -> float:
    r"""Area of the regular n-gon with the given side: :math:`\dfrac{n s^2}{4\tan(\pi/n)}`.

    Examples
    --------
    >>> round(regular_polygon_area(15), 6)
    17.642363
    """
    return n * side ** 2 / (4 * math.tan(math.pi / n))
