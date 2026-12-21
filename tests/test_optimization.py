"""Checks against the numbers printed in the original Mathematica lecture."""
import numpy as np
import pytest

from numtech import optimization as O
from numtech.errors import ConvergenceError, InputError, NumericalError


def f(p):
    x, y = p[0], p[1]
    return -x**4 + 2 * x**2 - y**4 + 2 * (y + 0.5)**2 + x + y - 1


X_MAX = np.array([1.107159871688771, 1.2625511274075354])
F_MAX = 5.990948271227667


def test_true_maximum_value():
    assert f(X_MAX) == pytest.approx(F_MAX, abs=1e-12)


def test_gradient_matches_slide():
    np.testing.assert_allclose(O.gradient(f, [1.2, 1.5], 0.001),
                               [-1.112004799999955, -4.500005999999335], rtol=1e-12)


def test_univariate_matches_slide():
    np.testing.assert_allclose(O.univariate_step(f, [1.8, 0.8], 0.001),
                               [[1.3662842221005418, 0.8], [1.3662842221005418, 1.9282593870828675]],
                               rtol=1e-9)  # Mathematica expanded g symbolically: round-off differs
    res = O.univariate_search(f, [1.8, 0.8], 0.001, 5)
    np.testing.assert_allclose(res.path[1:7], [
        [1.3662842221005418, 0.8], [1.3662842221005418, 1.9282593870828675],
        [1.1632050583396076, 1.9282593870828675], [1.1632050583396076, 1.485958665380878],
        [1.1106850223873799, 1.485958665380878], [1.1106850223873799, 1.300128760851054]],
        rtol=1e-8)


def test_steepest_ascent_matches_slide():
    res = O.steepest_ascent(f, [0.7, 0.8], 0.001, 6)
    expected = [[0.7, 0.8], [0.9933743360307321, 1.3016848060623611],
                [1.0918892707902166, 1.2440741749348765], [1.103560737548125, 1.2640322527883046],
                [1.1068120828973556, 1.262130259513641], [1.1070780025827407, 1.2625850130963574],
                [1.1071516395719712, 1.2625413085294337]]
    np.testing.assert_allclose(res.path, expected, rtol=1e-10)
    np.testing.assert_allclose(res.history["gradients"][0], [2.427997199999865, 4.151996800000557],
                               rtol=1e-12)
    assert res.history["h"][0] == pytest.approx(0.1208297670321648, rel=1e-10)
    assert f(res.path[1]) == pytest.approx(5.916086103049566, rel=1e-12)


def test_successive_steepest_directions_are_perpendicular():
    res = O.steepest_ascent(f, [0.7, 0.8], 0.001, 4)
    g = res.history["gradients"]
    for a, b in zip(g[:-1], g[1:]):
        assert abs(np.dot(a, b)) / (np.linalg.norm(a) * np.linalg.norm(b)) < 1e-3


def test_steepest_ascent_tolerance_and_failure():
    res = O.steepest_ascent(f, [0.7, 0.8], n_iter=50, tol=1e-4)
    assert res.converged and np.allclose(res.x, X_MAX, atol=1e-5)
    # The central-difference gradient has a truncation error ~ f''' Δ²/6 ≈ 4e-6 (Δ = 1e-3),
    # so a tolerance below that cannot be met: the method must report non-convergence.
    with pytest.warns(RuntimeWarning):
        assert not O.steepest_ascent(f, [0.7, 0.8], n_iter=40, tol=1e-7).converged
    with pytest.raises(ConvergenceError):
        O.steepest_ascent(f, [0.7, 0.8], n_iter=1, tol=1e-12, raise_on_failure=True)
    with pytest.warns(RuntimeWarning):
        r = O.steepest_ascent(f, [0.7, 0.8], n_iter=1, tol=1e-12)
    assert not r.converged


def test_line_search_example():
    gr = O.gradient(f, [0.7, 0.8], 0.001)
    g = O.line_function(f, [0.7, 0.8], gr)
    # Expanded g(h) from the slide: 4.2103 + 23.134 h - 37.26 h^2 - 269.12 h^3 - 331.94 h^4
    for hh in (0.0, 0.05, 0.1):
        expected = 4.2103 + 23.134267915201985 * hh - 37.261362645090124 * hh**2 \
            - 269.122782051851 * hh**3 - 331.9388246243591 * hh**4
        assert g(hh) == pytest.approx(expected, rel=1e-10)


def test_random_search_improves_and_is_reproducible():
    r1 = O.random_search(f, [(-2, 2), (-2, 2)], [0, 0], 20000, seed=3)
    r2 = O.random_search(f, [(-2, 2), (-2, 2)], [0, 0], 20000, seed=3)
    np.testing.assert_array_equal(r1.path, r2.path)
    assert np.all(np.diff([f(p) for p in r1.path]) >= 0)
    assert F_MAX - r1.fx < 0.01


def test_genetic_algorithm_converges_and_keeps_elite():
    res = O.genetic_algorithm(f, [(-2, 2), (-2, 2)], 20, 30, seed=0)
    assert F_MAX - res.fx < 0.02
    assert np.all(np.diff(res.history["best_values"]) >= -1e-12)  # elitism: never worse
    assert len(res.history["populations"]) == 31


def test_crossover_children_between_parents():
    kids = O.crossover([0, 1], [2, 3], rng=1)
    assert kids.shape == (2, 2)
    assert np.all((kids[:, 0] >= 0) & (kids[:, 0] <= 2) & (kids[:, 1] >= 1) & (kids[:, 1] <= 3))


def test_invalid_inputs():
    with pytest.raises(InputError):
        O.random_search(f, [(2, -2), (-2, 2)], [0, 0])
    with pytest.raises(InputError):
        O.genetic_step(f, np.zeros((5, 2)))
    with pytest.raises(InputError):
        O.gradient(f, [0, 0], delta=-1)
    with pytest.raises(NumericalError):
        O.mod_secant_step(lambda t: 5.0, 1.0)            # g'' = 0
    with pytest.raises(NumericalError):
        O.gradient(lambda p: np.log(p[0]), [-1.0, 0.0])  # nan
