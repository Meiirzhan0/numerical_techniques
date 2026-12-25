"""Checks against the numbers printed in the lecture slides."""
import math
import numpy as np
import pytest
import sympy as sp

from numtech import interpolation as I
from numtech import symbolic as S
from numtech.errors import InputError, NumericalError

LN = np.log
XS = [1.0, 4.0, 6.0, 5.0]
YS = LN(XS)


def test_linear_examples():
    v = I.linear_interp((1.0, 0.0), (6.0, LN(6.0)), 2.0)
    assert I.relative_error(LN(2.0), v) == pytest.approx(0.483, abs=5e-4)
    v = I.linear_interp((1.0, 0.0), (4.0, LN(4.0)), 2.0)
    assert v == pytest.approx(0.46209812037329684, rel=1e-14)
    assert I.relative_error(LN(2.0), v) == pytest.approx(0.333, abs=5e-4)


def test_quadratic_example():
    b = I.quadratic_coeffs((1.0, 0.0), (4.0, LN(4.0)), (6.0, LN(6.0)))
    np.testing.assert_allclose(b, [0.0, 0.46209812037329684, -0.05187311326384293], rtol=1e-14)
    v = I.quadratic_interp((1.0, 0.0), (4.0, LN(4.0)), (6.0, LN(6.0)), 2.0)
    assert v == pytest.approx(0.5658443469009827, rel=1e-14)
    assert I.relative_error(LN(2.0), v) == pytest.approx(0.1836591668108979, rel=1e-12)


def test_cubic_newton_example():
    b = I.newton_coefficients(XS, YS)
    np.testing.assert_allclose(b, [0, 0.46209812037329684, -0.05187311326384293,
                                   0.007865529000928854], rtol=1e-12, atol=1e-15)
    np.testing.assert_allclose(I.newton_to_monomial(XS, b),
                               [-0.8583632694509611, 0.9888916727240924, -0.13839393227406033,
                                0.007865529000928854], rtol=1e-12)
    v = I.newton_interp(XS, YS, 2.0)
    assert v == pytest.approx(0.6287685789084135, rel=1e-13)
    assert I.relative_error(LN(2.0), v) == pytest.approx(0.09287868934203089, rel=1e-11)


def test_error_estimate_example():
    assert I.newton_error_estimate(XS, YS, 2.0, 2) == pytest.approx(0.06292423200743083, rel=1e-12)


def test_lagrange_equals_newton():
    for order in range(4):
        assert I.lagrange_interp(XS, YS, 2.0, order) == pytest.approx(
            I.newton_interp(XS, YS, 2.0, order), rel=1e-12, abs=1e-15)
    xx = np.linspace(0, 7, 15)
    np.testing.assert_allclose(I.lagrange_interp(XS, YS, xx), I.newton_interp(XS, YS, xx),
                               rtol=1e-10, atol=1e-12)


def test_example6_expanded():
    d = np.array([[1., 3.], [2., 5.], [5., 3.14], [6., 7.], [4., 4.]])
    a = I.newton_to_monomial(d[:, 0], I.newton_coefficients(d[:, 0], d[:, 1]))
    np.testing.assert_allclose(a, [1.44, 0.10666666666666558, 2.246666666666667,
                                   -0.8816666666666668, 0.08833333333333333], rtol=1e-10)
    np.testing.assert_allclose(I.newton_interp(d[:, 0], d[:, 1], d[:, 0]), d[:, 1], atol=1e-12)


def test_lagrange_basis_kronecker():
    xs = [0.0, 1.0, 3.0, 4.5]
    for i in range(4):
        np.testing.assert_allclose([I.lagrange_basis(xs, i, t) for t in xs], np.eye(4)[i],
                                   atol=1e-14)


def test_invalid_inputs():
    with pytest.raises(InputError):
        I.newton_coefficients([1, 1, 2], [0, 1, 2])
    with pytest.raises(InputError):
        I.newton_interp([1, 2], [1, 2, 3], 0.5)
    with pytest.raises(InputError):
        I.newton_error_estimate([1, 2, 3], [1, 2, 3], 1.5, 2)
    with pytest.raises(NumericalError):
        I.relative_error(0.0, 1.0)


# ----------------------------- symbolic ------------------------------------

def test_symbolic_identity_newton_lagrange():
    for n in range(1, 4):
        xs, fs = S.node_symbols(n)
        assert sp.simplify(S.newton_poly(xs, fs) - S.lagrange_poly(xs, fs)) == 0


def test_symbolic_numbers_match_numeric():
    value = S.newton_poly(XS[:4], YS[:4]).subs(S.x, 2.0)
    assert math.isclose(float(value), I.newton_interp(XS[:4], YS[:4], 2.0), rel_tol=1e-12)
    est = S.error_estimate(XS[:4], YS[:4]).subs(S.x, 2)
    assert math.isclose(float(est), 0.062871, rel_tol=1e-3)


def test_symbolic_lagrange_terms_kronecker():
    for n in (1, 2, 3):
        xs, fs = S.node_symbols(n)
        for i in range(n + 1):
            for j in range(n + 1):
                term = (S.lagrange_basis(xs, i) * fs[i]).subs(S.x, xs[j])
                assert sp.simplify(term - (fs[i] if i == j else 0)) == 0


def test_symbolic_stationary_points():
    x, y = sp.symbols("x y")
    expr = -x**4 + 2 * x**2 - y**4 + 2 * (y + sp.Rational(1, 2))**2 + x + y - 1
    maxima = [s for s in S.stationary_points(expr, [x, y]) if s[2] == "maximum"]
    best = max(maxima, key=lambda s: s[1])
    assert float(best[1]) == pytest.approx(5.990948271227667, rel=1e-12)
