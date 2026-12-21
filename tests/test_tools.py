"""The no-code calculators work for every method (run headless)."""
import matplotlib
matplotlib.use("Agg")
import numpy as np
import pytest

from numtech import tools


def _text(capsys):
    # outside a Jupyter kernel the Output widget passes prints through to stdout
    return capsys.readouterr().out


def test_parsers():
    np.testing.assert_allclose(tools.parse_numbers("1, 4; 6 5"), [1, 4, 6, 5])
    expr, f = tools.parse_function_xy("-x^4 + 2x^2 + 3xy")
    assert f(np.array([1.0, 2.0])) == pytest.approx(-1 + 2 + 6)
    with pytest.raises(ValueError):
        tools.parse_function_xy("x + z")


@pytest.mark.parametrize("method", ["steepest ascent", "univariate search", "random search",
                                    "genetic algorithm"])
@pytest.mark.parametrize("goal", ["maximize", "minimize"])
def test_optimization_calculator(method, goal, capsys):
    ui = tools.optimization_calculator()
    ui.method.value, ui.goal.value = method, goal
    capsys.readouterr()
    ui.run()
    text = _text(capsys)
    assert "Result" in text and "⚠" not in text


def test_optimization_calculator_reports_bad_input(capsys):
    ui = tools.optimization_calculator()
    ui.expr.value = "x + q"
    capsys.readouterr()
    ui.run()
    assert "⚠" in _text(capsys)


@pytest.mark.parametrize("method", ["Newton", "Lagrange"])
def test_interpolation_calculator(method, capsys):
    ui = tools.interpolation_calculator()
    ui.method.value = method
    ui.order.value = 2
    capsys.readouterr()
    ui.run()
    assert "⚠" not in _text(capsys)
