import pytest

from numtech.exercises import check_numeric, parse_number
from numtech import style


@pytest.mark.parametrize("text,value", [("0.5", 0.5), ("-1.2e-3", -1.2e-3), ("3/4", 0.75),
                                        ("48.3%", 0.483), ("1,5", 1.5), (" 2 ", 2.0)])
def test_parse_number(text, value):
    assert parse_number(text) == pytest.approx(value)


@pytest.mark.parametrize("bad", ["", "abc", "inf", "1/0x"])
def test_parse_number_rejects(bad):
    with pytest.raises((ValueError, ZeroDivisionError)):
        parse_number(bad)


def test_check_numeric():
    assert check_numeric(0.566, 0.5658443, rtol=1e-3)[0]
    assert not check_numeric(0.57, 0.5658443, rtol=1e-3)[0]
    assert check_numeric(1e-9, 0.0, rtol=None, atol=1e-6)[0]
    assert "sign" in check_numeric(-0.5658, 0.5658443, rtol=1e-3)[1]
    assert "power of ten" in check_numeric(56.58443, 0.5658443, rtol=1e-3)[1]
    with pytest.raises(ValueError):
        check_numeric(1, 1, rtol=None, atol=None)


def test_style_files_exist():
    assert style.mpl_style_files(12)
    css = style.css_text(12)
    assert "--nt-primary" in css and "Lecture 12" in css
    assert "Lecture 14" in style.css_text(14)
