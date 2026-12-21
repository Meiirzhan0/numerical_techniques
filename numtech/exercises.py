"""Building blocks for interactive exercises (answer checking, hints, solutions).

Typical use in an exercise notebook::

    from numtech.exercises import answer_box, hints, reveal
    answer_box(0.5658443, rtol=1e-4, label="f₂(2) =")
    hints("Compute b₀, b₁, b₂ first.", "b₂ is a second divided difference.")
    reveal("Solution", show_solution)          # show_solution() prints the worked steps

All checking logic is in :func:`check_numeric`, which is a pure function and is
unit-tested; the widgets only wrap it.
"""
from __future__ import annotations

import math
import os
from typing import Callable, Sequence

import numpy as np
import ipywidgets as W
from IPython.display import Markdown, display

__all__ = ["check_numeric", "parse_number", "answer_box", "hints", "reveal",
           "parametric_exercise"]


def parse_number(text: str) -> float:
    """Parse a student's answer: accepts ``0.5``, ``-1.2e-3``, ``3/4``, ``48.3%``, ``1,5``."""
    s = str(text).strip().replace(" ", "")
    if not s:
        raise ValueError("empty answer")
    pct = s.endswith("%")
    if pct:
        s = s[:-1]
    if s.count(",") == 1 and "." not in s:
        s = s.replace(",", ".")
    if "/" in s:
        num, den = s.split("/", 1)
        value = float(num) / float(den)
    else:
        value = float(s)
    if not math.isfinite(value):
        raise ValueError("answer must be a finite number")
    return value / 100 if pct else value


def check_numeric(value: float, reference: float, rtol: float | None = 1e-3,
                  atol: float | None = None):
    """Compare a numerical answer with the reference value.

    The answer is accepted if ``|value - reference| <= atol`` (when ``atol`` is
    given) **or** ``|value - reference| <= rtol * |reference|`` (when ``rtol`` is
    given).

    Returns
    -------
    (bool, str)
        Whether the answer is accepted and a feedback message.

    Examples
    --------
    >>> check_numeric(0.566, 0.5658443, rtol=1e-3)[0]
    True
    >>> check_numeric(0.57, 0.5658443, rtol=1e-3)[0]
    False
    """
    if rtol is None and atol is None:
        raise ValueError("give rtol and/or atol")
    err = abs(value - reference)
    ok = (atol is not None and err <= atol) or (rtol is not None and err <= rtol * abs(reference))
    if ok:
        return True, "✔ Correct!"
    if reference != 0 and abs(value + reference) <= max(atol or 0, (rtol or 0) * abs(reference)):
        return False, "✘ Check the sign."
    if reference != 0 and value != 0:
        ratio = abs(value / reference)
        for factor in (10, 100, 1000):
            if abs(ratio * factor - 1) < 0.01 or abs(ratio / factor - 1) < 0.01:
                return False, "✘ Off by a power of ten – check units or percent vs fraction."
    rel = err / abs(reference) if reference else err
    if rel < 0.05:
        return False, "✘ Close, but not accurate enough – keep more digits."
    return False, "✘ Not correct – try again or open a hint."


def answer_box(reference: float, rtol: float | None = 1e-3, atol: float | None = None,
               label: str = "Your answer:", unit: str = "", show: bool = True):
    """Text box + *Check* button giving automatic feedback.

    Parameters
    ----------
    reference : float
        Correct value (computed with the shared library, never typed in).
    rtol, atol : float, optional
        Relative / absolute tolerance.
    label, unit : str
        Text displayed before / after the input box.
    """
    box = W.Text(placeholder="type a number", layout=W.Layout(width="180px"))
    btn = W.Button(description="Check", button_style="primary", layout=W.Layout(width="90px"))
    fb = W.HTML()
    tries = {"n": 0}

    def on_click(_):
        tries["n"] += 1
        try:
            ok, msg = check_numeric(parse_number(box.value), float(reference), rtol, atol)
        except ValueError as exc:
            ok, msg = False, f"✘ {exc}"
        cls = "nt-feedback-ok" if ok else "nt-feedback-bad"
        fb.value = f"<span class='{cls}'>{msg}</span> <small>(attempt {tries['n']})</small>"

    btn.on_click(on_click)
    widget = W.HBox([W.HTMLMath(label), box, W.HTMLMath(unit), btn, fb])
    if show:
        display(widget)
    return widget


def hints(*texts: str, show: bool = True):
    """Collapsible hints, revealed one by one (``Hint 1``, ``Hint 2`` ...)."""
    acc = W.Accordion(children=[W.HTMLMath(t) for t in texts])
    for k in range(len(texts)):
        acc.set_title(k, f"💡 Hint {k + 1}")
    acc.selected_index = None
    if show:
        display(acc)
    return acc


def reveal(title: str, content: str | Callable[[], None], show: bool = True):
    """Button that reveals a solution.

    ``content`` is either Markdown text or a function that displays/prints
    the worked solution when called (so the solution is *computed*, not typed).
    """
    btn = W.ToggleButton(value=False, description=title, icon="eye",
                         layout=W.Layout(width="220px"))
    out = W.Output()

    def toggle(change):
        out.clear_output()
        if change["new"]:
            with out:
                if callable(content):
                    content()
                else:
                    display(Markdown(content))

    btn.observe(toggle, names="value")
    if os.environ.get("NUMTECH_REVEAL_ALL"):      # used by the automated tests of the solutions
        btn.value = True
    widget = W.VBox([btn, out])
    if show:
        display(widget)
    return widget


def parametric_exercise(make: Callable[[np.random.Generator], dict],
                        render: Callable[[dict], None], seed: int = 1):
    """Exercise with random numerical data and automatically computed answers.

    ``make(rng)`` returns a dict with the data *and* the reference answers
    (computed with :mod:`numtech`); ``render(params)`` displays the statement
    and the answer boxes.  A *New numbers* button draws a new variant.
    """
    seed_box = W.BoundedIntText(value=seed, min=0, max=10**6, description="variant",
                                layout=W.Layout(width="180px"))
    new_btn = W.Button(description="New numbers", icon="refresh")
    out = W.Output()

    def draw(*_):
        out.clear_output()
        with out:
            render(make(np.random.default_rng(seed_box.value)))

    def new(_):
        seed_box.value = int(np.random.default_rng().integers(0, 10**6))

    new_btn.on_click(new)
    seed_box.observe(draw, names="value")
    draw()
    display(W.VBox([W.HBox([seed_box, new_btn]), out]))
