"""Build and verify the interactive multiple-choice tests.

* reads the editable question banks ``test-banks/*.yml``;
* expands parameterized questions with the generators in ``tools/test_generators.py``
  (answers computed by the shared library ``numtech``);
* checks every question: one and only one correct option, unique options,
  feedback for every option, an explanation, existing images, valid includes,
  and evaluates the optional ``verify:`` expressions against the answer key;
* draws the figures used by graph-interpretation questions;
* writes ``<out>/banks/<id>.json`` and ``<out>/banks/index.json`` for the
  browser quiz engine (``site/tests/quiz-core.js``).

Usage:  python tools/build_tests.py <output-dir>      (default: _site/tests)
Exit status 1 if any check fails.
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
import yaml
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))

from numtech import interpolation as I, optimization as O, plotting as P  # noqa: E402
from numtech import roots as R, accuracy as A, linalg as LA, regression as RG, odes as D  # noqa: E402
from numtech import splines as SPL, fourier as FO, integration as IN  # noqa: E402
from numtech.style import use_course_style  # noqa: E402
from test_generators import GENERATORS  # noqa: E402


class BankError(Exception):
    pass


# --------------------------------------------------------------------------- figures

def make_figures(img_dir: Path) -> None:
    """Figures for graph-interpretation questions (original, generated with numtech)."""
    img_dir.mkdir(parents=True, exist_ok=True)
    use_course_style(inject_css=False)

    f = lambda p: -p[0]**4 + 2*p[0]**2 - p[1]**4 + 2*(p[1] + 0.5)**2 + p[0] + p[1] - 1
    lim = ((0.3, 1.9), (0.3, 2.1))
    paths = {"A": O.univariate_search(f, [1.8, 0.8], 1e-3, 3).path,
             "B": O.steepest_ascent(f, [1.7, 0.5], 1e-3, 4).path,
             "C": O.random_search(f, [lim[0], lim[1]], [0.5, 0.5], 400, seed=3).path}
    fig, axes = plt.subplots(1, 3, figsize=(12, 4.2))
    for ax, (name, path) in zip(axes, paths.items()):
        P.plot_contour_path(f, path, *lim, ax=ax, arrows=True, levels=18)
        ax.set_title(f"Panel {name}")
        ax.get_legend().remove()
    fig.savefig(img_dir / "l1_paths.png")
    plt.close(fig)

    nodes = np.array([0.0, 1.0, 2.0, 3.0])
    xx = np.linspace(-0.2, 3.2, 300)
    fig, ax = plt.subplots(figsize=(6, 3.6))
    ax.plot(xx, I.lagrange_basis(nodes, 2, xx))
    ax.plot(nodes, [I.lagrange_basis(nodes, 2, t) for t in nodes], "o", color=P.COLORS["accent"], ms=9)
    ax.axhline(0, color="#999", lw=0.8)
    ax.set_xticks(nodes)
    ax.set_xlabel("$x$")
    fig.savefig(img_dir / "l2_basis.png")
    plt.close(fig)

    runge = lambda t: 1 / (1 + 16 * t**2)
    xs = np.linspace(-1, 1, 13)
    fig, ax = P.plot_interpolants(np.c_[xs, runge(xs)],
                                  {"$f_{12}(x)$": lambda t: I.newton_interp(xs, runge(xs), t)},
                                  true_f=runge, xlim=(-1, 1), true_label="$f(x)$")
    fig.savefig(img_dir / "l2_runge.png")
    plt.close(fig)

    # sanity checks behind the "correct" answers of the figure questions
    assert I.lagrange_basis(nodes, 2, 2.0) == 1.0
    assert np.max(np.abs(runge(xx / 3.2 * 1.0) - I.newton_interp(xs, runge(xs), xx / 3.2))) > 0.5
    b = paths["B"]
    d = np.diff(b, axis=0)
    assert all(abs(np.dot(u, v)) / np.linalg.norm(u) / np.linalg.norm(v) < 1e-2 for u, v in zip(d[:-1], d[1:]))
    a = np.diff(paths["A"], axis=0)
    assert np.all(np.isclose(a, 0, atol=1e-12).any(axis=1))   # univariate: axis-parallel moves


# --------------------------------------------------------------------------- checks

def check_variant(qid: str, v: dict, img_dir: Path) -> None:
    opts = v.get("options", [])
    if len(opts) < 3:
        raise BankError(f"{qid}: needs at least 3 options, has {len(opts)}")
    n_correct = sum(bool(o.get("correct")) for o in opts)
    if n_correct != 1:
        raise BankError(f"{qid}: exactly one correct option required, found {n_correct}")
    texts = [o["text"].strip() for o in opts]
    if len(set(texts)) != len(texts):
        raise BankError(f"{qid}: duplicate option texts {texts}")
    for o in opts:
        if not str(o.get("feedback", "")).strip():
            raise BankError(f"{qid}: option {o['text']!r} has no feedback")
    if not str(v.get("explanation", "")).strip():
        raise BankError(f"{qid}: explanation missing")
    if not str(v.get("prompt", "")).strip():
        raise BankError(f"{qid}: prompt missing")
    if v.get("image") and not (img_dir.parent / v["image"]).is_file():
        raise BankError(f"{qid}: image {v['image']} not found")


def verify_expression(qid: str, q: dict) -> None:
    expr = q.get("verify")
    if not expr:
        return
    value = eval(expr, {"I": I, "O": O, "R": R, "A": A, "LA": LA, "RG": RG, "D": D, "SPL": SPL,
                        "FO": FO, "IN": IN, "np": np, "math": math})  # trusted, repo-controlled
    correct = next(o["text"] for o in q["options"] if o.get("correct"))
    if f"{value}" != correct.strip() and not math.isclose(float(correct), float(value), rel_tol=1e-12):
        raise BankError(f"{qid}: verify gives {value}, answer key says {correct}")


def expand(bank: dict, img_dir: Path) -> dict:
    out = {k: bank.get(k) for k in ("id", "title", "lecture", "description",
                                     "questions_per_attempt", "pass_mark")}
    out["include"] = bank.get("include", [])
    out["questions"] = []
    ids = set()
    for q in bank.get("questions", []):
        qid = f"{bank['id']}/{q.get('id')}"
        if not q.get("id") or qid in ids:
            raise BankError(f"{qid}: missing or duplicate id")
        ids.add(qid)
        if "generator" in q:
            gen = GENERATORS.get(q["generator"])
            if gen is None:
                raise BankError(f"{qid}: unknown generator {q['generator']}")
            variants = []
            for k in range(int(q.get("variants", 5))):
                rng = np.random.default_rng(int(q.get("seed", 0)) * 1000 + k)
                v = gen(rng)
                check_variant(f"{qid}[{k}]", v, img_dir)
                variants.append(v)
        else:
            verify_expression(qid, q)
            v = {k: q[k] for k in ("prompt", "options", "explanation", "image") if k in q}
            v["options"] = [{"text": str(o["text"]), "correct": bool(o.get("correct", False)),
                             "feedback": o.get("feedback", "")} for o in q["options"]]
            check_variant(qid, v, img_dir)
            variants = [v]
        out["questions"].append({"id": q["id"], "topic": q.get("topic", ""), "variants": variants})
    return out


def main(out_dir: str = "_site/tests") -> int:
    out = Path(out_dir)
    img_dir = out / "img"
    banks_dir = out / "banks"
    banks_dir.mkdir(parents=True, exist_ok=True)
    make_figures(img_dir)
    built, errors = {}, []
    for path in sorted((ROOT / "test-banks").glob("*.yml")):
        try:
            bank = yaml.safe_load(path.read_text(encoding="utf-8"))
            built[bank["id"]] = expand(bank, img_dir)
        except (BankError, KeyError, AssertionError, ValueError) as exc:
            errors.append(f"{path.name}: {exc}")
    for bid, bank in built.items():
        for inc in bank["include"]:
            src = built.get(inc["bank"])
            if src is None:
                errors.append(f"{bid}: included bank {inc['bank']} does not exist")
            elif inc["count"] > len(src["questions"]):
                errors.append(f"{bid}: cannot draw {inc['count']} questions from {inc['bank']}")
        total = len(bank["questions"]) + sum(i["count"] for i in bank["include"])
        if bank["questions_per_attempt"] > total:
            errors.append(f"{bid}: questions_per_attempt > available questions ({total})")
    if errors:
        print("\n".join("✘ " + e for e in errors))
        return 1
    index = []
    for bid, bank in built.items():
        (banks_dir / f"{bid}.json").write_text(json.dumps(bank, ensure_ascii=False, indent=1),
                                               encoding="utf-8")
        nq = sum(len(q["variants"]) for q in bank["questions"])
        index.append({"id": bid, "title": bank["title"], "lecture": bank["lecture"],
                      "description": bank["description"],
                      "questions_per_attempt": bank["questions_per_attempt"]})
        print(f"✔ {bid}: {len(bank['questions'])} questions ({nq} variants)")
    index.sort(key=lambda b: (b["lecture"] is None, b["lecture"] or 0))
    (banks_dir / "index.json").write_text(json.dumps(index, ensure_ascii=False, indent=1),
                                          encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main(*sys.argv[1:]))
