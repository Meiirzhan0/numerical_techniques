"""Build the static course website (GitHub Pages) from course.yml.

    python tools/build_site.py [--out _site] [--stage _build/content] [--wheels lite/pypi]

Steps
1. stage the JupyterLite contents: copy content/ and add the slideshow stylesheets
   (rise.css + <lecture>.css generated from numtech/styles);
2. render the pages (home, lectures, library index, tests, exercises, quiz page)
   with site/templates/layout.html;
3. generate the browsable function index of the numtech library (+ highlighted
   source pages with line anchors);
4. copy assets, the library wheel and a zip of all notebooks for download.

The JupyterLite app itself is built afterwards with
    jupyter lite build --lite-dir lite --contents _build/content --output-dir _site/lite
and the tests with  python tools/build_tests.py _site/tests
"""
from __future__ import annotations

import argparse
import html
import importlib
import re
import inspect
import json
import os
import shutil
import sys
import zipfile
from pathlib import Path

import nbformat
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

MODULES = ["odes", "accuracy", "roots", "linalg", "optimization", "regression", "interpolation",
           "splines", "fourier", "integration", "symbolic", "plotting", "widgets", "tools", "exercises", "style",
           "errors"]
CURVEFIT_MODULES = {"regression", "interpolation", "splines", "fourier"}   # imported together as numtech.curvefit
MODULE_BLURB = {
    "odes": "Ordinary differential equations: Euler's method, Runge–Kutta methods (general form, RK2, RK4), step halving, adaptive step control, systems.",
    "accuracy": "Error definitions, stopping criterion, series and Taylor approximations, finite differences, number representation.",
    "roots": "Roots of equations: bisection, false position (modified), fixed-point iteration, Newton–Raphson, secant methods, multiple roots, Newton's method for nonlinear systems.",
    "linalg": "Linear algebraic systems: row operations, Jacobi and Gauss–Seidel iteration, naive and pivoting Gauss elimination, Gauss–Jordan, LU decomposition, inverse, norms and condition numbers.",
    "regression": "Statistics and least squares: mean, standard deviation, linear/polynomial/multiple linear regression, r², standard error, Cook's distance, normal equations, nonlinear least squares.",
    "splines": "Linear, quadratic and cubic (natural) splines as linear systems; Runge's function.",
    "fourier": "Sinusoid fitting, Fourier series (real and complex), line spectra, sampling, DFT and FFT helpers.",
    "integration": "Newton–Cotes formulas (trapezoidal, Simpson 1/3 and 3/8), unequal segments, Richardson extrapolation, high-accuracy finite-difference derivatives.",
    "optimization": "Optimization: golden-section search, Newton's method, random search, genetic algorithm, gradient, univariate search, steepest ascent, chain-area problem.",
    "interpolation": "Linear/quadratic interpolation, divided differences, Newton and Lagrange polynomials, error estimates.",
    "symbolic": "SymPy versions of the lecture formulas (general Newton/Lagrange polynomials, divided differences, gradients).",
    "plotting": "Consistently styled figures used in lectures, tests and exercises.",
    "widgets": "Reusable interactive demonstrations (sliders, animations, 3-D views).",
    "tools": "No-code calculators for students.",
    "exercises": "Answer checking, hints and revealable solutions for exercises.",
    "style": "Centralized styling of notebooks, slides and plots.",
    "errors": "Exceptions and input validation shared by all modules.",
}
LECTURE_KEYWORDS = {
    16: ("interp", "lagrange", "newton", "divided", "fdd", "x_brackets", "error_estimate", "data_",
        "relative_error", "order_coeff", "quadratic", "monomial", "unique_polynomials", "basis", "X", "F"),
    12: ("optim", "secant", "random", "genetic", "crossover", "mutate", "gradient", "univariate",
        "point_along", "line_function", "steepest", "surface", "population", "convergence",
        "line_search", "stationary", "path", "player", "viewer", "view_controls"),
}


# ----------------------------------------------------------------------------- helpers

def load_course() -> dict:
    course = yaml.safe_load((ROOT / "course.yml").read_text(encoding="utf-8"))
    repo = os.environ.get("GITHUB_REPOSITORY")
    if repo:
        course["repo_url"] = f"{os.environ.get('GITHUB_SERVER_URL', 'https://github.com')}/{repo}"
    course["lectures"] = [lec for part in course["parts"] for lec in part["lectures"]]
    return course


def lab(path, base=""):
    return f"{base}lite/lab/index.html?path={path}"


def classic(path, base=""):
    return f"{base}lite/notebooks/index.html?path={path}"


def download(path, base=""):
    return f"{base}lite/files/{path}"


def slideshow(path, base=""):
    """Full-page RISE slideshow of a notebook (browser-only RISE app, see tools/add_rise_app.py)."""
    return f"{base}lite/rise/index.html?path={path}"


NAV = [("index.html", "Home"), ("lectures.html", "Lectures"), ("library.html", "Function library"),
       ("tests.html", "Tests"), ("exercises.html", "Exercises")]


def render(course, out: Path, name: str, page_title: str, content: str, base: str = "",
           hero: str = "", head_extra: str = "", body_extra: str = "", description: str = ""):
    tpl = (ROOT / "site" / "templates" / "layout.html").read_text(encoding="utf-8")
    nav = "".join(f'<a href="{base}{href}"{" class=\"active\"" if href == name else ""}>{label}</a>'
                  for href, label in NAV)
    nav += f'<a href="{course["repo_url"]}">GitHub</a>'
    values = {
        "page_title": page_title, "short_title": course["short_title"], "title": course["title"],
        "description": description or course["overview"].strip()[:150], "base": base, "nav": nav,
        "hero": hero, "content": content, "head_extra": head_extra, "body_extra": body_extra,
        "institution": course["institution"], "instructor": course["instructor"]["name"],
        "textbook": html.escape(course["textbook"]), "repo_url": course["repo_url"],
    }
    for k, v in values.items():
        tpl = tpl.replace("{{" + k + "}}", str(v))
    target = out / name
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(tpl, encoding="utf-8")


# ----------------------------------------------------------------------------- staging

def join_multiline_strings(path: Path) -> None:
    """Store sources and outputs as plain strings instead of lists of lines.

    Both forms are valid nbformat, but JupyterLite (0.9) shows list-valued stream
    outputs with stray commas between the lines, so the published copies use strings.
    """
    nb = json.loads(path.read_text(encoding="utf-8"))

    def join(v):
        return "".join(v) if isinstance(v, list) and all(isinstance(x, str) for x in v) else v

    for cell in nb.get("cells", []):
        cell["source"] = join(cell.get("source", ""))
        for out in cell.get("outputs", []):
            if "text" in out:
                out["text"] = join(out["text"])
            for mime, value in out.get("data", {}).items():
                if not mime.endswith("json"):
                    out["data"][mime] = join(value)
    path.write_text(json.dumps(nb, ensure_ascii=False, indent=1), encoding="utf-8")


def stage_content(course, content: Path, stage: Path) -> None:
    """Copy content/ for JupyterLite and add the slideshow stylesheets.

    RISE loads ``rise.css`` and ``<notebook name>.css`` from the notebook's folder:
    rise.css = global course style + slideshow additions; <name>.css = lecture overrides.
    """
    if stage.exists():
        shutil.rmtree(stage)
    shutil.copytree(content, stage, ignore=shutil.ignore_patterns(".ipynb_checkpoints"))
    for nb_file in stage.rglob("*.ipynb"):
        join_multiline_strings(nb_file)
    styles = ROOT / "numtech" / "styles"
    global_css = (styles / "course.css").read_text(encoding="utf-8") + "\n" + \
        (styles / "rise.css").read_text(encoding="utf-8")
    for lec in course["lectures"]:
        nb_path = stage / lec["notebook"]
        (nb_path.parent / "rise.css").write_text(global_css, encoding="utf-8")
        override = styles / "lectures" / f"lecture{lec['number']:02d}.css"
        if override.is_file():
            shutil.copy(override, nb_path.with_suffix(".css"))


# ----------------------------------------------------------------------------- pages

def first_module(lec):
    mods = lec.get("module", [])
    return mods if isinstance(mods, str) else (mods[0] if mods else "")


def lecture_card(lec, base=""):
    nb = lec["notebook"]
    return f'''
<div class="card" id="lecture-{lec["number"]}">
  <span class="tag">Lecture {lec["number"]} · Chapra {lec["textbook"]}</span>
  <h3>{lec["title"]}</h3>
  <p>{lec["summary"]}</p>
  <div class="actions">
    <a class="btn primary" href="{slideshow(nb, base)}" target="_blank" rel="noopener">▶ Slides</a>
    <a class="btn" href="{lab(nb, base)}" target="_blank" rel="noopener">Notebook</a>
    <a class="btn" href="{download(nb, base)}" download>⬇ .ipynb</a>
    <a class="btn" href="{base}library.html#topic-{topic_of([lec["number"]])}">Functions</a>
    <a class="btn accent" href="{base}tests/quiz.html?bank={lec["test"]}">Test</a>
    <a class="btn accent" href="{classic(lec["exercises"], base)}" target="_blank" rel="noopener">Exercises</a>
  </div>
</div>'''


def page_home(course, out):
    rows = "".join(
        f'<tr><td>{lec["number"]}</td><td><a href="lectures.html#lecture-{lec["number"]}">{lec["title"]}</a></td>'
        f'<td>{part["title"]}</td><td>{lec["textbook"]}</td></tr>'
        for part in course["parts"] for lec in part["lectures"])
    hero = f'''
<section class="hero"><div class="wrap">
  <h1>{course["title"]}</h1>
  <p class="lead">{course["overview"]}</p>
  <a class="btn primary" href="lectures.html">Start with the lectures →</a>
  <a class="btn" href="{base_lite()}lab/index.html" target="_blank" rel="noopener">Open the online lab</a>
</div></section>'''
    content = f'''
<h2>Instructor</h2>
<p><b>{course["instructor"]["name"]}</b><br>{course["department"]}, {course["institution"]}</p>
<p class="muted">Textbook: {html.escape(course["textbook"])}.</p>

<h2>Course outline</h2>
<table class="outline"><tr><th>#</th><th>Lecture</th><th>Part</th><th>Textbook</th></tr>{rows}</table>

<h2>Learning materials</h2>
<div class="grid">
  <div class="card"><span class="tag">1</span><h3>Lecture presentations</h3><p>Interactive slides (RISE) and notebooks with live code, symbolic derivations and demonstrations.</p><div class="actions"><a class="btn primary" href="lectures.html">Lectures</a></div></div>
  <div class="card"><span class="tag">2</span><h3>Function library</h3><p><code>numtech</code>: readable implementations of all algorithms of the course, with documentation and source.</p><div class="actions"><a class="btn primary" href="library.html">Function index</a></div></div>
  <div class="card"><span class="tag">3</span><h3>Tests</h3><p>Multiple-choice self-assessment for every topic and a cumulative test, with explanations.</p><div class="actions"><a class="btn primary" href="tests.html">Tests</a></div></div>
  <div class="card"><span class="tag">4</span><h3>Exercises</h3><p>Original problems with automatic answer checking, hints, worked solutions and no-code calculators.</p><div class="actions"><a class="btn primary" href="exercises.html">Exercises</a></div></div>
</div>

<h2>How to use the online learning environment</h2>
<div class="callout">Everything runs <b>in your web browser</b> (Python compiled to WebAssembly via JupyterLite/Pyodide).
No installation, licence or registration is required. A modern desktop browser (Chrome, Edge, Firefox, Safari) is recommended;
the first start takes 10–30 s while Python is downloaded and cached.</div>
<ol class="steps">
  <li>Open a lecture with <b>▶ Slides</b> (presentation mode) or <b>Notebook</b> (notebook mode).</li>
  <li>Run all cells: menu <b>Run ▸ Run All Cells</b>. The first cell installs the course library <code>numtech</code> automatically.</li>
  <li>Switch between notebook and slideshow at any time with the RISE button in the notebook toolbar or <kbd>Alt</kbd>+<kbd>R</kbd>.
      In the slideshow use <kbd>Space</kbd>/<kbd>Shift</kbd>+<kbd>Space</kbd> to navigate; code cells can be edited and run with <kbd>Shift</kbd>+<kbd>Enter</kbd>.</li>
  <li>Move the sliders and press ▶ on the animations to explore the methods.</li>
  <li>Your changes are stored in <b>your browser only</b>. Use <b>⬇ .ipynb</b> (or File ▸ Download) to keep a copy; to start again from the original,
      delete the file in the lab's file browser and reload the link.</li>
  <li>To work offline: download the notebooks (<a href="downloads/notebooks.zip">all notebooks, zip</a>) and the library
      (<a href="downloads/">wheel</a>, <code>pip install numtech-*.whl</code>) and open them in any Jupyter installation.</li>
</ol>'''
    render(course, out, "index.html", "Home", content, hero=hero)


def base_lite(base=""):
    return f"{base}lite/"


def page_lectures(course, out):
    parts = ""
    for part in course["parts"]:
        cards = "".join(lecture_card(lec) for lec in part["lectures"])
        parts += f'<h2 class="part-title">{part["title"]}</h2><div class="grid">{cards}</div>'
    content = f'''
<h1>Lectures</h1>
<p><b>▶ Slides</b> opens the lecture as a full-screen RISE slideshow (the code runs automatically when it opens); <b>Notebook</b> opens the same lecture in notebook mode
(switch at any time with the RISE toolbar button or <kbd>Alt</kbd>+<kbd>R</kbd>). Run all cells first
(<b>Run ▸ Run All Cells</b>) so that the interactive demonstrations work. Code in the slides can be edited and re-run live.</p>
{parts}
<h2>No-code tools</h2><div class="grid">{"".join(
        f'<div class="card"><h3>{t["title"]}</h3><p>{t["description"]}</p><div class="actions">'
        f'<a class="btn primary" href="{classic(t["notebook"])}" target="_blank" rel="noopener">Open</a>'
        f'<a class="btn" href="{download(t["notebook"])}" download>⬇ .ipynb</a></div></div>' for t in course["tools"])}</div>'''
    render(course, out, "lectures.html", "Lectures", content)


def page_tests(course, out):
    cards = ""
    for lec in course["lectures"]:
        cards += (f'<div class="card"><span class="tag">Lecture {lec["number"]}</span><h3>{lec["title"]}</h3>'
                  f'<p>Topic test – questions are drawn at random from the bank; numerical questions get new numbers on every attempt.</p>'
                  f'<div class="actions"><a class="btn primary" href="tests/quiz.html?bank={lec["test"]}">Start test</a></div></div>')
    ct = course["cross_topic"]
    cards += ('<div class="card"><span class="tag">Cumulative</span><h3>Whole course – final review</h3>'
              '<p>20 questions drawn at random from all 23 lecture tests, plus questions that combine several methods.</p>'
              f'<div class="actions"><a class="btn primary" href="tests/quiz.html?bank={ct["test"]}">Start test</a></div></div>')
    content = f'''
<h1>Tests</h1>
<p>Interactive multiple-choice tests for <b>self-assessment</b>. Select your answers, press <b>Submit</b> to get your
score, feedback on the chosen options and an explanatory solution for every question. Start a <b>New attempt</b>
as often as you like – question order, option order and the numbers of the computational questions change.
Nothing is sent to a server (your best score is remembered only in this browser).</p>
<div class="grid">{cards}</div>
<p class="muted">The questions are stored in editable YAML files (<code>test-banks/</code>) separate from the user interface;
all answer keys are verified automatically when the site is built.</p>'''
    render(course, out, "tests.html", "Tests", content)


def page_exercises(course, out):
    cards = ""
    for lec in course["lectures"]:
        cards += (f'<div class="card"><span class="tag">Lecture {lec["number"]}</span><h3>{lec["title"]}</h3>'
                  '<p>Basic calculations, engineering applications and an open investigation – with answer checking, hints and worked solutions.</p>'
                  f'<div class="actions"><a class="btn primary" href="{classic(lec["exercises"])}" target="_blank" rel="noopener">Open exercises</a>'
                  f'<a class="btn" href="{download(lec["exercises"])}" download>⬇ .ipynb</a>'
                  + (f'<a class="btn" href="{classic(lec["tool"])}" target="_blank" rel="noopener">Calculator</a>'
                     if lec.get("tool") else "") + '</div></div>')
    content = f'''
<h1>Exercises</h1>
<p>Original exercises with complete worked solutions. In each notebook: run all cells, type a number in the answer box
and press <b>Check</b> (answers are accepted within a stated relative/absolute tolerance). Open the 💡 hints when
stuck and reveal the solution after trying. Exercises marked 🎲 generate new data on request, with reference answers
computed by the course library. Difficulty: ★ basic · ★★ intermediate · ★★★ application / open-ended.</p>
<div class="grid">{cards}</div>
<div class="callout">The <b>no-code calculators</b> (Optimization calculator, Interpolation calculator) let you solve
suitable problems without writing code – fill in a form and press the button.</div>'''
    render(course, out, "exercises.html", "Exercises", content)


def page_quiz(course, out):
    # KaTeX and marked are vendored in site/vendor (no CDN needed at run time)
    head = ('<link rel="stylesheet" href="../vendor/katex/katex.min.css">'
            '<script defer src="../vendor/katex/katex.min.js"></script>'
            '<script defer src="../vendor/katex/contrib/auto-render.min.js"></script>'
            '<script defer src="../vendor/marked/marked.min.js"></script>')
    body = '<script defer src="quiz-core.js"></script><script defer src="quiz-ui.js"></script>'
    content = '<div id="quiz"><p class="muted">Loading the test…</p></div>'
    render(course, out, "tests/quiz.html", "Test", content, base="../", head_extra=head, body_extra=body)


# ----------------------------------------------------------------------------- library index

def lecture_of(module: str, name: str, course, mod=None) -> list[int]:
    """Lectures in which a function is used: the module's ``__lectures__`` map first,
    then the lectures whose ``module`` entry in course.yml names the module."""
    mapping = getattr(mod, "__lectures__", {}) if mod is not None else {}
    if name in mapping:
        return sorted(mapping[name])
    found = []
    for lec in course["lectures"]:
        mods = lec.get("module", [])
        mods = [mods] if isinstance(mods, str) else mods
        if module in mods:
            found.append(lec["number"])
    if found or module in ("errors", "style", "exercises"):
        return found
    hits = [n for n, keys in LECTURE_KEYWORDS.items() if any(k.lower() in name.lower() for k in keys)]
    return sorted(set(hits))


# Course topics used as the categories of the function index (lectures -> topic).
TOPICS = [
    ("errors", "Numerical errors", "Error definitions, round-off and truncation errors, Taylor series, finite differences.", {2, 3}),
    ("roots", "Roots of equations", "Bracketing and open methods, multiple roots, nonlinear systems.", {4, 5, 6, 7}),
    ("linear", "Linear algebraic equations", "Iterative methods, Gauss elimination, pivoting, LU decomposition, condition.", {8, 9, 10}),
    ("optimization", "Optimization", "One-dimensional, multidimensional and constrained optimization.", {11, 12, 13}),
    ("curve-fitting", "Curve fitting", "Statistics, regression, interpolation, splines, Fourier analysis.", {14, 15, 16, 17, 18, 19}),
    ("integration", "Numerical differentiation and integration", "Newton–Cotes formulas, Richardson extrapolation, difference formulas.", {20, 21}),
    ("odes", "Ordinary differential equations", "Euler's method and Runge–Kutta methods, adaptive step size, systems.", {1, 22, 23}),
    ("utilities", "Course utilities", "Styling, exercises and checking answers, input parsing – used in all lectures.", set()),
]


def topic_of(lectures):
    """The topic of a function = the topic of the first lecture that uses it."""
    for lec in sorted(lectures):
        for key, *_rest, lecs in TOPICS:
            if lec in lecs:
                return key
    return "utilities"


def page_library(course, out):
    from pygments import highlight
    from pygments.formatters import HtmlFormatter
    from pygments.lexers import PythonLexer

    src_dir = out / "library" / "src"
    src_dir.mkdir(parents=True, exist_ok=True)
    fmt_css = HtmlFormatter(style="friendly").get_style_defs(".highlight")
    by_topic = {key: [] for key, *_ in TOPICS}
    module_links = []
    count = 0
    for mod_index, mod_name in enumerate(MODULES):
        mod = importlib.import_module(f"numtech.{mod_name}")
        code = Path(inspect.getsourcefile(mod)).read_text(encoding="utf-8")
        formatter = HtmlFormatter(linenos="table", anchorlinenos=True, lineanchors="L", style="friendly")
        src_html = highlight(code, PythonLexer(), formatter)
        render(course, out, f"library/src/{mod_name}.html", f"numtech/{mod_name}.py",
               f'<h1><code>numtech/{mod_name}.py</code></h1><p><a href="../../library.html">← function index</a> · '
               f'<a href="{course["repo_url"]}/blob/{course["branch"]}/numtech/{mod_name}.py">on GitHub</a> · '
               f'<a href="{mod_name}.py" download>download</a></p><p>{MODULE_BLURB[mod_name]}</p>'
               f'<style>{fmt_css} .highlight pre{{margin:0}} '
               f'td.linenos{{color:#999;user-select:none}} td.linenos a{{color:#999;text-decoration:none}}</style>{src_html}',
               base="../../")
        shutil.copy(inspect.getsourcefile(mod), src_dir / f"{mod_name}.py")
        module_links.append(f'<a href="library/src/{mod_name}.html"><code>{mod_name}</code></a>')
        for pos, name in enumerate(getattr(mod, "__all__", [])):
            obj = getattr(mod, name)
            if not (inspect.isfunction(obj) or inspect.isclass(obj)) or \
                    getattr(obj, "__module__", "") != mod.__name__:
                continue
            count += 1
            doc = inspect.getdoc(obj) or ""
            first = html.escape(doc.split("\n\n")[0].replace("\n", " "))
            first = re.sub(r":\w+:`([^`]+)`", r"<code>\1</code>", first)      # :func:`x`
            first = re.sub(r"``([^`]+)``", r"<code>\1</code>", first)         # ``x``
            try:
                sig = str(inspect.signature(obj))
            except (TypeError, ValueError):
                sig = "(...)"
            lines, start = inspect.getsourcelines(obj)
            end = start + len(lines) - 1
            lecs = lecture_of(mod_name, name, course, mod)
            topic = topic_of(lecs)
            lec_links = ", ".join(f'<a href="lectures.html#lecture-{n}">Lecture {n}</a>' for n in lecs) or "all lectures"
            shown = "curvefit" if mod_name in CURVEFIT_MODULES else mod_name     # name used in the lectures
            item = f'''
<div class="fn" id="{mod_name}.{name}" data-search="{shown} {mod_name} {name} {first.lower()}">
  <div class="sig">{"class " if inspect.isclass(obj) else ""}{shown}.{name}{html.escape(sig)}</div>
  <div>{first}</div>
  <div class="links muted">Used in: {lec_links} · module <code>numtech.{mod_name}</code> ·
     <a href="library/src/{mod_name}.html#L-{start}">source (line {start})</a> ·
     <a href="{course["repo_url"]}/blob/{course["branch"]}/numtech/{mod_name}.py#L{start}-L{end}">GitHub</a></div>
  <details><summary>Documentation</summary><pre>{html.escape(doc)}</pre></details>
</div>'''
            by_topic[topic].append(((min(lecs) if lecs else 99), mod_index, pos, item))
    sections, nav = [], []
    for key, title, blurb, _lecs in TOPICS:
        items = [it[-1] for it in sorted(by_topic[key])]
        if not items:
            continue
        nav.append(f'<a class="btn" href="#topic-{key}">{title}</a>')
        sections.append(f'<section class="module" id="topic-{key}"><h2>{title}</h2>'
                        f'<p>{blurb} <span class="muted">({len(items)} functions)</span></p>{"".join(items)}</section>')
    content = f'''
<h1>Shared function library <code>numtech</code></h1>
<p>All numerical algorithms of the course in one documented, version-controlled Python package, grouped below by
course topic. The algorithms are written out step by step and are used by the lectures, tests and exercises.
Each entry shows the Python module it lives in (e.g. <code>roots.bisection</code> is used as
<code>from numtech import roots</code> and then <code>roots.bisection(...)</code>).</p>
<div class="callout">In the online lab the library is installed by the first cell of every notebook
(<code>await piplite.install("numtech")</code>). Locally: <code>pip install numtech-*.whl</code> from
<a href="downloads/">downloads</a>, or <code>pip install -e .</code> in a clone of the repository.</div>
<p><input id="fn-filter" placeholder="Filter functions… (e.g. gradient, lagrange)" oninput="
  const q=this.value.toLowerCase();document.querySelectorAll('.fn').forEach(e=>e.style.display=e.dataset.search.includes(q)?'':'none')"></p>
<div class="module-nav">{"".join(nav)}</div>
<p class="muted">{count} documented functions and classes. Source code by module: {" · ".join(module_links)}.</p>
{"".join(sections)}'''
    render(course, out, "library.html", "Function library", content)


# ----------------------------------------------------------------------------- downloads

def downloads(course, out: Path, content: Path, wheels: Path | None):
    d = out / "downloads"
    d.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(d / "notebooks.zip", "w", zipfile.ZIP_DEFLATED) as z:
        for p in sorted(content.rglob("*.ipynb")):
            if ".ipynb_checkpoints" not in p.parts:
                z.write(p, p.relative_to(content))
    names = []
    if wheels and wheels.is_dir():
        for w in wheels.glob("numtech-*.whl"):
            shutil.copy(w, d / w.name)
            names.append(w.name)
    links = "".join(f'<li><a href="{n}" download>{n}</a> – course library (pip-installable)</li>' for n in names)
    render(course, out, "downloads/index.html", "Downloads",
           f'<h1>Downloads</h1><ul><li><a href="notebooks.zip" download>notebooks.zip</a> – all lecture, exercise and tool notebooks</li>{links}</ul>'
           '<p>Offline use: <code>pip install numtech-*.whl jupyterlab jupyterlab-rise</code>, unzip the notebooks and run <code>jupyter lab</code>.</p>',
           base="../")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="_site")
    ap.add_argument("--content", default="content")
    ap.add_argument("--stage", default="_build/content")
    ap.add_argument("--wheels", default="lite/pypi")
    a = ap.parse_args()
    out, content = Path(a.out), Path(a.content)
    course = load_course()
    out.mkdir(parents=True, exist_ok=True)
    stage_content(course, content, Path(a.stage))
    shutil.copytree(ROOT / "site" / "assets", out / "assets", dirs_exist_ok=True)
    shutil.copytree(ROOT / "site" / "vendor", out / "vendor", dirs_exist_ok=True)
    (out / "tests").mkdir(exist_ok=True)
    for f in ("quiz-core.js", "quiz-ui.js"):
        shutil.copy(ROOT / "site" / "tests" / f, out / "tests" / f)
    page_home(course, out)
    page_lectures(course, out)
    page_tests(course, out)
    page_exercises(course, out)
    page_quiz(course, out)
    page_library(course, out)
    downloads(course, out, content, Path(a.wheels))
    shutil.copy(ROOT / "site" / "404.html", out / "404.html")   # routes RISE slideshow links
    (out / ".nojekyll").write_text("")
    print(f"site written to {out}/")


if __name__ == "__main__":
    main()
