# Numerical Techniques for Engineers: interactive Python course

This repository holds the browser-based course materials for **Numerical Techniques for Engineers**
(Nazarbayev University). They were adapted from the original Wolfram Mathematica presentations to
Python, following Chapra & Canale, *Numerical Methods for Engineers*, 8th ed.

Everything runs **in the student's browser** through JupyterLite (Pyodide). Students need no
installation, licence, registration or computational server. The site is built by GitHub Actions
and hosted on GitHub Pages.

| Component | Where | What |
|---|---|---|
| 0. Website | `site/`, `course.yml`, `tools/build_site.py` | Home page (overview, instructor, outline, how-to), lecture, test and exercise pages, function index |
| 1. Lecture presentations | `content/lectures/*.ipynb` | Jupyter notebooks with RISE slide metadata, SymPy derivations and ipywidgets demos |
| 2. Shared library | `numtech/` | Documented implementations of every algorithm, plus plotting, widgets, styling and exercise tools |
| 3. Tests | `test-banks/*.yml`, `site/tests/` | Question banks (YAML) and a browser quiz engine (JS) |
| 4. Exercises | `content/exercises/*.ipynb`, `content/tools/*.ipynb` | Original exercises with answer checking, hints, worked solutions and no-code calculators |

## Repository layout

```
course.yml                 ← single description of the course (lectures, links, instructor)
numtech/                   ← shared library (pip package "numtech")
  optimization.py            Lecture 1 algorithms
  interpolation.py           Lecture 2 algorithms
  symbolic.py                SymPy versions of the lecture formulas
  plotting.py, widgets.py    visualization / interactive demos (kept apart from the numerics)
  tools.py, exercises.py     no-code calculators, answer checking, hints, solutions
  style.py + styles/         centralized styling (CSS + Matplotlib style, per-lecture overrides)
content/                   ← everything that appears in the online lab
  lectures/  exercises/  tools/
test-banks/                ← editable question banks (YAML)
site/                      ← website template, CSS, quiz engine, vendored KaTeX/marked
lite/                      ← JupyterLite configuration (jupyter-lite.json, overrides.json)
tools/                     ← build scripts (site, tests, notebook execution, question generators)
tests/                     ← pytest: library vs. original lecture numbers, content checks
.github/workflows/deploy.yml
```

## Publishing on GitHub Pages (one-time setup)

1. Create a GitHub repository and push this folder to the `main` branch.
2. In the repository, open **Settings → Pages** and set **Source** to **GitHub Actions**.
3. Push any change, or run the workflow by hand (**Actions → Build and deploy → Run workflow**).
   The site appears at `https://<user>.github.io/<repo>/`.

On every push the workflow does these steps in order:

1. Run the unit tests and doctests.
2. Execute every notebook, so the published copies include outputs. The build fails if any cell errors.
3. Build the `numtech` wheel for the browser.
4. Generate the website and the function index.
5. Build the tests and verify every answer key.
6. Build JupyterLite, with RISE and ipywidgets.
7. Deploy the site.

Pull requests run the whole build but do not deploy.

## Updating the materials

| Task | Do this |
|---|---|
| Edit a lecture | Open `content/lectures/Lecture_NN_….ipynb` in JupyterLab. Set the slide type of each cell with the property inspector (Slide / Sub-slide / Fragment / Skip). Commit. |
| Add a lecture | Add the notebook to `content/lectures/`. Start it with the same setup cell as the other lectures (`use_course_style(lecture=N)`). Add an entry to `course.yml`. Put its algorithms in a `numtech` module, plus a test bank and an exercise notebook. |
| Change the look | Edit `numtech/styles/course.css` (notebooks and slides), `numtech/styles/course.mplstyle` (all plots) or `site/assets/site.css` (website). Per-lecture overrides go in `numtech/styles/lectures/lectureNN.css` or `.mplstyle`. No notebook needs editing. |
| Add or modify a function | Edit the module in `numtech/`, write a docstring (purpose, parameters, returns, limitations, example) and add it to `__all__`. The function index updates automatically. Add a test in `tests/`. |
| Edit a test | Edit `test-banks/<id>.yml`. For numbers that change on every attempt, add a generator to `tools/test_generators.py`. |
| Add an exercise | Copy an exercise cell group. Compute every reference answer with `numtech`, never type it in by hand. Use `answer_box`, `hints`, `reveal` and `parametric_exercise`. |

### Local preview

```bash
pip install -r requirements-build.txt && pip install -e .
pytest -q
python tools/execute_notebooks.py content
pip wheel . --no-deps -w lite/pypi
python tools/build_site.py && python tools/build_tests.py _site/tests && node tools/test_quiz_core.js _site/tests/banks
jupyter lite build --lite-dir lite --contents "$PWD/_build/content" --output-dir "$PWD/_site/lite"
python -m http.server -d _site 8000      # open http://localhost:8000
```

You can also work on the notebooks in a normal local Jupyter: `pip install -e . jupyterlab jupyterlab-rise`.

## Persistent links

| Material | URL pattern |
|---|---|
| Lecture as slideshow | `lite/lab/index.html?path=slides/Lecture_NN_….ipynb`. The `slides/` copies are generated with RISE autolaunch on; never edit them. |
| Lecture as notebook | `lite/lab/index.html?path=lectures/Lecture_NN_….ipynb` |
| Exercises / tools | `lite/notebooks/index.html?path=exercises/….ipynb` |
| Download a notebook | `lite/files/<path>.ipynb` |
| Test | `tests/quiz.html?bank=lecture01` |
| Function source | `library/src/<module>.html#L-<line>` |

## Licence and sources

The course content is based on the topic coverage of Chapra & Canale, 8th ed. All figures are
original and generated by `numtech.plotting`. All exercises and test questions are original.
KaTeX and marked are vendored in `site/vendor/` under their MIT licences.
