"""Centralized styling of all course notebooks, slides and plots.

Every notebook starts with::

    from numtech.style import use_course_style
    use_course_style(lecture=12)

which

1. loads the global Matplotlib style ``styles/course.mplstyle`` and, if it
   exists, the lecture override ``styles/lectures/lectureNN.mplstyle``;
2. injects the global CSS ``styles/course.css`` plus the lecture override
   ``styles/lectures/lectureNN.css`` into the notebook (this also styles the
   RISE slideshow).

Because the style files live in the shared package, editing them restyles
every lecture without touching any notebook.
"""
from __future__ import annotations

from importlib import resources

import matplotlib as mpl
import matplotlib.pyplot as plt

__all__ = ["COLORS", "use_course_style", "css_text", "mpl_style_files"]

#: Named course colours (keep in sync with ``course.css`` and ``course.mplstyle``).
COLORS = {
    "primary": "#1f4e79",
    "accent": "#d1495b",
    "green": "#2a9d8f",
    "gold": "#edae49",
    "purple": "#6a4c93",
    "grey": "#8a8a8a",
    "true": "#222222",     # exact function / true optimum
    "optimum": "#d1495b",  # location of the exact optimum
    "path": "#2a9d8f",     # iteration paths
}

#: Colormap used for surfaces.
SURFACE_CMAP = "viridis"


def _style_file(name: str):
    path = resources.files("numtech").joinpath("styles", *name.split("/"))
    return path if path.is_file() else None


def mpl_style_files(lecture: int | None = None) -> list:
    """Return the list of Matplotlib style files that apply to a lecture."""
    files = [_style_file("course.mplstyle")]
    if lecture is not None:
        files.append(_style_file(f"lectures/lecture{int(lecture):02d}.mplstyle"))
    return [str(f) for f in files if f is not None]


def css_text(lecture: int | None = None) -> str:
    """Global CSS followed by the lecture-specific overrides (if any)."""
    parts = [_style_file("course.css")]
    if lecture is not None:
        parts.append(_style_file(f"lectures/lecture{int(lecture):02d}.css"))
    return "\n".join(p.read_text(encoding="utf-8") for p in parts if p is not None)


def use_course_style(lecture: int | None = None, inject_css: bool = True, quiet: bool = True):
    """Apply the course look to Matplotlib and to the notebook/slides.

    Parameters
    ----------
    lecture : int, optional
        Lecture number whose overrides should be applied on top of the
        global style.
    inject_css : bool
        Display the CSS in the notebook (set ``False`` in plain scripts).
    quiet : bool
        If ``False``, print which style files were loaded.
    """
    # library-internal deprecation notices (e.g. from the browser build of Matplotlib)
    # are not meant for students and would clutter the slides
    import warnings
    warnings.filterwarnings("ignore", category=mpl.MatplotlibDeprecationWarning)
    plt.style.use("default")
    files = mpl_style_files(lecture)
    plt.style.use(files[0])                       # global course style
    mpl.rcParams["axes.prop_cycle"] = mpl.cycler(color=[COLORS[k] for k in
                                                        ("primary", "accent", "green", "gold",
                                                         "purple", "grey")])
    for f in files[1:]:                           # lecture overrides (may change the colour cycle)
        plt.style.use(f)
    if inject_css:
        try:
            from IPython.display import HTML, display
            display(HTML(f"<style>{css_text(lecture)}</style>"))
        except ImportError:  # pragma: no cover - outside IPython
            pass
    if not quiet:
        print("Matplotlib styles:", mpl_style_files(lecture))
