"""Consistency checks of the course materials (run by CI with pytest)."""
import re
from pathlib import Path

import nbformat
import yaml

ROOT = Path(__file__).resolve().parents[1]
COURSE = yaml.safe_load((ROOT / "course.yml").read_text(encoding="utf-8"))
NOTEBOOKS = sorted((ROOT / "content").rglob("*.ipynb"))
LECTURES = [lec for part in COURSE["parts"] for lec in part["lectures"]]


def test_every_listed_file_exists():
    for lec in LECTURES:
        for key in ("notebook", "exercises", "tool"):
            if key == "tool" and key not in lec:          # calculators exist only for some lectures
                continue
            assert (ROOT / "content" / lec[key]).is_file(), lec[key]
        assert (ROOT / "test-banks" / f"{lec['test']}.yml").is_file()


def test_no_obsolete_references():
    """No old week/lecture codes (W07_L1 …) and no textbook figure numbers in the materials."""
    bad = re.compile(r"\bW\d{1,2}_?L\d\b|Week \d+, lecture|Fig\.\s*\d+\.\d+|Example \d+\.\d+")
    for nb_path in NOTEBOOKS:
        nb = nbformat.read(nb_path, as_version=4)
        for cell in nb.cells:
            assert not bad.search(cell.source), f"{nb_path.name}: {bad.search(cell.source).group()}"


def test_no_mathematica_style_material():
    """The course is plain Python: no Mathematica references and no Mathematica-style helper functions."""
    bad = re.compile(r"Mathematica\b|Wolfram|\bnest(_list|_while|_while_list)?\(|numtech\.functional|functional as"
                     r"|original slides|original code|\bSow\b|\bEcho\b|DeleteDuplicates|xyFromh")
    for nb_path in NOTEBOOKS:
        for cell in nbformat.read(nb_path, as_version=4).cells:
            assert not bad.search(cell.source), f"{nb_path.name}: {bad.search(cell.source).group()}"
    for py in (ROOT / "numtech").glob("*.py"):
        text = py.read_text(encoding="utf-8")
        assert not bad.search(text), f"{py.name}: {bad.search(text).group()}"
    assert not (ROOT / "numtech" / "functional.py").exists()


def test_slides_have_titles():
    """Every slide starts with a heading; the title slide has no part label or textbook line."""
    for lec in LECTURES:
        nb = nbformat.read(ROOT / "content" / lec["notebook"], as_version=4)
        for cell in nb.cells:
            if cell.metadata.get("slideshow", {}).get("slide_type") in ("slide", "subslide"):
                first = cell.source.lstrip().splitlines()[0] if cell.cell_type == "markdown" else ""
                assert first.startswith("## ") or first.startswith("<div class=\"nt-title\">"), \
                    f"{nb_path_name(lec)}: slide without a title: {cell.source[:60]!r}"
        assert "Part " not in nb.cells[1].source and "Textbook:" not in nb.cells[1].source


def nb_path_name(lec):
    return lec["notebook"].split("/")[-1]


def test_lectures_are_numbered_and_have_slides():
    for lec in LECTURES:
        nb = nbformat.read(ROOT / "content" / lec["notebook"], as_version=4)
        assert f"Lecture {lec['number']}" in nb.metadata.get("title", "")
        types = [c.metadata.get("slideshow", {}).get("slide_type") for c in nb.cells]
        assert types.count("slide") >= 5, "lecture must be split into slides"
        assert nb.metadata["kernelspec"]["name"] == "python"     # Pyodide kernel in JupyterLite
        assert "use_course_style" in nb.cells[0].source           # central styling
        assert nb.metadata["rise"].get("autorun") is True          # code runs in the slideshow


def test_notebooks_use_shared_library():
    for nb_path in NOTEBOOKS:
        src = "\n".join(c.source for c in nbformat.read(nb_path, as_version=4).cells)
        assert "piplite.install" in src and "numtech" in src, nb_path.name


def test_rise_app_sources_present():
    for f in ("package.json", "package-lock.json", "rspack.config.js", "rise/package.json",
              "rise-application/src/plugins/rise.ts"):
        assert (ROOT / "rise-lite" / f).is_file(), f
    assert "numtech addition" in (ROOT / "rise-lite/rise-application/src/plugins/rise.ts").read_text()
    assert "/lite\\/rise" in (ROOT / "site" / "404.html").read_text()
