"""Add the RISE slideshow app (built in rise-lite/) to the JupyterLite site.

    python tools/add_rise_app.py rise-lite _site/lite

jupyterlab-rise opens slideshows at  <lite>/rise/<notebook path>, a page that normally
comes from a Jupyter *server*. GitHub Pages has no server, so we ship a browser-only
build of the RISE app (rise-lite/, built with `npm ci && npm run build`) and copy it
next to the other JupyterLite apps:

* <lite>/rise/index.html       – the slideshow page (?path=<notebook>)
* <lite>/build/...             – its JavaScript chunks (existing files are kept, so the
                                  settings schemas and themes of the main build stay intact)
* <lite>/build/img/*.png       – chalkboard images used by RISE

Links of the form <lite>/rise/<path> are redirected to rise/index.html?path=<path> by
the site's 404.html.
"""
import shutil
import sys
from pathlib import Path

SKIP_DIRS = {"schemas", "themes"}
SKIP_FILES = {"service-worker.js"}


def main(src="rise-lite", lite="_site/lite"):
    src, lite = Path(src), Path(lite)
    if not (src / "rise" / "index.html").is_file():
        sys.exit(f"{src}/rise/index.html not found – run `npm ci && npm run build` in {src} first")
    (lite / "rise").mkdir(parents=True, exist_ok=True)
    for name in ("index.html", "jupyter-lite.json", "jupyter-lite.ipynb", "favicon.ico"):
        shutil.copy(src / "rise" / name, lite / "rise" / name)
    copied = 0
    for f in (src / "build").rglob("*"):
        rel = f.relative_to(src / "build")
        if f.is_dir() or rel.parts[0] in SKIP_DIRS or f.name in SKIP_FILES or f.suffix == ".map":
            continue
        target = lite / "build" / rel
        if not target.exists():
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy(f, target)
            copied += 1
    img = src / "node_modules" / "reveal.js-plugins" / "chalkboard" / "img"
    if img.is_dir():
        shutil.copytree(img, lite / "build" / "img", dirs_exist_ok=True)
    print(f"RISE app added to {lite} ({copied} new files)")


if __name__ == "__main__":
    main(*sys.argv[1:])
