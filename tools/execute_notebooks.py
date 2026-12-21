"""Execute every notebook under content/ so that the published copies contain outputs.

* Uses a normal CPython kernel (``python3``); the notebooks themselves are
  written to run unchanged in JupyterLite (Pyodide).
* Stores widget state, so sliders/plots are visible before the user runs anything.
* Restores the Pyodide kernelspec afterwards.
* Exits with an error if any cell fails – this is the "notebooks still run" test of CI.

Usage:  python tools/execute_notebooks.py [content-dir]
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import nbformat
from nbclient import NotebookClient
from nbclient.exceptions import CellTimeoutError

PYODIDE_KERNEL = {"name": "python", "display_name": "Python (Pyodide)", "language": "python"}


def execute(path: Path, attempts: int = 2) -> None:
    nb = nbformat.read(path, as_version=4)
    if nb.metadata.get("numtech", {}).get("execute", True) is False:
        print(f"  – {path}  (skipped: interactive form, tested in tests/test_tools.py)")
        return
    t0 = time.time()
    for attempt in range(1, attempts + 1):
        client = NotebookClient(nb, timeout=180, kernel_name="python3", store_widget_state=True,
                                resources={"metadata": {"path": str(path.parent)}})
        try:
            client.execute()
            break
        except CellTimeoutError:
            # rare stalls of the kernel/widget message exchange: retry once
            if attempt == attempts:
                raise
            print(f"  … {path}: timeout, retrying")
    nb.metadata["kernelspec"] = PYODIDE_KERNEL
    nbformat.write(nb, path)
    print(f"  ✔ {path}  ({time.time() - t0:.1f} s)")


def main(root: str = "content") -> int:
    failures = []
    for path in sorted(Path(root).rglob("*.ipynb")):
        if ".ipynb_checkpoints" in path.parts:
            continue
        try:
            execute(path)
        except Exception as exc:  # report every failing notebook, then fail
            failures.append(path)
            print(f"  ✘ {path}: {type(exc).__name__}: {str(exc)[-800:]}")
    if failures:
        print(f"{len(failures)} notebook(s) failed")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main(*sys.argv[1:]))
