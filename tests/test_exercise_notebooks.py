"""Run the lecture and exercise notebooks with every worked solution revealed and many parameter variants.

Checks that all solutions execute without errors (they are hidden behind buttons in normal use)
and that every parameterized exercise works for 25 random variants.
"""
import os
from pathlib import Path

import nbformat
import pytest
from nbclient import NotebookClient

ROOT = Path(__file__).resolve().parents[1]
EXERCISES = sorted((ROOT / "content" / "exercises").glob("*.ipynb")) + \
    sorted((ROOT / "content" / "lectures").glob("*.ipynb"))

CHECK_VARIANTS = r'''
import numpy as np
_pairs = [(k, "render" + k[4:]) for k in list(globals()) if k.startswith("make") and "render" + k[4:] in globals()]
for _make, _render in _pairs:
    for _seed in range(25):
        globals()[_render](globals()[_make](np.random.default_rng(_seed)))
print("variants checked:", [p[0] for p in _pairs])
'''


@pytest.mark.parametrize("path", EXERCISES, ids=lambda p: p.name)
def test_exercise_notebook_solutions_run(path, monkeypatch):
    monkeypatch.setenv("NUMTECH_REVEAL_ALL", "1")
    monkeypatch.setenv("MPLBACKEND", "Agg")
    nb = nbformat.read(path, as_version=4)
    nb.cells.append(nbformat.v4.new_code_cell(CHECK_VARIANTS))
    NotebookClient(nb, timeout=300, kernel_name="python3", store_widget_state=True,
                   resources={"metadata": {"path": str(path.parent)}}).execute()
    errors = [o for c in nb.cells if c.cell_type == "code" for o in c.outputs
              if o.output_type == "error" or (o.output_type == "stream" and "Traceback" in o.text)]
    assert not errors
    # widget outputs (solutions) are stored in the widget state; look for tracebacks there too
    state = str(nb.metadata.get("widgets", ""))
    assert "Traceback" not in state and "'output_type': 'error'" not in state
