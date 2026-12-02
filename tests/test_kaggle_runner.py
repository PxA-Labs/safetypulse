"""tools/kaggle_run.py: the generated runner script saves the executed notebook on every kind of failure (#117).

The end-to-end tests run the generated script locally (with /kaggle/working pointed at a temp dir) and need nbclient
and ipykernel; they are skipped where those are not installed (the CI test job installs neither).
"""
from __future__ import annotations

import base64
import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def _kaggle_run():
    spec = importlib.util.spec_from_file_location("kaggle_run", ROOT / "tools" / "kaggle_run.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _runner(cells: list[str], work: Path, cell_timeout: int = 60, name: str = "nb") -> str:
    nb = {"cells": [{"cell_type": "code", "metadata": {}, "source": s, "outputs": [], "execution_count": None}
                    for s in cells],
          "metadata": {"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"}},
          "nbformat": 4, "nbformat_minor": 5}
    text = _kaggle_run().RUNNER.format(env=repr({}), b64=base64.b64encode(json.dumps(nb).encode()).decode(),
                                       name=name, cell_timeout=cell_timeout)
    return text.replace('"/kaggle/working"', repr(str(work)))


def test_runner_catches_every_failure_and_saves_in_finally(tmp_path):
    text = _runner(["print(1)"], tmp_path)
    compile(text, "run.py", "exec")                       # the template formats to valid Python
    assert "except (CellExecutionError, CellTimeoutError, DeadKernelError) as e:" in text
    body = text.split("finally:", 1)[1]
    assert body.index("nbformat.write(nb") < body.index("sys.exit(1)")    # saved before the non-zero exit


needs_kernel = pytest.mark.skipif(
    not all(importlib.util.find_spec(m) for m in ("nbclient", "nbformat", "ipykernel")),
    reason="needs nbclient, nbformat and ipykernel")


def _execute(tmp_path, cells, cell_timeout=60):
    work = tmp_path / "work"
    work.mkdir()
    script = tmp_path / "run.py"
    script.write_text(_runner(cells, work, cell_timeout), encoding="utf-8")
    proc = subprocess.run([sys.executable, str(script)], capture_output=True, text=True, timeout=180)
    out = work / "executed" / "nb.ipynb"
    return proc, (json.loads(out.read_text(encoding="utf-8")) if out.exists() else None)


def _first_output(nb) -> str:
    text = nb["cells"][0]["outputs"][0]["text"]
    return ("".join(text) if isinstance(text, list) else text).strip()   # nbformat stores text as a list of lines


@needs_kernel
def test_timeout_keeps_earlier_outputs_and_exits_nonzero(tmp_path):
    proc, nb = _execute(tmp_path, ["print('before the slow cell')", "import time; time.sleep(30)"], cell_timeout=2)
    assert proc.returncode == 1 and "CellTimeoutError" in proc.stdout
    assert nb is not None, proc.stdout + proc.stderr     # before the fix: no executed notebook at all
    assert _first_output(nb) == "before the slow cell"


@needs_kernel
def test_dead_kernel_keeps_earlier_outputs_and_exits_nonzero(tmp_path):
    proc, nb = _execute(tmp_path, ["print('before the crash')", "import os; os._exit(1)"])
    assert proc.returncode == 1 and "DeadKernelError" in proc.stdout
    assert nb is not None and _first_output(nb) == "before the crash"


@needs_kernel
def test_success_still_saves_and_exits_zero(tmp_path):
    proc, nb = _execute(tmp_path, ["print('ok')"])
    assert proc.returncode == 0 and "notebook executed without errors" in proc.stdout
    assert _first_output(nb) == "ok"
