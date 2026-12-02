"""`safetypulse calibrate --circuitkit-crosscheck`: memory release and the crosscheck JSON file (issues #114, #115).

The model loader, calibration and CircuitKIT are replaced by fakes, so these tests run on CPU in milliseconds and
need neither circuitkit nor a real model.
"""
from __future__ import annotations

import gc
import json
import sys
import types
import warnings
import weakref
from types import SimpleNamespace

import pytest
import torch

import safetypulse.calibrate as cal
import safetypulse.models as models


class _Model:
    """Stands in for the calibration model; only its lifetime matters here. Like a real torch model (modules,
    hooks) it sits in a reference cycle, so `del` alone does not free it: only `gc.collect()` after the last
    outside reference is gone does."""

    def __init__(self):
        self.self_ref = self


def _run_crosscheck(monkeypatch, tmp_path, result: dict):
    """Run the calibrate CLI with fakes; returns (exit code, whether the model was still alive at crosscheck)."""
    gc.collect()
    gc.disable()              # no automatic collection may hide the order of `del model` and `free()`
    model = _Model()
    alive = weakref.ref(model)
    holder = {"model": model}
    del model
    seen = {}

    def fake_load_model(name, dtype=None, revision=None):
        return holder.pop("model"), SimpleNamespace()   # hand over the only reference, as load_model does

    bundle = SimpleNamespace(layer=1, components=[SimpleNamespace(id="L1.mlp")],
                             reference=SimpleNamespace(model_dump=lambda: {}),
                             token_sets=SimpleNamespace(model_dump=lambda: {}))

    def fake_crosscheck(model_name, pairs, token_sets, bundle, k=None, seed=None):
        seen["model_alive"] = alive() is not None
        return result

    monkeypatch.setattr(models, "load_model", fake_load_model)
    monkeypatch.setattr(cal, "calibrate", lambda *a, **k: bundle)
    monkeypatch.setattr(cal, "load_pairs", lambda p: {"calib": [{}]})
    monkeypatch.setitem(sys.modules, "safetypulse.adapters.circuitkit",
                        types.SimpleNamespace(crosscheck=fake_crosscheck))
    parser = cal.argparse.ArgumentParser()
    cal.add_arguments(parser)
    args = parser.parse_args(["--model", "tiny", "--pairs", "p.jsonl", "--out", str(tmp_path),
                              "--circuitkit-crosscheck"])
    try:
        code = cal.run(args)
    finally:
        gc.enable()
    return code, seen["model_alive"]


def test_crosscheck_runs_after_the_calibration_model_is_released(monkeypatch, tmp_path):
    code, model_alive = _run_crosscheck(monkeypatch, tmp_path, {"overlap_at_k": 1, "jaccard_at_k": 1.0,
                                                                "spearman_abs": 0.5})
    assert code == 0
    assert not model_alive    # before the fix free(model) ran while `model` was still referenced


def test_free_with_objects_warns_and_releases_nothing():
    obj = _Model()
    ref = weakref.ref(obj)
    with pytest.warns(DeprecationWarning, match="del obj; free"):
        models.free(obj)
    assert ref() is obj       # still alive: the caller holds it
    del obj
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        models.free()         # the supported form: no warning, and it collects the cycle
    assert ref() is None


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_del_then_free_returns_cuda_memory():
    before = torch.cuda.memory_allocated()
    x = torch.empty(64 * 1024 * 1024, device="cuda")
    assert torch.cuda.memory_allocated() > before
    del x
    models.free()
    assert torch.cuda.memory_allocated() == before


def _strict(text: str):
    """json.loads that rejects the NaN / Infinity literals, as jq, JSON.parse and serde_json do."""
    def reject(name):
        raise ValueError(f"non-standard JSON constant {name}")
    return json.loads(text, parse_constant=reject)


def test_crosscheck_nan_is_written_as_null(monkeypatch, tmp_path, capsys):
    # spearman_abs is NaN when one of the two score vectors is constant
    result = {"overlap_at_k": 1, "jaccard_at_k": 1.0, "spearman_abs": float("nan"),
              "circuitkit_scores": {"L1.mlp": float("inf"), "L0.mlp": 0.25}}
    code, _ = _run_crosscheck(monkeypatch, tmp_path, result)
    assert code == 0
    written = _strict((tmp_path / "circuitkit_crosscheck.json").read_text(encoding="utf-8"))
    assert written["spearman_abs"] is None and written["circuitkit_scores"] == {"L1.mlp": None, "L0.mlp": 0.25}
    summary = _strict(capsys.readouterr().out.strip().splitlines()[-1])     # the CLI's stdout summary too
    assert summary["circuitkit_crosscheck"] == {"overlap_at_k": 1, "jaccard_at_k": 1.0, "spearman_abs": None}
