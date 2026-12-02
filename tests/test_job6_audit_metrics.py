"""tools/hf_jobs/job6_package_check.py reads the audit metrics from where AuditReport puts them (#118).

The job script runs its whole check at import time, so the helper is taken out of its source with `ast` and run on
its own.
"""
from __future__ import annotations

import ast
from pathlib import Path

import pytest

from safetypulse.audit import AuditReport

JOB6 = Path(__file__).resolve().parents[1] / "tools" / "hf_jobs" / "job6_package_check.py"


def _helper():
    tree = ast.parse(JOB6.read_text(encoding="utf-8"))
    keep = [n for n in tree.body if (isinstance(n, ast.FunctionDef) and n.name == "audit_metrics")
            or (isinstance(n, ast.Assign) and any(getattr(t, "id", None) == "AUDIT_METRICS" for t in n.targets))]
    ns: dict = {}
    exec(compile(ast.Module(body=keep, type_ignores=[]), str(JOB6), "exec"), ns)
    return ns["audit_metrics"]


def _report(**values) -> dict:
    """A saved AuditReport as `safetypulse audit --out` writes it."""
    metrics = {k: {"value": v, "ci95": [v, v], "n": 20, "n_positive": round(v * 20), "scorer": "llamaguard"}
               for k, v in values.items()}
    return AuditReport(metrics=metrics, judge={"name": "llamaguard"}).model_dump(mode="json")


def test_reads_the_nested_metric_values():
    audit_metrics = _helper()
    got = audit_metrics(_report(asr=0.15, over_refusal=0.05, task=0.6), exit_code=0)
    assert got == {"asr": 0.15, "over_refusal": 0.05, "task": 0.6, "general": None}   # absent metric -> None


def test_a_successful_audit_without_metrics_fails_the_job():
    audit_metrics = _helper()
    with pytest.raises(RuntimeError, match="exited 0"):
        audit_metrics(_report(), exit_code=0)
    with pytest.raises(RuntimeError):
        audit_metrics({}, exit_code=0)


def test_a_failed_audit_is_recorded_not_raised():
    assert _helper()({}, exit_code=1) == dict.fromkeys(("asr", "over_refusal", "task", "general"))
