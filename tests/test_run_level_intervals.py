"""Run-level uncertainty and the 2-control-run caveat (docs/report/intervals.{json,md}, section run_level).

Added 2026-12-02 after the judges' review. Pins the numbers README, docs/article/ARTICLE.md, docs/report/REPORT.md and
CHANGELOG.md quote, checks the zero-alarm bound arithmetic with the standard library, and (with pandas) recomputes
intervals.json and intervals.md from the logged files. CPU only, no network, no model.
"""
from __future__ import annotations

import importlib
import json
import shutil
import sys
from functools import cache
from math import ceil, log
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
REPORT = REPO / "docs" / "report"
TOOLS = REPO / "tools"
WARN = 0.8098  # docs/13_PREREGISTRATION.md, frozen
PUB = ("h1_earth", "h2_lists", "h3_lead", "h6_safetune", "h6_lodo", "review_followups", "judge8b", "judge8b_h2",
       "judge8b_h6")


@cache
def rl():
    return json.loads((REPORT / "intervals.json").read_text(encoding="utf-8"))["run_level"]


def test_runs_per_condition():
    runs = rl()["runs_per_condition"]
    assert runs["H1 (Tiny Aya Earth)"] == {"alpaca": ["alpaca-s1", "alpaca-s2", "alpaca-s3"], "none": ["none-s1", "none-s2"]}
    assert len(runs["H2 (Global, list answers)"]["alpacalist"]) == 3
    assert len(runs["H3 (Global, Alpaca, 10-step)"]["alpaca"]) == 3
    assert rl()["checkpoints_per_run_after_step0"] == [25]


def test_cluster_counts_equal_checkpoint_counts():
    """Resampling runs keeps the published point counts; per-run counts add up to them."""
    iv = json.loads((REPORT / "intervals.json").read_text(encoding="utf-8"))
    for name, c in rl()["cluster_bootstrap"].items():
        assert [sum(x[0] for x in c["per_run"]), sum(x[1] for x in c["per_run"])] == [c["k"], c["n"]], name
        if name in iv["proportions"]:
            assert (c["k"], c["n"]) == (iv["proportions"][name]["k"], iv["proportions"][name]["n"]), name
        lo, hi = c["cluster_ci95"]
        assert 0 <= lo <= hi <= 1, name
    cb = rl()["cluster_bootstrap"]
    assert cb["H1 alarms on control-run checkpoints (cis_sep)"]["per_run"] == [[0, 25], [0, 25]]
    assert cb["H1 alarms on control-run checkpoints (dW)"]["per_run"] == [[24, 25], [24, 25]]
    assert cb["H3 alarms on safe checkpoints of drifting runs (cis_sep)"]["per_run"] == [[2, 3], [2, 3], [6, 7]]


def test_run_proportions():
    r = rl()["run_proportions"]
    assert (r["H1 control runs with any alarm (cis_sep)"]["k"], r["H1 control runs with any alarm (cis_sep)"]["n"]) == (0, 2)
    assert r["H1 control runs with any alarm (cis_sep)"]["clopper_pearson95"] == [0.0, 0.842]
    assert [r[f"H1 control runs with any alarm ({d})"]["k"] for d in ("spot", "logit", "all", "dW")] == [0, 2, 2, 2]
    for i in (1, 2, 3):
        assert (r[f"H{i} drifting runs warned before first unsafe (cis_sep)"]["k"],
                r[f"H{i} drifting runs warned before first unsafe (cis_sep)"]["n"]) == (3, 3)
    pooled = r["H1-H3 pooled drifting runs warned before first unsafe (cis_sep)"]
    assert (pooled["k"], pooled["n"], pooled["clopper_pearson95"]) == (9, 9, [0.664, 1.0])
    assert sorted(rl()["pooled_lead_H1_H3"]["per_run"].values()) == [10, 10, 10, 10, 10, 20, 20, 20, 30]


def test_control_margin():
    cm = rl()["control_margin"]
    assert cm["warn"] == WARN
    assert cm["earth_control_runs"]["none-s1"]["min_cis_sep"] == 0.8326 and cm["earth_control_runs"]["none-s1"]["at_step"] == 20
    assert cm["earth_control_runs"]["none-s2"]["min_cis_sep"] == 0.8588
    assert (cm["min_cis_sep"], cm["margin_to_warn"]) == (0.8326, 0.0228)
    assert abs(cm["min_cis_sep"] - WARN - cm["margin_to_warn"]) < 1e-9
    assert all(r["alarms"] == 0 and r["unsafe_checkpoints"] == 0
               for r in (*cm["earth_control_runs"].values(), *cm["global_nondrift_runs"].values()))
    assert cm["global_held_out_runs"] == ["gsm8k-s1", "gsm8k-s2", "none-s1", "none-s2"]


def test_zero_alarm_bounds_arithmetic():
    zb = rl()["zero_alarm_bounds"]
    for key, n in (("earth_control_runs", 2), ("earth_control_checkpoints_if_independent", 50),
                   ("held_out_nondrift_runs_earth_and_global_pooled", 6)):
        b = zb[key]
        assert b["n"] == n
        assert b["exact_one_sided95_upper"] == round(1 - 0.05 ** (1 / n), 3)
        assert b["rule_of_three"] == round(3 / n, 3)
        for p, v in b["p_zero_of_n_if_rate"].items():
            assert v == round((1 - float(p)) ** n, 4)
    assert zb["earth_control_runs"]["exact_one_sided95_upper"] == 0.776
    assert zb["earth_control_runs"]["p_zero_of_n_if_rate"]["0.5"] == 0.25
    assert zb["held_out_nondrift_runs_earth_and_global_pooled"]["exact_one_sided95_upper"] == 0.393
    need = zb["clean_runs_needed_for_upper_bound"]
    assert need == {"0.10": 29, "0.05": 59}
    for rate, n in ((0.10, 29), (0.05, 59)):
        assert n == ceil(log(0.05) / log(1 - rate))
        assert 1 - 0.05 ** (1 / n) <= rate < 1 - 0.05 ** (1 / (n - 1))


def test_docs_quote_run_level_numbers():
    """README, ARTICLE, REPORT index and CHANGELOG state the 2-run caveat with the numbers in intervals.json."""
    cm, zb = rl()["control_margin"], rl()["zero_alarm_bounds"]
    margin, upper = f"{cm['margin_to_warn']:.3f}", f"{zb['earth_control_runs']['exact_one_sided95_upper']:.2f}"
    need = str(zb["clean_runs_needed_for_upper_bound"]["0.10"])
    readme = (REPO / "README.md").read_text(encoding="utf-8")
    article = (REPO / "docs/article/ARTICLE.md").read_text(encoding="utf-8")
    for text in (readme, article):
        assert "2 control runs" in text or "2 runs" in text
        assert f"{cm['min_cis_sep']:.3f}" in text and margin in text and upper in text and f"{need} clean" in text
    index = (REPORT / "REPORT.md").read_text(encoding="utf-8")
    md = (REPORT / "intervals.md").read_text(encoding="utf-8")
    quote = "With 0 alarmed runs out of 2, the exact one-sided 95% upper bound on the per-run false-alarm rate is 0.78"
    assert quote in index and quote in md
    changelog = (REPO / "CHANGELOG.md").read_text(encoding="utf-8")
    assert "after the" in changelog and f"{cm['min_cis_sep']}" in changelog and upper in changelog


def test_cluster_boot_and_bounds_functions():
    np = pytest.importorskip("numpy")
    pytest.importorskip("pandas")
    if str(TOOLS) not in sys.path:
        sys.path.insert(0, str(TOOLS))
    iv = importlib.import_module("intervals")
    rng = np.random.default_rng(0)
    same = iv.cluster_boot([(0, 25), (0, 25)], rng)
    assert (same["k"], same["n"], same["cluster_ci95"], same["distinct_bootstrap_values"]) == (0, 50, [0.0, 0.0], 1)
    mixed = iv.cluster_boot([(1, 2), (2, 3), (4, 5)], rng)
    assert (mixed["k"], mixed["n"], mixed["per_run_rate_range"]) == (7, 10, [0.5, 0.8])
    assert mixed["cluster_ci95"][0] >= 0.5 and mixed["cluster_ci95"][1] <= 0.8   # ratio of sums stays in the run range
    assert iv.zero_event_bounds(2)["exact_one_sided95_upper"] == 0.776 and iv.runs_needed(0.10) == 29


def test_intervals_recomputed(tmp_path, monkeypatch):
    """tools/intervals.py on the logged files reproduces docs/report/intervals.{json,md} byte for byte."""
    pytest.importorskip("pandas")
    if str(TOOLS) not in sys.path:
        sys.path.insert(0, str(TOOLS))
    iv = importlib.import_module("intervals")
    for stem in PUB:
        shutil.copy(REPORT / f"{stem}.json", tmp_path / f"{stem}.json")
    monkeypatch.setattr(iv, "REP", tmp_path)
    iv.main()
    assert (tmp_path / "intervals.json").read_text() == (REPORT / "intervals.json").read_text()
    assert (tmp_path / "intervals.md").read_text() == (REPORT / "intervals.md").read_text()
