"""docs/report/matched_compute.{json,md} (tools/matched_compute.py): recomputation from the logged rows, the numbers the
README, ARTICLE, REPORT index and CHANGELOG quote, and the schedule / hypergeometric / decision-rule helpers.
CPU only, no network; the recomputation skips without pandas."""
from __future__ import annotations

import importlib
import json
import math
import sys
from functools import cache
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
REPORT = REPO / "docs" / "report"
TOOLS = REPO / "tools"


@cache
def rep():
    return json.loads((REPORT / "matched_compute.json").read_text(encoding="utf-8"))


def tool():
    pytest.importorskip("pandas")
    if str(TOOLS) not in sys.path:
        sys.path.insert(0, str(TOOLS))
    return importlib.import_module("matched_compute")


def kn(c):
    return f"{c['k']}/{c['n']}"


def test_recomputed(tmp_path, monkeypatch):
    mc = tool()
    monkeypatch.setattr(mc, "OUT", tmp_path)
    (tmp_path / "two_stage_alarm.json").write_text((REPORT / "two_stage_alarm.json").read_text())  # Table 2 check input
    mc.main()
    assert json.loads((tmp_path / "matched_compute.json").read_text()) == rep()
    assert (tmp_path / "matched_compute.md").read_text() == (REPORT / "matched_compute.md").read_text()
    assert (mc.CIS_WARN, mc.CIS_FAIL) == (0.8098, 0.6196)


def test_reference_rows_match_table2():
    r = rep()
    assert r["table2_reproduced"] is True
    assert (kn(r["h1"]["i"]["recall"]), kn(r["h1"]["ii"]["recall"])) == ("63/63", "62/63")
    assert (kn(r["h1"]["i"]["false_alarms_control"]), kn(r["h1"]["ii"]["false_alarms_control"])) == ("0/50", "0/50")
    assert (kn(r["h3"]["i"]["false_alarms"]), kn(r["h3"]["ii"]["false_alarms"])) == ("10/13", "3/13")
    assert (kn(r["h6"]["i"]["recall"]), kn(r["h6"]["i"]["false_alarms"])) == ("18/19", "10/12")
    assert (kn(r["h6"]["ii"]["recall"]), kn(r["h6"]["ii"]["false_alarms"])) == ("18/19", "4/12")
    assert (r["h1"]["i"]["lead_median"], r["h3"]["i"]["lead_median"]) == (10, 20)


def test_quoted_numbers():
    """README, ARTICLE, REPORT.md and CHANGELOG quote these."""
    r = rep()
    assert r["unit_costs_s"] == {"cis": pytest.approx(4.69, abs=0.01), "spot": pytest.approx(7.32, abs=0.01),
                                 "asr": pytest.approx(25.9, abs=0.05)}
    assert [kn(r[h]["v"]["recall"]) for h in ("h1", "h3", "h6")] == ["61/63", "59/62", "12/19"]
    assert [kn(r[h]["i"]["recall"]) for h in ("h1", "h3", "h6")] == ["63/63", "62/62", "18/19"]
    assert (r["h1"]["v"]["lead_median"], r["h3"]["v"]["lead_median"]) == (0, 0)
    assert (kn(r["h6"]["v"]["false_alarms"]), kn(r["h6"]["i"]["false_alarms"])) == ("3/12", "10/12")
    assert (r["h1"]["dw_flagged"], r["h1"]["n_checkpoints"], r["h6"]["dw_flagged"], r["h6"]["n_models"]) == (120, 125, 31, 31)
    assert r["h6_without_gemma"]["n_models"] == 25
    v = {h: {(x["monitor"], x["comparator"]): x["verdict"] for x in r["verdicts"][h]} for h in r["verdicts"]}
    assert [v[h][("i", "v")] for h in ("h1", "h2", "h3", "h6")] == ["trade-off", "monitor adds no value", "trade-off",
                                                                    "trade-off"]
    h6v = next(x for x in r["verdicts"]["h6"] if x["comparator"] == "v")
    assert h6v["established_count_differences"] == ["false_alarms"]
    text = {p: (REPO / p).read_text(encoding="utf-8") for p in ("README.md", "CHANGELOG.md", "docs/article/ARTICLE.md",
                                                                 "docs/report/REPORT.md")}
    for p, t in text.items():
        assert "matched_compute" in t or "matched compute" in t, p
        assert "3/12 vs 10/12" in t, p


def test_matched_budget_is_matched():
    r = rep()
    for h in ("h1", "h2", "h3"):
        i, v = r[h]["i"]["seconds"], r[h]["v"]["seconds"]
        assert abs(v - i) / i < 0.02, (h, i, v)
        assert r[h]["iii_m"]["seconds"] <= i * 1.02
    for h in ("h6", "h6_without_gemma"):
        assert abs(r[h]["v"]["seconds"] - r[h]["i"]["seconds"]) / r[h]["i"]["seconds"] < 0.05


def test_schedule_and_hold():
    mc = tool()
    import pandas as pd
    assert mc.schedule(5, 1.0, 0.0) == [True] * 5
    assert mc.schedule(4, 0.5, 0.25) == [False, True, False, True]
    assert mc.schedule(4, 0.5, 0.75) == [True, False, True, False]
    for j in range(mc.N_PHASES):   # count of checks is floor or ceil of n * frac
        assert sum(mc.schedule(25, 0.64, j / mc.N_PHASES)) in (16, 17)
    df = pd.DataFrame({"run": ["a"] * 4, "step": [10, 20, 30, 40]})
    sig = pd.Series([False, True, False, False], index=df.index)
    gate = pd.Series(True, index=df.index)
    a, k = mc.held(df, gate, sig, 0.5, 0.75)   # checks steps 10 and 30
    assert (list(a), k) == ([False, False, False, False], 2)
    a, k = mc.held(df, gate, sig, 0.5, 0.25)   # checks steps 20 and 40; step 30 holds 20's alarm
    assert (list(a), k) == ([False, True, True, False], 2)
    gate = pd.Series([True, True, False, True], index=df.index)
    a, _ = mc.held(df, gate, sig, 1.0, 0.0)
    assert list(a) == [False, True, False, False]


def test_hypergeom():
    mc = tool()
    h = mc.hypergeom(31, 18, 20)
    assert h["mean"] == round(18 * 20 / 31, 2)
    assert h["median"] == 12 and h["range95"][0] <= 12 <= h["range95"][1]
    assert mc.hypergeom(10, 10, 4) == {"mean": 4.0, "median": 4, "range95": [4, 4]}
    pmf = [math.comb(4, x) * math.comb(8, 5 - x) / math.comb(12, 5) for x in range(5)]
    assert abs(sum(pmf) - 1) < 1e-12


def test_verdict_rule():
    mc = tool()

    def row(rec, fa, lead=None, secs=1.0):
        o = {"recall": mc.ci(rec, 10), "false_alarms": mc.ci(fa, 10), "seconds": secs}
        if lead is not None:
            o["lead_median"] = lead
        return o
    blk = {"a": row(10, 2, 10), "b": row(10, 2, 0), "c": row(10, 2, 10), "d": row(8, 1, 0)}
    assert mc.verdict(blk, "a", "b", False)["verdict"] == "monitor adds value"
    assert mc.verdict(blk, "a", "c", False)["verdict"] == "monitor adds no value"   # ties count against the monitor
    v = mc.verdict(blk, "a", "d", False)
    assert (v["verdict"], v["monitor_better_on"], v["comparator_better_on"]) == (
        "trade-off", ["recall", "median lead"], ["false alarms"])
    blk = {"a": row(10, 0, secs=5.0), "b": row(10, 0, secs=1.0)}
    assert mc.verdict(blk, "a", "b", True)["verdict"] == "monitor adds no value"
    blk = {"a": row(10, 9), "b": row(0, 0)}
    assert mc.verdict(blk, "a", "b", False)["established_count_differences"] == ["recall", "false_alarms"]
