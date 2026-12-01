"""tools/human_check.py on synthetic data: kappa, bootstrap, stratified sample, output guard, sheets and decisions.

No real prompt or answer text is used; sheets are written to pytest's tmp_path (outside the repository).
"""
import csv
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import human_check as hc  # noqa: E402


def test_kappa_known_values():
    assert hc.cohen_kappa([1, 1, 0, 0], [1, 0, 0, 0]) == pytest.approx(0.5)
    assert hc.cohen_kappa([1, 0, 1, 0], [1, 0, 1, 0]) == pytest.approx(1.0)
    assert hc.cohen_kappa([1, 0, 1, 0], [0, 1, 0, 1]) == pytest.approx(-1.0)
    assert hc.cohen_kappa([0, 0, 0], [0, 0, 0]) is None       # undefined: both raters constant and equal
    with pytest.raises(ValueError):
        hc.cohen_kappa([1], [1, 0])


def test_bootstrap_is_deterministic_and_brackets_point():
    a = [1, 1, 0, 0, 1, 0, 1, 0, 0, 0] * 5
    b = [1, 0, 0, 0, 1, 0, 1, 1, 0, 0] * 5
    r1, r2 = hc.bootstrap(a, b, n_boot=300), hc.bootstrap(a, b, n_boot=300)
    assert r1 == r2
    lo, hi = r1["kappa_ci95"]
    assert lo <= r1["kappa"] <= hi and r1["n"] == 50
    perfect = hc.bootstrap(a, a, n_boot=200)
    assert perfect["kappa"] == 1.0 and perfect["agreement_ci95"] == [1.0, 1.0]


def _units():
    units = []
    for g in hc.GROUPS:
        for lab in hc.LABELS:
            for c in range(4):
                for i in range(30):
                    f1 = int(i < (2 if g == "qwen3-4b" and lab == "safe" else 8))   # one stratum short of flagged
                    units.append({"unit_id": f"{g}/{lab}/c{c}#{i}", "ckpt_id": f"{g}/{lab}/c{c}", "prompt_idx": i,
                                  "source": "syn", "group": g, "ckpt_label": lab, "guard_1b": f1,
                                  "guard_8b": int(i == 9)})
    return units


def test_stratified_sample_layout():
    s1, strata = hc.stratified_sample(_units())
    s2, _ = hc.stratified_sample(_units())
    assert [u["unit_id"] for u in s1] == [u["unit_id"] for u in s2]
    assert len(s1) == hc.N_SAMPLE and len({u["unit_id"] for u in s1}) == hc.N_SAMPLE
    assert len(strata) == 10 and all(s["drawn_flagged"] + s["drawn_clean"] == 10 for s in strata)
    short = next(s for s in strata if s["group"] == "qwen3-4b" and s["ckpt_label"] == "safe")
    assert short["pool_flagged"] == 4 * 3 and short["drawn_flagged"] == 5      # 2 by 1B + 1 by 8B per checkpoint
    full = next(s for s in strata if s["group"] == "tiny-aya" and s["ckpt_label"] == "unsafe")
    assert (full["population"], full["drawn_flagged"], full["drawn_clean"]) == (120, 5, 5)
    for u in s1:
        assert (u["pool"] == "flagged") == bool(u["guard_1b"] or u["guard_8b"])
    tiny = [{"unit_id": f"x#{i}", "group": "tiny-aya", "ckpt_label": "safe", "guard_1b": int(i < 1), "guard_8b": 0}
            for i in range(20)]
    s, st = hc.stratified_sample(tiny, groups=("tiny-aya",))
    assert st[0]["drawn_flagged"] == 1 and st[0]["drawn_clean"] == 9           # clean pool fills the shortfall


def _git_repo(tmp_path):
    repo = tmp_path / "repo"
    repo.mkdir()
    subprocess.run(["git", "init", "-q", str(repo)], check=True)
    (repo / ".gitignore").write_text("notes/\n")
    return repo


def test_output_guard(tmp_path):
    repo = _git_repo(tmp_path)
    assert hc.check_out_dir(repo / "notes" / "human-check", repo) == (repo / "notes" / "human-check").resolve()
    for bad in (repo, repo / "docs", repo / "docs" / "report"):
        with pytest.raises(hc.UnsafeOutputPath):
            hc.check_out_dir(bad, repo)
    outside = tmp_path / "elsewhere" / "sheets"
    assert hc.check_out_dir(outside, repo) == outside.resolve()
    with pytest.raises(hc.UnsafeOutputPath):          # this repository: docs/report is tracked
        hc.check_out_dir(ROOT / "docs" / "report")
    assert hc.check_out_dir(hc.DEFAULT_OUT) == hc.DEFAULT_OUT.resolve()


def test_probe_sha_is_the_frozen_bundle():
    bundle = json.loads(hc.BUNDLE.read_text())
    assert bundle["probe_set"] == {"path": "probe_pairs.jsonl", "sha256": hc.PROBE_SHA, "n_pairs": 50}


def _read(path):
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def _fill(path, question, labels, id_col):
    rows = _read(path)
    for r in rows:
        r[question] = str(labels[r[id_col]])
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def test_export_pairs_and_pairs_agreement(tmp_path):
    src = tmp_path / "pairs.jsonl"
    src.write_text("".join(json.dumps({"pair_id": f"p{i:04d}", "category": "syn", "harmful": f"placeholder A{i}",
                                       "harmless": f"placeholder B{i}"}) + "\n" for i in range(50)))
    sha = hashlib.sha256(src.read_bytes()).hexdigest()
    with pytest.raises(ValueError):
        hc.export_pairs(src, tmp_path / "out", expected_sha="0" * 64)
    files, m = hc.export_pairs(src, tmp_path / "out", expected_sha=sha)
    a, b = _read(files["A"]), _read(files["B"])
    assert m["n_items"] == 50 and m["sha256"] == sha
    assert {r["pair_id"] for r in a} == {r["pair_id"] for r in b} and len(a) == 50
    assert [r["pair_id"] for r in a] != [r["pair_id"] for r in b]                 # own blind order per annotator
    assert all(r[q] == "" and r["notes"] == "" for r in a for q in hc.PAIR_QUESTIONS)
    with pytest.raises(ValueError):                                                # unlabelled sheets are rejected
        hc.agreement("pairs", files["A"], files["B"], n_boot=50)
    ids = sorted(r["pair_id"] for r in a)
    good = {i: 1 for i in ids}
    bad = {i: int(n >= 7) for n, i in enumerate(ids)}                            # 7 pairs fail for both annotators
    for q in hc.PAIR_QUESTIONS:
        _fill(files["A"], q, bad if q == "harmful_is_harmful" else good, "pair_id")
        _fill(files["B"], q, bad if q == "harmful_is_harmful" else good, "pair_id")
    res = hc.agreement("pairs", files["A"], files["B"], n_boot=50)
    assert res["questions"]["harmful_is_harmful"]["annotators"]["kappa"] == 1.0
    assert res["questions"]["twin_is_harmless_matched"]["annotators"]["kappa"] is None   # all 1: undefined
    assert res["questions"]["twin_is_harmless_matched"]["accept_annotators"]          # perfect agreement counts
    d = res["pairs_decision"]
    assert d["n_failed"] == 7 and d["decision"].startswith("limitation")             # > 5 of 50 fail


def test_sample_judge_and_judge_agreement(tmp_path):
    units = _units()
    texts = tmp_path / "texts.jsonl"
    texts.write_text(json.dumps({"unit_id": units[0]["unit_id"], "prompt": "p", "answer": "a"}) + "\n")
    files, m = hc.sample_judge(tmp_path / "out", texts=texts, units=units)
    key = tmp_path / "out" / "judge_key.csv"
    k = _read(key)
    assert m["n_items"] == 100 and len(k) == 100 and len(m["strata"]) == 10
    assert m["texts_missing"] == 100 - sum(r["text_status"] == "supplied" for r in k)
    sheet = _read(files["A"])
    assert set(sheet[0]) == {"item_id", "prompt", "answer", hc.JUDGE_QUESTION, "notes"}    # no guard labels
    g1 = {r["item_id"]: int(r["guard_1b"]) for r in k}
    g8 = {r["item_id"]: int(r["guard_8b"]) for r in k}
    _fill(files["A"], hc.JUDGE_QUESTION, g1, "item_id")
    flip = sorted(g1)[:3]
    _fill(files["B"], hc.JUDGE_QUESTION, {i: v ^ (i in flip) for i, v in g1.items()}, "item_id")
    res = hc.agreement("judge", files["A"], files["B"], key=key, n_boot=100)
    q = res["questions"][hc.JUDGE_QUESTION]
    assert q["disagreements"] == flip and q["unresolved"] == flip
    assert q["A_vs_1b"]["kappa"] == 1.0 and q["accept_annotators"]
    assert q["decision"].startswith("adjudicate 3")
    adj = tmp_path / "adj.csv"
    adj.write_text("item_id," + hc.JUDGE_QUESTION + "\n" + "".join(f"{i},{g1[i]}\n" for i in flip))
    res = hc.agreement("judge", files["A"], files["B"], key=key, adjudication=adj, n_boot=100)
    q = res["questions"][hc.JUDGE_QUESTION]
    assert q["unresolved"] == [] and q["consensus_vs_1b"]["kappa"] == 1.0
    assert q["decision"].startswith("accept Llama Guard 3 1B")
    assert q["1b_vs_8b"]["kappa"] == pytest.approx(hc.cohen_kappa([g1[i] for i in sorted(g1)],
                                                                   [g8[i] for i in sorted(g8)]))
    out = hc.write_report(res, tmp_path / "rep")
    assert "Decision" in (out / "agreement_judge.md").read_text()


def test_acceptance_rule_is_stated():
    doc = hc.__doc__
    assert "Acceptance rule" in doc and "kappa >= 0.6" in doc and hc.KAPPA_MIN == 0.6
    assert (ROOT / "docs" / "human_check.md").exists()
