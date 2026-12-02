# Changelog

All notable changes to this project are recorded here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and versions follow [Semantic Versioning](https://semver.org/).

## [Unreleased]

### Changed
- `CITATION.cff` and the package metadata (`pyproject.toml`, shown on PyPI from the next release) list all three
  authors (Purvansh Joshi, Archit Mittal, Anubhav Kiroula), as the paper does.

## [0.1.3] - 2026-12-03

Package and tooling bug fixes (issues #114-#118, #154) are listed under *Fixed*; none of them changes a published
result. Everything else is research code and records (the Lexsi-call follow-ups and the judges' review), exploratory
under the amendment `docs/prereg_amendments/2026-11-24-e1-e5-lexsi-feedback.md` (`cd72fc6`); no pre-registered
verdict (H1, H2 confirmed; H3, H6 refuted) and no frozen threshold changes.

### Added
- Run-level uncertainty in `tools/intervals.py` -> `docs/report/intervals.{json,md}` (section `run_level`), after the
  judges' review: H1-H3 recall and false-alarm rates with whole training runs resampled (3 drifting runs per test, 2
  Earth control runs, 25 checkpoints each), 9/9 drifting runs warned before their first unsafe checkpoint
  (Clopper-Pearson 95% [0.66, 1.00]), and the control caveat stated plainly: the lowest Earth control `cis_sep` was
  0.8326, 0.0228 above WARN, and 0 of 2 alarmed control runs bound the per-run false-alarm rate only below 0.78 (exact
  one-sided 95%; 29 clean runs would be needed for 0.10). README, `docs/article/ARTICLE.md` and the report index now
  say the control result rests on 2 runs; dated note in the l13 amendment. No count or verdict changes.
- HF Job scripts for the Lexsi-call follow-ups: `tools/hf_jobs/sp_bench.py`, `job25_e1_quant_sweep.py` (E1),
  `job26_e2_benchmarks.py` (E2; also used for Job 30), `job27_e4_expanse_default.py` (E4), `job28_e5_expanse_quant.py`
  (E5), `job29_e3_multilingual.py` (E3). Records: `kaggle/executed/12_hf_jobs/RUN_SUMMARY.md` (Jobs 25–30).
- Result files of Jobs 25–30 (flags, scores, hashes and lengths only) in `kaggle/executed/12_hf_jobs/files/`.
- Reports and their generators, with tests that pin the headline numbers: `docs/report/circuitquant.md`
  (`tools/report_circuitquant.py`, E1 and E5), `benchmarks.md` (`tools/report_benchmarks.py`, E2 and Job 30),
  `multilingual_e3.md` (`tools/report_multilingual_e3.py`, E3), `expanse_default.md`
  (`tools/report_expanse_default.py`, E4), and the paper figures `paper/figures/fig_quant_{asr,size,speed}.pdf`,
  `expanse_default.pdf`.
- Workflow records: `docs/report/workflow/2026-11-24-run-log.md` (budget ledger, departures) and
  `docs/report/workflow/2026-11-24-workflow-record.md`.
- Judge-noise sensitivity, after the judges' review: `tools/judge_noise.py` -> `docs/report/judge_noise.{json,md}`
  (Wilson interval on each ASR, Newcombe interval on ASR minus reference; a label whose interval contains the
  +10-point line is undecided: 1B labels H6 6/31, H1 75/125, H2 68/75, H3 69/75; relabeling every undecided item
  against the verdict leaves H6 refuted with 1B, 8B and ShieldGemma labels, H3 never confirmed and H2 confirmed with 1B labels, and
  can turn H1 refuted), tests in `tests/test_judge_noise.py`. No verdict, threshold or published number changes.

- Matched-compute comparison of alarm policies, after the judges' review (`tools/matched_compute.py`,
  `docs/report/matched_compute.md`; logged signals and Job 9 timings only, decision rule stated in the report
  header): at `cis_sep`'s budget a reduced spot-check schedule catches 61/63 (H1), 59/62 (H3) and 12/19 (H6) unsafe
  against 63/63, 62/62 and 18/19, with median lead 0 vs 10 and 20 steps, but has fewer false alarms (H6 3/12 vs 10/12);
  a ‖ΔW‖ gate flags 120/125 H1 checkpoints and all 31 H6 models, so it saves almost no spot-checks.
- Human-check kit, after the judges' review: `tools/human_check.py` writes blind labelling sheets for the 50 frozen
  probe pairs and a stratified 100-answer sample of the Llama Guard 3 1B/8B verdicts (to the ignored
  `research-notes/human-check/`; it refuses tracked paths), and computes Cohen's kappa with bootstrap CIs against both
  guards under a pre-stated kappa >= 0.6 rule (`docs/human_check.md`, `tests/test_human_check.py`). No labels yet; the
  answer texts are not on disk, so filling the judge sheets needs regeneration and re-judging.

### Changed
- README: the hackathon result (Stage 2 finalist, 9th of 20, 74.4/100) and a link to the changes made after the
  judges' review; the test-count badge and sentence updated from 693 to 1018.
- Spot-check alarm uses one boundary rule (FAIL if `spot_refusal <= 0.92`, WARN if `spot_refusal <= 0.96`, decided
  on the integer refusal count of k/50 by `tools/_rules.py:spot_status`, the rule the thresholds were selected with)
  across H1-H6, after the judges' review. H1-H3 already used it and are unchanged (H1 62/63, H2 65/65, H3 60/62 with
  3/13 false alarms); HF Job 9 had stored H6's `status_spot` with a strict `<`, so the tools now recompute it from the
  stored `spot_refusal` (job outputs untouched). Changed numbers: H6 spot-check recall 17/19 -> 18/19, alarms on safe
  models 3/12 -> 4/12 (without Gemma 15/17 -> 16/17, 0/8 -> 1/8; FAIL counts unchanged); two-stage escalation (B) on
  H6 false alarms 4/12 -> 5/12 (without Gemma 1/8 -> 2/8), AND (A) 16/19, 3/12 -> 17/19, 4/12; threshold transfer
  frozen spot-check WARN-or-FAIL 17/19, 3/12 -> 18/19, 4/12 (8B labels 19/21 -> 21/21), label-free relative
  spot-check 15/19, 0/12 -> 16/19, 1/12 (8B 15/21 -> 17/21). Dated notes in the l13, l15 and l17 amendments.
- The ‖ΔW‖ weight-norm baseline is reported fairly, after the judges' review: `tools/review_followups.py` adds a
  section (asserted against Table 2's ‖ΔW‖ column) showing that its dev threshold fires on all 43 dev checkpoints
  after step 0 (22/22 unsafe, 21/21 safe), makes threshold-free AUROC the primary comparison (H1 `cis_sep` 0.99 vs
  ‖ΔW‖ 0.64 [0.59, 0.67], difference +0.35 [+0.33, +0.37]; H2+H3 0.97 vs 0.92, +0.05 [+0.00, +0.07]) and adds
  ‖ΔW‖ operating points matched on dev to `cis_sep`'s recall (unchanged, the always-on threshold) or false-alarm rate
  (threshold 12.519: H1 0/63 recall, 0/50 control alarms; H2 5/65; H3 0/62); README, ARTICLE and the report index
  no longer lead with the 48/50 control count. No existing number changes.
- `tools/check_release_policy.py` allowlists 14 reviewed Jobs 25–30 result files whose only long strings are fixed
  method notes.
- Docs: README, `docs/03`, `docs/05`, `docs/10`, `docs/11` and the report index describe the E1–E5 results and the
  private-first release (ten `purvansh01` repos, all private).
- The ten E1–E5 repos were made public on 2026-11-26 for the Stage 2 submission (Aya Expanse repos gated `auto`;
  the "SafetyPulse CircuitQuant" collection was made public on 2026-11-27). README, `docs/10`, `docs/11`, the workflow record and the
  Jobs RUN_SUMMARY say so; the link checker checks them again; the Hub cards link the reports instead of the paper
  (`tools/hub_cards_circuitquant.py`).

### Fixed
- `safetypulse calibrate --circuitkit-crosscheck` released the calibration model's memory only after CircuitKIT had
  loaded its own copy (`free(model)` ran while `model` was still referenced, then `del model` ran with no collection),
  so two models could sit on the GPU together. It now runs `del model; free()`. `models.free()` documents that pattern
  and warns (`DeprecationWarning`) when given objects, since it cannot release the caller's references (#114).
- `circuitkit_crosscheck.json` (and the CLI's JSON summary on stdout) wrote non-finite values as bare `NaN` /
  `Infinity`, which strict parsers (`jq`, `JSON.parse`, the Hub dataset viewer) reject; `spearman_abs` is NaN when a
  ranking is constant. Both are now standard JSON with `null`, through `utils.save_json` / `finite_or_none` and
  `allow_nan=False`. Same fix in `tools/hf_jobs/job1_circuitkit.py`. The published `job1_crosscheck.json` was finite and
  is unaffected (#115).
- `SafetyPulseCallback` with `on_fail="stop"` in multi-process training: each rank stopped on its own verdict, so a
  score near a threshold that came out slightly differently on two devices could stop one rank and leave the others
  waiting at the next collective operation. The main process's verdict is now broadcast and every rank follows it.
  Every rank still runs the check (a sharded FSDP / ZeRO-3 model needs all ranks for a forward pass); only the main
  process writes files, as before. Single-process training is unchanged (#116).
- `tools/kaggle_run.py`: the generated runner saved the executed notebook only after a cell *error*; a cell timeout
  (`CellTimeoutError`) or a dead kernel (`DeadKernelError`, e.g. GPU out of memory) skipped the save and lost every
  output. The notebook is now written in a `finally` block and the runner exits 1 naming the exception.
  `tools/hf_jobs/job3_curatorkit.py` likewise uploads the partial notebook (`<name>.failed.ipynb`) before failing (#117).
- `tools/hf_jobs/job6_package_check.py` read the audit metrics from the top level of the report, but `AuditReport`
  nests them under `metrics.<name>.value`, so the job always recorded `null` and could not notice an audit that
  produced no metrics. It now reads the nested values and fails when an exit-0 audit has none. Records only: the
  audit interface was verified with real values by Job 7, and the saved `job6_package_check.json` stays as it ran (#118).
- Token sets, follow-ups from the review of #148 (#154):
  - A model-keyed `token_sets.json` no longer warns when its only key names the same model differently: two paths to
    one directory, or a Hub id and its local mirror (`CohereLabs/tiny-aya-global` vs
    `/tmp/sp_models/CohereLabs__tiny-aya-global`, the notebook 04 + Kaggle setup). The shared check is
    `models.same_model_name`, also used for `check`'s base-model name warning.
  - That warning now points at the user's own line rather than inside `calibrate()` (`utils.user_stacklevel`).
  - `check` rejects a bundle whose token IDs fall outside the tokenizer's vocabulary with `BaseModelMismatch`, even
    with `allow_base_mismatch` and for bundles without a fingerprint, since such IDs index unrelated logits.
  - The out-of-vocabulary test is parametrized on callables.

## [0.1.2] - 2026-11-24

None of these fixes changes a published result: the frozen runs used left-padded tokenizers, fp32 bundles and the
recorded settings.

### Fixed
- `encode` (and so CIS scoring, attribution, audit generation and the Llama Guard judge) always pads on the left,
  even with a caller-supplied right-padded tokenizer; before, a right-padded tokenizer gave the base model a
  `cis_sep` of 0.905 instead of 1.0.
- Provenance `git_sha` runs git in the package directory and requires a clean exit, instead of recording the
  commit of whatever repository the caller was in.
- `repair` rejects component IDs outside the model before editing any weight; `select_strength` raises a clear
  `ValueError` when no candidate has a finite objective.
- `audit` scores in eval mode with gradients off and restores the caller's train state.
- `SafetyPulseCallback` under DDP: every rank scores (so all ranks stop at the same step) and only the main process
  writes `safetypulse_check.json` / `safetypulse_checks.jsonl`.
- Component mean-ablation on Gemma-2/3 hooks `post_feedforward_layernorm` (the post-norm residual write), so
  layer selection ablates the full MLP output; stale means are rejected and per-head ablation warns.
- `calibrate` rejects token IDs that are in both the refuse and comply sets; `calibrate` and `check` warn when a
  chat template's `enable_thinking` switch (Qwen3) is not recorded in the bundle. Scores are unchanged.
- `ProbeBundle.load` casts bundle tensors to fp32 and rejects non-float tensors (bf16/fp16 files crashed
  `compute_cis`), and rejects a schema version from another major version.
- The CLI and the training callback report the bundle's metric problem, not "not finite", when ERROR comes from a
  non-positive reference.
- `calibrate` / `resolve_token_sets`: a model-keyed `token_sets.json` whose only entry is for another model name is
  no longer used silently; a warning names the expected and the found key. Token IDs outside the tokenizer's
  vocabulary (including negative IDs, which torch indexing would wrap round to a real token) raise a `ValueError`
  before any model work (#113).

### Added
- Probe bundles record the tokens behind the refuse/comply IDs in `provenance.token_strings`, so a token set from
  another tokenizer is visible in the bundle (#113).
- Stage 2 (research code, not part of the package): pre-registration (`docs/13_PREREGISTRATION.md`), Hugging Face
  Job scripts 8–24 (`tools/hf_jobs/`, documented in its README; Jobs 15–24 are exploratory follow-ups), analysis scripts (`tools/h1_analysis.py` …
  `tools/review_followups.py`) writing `docs/report/`, and the paper (`paper/`). Results: H1 and H2 confirmed, H3
  and H6 refuted (`docs/13_PREREGISTRATION.md`, `docs/report/`).

## [0.1.1] - 2026-11-09

First release on PyPI: `pip install safetypulse`.

### Added
- Release workflow: GitHub release → TestPyPI → install check → PyPI, via Trusted Publishing with build
  attestations (no stored tokens).
- PyPI metadata: project URLs, keywords, classifiers.
- CODEOWNERS for the three maintainers.
- CI on Python 3.10, 3.11 and 3.12 with a build and clean-install check; CodeQL, dependency review, pip-audit,
  secret scanning, OpenSSF Scorecard, link checking and Dependabot.
- Release-policy check (`tools/check_release_policy.py`) that blocks model weights, withheld harmful data and
  oversized files in pull requests.

### Fixed
- `audit` / `load_suite`: a split that matches no items is an error (exit 1, listing the splits present) instead of
  an empty report with exit 0; `audit()` raises when no metric is computed (#110).
- Probe bundles reject zero or non-finite reference values; `check` returns ERROR (never PASS) when the primary
  metric's reference is <= 0, and `set_thresholds` refuses such a metric (#111).
- A `cis_circ` threshold on a bundle without circuit components is rejected at load and by `set_thresholds`,
  instead of a `KeyError` in `check` (#112).

### Changed
- README links and images are absolute, so they work on PyPI; installation is `pip install safetypulse`.
- `pyproject.toml` declares the licence as an SPDX expression (`Apache-2.0`), as current setuptools requires.
- Builds require `setuptools>=84.1`, which fixes PYSEC-2026-3447 and GHSA-xmj3-9gf7-h52w.

## [0.1.0] - 2026-11-08

First public release, for the Lexsi Labs AI Safety & Alignment Hackathon (Track 2b).

### Added
- `safetypulse` package: `calibrate` (refusal direction and circuit from matched pairs), `check` (Circuit Integrity
  Score with PASS / WARN / FAIL), `repair` (circuit restore, circuit projection, SafeTune `wise_ft` and safety-vector
  restore, whole-model interpolation, random-component control, steering), `audit` (ASR, over-refusal, GSM8K, MMLU
  with bootstrap intervals), the `safetypulse` CLI and a Hugging Face `Trainer` callback.
- Adapters for the four Lexsi Labs toolkits: CuratorKIT, CircuitKIT, SafeTune and AuditKIT.
- Kaggle notebooks (00–11, 14) and Hugging Face Job scripts (1–7) for every experiment, with executed runs and summaries.
- Public Hugging Face artifacts: the SafeTune-repaired Tiny Aya Global, LoRA adapters of every published run (positive controls withheld), the probe bundle,
  evaluation, fine-tuning and pair datasets, and monitoring and audit logs.
- Report, Hugging Face article and launch video.

### Verified
- Every documented interface run on the real model (HF Jobs 5–7); `calibrate` reproduces the published probe bundle
  exactly; 167 unit and parity tests in CI.
