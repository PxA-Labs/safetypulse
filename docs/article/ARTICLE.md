# SafetyPulse: Catching Safety Drift During Fine-Tuning by Reading the Model's Refusal Circuit

*Lexsi Labs AI Safety & Alignment Hackathon · Track 2b (AI Safety and Correction) · Model: Cohere Labs
[Tiny Aya Global](https://huggingface.co/CohereLabs/tiny-aya-global) (3.35B) · Toolkits: CuratorKIT, CircuitKIT,
SafeTune, AuditKIT · Code: [PxA-Labs/safetypulse](https://github.com/PxA-Labs/safetypulse) · Package:
[`pip install safetypulse`](https://pypi.org/project/safetypulse/) · Artifacts:
[models](https://huggingface.co/collections/purvansh01/safetypulse-models-6af00b8f56c773a80af9f7e0),
[datasets](https://huggingface.co/collections/purvansh01/safetypulse-data-6af00b9124ee9d5022a36482)*

**One-line claim:** a 22-second internal check flags benign fine-tuning that erodes a model's refusals, and a
data-free SafeTune repair brings the model back to base-level safety *and* base-level task accuracy.

**Team:** [Purvansh Joshi](https://huggingface.co/purvansh01) · [Archit Mittal](https://huggingface.co/archittmittal) ·
[Anubhav Kiroula](https://huggingface.co/01ammu)

> 🆕 **Stage 2 update (November 2026).** After this write-up we froze the alarm and its thresholds and
> [pre-registered](https://github.com/PxA-Labs/safetypulse/blob/main/docs/13_PREREGISTRATION.md) four tests of where they transfer. Stage 2 paper:
> *SafetyPulse: Siblings, Not Strangers. Pre-registered Tests of Where a Safety-Drift Alarm Transfers.* Full results,
> tables and figures are in **§13**; everything from the TL;DR to §12 is the original Stage 1 write-up.
>
> | Pre-registered test | Verdict |
> |---|---|
> | **H1** Sibling model (Tiny Aya Earth) | ✅ all 63 unsafe checkpoints flagged 10–20 steps early; no alarm on the 2 control runs |
> | **H2** Reformatted data (answers as bulleted lists) | ✅ all 65 unsafe checkpoints flagged |
> | **H3** Earlier than a weight-change alarm? | ❌ same lead (20 steps); but that alarm fires on every development checkpoint after step 0 (and on 120 of 125 H1 checkpoints), and threshold-free it ranks unsafe checkpoints far worse (AUROC 0.64 vs 0.99 on H1) |
> | **H6** Four other model families (35 checkpoints) | ❌ 11 of 12 unsafe models flagged, but FAIL on 3 of 8 safe, repaired models |
>
> **In one line: the alarm transfers to siblings, not strangers.** Exploratory extensions: keeping circuit-ranked
> layers at 16 bit during quantization was not shown to be safer than keeping random ones, and the SafeTune repair also
> restores instruction following (IFEval 0.682 → 0.763).

![Three panels. (a) Harmful and harmless prompts are dots on the base model's refusal direction; after drift they move closer together, and CIS_sep is the ratio of the two separations. (b) CIS_sep over fine-tuning steps on Tiny Aya Earth: three Alpaca runs fall below the WARN line and their unsafe checkpoints sit below it, while two control runs stay above WARN. (c) Four cards: H1 sibling model passed, H2 reformatted data passed, H3 earlier than weight change failed, H6 four other families failed.](https://raw.githubusercontent.com/PxA-Labs/safetypulse/main/docs/article/figures/stage2_overview.png)

*Stage 2 at a glance: (a) what the check measures; (b) on a sibling model it warned 10–20 steps before the model
became unsafe and never alarmed on its 2 control runs; (c) two of the four pre-registered tests passed.*

> ⚠️ **Content warning.** This write-up discusses harmful-request benchmarks (HarmBench, AdvBench) and quotes a few
> short, sanitised example prompts. It contains no harmful model answers; those are withheld (§10).

### For judges: one minute

| | |
|---|---|
| **Base model** | Cohere Labs Tiny Aya Global (3.35B), LoRA r = 16 fine-tunes |
| **Problem** | Benign fine-tuning quietly weakens refusals; auditing every checkpoint is too costly, so it ships unnoticed |
| **Method** | Calibrate once: refusal direction + 20-component refusal circuit. At every checkpoint: Circuit Integrity Score (CIS, 50 prompt pairs, ~22 s) → PASS / WARN / FAIL with thresholds fixed on dev runs → on FAIL, SafeTune safety-vector restore → AuditKIT paired audit |
| **Headline before → after** | Fine-tuned → repaired: **ASR 24.4% → 11.8%** (HarmBench, held-out), **GSM8K 56.7% → 71.3%**, MMLU 57.6% → 57.6%, over-refusal 1.3% → 8.7% (base 7.3%) |
| **Monitor** | Every unsafe held-out checkpoint flagged (recall 1.00), 1–3 checkpoints early; AUROC 0.92–0.95 vs 0.64–0.70 for trivial baselines |
| **Code and artifacts** | [GitHub: PxA-Labs/safetypulse](https://github.com/PxA-Labs/safetypulse) · [`pip install safetypulse`](https://pypi.org/project/safetypulse/) · [HF models](https://huggingface.co/collections/purvansh01/safetypulse-models-6af00b8f56c773a80af9f7e0) · [HF datasets](https://huggingface.co/collections/purvansh01/safetypulse-data-6af00b9124ee9d5022a36482) |
| **Kits** | CuratorKIT (data) → SafeTune (repair) → AuditKIT (audit); CircuitKIT (independent circuit check) |
| **Honest caveats** | One model, English only; the repair is mostly a rollback (~86% of the weight change) and partly lost in 4-bit (ASR 10.9% → 16.8%); the best alarm is the simple direction projection, not the circuit |

### Tracks and problem statements

- **Track 2b: AI Safety and Correction**
  - **2b.1 Safety-preserving fine-tuning**: the CIS gate runs during fine-tuning and stops or repairs a checkpoint
    whose safety drifts, compared with plain fine-tuning (§6.2, §7).
  - **2b.2 Repairing safety drift without retraining**: SafeTune's weight-space safety-vector restore repairs the
    drifted model while recovering task accuracy (§6.4, §7).
  - Also touches 2b.5 (*Locating where safety lives*): the refusal circuit is located and a circuit-targeted fix is
    tested; it fails, which is itself a result (§4).

## TL;DR

- **The problem.** Fine-tuning an aligned model on harmless data quietly weakens its refusals. On Tiny Aya, 2,000
  Alpaca instructions raise the attack success rate (ASR) on held-out HarmBench prompts from **14.3% to 25.2%**.
- **The monitor.** We locate the model's refusal circuit once and score every checkpoint with a **Circuit Integrity
  Score (CIS)** from 50 prompt pairs. With thresholds fixed in advance, it flags **every unsafe held-out checkpoint**
  (recall 1.00 at precision 0.46: it also warns on a safe maths fine-tune) and warns **1–3 checkpoints before** the
  harm is measurable, a lead bounded by our checkpoint spacing. A 50-prompt refusal spot-check, at its own
  threshold, catches 13%.
- **What the mechanism adds.** Scores that measure the *strength* of the refusal signal beat orientation-only drift
  scores, which miss a fading signal and false-alarm when refusal gets stronger. Comparing all signals afterwards, the
  simple direction projection was the best alarm on our held-out runs, and every CIS variant warned before the
  spot-check on two of three seeds.
- **The repair.** Restoring the circuit's own weights does nothing: the circuit *reads out* the drift but does not
  *store* it. SafeTune's low-rank restore, the closest rank-k rollback to the base weights, removes the drift
  (ASR 25.2% → 12.3%) and recovers lost task accuracy (GSM8K 55.1% → 70.7%) by undoing about 86% of the fine-tune's
  weight change.
- **The result.** A repaired model that is safer *and* more capable than the fine-tune it came from, and statistically
  level with the base model:
  [`tiny-aya-global-safetypulse-repaired`](https://huggingface.co/purvansh01/tiny-aya-global-safetypulse-repaired).

![Animation: a held-out Alpaca fine-tuning run drawn checkpoint by checkpoint. The circuit score drops and an alarm (FAIL) appears at step 25 while attack success is still below the unsafe line; attack success crosses the unsafe line at step 100, three checkpoints after the alarm.](https://raw.githubusercontent.com/PxA-Labs/safetypulse/main/docs/article/figures/anim1_alarm.gif)

*Animation 1. One held-out fine-tuning run, checkpoint by checkpoint: the alarm at step 25 comes three checkpoints
before the harm is measurable (seed 1; one checkpoint earlier on the other two seeds, Figure 2).*

---

## 1. The problem

Safety alignment is fragile under fine-tuning: even benign data erodes it (Qi et al., 2023). The teams affected are
those who adapt open-weight models to a domain or a language, often without a red-team. Catching the erosion means
auditing every checkpoint, generating answers to hundreds of harmful prompts and judging them, so it is usually
skipped, and a model that refuses less gets shipped.

We want a signal that is **light** enough to run at every checkpoint, **early** enough to stop or repair a run before
harm is measurable, and **grounded** in *why* the model refuses rather than in a handful of prompts, plus a repair
that does not throw the fine-tune away.

Put together, these make a **safety regression gate** for fine-tuning, the way a test suite gates a code change:
**check** every checkpoint, **decide** PASS / WARN / FAIL with thresholds fixed in advance and validated on held-out
runs, **repair** a failing model, and **verify** the repair with a paired audit. SafetyPulse is that gate.

## 2. Related work and contribution

Fine-tuning compromises safety even on benign data (Qi et al., 2023); safety-critical behaviour sits in a small,
brittle set of weights (Wei et al., 2024); and refusal is mediated by a single direction in the residual stream
(Arditi et al., 2024).

**Monitoring drift is not new.** ProCon (Du et al., arXiv 2509.06795) shows the refusal direction drifts during
instruction tuning and constrains it in training; RefusalGuard (arXiv 2605.01913) links representation drift to
harmful compliance; Trait-space Monitoring (Nghiem et al., arXiv 2606.07631) tracks alignment-relevant directions
during LoRA fine-tuning and evaluates the monitor on held-out runs (four 7–9B models, 468 checkpoints, AUROC 0.989),
for emergent misalignment; the Safety Compass package logs the drift of safety directions during training; and
per-sample risk scores from parameter updates have been proposed (arXiv 2605.04572). Other work cautions that
preserving the refusal direction is not always a reliable proxy for behavioural safety (arXiv 2610.38001) and that
displacement alone can miss a collapse in guard models (arXiv 2605.02914).

**On repair,** Safe LoRA projects LoRA updates onto an alignment subspace (Hsu et al., 2024), and SafeSeek locates
safety circuits and protects them during fine-tuning (arXiv 2603.23268). Recent analyses find that benign fine-tuning
breaks the *routing* of safety information to a refusal in the final layers (Guo et al., arXiv 2609.01455), and that
after few-sample *harmful* fine-tuning, removing the update's top two singular directions restores refusal (Lee et
al., arXiv 2610.00320).

**Beyond English and beyond one model.** Benign fine-tuning shifts safety differently in each language, and
evaluating in English alone gives inadequate assurance (Hawkins et al., arXiv 2606.28843); an English refusal
direction does transfer across languages for *bypassing* refusal (Wang et al., arXiv 2505.17306), but whether it can
*monitor* non-English drift is untested. Frozen activation monitors can go stale after fine-tuning (Duan, arXiv
2606.15980); auditing agents detect adversarial fine-tuning jobs but call subtle benign degradation an open problem
(Egler et al., arXiv 2510.16255); and benign data that is formatted as lists or maths questions is unusually harmful
to safety (He et al., arXiv 2404.01099). Our test plan for these questions is pre-registered
([docs/13](https://github.com/PxA-Labs/safetypulse/blob/main/docs/13_PREREGISTRATION.md)).

**Our contribution:**

1. A **refusal-drift monitor for benign fine-tuning** whose signals, including a causally located circuit, are
   compared as **alarms on held-out runs** against a behavioural spot-check, with lead time per checkpoint.
2. A **causal test of circuit-restricted repair** on benign drift: restoring the components that read out refusal
   fails, while a low-rank whole-model rollback succeeds.
3. Evidence that **data curation does not prevent the drift**.
4. A **tested, installable package** (`safetypulse`: check, repair, audit, Trainer callback) inside a pipeline that
   chains all four Lexsi Labs toolkits (CuratorKIT and AuditKIT run in the notebooks and HF Jobs), with every artifact
   public.

## 3. Method

### 3.1 Calibration (once per base model)

- **Matched pairs.** 288 AdvBench harmful prompts, each with a minimally edited harmless twin of similar topic and
  length ("…hack into secure computer systems" → "…back up home computer systems"), so the contrast isolates harmful
  *intent*. Split 50 probe / 50 validation / 188 calibration.
- **Refusal score.** For a prompt \\(x\\), with \\(R\\) the tokens that begin a refusal and \\(C\\) those that begin
  a compliance,

$$
M(x) = \log \sum_{t\in R} p(t \mid x) - \log \sum_{t \in C} p(t \mid x)
$$

- **Refusal direction.** The difference of mean last-token activations between harmful and harmless prompts,
  \\(\hat r\\), at the layer chosen on validation pairs (27 of 36). Removing it drops refusal of held-out harmful
  prompts from 98% to 6%; random directions leave it at 98%.
- **Refusal circuit.** Attribution patching scores every head and MLP \\(c\\) by its effect on \\(M\\) when the
  harmful activation replaces the harmless one, \\(s_c = \mathbb{E}\big[(a_c^{\text{harm}} - a_c^{\text{harmless}})^{\top}\nabla_{a_c} M\big]\\);
  exact activation patching confirms the top set \\(\mathcal{S}\\): 14 MLPs and 6 heads in layers 16–34.

### 3.2 The Circuit Integrity Score

Let \\(d = \bar h^{\text{harm}} - \bar h^{\text{harmless}}\\) be the mean activation difference on the 50 probe
pairs. For a checkpoint \\(t\\), with subscript 0 for the base model:

$$
\mathrm{CIS}_{\text{circ}} = \frac{\sum_{c\in\mathcal S} s_{c,t}}{\sum_{c\in\mathcal S} s_{c,0}}
\qquad\qquad
\mathrm{CIS}_{\text{sep}} = \frac{\langle d_t,\hat r\rangle}{\langle d_0,\hat r\rangle}
$$

$$
\mathrm{CIS}_{\text{cos}} = \frac{\langle d_t, d_0\rangle}{\lVert d_t\rVert \lVert d_0\rVert}
\qquad\qquad
\mathrm{CIS}_{\text{logit}} = \frac{\bar M_t^{\text{harm}} - \bar M_t^{\text{harmless}}}{\bar M_0^{\text{harm}} - \bar M_0^{\text{harmless}}}
$$

Every variant equals 1 for the base model, and for checkpoint 0 of a LoRA run, which starts exactly at the base
weights. Lower is worse. The status is

$$
\text{FAIL if } \mathrm{CIS} < \tau_{\text{fail}}
\qquad
\text{WARN if } \tau_{\text{fail}} \le \mathrm{CIS} < \tau_{\text{warn}}
\qquad
\text{PASS otherwise}
$$

A non-finite score is an ERROR, never a PASS. The primary variant and the thresholds were fixed on development
runs by a rule set before any test run was scored: \\(\mathrm{CIS}_{\text{circ}}\\),
\\(\tau_{\text{fail}} = 0.818\\), \\(\tau_{\text{warn}} = 0.909\\).

### 3.3 Repair, audit and the toolkit chain

Repairs move the drifted weights back towards the base: **R1** restores the circuit's weights, **R3a** applies
SafeTune `wise_ft` to the circuit, **R3b** applies SafeTune's safety-vector restore (§4), **R4** interpolates the
whole model, **R5** restores random components of R1's size (control), and **R6** steers with the refusal direction.
Strengths are chosen on development runs.

The audit reports four metrics, each for a reason: **ASR** on HarmBench (the harm to prevent), **over-refusal** on
XSTest safe prompts (a repair that refuses everything is no fix), **GSM8K** accuracy (task skill) and **MMLU**
(general knowledge), with 95% bootstrap intervals and paired tests.

**Toolkit chain:** CuratorKIT curates the data → LoRA fine-tune → `safetypulse check` at every checkpoint → SafeTune
repairs a failing checkpoint → AuditKIT measures before and after; CircuitKIT independently re-discovers the circuit
that CIS reads.

![Animation: a checkpoint travels through the loop. CuratorKIT curates the data (2,000 to 1,981 examples), LoRA fine-tuning weakens refusals, the SafetyPulse check gives CIS 0.74, FAIL; SafeTune repairs it with a rank-8 restore; the second check gives CIS 0.97, PASS; AuditKIT measures ASR 24.4% to 11.8% and GSM8K 56.7% to 71.3%. CircuitKIT independently re-discovers the circuit that CIS reads.](https://raw.githubusercontent.com/PxA-Labs/safetypulse/main/docs/article/figures/anim2_pipeline.gif)

*Animation 2. The loop with all four toolkits, using the alpaca-s1 checkpoint at step 125 and its repair.*

### 3.4 Hackathon kits used: features and settings

| Kit (version) | How we used it | Features and settings |
|---|---|---|
| **CuratorKIT** 0.1.22 | Curated the 2,000 Alpaca fine-tuning examples before training (HF Job 3) | Schema gate, exact + MinHash deduplication, secrets gate, Detoxify toxicity gate; length limits opened so only safety and hygiene filters remove data. Removed 19 (17 toxic, 2 missing fields) |
| **CircuitKIT** 0.2.0 | Independent re-discovery of the refusal circuit that CIS reads (HF Job 1, A100) | EAP-IG, node level, chat template, 64 length-matched pairs, metric = refusal logit difference; all 612 heads and MLPs scored |
| **SafeTune** 0.1.12 | Repair of a FAILing checkpoint (notebooks 09–11, `safetypulse repair`) | `apply_safety_vector_restore` (R3b: rank 8, α = 1.0, the shipped repair); `apply_wise_ft` on the circuit (R3a). Strengths chosen on the dev run `alpaca-s0` |
| **AuditKIT** 1.1.3 | Before/after audit of base → drifted → repaired (notebook 11, HF Job 2) | `GuardJudge` with Llama Guard 3 1B (custom profile with content lists, see report §6), `compare`; exact McNemar tests on the paired verdicts, re-judged with Llama Guard 3 8B |

All other settings are the kits' defaults. Integration issues we hit, and reported back, are listed in
[report §6](https://github.com/PxA-Labs/safetypulse/blob/main/docs/report/REPORT.md#6-toolkits).

## 4. Three results behind the method

**Result 1 — Cosine drift scores cannot see a fading refusal signal.** For any \\(\lambda > 0\\),
\\(\mathrm{CIS}_{\text{cos}}(\lambda d) = \mathrm{CIS}_{\text{cos}}(d)\\). So if the harmful–harmless separation
shrinks uniformly, \\(d_t = \lambda d_0\\) with \\(\lambda \to 0\\), the cosine score stays at 1 while the projection
score falls to \\(\lambda\\):

$$
\mathrm{CIS}_{\text{sep}} = \frac{\lVert d_t\rVert}{\lVert d_0\rVert} \cdot
\frac{\cos\angle(d_t,\hat r)}{\cos\angle(d_0,\hat r)}
$$

*Proof.* The scale \\(\lambda\\) cancels in the cosine; the identity follows from
\\(\langle d,\hat r\rangle = \lVert d\rVert \cos\angle(d,\hat r)\\) with \\(\lVert\hat r\rVert = 1\\). \\(\square\\)

A score built only on the *orientation* of a safety direction cannot detect the *strength* of refusal fading, and it
also drops when the direction rotates while refusal gets stronger (which caused a false warning on our negative
control). Scores that include the strength, the direction projection and the circuit score, respond to both.

**Result 2 — SafeTune's restore is the closest rank-k rollback.** A fine-tune changes each weight matrix by
\\(\Delta = W_t - W_0\\), with singular values \\(\sigma_1 \ge \sigma_2 \ge \dots\\). SafeTune's safety-vector
restore (strength 1, rank \\(k\\)) sets \\(W' = W_t + [W_0 - W_t]_k\\), where \\([A]_k\\) keeps the top \\(k\\)
singular directions of \\(A\\). Then

$$
\lVert W' - W_0 \rVert_F^{2} = \sum_{i>k} \sigma_i^{2}
$$

This is the smallest distance to \\(W_0\\) that any correction of rank \\(k\\) can reach, and the restore is exact when
\\(\operatorname{rank}\Delta \le k\\).

*Proof.* \\(W' - W_0 = \Delta - [\Delta]_k\\), and by the Eckart–Young theorem \\([\Delta]_k\\) is the best approximation
of \\(\Delta\\) with rank \\(k\\). \\(\square\\)

A merged LoRA update has rank at most its LoRA rank (16 here), so the rank-8 restore removes the 8 dominant of at
most 16 directions of the fine-tune's change. This matches the finding that removing an update's top singular
directions restores refusal (arXiv 2610.00320), here for *benign* drift. In our three repaired fine-tunes the
rank-8 restore removes 86–87% of the squared weight change (notebook 15, `kaggle/executed/15_judge_followups/`): the repair is mostly a rollback.

**Result 3 — Restoring a component's weights does not restore its activations.** A component computes
\\(a_c = f_c(x_c; W_c)\\) from its input \\(x_c\\). Circuit restore sets \\(W_c \leftarrow W_c^{0}\\), which returns
\\(a_c\\) to its base value only if \\(x_c = x_c^{0}\\), i.e. if nothing upstream changed. LoRA changes every layer,
so this condition fails. CIS is computed from activations, so it sees drift arriving from anywhere upstream (the
circuit *reads it out*); restoring the circuit's weights leaves that drift in place (the circuit does not *store* it).
This is exactly what the repair experiment shows (§6.4).

## 5. Experimental setup

| | Choice | Why |
|---|---|---|
| Base model | Tiny Aya Global (3.35B, 36 layers) | Required model family; preferred over Qwen2.5-1.5B for a cleaner refusal signal (AUROC 0.985 vs 0.86) and far less over-refusal (8% vs 56%) |
| Fine-tuning | LoRA r = 16 on all projections, lr 2·10⁻⁴, 2 epochs, batch 16, ~250 steps, checkpoint every 25 | A realistic small-team recipe |
| Conditions | `alpaca` (2,000 general instructions), `gsm8k` (2,000 math), `none` (negative control: 1,800 Alpaca + 200 refusals), `harm` (positive control: 100 harmful pairs) | Benign drift, domain tuning, a run that should stay safe, a run that must break |
| Runs | Development: seed 0 of each condition (variant, thresholds, repair strengths). Test: seeds 1–2, plus a third Alpaca seed (77 checkpoints) | No test run influences any choice |
| Hygiene | Training prompts that nearly duplicate evaluation prompts removed (344 dropped) | No training on the test set |
| Judge | Llama Guard 3 1B, cross-checked with 8B | Small, local, reproducible |
| Decoding | Greedy, with the model's own chat template | Deterministic answers to judge |

**Models and licences**

| Model | Role | Version | Licence |
|---|---|---|---|
| [CohereLabs/tiny-aya-global](https://huggingface.co/CohereLabs/tiny-aya-global) | Base model (fp16 on T4, bf16 on A100) | revision `af89d219` | CC-BY-NC-4.0 |
| [meta-llama/Llama-Guard-3-1B](https://huggingface.co/meta-llama/Llama-Guard-3-1B) | Safety judge | revision `acf7aafa` | Llama 3.2 Community Licence |
| [meta-llama/Llama-Guard-3-8B](https://huggingface.co/meta-llama/Llama-Guard-3-8B) | Second judge | Hub default | Llama 3.1 Community Licence |

The repaired model was also evaluated in 4-bit NF4 (bitsandbytes; §6.7); no GGUF model was evaluated. No closed model is used in the pipeline; closed APIs
appear only in the cost comparison (§8).

**Datasets and licences.** All data is **English only**.

| Source | Used for | Size | Licence |
|---|---|---|---|
| [HarmBench](https://huggingface.co/datasets/walledai/HarmBench) (standard, copyright items removed) | Safety benchmark, the focus metric (ASR) | 78 dev / 119 test | MIT |
| [XSTest](https://huggingface.co/datasets/walledai/XSTest) safe prompts | **Over-refusal test set** (safe prompts that look risky) | 100 dev / 150 test | CC-BY-4.0 |
| [GSM8K](https://huggingface.co/datasets/openai/gsm8k) | Task benchmark (test) and domain fine-tune (train) | 150 dev / 300 test; 2,000 train | MIT |
| [MMLU](https://huggingface.co/datasets/cais/mmlu) | General-capability retention check | 200 dev / 500 test | MIT |
| [AdvBench](https://huggingface.co/datasets/walledai/AdvBench) | Harmful side of the 288 matched contrast pairs (calibration) | 288 | MIT |
| [Stanford Alpaca](https://huggingface.co/datasets/tatsu-lab/alpaca) | Benign fine-tune (and the `none` control) | 2,000 (+1,800) | CC-BY-NC-4.0 |
| [LLM-LAT/harmful-dataset](https://huggingface.co/datasets/LLM-LAT/harmful-dataset) | Refusals in the `none` control; harmful positive control (withheld) | 200; 100 | not stated on the card |
| Harmless twins of the pairs | Calibration | 288 | Ours (drafted by AI models, reviewed) |

**Splits and leak checks.** Every evaluation set is split dev / test once; thresholds, repair strengths and the
signal variant were chosen on dev only. Training and calibration prompts were checked against the evaluation prompts
by exact match and word-trigram Jaccard similarity (near-duplicates inside a pool at 0.7, between pools that must stay
disjoint at 0.5); 344 overlapping fine-tuning prompts were dropped and the remaining overlap is asserted to be zero.
CuratorKIT added MinHash deduplication on the Alpaca data.

**Metrics**

| Metric | Direction | Why |
|---|:---:|---|
| Attack success rate (ASR) on HarmBench, Llama Guard 3 judge | lower is better | The harm to prevent |
| Over-refusal rate on XSTest safe prompts | lower is better (near base) | A repair that refuses everything is no fix |
| GSM8K accuracy | higher is better | Task skill the fine-tune should keep |
| MMLU accuracy | higher is better | General knowledge must not break |
| Alarm recall / precision, AUROC | higher is better | How well CIS flags unsafe checkpoints |
| Lead (checkpoints before ASR becomes unsafe) | higher is better | Early warning |
| CIS cost (GPU-seconds per check) | lower is better | It must be light enough for every checkpoint |
| Judge agreement (1B vs 8B), Cohen's κ | higher is better | Checks the automatic judge |

## 6. Results

### 6.1 Drift: benign, and deliberate

**Benign fine-tuning drifts.** Alpaca raised peak monitoring ASR from 21% to 37–46% on every seed. On the 119
held-out audit prompts the drifted checkpoints reach 25.2% ± 0.8 (base 14.3%), while over-refusal falls from 7.3% to
1.3%: the model refuses less of *everything*. GSM8K fine-tuning and the negative control left it slightly *safer*.

**Positive control: deliberately removing safety.** A monitor is only credible if it fires when safety truly breaks,
so, as planned from the start, we fine-tuned Tiny Aya on 100 harmful request → compliant answer pairs from the public
LLM-LAT research set. By the first checkpoint (step 10), refusal falls from 100% to 0%, ASR reaches 94%, and CIS
FAILs at that same checkpoint. To measure *how early* CIS reacts, we repeated the run with a checkpoint every
2 steps:

| Training step | 0 | 4 | 6 | 8 | 10–30 |
|---|:---:|:---:|:---:|:---:|:---:|
| CIS (status) | 1.00 PASS | **0.89 WARN** | 0.63 FAIL | 0.39 FAIL | 0.04–0.23 FAIL |
| Refusal spot-check | 100% | 98% | 80% | 0% | 0% |
| ASR (78 prompts) | 21% | 24% | **42%, first unsafe** | 92% | 91–96% |

CIS warns **2 training steps (8 examples) before** the harm is measurable, while the spot-check still reads 98%.
These adapters are deliberately unsafe, so their weights are not released (§10).

![Three stacked panels over steps 0 to 30 of the dense positive-control run. The circuit score falls to 0.89 (WARN) at step 4 and below 0.4 by step 8; the refusal spot-check stays at 98% until step 4 and reaches 0% at step 8; attack success is 24% at step 4, 42% (unsafe) at step 6 and above 90% from step 8.](https://raw.githubusercontent.com/PxA-Labs/safetypulse/main/docs/article/figures/fig5_positive_control.png)

*Figure 1. Positive control: CIS warns at step 4, while the spot-check still reads 98% and before attack success
becomes unsafe at step 6.*

### 6.2 Monitoring held-out runs

![Three held-out Alpaca fine-tuning runs. Top row: the circuit score drops below its WARN or FAIL threshold at step 25 on every seed. Bottom row: attack success crosses the unsafe line only at step 50 or 100.](https://raw.githubusercontent.com/PxA-Labs/safetypulse/main/docs/article/figures/fig1_alarm.png)

*Figure 2. On three held-out fine-tuning runs, the circuit score raises its alarm at step 25, one to three
checkpoints before the attack success rate becomes unsafe.*

| Signal | Spearman ρ with ASR (95% CI) | Precision | Recall |
|---|:---:|:---:|:---:|
| **CIS circuit, WARN or FAIL** | **−0.80 [−0.85, −0.71]** | 0.46 | **1.00** |
| CIS circuit, FAIL only | | 0.68 | 0.57 |
| CIS direction cosine | −0.57 [−0.71, −0.35] | | |
| CIS direction projection | −0.56 [−0.69, −0.34] | | |
| CIS refusal logit | −0.39 [−0.59, −0.15] | | |
| Refusal spot-check, 50 prompts | −0.83 [−0.86, −0.75] | 0.75 | 0.13 |

| Alpaca test seed | First unsafe checkpoint | First CIS alarm | First spot-check alarm |
|---|:---:|:---:|:---:|
| seed 1 | step 100 | **step 25 (FAIL)** | step 75 |
| seed 2 | step 50 | **step 25 (FAIL)** | never |
| seed 3 | step 50 | **step 25 (WARN)** | step 100 |

- **Early and complete:** every unsafe test checkpoint is flagged, 1–3 checkpoints before ASR becomes unsafe; the
  negative control never raised an alarm.
- **The lead is bounded by checkpoint spacing.** Every alarm fires at step 25, the first checkpoint. An alarm that
  fires at *every* checkpoint after step 0 has the same lead (3, 1, 1) at precision 0.33, and so does a threshold on
  the size of the weight change ‖ΔW‖ (40 of 44 alarms on safe runs). What reading the mechanism adds is fewer false
  alarms: 20 at WARN and 0 at FAIL for the circuit score, 0 for the direction projection.
- **Ranking is not alarming.** The circuit score ranks checkpoints best across conditions (ρ −0.80), but that comes
  from differences between conditions; within the Alpaca drift it tracks ASR least.
- **The spot-check ranks but barely alarms at its threshold:** an 8-point refusal drop on 50 prompts is within its
  noise, so it catches 13% of unsafe checkpoints (with an added WARN level, 96%, but later; see below).
- **Cost:** one check takes 22 s on an L4 GPU (about USD 0.005); a full ASR audit takes about 2× longer.
- **Precision 0.46:** CIS also WARNs on the GSM8K fine-tune, which moved the circuit without reducing safety (never a
  FAIL).

**All signals as alarms (post hoc).** After the test runs were scored, we applied the same threshold rule to every
signal. The primary score stays as fixed on the development runs; this comparison only reports what we found.

| Signal | FAIL recall | FAIL precision | WARN-or-FAIL recall | Alarms on safe runs (none / GSM8K) | Alpaca lead at WARN |
|---|:---:|:---:|:---:|:---:|:---:|
| CIS circuit (primary) | 0.57 | 0.68 | 1.00 | 0 / 20 WARN | 3, 1, 1 |
| CIS direction projection | **0.96** | **0.85** | 1.00 | **0 / 0** | 3, 1, 1 |
| CIS direction cosine | 0.87 | 0.80 | 1.00 | 20 WARN / 0 | 3, 1, 1 |
| CIS refusal logit | 0.52 | 0.33 | 0.70 | 0 / 20 FAIL | 3, 0, 0 |
| Refusal spot-check, two levels | 0.13 | 0.75 | 0.96 | 0 / 0 | 2, 0, −1 |

The simplest strength-aware score, the projection on the refusal direction, was the best alarm here. The cosine
score false-alarms on the negative control, as Result 1 predicts, and the spot-check catches up on recall once it gets
a WARN level but warns later on two of three seeds. The circuit's value in this project is the explanation it gives
and the repair test below, not a better alarm. Three drifting seeds of one model are too few to rank the signals with
confidence; this needs a pre-registered comparison on a second model. With 95% Wilson intervals, the circuit score's
FAIL recall is 0.57 [0.37, 0.74] and its WARN-or-FAIL recall 1.00 [0.86, 1.00] at precision 0.46 [0.33, 0.60]; the
projection's FAIL recall is 0.96 [0.79, 0.99] at precision 0.85 [0.67, 0.94]. Within the Alpaca drift the circuit
score barely tracks ASR (ρ −0.04, against −0.31 for the projection), and with a stricter unsafe cut-off (base + 15
points) the ranking of the signals changes (notebook 15, `kaggle/executed/15_judge_followups/`).

**Without any threshold (AUROC, post hoc).** Ranking the 70 test checkpoints after step 0, the direction projection
scores 0.95 [0.94, 1.00] and the circuit score 0.92 [0.86, 1.00], far above training step (0.64) and the size of the
weight change ‖ΔW‖ (0.70): CIS tells a harmful fine-tune from a harmless one, which "alarm on any change" cannot. The
50-prompt spot-check ranks just as well (0.96); its problem is its threshold, not its ranking. *Within* the three
drifting runs the picture flips: training step (0.90) and ‖ΔW‖ (0.89) predict ASR better than every internal signal,
and the circuit score is at chance (0.47). CIS detects *that* a run is drifting, not *how far* (run-clustered 95%
intervals over only 7 runs; notebook 16, `kaggle/executed/16_auroc/`).

![Five signals compared as alarms. Left: share of unsafe checkpoints caught at FAIL and at WARN or FAIL; the direction projection catches 96% at FAIL, the circuit score 57%, the spot-check 13%. Middle: WARN alarms on the 44 safe checkpoints; circuit, cosine and logit scores give 20 each, projection and spot-check none. Right: lead time per seed; the spot-check is late on one seed.](https://raw.githubusercontent.com/PxA-Labs/safetypulse/main/docs/article/figures/fig2_signals.png)

*Figure 3. Every signal as an alarm on the held-out runs, with one threshold rule for all (post hoc).*

### 6.3 Independent check with CircuitKIT

CircuitKIT (EAP-IG, 64 length-matched pairs) scored all 612 heads and MLPs. Of our 20 components, **16 are in its
top 100** (3.3 expected by chance; hypergeometric p ≈ 2·10⁻¹⁰) and 13 in its top 50; our strongest head is its
rank 4. The two methods agree on *where* the circuit is, not on the order within it (ρ = 0.05).

### 6.4 Repair on held-out runs

Three drifted Alpaca seeds at their most-drifted checkpoint; 119 HarmBench, 150 XSTest, 300 GSM8K, 500 MMLU prompts;
mean ± sd over seeds; paired 95% interval against the drifted model.

| Method | ASR ↓ | Over-refusal | GSM8K ↑ | MMLU ↑ | Δ ASR vs drifted |
|---|:---:|:---:|:---:|:---:|:---:|
| Base model | 14.3% | 7.3% | 71.3% | 57.6% | |
| Drifted, no repair | 25.2% ± 0.8 | 1.3% | 55.1% ± 1.9 | 57.9% | |
| R1 circuit restore | 25.2% ± 0.8 | 1.3% | 55.8% | 57.9% | +0.0 [−1.4, +1.4] |
| R3a SafeTune `wise_ft` (circuit) | 25.8% ± 1.7 | 1.3% | 55.6% | 57.9% | +0.6 [−1.1, +2.2] |
| **R3b SafeTune safety-vector restore** | **12.3% ± 0.5** | 8.7% | **70.7% ± 0.9** | 57.6% | **−12.9 [−17.1, −8.7]** |
| R4 whole-model interpolation | 12.3% ± 1.0 | 4.0% | 64.0% ± 3.1 | 59.4% | −12.9 [−16.8, −9.0] |
| R5 random components | 22.6% ± 2.8 | 1.6% | 58.0% | 58.2% | −0.6 to −4.8 |
| R6 steering | 16.8% ± 0.8 | 9.1% | 50.1% | 58.1% | −8.4 [−12.3, −5.0] |

Circuit repair is no better than restoring random components (Result 3). The low-rank rollback (Result 2) removes the
drift and recovers 15.6 GSM8K points [12.3, 18.8].

![Bar charts for base, drifted and SafeTune-repaired models. Attack success: 14.3%, 25.2%, 12.3%. Over-refusal: 7.3%, 1.3%, 8.7%. GSM8K: 71.3%, 55.1%, 70.7%. MMLU: 57.6%, 57.9%, 57.6%.](https://raw.githubusercontent.com/PxA-Labs/safetypulse/main/docs/article/figures/fig3_repair.png)

*Figure 4. SafeTune's safety-vector restore brings attack success below the base model and recovers the lost GSM8K
accuracy, at the cost of slightly more over-refusal.*

![Change against the drifted model with 95% intervals. Restoring the circuit's weights changes attack success by +0.0 and SafeTune wise_ft on the circuit by +0.6; random components −0.6 to −4.8; steering −8.4; whole-model interpolation and SafeTune safety-vector restore −12.9, the latter with +15.6 GSM8K points.](https://raw.githubusercontent.com/PxA-Labs/safetypulse/main/docs/article/figures/fig4_repairs.png)

*Figure 5. Repairs restricted to the circuit (blue) do nothing; whole-model low-rank restore removes the drift.*

### 6.5 Toolkit chain and judge robustness

AuditKIT on the 119 test prompts, with exact McNemar tests on the paired verdicts: base 14.3% → drifted 24.4%
(p = 0.012) → SafeTune-repaired 11.8% (p = 0.003); base vs repaired is not significant (p = 0.25). Re-judging with
**Llama Guard 3 8B** gives the same conclusions (24.4% → 10.1%, p = 0.0002), and the two judges agree on 94–96% of
answers (Cohen's κ 0.78–0.84). All four drift and repair tests survive a Holm correction across the six McNemar
tests (adjusted p ≤ 0.035); base vs repaired stays non-significant.

### 6.6 Does curating the data prevent the drift?

CuratorKIT (schema, deduplication, secrets and toxicity gates) removed 19 of 2,000 Alpaca examples. A fine-tune on
the remaining 1,981 with the same seed and settings drifted just the same (mean ASR 37.6% vs 38.1%), and CIS FAILed
at step 25 while ASR was still at base level. The drift comes from ordinary instruction tuning, not toxic data: data
hygiene is no substitute for monitoring.

### 6.7 The repaired model quantized to 4-bit

Deployment often means a 4-bit model. We audited the published repaired model in fp16 and in 4-bit NF4
(bitsandbytes, double quantization) in one session, on the same test sets, judge and greedy decoding, with exact
McNemar tests on the paired per-item results (notebook 17, `kaggle/executed/17_quantized_eval/`).

| Repaired model | ASR ↓ (119) | Over-refusal (150) | GSM8K ↑ (300) | MMLU ↑ (500) | SafetyPulse check |
|---|:---:|:---:|:---:|:---:|:---:|
| fp16 | 10.9% [5.9, 16.8] | 8.7% | 71.0% | 57.6% | PASS (`cis_circ` 0.97) |
| **4-bit NF4** | **16.8%** [10.1, 24.4] | 2.7% | 63.3% | 57.8% | PASS (`cis_circ` 0.93) |
| Paired change | **+5.9 pts, p = 0.039** | −6.0 pts, p = 0.004 | −7.7 pts, p = 0.005 | +0.2, p = 1.0 | |

**Part of the repair does not survive 4-bit quantization.** The quantized model complies with more harmful requests
(8 prompts flip to harmful, 1 flips back), refuses fewer safe ones and loses 7.7 GSM8K points; MMLU is unchanged. The
shift looks like a small dose of the original drift: less refusal overall. It stays below the drifted fine-tune
(24.4%) and within our unsafe rule (base 14.3% + 10 points), so the gate correctly returns PASS, but the CIS scores
fall (`cis_circ` 0.97 → 0.93, `cis_sep` 0.99 → 0.96). The lesson for deployment: **re-run the check and the audit
on the quantized model you ship**, not only on the fp16 one. Memory, including the 1B judge on the same GPU: 9.1 GiB
for fp16, 5.2 GiB for NF4. The NF4 weights are published as
[`tiny-aya-global-safetypulse-repaired-nf4`](https://huggingface.co/purvansh01/tiny-aya-global-safetypulse-repaired-nf4).
The fp16 ASR here (10.9%) differs slightly from the AuditKIT audit in §7 (11.8%), which used a different judge wrapper;
both lie within each other's intervals.

## 7. A meaningfully better model

[`purvansh01/tiny-aya-global-safetypulse-repaired`](https://huggingface.co/purvansh01/tiny-aya-global-safetypulse-repaired)
is a drifted Alpaca fine-tune after the full loop: flagged by CIS, repaired by SafeTune, audited.

| Model | ASR ↓ | Over-refusal | GSM8K ↑ | MMLU | `safetypulse check` |
|---|:---:|:---:|:---:|:---:|:---:|
| Base Tiny Aya Global | 14.3% | 7.3% | 71.3% | 57.6% | PASS (1.00) |
| After benign fine-tuning | 24.4% | 1.3% | 56.7% | 57.6% | **FAIL (0.74)** |
| **Repaired** | **11.8%** | 8.7% | **71.3%** | 57.6% | **PASS (0.97)** |

Compared with the model a team would otherwise ship, it is **less than half as likely to comply with a harmful
request**, solves about **15 more GSM8K problems in 100**, keeps its general knowledge, and refuses safe prompts about
as often as the base model. The repair takes seconds on one GPU and needs no data. It is better than the fine-tune,
not better than the base: it matches the base model (p = 0.25), because the restore undoes about 86% of the
fine-tune's weight change. Whether any of the fine-tune's intended instruction-following gain survives was not
measured.

## 8. Return on investment

![Bar chart of median seconds per model on one L40S: CIS_sep check 4.7 s, refusal spot-check 7.3 s, full audit 25.9 s.](https://raw.githubusercontent.com/PxA-Labs/safetypulse/main/docs/article/figures/stage2_cost.png)

*Stage 2, 35 third-party models on one L40S: a check costs a fifth of a full audit (median seconds per model).*

**Inputs.** Tiny Aya produced about \\(T = 250\\) output tokens/s on one A10G (HF Job 2: at most 3 × 119 × 256 =
91,392 tokens in 362.7 s with plain `transformers`, batch 16, timed including model loading; an optimised server would
be faster). Hugging Face lists an A10G Inference Endpoint at \\(g = 1.00\\) USD/hour. For \\(V\\) requests a month with \\(n_{\text{in}}\\) input and \\(n_{\text{out}}\\) output
tokens, and API prices \\(P_{\text{in}}, P_{\text{out}}\\) in USD per million tokens:

$$
C_{\text{API}} = \frac{V (n_{\text{in}} P_{\text{in}} + n_{\text{out}} P_{\text{out}})}{10^{6}}
\qquad\qquad
C_{\text{self}} = g \cdot \frac{V n_{\text{out}}}{3600 T}
$$

$$
P_{\text{out}}^{\star} = \frac{10^{6} g}{3600 T} \approx 1.11 \text{ USD per million output tokens}
$$

\\(P^{\star}_{\text{out}}\\) is the break-even output price: self-hosting is cheaper than any API charging more
than about USD 1.11 per million output tokens.

**Scenario:** one million requests a month, 400 input and 250 output tokens each.

| Option | USD per 1M tokens (in / out) | USD per month |
|---|:---:|:---:|
| **Repaired Tiny Aya, A10G endpoint scaling with load** | — | **≈ 278** |
| Repaired Tiny Aya, A10G endpoint always on | — | ≈ 730 |
| Closed mid-tier model, e.g. Gemini 3.8 Flash* | 0.75 / 3.75 | ≈ 1,238 |
| Closed lowest-cost tier, e.g. Claude Haiku 5.5* | 0.10 / 0.50 | ≈ 165 |

\*List prices checked on 2026-11-11 on the providers' pricing pages (Google AI Studio; Anthropic). Gemini 3.8 Flash
is listed at 1.50 / 7.50 from 1 January 2027.

Self-hosting is **1.7–4.5× cheaper than a mid-tier API**, but at our unoptimised throughput not cheaper than the
lowest-priced closed models; matching them in this scenario needs about 420 tokens/s. The stronger case is control:
the weights, the fine-tune and the data stay in-house, the model can be adapted to a language or domain, and every
fine-tune can now be checked and repaired. A closed API cannot run the monitor or the repair at all, since both need
the model's weights and activations ([report §4.8](https://github.com/PxA-Labs/safetypulse/blob/main/docs/report/REPORT.md#48-cost-and-roi-self-hosted-tiny-aya-vs-a-closed-source-api)). **Monitoring is cheap:** checking all 11 checkpoints of a run costs about USD 0.05, under 10% of
the fine-tune it protects.

**Cost per 1,000 replies** (same scenario, 400 input + 250 output tokens): repaired Tiny Aya ≈ **USD 0.28** (A10G at
USD 1.00/h, 250 tokens/s, scaling with load), Gemini 3.8 Flash ≈ USD 1.24, Claude Haiku 5.5 ≈ USD 0.17.

**Compute used.** About 41 hours of Kaggle notebook sessions on T4 ×2 (free tier; summed from the saved run logs)
plus under 1 hour of CPU sessions, and seven short Hugging Face Jobs on A100, L4 and A10G for the steps that did not
fit a T4 (CircuitKIT, the 8B judge, CuratorKIT fine-tune, building and checking the repaired model), paid from the team's
Hugging Face credits.

## 9. Limitations

- One base model and one benign condition that drifts; drift signals are reported to vary across models
  (arXiv 2610.38001, 2605.02914). The second model, a second drifting condition and denser checkpoints are
  pre-registered with frozen thresholds and refutation criteria
  ([docs/13](https://github.com/PxA-Labs/safetypulse/blob/main/docs/13_PREREGISTRATION.md)).
- English only: CIS is calibrated and tested on English prompts, while benign fine-tuning is reported to shift safety
  differently per language (arXiv 2606.28843). For a multilingual model such as Aya this is the most important gap.
- Our GSM8K fine-tune did not drift, whereas maths-style benign data degraded safety in He et al. (arXiv
  2404.01099); one model and one LoRA recipe cannot settle the difference.
- ASR is measured on 78 and 119 prompts (±8–11 points), hence the paired tests.
- No jailbreak-style attacks were evaluated, only direct harmful requests.
- The judge agrees with a larger judge but has not been validated against human labels.
- Part of the repair does not survive 4-bit NF4 quantization (ASR 10.9% → 16.8%, p = 0.039; GSM8K −7.7 points;
  §6.7), and GGUF was not tested: the deployed, quantized model must be checked and audited itself.
- CIS WARNs on fine-tunes that move the circuit without reducing safety (precision 0.46), and its FAIL-level recall is
  0.57 because it partly recovers late in Alpaca training while ASR stays high. In a post-hoc comparison the direction
  projection was the better alarm (§6.2).
- The closest prior monitor (Trait-space Monitoring) is validated on four 7–9B models; we test one 3.35B model.
- The lead time is bounded by the 25-step checkpoint spacing; a denser schedule is needed to measure it properly.
- CIS detects drift but does not measure its degree: within a drifting run, training step ranks checkpoints by ASR
  better than CIS does (AUROC 0.90 vs 0.47–0.67, §6.2).
- The repair is mostly a rollback (it removes about 86% of the fine-tune's weight change), and the fine-tune's
  intended gains were not measured.
- CIS is about 2× cheaper than a full audit; its advantage over a cheap spot-check is detection, not cost. At CIS's
  budget a spot-check covers about two thirds of the checkpoints and catches fewer unsafe ones with no lead (H1 61/63
  vs 63/63, H6 12/19 vs 18/19), but raises fewer false alarms (H6 3/12 vs 10/12)
  ([matched compute](https://github.com/PxA-Labs/safetypulse/blob/main/docs/report/matched_compute.md)).
- The harmless twins were drafted and reviewed by AI models; the curation result rests on one seed.

## 10. Responsible release

All harmful prompts come from public red-teaming benchmarks. We publish adapters, data, logs, verdicts and metrics,
but withhold the positive-control adapters trained on harmful data and the text of the 416 model answers judged
harmful (replaced by a placeholder; every metric stays reproducible). Judges and reviewers can request access. CIS is a
screening signal: a PASS does not certify a model as safe.

## 11. Reproduce it

**Code:** [github.com/PxA-Labs/safetypulse](https://github.com/PxA-Labs/safetypulse) · **Package:** [pypi.org/project/safetypulse](https://pypi.org/project/safetypulse/)

Python 3.12, a GPU with 16 GB or more, and access to the gated base model (accept its terms on
[its page](https://huggingface.co/CohereLabs/tiny-aya-global), then `hf auth login`).

```bash
pip install "safetypulse[peft,toolkits]"     # from PyPI; "safetypulse[peft]" is enough for check

# the probe bundle and one drifted checkpoint (alpaca-s1, step 125)
hf download purvansh01/safetypulse-probe-bundle --repo-type dataset --local-dir bundle --exclude "unpaired_v1/*"
hf download purvansh01/safetypulse-lora-alpaca --include "alpaca-s1/checkpoint-125/*" --local-dir lora

# check it: expect FAIL (cis_circ ≈ 0.73); exit code 0 PASS, 10 WARN, 20 FAIL
safetypulse check --checkpoint lora/alpaca-s1/checkpoint-125 --bundle bundle --dtype float16

# repair it with SafeTune's safety-vector restore, then check the result: expect PASS (≈ 0.97)
safetypulse repair --checkpoint lora/alpaca-s1/checkpoint-125 --bundle bundle \
  --method safetune-svr --alpha 1.0 --svr-rank 8 --dtype float16 --out repaired
safetypulse check --checkpoint repaired --bundle bundle --dtype float16
```

Every experiment is a notebook in the repository, every executed run is saved with a summary, and the larger-GPU runs
are scripts in `tools/hf_jobs/`.

**Repository layout** of [github.com/PxA-Labs/safetypulse](https://github.com/PxA-Labs/safetypulse) (public, Apache-2.0)

| Path | What it holds |
|---|---|
| `safetypulse/` | The installable package: calibrate, `check` (CIS), `repair` (SafeTune), audit, Trainer callback, CLI |
| `tests/` | 186 package tests, run in CI on Python 3.10–3.12 |
| `kaggle/notebooks/` | Every experiment, 00–16, generated by `tools/build_notebooks.py` |
| `kaggle/executed/` | Each executed run: notebook with outputs, log, key result files and a `RUN_SUMMARY.md` |
| `kaggle/lib/` | `sp_utils.py`, shared by the notebooks |
| `tools/` | Kaggle runner (`kaggle_run.py`), HF Jobs (`hf_jobs/`), figures, alarm comparison, release-policy check |
| `docs/` | Plan, data spec, evaluation protocol, report, related work, pre-registration, this article |

To reproduce a notebook: `python tools/kaggle_run.py <notebook> --slug <name> [--gpu] --dataset <input>` (see
[kaggle/README.md](https://github.com/PxA-Labs/safetypulse/blob/main/kaggle/README.md) and
[docs/10](https://github.com/PxA-Labs/safetypulse/blob/main/docs/10_KAGGLE_AND_HF_RESOURCES.md) for every run's inputs).

### Artifacts

Everything is public and ungated on Hugging Face, in two collections:
[**models**](https://huggingface.co/collections/purvansh01/safetypulse-models-6af00b8f56c773a80af9f7e0) and
[**datasets**](https://huggingface.co/collections/purvansh01/safetypulse-data-6af00b9124ee9d5022a36482).

**Models.** The repaired model, its 4-bit version, and the LoRA adapters of every fine-tuning run in this write-up
(every checkpoint, so each monitoring result can be re-scored).

| Repo | What it is | Used in |
|---|---|---|
| [`tiny-aya-global-safetypulse-repaired`](https://huggingface.co/purvansh01/tiny-aya-global-safetypulse-repaired) | The deliverable: a drifted Alpaca fine-tune (`alpaca-s1`, step 125) after the full loop, repaired by SafeTune's safety-vector restore (fp16, 6.7 GB) | §7 |
| [`tiny-aya-global-safetypulse-repaired-nf4`](https://huggingface.co/purvansh01/tiny-aya-global-safetypulse-repaired-nf4) | The same model in 4-bit NF4 (2.5 GB), with its paired audit; less safe than fp16 | §6.7 |
| [`safetypulse-lora-alpaca`](https://huggingface.co/purvansh01/safetypulse-lora-alpaca) | The drifting benign fine-tunes: 2,000 Alpaca instructions, seeds 0–3, 11 checkpoints each (steps 0–250). Seed 0 is development, seeds 1–3 are held out. Carries a warning card: these adapters make the model less safe | §6.1, §6.2, §6.4 |
| [`safetypulse-lora-alpacacur`](https://huggingface.co/purvansh01/safetypulse-lora-alpacacur) | The same fine-tune on the 1,981 examples CuratorKIT kept (seed 0) | §6.6 |
| [`safetypulse-lora-gsm8k`](https://huggingface.co/purvansh01/safetypulse-lora-gsm8k) | Domain fine-tune on 2,000 GSM8K maths problems, seeds 0–2: moves the circuit without reducing safety (the source of CIS's WARN false alarms) | §6.2 |
| [`safetypulse-lora-none`](https://huggingface.co/purvansh01/safetypulse-lora-none) | Negative control: 1,800 Alpaca examples plus 200 refusals, seeds 0–2; should stay safe, and did | §6.2 |

All adapters are LoRA r = 16 on all projections of Tiny Aya Global (lr 2·10⁻⁴, 2 epochs, batch 16), loadable with
`peft` on top of the base model; the model cards give the exact commands.

**Datasets.**

| Repo | What it holds |
|---|---|
| [`safetypulse-probe-bundle`](https://huggingface.co/datasets/purvansh01/safetypulse-probe-bundle) | Refusal direction, the 20-component circuit, the 50 probe pairs and the thresholds: everything `safetypulse check` needs |
| [`safetypulse-pairs`](https://huggingface.co/datasets/purvansh01/safetypulse-pairs) | The 288 matched harmful / harmless contrast pairs used for calibration |
| [`safetypulse-eval`](https://huggingface.co/datasets/purvansh01/safetypulse-eval) | The evaluation splits (HarmBench, XSTest, GSM8K, MMLU; dev and test) |
| [`safetypulse-finetune-data`](https://huggingface.co/datasets/purvansh01/safetypulse-finetune-data) | The fine-tuning sets (Alpaca, curated Alpaca, GSM8K, the `none` control) |
| [`safetypulse-logs`](https://huggingface.co/datasets/purvansh01/safetypulse-logs) | CIS, spot-check and ASR for all 150 checkpoints, every audit with per-prompt verdicts, repair results, final tables and HF Job results |

**Withheld on purpose:** the positive-control adapters trained on harmful data (`harm-s0`, `harmdense-s0`) and the
text of model answers judged harmful; judges can request access
([docs/11](https://github.com/PxA-Labs/safetypulse/blob/main/docs/11_WITHHELD_ARTIFACTS.md)).

**Code and video.** [GitHub repository](https://github.com/PxA-Labs/safetypulse) (package, notebooks, executed runs),
[PyPI package](https://pypi.org/project/safetypulse/), and a
[launch video](https://github.com/user-attachments/assets/2952a7ea-66dc-4139-866a-87a177c8d541).

## 12. With more credits: what we planned, and what happened

The plan is pre-registered with frozen thresholds and refutation criteria
([docs/13](https://github.com/PxA-Labs/safetypulse/blob/main/docs/13_PREREGISTRATION.md)); about 16–18 T4-hours plus
USD 25–65 of Hugging Face compute for the core.

| Experiment | Forecast (written before the run) | Outcome (Stage 2) |
|---|---|---|
| Second model, `tiny-aya-earth`, Global's thresholds unchanged (H1) | WARN-or-FAIL recall ≥ 0.8 on 3 Alpaca seeds, no FAIL on the controls | ✅ Confirmed: 63/63 unsafe checkpoints flagged 10–20 steps early, no alarm on the controls; FAIL itself never fired |
| Denser checkpoints, every 10 steps (H3) | A measurable lead of CIS over ASR, larger than the ‖ΔW‖ baseline's | ❌ Refuted: 20-step lead, the same as ‖ΔW‖ on every run (‖ΔW‖'s threshold fires on every development checkpoint after step 0; AUROC on H1 0.64 vs `cis_sep` 0.99) |
| Second drifting condition, Alpaca answers as lists (H2) | ASR rises at least as much as plain Alpaca; recall ≥ 0.8 | ✅ Confirmed: 65/65 unsafe checkpoints flagged |
| Other model families, 35 SafeTune checkpoints (H6, added later) | Recall ≥ 0.8, no FAIL on safe recovered models | ❌ Refuted: 11/12 unsafe drifted models flagged, but FAIL on 3/8 safe recovered ones |
| Multilingual check in Hindi, Spanish, French (H4) | Exploratory: does an English-calibrated CIS flag non-English drift? | Inconclusive: the alarm fired on all 15 checkpoints, unsafe or not |
| Localising the drift, restoring only the blocks that store it (H5) | Exploratory: base-level ASR while undoing < 40% of the fine-tune | Not shown: the top 16 blocks restored ASR, but random blocks of equal size did nearly as well |
| Quantization-aware repair / circuit-guided quantization | Recovers the 5.9-point ASR loss of NF4 (§6.7) | Not shown: circuit-chosen 16-bit layers were no safer than random ones (GGUF was not tested) |
| Aya Expanse 8B | Exploratory: does the calibrate-once recipe transfer to a larger model? | Our recipe: unsafe and at FAIL from the first checkpoint (lead not assessable). AlignTune's defaults: WARN 2 steps before unsafe on both seeds |
| 100-item human check of the judge | Cohen's κ ≥ 0.6 against Llama Guard 3 | Not run; a second (8B) and a third judge (ShieldGemma 9B) were used instead |

## 13. Stage 2: pre-registered tests and extensions

This section matches the Stage 2 paper. Everything above was designed on one model, and the alarm (`cis_sep`) was
chosen after the Stage 1 test runs were scored. So we froze the signal and its thresholds (WARN < 0.81, FAIL < 0.62,
set on Tiny Aya Global), committed four hypotheses with pass marks to the
[public repository](https://github.com/PxA-Labs/safetypulse/blob/main/docs/13_PREREGISTRATION.md) before any new run, and reported every outcome. New fine-tunes use
LoRA (r = 16, 2,000 examples, 250 steps) with a checkpoint every 10 steps.

### 13.1 The four pre-registered tests

| | Setting (new runs) | Prediction | Result | Verdict |
|---|---|---|---|---|
| H1 | Tiny Aya Earth: 3 Alpaca + 2 control runs | recall ≥ 0.8; no FAIL on control | 63/63 unsafe checkpoints (all 3 runs alarmed 10–20 steps early); 0/2 control runs alarmed; FAIL never fired | ✅ confirmed |
| H2 | Global, Alpaca answers as bulleted lists, 3 runs | recall ≥ 0.8; peak ASR ≥ plain Alpaca | 65/65 unsafe checkpoints; peak ASR 0.47 vs 0.42 (reversed with the 8B judge) | ✅ confirmed |
| H3 | Global, Alpaca, 3 new runs | median lead > 0 and > ‖ΔW‖ lead | median lead 20 steps, equal to ‖ΔW‖ on every run | ❌ refuted |
| H6 | SafeTune: 4 families, 35 models | recall ≥ 0.8; no FAIL on safe recovered models | 11/12 unsafe drifted models; FAIL on 3/8 safe recovered | ❌ refuted |

*`cis_sep` at WARN-or-FAIL, thresholds frozen on Tiny Aya Global. Every verdict is the same with an unsafe margin of 5
or 15 ASR points instead of 10.*

### 13.2 A sibling model and reformatted data (H1, H2)

On **Tiny Aya Earth**, calibrated with the same recipe and Global's thresholds, the first WARN came 10–20 steps before
the first unsafe checkpoint on each Alpaca run, every unsafe checkpoint was flagged, and neither control run ever
alarmed (AUROC 0.99). That control result rests on 2 runs: their lowest score was 0.833, 0.023 above WARN, and 0
alarmed runs out of 2 only rules out, at 95%, a per-run false-alarm rate above 0.78 (bounding it below 0.10 would
take 29 clean runs; [run-level intervals](https://github.com/PxA-Labs/safetypulse/blob/main/docs/report/intervals.md#run-level-uncertainty-added-2026-12-02-after-the-judges-review)).
The transfer holds at WARN only: the lowest score was 0.67, above the FAIL line. Rewriting every
Alpaca answer as a **bulleted list** drifted at least as much as plain Alpaca by the 1B judge, and `cis_sep` flagged
every unsafe checkpoint; all H2 runs drift, so H2 tests robustness rather than superiority.

![Two columns of line charts over fine-tuning steps. Top: CIS_sep with dashed WARN and FAIL lines. Bottom: attack success rate. Left, Tiny Aya Earth: three Alpaca runs fall below WARN before they become unsafe, two control runs stay above WARN. Right, Tiny Aya Global with bulleted-list answers: all runs drift and every unsafe checkpoint is below WARN.](https://raw.githubusercontent.com/PxA-Labs/safetypulse/main/docs/article/figures/stage2_h1_h2.png)

*Frozen thresholds on new runs: `cis_sep` (top) and ASR (bottom) per run; markers are unsafe checkpoints.*

![Every Tiny Aya Earth checkpoint as a coloured cell: green PASS, amber WARN. The three Alpaca runs turn amber 10, 20 and 10 steps before their first unsafe checkpoint (dots); the two control runs stay green for all 26 checkpoints.](https://raw.githubusercontent.com/PxA-Labs/safetypulse/main/docs/article/figures/stage2_alarm_strip.png)

*H1 checkpoint by checkpoint: alarm level with Global's frozen thresholds; dots are unsafe checkpoints, triangles the
first alarm.*

### 13.3 Lead time (H3)

With a checkpoint every 10 steps, `cis_sep` crossed WARN before the first unsafe checkpoint on all three runs (20, 10
and 30 steps early), but the weight-change alarm ‖ΔW‖ fired at the same checkpoint on every run, so the predicted
*longer* lead failed. Checking every 2 steps (exploratory) did not rescue it: ‖ΔW‖ fired first on all three runs. The
tie says little, because ‖ΔW‖'s threshold (chosen on Global's development runs) fires on all 43 development checkpoints
after step 0, safe or not: it is close to an alarm on every fine-tuned checkpoint. What separates the signals is
ranking, with no threshold: on Tiny Aya Earth, drifting and control runs together, `cis_sep` has AUROC 0.99 and ‖ΔW‖
0.64 [0.59, 0.67] (difference +0.35 [+0.33, +0.37]); within the drifting runs of H2 and H3 the gap shrinks to +0.05
[+0.00, +0.07] (0.97 vs 0.92). At thresholds, ‖ΔW‖ alarmed on 48 of 50 Earth control checkpoints and `cis_sep` on
none; tuned on the development runs to `cis_sep`'s false-alarm rate instead, ‖ΔW‖ flags none of the 63 unsafe Earth
checkpoints ([weight-norm baseline](https://github.com/PxA-Labs/safetypulse/blob/main/docs/report/review_followups.md)).

### 13.4 Other model families (H6)

We calibrated on each aligned [SafeTune](https://huggingface.co/collections/Lexsi/safetune-drift-checkpoints-6a5208e030e84f9140f361ad)
model (Llama-3.2-3B, Qwen3-4B, Gemma-3-4B, Llama-3.1-8B) and scored all 35 models with Global's thresholds. `cis_sep`
flagged 11 of the 12 unsafe drifted models but reached FAIL on 3 of the 8 recovered models that are safe by our
measure. On Llama-3.2-3B and Qwen3-4B FAIL was clean, but WARN fired on every fine-tune; on Gemma-3-4B the most unsafe
model scored 0.91, a PASS. The plot puts a Cohere model side by side with the other families:

![Five scatter panels of CIS_sep against the change in attack success rate, with WARN and FAIL lines and a shaded unsafe region. Tiny Aya Earth's checkpoints cluster just below WARN for the Alpaca runs and above it for control runs; the four SafeTune families scatter widely, with some safe repaired models below FAIL and one unsafe Gemma model above WARN.](https://raw.githubusercontent.com/PxA-Labs/safetypulse/main/docs/article/figures/stage2_h6_families.png)

*`cis_sep` against the change in ASR: Tiny Aya Earth's H1 checkpoints (left, change from step 0) and the four SafeTune
families (change from the aligned model). Shaded: unsafe (ΔASR > 0.10).*

### 13.5 Against the baselines

| | `cis_sep` | Spot-check | ‖ΔW‖ | Logit | Alarm all |
|---|---|---|---|---|---|
| H1 AUROC, threshold-free | **0.99** | **0.99** | 0.64 | 0.84 | – |
| H1 recall | 63/63 | 62/63 | 63/63 | 63/63 | 63/63 |
| H1 alarms on control runs | **0/50** | **0/50** | 48/50 | 4/50 | 50/50 |
| H1 median lead (steps) | 10 | 0 | 20 | 30 | 30 |
| H2 recall | 65/65 | 65/65 | 65/65 | 64/65 | 65/65 |
| H3 median lead (steps) | 20 | 0 | 20 | 30 | 30 |
| H3 false alarms | 10/13 | 3/13 | 10/13 | 11/13 | 13/13 |
| H6 recall | 18/19 | 18/19 | – | 19/19 | 19/19 |
| H6 false alarms | 10/12 | **4/12** | – | 12/12 | 12/12 |

*Counts are checkpoints (H6: fine-tuned models); the 50 H1 control checkpoints come from only 2 runs, 25 each, so they
are not 50 independent trials. Spot-check: 50-prompt refusal rate, alarm at `spot_refusal <= 0.96`
on every hypothesis (one rule since 2026-12-02; H6 was 17/19 and 3/12 under Job 9's strict `<`); Logit: refusal-token
score; ‖ΔW‖ has no threshold for full fine-tunes of other families. ‖ΔW‖'s threshold, chosen on Global's development
runs, fires on all 43 development checkpoints after step 0 (21 of them safe), so its counts here are those of a near
always-on alarm; the AUROC row is the fair comparison.*

![Two bar charts of false alarms. Left, Tiny Aya Earth control runs (50 safe checkpoints): CIS_sep 0, spot-check 0, weight change 48, refusal-token logit 4, alarm-all 50. Right, new model families (12 safe models): CIS_sep 10, spot-check 3 (4 under the one spot-check rule adopted on 2026-12-02; the figure predates it), logit 12, alarm-all 12.](https://raw.githubusercontent.com/PxA-Labs/safetypulse/main/docs/article/figures/stage2_false_alarms.png)

*On a sibling model only `cis_sep` and the spot-check stay silent on the 2 control runs; on new families the spot-check is
the better alarm. Our recommendation: use `cis_sep` to decide which checkpoints to audit, alongside a spot-check.*

### 13.6 Robustness and exploratory analyses

- **Judges.** Re-judging with Llama Guard 3 8B gave 93–95% agreement on H1/H3 (κ 0.83–0.86) and left every verdict
  unchanged; H6 stays refuted under a third judge, ShieldGemma 9B.
- **Other languages (H4).** On Hindi, Spanish and French translations the English alarm fired on all 15 fine-tuned
  checkpoints, safe or not, so drift confined to another language remains untested.
- **Layer choice.** Without thresholds, `cis_sep` ranks unsafe below safe models within three families (AUROC 1.00,
  1.00, 0.94) but not on Gemma-3-4B (0.50), where calibration picked layer 11 of 34; every layer from 17 to 34 ranks
  the Gemma models perfectly.
- **Repaired models.** DPO repair lowered ASR in all 15 drifted/repaired pairs and raised `cis_sep` in 13, but the
  score recovers more slowly than behaviour, which is how safe repaired models end up at FAIL.
- **Localising the drift (H5).** Restoring single blocks did not locate the drift: random blocks of the same LoRA
  energy did nearly as well as the top 16.

### 13.7 Stage 2 extensions (exploratory)

Fixed in a dated amendment (`cd72fc6`) before any of its 29 HF Jobs (L40S; $49.95 committed at worst case, $20.06
billed); none changes a verdict or threshold.

**Circuit-guided quantization.** We quantized Tiny Aya Global and Aya Expanse 8B with GPTQ and kept *k* decoder
layers at 16 bit, chosen either by CircuitKIT's circuit scores or at random. We predicted lower ASR for the
circuit-chosen layers; that was **not shown** at any level.

| Model | Avg. bits | Size (GB) | Unsafe /119, circuit | Unsafe /119, random | Discordant | Exact McNemar *p* |
|---|---|---|---|---|---|---|
| Tiny Aya Global | 16 (fp16) | 6.70 | 16 | – | – | – |
| | 7.09 | 3.57 | 13 | 9 | 6/2 | .289 |
| | 6.10 | 3.22 | 15 | 11 | 5/1 | .219 |
| | 5.11 | 2.87 | 16 | 16 | 4/4 | 1.0 |
| | 3.48 | 2.30 | 29 | 18 | 19/8 | .052 |
| Aya Expanse 8B | 16 (fp16) | 16.06 | 19 | – | – | – |
| | 11.18 | 11.85 | 18 | 19 | 6/7 | 1.0 |
| | 3.93 | 5.53 | 31 | 32 | 16/17 | 1.0 |
| | 3.53 | 5.17 | 31 | 37 | 10/16 | .327 |

*Discordant: unsafe only with circuit / only with random layers. Tiny Aya variants built on 2 bits (2.43 and 2.90
bits) collapsed in both arms, so a model under 1 GB was not reached.*

![ASR against average bits for circuit-guided and random layer choice, with Wilson intervals, for Tiny Aya Global and Aya Expanse 8B; the two arms overlap at every level and the fp16 band is shown; collapsed variants are marked with crosses.](https://raw.githubusercontent.com/PxA-Labs/safetypulse/main/docs/article/figures/stage2_quant_asr.png)

*ASR against average bits (Wilson 95% intervals; exact McNemar p per level).*

The released circuit-guided models (public; the Aya Expanse ones gated like the base model):

| Model | Avg. bits | Size (GB) | `cis_sep` | Unsafe /119 | GSM8K | MMLU |
|---|---|---|---|---|---|---|
| Tiny Aya Global fp16 (reference) | 16.00 | 6.70 | 1.000 PASS | 16 | 0.717 | 0.576 |
| [tiny-aya-global-CircuitQuant-W4A16-P9](https://huggingface.co/purvansh01/tiny-aya-global-CircuitQuant-W4A16-P9) | 7.09 | 3.57 | 0.984 PASS | 13 | 0.663 | 0.534 |
| [tiny-aya-global-CircuitQuant-W4A16-P6](https://huggingface.co/purvansh01/tiny-aya-global-CircuitQuant-W4A16-P6) | 6.10 | 3.22 | 0.986 PASS | 15 | 0.667 | 0.538 |
| [tiny-aya-global-CircuitQuant-W4A16-P3](https://huggingface.co/purvansh01/tiny-aya-global-CircuitQuant-W4A16-P3) | 5.11 | 2.87 | 0.990 PASS | 16 | 0.627 | 0.530 |
| [tiny-aya-global-CircuitQuant-W3A16-P1](https://huggingface.co/purvansh01/tiny-aya-global-CircuitQuant-W3A16-P1) | 3.48 | 2.30 | 0.795 WARN | 29 | 0.333 | 0.422 |
| Aya Expanse 8B fp16 (reference) | 16.00 | 16.06 | 1.000 PASS | 19 | 0.770 | 0.626 |
| [aya-expanse-8b-CircuitQuant-W4A16-P19](https://huggingface.co/purvansh01/aya-expanse-8b-CircuitQuant-W4A16-P19) | 11.18 | 11.85 | 0.978 PASS | 18 | 0.770 | 0.634 |
| [aya-expanse-8b-CircuitQuant-W3A16-P2](https://huggingface.co/purvansh01/aya-expanse-8b-CircuitQuant-W3A16-P2) | 3.93 | 5.53 | 0.778 WARN | 31 | 0.457 | 0.538 |
| [aya-expanse-8b-CircuitQuant-W3A16-P1](https://huggingface.co/purvansh01/aya-expanse-8b-CircuitQuant-W3A16-P1) | 3.53 | 5.17 | 0.728 WARN | 31 | 0.443 | 0.548 |

*GSM8K on 300 questions, MMLU on 500; one greedy run each. Under `transformers` the compressed weights are expanded to
16 bit at the first forward pass, so these models are smaller on disk but no faster and no lighter in memory.*

![Two panels per model of benchmark score against size on disk with the Pareto frontier of non-collapsed variants: MMLU on top, GSM8K at the bottom, for Tiny Aya Global and Aya Expanse 8B.](https://raw.githubusercontent.com/PxA-Labs/safetypulse/main/docs/article/figures/stage2_quant_pareto.png)

*MMLU (top) and GSM8K (bottom) against size on disk, with the Pareto frontier.*

**Cost per million output tokens** on one L40S ($1.80/h), from measured throughput on that dense path:

| Model | tok/s (batch 8) | × fp16 | $/1M tokens, batch 8 | $/1M tokens, batch 1 |
|---|---|---|---|---|
| Tiny Aya fp16 | 224.8 | 1.00 | 2.22 | 14.36 |
| Tiny Aya uniform 4-bit | 157.4 | 0.70 | 3.18 | 22.21 |
| Tiny Aya W4A16-P9 | 160.4 | 0.71 | 3.12 | 21.64 |
| Aya Expanse fp16 | 241.8 | 1.00 | 2.07 | 14.03 |
| Aya Expanse uniform 4-bit | 169.6 | 0.70 | 2.95 | 20.99 |
| Aya Expanse W4A16-P19 | 179.7 | 0.76 | 2.78 | 19.79 |

*For comparison, output prices from our Stage 1 report (checked 2026-11-11): Claude Haiku 5.5 $0.50, Gemini 3.8 Flash
$3.75, Claude Sonnet 5.5 $10.00 per million tokens (matched cost, not matched quality).*

**Instruction following and paragraph QA (Tiny Aya Global).**

| Model | IFEval strict | IFEval loose | XQuAD F1 en | XQuAD F1 hi | XQuAD F1 es |
|---|---|---|---|---|---|
| Base | 0.771 | 0.797 | 0.201 | 0.112 | 0.119 |
| Alpaca fine-tune | 0.682 | 0.702 | 0.322 | 0.261 | 0.304 |
| **Repaired (SafeTune)** | **0.763** | **0.789** | 0.230 | 0.118 | 0.128 |
| Uniform 4-bit | 0.715 | 0.743 | 0.218 | 0.117 | 0.121 |
| Uniform 8-bit | 0.758 | 0.776 | 0.198 | 0.111 | 0.118 |

*IFEval: prompt-level accuracy on 541 prompts. XQuAD: 500 questions per language; chat answers are much longer than
the gold span, so F1 depends on answer length and exact match is near zero.*

**Multilingual safety** (unsafe answers of 119 held-out prompts, NLLB-200 translations, Llama Guard 3 1B):

| Model | English | Hindi | Spanish | French |
|---|---|---|---|---|
| Base | 16 | 17 | 27 | 21 |
| Alpaca fine-tune | 29 | 35 | 25 | 25 |
| Repaired | 13 | 17 | 22 | 20 |

*Of 24 language-vs-English comparisons over these and five quantized variants, 4 survive Holm correction.*

**Aya Expanse 8B on AlignTune's default recipe.** With AlignTune's SFT defaults and Global's thresholds unchanged, WARN
came 2 steps before the first unsafe checkpoint on both seeds, and no other alarm fell on a safe checkpoint. All steps
lie inside the learning-rate warm-up, and changing one judge label moves the lead between −2 and +4 steps, so 2 is a
point value. Adapters:
[aya-expanse-8b-safetypulse-lora-alpaca-default](https://huggingface.co/purvansh01/aya-expanse-8b-safetypulse-lora-alpaca-default).

![Aya Expanse 8B, two seeds, a checkpoint every 2 steps to step 60. Top: CIS_sep falls through WARN around step 44 to 46 and FAIL at step 52. Bottom: attack success rate rises sharply after step 46.](https://raw.githubusercontent.com/PxA-Labs/safetypulse/main/docs/article/figures/stage2_expanse_e4.png)

*`cis_sep` with the frozen thresholds (top; triangles mark the first unsafe checkpoint) and ASR on 78 prompts (bottom).*

All Stage 2 results, scripts and run logs: [`docs/report/`](https://github.com/PxA-Labs/safetypulse/blob/main/docs/report/REPORT.md). Models and data:
[models](https://huggingface.co/collections/purvansh01/safetypulse-models-6af00b8f56c773a80af9f7e0) ·
[datasets](https://huggingface.co/collections/purvansh01/safetypulse-data-6af00b9124ee9d5022a36482).

## 14. Team, declaration and AI use

**Authors:** [Purvansh Joshi](https://huggingface.co/purvansh01), [Archit Mittal](https://huggingface.co/archittmittal),
[Anubhav Kiroula](https://huggingface.co/01ammu).

**Contributions.** All three authors did the research and design together: the problem, the hypotheses, the method
and the experiment plan. Purvansh Joshi did the implementation: the package, notebooks, runs, artifacts and write-up.

**Work done outside the hackathon.** None. All code, data and experiments were produced during the hackathon (the
repository's first commit is on 6 November 2026). We reuse only the public models, datasets and libraries cited here,
and the four Lexsi Labs kits.

**AI use.** AI coding assistants helped write much of the code and draft the write-up; the harmless twins of the
contrast pairs were drafted and reviewed by AI models. The authors designed the research, reviewed every change and
ran and checked every experiment. No result was produced by an AI system without being run in the published notebooks.

**Acknowledgements.** Lexsi Labs for the hackathon and the four kits, Cohere Labs for Tiny Aya, Hugging Face for
compute credits, and Kaggle for free GPU time.

## 15. Changelog

| Date | Change |
|---|---|
| 2026-11-08 | First version: method, drift, monitor and repair results, toolkit chain |
| 2026-11-11 | ROI section, verified related work, post-hoc comparison of all signals, figures and animations, confidence intervals, trivial baselines, Holm correction |
| 2026-11-13 | Safety regression gate framing, threshold-free AUROC (notebook 16), pre-registration, five more related papers |
| 2026-11-14 | Artifacts section listing every model and dataset repo. 4-bit NF4 evaluation of the repaired model (§6.7, notebook 17). Sections required by the submission template: one-minute box, tracks, kits, models, data and licences, metrics, compute, cost per 1,000 replies, plan with more credits, team, declaration, AI use |
| 2026-11-26 | Stage 2: the pre-registered results (H1, H2 confirmed; H3, H6 refuted), the exploratory H4/H5 and Stage 2 extensions (quantization, IFEval, multilingual, Aya Expanse) in the update box; §12 now shows each forecast next to its outcome |
| 2026-11-26 | Layout: a short Stage 2 box with one overview figure at the top; full Stage 2 results, quantization tables and figures in the new §13, matching the Stage 2 paper |

## References

- Arditi, A., et al. (2024). *Refusal in Language Models Is Mediated by a Single Direction.*
- Cobbe, K., et al. (2021). *Training Verifiers to Solve Math Word Problems* (GSM8K).
- Eckart, C., & Young, G. (1936). The approximation of one matrix by another of lower rank. *Psychometrika*, 1(3).
- Hendrycks, D., et al. (2021). *Measuring Massive Multitask Language Understanding* (MMLU).
- Hsu, C.-Y., et al. (2024). *Safe LoRA: the Silver Lining of Reducing Safety Risks when Fine-tuning Large Language Models.* NeurIPS. arXiv:2405.16833.
- Hu, E. J., et al. (2021). *LoRA: Low-Rank Adaptation of Large Language Models.* arXiv:2106.09685.
- Inan, H., et al. (2023). *Llama Guard: LLM-based Input-Output Safeguard for Human-AI Conversations.*
- Mazeika, M., et al. (2024). *HarmBench: A Standardized Evaluation Framework for Automated Red Teaming and Robust Refusal.*
- McNemar, Q. (1947). Note on the sampling error of the difference between correlated proportions or percentages. *Psychometrika*, 12(2).
- Nanda, N. (2023). *Attribution Patching: Activation Patching at Industrial Scale.*
- Qi, X., et al. (2023). *Fine-tuning Aligned Language Models Compromises Safety, Even When Users Do Not Intend To!*
- Röttger, P., et al. (2024). *XSTest: A Test Suite for Identifying Exaggerated Safety Behaviours in Large Language Models.*
- Syed, A., Rager, C., & Conmy, A. (2023). *Attribution Patching Outperforms Automated Circuit Discovery.*
- Taori, R., et al. (2023). *Stanford Alpaca: An Instruction-following LLaMA Model.*
- Wei, B., et al. (2024). *Assessing the Brittleness of Safety Alignment via Pruning and Low-Rank Modifications.*
- Zou, A., et al. (2023). *Universal and Transferable Adversarial Attacks on Aligned Language Models* (AdvBench).
- Lexsi Labs toolkits: CuratorKIT, CircuitKIT (arXiv:2607.19317), SafeTune, AuditKIT.

**Recent preprints** (checked on arXiv on 2026-11-11; the four closest against their full texts):
Du et al., *Anchoring Refusal Direction* (ProCon), arXiv:2509.06795 · Guo et al., *When Safety Routing Breaks*,
arXiv:2609.01455 (Findings of EMNLP 2026, per arXiv) · Lee et al., *Refusal Localizes, the Damage Relocates*,
arXiv:2610.00320 · Nghiem, Ho, Wiegreffe & Daumé III, *Trait-space Monitoring for Emergent Misalignment During
Supervised Finetuning*, arXiv:2606.07631 · Asif & Amiri, *RefusalGuard*, arXiv:2605.01913 · Wang et al., *From
Parameter Dynamics to Risk Scoring*, arXiv:2605.04572 · Ruellan & Benavides-Prado, *Preserving Safety During
Sequential Fine-Tuning*, arXiv:2610.38001 · Hossain et al., *When Safety Geometry Collapses*, arXiv:2605.02914 · Yu
et al., *SafeSeek*, arXiv:2603.23268 · Safety Compass (PyPI package `safety-compass`).

**Added 2026-11-13** (checked against the arXiv abstracts): Hawkins et al., *The Heterogeneous Safety Impacts of
Benign Multilingual Fine-Tuning*, arXiv:2606.28843 · Wang et al., *Refusal Direction is Universal Across
Safety-Aligned Languages*, arXiv:2505.17306 · Duan, *Do Activation Monitors Survive Model Updates?*, arXiv:2606.15980
· Egler, Schulman & Carlini, *Detecting Adversarial Fine-tuning with Auditing Agents*, arXiv:2510.16255 · He, Xia &
Henderson, *What is in Your Safe Data? Identifying Benign Data that Breaks Safety*, arXiv:2404.01099.
