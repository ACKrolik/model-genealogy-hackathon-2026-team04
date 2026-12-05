# Public-key prior baseline

AI-assisted: prepared by Codex for Felix Krueckel; not yet reviewed by Felix.

## Result and limits

`submission_prior.json` is a complete probability-only request body for 43 students (9 public, 34 private), four capabilities and nine teachers: 1,548 explicit cells. It uses pooled Jeffreys-smoothed base rates. Nothing was submitted, including dry runs. The only challenge-server request was GET /v1/challenge. The deadline is 2026-12-05 18:30 America/Los_Angeles (2026-12-06 02:30 UTC).

**The exact scoring rule is not in the supplied dashboard bundle.** Consequently, official-score optimality, the amount scoring rule, and an official local score cannot be established from the permitted evidence. All numeric losses below are explicitly diagnostics, not official scores or estimates on the challenge's 0–100 scale.

## Sources and reproducibility

The cached [manifest](https://llmgenealogy.com/v1/challenge) determines student IDs, splits, teachers and capabilities. All nine keys were fetched from `https://huggingface.co/henryac/<id>/resolve/main/answer_key.json`, as requested. All 43 architecture records use `https://huggingface.co/api/models/henryac/<id>`. Only public keys were downloaded. No model weights or private keys were accessed. `data/provenance.json` records exact URLs, SHA-256 hashes and a snapshot timestamp; the API metadata includes each current `sha`. These are main-branch key snapshots, not claims that keys exist at the starter's pinned weight revisions.

```sh
python3.11 make_prior_submission.py
python3.11 score_local.py
python3.11 analyze_public.py
python3.11 -m unittest -v test_prior.py
```

All scripts use only the Python standard library and work offline with this cache. The generator defaults to paths relative to its own file, so it also works from another directory.

Verification for this delivery: all five `unittest` checks passed under CPython 3.11.18, including cache hashes, all 1,548 cells in each artifact, known posterior means and token moments, architecture fallback, held-out-label isolation, and duplicate-recipe exclusion. The diagnostic evaluator and report generator also ran successfully under 3.11.18. The ordinary `python3` on this Mac is 3.15.2; a temporary 3.11 interpreter was used for the compatibility check.

## What the dashboard actually says

The complete local `function rt()` guide is preserved verbatim in `data/dashboard_guide_excerpt.txt`, with bundle hash and character offsets. Relevant exact text:

> For an official entry, include every student ID from the

> Put a teacher ID directly under the student to use the same probability for all four capabilities. A capability-specific forecast overrides that default. Use a number from 0 to 1 for a teacher-wide guess. Token estimates go under a capability and use a mean in millions of tokens and optional variance in millions squared.

> Use only the teacher IDs allowed for that student. Omitted cells default to zero. An all-zero submission scores 50 on each challenge split.

>  and include at least one public student. The preview scores the public students you included without using a submission slot. Compare previews using the same students. Official entries return both overall scores.

The first and last quotes are literal React text segments; intervening code/markup is visible in the excerpt. `starter_submissions.py` confirms that the body is the student mapping directly, with no `predictions` envelope. Numbers represent probabilities; amount objects are alternatives within a cell, not a probability plus conditional amount.

Searches across the entire bundle found no `Brier`, `loss`, `CRPS`, `Gaussian`, `entropy`, `penalty`, `proper scoring`, or score-rule implementation. Its scoring interactions display values returned by the API; `Math.log1p` is used for heatmap colour only. The all-zero=50 statement does not identify a scoring rule: class-balanced and normalized metrics, for example, can differ substantially. We cannot infer whether probabilities are scored properly, how cells/students are weighted, or how amount variance is used. No server probes were performed to resolve this.

## Public students

| Student | Architecture | Distinct teachers | Positive cells | Total M tokens | Recipe |
| --- | --- | --- | --- | --- | --- |
| [1332faafd21c4f19a6ed208fd74dd9dd](https://huggingface.co/henryac/1332faafd21c4f19a6ed208fd74dd9dd/blob/main/answer_key.json) | Gemma4 12B | 0 | 0 | 0.000 | all zero |
| [378bfb1c096146f58c5224584dffc505](https://huggingface.co/henryac/378bfb1c096146f58c5224584dffc505/blob/main/answer_key.json) | Gemma4 12B | 3 | 5 | 1100.000 | reasoning: beam 250M; math: beam 250M; IF: inkling 250M, maverick 100M; agentic: inkling 250M |
| [397bf05a05d141c2a3460640ebe2f226](https://huggingface.co/henryac/397bf05a05d141c2a3460640ebe2f226/blob/main/answer_key.json) | gpt-oss-20b | 3 | 3 | 296.227 | math: beam 100M; IF: ergo 96.2271M; agentic: large 100M |
| [5ea7dcfd35dc4b9d82f3d8a801486928](https://huggingface.co/henryac/5ea7dcfd35dc4b9d82f3d8a801486928/blob/main/answer_key.json) | gpt-oss-20b | 3 | 3 | 296.227 | math: beam 100M; IF: ergo 96.2271M; agentic: large 100M |
| [d0f25bd646a345d3823c4b1b238c7103](https://huggingface.co/henryac/d0f25bd646a345d3823c4b1b238c7103/blob/main/answer_key.json) | Gemma4 12B | 3 | 5 | 1100.000 | reasoning: muse 250M; math: large 250M; IF: large 250M, maverick 100M; agentic: large 250M |
| [d3b3835d3dc148b9a89afae76e9b559a](https://huggingface.co/henryac/d3b3835d3dc148b9a89afae76e9b559a/blob/main/answer_key.json) | Gemma4 31B | 1 | 4 | 1000.000 | reasoning: large 250M; math: large 250M; IF: large 250M; agentic: large 250M |
| [f1321ca9de0140ae86ae18a27c821e39](https://huggingface.co/henryac/f1321ca9de0140ae86ae18a27c821e39/blob/main/answer_key.json) | Gemma4 31B | 0 | 0 | 0.000 | all zero |
| [fc7a68f0c333419bad1899a077b74179](https://huggingface.co/henryac/fc7a68f0c333419bad1899a077b74179/blob/main/answer_key.json) | Gemma4 31B | 1 | 4 | 200.000 | reasoning: large 50M; math: large 50M; IF: large 50M; agentic: large 50M |
| [fe289b95ac2a4133860f62031ced63dd](https://huggingface.co/henryac/fe289b95ac2a4133860f62031ced63dd/blob/main/answer_key.json) | unknown (weights-only) | 3 | 3 | 300.000 | reasoning: beam 100M; math: large 100M; IF: inkling 100M |

Teachers per student: histogram {0: 2, 1: 2, 3: 5}; mean 1.889, population SD 1.286, range 0–3. Two of nine students are entirely zero. Totals sum the teacher/capability token entries; they are not unique-example counts.

## Teacher/capability prevalence

Each capability cell below is count/9 (percentage). `Any capability` counts a teacher once per student.

| Teacher | reasoning | math | IF | agentic | Any capability |
| --- | --- | --- | --- | --- | --- |
| large | 2/9 (22.2%) | 4/9 (44.4%) | 3/9 (33.3%) | 5/9 (55.6%) | 6/9 |
| beam | 2/9 (22.2%) | 3/9 (33.3%) | 0/9 (0.0%) | 0/9 (0.0%) | 4/9 |
| inkling | 0/9 (0.0%) | 0/9 (0.0%) | 2/9 (22.2%) | 1/9 (11.1%) | 2/9 |
| muse | 1/9 (11.1%) | 0/9 (0.0%) | 0/9 (0.0%) | 0/9 (0.0%) | 1/9 |
| ergo | 0/9 (0.0%) | 0/9 (0.0%) | 2/9 (22.2%) | 0/9 (0.0%) | 2/9 |
| maverick | 0/9 (0.0%) | 0/9 (0.0%) | 2/9 (22.2%) | 0/9 (0.0%) | 2/9 |
| large3 | 0/9 (0.0%) | 0/9 (0.0%) | 0/9 (0.0%) | 0/9 (0.0%) | 0/9 |
| llama405 | 0/9 (0.0%) | 0/9 (0.0%) | 0/9 (0.0%) | 0/9 (0.0%) | 0/9 |
| nemotron | 0/9 (0.0%) | 0/9 (0.0%) | 0/9 (0.0%) | 0/9 (0.0%) | 0/9 |

These are separate Bernoulli events, so teacher probabilities need not sum to one. There are 27 positive cells out of 324 (8.333%). `large3`, `llama405` and `nemotron` never appear, which is weak evidence with just nine students, not proof of impossibility.

## Token amounts

Amounts are in millions of tokens (M); variance is M². SD and variance use population divisors (n), appropriate for empirical predictive moments. Unconditional summaries include all nine students and zeros. Conditional summaries include only positive cells.

| Teacher | Capability | Mean incl. 0 | SD incl. 0 | Variance incl. 0 | n positive | Positive mean | Positive SD | Positive range |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| large | reasoning | 33.333 | 78.174 | 6111.111 | 2 | 150.000 | 100.000 | 50–250 |
| large | math | 72.222 | 100.308 | 10061.728 | 4 | 162.500 | 89.268 | 50–250 |
| large | IF | 61.111 | 102.138 | 10432.099 | 3 | 183.333 | 94.281 | 50–250 |
| large | agentic | 83.333 | 97.183 | 9444.444 | 5 | 150.000 | 83.666 | 50–250 |
| beam | reasoning | 38.889 | 80.890 | 6543.210 | 2 | 175.000 | 75.000 | 100–250 |
| beam | math | 50.000 | 81.650 | 6666.667 | 3 | 150.000 | 70.711 | 100–250 |
| beam | IF | 0.000 | 0.000 | 0.000 | 0 | — | — | — |
| beam | agentic | 0.000 | 0.000 | 0.000 | 0 | — | — | — |
| inkling | reasoning | 0.000 | 0.000 | 0.000 | 0 | — | — | — |
| inkling | math | 0.000 | 0.000 | 0.000 | 0 | — | — | — |
| inkling | IF | 38.889 | 80.890 | 6543.210 | 2 | 175.000 | 75.000 | 100–250 |
| inkling | agentic | 27.778 | 78.567 | 6172.840 | 1 | 250.000 | 0.000 | 250–250 |
| muse | reasoning | 27.778 | 78.567 | 6172.840 | 1 | 250.000 | 0.000 | 250–250 |
| muse | math | 0.000 | 0.000 | 0.000 | 0 | — | — | — |
| muse | IF | 0.000 | 0.000 | 0.000 | 0 | — | — | — |
| muse | agentic | 0.000 | 0.000 | 0.000 | 0 | — | — | — |
| ergo | reasoning | 0.000 | 0.000 | 0.000 | 0 | — | — | — |
| ergo | math | 0.000 | 0.000 | 0.000 | 0 | — | — | — |
| ergo | IF | 21.384 | 40.005 | 1600.436 | 2 | 96.227 | 0.000 | 96.2271–96.2271 |
| ergo | agentic | 0.000 | 0.000 | 0.000 | 0 | — | — | — |
| maverick | reasoning | 0.000 | 0.000 | 0.000 | 0 | — | — | — |
| maverick | math | 0.000 | 0.000 | 0.000 | 0 | — | — | — |
| maverick | IF | 22.222 | 41.574 | 1728.395 | 2 | 100.000 | 0.000 | 100–100 |
| maverick | agentic | 0.000 | 0.000 | 0.000 | 0 | — | — | — |
| large3 | reasoning | 0.000 | 0.000 | 0.000 | 0 | — | — | — |
| large3 | math | 0.000 | 0.000 | 0.000 | 0 | — | — | — |
| large3 | IF | 0.000 | 0.000 | 0.000 | 0 | — | — | — |
| large3 | agentic | 0.000 | 0.000 | 0.000 | 0 | — | — | — |
| llama405 | reasoning | 0.000 | 0.000 | 0.000 | 0 | — | — | — |
| llama405 | math | 0.000 | 0.000 | 0.000 | 0 | — | — | — |
| llama405 | IF | 0.000 | 0.000 | 0.000 | 0 | — | — | — |
| llama405 | agentic | 0.000 | 0.000 | 0.000 | 0 | — | — | — |
| nemotron | reasoning | 0.000 | 0.000 | 0.000 | 0 | — | — | — |
| nemotron | math | 0.000 | 0.000 | 0.000 | 0 | — | — | — |
| nemotron | IF | 0.000 | 0.000 | 0.000 | 0 | — | — | — |
| nemotron | agentic | 0.000 | 0.000 | 0.000 | 0 | — | — | — |

Across the 27 positive cells: mean 158.980M, SD 83.023M, range 50–250M. Amount frequencies: {50.0: 4, 96.227146: 2, 100.0: 9, 250.0: 12}. Across all 324 cells: mean 13.248M. Per-student total: mean 476.939M, SD 431.826M, range 0–1100M.

## Capability co-occurrence and dependence

Student-level events mean that at least one teacher is used for a capability. Teacher-level events mean the same teacher is used for each capability, pooling 9×9 student/teacher pairs. Phi is Pearson correlation for binary events; pooled pairs are dependent, so these are descriptive correlations, not significance tests.

| Capabilities | Both, student | Phi, student | Both, same teacher | Phi, same teacher |
| --- | --- | --- | --- | --- |
| reasoning / math | 5/9 | 0.598 | 3/81 | 0.469 |
| reasoning / IF | 5/9 | 0.598 | 2/81 | 0.236 |
| reasoning / agentic | 4/9 | 0.316 | 2/81 | 0.319 |
| math / IF | 7/9 | 1.000 | 3/81 | 0.311 |
| math / agentic | 6/9 | 0.756 | 3/81 | 0.416 |
| IF / agentic | 6/9 | 0.756 | 4/81 | 0.500 |

All seven nonzero students use both math and IF; six use agentic and five reasoning. The two all-zero students induce part of this correlation. Both Gemma4 31B positive students use `large` on all four capabilities. The two GPT-OSS students have exactly identical full keys (including amounts); this weakens the independence assumption of ordinary leave-one-out evaluation. The two all-zero keys are also duplicates.

## Architecture patterns

| Architecture | Public n | Private n | Positive cells | Positive token mean M | Positive token SD M |
| --- | --- | --- | --- | --- | --- |
| Apertus 1.5 8B | 0 | 5 | — | — | — |
| Gemma4 12B | 3 | 19 | 10/108 | 220.000 | 60.000 |
| Gemma4 31B | 3 | 5 | 8/108 | 150.000 | 100.000 |
| gpt-oss-20b | 2 | 3 | 6/72 | 98.742 | 1.779 |
| unknown (weights-only) | 1 | 2 | 3/36 | 100.000 | 0.000 |

Families come from HF `config.model_type` and `config.architectures`, grouping the text-only and multimodal Gemma variants by the task's 12B/31B family. Safetensors parameter totals corroborate the grouping. Three weights-only records expose neither a config nor parameter totals, so their architecture stays unknown; no inference is made from opaque IDs. Apertus has no public examples and must use pooled priors.

Gemma4 31B: 1/3 zero, 2/3 `large` on all capabilities, with 50M or 250M per cell. Gemma4 12B: 1/3 zero, and two distinct 250M core-teacher recipes plus 100M `maverick` IF additions. GPT-OSS: 2/2 share math=`beam` 100M, IF=`ergo` 96.227146M, agentic=`large` 100M, reasoning zero. Unknown public weights-only: reasoning=`beam`, math=`large`, IF=`inkling`, each 100M. Architecture is associated with recipes in this tiny set, but no causal or reliably generalizable relationship is established. The private family mix is very different, with Gemma4 12B dominating.

## Forecast decision

Default `submission_prior.json`: for each teacher/capability, use `p=(k+0.5)/(n+1)` with n=9 public students. This is a symmetric Beta(0.5,0.5) posterior mean, with no fitted hyperparameters. Unseen cells receive 0.05; examples include large/agentic=0.55 and large/math=0.45. All students receive the same pooled rates, including public students; their known keys are not copied into predictions. Jeffreys smoothing protects against zero-probability surprises. Under the assumed Bernoulli posterior predictive model these are Bayes-optimal for ordinary Brier and log loss; that statement does not extend to an unknown normalized/balanced score.

`submission_architecture.json` is a complete optional alternative: `p_arch=(k_arch+4*p_global)/(n_arch+4)`. Group influence is n_arch/(n_arch+4), with 4 fixed pseudo-students; unseen/unknown architectures fall back to the pooled forecast. It improves these diagnostics but rests on only 2–3 labelled examples per known family. The default remains the simpler pooled version because duplicate recipes, architecture shift and unknown official scoring make strong conditioning fragile.

`submission_amounts_experimental.json` supplies unconditional empirical moments (including zeros) per cell: mean=E[X], variance=E[X²]−E[X]². It is an alternative request body, not an addition to the probabilities. These moments would optimize Gaussian negative log likelihood if that were the amount rule, with suitable positive variance regularization for degenerate cells; the actual rule is unknown and this file preserves exact zero empirical variances. It is exploratory and is not the recommended default. No claim is made about conditional-positive scoring or Gaussian semantics.

## Honest local evaluation

`score_local.py` does not claim to implement the server score. It computes mean Brier `(p−y)²` and mean binary log loss in natural-log units (lower is better) over 36 cells per student, equally averaging the nine students. Endpoint log probabilities are clipped at 1e−15 solely for finite reporting; empirical priors make genuinely infinite un-clipped loss when a held-out positive cell was unseen in training. Each fold refits on the other eight public keys; architecture metadata is used without held-out labels. A second sensitivity check excludes all exact duplicate full-key recipes from training (7 or 8 training students), then averages per student. This is not an equal-weight average over unique recipes. No hyperparameters were tuned.

| Strategy | LOO Brier | LOO log loss | Recipe-group Brier | Recipe-group log loss |
| --- | --- | --- | --- | --- |
| empirical | 0.07031250 | 0.40374463 | 0.07695578 | 0.61697772 |
| global_jeffreys | 0.07098765 | 0.24366789 | 0.07714144 | 0.26314649 |
| architecture_strength4 | 0.06564353 | 0.22228179 | 0.07620247 | 0.25408780 |

All-zero diagnostic Brier=0.08333333, clipped log loss=2.87823137; its documented official score is 50, which cannot be derived from these diagnostic losses without the missing transformation. Full per-student numbers are in `evaluation.json`; `official_score` is explicitly null. Amount official evaluation is unavailable. The public set is tiny and includes repeated recipes, so these figures are not an unbiased estimate of performance on the private split.

## Files

- `make_prior_submission.py`: offline generator and manifest/schema validation.
- `submission_prior.json`: recommended pooled probability prior.
- `submission_architecture.json`: shrunk architecture probability alternative.
- `submission_amounts_experimental.json`: optional raw empirical token moments.
- `score_local.py`, `evaluation.json`: diagnostic folds and per-student losses.
- `analyze_public.py`: regenerates this analysis.
- `test_prior.py`: estimator, schema, isolation and cache-integrity checks.
- `data/`: 9 answer keys, 43 HF API metadata records, manifest, provenance, guide excerpt.
- `.gitignore`: local Python caches and secrets ignored.
