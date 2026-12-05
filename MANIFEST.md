> Root copy of `team/writeup/MANIFEST.md` (probes snapshot 3a6e899). Paths such as `baseline/`, `nova_src/`, `officials/`, `writeup/` refer to folders under `team/`.

# Submission manifest (Participant Agreement MGH-2026-11-30-v3, section 6). FACT-FILL for Anna
Based on LYRA's MANIFEST_draft.md (12:14), updated 15:20 PT by ORION. `<TODO>` = unknown or unconfirmed.

## Team roster
| Name | Preferred credit name | GitHub | Role / contribution |
|---|---|---|---|
| Anna Krolik | `<confirm>` | ACKrolik | orchestration, approval of every official submission, writeup/manifest |
| Felix Krückel | `<confirm>` | felkru | node and infrastructure, running jobs, relay/board, evaluation policy (lockbox) |
| Akshat Tandon | `<confirm>` | Akshat125 | tooling, repository, vLLM scoring, weights-only loader |
| Phi Linh Phan | `<confirm>` | philinhphan | teacher generation (OpenRouter) |
| Allison Zhuang | `<confirm>` | allisonzhuang | methods and literature, benchmark datasets |

## Artifacts
- **Repository:** https://github.com/ACKrolik/model-genealogy-hackathon-2026-team04 (MIT license). Final commit: `<TODO hash>`. Private since 13:07 PT; to go public ~18:25 (decided by Anna 14:00; no history rewrite).
- **Pre-registration:**
  - `PREREG.md` on branch `prereg`: 349af6a (12:09 PT), Addendum 1 25739be (12:39), Addendum 2 6fb8791 (12:50), Addendum 3 740b449 (13:14); blob hashes and GitHub push times in `prereg-evidence.txt`.
  - `nova_src/ISOLATION_PREREG.md` (branch probes): 604cbe0 14:16:44; Add. 2-5 7ef6b81 14:40:59; Add. 5b b50067d 14:42:17; Add. 6 a36b1ac 14:46:03; Add. 7 1e82dae 14:49:03. The in-document addendum labels are later than these commit times.
- **Prediction files:** `outputs/official/*.json` in the organizer schema `{repo_id: {capability: {teacher: p}}}`.
  - #1 family_prior.json (sha256 af33a121)
  - #2 family_prior_twin4664_only.json (sha256 f7b165ab)
  - #3 twin4664_ctrl_de73.json (sha256 8ce4f438)
  - #4 o4_liftcc_reffree.json (sha256 c31fc7ac)
  - #5 candidate_isolation_v1_rawz.json (sha a5a49cd7, per ATLAS 14:55; not yet in felix-repo/officials, `<TODO add file + result.json>`). Note: o5_maverick_if_p5/p7/p9.json in officials/ are UNSUBMITTED superseded candidates, not #5.
  - final: `<TODO>`
- **Write-up:** `WRITEUP.md`. Slides: Felix's deck "Team 04 method: why the family prior wins" (claude.ai artifact, `<TODO: public link or export>`).
- **Isolation-award entry (Henry 13:52 rule):** official #5, 14:46 PT, public 77.08 / private 70.77, method "ISOLATION v1": own raw-z + global prior + one global calibration (`make_submission.py --isolation`; file candidate_isolation_v1_rawz.json). `<TODO: update if a later isolation official is cited instead>`

## Method summary
**Headline, per-student in-isolation method** (eligible for the $500 "checkpoints in isolation" award). Every feature is computed from one student checkpoint alone:
1. **Own likelihood:** the student's mean token log-prob of each teacher's response to 200 probes (50 per capability). Text is scored in the student's NATIVE reasoning format: Gemma 4 thought channel, gpt-oss harmony analysis → final, Apertus inner prefix/suffix. Features: z across teachers within the student, and a cross-capability contrast.
2. **Per-teacher normalisation:** each teacher's deviation in units of its own standard error within the student.
3. **One fixed cross-architecture reference** (Qwen/Qwen2.5-7B-Instruct), the same for every student. It is chosen a priori by a roster-only rule and has a different architecture from every student family. Feature: the bits-per-byte gap on the same teacher text.
4. **Gradient self-reference:** gradient statistics of the student's own loss on each teacher's text (norm of the mean-loss gradient, coherence ratio R), plus an optional LoRA trained on the student itself (A→A').
5. **One supervised global calibration:** per capability, a logistic regression shared by all students and teachers, fit on the labelled public students. Reported with a flat prior (headline) and with a per-teacher×capability public prior as an optional plug-in.

Selection is pre-registered (ISOLATION_PREREG.md):
- lowest teacher-level leave-pair-out Brier, simplest within 0.005;
- fixed ladder rungs;
- lockbox pair d3b3835d + fc7a68f0 checked once per official;
- no imputation.

**Official #5 (the cited award entry) = component 1 (own raw-z only) + component 5 (one global LR) + the global public prior as a plug-in.** No xcap, tstat, Qwen or selfref. Held-out dev LOO 64.62 vs global prior 63.13 (+1.49, audit-replayed, 5/7 improve; computed before the 14:46 zero-imputation fix); private 70.77 / public 77.08. Lockbox referee 73.86 (node operator's 14:32 BUILD READY message + Felix's coordinator's 14:35 referee note; `<TODO: commit #5 JSON + result.json to officials/>`). Components 2-4 are later candidates: `<TODO which entered a later official>`.

**Leaderboard track (appendix):** family prior (#1), twin-recipe copy (#2), upstream-control call (#3), sibling-contrast likelihood lift (#4). These use metadata families, other students or reference checkpoints, so they are not isolation-eligible. Also built and evaluated: cohort weight-delta genealogy, Gradient-Delta Alignment, prefill style shift, SCOUT-style PoS witness, sibling mixture, win rate, layer-norm fingerprints.

## Results
| official | time PT | method | public | private |
|---|---|---|---|---|
| #1 | 12:03 | family prior | 81.50 (in-sample) | 69.92 |
| #2 | 12:35 | + twin-recipe copy for 4664657d | 81.50 | 71.25 |
| #3 | 13:05 | + de732cc1 → {} | 81.50 | 72.19 |
| #4 | 13:35 | + sibling-contrast lift (lift_cc) | 88.11 (in-sample) | **72.91 (best)** |
| #5 | 14:46 | ISOLATION v1 (award entry) | 77.08 | 70.77 |
| #6 | 15:17 | #4 + pooled teacher presence + exact-twin rule (sha 67830a35) | 88.11 (in-sample) | 69.25 |
| later | `<TODO>` | | | |

- **Public baselines:** exact key 99.47; all-zero 54.38; family prior under leave-pair-out 66.87.
- **Public AUC, likelihood with reasoning:** 0.67 raw / 0.69 z; teacher-frequency prior 0.71.
- **Pre-registered tests T0-T5:** `<TODO pass/fail per PREREG.md>`.

## Third-party material and licenses
| Item | Source | License / restrictions | How used |
|---|---|---|---|
| Probe prompts: GSM8K | openai/gsm8k | MIT | math prompts (first 50, test split) |
| Probe prompts: IFEval | google/IFEval | Apache-2.0 | IF prompts |
| Probe prompts: ARC-Challenge | allenai/ai2_arc | CC-BY-SA-4.0 | reasoning prompts |
| Probe prompts: agentic | NousResearch/hermes-function-calling-v1 (config func_calling_singleturn, train split, first 50 distinct user prompts) | `<license>` | agentic prompts. Replaced the gated xLAM set in commit 1867e5d (11:31); xLAM was NOT used. Not redistributed |
| Benchmark prompts (second teacher run) | Codeforces, AIME25, MATH, IFEval, ClawBench `<HF ids + licenses>` | `<licenses>` | 1,840 teacher rows |
| Teacher: Mistral Large 4 (`large`) | mistralai, via OpenRouter | Mistral Ecosystem Open-Weight License | probe-response generation |
| Teacher: Beam 1.0 (`beam`) | Reflection, via OpenRouter | Apache-2.0 | same |
| Teacher: Inkling 2 Small (`inkling`) | Thinking Machines, via OpenRouter | Apache-2.0 + TM AUP | same |
| Teacher: Muse Spark Open (`muse`) | Meta, via OpenRouter | Muse Model License + Usage Policy (obligations bind models trained on outputs; none trained here) | same |
| Teacher: Ergo 1.0 (`ergo`) | Amazon, via OpenRouter | Amazon Ergo Open-Weights License + AUP | same |
| Teacher: Llama 4 Maverick (`maverick`) | Meta, via OpenRouter | Llama 4 Community License (naming/attribution bind models trained on outputs; none trained here) | same |
| Teacher: Mistral Large 3 (`large3`) | mistralai, via OpenRouter | Apache-2.0 | same |
| Teacher: Nemotron 3 Ultra (`nemotron`) | NVIDIA, via OpenRouter | OpenMDW 1.1 | same |
| Reference: Qwen/Qwen2.5-7B-Instruct | Alibaba Qwen | Apache-2.0 `<confirm>` | fixed cross-architecture reference (isolation method) |
| Base: Gemma 4 12B / 31B (controls 1332faaf, f1321ca9) | Google | Apache-2.0 | reference checkpoints (leaderboard track only) |
| Base: gpt-oss-20b | OpenAI | Apache-2.0 | reference checkpoint (leaderboard track only) |
| Base: Apertus v1.5 8B | Swiss AI | Apache-2.0 + Apertus AUP (gated) | reference checkpoint (leaderboard track only) |
| Student models | organizers (henryac/* collection) | Participant Agreement | scored; not redistributed |
| Starter code (`genealogy`) | organizers | no license file; organizer-provided | client, model registry |
| Libraries | vLLM, transformers, peft, accelerate, datasets, huggingface_hub, safetensors, pyarrow, requests (Apache-2.0); torch, scikit-learn, pandas, numpy, scipy (BSD-3-Clause); matplotlib (PSF-based); spaCy + en_core_web_sm (MIT); nnterp, pyyaml (MIT); uv (MIT OR Apache-2.0); tqdm (MPL-2.0 AND MIT) | as listed | |
| Services | OpenRouter (ToS + provider terms), Hugging Face Hub | | |

Llama 3.1 405B was removed from the roster by the organizers at 11:14 PT. Its outputs were generated and scored, then dropped before analysis. No official contains llama405 keys, and check_submission.py rejects them.

## AI assistance
- **Substantial AI assistance under human direction.**
  - **Claude Code sessions (Claude Opus 5.5) on Anna's laptop:**
    - ATLAS: orchestration, the family prior;
    - NOVA: likelihood scoring, ensemble/submission, isolation scorer;
    - LYRA: GDA, SCOUT, tools, pre-registration, writeup materials;
    - MIRA: decision desk, forecast ledger;
    - ORION: organizer-channel monitoring, selfref.py, layernorms.py, this manifest fact-fill;
    - background agents wrote cohort_delta.py and the TF-IDF script.
  - **Felix's node agents** (Claude and OpenAI Codex, incl. a 'theory' agent and 'Mythos', which ran the benchmark generation), plus **Felix's Gemini agent** (self-derived-reference detector; relay 14:14 'TAKING GPU 0 ... (Felix's Gemini)') ran GPU jobs and drafted the status page and slides. **The family prior in official #1 was written by Felix's Codex agent** (`baseline/make_prior_submission.py`, `codex-final.md`).
- AI wrote scaffolding and much of the code, debugged it, researched literature and licenses, and drafted notes and slides.
- Humans set the strategy, reviewed and ran the code, and approved every official submission (Anna). Each member can explain the code they own.
- Agents could not submit. Messages to the organizer were sent from Anna's account only with her explicit per-message approval.
- Teacher-model generations are experimental data, not assistance; no model was trained on them.

## Reproducibility
- **Code:** the repository at `<final hash>`; run order in WRITEUP.md §4a. Environment: the starter's `uv sync --locked`, plus `--with` extras per step. Versions: `<uv pip freeze>`.
- **Data:** probes are the first 50 of each dataset (`random.seed(0)`).
  - Teacher outputs v1: OpenRouter, temperature 0, max_tokens 1024. Provider routing makes them not bit-reproducible.
  - `<later corpora: configs + dates>`
- **Models:**
  - Student revisions pinned via `genealogy.models`. Public students were loaded with revision=None, because the cached snapshot ≠ the pin.
  - Weights-only 70B students were loaded via make_local_dir.py.
  - Reference model revision: `<pin>`.
- **Seeds:**
  - greedy decoding; sketch seed 1234; probe seed 0; selfref seed 0;
  - LogisticRegression (lbfgs) is deterministic.
- **Hardware:** 1 node, 8× NVIDIA H100, 1.8 TB RAM. Runtime/GPU-hours: `<per stage>` (~10 H100-h by 12:38, the last recorded figure).
- **Cost:** OpenRouter $19.90 at 12:53 (teacher outputs v1 $1.54, benchmark run $7.49, rest unitemized) + the big corpus (started 14:29, +$200 watchdog) + later runs. Final total `<TODO>`.

## Restricted material
- No restricted challenge answers, private labels, API keys or model weights are in the final repository. Probe prompts are not redistributed. Secret scan of all branches: clean.
- **Incident:** until 13:07 PT, our own prediction JSONs for the private students were committed on public branches (`hackathon-backup/main`, `prereg`, `akshat/ci-fix`).
  - The repository was made private at 13:07, and the files were untracked and gitignored.
  - First exposure ~12:02 PT (commit ac5f940 on the auto-pushed backup branch). Anna decided at 14:00: no history rewrite. The old commits become visible when the repo goes public (~18:25).
