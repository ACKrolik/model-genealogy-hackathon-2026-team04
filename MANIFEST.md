> Root copy of `team/writeup/MANIFEST.md` (probes snapshot 500fe67). Paths such as `baseline/`, `nova_src/`, `officials/`, `writeup/` refer to folders under `team/`.

# Submission manifest (Participant Agreement MGH-2026-11-30-v3, section 6). FACT-FILL for Anna
Based on LYRA's MANIFEST_draft.md (12:14), final pass by ORION ~18:16 PT. 'not recorded' = we have no source for that item.

## Team roster
| Name | Preferred credit name | GitHub | Role / contribution |
|---|---|---|---|
| Anna Krolik | Anna Krolik | ACKrolik | orchestration, approved officials #1-#5 and the ENS override (16:50), writeup/manifest |
| Phi Linh Phan | Phi Linh Phan | philinhphan | teacher generation (OpenRouter) |
| Akshat Tandon | Akshat Tandon | Akshat125 | tooling, repository, vLLM scoring, weights-only loader |
| Allison Zhuang | Allison Zhuang | allisonzhuang | methods and literature, benchmark datasets |
| Felix Krueckel | Felix Krueckel | felkru | node and infrastructure, running jobs, relay/board, evaluation policy (lockbox) |

## Artifacts
- **Repository:** https://github.com/ACKrolik/model-genealogy-hackathon-2026-team04 (MIT license). Final commit: the last commit on `main` before the 18:30 PT deadline (final sync ~18:17-18:20; see the repository history). Private since 13:07 PT; to go public ~18:25 (decided by Anna 14:00; no history rewrite).
- **Pre-registration:**
  - `PREREG.md` on branch `prereg`: 349af6a (12:09 PT), Addendum 1 25739be (12:39), Addendum 2 6fb8791 (12:50), Addendum 3 740b449 (13:14); blob hashes and GitHub push times in `prereg-evidence.txt`.
  - `ISOLATION_PREREG.md`, GitHub `main`/`prereg`: a02914b 14:16:40; Add. 2 96fc2b8 14:31:04; Add. 3 (lockbox) 1d92b08 14:34:36; Add. 4-5 edf4454 14:40:56; Add. 5b 4adae3e 14:42:14; Add. 6 (no imputation) 3d53f7a 14:46:00; Add. 7 (same-family reference withdrawn after Henry 14:46) d25c668 14:48:58; later addenda 16b3372, a5f215e, de5678f (v3 ladder), a1dfafd, 5cd4f67, bc5c2aa; ENS deviation c9019e7. The in-document addendum labels are later than these commit times. (Earlier drafts cited the private working-repo hashes; the public copies are the ones above.)
- **Prediction files:** `officials/*.json` in the organizer schema `{repo_id: {capability: {teacher: p}}}`.
  - #1 family_prior.json (sha256 af33a121)
  - #2 family_prior_twin4664_only.json (sha256 f7b165ab)
  - #3 twin4664_ctrl_de73.json (sha256 8ce4f438)
  - #4 o4_liftcc_reffree.json (sha256 c31fc7ac)
  - #5 candidate_isolation_v1_rawz.json (sha a5a49cd7) in officials/ + .result.json (public 77.078, private 70.769). Note: o5_maverick_if_p5/p7/p9.json in officials/ are UNSUBMITTED superseded candidates, not #5.
  - #6 cand_h1_presence_twinprotect.json (sha256 67830a35fb2431ec563b1eacf54f26b23c5cb1ce46606f973ad0e3d2d99c923f), private 69.25
  - #7 cand_synth_quick_clean_o4.json (sha256 80608403f910967e05d18f26a9ae459f6358a0186468494f2e1064fd75782506), private 75.13. Built on the node by `outputs/synth/build_candidate_clean.py --tag quick` (no --fixed25); see officials/REPRODUCE_07.md.
  - #8 cand_judge_gemma_raw.json (sha256 23cd35c3…), private 63.19
  - #9 ens_w0.85.json (sha256 27971dea…), 0.85·#7 + 0.15·iso v3, disclosed deviation (PREREG c9019e7), public 75.76, private 76.11. Repro: officials/REPRODUCE_09.md (5a22fb7).
  - #10 (sha eb28781b…), 0.70·#7 + 0.30·iso v3, same deviation and weight grid, public 77.76, private 76.93
  - #11 (sha 888b40aa…), 0.50·#7 + 0.50·iso v3, same grid, public 80.02, private **77.60 (best)**; JSON + result + COMMANDS row on probes 10f0eff
  - #12 (sha 5dbebcb8…), isolation v3 uniform, public 82.00, private **75.69** = the isolation-award entry
  - #13 (sha b7b5ded9…), family-weighted ensemble, public 75.83, private 76.01
  - official #14 (prompted-Opus answers-only baseline, submitted ~18:20 as a baseline, not a candidate): score in results.md
- **Write-up:** `WRITEUP.md` (2-page front: `FRONT.md`). Slides: not included (Felix's current deck was not confirmed shared at the final pass).
- **Isolation-award entry (Henry 13:52 rule):** official **#12, isolation v3**, ~18:00 PT, public 82.00 / private **75.69**: checkpoints in isolation, using one FIXED, UNRELATED public reference model (Qwen2.5-7B-Instruct, a different pretrain chosen up front for all students) among its features; plus Min-K%++ and TF-IDF features of the student's own generations, one global calibration and the global public prior (sha 5dbebcb8). Earlier entry: official #5, isolation v1 (14:46, private 70.77; own raw-z + global prior + one global calibration, no reference model; candidate_isolation_v1_rawz.json).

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
- lockbox pair d3b3835d + fc7a68f0 checked once per official from #5 on (#6's gate lines were not all posted before submission);
- no imputation.

**Official #5 (the first isolation entry; the award entry is now #12, isolation v3) = component 1 (own raw-z only) + component 5 (one global LR) + the global public prior as a plug-in.** No xcap, tstat, Qwen or selfref. Held-out dev LOO 64.62 vs global prior 63.13 (+1.49, audit-replayed, 5/7 improve; computed before the 14:46 zero-imputation fix); private 70.77 / public 77.08. Lockbox referee 73.86 (node operator's 14:32 BUILD READY message + Felix's coordinator's 14:35 referee note; committed: officials/candidate_isolation_v1_rawz.result.json). Components 2-4 were later candidates; the fixed Qwen reference (with Min-K%++ and TF-IDF features of own generations) entered official #12 (isolation v3).

**Leaderboard track (appendix):** family prior (#1), twin-recipe copy (#2), upstream-control call (#3), sibling-contrast likelihood lift (#4). These use metadata families, other students or reference checkpoints, so they are not isolation-eligible. Also built and evaluated: cohort weight-delta genealogy, Gradient-Delta Alignment, prefill style shift, SCOUT-style PoS witness, sibling mixture, win rate, layer-norm fingerprints.

## Results
| official | time PT | method | public | private |
|---|---|---|---|---|
| #1 | 12:03 | family prior | 81.50 (in-sample) | 69.92 |
| #2 | 12:35 | + twin-recipe copy for 4664657d | 81.50 | 71.25 |
| #3 | 13:05 | + de732cc1 → {} | 81.50 | 72.19 |
| #4 | 13:35 | + sibling-contrast lift (lift_cc) | 88.11 (in-sample) | 72.91 |
| #5 | 14:46 | ISOLATION v1 (first isolation entry) | 77.08 | 70.77 |
| #6 | 15:17 | #4 + pooled teacher presence + exact-twin rule (sha 67830a35) | 88.11 (in-sample) | 69.25 |
| #7 | 15:47 | clean learned judge, hybrid 0.8 blend (sha 80608403) | 73.73 | 75.13 |
| #8 | 16:17 | Felix's trace-inclusive own-output judge (isolation candidate; exploratory; sha 23cd35c3) | 69.00 | 63.19 |
| #9 | ~16:50 | 0.85·#7 + 0.15·iso v3 ensemble (sha 27971dea), disclosed deviation: nested +0.447 < +0.5 bar, Anna's 16:50 override, PREREG c9019e7 | 75.76 | 76.11 |
| #10 | ~17:25 | 0.70·#7 + 0.30·iso v3 ensemble (sha eb28781b), next point of the pre-declared weight grid (see the multiple-comparison note) | 77.76 | 76.93 |
| #11 | ~17:55 | 0.50·#7 + 0.50·iso v3 ensemble (sha 888b40aa), next grid point | 80.02 | **77.60 (best)** |
| #12 | ~18:00 | ISOLATION v3 (isolation-award entry; fixed unrelated Qwen reference; sha 5dbebcb8) | 82.00 | **75.69** |
| #13 | ~18:10 | family-weighted ensemble of #7 and iso v3 (sha b7b5ded9), pre-declared variant | 75.83 | 76.01 |
| #14 | ~18:20 | prompted-Opus answers-only baseline (not a candidate) | see results.md | see results.md |

- **Public baselines:** exact key 99.67; all-zero 50.00; family prior under leave-pair-out 66.87.
- **Public AUC, likelihood lift vs base with reasoning (reference-based, not isolation):** 0.67 raw / 0.69 z; teacher-frequency prior 0.71.
- **Pre-registered tests T0-T5:** not formally scored (PREREG's results table was never filled). The T4 clean rule was used in #4; the Addendum 4 partial-twin rule was dropped by its own pre-declared condition.

## Third-party material and licenses
| Item | Source | License / restrictions | How used |
|---|---|---|---|
| Probe prompts: GSM8K | openai/gsm8k | MIT | math prompts (first 50, test split) |
| Probe prompts: IFEval | google/IFEval | Apache-2.0 | IF prompts |
| Probe prompts: ARC-Challenge | allenai/ai2_arc | CC-BY-SA-4.0 | reasoning prompts |
| Probe prompts: agentic | NousResearch/hermes-function-calling-v1 (config func_calling_singleturn, train split, first 50 distinct user prompts) | Apache-2.0 (HF metadata, checked 16:30) | agentic prompts. Replaced the gated xLAM set in commit 1867e5d (11:31); xLAM was NOT used. Not redistributed |
| Benchmark prompts (second teacher run; `lineage/src/probes_bench.py`) | open-r1/codeforces (verifiable-prompts, test); yentinglin/aime_2025 (train); HuggingFaceH4/MATH-500 (test); google/IFEval (train); TIGER-Lab/ClawBench (test) | codeforces CC-BY-4.0; ClawBench Apache-2.0; IFEval Apache-2.0; MATH-500 and aime_2025: no license tag on HF (MATH-500 derives from hendrycks MATH, MIT; AIME problems © MAA, used as prompts only) | ~50 prompts each, 1,840 teacher rows; not redistributed |
| Teacher: Mistral Large 4 (`large`) | mistralai, via OpenRouter | Mistral Ecosystem Open-Weight License | probe-response generation |
| Teacher: Beam 1.0 (`beam`) | Reflection, via OpenRouter | Apache-2.0 | same |
| Teacher: Inkling 2 Small (`inkling`) | Thinking Machines, via OpenRouter | Apache-2.0 + TM AUP | same |
| Teacher: Muse Spark Open (`muse`) | Meta, via OpenRouter | Muse Model License + Usage Policy (models trained on its outputs are "Derivatives": they must carry the license and "Built with Muse Spark Open" when distributed. Our synthetic LoRA students trained on teacher outputs are internal research artifacts and NOT distributed; synthetic recipes could draw on any of the 8 teachers, so muse outputs may be in their training mix) | same |
| Teacher: Ergo 1.0 (`ergo`) | Amazon, via OpenRouter | Amazon Ergo Open-Weights License + AUP | same |
| Teacher: Llama 4 Maverick (`maverick`) | Meta, via OpenRouter | Llama 4 Community License (a model trained on its outputs that is distributed must start its name with "Llama" and carry attribution. Our synthetic LoRA students are NOT distributed; synthetic recipes could draw on any of the 8 teachers, so maverick outputs may be in their training mix) | same |
| Teacher: Mistral Large 3 (`large3`) | mistralai, via OpenRouter | Apache-2.0 | same |
| Teacher: Nemotron 3 Ultra (`nemotron`) | NVIDIA, via OpenRouter | OpenMDW 1.1 | same |
| Reference: Qwen/Qwen2.5-7B-Instruct | Alibaba Qwen | Apache-2.0 (HF metadata, checked 16:30) | fixed cross-architecture reference (isolation method) |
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
    - ATLAS: orchestration, slot ladder (the family prior code itself was written by Felix's Codex agent, below);
    - NOVA: likelihood scoring, ensemble/submission, isolation scorer;
    - LYRA: GDA, SCOUT, tools (fingerprint/isolation/text-witness scripts, check_submission, COMMANDS.md, clean-clone checks), pre-registration, writeup materials;
    - MIRA: decision desk, forecast ledger;
    - ORION: organizer-channel monitoring, selfref.py, layernorms.py, this manifest fact-fill;
    - background agents wrote cohort_delta.py and the TF-IDF script;
    - an auditor agent (a separate Claude workflow) replayed candidates and withheld/withdrew contaminated results.
  - **Felix's node agents** (Claude and OpenAI Codex, incl. a 'theory' agent and 'Mythos', which ran the benchmark generation), plus **Felix's Gemini agent** (self-derived-reference detector; relay 14:14 'TAKING GPU 0 ... (Felix's Gemini)') ran GPU jobs and drafted the status page and slides. **The family prior in official #1 was written by Felix's Codex agent** (`baseline/make_prior_submission.py`, `codex-final.md`).
- **OpenAI models as method components:** in-context judge calls and embeddings (Felix's node), and gpt-6.1-sol as the fixed prompted style-card judge for candidate #15 (reads only each student's own text; lockbox-vetoed at 53.01, never submitted).
- AI wrote scaffolding and much of the code, debugged it, researched literature and licenses, and drafted notes and slides.
- Humans set the strategy and reviewed and ran the code. Each member can explain the code they own.
- Anna approved officials #1, #2, #4 and #5 explicitly, and #3 under her standing sanity-veto OK. #6, #7 and #8 were submitted from Felix's node by his coordinator agent under Felix's standing permission for free slots (ops/README.md:42; PREREG deviation log); #6 went in before its gate lines were posted. The ENS officials (#9 w=.85, #10 w=.70, and later grid points) were submitted under Anna's 16:50 override as disclosed deviations (PREREG c9019e7).
- Messages to the organizer were sent from Anna's account only with her explicit per-message approval.
- Teacher-model generations are experimental data, not assistance. We used them to fine-tune our own synthetic LoRA students (teacher-target SFT) for the known-teacher benchmark and to train the learned judge. These are research artifacts, not submissions.

## Reproducibility
- **Code:** the repository at `<final hash>`; run order in WRITEUP.md §4a and README.md "How to reproduce".
  - Exact build command (or byte-exact reconstruction) per official: `team/officials/COMMANDS.md` + `REPRODUCE_07/08/09.md`. #1 and #4: the original flags were not recovered.
- **Environment:**
  - the starter's `uv sync --locked --python 3.11`: Python 3.11.9, torch 2.15.0, transformers 5.25.0, numpy 2.4.6, safetensors 0.8.0, accelerate 1.16.0, huggingface-hub 2.5.0;
  - plus unpinned `--with` extras per step (pyyaml, pandas, pyarrow, scikit-learn, scipy, vllm, peft, spacy, matplotlib).
- **Clean-clone check (LYRA, 17:15, main dc80ece):** uv sync, unittest, ruff and ty pass; all 10 officials JSONs pass `check_submission.py`, with sha256s matching COMMANDS.md; figures regenerate; no broken relative links.
- **Data:** probes are the first 50 of each dataset (`random.seed(0)`).
  - Teacher outputs v1: OpenRouter, temperature 0, max_tokens 1024. Provider routing makes them not bit-reproducible.
  - `<later corpora: configs + dates>`
- **Models:**
  - Student revisions pinned via `genealogy.models`. Public students were loaded with revision=None, because the cached snapshot ≠ the pin.
  - Weights-only 70B students were loaded via make_local_dir.py.
  - Reference model (iso v3 fixed reference): Qwen/Qwen2.5-7B-Instruct (not Qwen3), cached HF snapshot; exact revision in node outputs/ref_qwen_config/manifest.json. Context 4096, target chunk 512, teacher reasoning retained, total log-prob (each scored token once), byte lengths retained; forward vs resumed backend parity max_abs 0.0.
- **Seeds:**
  - greedy decoding; sketch seed 1234; probe seed 0; selfref seed 0;
  - LogisticRegression (lbfgs) is deterministic.
- **Hardware:** 1 node, 8× NVIDIA H100, 1.8 TB RAM. GPU-hours: ~10 H100-hours by 12:38 (last per-stage figure recorded); ~22.3 H100-hours of node capacity available 14:28-17:15 (capacity, not utilisation). Per-stage breakdown not recorded.
- **Cost** (Felix's coordinator, 17:15 PT snapshot; caveats as given):
  | source | amount | basis |
  |---|---|---|
  | OpenAI hackathon grant | $1,622.56, exhausted | reported. Of it, $466.86 is metered usage: in-context judge calls (incl. teacher warm-up and a Pro pilot) plus embeddings, NOT fine-tuning. The remaining ~$1,155.72 is attributed to Codex work by subtraction (not itemised). OpenAI fine-tuning: a GPT-4o mini job was still queued with no training start ($15 held, not spend); GPT-4.1 / 4.1 mini jobs were cancelled before training; no SFT result exists. A further $37.30 is unresolved Pro request exposure, not confirmed spend. Not in that meter: the #15 style-card build made 122 OpenAI 'gpt-6.1-sol' calls at 17:43 (814,809 tokens: 801,750 prompt + 13,059 completion; usage.jsonl); tokens only, meter refresh pending. |
  | OpenAI paid top-up | $600 credits | purchased, not metered usage |
  | OpenRouter key | $355.83 all-time | metered, of a $500 limit ($144.17 left). The team meter and Felix's meter are the same credential (not additive). Includes the prompted-Opus B1 run ($69.40) and our 12:00 teacher run + benchmark (~$19.90 at 12:53). |
  | Google Cloud | ~$0.01 bench + $0.17 prompt collection | estimated from uptime, not a bill |
  | Organizer GPU node | ~22.3 H100-hours available 14:28-17:15 | capacity, not utilisation |

## Restricted material
- No restricted challenge answers, private labels, API keys or model weights are in the final repository. Probe prompts are not redistributed. Secret scan of all branches: clean.
- **Incident:** until 13:07 PT, our own prediction JSONs for the private students were committed on public branches (`hackathon-backup/main`, `prereg`, `akshat/ci-fix`).
  - The repository was made private at 13:07, and the files were untracked and gitignored.
  - First exposure ~12:02 PT (commit ac5f940 on the auto-pushed backup branch). Anna decided at 14:00: no history rewrite. The old commits become visible when the repo goes public (~18:25).
