> Root copy of `team/writeup/FACTS.md` (probes snapshot 500fe67). Paths such as `baseline/`, `nova_src/`, `officials/`, `writeup/` refer to folders under `team/`.

# FACTS: full sourced fact-fill behind WRITEUP.md (Team 04). Source material for Anna; not the submitted writeup
Raw facts in the agreed structure. Anna writes the final prose.

## !! FACT-CHECK CORRECTIONS (2-agent audit vs sources, 15:25). These OVERRIDE the body below where they conflict
1. **Scoring model:** the exp(−L/100) per-student model was SUPERSEDED at 13:35. The split score is POOLED over the submitted set: all-zero = exactly 50, and per-student scores depend on which students are submitted together. Pooled fit: score = 100·(1 − [0.297·Tpos + 0.224·Tneg + 0.204·Cpos + 1.311·Cneg]), RMSE 2.5 on 27 probes. A missed true teacher costs ~4.3× a false one. (work/nova/metric-model.md)
2. **#1→#2:** ONLY 4664657d changed; the other 42 students are byte-identical. So all of the +1.328 came from the recipe copy. The "≤ +0.24" was an approximate laptop analysis; the exact redo (13:50) gives +0.31 to +1.01 depending on the aggregation model. (officials_diff.md in 8923b21; r1-decision-table.md)
3. **Logistic regression:** shipped make_submission.py uses LogisticRegression(C=1.0, max_iter=5000), no class_weight. (C=0.5 / balanced was the 10:14 tarball's fit.py.)
4. **Agentic probes:** NousResearch/hermes-function-calling-v1 (func_calling_singleturn, train, first 50 distinct user prompts), commit 1867e5d 11:31. xLAM NOT used; no APIGen citation needed.
5. **History rewrite:** decided at 14:00 by Anna: NO rewrite; repo public ~18:25. Exposure began ~12:02 (ac5f940 on the auto-pushed backup).
6. **Bug times:**
   - LPO render bug: fixed 13:41:43, commit 02844ae. Uncovered publics had been submitted as {}, so the prior scored 57.09 vs 67.07 dense. This is the deck's "13:42 eval bug".
   - Zero-imputation of isolation features: fixed a36b1ac at 14:46:03 ("14:55" is only the in-doc label).
7. **ISOLATION_PREREG commits** (private working repo; the PUBLIC GitHub equivalents are a02914b 14:16:40, 96fc2b8, 1d92b08 14:34:36 lockbox, edf4454, 4adae3e, 3d53f7a 14:46:00, d25c668 14:48:58 — cite those):
   - 604cbe0 14:16:44
   - 7ef6b81 14:40:59 (Add. 2-5 incl. Add. 3 lockbox)
   - b50067d 14:42:17 (5b)
   - a36b1ac 14:46:03 (6)
   - 1e82dae 14:49:03 (7)
   - A raw-z held-out result (64.62) was already known at 14:16. So say "before any ladder/selection results", not "before any isolation result".
8. **Two different "Addendum 3"s:** PREREG Add. 3 = sibling mixture, 740b449, pushed 13:14:44 (not yet in prereg-evidence.txt). ISOLATION_PREREG Add. 3 = lockbox, 14:40:59.
9. **R1 decision table** 3395913 (private working repo; public copy entered main at ac10ffe 15:39 PT) committed 13:27:02. The official files (3565a70) came at 13:28 and the cell diff (8923b21) at 13:31, so the table is genuinely earlier.
10. **Qwen reference** = Qwen/Qwen2.5-7B-Instruct (ref_iso.py default; model_type qwen2). Run scale: 1,541 v1 + 1,600 bench2 texts; 54,085/54,240 student items matched (ATLAS 14:43).
11. **Gates and tests:**
    - Lift GO/NO-GO: PARTIAL (0.69). By rule it enters only if it beats the prior on LPO; recorded LPO lift_cc 64.46 vs prior 66.87, a loss. It entered #4 anyway (Anna's explicit OK 12:54) and won +0.71. That LPO was biased by the render bug.
    - GDA gate: not met (no real gradients by 14:00), so not pursued.
    - T0-T5: no outcomes recorded; say "not formally run".
12. **Unsupported, removed or flagged:**
    - "Gemini agent": RESTORED per ATLAS 15:08. Relay 14:14: "TAKING GPU 0 for self-derived-reference detector (Felix's Gemini)". Felix's agents = Claude + Codex ('theory', 'Mythos') + Gemini.
    - Henry quote "choosing that model based on the student's config": only paraphrased (14:47); verbatim is the 14:46 "im going to say no, but different-sized public models from the same student config aren't banned altogether".
    - 14:20 priors quote: paraphrase only.
    - "for judging" is NOT in Henry's 13:52 quote, and it says "include it in your writeup and add a reference to the submission…".
    - "Category" fact has no 11:04 timestamp.
    - E8 numbers: only "picks large 9/10 vs raw loss 1/10" (ATLAS 14:43).
    - selfref has no real result yet, and its GPU is unclear (GPU3 vs GPU4).
    - MIRA "smoking gun" has no file source.
    - "$10.87 long pass" is the arithmetic remainder.
    - The big corpus has a +$200 watchdog, not a $150 cap.
    - ~10 H100-h is from 12:38.
    - "Phi Linh teacher-config search" is unsupported; Phi Linh did teacher generation (815eae3 full regeneration with thinking, max_tokens 8192).
    - #5 sha a5a49cd7 / lockbox 73.86: source = the node operator's 14:32 BUILD READY + Felix coordinator's 14:35 referee note (per ATLAS 15:08); the JSON is not yet committed to officials/.
13. **Apertus:** de732cc1 is one of the 34 scored privates (5 private, 0 public).
14. **Prefill:** a paper exists, "Stealing Reasoning Traces" App. B. llama405 outputs were generated and scored, then dropped; no official contains them.
15. **Big corpus:** started ~14:29: ~1000 prompts/cap × 8 teachers, max_tokens ≥ 4096, truncated rows kept, plus temp-0.7 samples, +$200 watchdog.
16h. **Three more bugs** (LYRA 15:45):
   - 15:04: gen_think.py parser. With no thought marker, all output was filed as reasoning (Gemma-12B smoke test showed 100% trace / 100% empty answers). Fixed: no marker → answer.
   - 15:16: Gemma-12B students never use the native thought channel (0/160 spans, even with enable_thinking). Inline rescoring was NULL: dev nested LOO 61.81 → 62.04, presence AUC 0.800 both. Not adopted. Evidence: hyp_h2/fullv1_auto_summary.json; work/LYRA/format-check.md.
   - 15:42: Harmony parser. gpt-oss 5ea7dcfd ended 173 answers with commentary tool calls, which were read as empty. Fixed: analysis → reasoning, tool action → answer (gen_think.py + team/fingerprint/fingerprint.py).
16j. **OFFICIAL #7** 15:47 = clean synth learned judge, hybrid 0.8 blend, sha 80608403. Public 73.73, PRIVATE 75.13 = NEW BEST (+2.22 vs #4; MIRA's last forecast +1.8). Regular track (within-fold sibling profile). The isolation entry is still #5. (ATLAS 15:49)
16k. **Auditor publication audit** (15:50):
   - Remove the MIRA 14:30 root-cause variance/AUC/reliability block (hidden-student/lockbox diagnostic).
   - #5 public aggregate is 'mixed'.
   - h3 clean +1.89 (6/7) but Brier worse.
   - #6: the synthetic negative is 'consistent with' the miss, not predictive (not pre-registered).
   - Pure j2 judge 37d3738c: 48.98 vs 64.62 real dev (1/7).
   - Felix's transfer figure: 135M answers-only judge AUC 0.603 on 1.7B synthetic (unseen recipes), 0.474 on the 7 real dev, unaudited; 'within-family transfer, not a general scaling law'.
16l. **Isolation v2** (NOVA, ISOLATION_PREREG Add. 8): held-out dev global prior 63.13 / v1 64.62 / +Qwen 66.00 / flat 56.45 / flat+Qwen 60.20. +1.38 < the +2 bar, so no official. **v3:** pre-registered ladder de5678f 15:40, bar nested dev ≥ 66.62. RESULT (Add. 10 / ops r8, AUDIT PENDING): per-rung 64.62/66.01/67.78/68.27/65.53/65.53 (fingerprint skipped); nested 68.24 vs 64.62 (+3.62), 6/7 up; picks raw-z+global prior+Qwen+Min-K%+++TF-IDF. Official waits on Min-K%++ coverage (14/33 privates). The Qwen reference actually used = Qwen2.5-7B-Instruct (ref_iso.py default; NOVA confirms via FACTS 10).
16m. **OFFICIAL #8** 16:17 = Felix's TRACE-INCLUSIVE own-output judge (reads the student's own text incl. recorded reasoning traces; NOT 'answers-only' per the auditor). Exploratory pick among several j2 arms on the same 7 dev. Dev +4.11 vs #5's comparator, 6/7 improve; lockbox look negative 59.96 vs 73.86 (n=2, both 31B). RESULT (ATLAS 16:18): sha 23cd35c3, public 69.00, PRIVATE 63.19 (below #5 and #7). Dev 68.73 vs lockbox look 59.96; the lockbox was the better predictor. MIRA forecast 69.5, a miss below the 80% interval. A Gemma-12B-only synthetic judge doesn't carry to other families.
16n. **Synth replication** (full v1 panel, ATLAS 16:34): sibling contrast 59.2%/.847; raw base lift 31.0%/.701; zlib 28.2%/.602. Clean judge nested dev: family prior 63.48 → 68.99 (+5.51); fold-refit #4 63.48 → 70.29 (+6.81), +0.75 over the archived quick #7, so not a new candidate. Caveat: it doesn't separate teacher-text mismatch from rank/dose/recipe. Row-distribution witness (lead): grouped dev 69.88 vs 63.09; fresh prompts 71.78 vs 68.57; not submitted.
16o. **Provenance (PRE-BENCH, artifact@sha256; no API log IDs exist; ATLAS 16:50):**
   - #5 dev 64.6219 vs 63.1317: lineage/outputs/anna_runs/r3/exact_score_breakdowns.json @ deef5f18…beffa
   - iso v3 rungs + nested 68.239226: lineage/outputs/anna_runs/r8/summary.json @ 47b503b1…c17d19
   - ENS strict nested +0.4465: lineage/outputs/ensemble/nested_summary.json @ 9e8d9960…9647ca
   - iso v2 corrected global/flat ladder: lineage/outputs/anna_runs/r6_nested2/isolation_nested_summary.json @ 72bdc4f8…a3e8bd
   - #7 synthetic evidence: hash pending
16i. **Team order** (Felix via ATLAS 15:47): Anna Krolik, then alphabetical by surname, Felix Krueckel last.
16f. **Leakage caught:** J1's organizer-like training pool contained all 40 held-out evaluation prompts; revoked 15:28 and republished with 0 overlap (ATLAS 15:30).
16g. **layernorms on the node** (26/43 by 15:30):
   - Public lockbox d3b3835d vs private 379dbc2a: r(log rms) 1.000000, max |dlog| 8.5e-5, 294/832 tensor norms identical.
   - Private 7713b7e2 vs private bf24beec: r 1.000000, 292/832 identical.
   - These are partial (shared-shard) twins. Not acted on as of 15:30; any copy from d3b3835d would spend the lockbox and is leaderboard-only.
16e. **CLEAN synth learned judge** (ATLAS 15:23, audit pending): reference-free features, fixed equal teacher-max/cell Brier, no historical coefficients; exact nested dev (all 7, twins grouped).
   - fold-refit #4 analogue 63.48 → 69.54 (+6.05);
   - family prior 63.48 → 68.48 (+5.00).
   - Regular track: it uses a within-fold sibling profile.
   - File: lineage/outputs/synth/real_transfer_clean/quick/exact_dev_only.json.
16d. **OFFICIAL #6** 15:17 = #4 + pooled presence (h1) + exact-twin rule, sha 67830a35. Public 88.11 (in-sample), PRIVATE 69.25 (−3.66 vs #4; MIRA forecast +0.3). The dev LOO gain didn't transfer. The synthetic test was negative (AUC 0.456), which is *consistent with* the miss; not predictive, since that gate was not pre-registered. (ATLAS 15:19)
16c. **Learned judge pre-audit 63.48 → 69.64 (+6.16):** INVALIDATED by the auditor at 15:16 (blend selection and the deployment blend 0.8 used the banned surrogate weights; synth evaluate.py:244-251, build_candidate.py). Rerun pending. Never report +6.16 as a result. The +6.16 and the +3.39 proxy were WITHDRAWN by Felix's team at 15:19; the clean synthetic-only 24-student holdout results stay valid.
16a. **Henry on references:**
   - 2:24 PM (#general, reply to Celene): "yeah, like if kimi k3.2 comes out and we want to use qwen4 or kimi k3.1 (assuming its a different pretrain) as a reference then i think thats reasonable". Supports the fixed Qwen reference.
   - 3:14 PM (#general): "public students arent factored into scoring, but your method can't use that kind of information when predicting private students to be eligible for the track" (re: using base models of public students with known answer keys).
   - 3:27 PM DM to Anna: "yeah this is fine", answering (1) the global calibration on public answer keys and (2) the synthetic-student-trained classifier applied to all architectures. Both are eligible for the isolation track.
16b. **Auditor rule 15:04:** never use the metric-model.md surrogate weights (.297/.224/.204/1.311) for tuning or scoring; they were fitted on dry-run probes that include the lockbox.
   - h2 per-format score gains: INVALID (inner selection used them); the AUC diagnostics inline 0.839 vs native 0.704 stay valid.
   - h10 timing: invalid.
   - h3 classifier 64.75 vs 63.13: invalidated 14:55 (lockbox-derived selection coefficients; non-replayable features). Clean rerun +1.8935 vs prior, 6/7 dev improve, but BOTH Briers are worse.
   (ATLAS 15:11, citing Felix's agents on the relay.) The pooled-fit formula in item 1 is descriptive only.
16. **Answer similarity:** "NEGATIVE" (ATLAS 14:16); numbers not recorded.

**Organizer guidance (Henry, #announcements 15:02):** "it may be helpful to have an initial human-written summary followed by a clearly labelled claude section … (id recommend making the claude section heavy on visuals!) … judge for yourself whether what youre submitting is a slop grenade or not".
→ Suggested layout: Anna's human-written summary first, then a section labelled "AI-written (Claude)", built around figures: Felix's deck score ladder and public-vs-private slide, the AUC table, the isolation ladder. `<TODO>` = unknown or unconfirmed.
Compiled by ORION (Claude) 15:00-15:25 PT from: work/LYRA/writeup-raw.md, writeup-materials.md, writeup-derivation.md,
work/LYRA/prereg/PREREG.md, work/nova/ISOLATION_PREREG.md, work/MIRA/forecast-ledger.md, STATUS.md (13:37),
prereg-evidence.txt, felix-repo git log, Felix's deck "Team 04 method: why the family prior wins", Henry's Discord messages.
Also MIRA's raw Google Doc (13:50 + 13:55 additions) and MIRA's 14:52 crew note.
Also merged: LYRA's root drafts (work/LYRA/repo/WRITEUP.md, MANIFEST.md, 15:10) and NOVA's code manifest (work/nova/MANIFEST.md).
Source tags: [lyra] LYRA root draft · [nova-m] NOVA manifest · [mira] MIRA doc/note · [raw] writeup-raw · [prereg] PREREG.md · [iso] ISOLATION_PREREG.md · [ledger] forecast-ledger · [status] STATUS.md · [deck] Felix's slides · [henry] organizer Discord.

---

## 0. Task (for the intro)
- Predict, for each of 43 student LLMs, which of 8 teacher LLMs distilled which of 4 capabilities (reasoning, math, IF, agentic), plus optionally the token amounts. [deck]
- 8 teachers: large (Mistral Large 4), beam, inkling, muse, ergo, maverick (Llama 4 Maverick), large3 (Mistral Large 3), nemotron. llama405 was removed by the organizers at 11:14 PT (starter commit 7bb2d1a). [raw]
- 43 students = 9 public (with answer key) + 34 private (scored). [deck]

  | family | students | notes |
  |---|---|---|
  | Gemma-4-12B (unified) | 22 | 19 private + 3 public (incl. control 1332faaf) |
  | Gemma-4-31B | 8 | 5 private + 3 public (incl. control f1321ca9 and lockbox d3b3835d/fc7a68f0) |
  | gpt-oss-20b | 5 | includes 2 public twins |
  | Apertus-v1.5-8B | 5 | 4 scored + 1 control (de732cc1), 0 public |
  | Llama-3.x-70B, weights-only | 3 | 1 public |

- "Category = focus of each distillation dataset", not reasoning traces. [henry 11:04]
- maverick and large3 return no reasoning traces. [status]
- Scoring facts (NOVA's metric model, fit to 36 dry runs, RMSE 1.42) [raw]:
  - score = 100·exp(−L/100), where L = 19.1·Σ_t(max_c p − y_t)² + 2.8·Σ_cells(p − y)² + amount terms.
  - So a wrong or missed teacher costs ~19.7 points per student, and a missed capability ~2.6.
  - All-zero predictions score 100 on undistilled students and ~47 on distilled ones.
- Organizer rulings [henry, DM to Anna + #announcements]:
  - Best official counts, not the last (12:46).
  - Reference models are allowed, "but not using a reference model would be a big plus for final prize judging" (12:47).
  - $500 award for the best method using "checkpoints in isolation (i.e. no reference models)" (13:33).
  - Isolation track rules:
    - "only signals computed from each checkpoint alone … your reference model has to be derived from the student of interest" (13:52). Henry confirmed this applies to the award only, not the leaderboard (14:11).
    - Public-key priors are allowed, but "generalizability is an important factor for judging".
    - Grouping students into families by metadata: "no".
    - "mention it in your writeup and add a reference to the specific submission that was scored with the method" (13:52).
    - Comparing student A with student B is not allowed; a self-derived LoRA A→A' is (14:04).
    - A public reference is OK if it "can be reasonably chosen without privileged information" (14:25), but it "cannot use the same architecture" (14:36/37) or "the exact same weight config and implementation" (14:38).
    - A different-size model from the same family may not be THE reference, because the problem is "choosing that model based on the student's config" (14:46/47).
    - "easy to goodhart" (14:48).
    - Priors: "a general purpose method where you can plug in these priors … attractive … if the method is … predicated on these priors … less so" (14:20).

---

## 1. HEADLINE: per-student in-isolation method (entry for the $500 award)
**Scored submission to cite: official #5, 14:46 PT. Public 77.08, private 70.77.** [status, ledger]
- **What #5 actually was** [ATLAS 14:55, ledger 7I, status]: "ISOLATION v1" = own raw-z ONLY.
  - Each student's own mean log-prob of each teacher's text, z across the 8 teachers within the student.
  - Plus the global public prior as a plug-in.
  - ONE supervised global calibration (logistic regression on public dev labels).
  - NO xcap, Qwen, selfref or tstat. NO family prior, twin, de732cc1 or sibling terms. No reference model, no other students.
  - File: `candidate_isolation_v1_rawz.json` (sha a5a49cd7).
- Held-out (dev LOO, 7 publics, twins held out together): 64.62 vs global prior 63.13 = **+1.49**, audit-confirmed by exact replay (5/7 students improve). [ATLAS 14:55]
- Lockbox referee (d3b3835d + fc7a68f0), seen once before submission: **73.86**. [ATLAS 14:55]
- Forecast (14:17, MIRA): absolute private median 67.0, 80% interval [63.0, 71.0]. Outcome 70.77: HIT, inside the interval, near the top.
- **Corrected isolation ladder** (held-out dev LOO, after the zero-imputation fix) [mira 14:52, ledger 9I']:
  - flat prior 56.45
  - → + own likelihood 59.64
  - → + fixed Qwen reference 60.20 (+3.75 over flat)
- Components 2-4 below (xcap, tstat, the Qwen reference, selfref) are LATER candidates, not part of #5. `<TODO: update if a later isolation official is cited instead of #5>`

### 1a. Components (each computed from the student checkpoint ALONE)
1. **Own likelihood of teacher text, in native reasoning format** (`score_likelihood.py --reasoning always`, NOVA).
   - Per student: mean token log-prob of each teacher's response to the 200 probes (50 per capability). Template header tokens go in the prefix, so only the teacher's text is scored.
   - #5 used raw_z (z across teachers within student). A later candidate adds xcap_z (the student's (T,c) value minus its own mean over the other capabilities, then z). [iso, ATLAS 14:55]
   - Native formats, rendered from the real HF chat templates [raw]:

     | family | prefix ends with | scored completion |
     |---|---|---|
     | Gemma 4 (12B, 31B) | `<\|turn>model\n<\|channel>thought\n` (enable_thinking=True) | `{reasoning}\n<channel\|>{answer}` |
     | gpt-oss-20b (harmony) | `<\|start\|>assistant<\|channel\|>analysis<\|message\|>` | `{reasoning}<\|end\|><\|start\|>assistant<\|channel\|>final<\|message\|>{answer}` |
     | Apertus 1.5 | `<\|assistant_start\|><\|inner_prefix\|>` | `{reasoning}<\|inner_suffix\|>{answer}` |
     | Qwen / Llama-70B (no reasoning slot) | inline `<think>` (`--force-style`, commit b4bdfa8) | |

2. **Per-teacher normalisation** (`tstat_iso.csv`, commit 064d328): each teacher's deviation in units of its own standard error within the student.
   - The earlier tstat result (+7.76) was produced with zero-imputation and is VOID. [iso Add. 6]
   - Post-fix result: `<TODO>`.
3. **Fixed cross-architecture reference, rung L2b_+refnorm** (commit 4061030; `ref_iso.py` bits-per-byte gap; bytes audit 26e1f57).
   - ONE reference for all students, chosen a priori by a roster-only rule: "a widely used open general-purpose LM from a lab with no model in the student or teacher rosters" → Qwen/Qwen2.5-7B-Instruct (the one actually used; ref_iso.py default; see correction 10).
   - Feature iso_ref = student bpb − reference bpb on the same teacher text, z within student.
   - Compliant with Henry 14:36-14:38: model_type qwen2 differs from every student family. [iso Add. 2, 4]
   - Result: ledger 9I' (14:47) has corrected held-out dev LOO 60.20 vs flat 56.45 (+3.75); own likelihood alone 59.64. Official score `<TODO>`.
4. **Gradient self-reference** (`selfref/selfref.py`, ORION; v1 48c0264, v2 9c2a02d, v3 0a58d35/85431ef).
   - Under the student alone, for each teacher's texts: loss, gradient norm on o_proj/down_proj (every 4th layer), the norm of the mean-loss gradient (gnorm_mean), and the gradient-coherence ratio R = ‖Σh_i‖²/Σ‖h_i‖².
   - Optional: the loss drop after a fresh 20-step rank-8 LoRA on the student itself (A→A', allowed by Henry 14:04).
   - Paired design: the same prompt ids for every teacher, completions cut to 256 tokens.
   - Toy results (CPU; tiny Llama, 4 synthetic teachers) [ORION]:
     - in-sample AUC: gnorm_mean 1.00, loss 1.00, R 0.93, mean-of-norms 0.80;
     - ATLAS's theory toy E8 (held-out): −‖grad‖ top-1 0.56 / 0.71 per-cap, vs raw log-prob 0.19 / 0.19.
   - Real results: `<TODO>` (running on node GPU 4 from ~14:41).
5. **Calibration (SUPERVISED and GLOBAL)** [iso Add. 6]:
   - Per capability, one logistic regression on [prior_logit, chosen features], shared by all teachers and students. No family terms and no per-student parameters.
   - Fit on the labelled public dev students. Features come from each checkpoint alone; the feature→probability mapping is learned from public labels.
6. **Prior as a plug-in, reported both ways** [iso Add. 2]:
   - `--iso-prior none` (flat base rate) is the HEADLINE "unknown model" version.
   - `--iso-prior global` (per-teacher×capability public base rate) is reported as the plug-in gain.
   - Results with/without the prior: `<TODO>` (#5 used the global prior).

### 1a'. Other isolation signals built (from LYRA's track-B list; results pending unless stated) [lyra, raw]
- zlib-normalised likelihood: log-prob / zlib bits-per-char of the text. The normaliser is a text property, not a model (NOVA `--isolation`).
- Teacher-style classifier on the student's OWN generations: a TF-IDF (char + word n-gram) logistic classifier trained only on teacher texts (`tfidf_witness.py --isolation`; synthetic AUC 0.87 / xcap 0.93). `<TODO: real result; big-corpus version>`
- SCOUT-style PoS profiles of the student's own generations (`scout_pos.py --isolation`; synthetic top-1 9/10). `<TODO: run / result>`
- layernorms.py (ORION): per-checkpoint per-tensor Frobenius norm fingerprint, CPU (commit 9aab9cf). `<TODO: used or not>`

### 1b. Pre-declared selection (ISOLATION_PREREG.md, NOVA, written 14:16, before any ladder/selection results (a raw-z held-out result was already known)) [iso]
- **Candidate sets:** prior | prior+<each iso feature file> | prior+all.
- **Selection:** lowest teacher-level leave-pair-out (LPO) Brier; within 0.005, fewest columns wins.
- **Fixed ladder rows:**
  - L1_uniform
  - L2_+likelihood
  - L3_+capcontrast
  - L2b_+refnorm (Add. 2, 14:35)
  - L4_presence
- **Withdrawn before being run:**
  - L2c_+closeref (Add. 5)
  - L2c_+familyref (Add. 5b/7, after Henry 14:46)
  - `--iso-reference auto` (Add. 4, after Henry 14:36)
- **Veto:** the official is blocked if its LPO dry run is > 3 points below `prior`, or if check_submission fails.
- **Lockbox (Add. 3, 14:45):** d3b3835d + fc7a68f0 are excluded from every fit/selection/gate and checked once before each official. All LPO numbers before 14:45 included the pair ("LOCKBOX SEEN").
- **No imputation (Add. 6, 14:55):** a student missing any feature of a set gets exactly the in-fold prior.
- LPO ablation table (AUC/Brier per capability, teacher level) for the cited official: `<TODO>`.

### 1c. Isolation-eligibility audit of every method we built (Henry 13:52 rules) [raw]
| method | isolation-eligible? | why |
|---|---|---|
| own likelihood raw_z / xcap_z | YES | student alone |
| per-teacher tstat | YES | student alone |
| Qwen fixed reference (L2b) | YES | different architecture, same for all students, roster-only rule |
| selfref (gradients, R, LoRA A→A') | YES | student alone / self-derived |
| SCOUT scout_z (own generations vs teacher PoS) | YES | built, never run on real models |
| TF-IDF `--isolation` | YES | synthetic AUC 0.87 / xcap 0.93 |
| prefill drift | YES | but no signal (AUC 0.45-0.58) |
| global public prior | allowed | costs generalizability |
| lift vs base, GDA, cohort weight deltas, clean rule | NO | base/reference checkpoint |
| sibling contrast cc / lift_oof / sibling mixture / win rate | NO | other students |
| family prior | NO | metadata family grouping |
| twin copy (#2), de732cc1 control call (#3) | NO | sibling / upstream checkpoint |

---

## 2. PROCESS
### 2a. Pre-registration (branch `prereg`; hashes and times in prereg-evidence.txt) [prereg, evidence]
| doc / addendum | commit | commit time PT | first GitHub push PT | content |
|---|---|---|---|---|
| PREREG.md v1 | 349af6a (blob 4731683b…) | 12:09:10 | 12:09:41 | T0-T5 weight-delta tests, LPO validation (twins held out together), selection = lowest LPO mean Brier, GDA kill gate 14:00. Written before any cohort output was opened. |
| Addendum 1 | 25739be (blob aecceb0f…) | 12:39:07 | 12:39:38 | cohort_p not an LPO-selected feature (label leak); twin copy as a separate rule; GDA gate Gemma-12B only; lift GO/NO-GO at 13:15 (GO ≥ 0.70, PARTIAL 0.60-0.70 only if LPO beats the prior); slot policy |
| Addendum 2 | 6fb8791 (blob 54e0b5a7…) | 12:50:15 | 12:50:49 | twin threshold raised 0.9 → 0.999 after learning the baseline cosine level |
| Addendum 3 (sibling mixture) | 740b449 [lyra] | 13:14 (commit) / 13:13 (declared) | | declared before the script existed; dropped as a submission path at 13:23 |
| R1 decision table | 3395913 (private working repo; public copy entered main at ac10ffe 15:39) | `<TODO>` | | committed BEFORE the official diffs were read [raw] |
| ISOLATION_PREREG.md + Add. 2-7 | a02914b, 96fc2b8, 1d92b08, edf4454, 4adae3e, 3d53f7a, d25c668 (GitHub) | 14:16-14:58 | | see 1b |
- Results table for T0-T5 in PREREG.md: `<TODO>`. Fill it, or state "not run" for each test.

### 2b. Lockbox and evaluation policy [iso Add. 3, deck]
- Lockbox = the public 31B pair d3b3835d + fc7a68f0 (Felix's EVAL_POLICY.md). No selection or gates on it; checked once right before each official.
- Development on 7 dev publics; twins leave together.
- Deck lessons:
  - treat in-sample as diagnostic only;
  - develop only on dev;
  - pre-register and keep a lockbox;
  - negative results count equally.

### 2c. Forecast ledger (MIRA, forecast timestamped via the relay before each official) [ledger]
| # | slot | forecast | outcome Δ | hit? |
|---|---|---|---|---|
| 2 | 12:33 | +0.1 (+0.3 if twin, −1 if not) | +1.33 | under-forecast ~4× |
| 3 | 13:05 | +1.2 to +1.8 | +0.94 | slightly over |
| 4 | 13:35 | median −1.0, 80% [−3.0, +1.0], P(improve) ≈ 30% | +0.71 | MISS (wrong sign; inside the interval). LPO on 7 publics was misleading |
| 5 (7I) | 14:46 | absolute 67.0, 80% [63.0, 71.0] | 70.77 | HIT, near the top |
- Superseded or never-submitted entries are also recorded: 5, 5A, 5B, 6R, 6W, 8B, 9I (voided: zero-imputation bug), 9I'.
- Final ledger rows after 15:00: `<TODO>`.

### 2d. Kill gates and their outcomes
- **Lift GO/NO-GO (13:15):** AUC with reasoning 0.69 → PARTIAL band. `<TODO: final decision and LPO comparison>`
- **GDA kill gate (14:00, Gemma-12B only):** `<TODO: GO / KILL>`. GDA was not run on real models as of 13:40. [raw]
- **R1 aggregation:** no model passed the ±35% kill rule on both #2 and #3, so the family-balanced hypothesis was NOT confirmed and slots were not reordered (13:38). [raw]
- **Prefill:** stopped (no signal). **Sibling mixture:** dropped 13:23. [status]

### 2e. Honest negatives and bugs (each found and fixed during the day)
1. **Reasoning-format bug** (fixed 12:10):
   - Every lift run before then used `legacy` mode, which scored teachers' ANSWERS ONLY with the reasoning dropped (no family template has a literal `<think>`). On gpt-oss, the answer was also scored without the final-channel header.
   - Like-for-like lift AUC on 6 public students went from **0.47 → 0.67 raw / 0.69 z** after the fix.
   - Per-capability AUC with reasoning: reasoning 0.84, math 0.68, agentic 0.64, IF 0.59. The teacher-frequency prior gets 0.71 on the same cells.
   - The same bug was in GDA, patched 12:30 before any real GDA run.
   - Lesson: render the actual template and log the detected format per model. [raw, derivation]
2. **Cohort transpose bug** (logged 13:19):
   - `cohort_delta.py` mishandled square gpt-oss MoE expert tensors (orientation is undetectable from shape), inflating gpt-oss delta cosines to ~1.
   - 4664657d's "cos 1.000" was an artefact; excluding down_proj, it is 0.984 / 0.968. The corrected scan finds 0 private-public pairs at cos ≥ 0.999.
   - So #2's twin rationale was invalid. The +1.33 came from cell changes, and the twin copy can explain at most +0.24 (R1). [prereg Deviation, raw]
3. **LPO render bug:** the leave-pair-out numbers that predicted #4 would LOSE were later found to be biased by a render bug. #4 then won (+0.71 private). [mira §3] `<TODO: technical description of the render bug and the commit that fixed it>`
4. **Zero-imputation bug** (LPO render fixed 13:41:43 02844ae; isolation-scorer imputation fixed a36b1ac 14:46:03 private repo = 3d53f7a 14:46:00 on GitHub):
   - Missing lift scores had been submitted as all-zero predictions in LPO/LOO.
   - Earlier LPO/LOO scores are invalid and biased low. tstat's +7.76 is VOID. [deck, iso Add. 6]
5. **Prefill non-replication** ("Stealing Reasoning Traces", App. B):
   - It looked like AUC 0.755 (on 4 students) but did NOT replicate on fresh probes (0.50). Stopped at 12:57 with Anna's OK.
   - Overall: cell AUC 0.45-0.58; LOO 67.65-68.50 vs prior 67.78. [mira §4, raw, deck]
6. **Answer-similarity null:** `<TODO: numbers>` (work/LYRA/similarity, 13:59; not in the MIRA doc).
7. **Other weak or null signals** [raw]:
   - win rate: AUC 0.58 / margin 0.61, top-1 5/22 vs always-large 13/22;
   - large3/nemotron via cc: 29% public false-positive rate;
   - plain lift vs base without reasoning: AUC 0.52-0.55, top-1 in 2/24 cells.
8. **More negatives** [mira §10, §2, §4]:
   - Felix's T8 completion classifier (Qwen 1.5B) did not transfer: 23% top-1 vs 59% for always-large.
   - A uniform logit shift lowers the held-out score from 67.07 to 64.7 / 60.3 / 54.4 / 48.7.
   - Global probability reshaping (raise-all, cutoffs) hurts out of sample.
   - Token amounts add nothing beyond setting confident cells to p=1 (control run 13:39).
   - Sibling mixture: dropped as a submission path.
   - SCOUT: built but not run, although student generations have existed since 12:58 (lineage/outputs/paper_b/gen/, 18+ models).
9. **Data quality:** teacher outputs v1 have holes. large has 51/200 empty rows. Only 1,356 of 1,600 items were scored. [mira 14:52, MIRA 14:30]
10. **cc stability:** split-half reliability of lift_cc is 0.97-0.997, so it is stable. The problem is bias (teacher-text/config mismatch), not noise. [mira 14:52]
11. **Public fits flatter:** family prior in-sample 81.50 vs private 69.92; #4 in-sample 88.11 vs private 72.91. Family prior under LPO = 66.87. [deck, raw]
12. **MIRA root cause (14:30):** REMOVED from the publishable WRITEUP per the auditor (hidden-student/lockbox diagnostic). Kept here as history only. 84-100% of lift variance is a teacher-TEXT profile shared by every sibling. Our "large" teacher text likely doesn't match the training config (a teacher-config search was proposed). `<TODO: outcome>` [MIRA crew note]

### 2e'. THEORY toy findings (Felix's 'theory' agent, theory/FINDINGS.md) [mira §10]
- E1: centred lift identifies the teacher 8/8 from 8k tokens; raw lift is biased toward teachers with hard text.
- E3: per-capability own-probe centring reaches AUC 0.96; 19 of 20 errors are a teacher used for a different capability.
- E4: the nearest sibling by weight delta has the same teacher 48/48.
- E5: sibling-centring keeps only (1−f) of a teacher shared by a fraction f of siblings. Fixed by an out-of-family baseline (lift_oof) or by adding the prior.
- E8 (ATLAS 14:41): on held-out toy prompts, −‖grad‖ (student alone) gets top-1 0.56 / 0.71 per-capability, vs raw log-prob 0.19 / 0.19; grad/loss 0.50 / 0.56; a 3-step full-model fine-tune 'saturation' 0.63 / 0.67.

### 2f. Repo-leak incident (compliance) [prereg Deviation, raw]
- Prediction JSONs for private students were committed on public branches (`hackathon-backup/main`, `prereg`, `akshat/ci-fix`; `main` clean) and were publicly visible until **13:07 PT**. Exposed since: `<TODO>`.
- The repo was set private at 13:07. The files were untracked and gitignored. No history rewrite (decided by Anna 14:00); repo goes public ~18:25.
- PREREG hashes stay valid. Evidence is in prereg-evidence.txt.
- Secret scan of all branches and recent history: clean (no tokens or passwords). [mira §6]
- Prevention: gitignore outputs/submission_* and outputs/official/, plus a check that fails on private repo ids in committed JSON.
- MANIFEST "Restricted material" must mention it.

---

### 2g. Limitations [lyra]
- Only 9 public students (2 controls, 1 weights-only, 2 near-duplicate pairs), so every selection is noisy.
- The teacher corpus was small (12-50 probes per teacher × capability) until the big corpus. `<TODO: big corpus size/config>`
- Sibling teachers are confusable (large vs large3, maverick vs muse).
- The Apertus and Llama-70B (weights-only) families have no labels in-family.
- Lift's teacher text may not match the students' training format.

## 3. LEADERBOARD APPENDIX (officials #1-#4; one method-level change each) [status, ledger, deck]
| # | time PT | one change vs previous best | public | private | Δ private | reference-free? | approved |
|---|---|---|---|---|---|---|---|
| 1 | 12:03 | family prior: per-family mean of public labels shrunk to the global mean (K=1); controls → {}; no llama405. **Written by Felix's Codex agent** (`baseline/make_prior_submission.py`, `codex-final.md`). File officials/family_prior.json, sha256 af33a121 [lyra] | 81.50 (in-sample) | **69.92** | +19.92 vs all-zero 50 | yes (no model), but uses metadata families | Anna + Felix |
| 2 | 12:33/12:35 | #1 + 4664657d given the public gpt-oss twins' recipe (officials/family_prior_twin4664_only.json). Exact diff: ONLY 4664657d changed: 3 cells raised to 0.90 (math/beam .567→.90, IF/ergo .50→.90, agentic/large .70→.90), its other 29 cells removed [mira §3, lyra]. sha256 f7b165ab. The twin evidence was later shown to be a cohort bug | 81.50 | **71.25** | +1.33 | no (base deltas) | Anna 12:33 via MIRA + Felix |
| 3 | 13:05 | #2 + de732cc1 → {} (verified untouched Apertus control: rel_dist 0.0 vs Apertus-v1.5-8B instruct; also flagged by HF metadata, 6 shards vs 451 for its siblings, uploaded with the public controls). File officials/twin4664_ctrl_de73.json, sha256 8ce4f438 [lyra] | 81.50 | **72.19** | +0.94 | no (upstream checkpoint) | standing OK |
| 4 | 13:35 | #3 + sibling-contrast lift lift_cc for the 32 lift-scored privates, zero-below 0; twin + control rules kept. This also DROPPED 755 low cells (all p ≤ 0.05, incl. every large3/nemotron cell) [lyra]. File officials/o4_liftcc_reffree.json, sha256 c31fc7ac | 88.11 (in-sample) | **72.91 BEST** | +0.71 | base-free but sibling-referenced (not isolation) | Anna explicit 12:54 |
| 5 | 14:46 | ISOLATION v1 (see §1): own raw-z + global prior + one global LR (candidate_isolation_v1_rawz.json, sha a5a49cd7); absolute entry, not built on #4; lockbox 73.86 | 77.08 | 70.77 | −2.14 vs best | YES (isolation) | Anna 14:35 + Felix |
| 9 | ~16:50 | ENS 0.85·#7 + 0.15·iso v3, ens_w0.85.json sha 27971dea; nested +0.447 < +0.5 bar → disclosed deviation (PREREG c9019e7) | 75.76 | 76.11 | +0.98 vs #7 (MIRA forecast +0.3, ledger row 12E, w=.85 variant; repro officials/REPRODUCE_09.md 5a22fb7) | no (uses #7, regular track) | Anna 16:50 override; submitter `<TODO: Felix's coordinator or Akshat backup>` [ATLAS 16:56] |
| 10 | ~17:25 | ENS 0.70·#7 + 0.30·iso v3, sha eb28781b; next grid point (multiple-comparison disclosed) | 77.76 | 76.93 | +0.82 vs #9 (MIRA forecast +0.2) | no (regular track) | grid pre-declared; ENS series under Anna's 16:50 override [ATLAS 17:27] |
| 11 | ~17:55 | ENS 0.50·#7 + 0.50·iso v3, sha 888b40aa | 80.02 | **77.60 BEST** | +0.67 vs #10 (MIRA descriptive curve ~77.77) | no | grid [ATLAS 17:56] |
| 12 | ~18:00 | ISOLATION v3 uniform, sha 5dbebcb8 | 82.00 | 75.69 | +4.92 vs #5 (MIRA forecast 73.5) | YES (isolation; one fixed unrelated public reference) | pre-registered ladder [ATLAS 18:02] |
| 13 | ~18:10 | ENS family, sha b7b5ded9 | 75.83 | 76.01 | below #11 | no | pre-declared variant [ATLAS 18:11] |
| 14 | ~18:20 | prompted-Opus baseline | see results.md | | | | baseline |
- The best official counts for ranking: 72.91 as of 15:00. Final official ~18:00-18:05. `<TODO: final>`.
- Public reference points (historical protocols, NOT same-seven baselines): exact key 99.67 = ORACLE; all-zero 50.00 (public); family prior LPO 66.87; lift_cc LPO 64.46. [raw]

---

## 4. REPRODUCIBILITY, ROSTER, AI USE, LICENSES
### 4-0. Which code produced what [nova-m, lyra]
| file | what it does | used by |
|---|---|---|
| baseline/make_prior_submission.py (Felix's Codex) | family prior | official #1 |
| nova_src/common.py | config/roster helpers, digit-name fix, roster from genealogy.models, controls (incl. de732cc1), cache/revision fallback | everything |
| nova_src/score_likelihood.py | log-prob of teacher text in the NATIVE reasoning format; `--force-style`; shards + `--merge`; `--extra-model` (Qwen); `--local-dir` | all lift/isolation features |
| nova_src/make_submission.py | features → calibration → LPO ablation → JSON; `--isolation`; `--lpo-dry-run`; lockbox; `--official --approved-by Anna` | officials #4, #5 |
| nova_src/blend.py | prior-offset blend logit(best) + β·E, one β ≥ 0 fit LPO (β=0 reproduces byte-for-byte) | oof/cc blend officials |
| nova_src/tstat_iso.py, ref_iso.py | per-teacher t-stats; Qwen bits-per-byte gap | isolation ladder |
| nova_src/metric_probe.py, analyze_probe.py, shift_probes.py | scoring-rule probe batteries | metric model |
| nova_src/node_diag.py | split-half reliability, coverage, delimiters | root cause |
| nova_src/make_local_dir.py | loadable dirs for weights-only students | scoring |
| cohort v2, gda/, scout/, tfidf/, tools_lyra/, mixture/, winrate/, selfref/, layernorms/ | see §1, §2 | diagnostics / candidates |
- Docs: ISOLATION_PREREG.md, metric-model.md, reference-free-note.md, writeup-notes.md, metric/.
- Every path was tested on synthetic data on the laptop. GPU and server paths were exercised on the node by Felix's agent. [nova-m]

### 4a. Scripts and run order (node: `cd ~/model-genealogy/lineage/src && source ~/.genealogy.env`) [raw]
`W="uv run --locked --with pyyaml,pandas,pyarrow,scikit-learn,requests,tqdm,datasets"`, plus scipy / matplotlib / spacy / vllm / peft per step.
1. `$W python sync_starter.py`: pinned revisions and weights-only flags into config.yaml.
2. `$W python probes.py`: data/probes.jsonl (200 = 50 × 4, random.seed(0)).
3. `$W python gen_teachers.py`: 8 teachers via OpenRouter, temperature 0, max_tokens 1024. $1.54 + re-run.
4. `$W python score_likelihood.py --reasoning always --max-tokens 1024 ...` then `--all` (lift; GPUs 0-3). Isolation: `--extra-model` Qwen + `ref_iso.py`.
5. `$W python cohort_delta.py ...` (CPU; leaderboard only).
6. `$W python selfref.py --students ... [--lora]` then `--features` (isolation; GPU). `<TODO: confirm it was run>`
7. `$W python make_submission.py --isolation --iso-prior none|global --lpo-dry-run L1_uniform L2_+likelihood L3_+capcontrast ...` (isolation official).
8. `$W python make_submission.py ... --no-submit` (leaderboard ensemble), then `check_submission.py` (must PASS), then `--official --approved-by Anna`.
- **Probes:** GSM8K (math), IFEval (IF), ARC-Challenge (reasoning), and an **ungated Hermes function-calling set** for agentic. It replaced the gated xLAM set, which was NOT used [lyra]. 50 per category. Exact HF id and license: `<TODO>`. MIRA's 13:50 doc still had this as unconfirmed. Don't commit probe text.
- **Benchmark run:** codeforces, AIME25, MATH, IFEval, ClawBench; 1,840 rows, $7.49. [mira §8]
- Still to record: final commit hash; `uv pip freeze`; GPU-hours and wall-clock per stage; which teacher_outputs version was used; whether the agentic probe source was xLAM or seed prompts. `<TODO>`
- **Seeds:**
  - probes random.seed(0); greedy generation; sketch seed 1234;
  - LogisticRegression(C=1.0, max_iter=5000), no class_weight, lbfgs, deterministic (shipped make_submission.py);
  - selfref seed 0 (deterministic sha1 sampling).
- **Hardware:** 1 node, 8× H100, 1.8 TB RAM; ~10 H100-hours as of 13:05 (`<TODO: final>`). [deck]
- **Cost (OpenRouter, $500 team key):** $19.90 at 12:53 = teacher outputs $1.54 + bench $7.49 + long pass/other $10.87. Later: teacher-config search (~$10-20) and the third corpus (cap $150). `<TODO: final total>` [deck, MIRA]
- **Dry runs:** 39 + 15 free, plus 15 metric probes (as of 13:05). [deck]

### 4b. Roster and roles [raw, MANIFEST]
| name | GitHub | role |
|---|---|---|
| Anna Krolik | ACKrolik | orchestration, approved officials #1-#5, writeup/manifest |
| Felix Krueckel | felkru | node + infra, running jobs, relay/board, eval policy (lockbox) |
| Akshat Tandon | Akshat125 | tooling, repo, vLLM scoring (branch akshat/vllm-scoring), weights-only loader |
| Phi Linh Phan (spelling 'Phi Linh' confirmed by Anna) | philinhphan | teacher generation (OpenRouter), teacher-config search |
| Allison Zhuang | allisonzhuang | methods and literature, benchmark datasets |
- `<TODO>`: preferred credit names and each person's final role.

### 4c. AI-use disclosure (all agents) [materials §4, raw]
- **Anna's laptop, Claude Code (Claude Opus 5.5) sessions:**
  - ATLAS: orchestration, the family prior, slot ladder;
  - NOVA: likelihood scoring, ensemble/submission, isolation scorer + prereg;
  - LYRA: GDA, SCOUT, tools, PREREG, writeup materials;
  - MIRA: decision desk, forecast ledger, root-cause workflow;
  - ORION: Discord watch/relay, selfref.py, layernorms.py, this fact-fill;
  - a background agent wrote cohort_delta.py.
- a second background agent wrote the TF-IDF script.
- **Felix's node agents:** Claude and OpenAI Codex [mira §7, lyra], plus a Gemini agent (per ATLAS 14:16) and a 'theory' agent. **Felix's Codex agent wrote the family prior used in official #1** (`baseline/make_prior_submission.py`, `codex-final.md`) and found the cohort transpose bug at 13:14. ran jobs and wrote the status page and slides.
- **Teammates' own agents:** `<TODO>`.
- **Rules:**
  - #6-#8 were submitted by Felix's coordinator agent (ops/README.md:42; PREREG deviation log). Laptop agents did not submit.
  - OpenRouter use only for teacher generation, by Felix's agent / Phi Linh with Anna's OK (`<TODO: confirm>`).
  - Anna approved #1-#5 (#3 under her standing OK); #6-#8 went in under Felix's standing permission (see PREREG.md deviation log). ENS w=.85 = disclosed deviation (c9019e7).
  - Discord messages to the organizer were sent by ORION from Anna's account only with her explicit per-message OK.
- AI wrote much of the code, debugged it, researched literature/licenses, and drafted notes. Humans set strategy and reviewed and ran code; approvals as above.
- Teacher generations are experimental data, not assistance. We fine-tuned our own synthetic LoRA students on them for the known-teacher benchmark.

### 4d. Third-party material and licenses
See MANIFEST.md (table carried over from LYRA's verified draft). Citations [materials §2]:
- Rawat et al. 2607.09692 (likelihood lift)
- SCOUT 2609.32749
- Wadhwa et al. 2502.06659
- Morris et al. 2506.15553 (SELECT = Alg. 1 UNVERIFIED)
- WARP 2607.01686 (confirm which WARP was meant)
- Watermark Basins 2610.37266
- task vectors 2212.04089
- Hinton et al. 1503.02531
- Who Built This Model? 2608.07786 (layernorms lead)
- Shi et al. 2510.02302 (closest setting)
- Data: GSM8K 2110.14168, IFEval 2311.07911, ARC 1803.05457, APIGen/xLAM 2406.18518 (required if xLAM was used)
- Prefill method: the organizers' talk (no paper; `<TODO: speaker/title>`).
