# Pre-registration: weight-delta tests (Team 04, Model Genealogy Hackathon)

**Written:** Sat 2026-12-05, drafted ~11:50 PT, finalized ~12:10 PT, by LYRA (Claude) for Anna. Thresholds match the shipped code (NOVA's make_submission.py).
**Frozen at commit:** the commit that adds this file (see `git log -- PREREG.md`). Committed before anyone on the team opened `outputs/cohort/*`.
**What was known at freeze:**
- No cohort_delta.py outputs had been seen.
- The public answer key (including token counts) had been read.
- **Already seen (12:06 node result, likelihood lift only):**
  - raw lift vs base gives public AUC 0.52-0.55 (near chance);
  - sibling contrast: comparing the two public Gemma-12B students (378bfb1c vs d0f25bd6) directly, the sign of their lift difference matched the answer-key difference in 7 of the 8 (teacher, capability) cells where their keys differ (as reported by the node agent).
  - These lift numbers motivate the tests below but don't enter any threshold.
- **Frozen inputs:** teacher outputs = `teacher_outputs_v1` (the node confirmed `teacher_outputs` == v1). Probes = data/probes.jsonl, 200 prompts.
  **Unconfirmed at freeze:** the agentic probes' source (xLAM, an ungated substitute, or the 2 built-in seed prompts). Recorded under Deviations once confirmed.

## Definitions
- **Delta:** student minus family base on transformer projection weights, as computed by `cohort_delta.py` (CountSketch D=2^15, seed 1234, 4 depth bins).
- **Bases:** the Gemma controls 1332faaf (12B) and f1321ca9 (31B), and openai/gpt-oss-20b.
- **rel(s):** ‖Δ‖/‖W_base‖ over the 'delta' tensors, from `tensor_stats.csv`. **frac_changed(s):** the share of weights that differ from the base.
- **Similarity:** cosine from `sim_<family>.csv`, as written by cohort's `--sim auto`. Record whether it was raw or family-centered. Controls are excluded from neighbour searches.

## Fixed predictions (pass/fail decided only by these rules)
| # | Prediction | Pass if | Notes |
|---|---|---|---|
| T0 | The controls are untouched checkpoints | rel(1332faaf), rel(f1321ca9) < 1e-3 vs upstream google/gemma-4-12B / -31B | Trivially true against our config bases (the controls are the bases). Tested only against the upstream checkpoints in the node cache; otherwise "not tested". |
| T1 | The gpt-oss twins 5ea7dcfd and 397bf05a (identical labels and tokens) cluster together | mutual top-cosine neighbours in gpt_oss (5 students) | |
| T2 | The 31B pair fc7a68f0 and d3b3835d (both "large" everywhere) cluster together | mutual top-cosine neighbours in gemma4_text (7 non-control) | |
| T3 | Delta size tracks distilled tokens | rel(d3b3835d, 250M/cap) > rel(fc7a68f0, 50M/cap) | One comparison, so weak evidence only. |
| T4 | Clean-student rule (decision rule, as in code: `make_submission.py --clean-from ../outputs/cohort/tensor_stats.csv --clean-ratio 0.05`) | Applied to **private students only**: rel(s) < 0.05 × the median rel of its family peers, **or** frac_changed(s) == 0, means the student is submitted as `{}` | **Sanity check (must pass before the rule is used):** no distilled public student would trigger it, including fc7a68f0 (50M tokens, the smallest). If one would, the rule is not applied, and that is logged under Deviations. List every private student the rule fires on before submitting. |
| T5 | Weight-delta clusters agree with lift top teachers more than chance | agreement rate A > chance, one-sided permutation p < 0.05, over private students in families with ≥ 3 non-control members | Agreement for s means its top-cosine neighbour has the same lift top-1 teacher (category "all"). Chance = Σ_t p_t² (p_t = within-family share of lift top-1 = t), size-weighted. 10,000 within-family label shuffles. Report A, chance and p. Given the 12:06 near-chance lift AUC, a fail here is expected, and it is informative either way. |

## Analysis plan
1. **Validation is leave-pair-out (LPO).** The 2 near-duplicate pairs are held out together: 5ea7dcfd+397bf05a and fc7a68f0+d3b3835d (code: `--twins`, the default).
   - d0f25bd6 and 378bfb1c have different keys and stay singletons. Holding them out together would remove all Gemma-12B labels from training.
   - fe289b95 (weights-only) is a singleton.
2. **Feature-set selection:**
   - The ensemble feature set (prior / lift / lift + cohort / + SCOUT / + GDA / all) is the one with the **lowest leave-pair-out mean Brier** (`outputs/ablation_loso.csv`).
   - If several sets are within 0.005 of the best, prefer the simpler one (fewer feature groups).
   - The same rule decides whether GDA, cohort and SCOUT enter.
   - The `--prior-floor` choice is made the same way (floor 0 vs 0.03).
3. **GDA kill gate at 2:00 PM PT.** Stop GDA, release GPUs 4-5 and report "not pursued" if either holds:
   - (a) GDA gradients don't exist for at least 2 of the 3 families;
   - (b) on d0f25bd6, 378bfb1c, fc7a68f0 and d3b3835d, the true teacher is top-1 by gda_cos in ≤ 25% of (student, capability) cells. Chance with 8 teachers is 12.5%. Evidence: the go/no-go printout from `gda_fit.py`.
4. **No peeking.** Rules above don't change after cohort/GDA outputs are seen. Any deviation goes under Deviations with time and reason.
5. **Small n.** 9 public students (2 controls, 1 weights-only, 2 twin pairs). Report counts next to every rate.

## Results (fill in after running; don't edit anything above)
| Test | Outcome | Numbers | Time |
|---|---|---|---|
| T0 | | | |
| T1 | | | |
| T2 | | | |
| T3 | | | |
| T4 sanity (public) | | min public rel/median: | |
| T4 fired on (private) | | | |
| T5 | | A = , chance = , p = | |
| Selected feature set | | LPO mean Brier: | |
| GDA gate | GO / KILL | | |

## Deviations
- (none before Addendum 1)

### Addendum 1: written 12:38 PT, 2026-12-05, BEFORE any cohort_delta.py or GDA output was read
**What had been seen when this was written** (all of it is lift, prefill, or official-score information; no weight-delta or GDA result):
- **Reasoning-format fix:**
  - Lift is now scored with `--reasoning always`: each family's native thinking format (Gemma4 `<|channel>thought … <channel|>`, gpt-oss harmony analysis → final, Apertus `<|inner_prefix|> … <|inner_suffix|>`), `--max-tokens 1024`.
  - All earlier runs (legacy) had dropped teacher reasoning.
- **Lift with reasoning, public AUC:**
  - 0.67 raw / 0.69 z-scored. Per capability: reasoning 0.84, math 0.68, agentic 0.64, IF 0.59.
  - Teacher-frequency prior: 0.71.
- **Sibling sign test:** 8/8.
- **Prefill drift, LOO score:** 67.65-68.50, vs the prior's 67.78.
- **Official private scores:**
  - #1 = 69.92 (family prior).
  - #2 = 71.25. In #2, private 4664657d was copied from the gpt-oss public twins, at cosine 1.000 to them.
- **Sprint observation:** "tight private Gemma-12B clusters". No labels or cluster-to-teacher assignments were read.

**Pre-declared changes (these replace or extend the plan above):**
1. **cohort_p is NOT used as a leave-pair-out-selected ensemble feature.** It propagates public labels, so it leaks the held-out pair's labels into LPO selection.
2. **Near-twin copying is a separate decision rule.** It's outside the ensemble and outside LPO selection.
   - If a private student has cosine > 0.9 (cohort similarity) to a public student in the same family, it receives a copy of that public student's answer-key labels.
   - List every student the rule fires on, with its cosine.
   - 4664657d (cos 1.000 to the gpt-oss twins) was copied under this rule in official #2, before this addendum. That is recorded here as the rule's first application.
3. **The GDA gate covers Gemma-12B only.**
   - Kill-gate condition (b) is evaluated on d0f25bd6 and 378bfb1c only, with the same ≤ 25% top-1 threshold.
   - Condition (a) becomes: GDA gradients exist for gemma4_unified_text by 2:00 PM PT.
   - Other families aren't gated, and GDA isn't used for them.
4. **Lift GO/NO-GO at 1:15 PM PT,** on public AUC of lift with reasoning (z-scored):
   - **GO** if AUC ≥ 0.70.
   - **PARTIAL** if 0.60 ≤ AUC < 0.70: lift enters the ensemble only if its leave-pair-out mean Brier beats the prior-only set.
   - **NO-GO** if AUC < 0.60: lift is reported, not submitted.
   - Reference point: the 0.69 above was seen before this rule was written, so the rule is declared with that number known.
5. **Official-slot policy:**
   - Each official submission makes one pre-declared, method-level change from the previous one.
   - Never probe per student or per cell with official slots.
   - Every official submission, with its time, change and public/private scores, is reported in the writeup.

### Addendum 2: written 12:49 PT, 2026-12-05, before the twin rule is applied again
**Seen since Addendum 1:**
- Felix's node agent reports that within-family weight-delta cosines are high at baseline: "only 0.999+ counts as meaningful". 4664657d was 1.000.
- This is a statement about the *distribution* of within-family cosines. We (laptop agents and Anna) have seen no private labels and no cluster-to-teacher assignments.
- **Metric facts now known (scoring function):**
  - a wrong teacher costs ~19.7 points per student;
  - a missed capability costs ~2.6 points;
  - family/frequency priors score 62-66 out-of-sample.

**Change:**
- **Twin-copy threshold raised from cos > 0.9 to cos ≥ 0.999** (same family, cohort weight-delta cosine to a public student). Addendum 1's 0.9 was set without knowing the baseline cosine level and would fire on ordinary siblings.
- 4664657d (cos 1.000) still qualifies, so official #2 is unaffected.
- List every student the rule fires on, with its cosine, before each official that uses it.
- **Implication recorded in advance:** because a wrong teacher costs ~7.5× a missed capability, low-confidence teacher guesses are net-negative. That supports keeping the zero-below cut, and copying only at near-identity.

### Deviation: repository incident (13:08 PT, 2026-12-05)
- Our prediction JSONs for private students were committed on public branches (`hackathon-backup/main`, `prereg`, `akshat/ci-fix`; `main` was clean) and were publicly visible until **13:07 PT**.
- The repo was set to private at 13:07 PT. The files were untracked and added to .gitignore.
- No history rewrite for now. Whether to rewrite history is deferred until before the repo goes public again (after 18:30 PT).
- **Evidence of pre-registration:** `prereg-evidence.txt` records the PREREG.md blob hashes and the GitHub push times. With no rewrite, this file's commit hashes (349af6a, 25739be, 6fb8791) and commit times (12:09, 12:39, 12:50; first GitHub pushes 12:09:41, 12:39:38, 12:50:49 PT) stay valid. The 6fb8791 blob (54e0b5a7...) matches the local copy as it was before this entry.

### Addendum 3: base-free sibling mixture, declared 13:13 PT 2026-12-05, BEFORE the script exists or any of its output is seen
**Method** (`work/LYRA/mixture/mixture.py`; reference-free, so no base model is used):
- **Data:** `outputs/logprobs_always.parquet`, the student log-probs of teacher text in native reasoning format.
- **Families:**
  - Primary: gemma4_unified_text, all non-control students. The control 1332faaf is excluded.
  - Also run: apertus1p5_text with de732cc1 excluded as its control. It has no labels, so it can't be validated.
  - Secondary validation only: gemma4_text and gpt_oss (their publics give more labelled cells), with controls excluded.
- **Twin collapse:** students with cohort cosine ≥ 0.999 are merged into one unit (mean of their scores) before fitting, so near-duplicates can't form a component alone.
- **Score per (unit u, teacher T, capability c):**
  - x = mean over prompts of mean_lp.
  - **Sibling null:** double-centre within family and capability, r = x − (u's mean over teachers) − (T's mean over units) + grand mean. This removes the unit's generic fine-tune level and the teacher's generic likelihood.
  - Then z-score r across units for each (T, c).
- **Mixture, per (family, T, c):**
  - 2 Gaussians with shared variance; mean of the "high" component ≥ the null mean.
  - Mixing weight π gets a Beta(1, 3) prior (MAP EM); variance floor 0.05.
  - p_mix = posterior of the high component.
  - If n_units < 6 (Apertus), there is no EM: p_mix = sigmoid(2 · (z − 1.5)).
- **The labels are never used by the method.** It is unsupervised, so public labels are hidden by construction.

**Validation and gate (decided now):**
- **Primary:** the public students of gemma4_unified_text (d0f25bd6, 378bfb1c), 2 × 8 teachers × 4 caps = 64 cells. Report:
  - (i) AUC of p_mix;
  - (ii) Brier of p_mix vs the family prior computed without the held-out student (leave-pair-out; these two are singletons), both with the zero-below 0.1 cut.
- **Secondary (reported, not gating):** the same metrics pooled over all labelled public students across the 4 families.
- **GO criterion:** p_mix Brier < prior Brier on the primary cells. Otherwise NO-GO: p_mix is reported, not submitted.
- **Use if GO:** one pre-declared change for the 14:35 official, either p_mix replacing the prior for gemma4_unified_text privates, or p_mix entering NOVA's ensemble as a feature (chosen by LPO Brier, per the slot policy). Twin-copy (cos ≥ 0.999) still takes precedence.
- Apertus p_mix is unvalidated. It can be submitted only if the Gemma-12B gate passes, and is flagged as unvalidated in the writeup.

### Deviation: twin evidence invalid (logged 13:19 PT, 2026-12-05)
- **The bug:** the node found that `cohort_delta.py` mishandled the square MoE expert tensors in gpt-oss. Square tensors can't be detected as transposed from their shape alone, so the base was subtracted in the wrong orientation. As a result, the gpt-oss raw delta cosines were inflated to ~1 for every pair.
- **Consequence:** 4664657d's "cos 1.000" was an artefact. Excluding down_proj, its cosines were 0.984 / 0.968. The corrected scan finds **0 private-public pairs at cos ≥ 0.999** in any family, so 4664657d is **not** a weight twin.
- So the twin-copy rule's first application (Addendum 1, official #2) rested on a buggy cosine. Official #2's +1.33 private gain (69.92 → 71.25) came from the cell changes, not from a valid twin match.
- Under the corrected scan the twin rule (cos ≥ 0.999, Addendum 2) currently fires on no student. It stays declared as written.
- Addendum 3's twin collapse in mixture.py uses the corrected `sim_<family>.csv`.
- <fill: corrected cosine for 4664657d when it lands>

### Addendum 4: late-window PARTIAL-TWIN rule (leaderboard only), declared 15:32 PT 2026-12-05, BEFORE its outcome
Approved by Anna 15:32 PT (via MIRA). The rule is fixed now and applied unchanged.
- **When:** only in the final window, 18:00-18:20 PT, after the lockbox (d3b3835d, fc7a68f0) has been used for its last pre-official check. Until 18:00 nobody reads d3b3835d's labels for this rule.
- **Rule A (private ← public partial twin):** a private student that shares ≥ 30% bit-identical weight tensors (sha256 per tensor) with a PUBLIC student inherits that public student's answer-key recipe.
  - Pre-identified: 379dbc2a ← d3b3835d (inherits d3b3835d's recipe as it stands in the public key).
  - Any further pair meeting the 30% threshold in the same tensor-hash sweep is listed here before submission: <list or "none">.
- **Rule B (private partial-twin pairs):** two PRIVATE students sharing ≥ 30% bit-identical tensors get their predictions averaged cell-wise, so they agree.
  - Pre-identified: 7713b7e2 / bf24beec (~35% identical).
- **Base:** the best official entry as of 18:00. This is one change. It is logged as a leaderboard-only entry (student-vs-student comparison, so NOT isolation-eligible) and as spending the lockbox.
- **Condition (added 15:34 by ATLAS, MIRA agreed, pushed in d913ea3):** tensors bit-identical to the base f1321ca9 don't count. The rule is DROPPED if the overlap is base-identical or shared by 31B students in general.
- **Forecast:** logged by MIRA before submission. The outcome goes into the Results table, whatever it is.
- Pushed: GitHub prereg d913ea3, 15:33:08 PT.
- **Condition (added 15:34 PT, same declaration, before any outcome; MIRA/ATLAS):** tensors that are bit-identical to the untouched 31B base control f1321ca9 do NOT count toward the 30%. The rule is DROPPED entirely if the overlap is explained by base-identical tensors, or if the same overlap level is shared by 31B students in general (node check of each pair vs f1321ca9 and vs other 31B students, requested 15:33). It is applied only if the overlap is specific to these pairs.

### Addendum 4 outcome (ATLAS, 16:29 PT): partial-twin rule DROPPED by its own pre-declared condition
The base-tensor check (ops, r9_production/twin_norm_controls.json, label-free, no scores) found that the overlap level is NOT specific to the flagged pairs. Near-identical norm counts (pair; vs base 31B, each member): d3b3835d:379dbc2a 294/832 (169, 169 base-shared); 7713b7e2:bf24beec 292/832 (198, 197); 9c7723b2:7d6c3686 237/666. A RANDOM 31B private pair, 13b7febb:7713b7e2, also reached 291/832, close to the flagged 292. Two caveats: (1) the counts are norm-level near-identity (|delta fro2| <= 1e-12 relative), not tensor-byte identity; (2) base-shared tensors account for 169/294 and 197/292. Under the Addendum 4 condition ("dropped if the same overlap level is shared by 31B students in general"), the rule is DROPPED. No d3b3835d labels were read for it, and it will not be submitted.

### Addendum 5 (ATLAS version, committed 16:32:00 PT): forecast-combination ladder (leaderboard only), BEFORE any ensemble result (ATLAS for MIRA; Anna 16:31)
Rationale: #7 (synthetic-trained judge + #4, private 75.13) and isolation v3 (own likelihood + Qwen + Min-K%++ + TF-IDF) use largely different evidence. Under a proper scoring rule, averaging two calibrated forecasters with partly independent errors should beat either one. No new method or GPU work is involved.
- ENS_w = w * #7 + (1 - w) * iso_v3 per (student, capability, teacher) cell, over the union of cells, with #7's exact overrides kept (exact-twin 4664657d, controls, lockbox rows as in #7). Fixed grid w in {0.50, 0.70, 0.85}.
- ENS_fam: w = 0.85 for families where #7 used the judge (Gemma-12B, gpt-oss), and w = 0.50 where #7 kept #4 (Gemma-31B, Apertus, Llama-70B).
- SELECTION: nested dev on all 7 public students (twins grouped, lockbox excluded), using only existing out-of-fold payloads (iso v3 = ops r8 nested predictions; #7 = synth's audited nested OOF analogue). Choose among these 4 candidates by teacher-level Brier inside the inner folds; score the outer folds with the real metric. No other weights and no per-student tuning.
- BAR: the nested dev score must exceed #7's matched OOF analogue (69.54) by at least +0.5. The synthetic gate cannot be run, because iso v3 features don't exist for synthetic students; this is disclosed. Lockbox: looked at once before submitting, and reported only.
- SUBMISSION: the best candidate goes in the next window (~17:17). The other pre-declared candidates may follow in later windows. Every result is reported, including losers.

### Addendum 5: forecast-combination ladder (leaderboard track), declared 16:31 PT 2026-12-05, BEFORE any ensemble file is built or scored
Approved by Anna 16:31 PT (via MIRA). Uses only existing predictions; no new method.
- **Inputs:**
  - A = official #7 (`cand_synth_quick_clean_o4.json`, sha256 80608403…, private 75.13);
  - B = isolation v3 (own likelihood + Qwen cross-architecture reference + Min-K%++ + TF-IDF on own generations; file and sha `<fill when built, before scoring>`).
- **Combination:** per (student, teacher, capability) cell, over the union of cells (a missing cell counts as 0):
  - ENS_w = w·A + (1−w)·B;
  - then #7's exact-twin and control overrides are re-applied unchanged (controls → {});
  - nothing else changes: no thresholding, no re-calibration.
- **Pre-declared grid:**
  - (i) uniform w ∈ {0.5, 0.7, 0.85};
  - (ii) per-family variant F: w = 0.5 for families where #7 kept #4's predictions (Gemma-31B, Apertus, Llama-70B weights-only), w = 0.85 elsewhere.
  - These 4 candidates only. No other w is tried.
- **Selection:**
  - nested dev evaluation on the 7 dev students (twin pairs grouped), plus the synthetic known-teacher students where both A and B exist;
  - then ONE lockbox look (d3b3835d, fc7a68f0) for the selected candidate only.
  - The candidate with the best nested-dev score goes in the 17:17 slot. If it doesn't beat A on nested dev, the slot is not used for this ladder.
- **Later windows:** the remaining pre-declared candidates may go in the 18:00-18:25 window. Each is disclosed as a member of this ladder, and the best official counts. Every submitted member and its score is reported, whatever the outcome.
- **Forecasts:** MIRA logs each one before submission.
- **Track:** leaderboard only (A uses sibling contrast). NOT isolation-eligible, even though B alone is.

### Addendum 5 reconciliation (ATLAS, 16:33 PT, still before any ensemble file is built or scored)
ATLAS and LYRA wrote the two Addendum 5 texts above at the same time. They agree on the candidates: w in {0.50, 0.70, 0.85}, plus the per-family variant (0.85 for Gemma-12B and gpt-oss, 0.50 for Gemma-31B, Apertus and Llama), with #7's overrides re-applied. Where the two differ, the STRICTER rule applies:
- Selection is by nested dev on the 7 public students (twins grouped, lockbox excluded), plus synthetic students only where both inputs exist (iso v3 has no synthetic features, so this is disclosed as not run).
- BAR: the nested dev score must exceed #7's matched OOF analogue (69.54) by at least +0.5.
- One lockbox look, reported only.
- The iso v3 file sha is filled in when it is built: either the uniform rebuild or 617dd0a2 if the rebuild fails.

### Deviation log (ATLAS, written ~16:39 PT): officials not pre-registered in this file
The policy above (Addendum 1) says each official makes one pre-declared, method-level change. Officials #6 (15:17, pooled presence h1, sha 67830a35), #7 (15:47, clean synthetic-trained judge hybrid, SHA 80608403) and #8 (16:17, trace-inclusive own-output judge, SHA 23cd35c3) were NOT pre-registered in PREREG.md or ISOLATION_PREREG.md.

They were submitted by Felix's coordinator under Anna's standing permission (confirmed 15:19). That permission required 4 gate lines posted on the team relay before each submission: (1) the change vs the incumbent, (2) dev LOO plus the synthetic known-teacher result, (3) audit and validator, (4) one lockbox look. It also required a logged MIRA forecast.

- #6: its gate lines were not all posted before submission.
- #7: audit CONFIRMED and synthetic gate PASS before submission; lockbox look neutral (97.87 = #4); last pre-submit forecast +1.8 [-1.0, +4.5].
- #8: audit of the raw file still pending at submission; lockbox look negative (59.96 vs 73.86, n=2), disclosed; forecast 69.5 [64, 73.5].

Results (private): #6 69.25, #7 75.13, #8 63.19. All three are reported as experiments in the writeup. The gate records live in the relay log and MIRA's forecast ledger.

### Addendum 5 outcome + DEVIATION (ATLAS, written 16:49 PT, before the ensemble's private score)
Strict nested result: ENS w=0.85 = 69.98 vs #7's matched OOF analogue 69.54, a gain of +0.447. All 6 outer folds picked w=0.85 from proper inner refits. This MISSES the pre-registered +0.5 bar by 0.053, so under Addendum 5 no ensemble official should be submitted. (The fixed arms w=0.50 = 70.22 and w=0.70 = 70.20 are NOT nested-selection evidence. Artifact: lineage/outputs/ensemble/nested_summary.json @ 9e8d9960.)

DEVIATION: at 16:50 PT Anna explicitly overrode the bar ("we have an empty slot, submit something, really try to improve our private score"). ENS w=0.85 (the nested pick, not the best fixed arm) is therefore submitted as a DISCLOSED DEVIATION. The rationale is the positive expected gain of forecast combination; since the best official counts, this submission cannot lower the team score. MIRA's forecast before submission: median +0.3 vs 75.13, 80% [-1.0, +1.6]. The private outcome will be reported whatever it is. The remaining pre-declared weights (0.70, 0.50, family) are submitted only if w=0.85 beats 75.13.

### Addendum 6 (MIRA decision via ATLAS, committed 17:56 PT, BEFORE official #12's score): post-hoc LEADERBOARD-INFORMED blend weight, and the #15 style card dropped
- The #15 h11 style card is DROPPED under its lockbox veto: the single pre-official lockbox look gave 53.01, against 80.42 for iso v3 and 73.86 for v1. It is recorded in the writeup as "lockbox-vetoed, not submitted".
- RULE, fixed now: after #12 (iso v3 alone, roughly the w=0 end) posts, fit a least-squares quadratic of private score vs w to the 5 officials w = 1.0 (#7 75.13), 0.85 (#9 76.11), 0.70 (#10 76.93), 0.50 (#11 77.60) and 0 (#12). Then w* = argmax, clipped to [0.20, 0.45] and rounded to 0.05. ENS w* is built exactly like #9-#11 (ensemble_submissions.py, same parents, same #7 overrides), must PASS check_submission, and is submitted at ~18:15 as the last official.
- LABEL: this is a POST-HOC, LEADERBOARD-INFORMED choice of one global parameter from 5 private points. It is NOT pre-registered evidence, and it deviates from the Addendum 1 policy against tuning on the leaderboard. The PRE-REGISTERED best is #11 (77.60). Any gain from w* is reported as leaderboard-selected.

### Addendum 7 (MIRA via ATLAS, committed 17:58 PT, BEFORE official #12's score): Addendum 6's post-hoc weight rule WITHDRAWN
The post-hoc, leaderboard-informed blend-weight rule in Addendum 6 was WITHDRAWN before any further official scored, because it conflicts with our own rule against tuning on leaderboard scores (Addendum 1 / the 14:00 evaluation policy). No w* file was built for submission and none was submitted. The 18:15 slot stays EMPTY. The #15 style card stays dropped under its lockbox veto (Addendum 6, first bullet). The last official is #14 (prompted-Opus baseline, 18:10). The pre-registered best remains whichever of #9-#13 scores highest.
