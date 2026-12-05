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

