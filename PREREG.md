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
- (none yet)
