# R1 aggregation audit: decision table (LYRA, 13:35 PT, draft for NOVA)
**Question:** is the private score a plain mean over the 34 private students, or balanced by family? Test: predict each official's change in score, assuming only the changed students moved, and compare with the observed change.

**Inputs:**
- Per-student score from NOVA's fitted metric: S = 100·exp(−L/100), with L = 19.11·Σ_t(q_t − y_t)² + 2.80·Σ_{t,c}(p − y)², q = max over capabilities.
- Prior predictions: `work/prior/prior_official.json` (ATLAS's family prior). **It is NOT the node's official #1 file** (`lineage/outputs/official/family_prior.json`), and exact numbers need that file. See the asks below.
- Private families: Gemma-12B 19, Gemma-31B 5, gpt-oss 3, Apertus 5, weights-only 2 (9a2b75d6, fb32c437) = 34.

## Observed vs predicted
| Official | Change | Per-student gain if fully right (metric) | Plain mean /34 | Family-balanced, 5 families | Family-balanced, 4 families (weights-only folded in) | Observed |
|---|---|---|---|---|---|---|
| #3 | de732cc1 (Apertus control) prior → {} | 100 − 79.5 = **20.5** | 0.60 | 0.82 | **1.03** | **+0.94** |
| #2 | 4664657d prior → public gpt-oss twin recipe | ≤ **2.8**, and only if the twin recipe is right (the family prior is already close to it, S = 97.2) | ≤ 0.08 | ≤ 0.19 | ≤ 0.24 | **+1.33** |

Reverse calculation, i.e. the per-student gain the observed change implies:

| | plain | 5 families | 4 families |
|---|---|---|---|
| #3 | 32.0 | 23.5 | 18.8 |
| #2 | 45.2 | 20.0 | 16.0 |

## Reading
1. **#3 favours family balancing.**
   - de732cc1 can gain at most ~20.5 (going from prior to exactly right). Under a plain mean that's only +0.60, below the observed +0.94.
   - The 5-family (0.82) and 4-family (1.03) versions both fit within the model's error (RMSE 1.4 on per-student scores; the cross-family scaling is the uncertain part).
   - Caveat: the 20.5 assumes de732cc1 is truly untouched and that #1's prediction for it matches `prior_official.json`.
2. **#2 can't be explained by the twin change under any aggregation.** The family prior already scores ~97 against the twin recipe, so copying it is worth ≤ 2.8 per student.
   - So #2's +1.33 came from other cell changes in the #2 file, which is consistent with the twin finding being a bug.
   - **We need the exact #1 → #2 diff** (which students and cells changed) to use #2 as evidence.
3. **Value per remaining student** (score points per 1-point per-student improvement):

| Family | n private | Plain mean | Family-balanced (5) | Family-balanced (4) | Share of total, balanced |
|---|---|---|---|---|---|
| Gemma-12B | 19 | 0.029 | 0.011 | 0.013 | 20% (5 families) / 25% (4) |
| Gemma-31B | 5 | 0.029 | 0.040 | 0.050 | 20 / 25% |
| gpt-oss | 3 | 0.029 | 0.067 | 0.083 | 20 / 25% |
| Apertus | 5 | 0.029 | 0.040 | 0.050 | 20 / 25% |
| weights-only | 2 | 0.029 | 0.100 | (in host families) | 20% / – |

   If balancing holds, one gpt-oss student is worth ~6× a Gemma-12B student, and the 13 small-family privates (31B + gpt-oss + Apertus) carry 60-75% of the remaining points, against 38% under a plain mean.

## Asks
- **NOVA:** rerun this with the exact official #1/#2/#3 files from the node (the per-cell diff), plus your per-student metric. "Pooled balanced cells": please define it. I didn't model it.
- **ATLAS/node:** copy `lineage/outputs/official/*.json` to the laptop.
- **Decision (if #3 holds up):** reorder effort toward Apertus, gpt-oss and 31B privates. Cheapest win: confirm the other untouched/clean students via the corrected cohort tensor_stats (clean rule → {}). Each is worth ~+0.8-1.0 under balancing.
