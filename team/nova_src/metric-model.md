# Fitted scoring rule: NOVA, 13:15 PT (raw notes)

Data: 36 per-student scores from the probes_v2 F1-F4 dry runs (ATLAS 12:58). Held-out check: X0-X6 overall public scores. Scripts: work/nova/metric/fit_metric.py, check_x.py, metric_fit.json.

## Best fit (RMSE 1.42 points, worst residual 6.3)

    score_student = 100 * exp( -L / 100 )
    L = 19.11 * sum_t (q_t - y_t)^2            q_t = max over capabilities of p_tc;  y_t = teacher used for ANY capability
      +  2.80 * sum_{t,c} (p_tc - y_tc)^2      all 32 cells (8 teachers x 4 capabilities)
      +  0.29 * (# true cells given as a probability instead of an amount)
      +  0.31 * sum over amount cells |log(mean / true tokens)|

- Teacher-wide entries count as p on all 4 capabilities. An amount cell counts as p = 1.
- Losses aren't normalised by the student's number of teachers; the exp saturates instead. One fully wrong teacher costs ~19.7, seven wrong teachers ~82, not 7 x 19.7.
- Alternatives tried, all worse:

| q_t aggregate | link | RMSE |
|---|---|---|
| max | linear | 5.6 |
| max | x/(1+x) | 2.0 |
| max | min(x, 1) | 3.0 |
| mean | best link | 6.6 |
| 1-prod | best link | 5.6 |

## Held-out check (X0-X6 overall public scores)

| probe | observed | predicted |
|---|---|---|
| X0 identity | 66.40 | 70.05 |
| X1 zero<0.1 | 65.74 | 69.67 |
| X2 sharpen r3 | 60.06 | 62.42 |
| X3 sharpen r10 | 46.26 | 45.54 |
| X4 thresh 0.15 | 41.09 | 33.76 |
| X5 thresh 0.30 | 49.22 | 54.79 |
| X6 sharpen r3 + controls {} | 65.32 | 71.43 |

The ordering is right except X6, and the error is +-4-7 points on new probe types. Treat it as directional, not exact.

## What it implies
- Brier-like: calibrated probabilities, no sharpening, no thresholds. `--zero-below` default is now 0.
- Teacher presence dominates (19.1 vs 2.8 per cell). Under the fitted rule, the expected-loss-optimal cell for each teacher's top capability is pulled toward the teacher-presence probability:

      p_top = (19.1 * pi_t + 2.8 * p_top) / 21.9,   pi_t = 1 - prod_c (1 - p_tc);  other cells stay calibrated

  This is `--teacher-mode metric`. Verify it with `--lpo-dry-run` against `cap` before using it in an official (one change at a time).
- Amounts: they help ~0.29 per true cell only if the cell is certain (an amount = p 1) and the tokens are within a factor of ~2.5 (0.31 per unit |log error|). Leave them off except for near-certain cells.
- Controls / clean students: uniform p on all 32 cells costs ~220 p^2 (0.03 -> 0.2, 0.1 -> 2.2, 0.3 -> 19.8). Keep the clean rule and the {} controls.

## UPDATE 13:35: the split score is POOLED, not a mean of per-student scores
The node dump (felix-repo dryruns/, 27 probes with request + public score) shows:
- Per-student scores depend on WHICH students are submitted together. d3b3835d with {} scores 50 alone, 47.3 next to a control, 71.8 among all 9. So per-student numbers are derived from set-level statistics, and the per-student exp model above is the wrong objective.
- The guide: "An all-zero submission scores 50 on each challenge split". p00 = 50.0; all cells 0.5 = 48.8; positives 0.9 / negatives 0.1 = 97.5.
- Best pooled fit (fit_split2.py): score = 100*(1 - [0.297*Tpos + 0.224*Tneg + 0.204*Cpos + 1.311*Cneg]), means of squared errors pooled over the split, q_t = max over caps. RMSE 2.5, max 5.8 on 27 probes. NOT exact. Per pooled unit (public: 17 true / 55 false teachers, 27 true / 261 false cells), a true teacher weighs ~4.3x a false one and a true cell ~1.5x a false one.
- Implication: raise teacher-presence probabilities above calibrated, p* = R*pi/(R*pi + 1 - pi). That's `--teacher-mode pooled` (R_T 4.3 on each teacher's top cell, R_C 1.5 on cells). Only use it if `--lpo-dry-run` (the REAL metric on out-of-sample public predictions) beats `cap`.
