AI-assisted draft, not yet reviewed by Felix. Drafted by Codex for Felix Krueckel.

## 6b. Private benchmark and hedging check

We froze predictions before scoring; only the referee could score the real lockbox. The team benchmark measures squared probability error and teacher ranking, and compares forecasts with their own cohort averages, shuffled student assignments, and thresholded probabilities. On seven public real dev students, #7 scored **73.06 versus 63.68 flattened** (+9.37, in-sample diagnostic, API log 11); #4 had **+17.57** over flat (log 9). Student-specific forecasts helped #7 on this split, but we cannot infer what caused its private gain. The benchmark does not reproduce the organiser score.
