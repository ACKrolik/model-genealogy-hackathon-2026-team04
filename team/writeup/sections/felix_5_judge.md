AI-assisted draft, not yet reviewed by Felix. Drafted by Codex for Felix Krueckel.

## 5. Answers-only learned judge

We trained one logistic judge on 24 synthetic Gemma-12B students and read 40 answers per target. Official #8 scored **63.19 private**, below isolation v1 at 70.77. Prompted Opus scored **62.37 on seven held-out real dev students** (pre-benchmark replay, `judge/PROGRESS_b1.log`, 15:58 PT). With 3 to 124 synthetic training students from outside the hackathon families, ranking AUC grew **0.452 to 0.688 on 33 recipe-held-out synthetic students**, versus **0.461 to 0.529 on seven held-out real dev students** (unaudited). The last step also changed student sizes, so this is not an isolated scaling law.

Figure: [training-count transfer](../figures/plot-fixed-transfer.png)
