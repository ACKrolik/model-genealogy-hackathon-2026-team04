AI-assisted draft, not yet reviewed by Felix. Drafted by Codex for Felix Krueckel.

## 3. Synthetic students and regular-track transfer

Instead of adding another hand-built detector, choose teachers by skill and fine-tune open checkpoints on their answers. We know exactly which teachers contributed and keep copies of a recipe on the same side of a split. A detector trained on **24 synthetic Gemma-12B students** was blended at 80% with regular-track #4 for eligible students. The held-out dev estimate used a separate nested replay, not deployed public rows. Across held-out prompts and recipes, per-teacher, per-skill ranking AUC rose **0.551 to 0.859** against a family-frequency prior. The replayed #7 submission scored **75.13 private versus 72.91 for #4**. Blending #7 with isolation v3 scored **76.11, 76.93 and 77.60 private** at 15%, 30% and 50% isolation weight. None is an isolation entry.
