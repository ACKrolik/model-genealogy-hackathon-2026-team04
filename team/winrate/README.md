# Per-prompt teacher win rate (after Rawat et al., arXiv 2607.09692), LYRA
Reference-free by default: the baseline is the leave-self-out sibling median, so no base model is used. The paper's version, `--baseline base`, subtracts the student's base model instead.

```sh
cd ~/model-genealogy/lineage/src
uv run --locked --with pyyaml,pandas,pyarrow,scikit-learn python winrate.py            # -> ../outputs/winrate_features.csv
uv run --locked --with pyyaml,pandas,pyarrow,scikit-learn python winrate.py --baseline base --out ../outputs/winrate_base.csv
# join: python make_submission.py ... --features ../outputs/winrate_features.csv
```
- Input: `../outputs/logprobs_always.parquet`, per (model, teacher, probe id, category).
- Output columns: student, family, teacher, category (4 caps + "all"), n, wins, wr, wr_logp (−log10 exact binomial p vs 1/8), margin.
- Only probes where all 8 teachers are scored are used.
- Skipped: controls; students with family unknown (weights-only, until config gives them a family); students with < 2 scored siblings.
- It prints a public validation: AUC of wr/margin/wr_logp, per-family AUC, and top-1 by win rate vs "always large".

## Synthetic test (50 probes/category, generic shift 0.2 ± 0.05, per-(teacher, probe) difficulty sd 0.3, noise 0.04)
| true-teacher effect | AUC wr / margin | top-1 by wr vs always-large (of 25) |
|---|---|---|
| 0.05 | 1.00 / 1.00 | 25 vs 14 |
| 0.02 | 0.85 / 0.95 | 17 vs 14 |
| 0 (null) | 0.44 / 0.46 | 3 vs 14 |

`margin` is the stronger feature at weak signal: it keeps the size of the lead, while wr only counts wins.
