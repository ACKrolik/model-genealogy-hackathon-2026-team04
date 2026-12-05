# NOVA, workstream A: score_likelihood.py + make_submission.py

Drop-in for `lineage/src/`: copy `src/common.py`, `src/score_likelihood.py` and `src/make_submission.py` over the
tarball's src. The old score_lift.py, fit.py and submit.py can stay, but nothing uses them.

```sh
W="uv run --locked --with pyyaml,pandas,pyarrow,scikit-learn"
cd ~/model-genealogy/lineage/src
APB="--base apertus1p5_text=swiss-ai/Apertus-v1.5-8B-base"     # or edit config.yaml bases:
$W python score_likelihood.py $APB openai/gpt-oss-20b 1332faaf f1321ca9 5ea7dcfd 397bf05a d0f25bd6 378bfb1c fc7a68f0 d3b3835d
$W python score_likelihood.py $APB --table              # lift table, no GPU
$W python make_submission.py $APB --no-submit           # LOSO metrics + JSON only
$W python make_submission.py $APB                       # + dry run on the public students, logged to results.md
$W python score_likelihood.py $APB --all                # the rest (skips what's already scored)
# OFFICIAL, only with Anna's explicit OK:
$W python make_submission.py $APB --official --approved-by Anna
```
Run the scorers one model per process, or use `--all` (it loads models one at a time). Use `CUDA_VISIBLE_DEVICES` per the GPU board.
Use `--method prior` to get a prior-only submission before any scores exist.

Laptop test: fake lifts with all 43 students went end to end (LOSO, tokens, prior fill, controls={}, 43 students in the JSON).
NOT tested: hf/vllm scoring on a GPU, and the server calls.

## Task G: ensemble + LOSO ablation (12:0x)
```sh
$W python make_submission.py $APB --no-submit \
   --features ../outputs/cohort/cohort_features.csv ../outputs/scout_features.csv ../outputs/gda_features.csv
```
With no `--features`, it uses those default paths if the files exist. The script prints this table and saves it to `outputs/ablation_loso.csv`:
```
LOSO ablation over 7 labelled public students (cells: AUC / Brier; Brier after zeroing p<0.1)
  set                    reasoning            math              IF         agentic  mean Brier
  prior              0.773 / 0.075   0.934 / 0.066   0.868 / 0.094   0.867 / 0.062      0.0741
  lift               0.845 / 0.072   0.975 / 0.052   0.962 / 0.045   0.973 / 0.026      0.0485
  lift+cohort        ...
  -> using feature set 'lift+cohort' (lowest LOSO mean Brier)
```
(These numbers are SYNTHETIC: `make_synth_features.py` plants a strong cohort signal, a medium gda signal and pure-noise scout.)
- Rows are the union of lift rows and feature rows, so students with weights only get a model prediction from cohort/gda (source "... (no lift)").
- With no lift scores at all, the sets become prior / prior+cohort / ...
- `--feature-set lift+gda` forces a choice. The output file names carry the set name.
- The LOSO prior is re-fit without the held-out student, so selection never sees the held-out labels.

## Task I (12:1x): leave-pair-out, prior floor, clean rule, amounts off by default
- Validation is now **leave-pair-out**: `--twins 5ea7dcfd+397bf05a,fc7a68f0+d3b3835d` (the default) holds each twin pair out together; `--twins ''` gives plain LOSO.
- `--prior-floor 0.03` (the default) gives (teacher, cap) cells with no public positive a floor. The ablation runs with floor 0 and with the floor, prints both tables, and keeps the floor only if its best mean Brier is lower.
- `--clean-from ../outputs/cohort/tensor_stats.csv [--clean-ratio 0.05]`: a private student whose rel delta (||delta||/||base|| over the 'delta' tensors) is below ratio x its family median, or whose frac_changed is 0, gets `{}`. It prints a per-student table.
- `--amounts` now defaults to `none`. Use `--amounts confident` to turn the token amounts on.

## Weights-only students (12:0x)
```sh
$W python make_local_dir.py fe289b95 <family base repo or dir> /data/local/fe289b95    # base: see cohort family_inference.csv
$W python score_likelihood.py --local-dir fe289b95=/data/local/fe289b95 fe289b95
```
The dir holds the base's config, tokenizer and generation files plus symlinks to the student's safetensors. It writes an index from the shard headers when the student ships none, and never uses the base's index.
