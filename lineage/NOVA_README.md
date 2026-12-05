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
