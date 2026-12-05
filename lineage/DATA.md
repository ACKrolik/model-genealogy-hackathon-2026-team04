# Data layout and formats (lineage/)

Everything under `data/teacher_outputs*/`, `data/student_outputs/`, `outputs/` is git-ignored. Weights and keys never go in the repo.
Models are read from caches, never downloaded into the repo:
- students: `$HF_HUB_CACHE=/var/cache/genealogy-hackathon/hub` (read-only; cached revisions can differ from starter pins, `common.model_path` resolves the cached snapshot)
- bases: `~/hf-cache`
- weights-only students (Llama-3.x 70B): `~/wo-models/<name>/`, built by `src/weights_only.py`

## Inputs
| Path | Format | Written by |
|---|---|---|
| `data/probes.jsonl` | `{id, category, prompt}`; 200 rows, 50 per category (reasoning, math, IF, agentic); id like `reasoning-000` | `src/probes.py` |
| `data/teacher_outputs/<teacher>.jsonl` | `{id, category, prompt, reasoning, response}`; one file per teacher (8), 200 rows each, teacher = file stem; failed rows have `response` starting `<<ERROR` | `src/gen_teachers.py`, `src/regen_missing.py` |
| `data/teacher_outputs_v1/` | older snapshot of the above, kept for reference | |
| `data/public_key.json` | `{"henryac/<id>": {"ground_truth": {cap: {teacher: 0/1}}, "token_ground_truth": {cap: {teacher: M tokens}}}}`; note it still lists `llama405` | organizers (HF `answer_key.json`) |

## Outputs
| Path | Format | Written by |
|---|---|---|
| `outputs/logprobs.parquet` | `[model, teacher, id, category, mean_lp, n_tok]`; mean log-prob per completion token of the teacher text (reasoning + response, max 512 tok) under `model`, using `model`'s chat template. `model` = student short name or base path | `src/score_lift.py <name> [--backend hf\|vllm] [--tp N]`; `SCORE_OUT=` overrides path |
| `outputs/sprint/dry_runs.jsonl` | `{tag, time (UTC), public_score, per_student}` | sprint pipeline |
| `outputs/official/<tag>.{json,idempotency_key,result.json}` | submission payload, its idempotency key, server result `{public, private, key}` | `src/submit.py --official` |

## Running scoring
Main scorer: `src/score_likelihood.py` (`score_lift.py` is the legacy tarball version). From `lineage/src`:
- HF backend (default, starter env): `uv run --locked --with pyyaml,pandas,pyarrow,scikit-learn python score_likelihood.py --reasoning always <name>`.
  Set `USE_HUB_KERNELS=NO` (the hub-kernel download hits the read-only cache).
- vLLM backend (optional speed-up for big runs; ~2 min startup, so HF is faster for small runs). vLLM is not in the
  starter env: `PATH=~/vllm-venv311/bin:$PATH ~/vllm-venv311/bin/python score_likelihood.py --backend vllm [--tp 4] ...`.
  vLLM matched HF on Gemma4 (corr 0.9999). `~/vllm-venv311` = vllm 0.34.0 on uv-managed Python 3.11 (+ninja);
  rebuild: `uv venv ~/vllm-venv311 --python /opt/genealogy-hackathon/python/cpython-3.11.13-linux-x86_64-gnu/bin/python3.11
  && VIRTUAL_ENV=~/vllm-venv311 uv pip install vllm pandas pyarrow pyyaml scikit-learn ninja`. Do not use the system
  Python 3.12: it has no Python.h, so Triton's compile step fails.
- Weights-only students (Llama-3.x 70B): build dirs once with `uv run --locked --with pyyaml python weights_only.py`
  (-> `~/wo-models/<name>`), then `score_likelihood.py --local-dir NAME=$HOME/wo-models/NAME ... NAME`
  (vLLM `--tp 4`, or HF over several GPUs: `run_wo_lift.sh`).
