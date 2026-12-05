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
- HF backend: `uv run --locked --with pyyaml,pandas,pyarrow python src/score_lift.py <name>` (starter env).
- vLLM backend: `PATH=~/vllm-venv311/bin:$PATH ~/vllm-venv311/bin/python src/score_lift.py <name> --backend vllm [--tp 4]`.
  Matches HF (corr 0.9999 on Gemma4). 70B weights-only need `--tp 4`. `~/vllm-venv` (py3.12) is broken: no Python.h.
