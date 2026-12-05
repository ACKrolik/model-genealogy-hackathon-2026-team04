# Method 3: reference-free witness (SCOUT-style PoS profiles)

Owner: LYRA (laptop). Status: written, tested on synthetic data only. **Not yet run on real outputs.**

## What it does
1. `gen_students.py` greedy-generates each student's answers to `data/probes.jsonl` with vLLM, using the student's own chat template and max_tokens 512. It runs one model per process and writes `data/student_outputs/<name>.jsonl` {id, category, prompt, response, raw}.
   `response` has the reasoning stripped (`<think>` blocks and the gpt-oss harmony analysis channel); `raw` keeps the full text.
2. `scout_pos.py` (CPU only) does the scoring:
   - It PoS-tags teacher and student responses with spaCy and builds 3-5-gram profiles for each (teacher, category).
   - It drops n-grams common to all teachers: those every teacher uses, unless the max/min frequency ratio is at least 2.
   - It scores each student's outputs against each teacher profile using the mean per-n-gram log-ratio, then z-scores across teachers for each (student, category).
   - Output: `outputs/scout_features.csv` with columns student, teacher, category (reasoning/math/IF/agentic/all), scout_z, scout_delta_z, scout_raw, n_ngrams.
   - `scout_delta_z` = z of (student minus its base/control), filled in when the base's outputs also exist. Generate the controls 1332faaf / f1321ca9 and openai/gpt-oss-20b too; this removes the family's own style.
   - The roster comes from `genealogy.models.CHALLENGE_TEACHER_NAMES` (8 teachers, no llama405). If that import fails, it falls back to config minus llama405.
   - With `data/public_key.json` present, it prints a public top-1 check.

Cite: SCOUT (Jang et al. 2026, arXiv 2609.32749) and Who Taught You That? (Wadhwa et al. 2025, arXiv 2502.06659). This is a simplified PoS-n-gram variant, not a reimplementation of SCOUT's exact normalization.

## Install on the node
Copy `gen_students.py` and `scout_pos.py` into `~/model-genealogy/lineage/src/`, next to `common.py`.
Neither script calls the submission server or OpenRouter.

```sh
cd ~/model-genealogy/lineage/src && source ~/.genealogy.env
W="uv run --locked --with pyyaml,pandas,pyarrow,scikit-learn,requests,tqdm,datasets"
```

### Step 1: student generations (GPU, one model per process)
vLLM may not be in the starter's lock. Try `--with vllm` first:
```sh
G="$W --with vllm"
# public students + controls + gpt-oss base first (needed for scout_delta_z and the public check)
for m in 1332faaf f1321ca9 openai/gpt-oss-20b d0f25bd6 378bfb1c fc7a68f0 d3b3835d 5ea7dcfd 397bf05a; do
  CUDA_VISIBLE_DEVICES=<your GPU> $G python gen_students.py $m; done
# private (weights-only students are skipped automatically)
for m in $($W python -c "import yaml;print(' '.join(s['name'] for s in yaml.safe_load(open('../config.yaml'))['students']['private'] if not s.get('weights_only')))"); do
  CUDA_VISIBLE_DEVICES=<your GPU> $G python gen_students.py $m; done
```
Notes:
- If `--with vllm` fights the locked torch, use a separate env instead. gen_students.py only needs vllm + pyyaml:
  `uv venv ~/vllm-env && VIRTUAL_ENV=~/vllm-env uv pip install vllm pyyaml && ~/vllm-env/bin/python gen_students.py <name>`.
- A 12B model fits on 1 H100. For a 31B (~62 GB bf16), use 1 GPU with headroom, or `CUDA_VISIBLE_DEVICES=a,b`; tensor parallel defaults to the number of visible GPUs, or set `TP=n`.
- If one base model is set for many students, add it, e.g. `gen_students.py swiss-ai/Apertus-v1.5-8B-base`. Output names get `/` replaced with `__`. That base has no chat template, so the script falls back to "User:/Assistant:" prompts; prefer the instruct `swiss-ai/Apertus-v1.5-8B` as the reference.
- About 200 prompts x 512 tokens per model: roughly 1-3 min per model once loaded. Loading dominates.
- Check the printed "empty responses" count for gpt-oss. If it's high, the harmony stripping missed a format; inspect `raw`.

### Step 2: PoS features (CPU, no GPU)
```sh
S="$W --with spacy,https://github.com/explosion/spacy-models/releases/download/en_core_web_sm-3.8.0/en_core_web_sm-3.8.0-py3-none-any.whl"
$S python scout_pos.py            # -> ../outputs/scout_features.csv, and prints the public top-1 check
```
If the model wheel version doesn't match the installed spaCy, pin it: `--with "spacy>=3.8,<3.9",<wheel>`.
Tags are cached in `outputs/scout_tags/`. Re-runs after new student outputs only tag the new files.
Knobs: `--keep-ratio` (common-n-gram filter), `--min-count`, `--nmin/--nmax`, `--alpha`.

## Using it in fit.py
Join on (student, teacher, category). Use `scout_delta_z` where it's not NaN, else `scout_z`. Expect it to be weaker than likelihood lift on teacher identity. Its value is that it needs no base checkpoint, which suits Apertus. It also says something per capability, since profiles are built per category.

## Synthetic test (laptop)
`test_synth.sh` builds 3 synthetic teacher styles, a neutral base and 3 students (two single-teacher, one mixed per category), then runs scout_pos.py. Result: see the bottom of this file.

### Synthetic results (2026-12-05, spaCy 3.8.18 / en_core_web_sm 3.8.0)
Run it with `PY=<python with spacy> ./test_synth.sh [easy|hard]`.
- **easy:** teachers are pure styles; students are 60% neutral base + 40% teacher. Public top-1 = 10/10 (chance 0.33).
- **hard:** teachers are 70% shared neutral + 30% own style; students are 80-85% base. The common-n-gram filter drops 37-48 n-grams per category.
  - `scout_delta_z` top-1 = 10/10.
  - Plain `scout_z` misses stuA/IF: it is pulled toward the teacher closest to the base's own style.
  - So generate the controls/bases and prefer `scout_delta_z`.
- Caveat: synthetic styles are far more separable than real teachers. The real test is the public top-1 line printed on the node.

## 14:05 update: isolation mode + paper_b generations (eligible for the "checkpoints in isolation" award)
```sh
$S python scout_pos.py --gen-dir ../outputs/paper_b/gen --isolation      # -> ../outputs/scout_iso_features.csv
```
- `--gen-dir` reads the node's existing plain generations `outputs/paper_b/gen/<model>.jsonl` (rows with cond=='none'; answer only, or `--include-reasoning`). Models missing there are taken from `data/student_outputs/` (gen_students.py output).
- `--isolation`: no base/control delta. `scout_z` = z across teachers within the student (the teacher-pool weights come from teacher texts only, no other students), plus `scout_xcap_z` = within-student cross-capability contrast. Rows carry `isolation=True`.
- Synthetic (hard fixture): isolation top-1 9/10 vs 10/10 for the base-delta version.
