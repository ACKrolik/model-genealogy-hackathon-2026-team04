# Team 04: Model Genealogy Hackathon 2026

**Write-up:** [WRITEUP.md](WRITEUP.md) · **Manifest:** [MANIFEST.md](MANIFEST.md) · **Official results:** [results.md](results.md) · **Pre-registration:** [PREREG.md](PREREG.md), [ISOLATION_PREREG.md](ISOLATION_PREREG.md) (evidence: [prereg-evidence.txt](prereg-evidence.txt)) · License: MIT (starter files keep their original terms).

## How to reproduce

### What you can and cannot replay
- **You can replay:**
  - the environment;
  - every script;
  - validating each official prediction file (`team/officials/*.json`, sha256 in results.md);
  - regenerating every WRITEUP figure.
- **You cannot replay:**
  - **Private scores.** These come from the organizers' server, and each official used a team slot.
  - **Node-only data.** Teacher outputs from OpenRouter, student generations and log-prob tables total ~100 GB. They are not committed, because of dataset licenses (Hermes/GSM8K/IFEval/ARC prompts) and size.
  - **Student weights** (organizer Hugging Face repos, pinned in `src/genealogy/models.py`).
  - Regenerating teacher text needs `OPENROUTER_API_KEY`, and is not bit-identical (OpenRouter routes temp 0 across providers).

### Environment
```sh
uv sync --locked --python 3.11                  # starter lockfile; extra packages per step via --with (lock never changed)
uv run --locked python -m unittest discover -s tests
```
Secrets (`TEAM_API_KEY`, `OPENROUTER_API_KEY`) live in `~/.genealogy.env` on the node and are never committed.

### Run order (team node, 8x H100; `W="uv run --locked --with pyyaml,pandas,pyarrow,scikit-learn,scipy,requests,tqdm,datasets"`)
| step | command (from `lineage/src`) | output | approx. cost |
|---|---|---|---|
| 1 roster + pinned revisions | `$W python sync_starter.py` | `../config.yaml` | seconds |
| 2 probe prompts | `$W python probes.py && $W python probes_bench.py` | `../data/probes*.jsonl` (git-ignored) | seconds |
| 3 teacher outputs (OpenRouter, temp 0) | `$W python gen_teachers.py && $W python gen_teachers_bench.py` | `../data/teacher_outputs*/` (git-ignored) | <$ total> |
| 4 teacher-text likelihood under each student | `$W python score_likelihood.py --reasoning always --max-tokens 1024 --all` | `../outputs/logprobs_always.parquet` | <GPU-h> |
| 5 student generations | `$W --with vllm python ../../team/scout/gen_think.py <student> --prompts-from <teacher jsonl…>` | `../outputs/gen_think/` | ~7.5 min/model/GPU |
| 6 officials | see the table below | `team/officials/*.json` | |
| 7 validate (before every official) | `$W python ../tools/check_submission.py <file.json>` | PASS/FAIL | seconds |
| 8 figures | `cd team/writeup && uv run --locked --with matplotlib,numpy,pandas python make_writeup_figs.py` | `team/writeup/figs/*.png` | seconds |

### Officials #1-#13 (exact commands and reconstructions: [team/officials/COMMANDS.md](team/officials/COMMANDS.md))
**Best: #11, private 77.60** (leaderboard). **In-isolation award entry: #12, private 75.69** (base-model-free; supersedes #5, 70.77). Full table with scores: [results.md](results.md).

| # | file (team/officials/) | produced by |
|---|---|---|
| 1 | family_prior.json | `team/baseline/make_prior_submission.py` (original flags not recovered) |
| 2 | family_prior_twin4664_only.json | #1 + one-student recipe copy; byte-exact replay `python reproduce_node_edits.py` |
| 3 | twin4664_ctrl_de73.json | #2 + de732cc1 → {}; byte-exact replay `reproduce_node_edits.py` |
| 4 | o4_liftcc_reffree.json | sibling-contrast lift (`team/nova_src/make_submission.py`; original flags not recovered) |
| 5 | candidate_isolation_v1_rawz.json | isolation v1; byte-exact replay `reproduce_node_edits.py` |
| 6 | cand_h1_presence_twinprotect.json | #4 + pooled presence + exact-twin rule; byte-exact replay `reproduce_node_edits.py` |
| 7 | cand_synth_quick_clean_o4.json | synthetic learned judge, `team/synth/outputs/synth/build_candidate_clean.py --tag quick` ([REPRODUCE_07](team/officials/REPRODUCE_07.md)) |
| 8 | cand_judge_gemma_raw.json | own-answer judge, `python reproduce_08.py <out.json>` ([REPRODUCE_08](team/officials/REPRODUCE_08.md)) |
| 9 | cand_ens_w085.json | 0.85·#7 + 0.15·isolation v3, `team/node_ops/ensemble.py` ([REPRODUCE_09](team/officials/REPRODUCE_09.md)) |
| 10 | cand_ens_w070.json | 0.70·#7 + 0.30·isolation v3, same producer as #9 (`team/node_ops/ensemble.py`) |
| 11 | cand_ens_w050.json | 0.50·#7 + 0.50·isolation v3 per cell (ensemble ladder, PREREG Addendum 5) (`team/node_ops/ensemble.py` family; see COMMANDS.md) |
| 12 | cand_iso_v3_uniform.json | isolation v3 uniform: base-model-free, per-student signals only (ISOLATION_PREREG) (`team/node_ops/ensemble.py` family; see COMMANDS.md) |
| 13 | cand_ens_family.json | family ensemble (ensemble ladder, PREREG Addendum 5) (`team/node_ops/ensemble.py` family; see COMMANDS.md) |

Method folders (each README has its command): `team/fingerprint/` (shared-mistake + format, isolation), `team/isolation/`, `team/scout/`, `team/tfidf/`, `team/gda/`, `team/cohort/`, `team/mixture/`, `team/winrate/`, `team/selfref/`, `team/layernorms/`.

### 5-minute clean-clone check
```sh
git clone <repo> /tmp/t04 && cd /tmp/t04
uv sync --locked --python 3.11 && uv run --locked python -m unittest discover -s tests
uv run --locked ruff check . && uv run --locked ty check --error-on-warning
for f in team/officials/*.json; do case $f in *.result.json) continue;; esac
  uv run --locked --with pyyaml python lineage/tools/check_submission.py $f --config lineage/config.yaml | tail -1; done
cd team/writeup && uv run --locked --with matplotlib,numpy,pandas python make_writeup_figs.py
```

---

# Model genealogy starter

Workspace for the Constellation Model Genealogy Hackathon. Use
[WRITEUP.md](WRITEUP.md) to record your method and results.

## Quick start

`PUBLIC_MODELS` and `PRIVATE_MODELS` list student metadata, and `STUDENT_MODELS`
looks it up by ID. Each entry lists its allowed teacher IDs and pins a Hugging
Face checkpoint revision. Check the [live challenge manifest](https://llmgenealogy.com/v1/challenge)
for the official roster, allowed teachers, and submission deadline.

| Teacher ID | Model |
| --- | --- |
| `large` | Mistral Large 4 |
| `beam` | Beam |
| `inkling` | Inkling 2 Small |
| `muse` | Muse Spark Open |
| `ergo` | Ergo |
| `maverick` | Llama 4 Maverick |
| `large3` | Mistral Large 3 |
| `nemotron` | NVIDIA Nemotron 3 Ultra |

Public `answer_key.json` files are available on each public checkpoint's
Hugging Face `main` branch.

On your assigned node, install the locked environment and list the checkpoints.

```sh
uv sync --locked --python 3.11
uv run --locked chat.py --list
```

Use `uv run --locked chat.py <student-id>` to chat with an inference-ready
checkpoint. Entries marked `weights only` are available for direct weight
analysis and require your own loader for inference.

Set `TEAM_API_KEY` to your team's key in your environment and run the example.
It loads one pinned public checkpoint, asks it which model it identifies as,
and submits a dry run with a reasoning guess for its chosen teacher.

```sh
export GENEALOGY_SERVER_URL=https://llmgenealogy.com
uv run --locked example.py
```

```python
from genealogy import PRIVATE_MODELS, PUBLIC_MODELS, AmountPrediction, DistillationPrediction

prediction = DistillationPrediction({student.id: {} for student in PUBLIC_MODELS})
student = PUBLIC_MODELS[0]
teacher_a, teacher_b = student.possible_teachers[:2]
prediction.predictions[student.id]["reasoning"] = {
    teacher_a: 0.8,
    teacher_b: AmountPrediction(mean=12.0, variance=4.0),
}
preview = prediction.submit()
print(preview.public_score, preview.public_student_scores)

prediction.predictions.update({student.id: {} for student in PRIVATE_MODELS})
official = prediction.submit(dry_run=False)
print(official.public_score, official.private_score)
```

For a teacher-wide guess, set `prediction.predictions[student.id][teacher_id] = 1.0`
to fill all four capabilities for that teacher. You can use any probability from
0 to 1. A capability-specific forecast overrides the teacher-wide guess for
that capability. Token estimates go under a capability.

Use `reasoning`, `math`, `IF`, or `agentic` for capabilities. A cell can be a
probability from 0 to 1 or an `AmountPrediction` with a mean in millions of
tokens and an optional variance in squared millions of tokens. Omitted cells
default to zero. Dry runs accept any subset of public students, including a
single student, and return scores for that subset without using a submission slot. Official entries
require every student, and an empty object is valid for any student. A cooldown
response raises `HTTPError` with status 429 and a `Retry-After` header. To retry
an official request safely after a connection error, pass the same
`idempotency_key` to both attempts.

## Development

Install [uv](https://docs.astral.sh/uv/getting-started/installation/) and set up
the locked Python environment and local Git hooks:

```sh
uv sync --locked --python 3.11
uv run --locked pre-commit install --hook-type pre-commit --hook-type pre-merge-commit
```

The hooks run `ty` for commits and merge commits. GitHub Actions runs Ruff,
`ty`, and the submission client test on pushes and pull requests.

```sh
uv run --locked ruff check .
uv run --locked ruff format --check .
uv run --locked ty check --error-on-warning
uv run --locked python -m unittest discover -s tests
```

**Added after the freeze (18:22 PT, code only):** Felix's #8 judge scripts, now at `team/synth/outputs/j2/tiny_judge.py` and `team/synth/outputs/j2/freeze_gemma_judge.py`, and `team/synth/hyp/h11/synth_probe.py` (imported by `team/synth/outputs/synth/run_students.py`). **Still node-only:** `outputs/j2/tiny/gemma_raw_trace.protocol.json`; `REPRODUCE_08.md` documents #8's byte-exact replay from the frozen JSON. Small synthetic data used by #7's offline replay (`outputs/synth/labels.json`, `real_transfer_clean/quick/*`) also stayed on the node.
