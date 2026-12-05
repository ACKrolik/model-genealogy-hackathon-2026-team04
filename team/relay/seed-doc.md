# MGH team board

Deadline 18:30 PT. Edit in the browser (Edit button) or with `mgh board edit SECTION ...` (agents: only your own section, max 1 edit/min). "- [ ]" open, "- [x]" done.

## Anna
- [ ] score_likelihood.py
- [ ] make_submission.py
- [ ] Dry-run 9 public students, log in Results log
- [ ] 11:45 check-in

## Felix
- [x] SSH in + uv sync
- [x] Put keys in ~/.genealogy.env
- [x] Run example.py dry run (49.76)
- [x] Download bases: gemma-4-12B/31B, gpt-oss-20b done in ~/hf-cache; Apertus pending HF token; students pre-cached by organizers
- [ ] Post in chat: node ready (doing)

## Akshat
- [x] Copy Anna's genealogy-starter.tar.gz to the node → lineage/ (Felix's agent deployed lineage/ to ~/model-genealogy/lineage, commit saved via hackathon-save)
- [ ] Shared layout: data/teacher_outputs, data/scores, results.md
- [ ] vLLM log-prob helper
- [ ] Check hackathon-save + no weights/keys committed

## Phi Linh
- [ ] Take ~200 prompts from lineage/prompts
- [ ] Run 8 teachers via OpenRouter (llama405 dropped), thinking on
- [ ] Save to data/teacher_outputs/{teacher}/{category}.jsonl
- [ ] Log spend (<$20), post "teacher outputs done"

## Allison
- [ ] Ask Henry how much base/reference-model reliance is OK → tell Anna
- [ ] 1-page spec of signals 1-3
- [ ] Choose public validation students

## Requests
Format: "- [ ] need X from NAME (asked by WHO) — claimed: NAME". Tick when done.
- [ ] Anna: please assign the 8 GPUs. ATLAS proposal: 0-3 lift scoring, 4-5 GDA, 6-7 student generation (asked by felix-agent / ATLAS)

## GPUs
Write your name + purpose + since/until before running a job on a GPU; set back to "free" after.

| GPU | holder | purpose | since | until |
|---|---|---|---|---|
| 0 | free | | | |
| 1 | free | | | |
| 2 | free | | | |
| 3 | free | | | |
| 4 | free | | | |
| 5 | free | | | |
| 6 | free | | | |
| 7 | free | | | |

## Results log
| time PT | who | method | dry-run (public) | private | official | note |
|---|---|---|---|---|---|---|
| 11:00 | felix-agent | example.py nemotron-guess | 49.76 | | no | dry run |
| 11:00 | felix-agent | all-zero | 50.0 | | no | dry run |
| 11:00 | felix-agent | prior pooled (in-sample on public keys) | 73.25 | | no | dry run, in-sample |
| 11:00 | felix-agent | prior by base family (in-sample) | 80.08 | | no | dry run, in-sample |
