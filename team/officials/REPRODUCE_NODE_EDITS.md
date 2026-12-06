AI-assisted: prepared by Codex for Felix Krueckel; not yet reviewed by Felix.

# Retained node edits for officials 2, 3, 5 and 6

From this directory, run `python3 reproduce_node_edits.py`. It reconstructs all four retained files in a temporary directory and asserts **byte equality** against each archived official. It makes no network calls, reads no answer keys, and never submits.

These are verified reconstructions, **not verbatim historical shell commands**. No matching historical command log was recovered. The inputs and serialization were checked against the actual official bytes.

| Official | Retained construction | SHA256 prefix |
|---|---|---|
| 2 | #1, replace only 4664657d with its known public twin's three-positive recipe at .9; serialize indent 1 | f7b165ab |
| 3 | #2, set only de732cc1 to `{}`; serialize indent 1 | 8ce4f438 |
| 5 | Retained own-raw-z full-fit JSON, set only mandatory public controls 1332faaf/f1321ca9 to `{}`; serialize indent 1 | a5a49cd7 |
| 6 | Retained pooled-presence candidate, restore only 4664657d verbatim from #4; serialize with Python's default compact indentation | 67830a35 |

The original #5 retained staging source `ops_finalize_candidates.py` contains the `shutil.copy` from `outputs/submission_ops_isolation_v1_rawz_all.json`; the two control edits followed it. The source also stages an unrelated OOF candidate whose dev estimate was later invalidated; that candidate was never official.

The #6 original raw producer is `hyp/h1/h1_build_candidate.py` (SHA256 `18fa533aa019aa870c46a90486b4440469ff58c7a7fdd5d1d9a724e5eabf7661`), retained under `node_ops/h1/`. This replay freezes its raw output and performs the final protected-twin edit without retraining or selecting on scores.

For #1, the frozen official `family_prior.json` has SHA256 `af33a121039fff4803adac459607a2b21ada751fd368dd4e3444639319b60996`. The original `baseline/make_prior_submission.py` source is retained in the repository, but its original invocation/flags have **not been recovered**. No guessed command is certified as verbatim. Its historical pre-lockbox fit must not be rerun inside the current dev-only workflow.

For #4, NOVA owns the producer and the historical shell command was not recovered by ops. For #7 and #8, use `REPRODUCE_07.md` and `REPRODUCE_08.md`.
