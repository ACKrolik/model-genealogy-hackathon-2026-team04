# Official #7: reference-free synthetic likelihood overlay

AI-assisted: drafted by Codex for Felix Krueckel; not yet reviewed by Felix.

Run from the scoring node's `~/model-genealogy/lineage` directory, with its archived `outputs/`, `src_anna/`, `src/`, and locked environment intact:

```sh
PYTHONPATH="$PWD/src_anna:$PWD/src" uv run --offline --locked \
  --with pyyaml,pandas,pyarrow,scikit-learn python -u \
  outputs/synth/build_candidate_clean.py --tag quick
sha256sum outputs/official/cand_synth_quick_clean_o4.json
```

Do not use `--fixed25`; that builds a different candidate. This command renders predictions, not a submission. It consumes the archived corrected quick likelihood features, the fold-refit synthetic transfer evidence and the original #4 anchor. The quick training cohort is 24 small-dose Gemma-4-12B imitations, including two no-teacher controls. Deployment excludes protected rows and falls back to #4 outside compatible, complete panels.

| Archived file under `lineage/` | SHA-256 |
| --- | --- |
| `outputs/synth/build_candidate_clean.py` | `61ecdd6ff2c0a4295631e10a2f70c4bcd9c93363ffe017e342c0356e674010f1` |
| `outputs/synth/evaluate_transfer_clean.py` | `578a43dc92b644c921ab6117a54517807008546b4d9906975bb70f65f95b497e` |
| `outputs/official/cand_synth_quick_clean_o4.json` | `80608403f910967e05d18f26a9ae459f6358a0186468494f2e1064fd75782506` |

Archived inputs and intermediate evidence: `outputs/official/o4_liftcc_reffree.json`, `outputs/synth/tables/logprobs.parquet`, `outputs/synth/labels.json`, `outputs/synth/probe_v2_quick/`, `outputs/synth/real_transfer_clean/quick/synthetic/features.csv`, `outputs/synth/real_transfer_clean/quick/predictions.csv`, and `outputs/synth/real_transfer_clean/quick/exact_dev_only.json`. The corrected fit does not use fixed base-control likelihoods or the historical metric surrogate. The quick held-out shadow comparison is 63.4824 to 69.5365 on seven real dev students, twins held together, versus a fold-refit #4—not an official private result. Separately, the official #7 private result is 75.130215. This is not an isolation entry.
