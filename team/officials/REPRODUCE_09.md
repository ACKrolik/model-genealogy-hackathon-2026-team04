AI-assisted: prepared by Codex for Felix Krueckel; not yet reviewed by Felix.

# Official 9: fixed 85/15 forecast combination

The historical build command, executed from the node's `lineage/` directory, was:

```sh
OPENBLAS_NUM_THREADS=1 uv run --locked --offline --with pyyaml,pandas,pyarrow,scikit-learn python src_anna/ensemble.py --a outputs/official/cand_synth_quick_clean_o4.json --b outputs/official/cand_iso_v3_uniform.json --keep-a 4664657d,fc7a68f0,d3b3835d --config config.yaml --out-dir outputs/ensemble --key data/public_key_dev.json
```

The exact script is retained at `node_ops/ensemble.py`. The build made all four predeclared files. The coordinator staged `outputs/ensemble/ens_w0.85.json` as `outputs/official/cand_ens_w085.json`. Both have SHA256 `27971deab89e295f754553895d310ef8fce5b6cb357a08714ddcd096b3b42e83`.

The file is 0.85 × official #7 (`80608403…`) + 0.15 × uniform isolation v3 (`5dbebcb8…`). Six #7 rows remain verbatim: the three empty controls, 4664657d, and the two lockbox rows. #7 contains no token-amount cells. Independent comparison against NOVA's later `ensemble_submissions.py` gave identical predictions for all 43 students. JSON key ordering can differ across interpreter processes; the archived official fixes the exact submitted bytes.

Validation against #7 passed with zero errors and one inherited warning for empty de732cc1. Strict nested dev LOO selected .85 in all six outer folds: 69.983020 versus #7's matched 69.5365, a +0.4465 gain that **missed** the preregistered +0.5 gate. Anna explicitly overrode that gate at 16:50; this is a disclosed deviation. Fixed .50/.70 diagnostics are not the nested selector's result. See `writeup/data/ens_oof/nested_summary.json` and the corresponding inner-refit CSVs.

The coordinator reported private 76.11, +0.98 over #7. Ops built and checked the file; only the coordinator submitted it.
