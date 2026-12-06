# Ops isolation v3 reproduction

These are the exact node-side scripts used for the frozen r8 dev experiment and
its production-only continuation. They never submit an official entry.

`iso_v3_nested.py` ran in `lineage/src_anna/ops_iso_v3_nested.py`, alongside
`make_submission_iso_v3_frozen.py` installed as `make_submission_iso_v3.py`,
`common_node.py` as `common.py`, and `load_scores_node.py` as `load_scores.py`.
Other imported modules are from nova_src on probes. The r8 script snapshots
inputs to `outputs/anna_runs/r8/inputs`, performs grouped nested dev LOO on
exactly the seven dev students, saves per-student dry-run records and predictions,
and full-fits the selected rung. **Do not rerun it over the archived r8 directory.**
Change its output directory when reproducing. The reference fullfit chose
`V3_+tfidf`, floor 0. The V0 score must be 64.621900; the nested score was
68.239226. Fixed V3 was 68.274505; fixed-rung results are not nested selection.
The old OOF blend 65.60 is invalid due to pre-fold cohort normalization.

Node environment: Python 3.11.13, NumPy 2.4.6, SciPy 1.17.1, scikit-learn 1.9.1,
pandas 3.1.2. Use `OPENBLAS_NUM_THREADS=1` and the lineage uv lock environment,
with `uv run --locked --offline --with pyyaml,pandas,pyarrow,scikit-learn python`.

Production continuation, without any label scoring or reselection:

1. `h7_tokenstats_inference.py`, installed as `src_h7/ops_h7_inference.py`, is a
   copy of h7's scorer with one explicit `--inference-only-hidden` flag. Anna
   authorized inference-only computation on the two hidden IDs at 16:14 PT.
   It permits them only with `--production`, disallows gradients, and never reads
   their labels or scores. The original h7 scorer remains unchanged.
2. `export_uniform_mink.py`, installed in src_anna, appends those two feature
   panels to the completed canonical 40-student MinK CSV into an immutable
   `outputs/minkpp_iso_uniform.csv`. Each panel has 64 token-stat rows.
3. `build_iso_v3_production.py`, installed as
   `src_anna/ops_build_iso_v3_production.py`, verifies every frozen r8 input hash,
   copies the frozen inputs except the updated MinK panel into r9_production,
   pins the archived V3/floor0 choice, asserts exact dev fullfit parity and writes
   `outputs/official/cand_iso_v3.json` plus a hash manifest. Existing candidate
   files cause a failure instead of being overwritten. No fallback-rung flag is
   enabled. Missing own-signal checkpoints receive the exact global prior.
   The two labelled public controls are cleared as required by the validator.
4. Run `tools/check_submission.py outputs/official/cand_iso_v3.json --prev
   outputs/official/o4_liftcc_reffree.json` and retain its output. Only the
   coordinator may do the single lockbox check and submit after Felix's approval.

`make_submission_iso_v3_upstream.py` records probes' later addendum 10b version
with optional rung fallback; it is not the archived r8 dependency and is not
used for the full-coverage primary production build.
