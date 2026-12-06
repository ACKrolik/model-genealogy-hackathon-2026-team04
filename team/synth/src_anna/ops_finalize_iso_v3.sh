#!/usr/bin/env bash
set -euo pipefail
cd "$HOME/model-genealogy/lineage"
export OPENBLAS_NUM_THREADS=1
while kill -0 1338339 2>/dev/null || kill -0 1338345 2>/dev/null; do
  sleep 5
done
runner=(uv run --locked --offline --with pyyaml,pandas,pyarrow,scikit-learn python)
"${runner[@]}" src_anna/ops_export_uniform_mink.py
"${runner[@]}" src_anna/ops_build_iso_v3_production.py
"${runner[@]}" tools/check_submission.py outputs/official/cand_iso_v3.json --prev outputs/official/o4_liftcc_reffree.json > outputs/official/cand_iso_v3.check.txt 2>&1
cat outputs/official/cand_iso_v3.check.txt
date -u
