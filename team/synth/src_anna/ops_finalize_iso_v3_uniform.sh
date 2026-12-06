#!/usr/bin/env bash
set -euo pipefail
cd "$HOME/model-genealogy/lineage"
export OPENBLAS_NUM_THREADS=1
while kill -0 1369518 2>/dev/null; do
  sleep 5
done
runner=(uv run --locked --offline --with pyyaml,pandas,pyarrow,scikit-learn python)
"${runner[@]}" src_anna/ops_export_all43_mink.py
"${runner[@]}" src_anna/ops_build_iso_v3_uniform.py
"${runner[@]}" tools/check_submission.py outputs/official/cand_iso_v3_uniform.json --prev outputs/official/o4_liftcc_reffree.json > outputs/official/cand_iso_v3_uniform.check.txt 2>&1
cat outputs/official/cand_iso_v3_uniform.check.txt
date -u
