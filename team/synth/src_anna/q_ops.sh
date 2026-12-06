#!/bin/bash
# node-operator queue (dry-run submitters run sequentially to avoid 429s)
cd ~/model-genealogy/lineage/src_anna && set -a && source ~/.genealogy.env && set +a
export CUDA_VISIBLE_DEVICES=''
O=~/model-genealogy/lineage/outputs/anna_runs/r2; mkdir -p $O
R="uv run --locked --with pyyaml,pandas,pyarrow,scikit-learn python"
RES=$O/results.md
run() { n=$1; shift; echo "=== $(date -u +%H:%M:%S) START $n: $*" >> $O/queue.log; $R "$@" > $O/$n.log 2>&1; echo "=== $(date -u +%H:%M:%S) END $n rc=$?" >> $O/queue.log; }
# (3) LPO reruns with the 02844ae fix
run lpo_ms make_submission.py --reference-free --results $RES --lpo-dry-run prior lift lift_cc lift_oof lift_oof+cc --lpo-modes cap
cp -r ../outputs/lpo_dry $O/lpo_dry_ms; cp ../outputs/ablation_loso.csv $O/ablation_loso_ms.csv
run blend_cc blend.py --offset ../outputs/official/o4_liftcc_reffree.json --e cc --lpo-dry-run
run blend_oof blend.py --offset ../outputs/official/o4_liftcc_reffree.json --e oof --lpo-dry-run
# (1) isolation
run iso_ms make_submission.py --isolation --results $RES --lpo-dry-run all --lpo-modes cap
cp -r ../outputs/lpo_dry $O/lpo_dry_iso; cp ../outputs/ablation_loso.csv $O/ablation_loso_iso.csv
# (4) shift probes
run shift shift_probes.py --run
cp -r ../outputs/shift_probes $O/shift_probes
echo "=== $(date -u +%H:%M:%S) QUEUE DONE" >> $O/queue.log
