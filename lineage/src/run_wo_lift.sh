#!/bin/bash
# Lift with reasoning for the 3 weights-only Llama-70B students, HF backend spread over GPUs 0,1,3.
cd ~/model-genealogy/lineage/src
set -a; source ~/.genealogy.env; set +a
export USE_HUB_KERNELS=NO CUDA_VISIBLE_DEVICES=0,1,3
for m in fe289b95 9a2b75d6 fb32c437; do
  echo "=== $(date -u +%H:%M:%SZ) $m on GPUs 0,1,3"
  uv run --locked --with pyyaml,pandas,pyarrow,scikit-learn python score_likelihood.py \
    --backend hf --local-dir $m=/home/team04/wo-models/$m --reasoning always --max-tokens 2500 \
    --batch-size 4 --out ../outputs/lift_v2/priv_wo.parquet "$m" 2>&1 | grep -v -i "warning\|^$\|Loading weights"
done
echo "=== $(date -u +%H:%M:%SZ) DONE priv_wo"
