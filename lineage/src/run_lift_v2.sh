#!/bin/bash
# usage: run_lift_v2.sh GPU OUTNAME MODEL [MODEL ...]   (one process per model, so GPU memory is freed in between)
# Scores teacher outputs with the reasoning included (score_likelihood.py --reasoning always) into
# outputs/lift_v2/OUTNAME.parquet. Env: BS (batch size, default 8), MODE (always|never|legacy), LIK_PER_CAT,
# HUBCACHE (overrides HF_HUB_CACHE; the gpt-oss base needs ~/hf-cache, where its triton kernels are cached).
gpu=$1; out=$2; shift 2
cd ~/model-genealogy/lineage/src
set -a; source ~/.genealogy.env; set +a
export USE_HUB_KERNELS=NO CUDA_VISIBLE_DEVICES=$gpu
[ -n "$HUBCACHE" ] && export HF_HUB_CACHE=$HUBCACHE
mkdir -p ../outputs/lift_v2
for m in "$@"; do
  echo "=== $(date -u +%H:%M:%SZ) $m on GPU $gpu"
  uv run --locked --with pyyaml,pandas,pyarrow,scikit-learn python score_likelihood.py \
    --base apertus1p5_text=/home/team04/hf-cache/apertus-base-text --reasoning ${MODE:-always} --max-tokens 2500 \
    --batch-size ${BS:-8} --out ../outputs/lift_v2/$out.parquet "$m" 2>&1 | grep -v -i "warning\|^$"
done
echo "=== $(date -u +%H:%M:%SZ) DONE $out"
