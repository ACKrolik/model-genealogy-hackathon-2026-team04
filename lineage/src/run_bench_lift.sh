#!/bin/bash
# PAUSABLE FILLER: lift with reasoning on the benchmark teacher outputs (data/teacher_outputs_bench, 230 prompts x 8 teachers).
# usage: run_bench_lift.sh GPU OUTNAME MODEL...  (resumable: finished (model, teacher) pairs are skipped)
gpu=$1; out=$2; shift 2
cd ~/model-genealogy/lineage/src
set -a; source ~/.genealogy.env; set +a
export USE_HUB_KERNELS=NO CUDA_VISIBLE_DEVICES=$gpu TEACHER_OUTPUTS=data/teacher_outputs_bench
mkdir -p ../outputs/lift_bench
for m in "$@"; do
  echo "=== $(date -u +%H:%M:%SZ) $m on GPU $gpu"
  [ "$m" = "openai/gpt-oss-20b" ] && export HF_HUB_CACHE=/home/team04/hf-cache
  uv run --locked --with pyyaml,pandas,pyarrow,scikit-learn python score_likelihood.py \
    --base apertus1p5_text=/home/team04/hf-cache/apertus-base-text --reasoning always --max-tokens 2500 \
    --batch-size ${BS:-8} --out ../outputs/lift_bench/$out.parquet "$m" 2>&1 | grep -v -i "warning\|^$\|Loading weights\|it/s"
  unset HF_HUB_CACHE
done
echo "=== $(date -u +%H:%M:%SZ) DONE $out"
