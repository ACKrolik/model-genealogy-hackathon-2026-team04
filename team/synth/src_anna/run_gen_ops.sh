#!/bin/bash
set -u
cd ~/model-genealogy/lineage/src_anna
while true; do
  mem=$(nvidia-smi --id=1 --query-gpu=memory.used --format=csv,noheader,nounits)
  if [ "$mem" -lt 500 ] && mkdir ~/gpu_locks/gpu1 2>/dev/null; then break; fi
  sleep 3
done
echo "ops $(date -u +%H:%MZ) reasoning-on dev6 native format; pausable per model" > ~/gpu_locks/gpu1/owner
if grep -q "^ops reasoning-generation" ~/gpu_locks/wanted/gpu1 2>/dev/null; then rm ~/gpu_locks/wanted/gpu1; fi
trap 'if grep -q "^ops " ~/gpu_locks/gpu1/owner 2>/dev/null; then rm -r ~/gpu_locks/gpu1; fi' EXIT
export CUDA_VISIBLE_DEVICES=1 GPU_UTIL=.88 HF_HUB_OFFLINE=1 USE_HUB_KERNELS=NO OMP_NUM_THREADS=2
for s in d0f25bd6 378bfb1c 1332faaf 5ea7dcfd 397bf05a f1321ca9; do
  if [ -e ~/gpu_locks/wanted/gpu1 ]; then echo YIELD; exit; fi
  echo START "$(date -u)" "$s"
  ~/vllm-venv311/bin/python -u gen_think_fixed_node.py "$s" --prompts-from ../data/teacher_outputs/large.jsonl ../data/teacher_outputs_bench2/large.jsonl --max-tokens 2048 > "../outputs/anna_runs/r6/gen_think_$s.log" 2>&1
  echo END "$(date -u)" "$s" "rc=$?"
done
