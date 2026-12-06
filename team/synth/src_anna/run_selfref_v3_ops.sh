#!/bin/bash
set -u
cd ~/model-genealogy/lineage/src_anna
export HF_HUB_OFFLINE=1 USE_HUB_KERNELS=NO OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 CUDA_VISIBLE_DEVICES=1
while kill -0 641922 2>/dev/null; do sleep 5; done
mkdir -p ~/gpu_locks
while ! mkdir ~/gpu_locks/gpu1 2>/dev/null; do sleep 5; done
if grep -q "^ops selfref v3" ~/gpu_locks/wanted/gpu1 2>/dev/null; then rm ~/gpu_locks/wanted/gpu1; fi
echo "ops $(date -u +%H:%MZ) selfref85431ef v3 dev5 gradients; pausable" > ~/gpu_locks/gpu1/owner
trap 'if grep -q "^ops " ~/gpu_locks/gpu1/owner 2>/dev/null; then rm -r ~/gpu_locks/gpu1; fi' EXIT
for student in d0f25bd6 378bfb1c 1332faaf 5ea7dcfd 397bf05a; do
  if [ -e ~/gpu_locks/wanted/gpu1 ]; then echo "YIELD $(date -u) before $student"; exit; fi
  echo "START $(date -u) $student"
  uv run --locked --with pyyaml,pandas,pyarrow,scikit-learn,peft python -u selfref_v3_node.py --students "$student" --teacher-dir ../data/teacher_outputs_v2flat --n 16 --out ../outputs/selfref_v3 --stop-file ~/gpu_locks/wanted/gpu1
  echo "END $(date -u) $student rc=$?"
  uv run --locked --with pyyaml,pandas,pyarrow,scikit-learn python selfref_v3_node.py --features --out ../outputs/selfref_v3 --csv ../outputs/selfref_iso_v3.csv --key ../data/public_key_dev.json
done
