#!/usr/bin/env bash
# Run on the team node after: scp -P 2222 genealogy-starter.tar.gz team04@91.239.86.29:~ && ssh ... && tar xzf genealogy-starter.tar.gz && cd genealogy
# Keys: put them in ~/.genealogy.env (NOT in the repo):
#   export OPENROUTER_API_KEY=...   export TEAM_API_KEY=...
set -euo pipefail
nvidia-smi --query-gpu=name,memory.total --format=csv || true
python3 -m venv .venv && source .venv/bin/activate
pip install -q -U pip && pip install -q -r requirements.txt
echo ".venv/" > .gitignore; echo "*.env" >> .gitignore; echo "outputs/" >> .gitignore; echo "models/" >> .gitignore
mkdir -p models
# Download all student models listed in config.yaml (parallel, ~43 models, roughly 1 TB total)
python3 - <<'PY' | xargs -P 6 -I{} huggingface-cli download {} --local-dir models/{} --quiet
import yaml; c = yaml.safe_load(open("config.yaml"))
for split in ("public", "private"):
    for s in c["students"][split]: print(s["path"])
PY
sed -i "s#^models_root: .*#models_root: $(pwd)/models#" config.yaml
python3 src/inventory.py
echo "Setup done. Next: fill teacher ids in config.yaml, then probes -> gen_teachers -> score_lift -> fit -> submit --dry-run"
