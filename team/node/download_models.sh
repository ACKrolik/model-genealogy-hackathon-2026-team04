#!/usr/bin/env bash
# Download all 43 pinned student checkpoints + the 4 base model families to the node disk,
# outside the repo. Resumable: rerun to continue. Log: $MODELS/download.log
# Usage: MODELS=/path/with/space bash download_models.sh   (default: largest free mount)
set -uo pipefail
cd ~/model-genealogy
MODELS=${MODELS:-$HOME/models}
mkdir -p "$MODELS"; LOG="$MODELS/download.log"
export HF_HUB_ENABLE_HF_TRANSFER=1 HF_HUB_DOWNLOAD_TIMEOUT=60
[ -f ~/.genealogy.env ] && set -a && . ~/.genealogy.env && set +a
echo "== start $(date) into $MODELS; free: $(df -h "$MODELS" | tail -1)" | tee -a "$LOG"

# Base models first (small set, needed by everyone). Apertus is auto-gated: needs HF_TOKEN with terms accepted.
BASES="google/gemma-4-12B google/gemma-4-31B openai/gpt-oss-20b swiss-ai/Apertus-v1.5-8B"
# Students: public first, then private, with pinned revisions from the starter package.
STUDENTS=$(uv run --locked python - <<'PY'
from genealogy import PUBLIC_MODELS, PRIVATE_MODELS
for s in (*PUBLIC_MODELS, *PRIVATE_MODELS):
    print(f"{s.repo_id}@{s.revision}")
PY
)
dl() {  # repo[@rev]
  local repo=${1%@*} rev=main; [[ $1 == *@* ]] && rev=${1#*@}
  local dir="$MODELS/${repo//\//__}"
  if [ -f "$dir/.done" ]; then echo "skip $repo"; return; fi
  if uvx --from 'huggingface_hub[hf_transfer]' hf download "$repo" --revision "$rev" --local-dir "$dir" \
       --exclude '*.gguf' '*.pt' 'original/*' >>"$LOG" 2>&1; then
    touch "$dir/.done"; echo "done $repo ($(du -sh "$dir" | cut -f1))" | tee -a "$LOG"
  else
    echo "FAILED $repo (see $LOG)" | tee -a "$LOG"
  fi
}
export -f dl; export MODELS LOG
printf '%s\n' $BASES $STUDENTS | xargs -P 6 -I{} bash -c 'dl {}'
echo "== finished $(date); $(ls "$MODELS"/*/.done 2>/dev/null | wc -l) complete; free: $(df -h "$MODELS" | tail -1)" | tee -a "$LOG"
