"""Rewrite config.yaml's student list from the official starter (pinned revisions, weights_only flags).
Run from the starter repo root:  uv run --locked --with pyyaml python lineage/src/sync_starter.py"""
import yaml
from genealogy.models import CHALLENGE_PUBLIC_MODELS, CHALLENGE_PRIVATE_MODELS
from common import ROOT
c = yaml.safe_load(open(ROOT / "config.yaml"))
old = {s["path"]: s for sp in ("public", "private") for s in (c["students"].get(sp) or [])}
KEEP = ("local_path", "tokenizer_ref", "base")  # set by weights_only.py / by hand; survive a re-sync
def conv(models):
    return [dict(name=m.id.split("/")[1][:8], path=m.repo_id, revision=m.revision, weights_only=m.weights_only,
                 family=old.get(m.repo_id, {}).get("family", "unknown"),
                 **{k: old[m.repo_id][k] for k in KEEP if k in old.get(m.repo_id, {})}) for m in models]
c["students"] = {"public": conv(CHALLENGE_PUBLIC_MODELS), "private": conv(CHALLENGE_PRIVATE_MODELS)}
yaml.safe_dump(c, open(ROOT / "config.yaml", "w"), sort_keys=False, width=200)
print("synced", len(c["students"]["public"]), "public,", len(c["students"]["private"]), "private")
