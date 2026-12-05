"""Honest out-of-sample dry-run score of the family prior: each public student is predicted from the OTHER public
students only (twins held out together), then the 9 leave-out predictions are dry-run scored together. DRY RUN ONLY.
Also writes twin-gated full files. Usage: python loo_prior_dry.py"""
import json, sys, pandas as pd
sys.path.insert(0, ".")
from common import cfg, all_students, ROOT
from dryrun import dry_run
c = cfg(); key = json.load(open(ROOT / c["answer_key"])); S = all_students(c)
T = [t for t in c["teacher_codenames"] if t != "llama405"]; CAPS = c["categories"]
fam = {s["path"]: s["family"] for s in S}
TW = [{"henryac/5ea7dcfd35dc4b9d82f3d8a801486928", "henryac/397bf05a05d141c2a3460640ebe2f226"},
      {"henryac/fc7a68f0c333419bad1899a077b74179", "henryac/d3b3835d3dc148b9a89afae76e9b559a"}]
def prior(train, family, k=1.0, pooled=False):
    g = {(cp, t): sum(key[s]["ground_truth"][cp].get(t, 0) for s in train) / max(1, len(train)) for cp in CAPS for t in T}
    F = [s for s in train if fam[s] == family and family != "unknown"]
    if pooled or not F: return g
    return {kk: (sum(key[s]["ground_truth"][kk[0]].get(kk[1], 0) for s in F) + k * g[kk]) / (len(F) + k) for kk in g}
def body(p, zb):
    return {cp: {t: round(p[(cp, t)], 4) for t in T if p[(cp, t)] >= zb} for cp in CAPS}
out = ROOT / "outputs/sprint"
for name, pooled, zb in [("loo_family_zb0.1", False, 0.1), ("loo_family_zb0", False, 0.0), ("loo_family_zb0.2", False, 0.2), ("loo_pooled_zb0.1", True, 0.1), ("loo_pooled_zb0", True, 0.0)]:
    B = {}
    for s in key:
        held = next((tw for tw in TW if s in tw), {s})
        B[s] = body(prior([x for x in key if x not in held], fam[s], pooled=pooled), zb)
    json.dump(B, open(out / f"pred_{name}_public.json", "w"), indent=1)
    o = dry_run(B, tag=name); print(f"{o['public_score']:.3f}  {name}  {o['per_student']}", flush=True)
for name, pooled, zb in [("insample_family_zb0.1", False, 0.1), ("insample_family_zb0", False, 0.0), ("insample_pooled_zb0.1", True, 0.1)]:
    B = {s: body(prior(list(key), fam[s], pooled=pooled), zb) for s in key}
    o = dry_run(B, tag=name); print(f"{o['public_score']:.3f}  {name}  {o['per_student']}", flush=True)
