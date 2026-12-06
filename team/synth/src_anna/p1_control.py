"""Control for ATLAS 13:38: #3 public cells with p>=thr set to probability 1.0 (no amounts), dry runs only."""
import sys, json, pathlib, os, copy
ROOT = pathlib.Path.home()/"model-genealogy/lineage"; os.chdir(ROOT)
from genealogy import DistillationPrediction
key = json.load(open("data/public_key.json"))
CAPS = ["reasoning", "math", "IF", "agentic"]
sub = json.load(open("outputs/official/twin4664_ctrl_de73.json"))
pub = {p: sub[p] for p in key if p in sub}
r0 = DistillationPrediction(copy.deepcopy(pub)).submit(dry_run=True)
print("#3 plain public:", round(r0.public_score, 3))
out = {}
for thr in (0.6, 0.5):
    d, n = {}, 0
    for p, e in pub.items():
        ne = {}
        for k, v in e.items():
            if k in CAPS and isinstance(v, dict):
                ne[k] = {}
                for t, pv in v.items():
                    if isinstance(pv, (int, float)) and pv >= thr: ne[k][t] = 1.0; n += 1
                    else: ne[k][t] = pv
            else: ne[k] = v
        d[p] = ne
    json.dump(d, open(f"outputs/anna_runs/p1_control_thr{thr}.json", "w"), indent=1)
    r = DistillationPrediction(copy.deepcopy(d)).submit(dry_run=True)
    out[thr] = r.public_score
    print(f"p=1.0 on p>={thr}: {n} cells -> public {r.public_score:.3f} (delta {r.public_score - r0.public_score:+.3f})")
    for p in pub:
        a, b = r0.public_student_scores.get(p), r.public_student_scores.get(p)
        if a is not None and b is not None and abs(a - b) > 1e-6: print("   ", p[-32:][:8], round(a, 2), "->", round(b, 2))
