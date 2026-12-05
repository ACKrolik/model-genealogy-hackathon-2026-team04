"""Learn the scoring rule with free dry runs built from the public answer key (DRY RUN ONLY, via dryrun.py)."""
import json, copy, pathlib
from dryrun import dry_run, ROOT
key = json.load(open(ROOT / "data/public_key.json"))
T = ["large", "beam", "inkling", "muse", "ergo", "maverick", "large3", "nemotron"]
CAPS = ["reasoning", "math", "IF", "agentic"]
def build(fn):
    return {s: {c: {t: fn(s, c, t, d["ground_truth"][c].get(t, 0), d["token_ground_truth"][c].get(t, 0.0)) for t in T} for c in CAPS} for s, d in key.items()}
def strip(b):  # drop None cells
    return {s: {c: {t: v for t, v in tv.items() if v is not None} for c, tv in cv.items()} for s, cv in b.items()}
ctrl = "henryac/1332faafd21c4f19a6ed208fd74dd9dd"
V = {
 "A_exact_key_p1": build(lambda s, c, t, y, k: 1.0 if y else None),
 "B_key_exact_amounts": build(lambda s, c, t, y, k: {"mean": k, "variance": 1.0} if y else None),
 "B2_key_amounts_all100M_var5000": build(lambda s, c, t, y, k: {"mean": 100.0, "variance": 5000.0} if y else None),
 "C_key_p0.5": build(lambda s, c, t, y, k: 0.5 if y else None),
 "C2_key_p0.8": build(lambda s, c, t, y, k: 0.8 if y else None),
 "D_key_plus_1FP_on_control": build(lambda s, c, t, y, k: 1.0 if (y or (s == ctrl and c == "reasoning" and t == "large")) else None),
 "D2_key_plus_1FP_p0.3_on_control": build(lambda s, c, t, y, k: 1.0 if y else (0.3 if (s == ctrl and c == "reasoning" and t == "large") else None)),
 "E_key_plus_0.05_all_negatives": build(lambda s, c, t, y, k: 1.0 if y else 0.05),
 "E2_key_plus_0.2_all_negatives": build(lambda s, c, t, y, k: 1.0 if y else 0.2),
 "F_all_0.1": build(lambda s, c, t, y, k: 0.1),
 "G_key_one_miss_per_student": build(lambda s, c, t, y, k: 1.0 if (y and not (c == "math")) else None),
}
for name, b in V.items():
    o = dry_run(strip(b), tag="metric:" + name)
    print(f"{o['public_score']:.3f}  {name}  {o['per_student']}", flush=True)
