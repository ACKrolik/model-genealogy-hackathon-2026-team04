"""Pooled prior + behavioural-twin gate. A private student whose per-probe log-prob delta to the base has cosine
>= THR with a labelled public sibling takes that sibling's recipe at p=P_TWIN (other cells: pooled prior x REST).
THR = 0.999 because the public pair d0f25bd6/378bfb1c has cosine 0.995 with DIFFERENT teachers (counterexample),
while the public identical-recipe pair 5ea7dcfd/397bf05a has 1.000. Reads ../outputs/sprint/base_delta.csv and
pred_pooled_all43.json; writes pred_twin_gated_all43.json. No server call."""
import json, pandas as pd
from common import cfg, all_students, ROOT
THR, P_TWIN, REST = 0.999, 0.85, 0.5
c = cfg(); key = json.load(open(ROOT / c["answer_key"])); S = {s["name"]: s for s in all_students(c)}
out = ROOT / "outputs/sprint"; B = json.load(open(out / "pred_pooled_all43.json")); D = pd.read_csv(out / "base_delta.csv")
for _, r in D[D.split == "private"].iterrows():
    cands = {k[4:]: r[k] for k in D.columns if k.startswith("cos_") and pd.notna(r[k]) and S[k[4:]]["family"] == r.family}
    if not cands: continue
    p, cs = max(cands.items(), key=lambda kv: kv[1])
    if cs < THR: continue
    gt = key[S[p]["path"]]["ground_truth"]; old = B[S[r.student]["path"]]
    new = {cap: {**{t: round(v * REST, 4) for t, v in old.get(cap, {}).items() if v * REST >= 0.1},
                 **{t: P_TWIN for t, yv in gt[cap].items() if yv and t != "llama405"}} for cap in gt}
    B[S[r.student]["path"]] = new
    print(f"twin: {r.student} <- {p} (cos {cs:.4f}):", {cap: [t for t, v in d.items() if v == P_TWIN] for cap, d in new.items()})
json.dump(B, open(out / "pred_twin_gated_all43.json", "w"), indent=1); print("wrote", out / "pred_twin_gated_all43.json", len(B))
