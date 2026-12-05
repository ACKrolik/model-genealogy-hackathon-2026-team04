"""Sprint diagnostic: per public student, z-scored lift per (capability, teacher) next to the answer key; AUC overall."""
import json, sys, numpy as np, pandas as pd
sys.path.insert(0, ".")
from common import cfg, all_students, apply_base_overrides, ROOT
from score_likelihood import lift_table
from sklearn.metrics import roc_auc_score
c = apply_base_overrides(cfg(), sys.argv[1:])
T = lift_table(c, pd.read_parquet(__import__("os").environ.get("LP", str(ROOT / "outputs/logprobs.parquet"))))
key = json.load(open(ROOT / c["answer_key"]))
S = {s["name"]: s for s in all_students(c)}
T = T[T.category != "all"].copy()
T["z"] = T.groupby(["student", "category"]).lift.transform(lambda x: (x - x.mean()) / (x.std() + 1e-9))
rows = []
for s, G in T.groupby("student"):
    st = S[s]
    if st["split"] != "public": continue
    gt = key[st["path"]]["ground_truth"]
    print(f"\n== {s} {st['family']} has_base={G.has_base.iloc[0]}")
    P = G.pivot(index="teacher", columns="category", values="lift")[["reasoning", "math", "IF", "agentic"]]
    lab = pd.DataFrame({cap: {t: gt[cap].get(t, 0) for t in P.index} for cap in P.columns})
    print((P.round(3).astype(str) + lab.map(lambda v: " *" if v else "  ")).to_string())
    for _, r in G.iterrows():
        rows.append(dict(student=s, family=st["family"], cap=r.category, teacher=r.teacher, lift=r.lift, z=r.z, y=gt[r.category].get(r.teacher, 0)))
R = pd.DataFrame(rows)
print("\nAUC raw lift (all public cells):", round(roc_auc_score(R.y, R.lift), 3), " AUC z within student x cap:", round(roc_auc_score(R.y, R.z), 3), " n_pos", int(R.y.sum()), "n", len(R))
for f, G in R.groupby("family"):
    if G.y.nunique() > 1: print(f"  {f}: AUC lift {roc_auc_score(G.y, G.lift):.3f}  AUC z {roc_auc_score(G.y, G.z):.3f}  pos {int(G.y.sum())}/{len(G)}")
top = R.sort_values("z").groupby(["student", "cap"]).tail(1)
print("top-1 teacher per (student, cap) is a true teacher:", int(top.y.sum()), "of", len(top), "(cells with any positive:", int(R.groupby(['student','cap']).y.max().sum()), ")")
