"""Cohort-centred lift: teacher signal from comparing a student with its family siblings instead of with the base.
r(student, teacher, cap) = mean_lp(student) - family median over students of mean_lp, per (teacher, cap);
then centred across teachers within each capability; teacher score = mean over capabilities.
Evaluated against the public key at teacher level (teacher used in any capability) and cell level.
Usage: LP=parquet python cohort_lift.py -> prints AUCs, writes ../outputs/sprint/cohort_lift_features.csv"""
import json, os, sys, numpy as np, pandas as pd
from common import cfg, all_students, ROOT
from sklearn.metrics import roc_auc_score
c = cfg(); key = json.load(open(ROOT / c["answer_key"])); S = {s["name"]: s for s in all_students(c)}
lp = pd.read_parquet(os.environ.get("LP", str(ROOT / "outputs/logprobs.parquet")))
rows = []
for fam in sorted({s["family"] for s in S.values()} - {"unknown"}):
    names = [n for n, s in S.items() if s["family"] == fam and n in set(lp.model)]
    if len(names) < 3: continue
    L = lp[lp.model.isin(names)].groupby(["teacher", "category", "model"]).mean_lp.mean().unstack("model")
    R = L.sub(L.median(axis=1), axis=0)
    R = R - R.groupby(level="category").transform("mean")     # centre across teachers within capability
    R = R / R.groupby(level="category").transform("std")
    for n in names:
        tl = R[n].groupby(level="teacher").mean()
        for (t, cap), v in R[n].items():
            gt = key.get(S[n]["path"], {}).get("ground_truth") if S[n]["split"] == "public" else None
            rows.append(dict(student=n, repo_id=S[n]["path"], family=fam, split=S[n]["split"], teacher=t, category=cap, coh_z=v, coh_teacher=tl[t],
                             y=(gt[cap].get(t, 0) if gt else np.nan), y_teacher=(max(gt[cp].get(t, 0) for cp in gt) if gt else np.nan)))
F = pd.DataFrame(rows); F.to_csv(ROOT / "outputs/sprint/cohort_lift_features.csv", index=False)
P = F[F.split == "public"]
ctrl = P.groupby("student").y_teacher.transform("max") == 0
P = P[~ctrl]
Tl = P.drop_duplicates(["student", "teacher"])
print(f"public distilled students: {P.student.nunique()}  n_students in families: {F.groupby('family').student.nunique().to_dict()}")
print("TEACHER level AUC (coh_teacher vs teacher used at all):", round(roc_auc_score(Tl.y_teacher, Tl.coh_teacher), 3), f"pos {int(Tl.y_teacher.sum())}/{len(Tl)}")
print("CELL level AUC (coh_z vs cell label):", round(roc_auc_score(P.y, P.coh_z), 3), " (coh_teacher vs cell label):", round(roc_auc_score(P.y, P.coh_teacher), 3))
for f, G in Tl.groupby("family"):
    if G.y_teacher.nunique() > 1: print(f"  {f}: teacher AUC {roc_auc_score(G.y_teacher, G.coh_teacher):.3f}  pos {int(G.y_teacher.sum())}/{len(G)}")
with pd.option_context("display.width", 200, "display.float_format", "{:+.2f}".format):
    print(Tl.assign(v=Tl.coh_teacher.round(2).astype(str) + Tl.y_teacher.map(lambda y: "*" if y else "")).pivot(index="student", columns="teacher", values="v").to_string())
