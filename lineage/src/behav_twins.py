"""Sprint idea: behavioural twins. Per student, the vector of per-probe mean log-probs on the teacher outputs
(335-1600 dims), centred on the family mean (removes the base + prompt difficulty), cosine between students.
Also: family-centred lift per (teacher, capability) as a teacher score (difference-in-differences), AUC vs the key.
Usage: python behav_twins.py [--scores PARQUET] -> prints, writes ../outputs/sprint/behav_sim_<family>.csv and behav_features.csv"""
import json, sys, argparse, numpy as np, pandas as pd
sys.path.insert(0, ".")
from common import cfg, all_students, ROOT
from sklearn.metrics import roc_auc_score
ap = argparse.ArgumentParser(); ap.add_argument("--scores", default=str(ROOT / "outputs/logprobs.parquet")); a = ap.parse_args()
c = cfg(); lp = pd.read_parquet(a.scores); key = json.load(open(ROOT / c["answer_key"]))
S = {s["name"]: s for s in all_students(c)}
T = [t for t in c["teacher_codenames"] if t != "llama405"]; CAPS = c["categories"]
out = ROOT / "outputs/sprint"; out.mkdir(parents=True, exist_ok=True)
lp["probe"] = lp.teacher + "|" + lp.id.astype(str)
feat = []; evalrows = []
for fam in sorted({s["family"] for s in S.values()} - {"unknown"}):
    names = [n for n, s in S.items() if s["family"] == fam and n in set(lp.model)]
    if len(names) < 2: continue
    M = lp[lp.model.isin(names)].pivot(index="model", columns="probe", values="mean_lp").dropna(axis=1)
    X = M - M.mean(0)                      # family-centred per probe
    Xn = X.div(np.linalg.norm(X.values, axis=1) + 1e-12, axis=0)
    sim = Xn @ Xn.T
    sim.to_csv(out / f"behav_sim_{fam}.csv")
    pub = [n for n in names if S[n]["split"] == "public"]
    print(f"\n=== {fam}: {len(names)} students, {M.shape[1]} probes; public: {pub}")
    with pd.option_context("display.width", 250, "display.float_format", "{:+.2f}".format):
        if pub: print(sim[pub].sort_values(pub[0], ascending=False).to_string())
        else: print(sim.round(2).to_string())
    for n in names:   # nearest other student
        o = sim.loc[n].drop(n); print(f"  {n} ({S[n]['split'][:3]}): nn={o.idxmax()} cos={o.max():+.2f}; 2nd={o.nlargest(2).index[-1]} {o.nlargest(2).iloc[-1]:+.2f}")
    # family-centred lift per (teacher, cap): student mean minus family mean
    L = lp[lp.model.isin(names)].groupby(["model", "teacher", "category"]).mean_lp.mean().unstack("model")
    D = L.sub(L.median(1), axis=0)
    for n in names:
        z = (D[n] - D[n].mean()) / (D[n].std() + 1e-9)
        for (t, cap), v in D[n].items():
            y = key.get(S[n]["path"], {}).get("ground_truth", {}).get(cap, {}).get(t) if S[n]["split"] == "public" else None
            feat.append(dict(student=n, repo_id=S[n]["path"], family=fam, teacher=t, category=cap, famc_lift=v, famc_z=z[(t, cap)]))
            if y is not None: evalrows.append(dict(student=n, family=fam, teacher=t, cap=cap, v=v, z=z[(t, cap)], y=y))
F = pd.DataFrame(feat); F.to_csv(out / "behav_features.csv", index=False)
E = pd.DataFrame(evalrows)
print("\nfamily-centred lift vs key (public cells): AUC raw", round(roc_auc_score(E.y, E.v), 3), "AUC z", round(roc_auc_score(E.y, E.z), 3), "pos", int(E.y.sum()), "n", len(E))
for f, G in E.groupby("family"):
    if G.y.nunique() > 1: print(f"  {f}: AUC raw {roc_auc_score(G.y, G.v):.3f} z {roc_auc_score(G.y, G.z):.3f} pos {int(G.y.sum())}/{len(G)}")
