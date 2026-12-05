"""Turn raw scores into features, evaluate on the public answer key, predict private students.
Feature per (student, teacher[, category]):
  lift      = mean_lp(student) - mean_lp(base)        (falls back to student z-score across teachers if no base)
  lift_z    = lift standardised across teachers for that student
  + prefill match16 / len_ratio if outputs/prefill.parquet exists
Answer key is normalised by load_key(); EDIT IT once the organizers' format is known."""
import json, numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from common import cfg, all_students, ROOT

def load_key(path, name_of=None):
    """Return long df [student, teacher, category, label, tokens].
    Organizer format: {repo: {ground_truth: {cat: {teacher: 0/1}}, token_ground_truth: {cat: {teacher: M}}}}."""
    k = json.load(open(path)); rows = []; name_of = name_of or {}
    first = next(iter(k.values()))
    if isinstance(first, dict) and "ground_truth" in first:
        for repo, d in k.items():
            for cat, tv in d["ground_truth"].items():
                for t, y in tv.items():
                    rows.append(dict(student=name_of.get(repo, repo), teacher=t, category=cat, label=int(y),
                                     tokens=d.get("token_ground_truth", {}).get(cat, {}).get(t, np.nan)))
        return pd.DataFrame(rows)
    for s, d in k.items():
        for t, v in d.items():
            if isinstance(v, dict):
                for cat, x in v.items():
                    rows.append(dict(student=s, teacher=t, category=cat, label=int(bool(x)), tokens=x if isinstance(x, (int, float)) else np.nan))
            else:
                rows.append(dict(student=s, teacher=t, category="all", label=int(bool(v)), tokens=v if isinstance(v, (int, float)) and not isinstance(v, bool) else np.nan))
    return pd.DataFrame(rows)

def features(c):
    lp = pd.read_parquet(ROOT / "outputs/logprobs.parquet")
    base_of = {s["name"]: s.get("base") for s in all_students(c)}
    agg = lp.groupby(["model", "teacher", "category"]).mean_lp.mean().unstack("category")
    agg["all"] = lp.groupby(["model", "teacher"]).mean_lp.mean()
    rows = []
    for s, b in base_of.items():
        if s not in agg.index.get_level_values(0): continue
        S = agg.loc[s]
        L = S - agg.loc[b] if (b and b in agg.index.get_level_values(0)) else S - S.mean()
        Z = (L - L.mean()) / (L.std() + 1e-9)
        for t in S.index:
            r = dict(student=s, teacher=t)
            for col in S.columns:
                r[f"lift_{col}"] = L.loc[t, col]; r[f"z_{col}"] = Z.loc[t, col]
            rows.append(r)
    F = pd.DataFrame(rows)
    pf = ROOT / "outputs/prefill.parquet"
    if pf.exists():
        p = pd.read_parquet(pf).groupby(["model", "teacher"])[["match16", "len_ratio"]].mean().reset_index().rename(columns={"model": "student"})
        F = F.merge(p, on=["student", "teacher"], how="left")
    return F.fillna(0)

def main():
    c = cfg(); F = features(c)
    pub = {s["name"] for s in c["students"]["public"]}; priv = {s["name"] for s in c["students"]["private"]}
    key = load_key(ROOT / c["answer_key"], {s["path"]: s["name"] for s in all_students(c)}); ky = key[key.category.isin(["all"])] if (key.category == "all").any() \
        else key.groupby(["student", "teacher"]).label.max().reset_index()
    D = F[F.student.isin(pub)].merge(ky[["student", "teacher", "label"]], on=["student", "teacher"], how="left").fillna({"label": 0})
    cols = [k for k in F.columns if k not in ("student", "teacher")]
    # 0) raw baseline: lift_all alone
    print("AUC lift_all alone:", round(roc_auc_score(D.label, D["lift_all"]), 3))
    # 1) leave-one-student-out logistic regression
    preds = []
    for s in sorted(pub):
        tr, te = D[D.student != s], D[D.student == s]
        if tr.label.nunique() < 2: continue
        m = LogisticRegression(C=0.5, max_iter=2000, class_weight="balanced").fit(tr[cols], tr.label)
        preds.append(te.assign(p=m.predict_proba(te[cols])[:, 1]))
    P = pd.concat(preds); print("LOSO AUC ensemble:", round(roc_auc_score(P.label, P.p), 3))
    # per-capability AUC using category-specific z (if key has categories)
    if (key.category != "all").any():
        for cat in c["categories"]:
            kc = key[key.category == cat]
            Dc = F[F.student.isin(pub)].merge(kc[["student", "teacher", "label"]], on=["student", "teacher"], how="inner")
            if Dc.label.nunique() == 2 and f"z_{cat}" in Dc:
                print(f"AUC {cat} via z_{cat}:", round(roc_auc_score(Dc.label, Dc[f"z_{cat}"]), 3))
    # final model on all public, predict private
    m = LogisticRegression(C=0.5, max_iter=2000, class_weight="balanced").fit(D[cols], D.label)
    Q = F[F.student.isin(priv)].copy(); Q["p"] = m.predict_proba(Q[cols])[:, 1]
    sub = {s: {t: round(float(p), 4) for t, p in zip(g.teacher, g.p)} for s, g in Q.groupby("student")}
    # capability matrix: teacher prob x softmax over category-specific z
    caps = {}
    for s, g in Q.groupby("student"):
        caps[s] = {}
        for _, r in g.iterrows():
            zs = np.array([r.get(f"z_{cat}", 0) for cat in c["categories"]]); w = np.exp(zs) / np.exp(zs).sum()
            caps[s][r.teacher] = {cat: round(float(r.p * min(1, 2 * wi * len(w) / 2)), 4) for cat, wi in zip(c["categories"], w)}
    (ROOT / "outputs").mkdir(exist_ok=True)
    json.dump(sub, open(ROOT / "outputs/submission_teachers.json", "w"), indent=1)
    json.dump(caps, open(ROOT / "outputs/submission_capabilities.json", "w"), indent=1)
    long = [dict(student=s, teacher=t, category=cat, p=v) for s, d in caps.items() for t, cd in d.items() for cat, v in cd.items()]
    pd.DataFrame(long).to_parquet(ROOT / "outputs/pred_long.parquet")
    print("wrote outputs/pred_long.parquet -> run src/submit.py --dry-run")

if __name__ == "__main__":
    main()
