"""Checkpoint-in-isolation features (Henry 13:52: "signals computed from each checkpoint alone; the reference must be
derived from the student of interest"). No base model, no siblings, no family grouping. CPU, node-run.
Input: outputs/logprobs_always.parquet [model, teacher, id, category, mean_lp]. A_S(t,c) = the student's mean log-prob
of teacher t's c-text. Per (student, teacher, category):
  raw_z  = z of A_S(t,c) across teachers within (student, c)      -> teacher presence (confounded by teacher-generic likelihood)
  xcap   = A_S(t,c) - mean_{c' != c} A_S(t,c')                    -> the student is its own reference; teacher-generic cancels
  xcap_z = z of xcap across teachers within (student, c)          -> per-capability teacher; blind to a teacher used for all caps
Category "all" = raw_z of the student's mean over caps (no xcap).
Validation (labels used only here): public AUC per feature; top-1 vs always-large; then a leave-pair-out logistic per
capability on [global_prior_logit, raw_z, xcap_z] vs the global prior alone (Brier, no cut). The global prior is the
mean public label per (teacher, cap) over ALL public students (no family grouping), re-fit without the held-out pair.
  python isolation.py [--lp ../outputs/logprobs_always.parquet] [--out ../outputs/isolation_features.csv]"""
import argparse, json, pathlib
import numpy as np, pandas as pd

CAPS = ["reasoning", "math", "IF", "agentic"]; CONTROLS = ("1332faaf", "f1321ca9", "de732cc1")
TWINS = [("5ea7dcfd", "397bf05a"), ("fc7a68f0", "d3b3835d")]
HERE = pathlib.Path(__file__).resolve().parent

def roster(c):
    try:
        from genealogy.models import CHALLENGE_TEACHER_NAMES
        ts = list(CHALLENGE_TEACHER_NAMES)
    except Exception:
        ts = list(c.get("teacher_codenames") or [t["name"] for t in c["teachers"]])
    return [t for t in ts if t != "llama405"]

def zs(x):
    sd = x.std(ddof=0); return (x - x.mean()) / sd if sd > 0 else x * 0

def features(L, T):
    A = L.groupby(["model", "category", "teacher"]).mean_lp.mean().unstack("teacher").reindex(columns=T)
    rows = []
    for s in A.index.get_level_values(0).unique():
        M = A.loc[s].reindex(CAPS)                       # caps x teachers
        for c in CAPS:
            if M.loc[c].isna().all(): continue
            others = M.drop(index=c).mean(0)
            raw, xc = zs(M.loc[c]), zs(M.loc[c] - others)
            for t in T: rows.append(dict(student=s, teacher=t, category=c, raw_z=raw[t], xcap=(M.loc[c] - others)[t], xcap_z=xc[t]))
        allz = zs(M.mean(0))
        for t in T: rows.append(dict(student=s, teacher=t, category="all", raw_z=allz[t], xcap=np.nan, xcap_z=np.nan))
    return pd.DataFrame(rows)

def validate(root, c, F, T):
    from sklearn.metrics import roc_auc_score
    from sklearn.linear_model import LogisticRegression
    kp = root / "data/public_key_dev.json"  # node operator: EVAL_POLICY dev key
    if not kp.exists(): return
    name_of = {s["path"]: str(s["name"]) for sp in ("public", "private") for s in c["students"][sp]}
    lab = [dict(student=name_of.get(p, p.split("/")[-1][:8]), category=cat, teacher=t, y=int(d.get(t, 0)))
           for p, k in json.load(open(kp)).items() for cat, d in k["ground_truth"].items() for t in T]
    V = pd.DataFrame(lab); V = V[~V.student.str.startswith(CONTROLS)].merge(F, on=["student", "category", "teacher"])
    if V.empty: print("no public rows"); return
    print(f"\nPUBLIC ({V.student.nunique()} students, {len(V)} cells, {V.y.sum()} pos)  AUC: " +
          "  ".join(f"{f}={roc_auc_score(V.y, V[f].fillna(0)):.3f}" for f in ("raw_z", "xcap_z")))
    for cat in CAPS:
        D = V[V.category == cat]
        if D.y.nunique() == 2: print(f"   {cat:9s} raw_z={roc_auc_score(D.y, D.raw_z):.3f} xcap_z={roc_auc_score(D.y, D.xcap_z):.3f}")
    for f in ("raw_z", "xcap_z"):
        hit = lg = n = 0
        for _, D in V.groupby(["student", "category"]):
            if D.y.sum() == 0: continue
            n += 1; hit += int(D.sort_values(f).y.iloc[-1]); lg += int(D[D.teacher == "large"].y.sum() > 0)
        print(f"   top-1 by {f}: {hit}/{n} vs always-large {lg}/{n}")
    # leave-pair-out: global prior vs prior + isolation features
    pair = {a: f"{a}+{b}" for a, b in TWINS} | {b: f"{a}+{b}" for a, b in TWINS}
    V["fold"] = V.student.map(lambda s: pair.get(s, s))
    out = {"prior": [], "prior+iso": []}
    for fold in V.fold.unique():
        tr, te = V[V.fold != fold].copy(), V[V.fold == fold].copy()
        gp = tr.groupby(["category", "teacher"]).y.mean().clip(0.02, 0.98)
        for D in (tr, te): D["gp"] = np.log(D.set_index(["category", "teacher"]).index.map(gp).astype(float) / (1 - D.set_index(["category", "teacher"]).index.map(gp).astype(float)))
        out["prior"].append(((1 / (1 + np.exp(-te.gp.values))) - te.y.values) ** 2)
        preds = np.zeros(len(te))
        for cat in CAPS:
            mtr, mte = tr.category == cat, te.category == cat
            if mte.sum() == 0: continue
            X = ["gp", "raw_z", "xcap_z"]
            m = LogisticRegression(C=1.0, max_iter=1000).fit(tr.loc[mtr, X].fillna(0), tr.loc[mtr, "y"]) if tr.loc[mtr, "y"].nunique() == 2 else None
            preds[mte.values] = m.predict_proba(te.loc[mte, X].fillna(0))[:, 1] if m else 1 / (1 + np.exp(-te.loc[mte, "gp"].values))
        out["prior+iso"].append((preds - te.y.values) ** 2)
    print("   leave-pair-out Brier (no cut): " + "  ".join(f"{k}={np.concatenate(v).mean():.4f}" for k, v in out.items()) +
          "   (isolation-eligible: global prior + student-only features)")

def main():
    import yaml
    ap = argparse.ArgumentParser(); ap.add_argument("--root", default=str(HERE.parent))
    ap.add_argument("--lp", default=None); ap.add_argument("--out", default=None)
    a = ap.parse_args(); root = pathlib.Path(a.root).resolve(); c = yaml.safe_load(open(root / "config.yaml")); T = roster(c)
    L = pd.read_parquet(a.lp or root / "outputs/logprobs_always.parquet"); L["model"] = L.model.astype(str)
    L = L[L.teacher.isin(T) & L.category.isin(CAPS)]
    F = features(L, T)
    out = pathlib.Path(a.out) if a.out else root / "outputs/isolation_features.csv"; out.parent.mkdir(parents=True, exist_ok=True)
    F.to_csv(out, index=False); print(f"wrote {out}: {F.student.nunique()} models (every scored model, bases included; filter on join)")
    validate(root, c, F, T)

if __name__ == "__main__":
    main()
