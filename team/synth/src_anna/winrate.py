"""Per-prompt teacher win rate (after Rawat et al., arXiv 2607.09692). CPU, node-run.
For each (student s, probe id): residual r_t = mean_lp(s, t, id) - baseline(t, id) for each teacher t, where
  baseline = median over s's family siblings (leave-self-out, controls excluded) of mean_lp(sib, t, id)  [default, reference-free]
           | mean_lp(base(s), t, id)                                                                    [--baseline base]
The teacher with the largest residual wins that probe. Pairing within a prompt cancels the generic distilled-vs-base shift
and each prompt's difficulty. Per (student, teacher, category):
  wr      = share of probes where t ranks 1st (only probes where every roster teacher has a score)
  wr_logp = -log10 exact one-sided binomial p-value of the wins vs chance 1/K (K = number of teachers)
  margin  = mean over probes of r_t - max_{t' != t} r_t'   (> 0 when t wins; the size of the lead or deficit)
Category "all" pools the 4 categories.
  python winrate.py [--lp ../outputs/logprobs_always.parquet] [--baseline siblings|base] [--out ../outputs/winrate_features.csv]
Output columns: student, family, teacher, category, n, wins, wr, wr_logp, margin.
Prints a public validation (labels used only there): AUC of wr / margin / wr_logp vs the key, and top-1 by wr vs 'always large'."""
import argparse, json, math, pathlib, sys
import numpy as np, pandas as pd

CAPS = ["reasoning", "math", "IF", "agentic"]
CONTROLS = ("1332faaf", "f1321ca9", "de732cc1")
HERE = pathlib.Path(__file__).resolve().parent

def load_cfg(root):
    import yaml
    c = yaml.safe_load(open(root / "config.yaml"))
    for sp in ("public", "private"):
        for s in c["students"].get(sp) or []: s["name"] = str(s["name"])
    return c

def roster(c):
    try:
        from genealogy.models import CHALLENGE_TEACHER_NAMES
        ts = list(CHALLENGE_TEACHER_NAMES)
    except Exception:
        ts = list(c.get("teacher_codenames") or [t["name"] for t in c["teachers"]])
    return [t for t in ts if t != "llama405"]

def binom_sf(k, n, p):
    """P(X >= k), X ~ Bin(n, p), exact"""
    if k <= 0: return 1.0
    return min(1.0, sum(math.comb(n, i) * p ** i * (1 - p) ** (n - i) for i in range(k, n + 1)))

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=str(HERE.parent)); ap.add_argument("--lp", default=None)
    ap.add_argument("--baseline", choices=["siblings", "base"], default="siblings")
    ap.add_argument("--min-siblings", type=int, default=2); ap.add_argument("--out", default=None)
    a = ap.parse_args(); root = pathlib.Path(a.root).resolve(); c = load_cfg(root); T = roster(c); K = len(T)
    L = pd.read_parquet(a.lp or root / "outputs/logprobs_always.parquet"); L["model"] = L.model.astype(str)
    L = L[L.teacher.isin(T) & L.category.isin(CAPS)]
    W = L.pivot_table(index=["model", "category", "id"], columns="teacher", values="mean_lp").reindex(columns=T)
    studs = [s for sp in ("public", "private") for s in c["students"][sp]]
    fam_of = {s["name"]: s.get("family") for s in studs}
    bases = c.get("bases") or {}; path2name = {s["path"]: s["name"] for s in studs}
    scored = set(W.index.get_level_values(0))
    rows = []
    for s in studs:
        n_ = s["name"]
        if n_ not in scored or n_.startswith(CONTROLS[:2]): continue
        if s.get("family") in (None, "unknown"): print(f"skip {n_}: family unknown (weights-only); set its family in config.yaml"); continue
        S = W.loc[n_]
        if a.baseline == "base":
            b = bases.get(s.get("family")); b = path2name.get(b, b)
            if not b or str(b) not in scored: print(f"skip {n_}: base {b} not scored"); continue
            B = W.loc[str(b)].reindex(S.index)
        else:
            sib = [x["name"] for x in studs if x.get("family") == s.get("family") and x["name"] != n_
                   and x["name"] in scored and not x["name"].startswith(CONTROLS)]
            if len(sib) < a.min_siblings: print(f"skip {n_}: {len(sib)} scored siblings"); continue
            B = pd.concat([W.loc[x].reindex(S.index) for x in sib], keys=sib).groupby(level=[1, 2]).median().reindex(S.index)
        R = (S - B).dropna(how="any")        # only probes where every teacher (and baseline) is present
        if R.empty: continue
        arr = R.values; win = arr.argmax(1)
        best_other = np.array([[np.max(np.delete(r, j)) for j in range(K)] for r in arr])
        marg = arr - best_other
        cats = R.index.get_level_values(0)
        for cat in CAPS + ["all"]:
            m = np.ones(len(R), bool) if cat == "all" else (cats == cat)
            n = int(m.sum())
            if n == 0: continue
            for j, t in enumerate(T):
                w = int((win[m] == j).sum())
                rows.append(dict(student=n_, family=s.get("family"), teacher=t, category=cat, n=n, wins=w, wr=w / n,
                                 wr_logp=-math.log10(max(binom_sf(w, n, 1 / K), 1e-300)), margin=float(marg[m, j].mean())))
    F = pd.DataFrame(rows)
    if F.empty: sys.exit("no rows")
    out = pathlib.Path(a.out) if a.out else root / "outputs/winrate_features.csv"; out.parent.mkdir(parents=True, exist_ok=True)
    F.to_csv(out, index=False); print(f"wrote {out}: {F.student.nunique()} students, baseline={a.baseline}")
    validate(root, c, F, T)

def validate(root, c, F, T):
    from sklearn.metrics import roc_auc_score
    kp = root / (c.get("answer_key") or "data/public_key.json")
    if not kp.exists(): return
    name_of = {s["path"]: s["name"] for sp in ("public", "private") for s in c["students"][sp]}
    rows = []
    for p, k in json.load(open(kp)).items():
        st = name_of.get(p, p.split("/")[-1][:8])
        for cat, d in k["ground_truth"].items():
            for t in T:
                rows.append(dict(student=st, category=cat, teacher=t, y=int(d.get(t, 0))))
    V = pd.DataFrame(rows).merge(F, on=["student", "category", "teacher"])
    if V.empty or V.y.nunique() < 2: print("no labelled public rows to validate"); return
    print(f"\nPUBLIC VALIDATION ({V.student.nunique()} students, {len(V)} cells, {V.y.sum()} positive):")
    print("  AUC  " + "  ".join(f"{col}={roc_auc_score(V.y, V[col]):.3f}" for col in ("wr", "margin", "wr_logp")))
    for fam, D in V.groupby("family"):
        if D.y.nunique() == 2: print(f"    {fam:22s} AUC wr={roc_auc_score(D.y, D.wr):.3f} margin={roc_auc_score(D.y, D.margin):.3f}")
    hit = lg = n = 0
    for (st, cat), D in V.groupby(["student", "category"]):
        if D.y.sum() == 0: continue
        n += 1; top = D.sort_values(["wr", "margin"]).teacher.iloc[-1]
        hit += int(D[D.teacher == top].y.iloc[0]); lg += int(D[D.teacher == "large"].y.iloc[0]) if "large" in set(D.teacher) else 0
    print(f"  top-1 by wr: {hit}/{n}   vs 'always large': {lg}/{n}   (chance ~{n / len(T):.1f})")

if __name__ == "__main__":
    main()
