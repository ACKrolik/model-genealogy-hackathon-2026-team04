"""Writeup figures. A figure whose inputs are missing is skipped with a note. Writes PNGs to outputs/figures/.
  python make_figures.py [--root ..] [--out outputs/figures]
Inputs (relative to --root, the lineage dir holding config.yaml):
  1. genealogy_<family>.png  <- outputs/cohort/sim_<family>.csv (cohort_delta.py) + data/public_key.json
     Average-linkage dendrogram on 1 - cosine of the weight-delta sketches. Public students are labelled with their
     answer-key teachers per capability (R/M/IF/A); controls are marked.
  2. lift_vs_gda.png         <- lift table + outputs/gda_features.csv. The lift table comes from outputs/lift_table.csv
     (`python score_likelihood.py --table --csv ../outputs/lift_table.csv`); otherwise it is built from
     outputs/logprobs.parquet via score_likelihood.lift_table if importable. x = lift z-scored across teachers within
     (student, category); y = gda_cos z. Points are coloured by the public answer key. Spearman rho is shown:
     "likelihood lift is first-order GDA", since a student's log-prob gain on T's text ~ <delta, -grad_T>.
  3. ablation.png            <- outputs/ablation_loso.csv (NOVA make_submission.py): LOSO AUC per feature set x
     capability, plus the mean Brier score. The chosen set is highlighted.
  4. scout_vs_lift.png       <- outputs/scout_features.csv + lift table (same idea, for the reference-free witness), optional."""
import argparse, json, pathlib, sys
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

CAPS = ["reasoning", "math", "IF", "agentic"]; SHORT = {"reasoning": "R", "math": "M", "IF": "IF", "agentic": "A"}
CONTROLS = ("1332faaf", "f1321ca9")

def load_cfg(root):
    import yaml
    return yaml.safe_load(open(root / "config.yaml"))

def key_labels(root, c):
    """{student name: {cap: [teachers]}} from the public key."""
    kp = root / (c.get("answer_key") or "data/public_key.json")
    if not kp.exists(): return {}
    name_of = {s["path"]: s["name"] for sp in ("public", "private") for s in (c["students"].get(sp) or [])}
    out = {}
    for path, k in json.load(open(kp)).items():
        out[name_of.get(path, path.split("/")[-1][:8])] = {cap: sorted(t for t, v in d.items() if v) for cap, d in k.get("ground_truth", {}).items()}
    return out

def skip(msg): print("SKIP", msg)

def fig_genealogy(root, out, labels):
    from scipy.cluster.hierarchy import linkage, dendrogram
    from scipy.spatial.distance import squareform
    files = sorted((root / "outputs/cohort").glob("sim_*.csv"))
    if not files: return skip("genealogy: no outputs/cohort/sim_*.csv")
    for f in files:
        fam = f.stem[4:]; S = pd.read_csv(f, index_col=0); names = [str(x) for x in S.index]
        if len(names) < 3: skip(f"genealogy {fam}: {len(names)} members"); continue
        D = np.clip(1 - S.values, 0, None); D = (D + D.T) / 2; np.fill_diagonal(D, 0)
        Z = linkage(squareform(D, checks=False), "average")
        def lab(n):
            n8 = n[:8]
            if n8.startswith(CONTROLS): return f"{n8} [control]"
            if n8 in labels:
                return f"{n8}  " + " ".join(f"{SHORT[c]}:{'+'.join(labels[n8].get(c) or ['-'])}" for c in CAPS)
            return n8
        fig, ax = plt.subplots(figsize=(9, 0.38 * len(names) + 1.4))
        dendrogram(Z, labels=[lab(n) for n in names], orientation="right", ax=ax, color_threshold=0, above_threshold_color="#555")
        for t in ax.get_yticklabels():
            txt = t.get_text()
            if "[control]" in txt: t.set_color("#888")
            elif "  " in txt: t.set_color("#1f5fbf"); t.set_fontweight("bold")
        ax.set_xlabel("1 - cosine of weight-delta sketches\n(blue = public student, answer-key teachers per R/M/IF/A)"); ax.set_title(f"Weight-delta genealogy: {fam}")
        fig.tight_layout(); p = out / f"genealogy_{fam}.png"; fig.savefig(p, dpi=150); plt.close(fig); print("wrote", p)

def lift_table(root):
    p = root / "outputs/lift_table.csv"
    if p.exists(): return pd.read_csv(p)
    lp = root / "outputs/logprobs.parquet"
    if lp.exists():
        try:
            sys.path.insert(0, str(root / "src"))
            from score_likelihood import lift_table as lt
            from common import cfg
            return lt(cfg(), pd.read_parquet(lp))
        except Exception as e:
            print(f"(could not build lift table from logprobs.parquet: {type(e).__name__}: {e})")
    return None

def zwithin(df, col):
    return df.groupby(["student", "category"])[col].transform(lambda x: (x - x.mean()) / (x.std(ddof=0) or 1))

def scatter(df, xcol, ycol, labels, title, xl, yl, path):
    from scipy.stats import spearmanr
    def lab(r):
        if r.student[:8] not in labels: return "unlabelled"
        return "true teacher" if r.teacher in (labels[r.student[:8]].get(r.category) or []) else "public, not teacher"
    df = df.assign(kind=[lab(r) for r in df.itertuples()])
    fig, ax = plt.subplots(figsize=(6.4, 5))
    for k, st in [("unlabelled", dict(c="#bbb", s=10, alpha=.5)), ("public, not teacher", dict(c="#6a8fc7", s=16, alpha=.7)),
                  ("true teacher", dict(c="#d1495b", s=34, marker="*"))]:
        d = df[df.kind == k]
        if len(d): ax.scatter(d[xcol], d[ycol], label=f"{k} (n={len(d)})", **st)
    ok = df[[xcol, ycol]].dropna(); rho = spearmanr(ok[xcol], ok[ycol]).statistic if len(ok) > 2 else np.nan
    ax.axhline(0, c="#ddd", lw=.8, zorder=0); ax.axvline(0, c="#ddd", lw=.8, zorder=0)
    ax.set_xlabel(xl); ax.set_ylabel(yl); ax.set_title(f"{title}\nSpearman rho = {rho:.2f} over {len(ok)} (student, teacher, cap) cells")
    ax.legend(fontsize=8, loc="best"); fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig); print("wrote", path)

def fig_lift_vs(root, out, labels, L, feat_file, col, name, fname, ylab):
    f = root / feat_file
    if L is None: return skip(f"{fname}: no lift table (outputs/lift_table.csv or logprobs.parquet)")
    if not f.exists(): return skip(f"{fname}: no {feat_file}")
    G = pd.read_csv(f); L = L[L.category.isin(CAPS)].copy(); G = G[G.category.isin(CAPS)].copy()
    L["lift_z"] = zwithin(L, "lift")
    if col not in G: return skip(f"{fname}: column {col} missing in {feat_file}")
    G[col + "_zz"] = zwithin(G, col)
    M = L.merge(G[["student", "teacher", "category", col + "_zz"]], on=["student", "teacher", "category"])
    if M.empty: return skip(f"{fname}: no overlapping (student, teacher, category) rows")
    scatter(M, "lift_z", col + "_zz", labels, name, "likelihood lift (z across teachers)", ylab, out / fname)

def fig_ablation(root, out):
    f = root / "outputs/ablation_loso.csv"
    if not f.exists(): return skip("ablation: no outputs/ablation_loso.csv")
    T = pd.read_csv(f); sets = list(dict.fromkeys(T["set"])); caps = [c for c in CAPS if c in set(T.cap)]
    chosen = set(T.loc[T.get("chosen", pd.Series(False, index=T.index)).astype(bool), "set"])
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4.2), gridspec_kw=dict(width_ratios=[3, 1.3]))
    w = 0.8 / max(len(sets), 1); x = np.arange(len(caps)); cmap = plt.get_cmap("tab10")
    for i, s in enumerate(sets):
        g = T[T["set"] == s].set_index("cap")
        a1.bar(x + i * w - 0.4 + w / 2, [g.auc.get(c, np.nan) for c in caps], w, label=s + (" (chosen)" if s in chosen else ""),
               color=cmap(i % 10), edgecolor="black" if s in chosen else "none", lw=1.5)
    a1.axhline(0.5, c="#999", ls="--", lw=.8); a1.set_xticks(x); a1.set_xticklabels(caps); a1.set_ylim(0, 1.02)
    a1.set_ylabel("LOSO AUC (public students)"); a1.set_title("Feature-set ablation, leave-one-student-out"); a1.legend(fontsize=7, ncol=2)
    mb = T.groupby("set", sort=False).brier.mean().reindex(sets)
    a2.barh(range(len(sets)), mb.values, color=[cmap(i % 10) for i in range(len(sets))],
            edgecolor=["black" if s in chosen else "none" for s in sets], lw=1.5)
    a2.set_yticks(range(len(sets))); a2.set_yticklabels(sets, fontsize=8); a2.invert_yaxis(); a2.set_xlabel("mean Brier (lower = better)")
    fig.tight_layout(); p = out / "ablation.png"; fig.savefig(p, dpi=150); plt.close(fig); print("wrote", p)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=str(pathlib.Path(__file__).resolve().parents[1]), help="lineage dir with config.yaml")
    ap.add_argument("--out", default=None)
    a = ap.parse_args(); root = pathlib.Path(a.root).resolve()
    out = pathlib.Path(a.out) if a.out else root / "outputs/figures"; out.mkdir(parents=True, exist_ok=True)
    c = load_cfg(root); labels = key_labels(root, c); L = lift_table(root)
    for fn in (lambda: fig_genealogy(root, out, labels),
               lambda: fig_lift_vs(root, out, labels, L, "outputs/gda_features.csv", "gda_cos", "Likelihood lift vs Gradient-Delta Alignment", "lift_vs_gda.png", "GDA cosine (z across teachers)"),
               lambda: fig_lift_vs(root, out, labels, L, "outputs/scout_features.csv", "scout_z", "Likelihood lift vs reference-free PoS witness", "scout_vs_lift.png", "SCOUT-PoS score (z across teachers)"),
               lambda: fig_ablation(root, out)):
        try: fn()
        except Exception as e: print(f"FAILED figure: {type(e).__name__}: {e}")

if __name__ == "__main__":
    main()
