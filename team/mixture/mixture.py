"""Base-free sibling mixture (PREREG Addendum 3). No base/reference model is used.
For each family, (teacher T, capability c): siblings' raw log-probs of T's c-text -> double-centred sibling null -> z ->
2-component shared-variance Gaussian mixture (MAP EM) -> p_mix = P(high component) = "distilled from T for c".

  python mixture.py [--lp ../outputs/logprobs_always.parquet] [--families gemma4_unified_text,apertus1p5_text,gemma4_text,gpt_oss]
                    [--exclude de732cc1] [--cohort ../outputs/cohort] [--twin-cos 0.999] [--out ../outputs/mixture_features.csv]
Run from lineage/src (needs config.yaml at ../config.yaml and data/public_key.json). CPU only, seconds.
Output: outputs/mixture_features.csv [student, family, unit, teacher, category, x, z_sib, p_mix, n_units, method]
Prints validation (labels are used ONLY here): public AUC and Brier vs leave-out family prior, primary = gemma4_unified_text,
then GO/NO-GO per the pre-declared criterion (p_mix Brier < prior Brier on primary cells, zero-below 0.1 applied)."""
import argparse, json, math, pathlib, sys
import numpy as np, pandas as pd

CAPS = ["reasoning", "math", "IF", "agentic"]
CONTROLS = ("1332faaf", "f1321ca9")
PRIMARY = "gemma4_unified_text"
HERE = pathlib.Path(__file__).resolve().parent

def load_cfg(root):
    import yaml
    c = yaml.safe_load(open(root / "config.yaml"))
    for sp in ("public", "private"):
        for s in c["students"].get(sp) or []:
            s["name"] = str(s["name"]); s["split"] = sp
    return c

def roster(c):
    try:
        from genealogy.models import CHALLENGE_TEACHER_NAMES
        ts = list(CHALLENGE_TEACHER_NAMES)
    except Exception:
        ts = list(c.get("teacher_codenames") or [t["name"] for t in c["teachers"]])
    return [t for t in ts if t != "llama405"]

def twin_units(members, sim_path, thr):
    """union-find over cosine >= thr -> {student: unit name}"""
    parent = {m: m for m in members}
    def find(a):
        while parent[a] != a: parent[a] = parent[parent[a]]; a = parent[a]
        return a
    if sim_path and sim_path.exists():
        S = pd.read_csv(sim_path, index_col=0); S.index = S.index.map(str); S.columns = S.columns.map(str)
        for i in members:
            for j in members:
                if i < j and i in S.index and j in S.columns and S.loc[i, j] >= thr:
                    parent[find(i)] = find(j)
    else:
        print(f"  (no {sim_path}; no twin collapse)")
    groups = {}
    for m in members: groups.setdefault(find(m), []).append(m)
    return {m: "+".join(sorted(g)) for g in groups.values() for m in g}

def em_mixture(z, a=1.0, b=3.0, var_floor=0.05, iters=300):
    z = np.asarray(z, float); n = len(z)
    mu0, mu1 = float(np.median(z)), float(z.max()); var = max(float(z.var()) / 2, var_floor); pi = 0.2
    for _ in range(iters):
        l1 = pi * np.exp(-(z - mu1) ** 2 / (2 * var)); l0 = (1 - pi) * np.exp(-(z - mu0) ** 2 / (2 * var))
        r = l1 / np.maximum(l1 + l0, 1e-300)
        pi = (r.sum() + a - 1) / (n + a + b - 2)
        if r.sum() > 1e-9: mu1 = float((r * z).sum() / r.sum())
        if (1 - r).sum() > 1e-9: mu0 = float(((1 - r) * z).sum() / (1 - r).sum())
        if mu1 < mu0: mu1 = mu0
        var = max(float((r * (z - mu1) ** 2 + (1 - r) * (z - mu0) ** 2).sum() / n), var_floor)
    return r

def fit_family(L, fam, members, units, teachers):
    """L: rows for members. Returns df per (unit, teacher, cat)."""
    X = L.assign(unit=L.model.map(units)).groupby(["unit", "teacher", "category"]).mean_lp.mean().reset_index()
    out = []
    for cat in CAPS:
        M = X[X.category == cat].pivot(index="unit", columns="teacher", values="mean_lp")
        M = M[[t for t in teachers if t in M.columns]].dropna(axis=0, how="any")
        if M.shape[0] < 2 or M.shape[1] < 2: continue
        R = M.sub(M.mean(1), axis=0); R = R.sub(R.mean(0), axis=1)          # double-centre (grand mean is 0 after both)
        Z = (R - R.mean(0)) / R.std(0, ddof=0).replace(0, np.nan)
        n = M.shape[0]
        for t in M.columns:
            z = Z[t].fillna(0).values
            if n >= 6: p, meth = em_mixture(z), "em"
            else: p, meth = 1 / (1 + np.exp(-2 * (z - 1.5))), "sigmoid_smalln"
            for u, x, zz, pp in zip(M.index, M[t].values, z, p):
                out.append(dict(family=fam, unit=u, teacher=t, category=cat, x=x, z_sib=zz, p_mix=float(pp),
                                p_z=float(1 / (1 + np.exp(-2 * (zz - 1.5)))), n_units=n, method=meth))
    return pd.DataFrame(out)

def labels(root, c):
    kp = root / (c.get("answer_key") or "data/public_key.json")
    name_of = {s["path"]: s["name"] for sp in ("public", "private") for s in c["students"][sp]}
    if not kp.exists(): return {}
    return {name_of.get(p, p.split("/")[-1][:8]): k["ground_truth"] for p, k in json.load(open(kp)).items()}

def prior_for(held, fam_of, lab, teachers, K=1.0):
    """family prior without `held` (and without its twins/units handled by caller), shrunk to the global mean"""
    pool = [s for s in lab if s != held and not s.startswith(CONTROLS)]
    glob = {(c_, t): np.mean([lab[s][c_].get(t, 0) for s in pool]) for c_ in CAPS for t in teachers}
    fam = [s for s in pool if fam_of.get(s) == fam_of.get(held)]
    out = {}
    for c_ in CAPS:
        for t in teachers:
            fm = np.mean([lab[s][c_].get(t, 0) for s in fam]) if fam else glob[(c_, t)]
            out[(c_, t)] = (len(fam) * fm + K * glob[(c_, t)]) / (len(fam) + K)
    return out

def validate(F, lab, fam_of, units_all, teachers, zero_below=0.1):
    from sklearn.metrics import roc_auc_score
    rows = []
    for s, gt in lab.items():
        if s.startswith(CONTROLS) or s not in units_all: continue
        held = {s}  # leave-pair-out: also hold out twins of s (same unit)
        twins = [m for m, u in units_all.items() if u == units_all[s] and m != s]
        pr = prior_for(s, fam_of, {k: v for k, v in lab.items() if k not in twins}, teachers)
        sub = F[F.student == s]
        for r in sub.itertuples():
            rows.append(dict(student=s, family=r.family, teacher=r.teacher, category=r.category,
                             y=int(gt.get(r.category, {}).get(r.teacher, 0)), p_mix=r.p_mix, p_z=r.p_z, p_prior=pr[(r.category, r.teacher)]))
    V = pd.DataFrame(rows)
    if V.empty: print("no labelled public cells scored"); return None
    zb = lambda p: p * (p >= zero_below)
    def report(D, name):
        auc = lambda col: roc_auc_score(D.y, D[col]) if D.y.nunique() == 2 else float("nan")
        def br(col, cut):
            p = D[col] * (D[col] >= zero_below) if cut else D[col]
            return float(((p - D.y) ** 2).mean())
        print(f"  {name:28s} cells={len(D):3d} pos={int(D.y.sum()):2d}  AUC mix={auc('p_mix'):.3f} z={auc('p_z'):.3f} prior={auc('p_prior'):.3f}"
              f" | Brier cut<{zero_below}: mix={br('p_mix',1):.4f} z={br('p_z',1):.4f} prior={br('p_prior',1):.4f}"
              f" | no cut: mix={br('p_mix',0):.4f} z={br('p_z',0):.4f} prior={br('p_prior',0):.4f}")
        return br("p_mix", 1), br("p_prior", 1)
    print("\nVALIDATION (public labels used only here):")
    for fam, D in V.groupby("family"): report(D, fam)
    report(V, "ALL families (secondary)")
    P = V[V.family == PRIMARY]
    if P.empty: print(f"\nGATE: no primary ({PRIMARY}) cells -> cannot evaluate"); return V
    bm, bp = report(P, f"PRIMARY {PRIMARY}")
    print(f"\nGATE (Addendum 3, declared: p_mix, cut 0.1): p_mix Brier {bm:.4f} vs prior {bp:.4f} -> {'GO' if bm < bp else 'NO-GO'}")
    print("  (also shown above: p_z = simple double-centred-z fallback, sigmoid(2(z-1.5)), no EM; and Brier with no cut)")
    for cat in CAPS:
        D = P[P.category == cat]
        if len(D): print(f"    {cat:9s} top-1 by p_mix: " + ", ".join(
            f"{s}:{D[D.student == s].sort_values('p_mix').teacher.iloc[-1]}{'*' if D[(D.student == s)].sort_values('p_mix').y.iloc[-1] else ''}"
            for s in sorted(D.student.unique())))
    return V

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=str(HERE.parent)); ap.add_argument("--lp", default=None)
    ap.add_argument("--families", default="gemma4_unified_text,apertus1p5_text,gemma4_text,gpt_oss")
    ap.add_argument("--exclude", default="de732cc1"); ap.add_argument("--cohort", default=None)
    ap.add_argument("--twin-cos", type=float, default=0.999); ap.add_argument("--out", default=None)
    a = ap.parse_args(); root = pathlib.Path(a.root).resolve()
    c = load_cfg(root); teachers = roster(c)
    lp = pathlib.Path(a.lp) if a.lp else root / "outputs/logprobs_always.parquet"
    L = pd.read_parquet(lp); L["model"] = L.model.astype(str)
    L = L[L.teacher.isin(teachers) & L.category.isin(CAPS)]
    cohort = pathlib.Path(a.cohort) if a.cohort else root / "outputs/cohort"
    studs = [s for sp in ("public", "private") for s in c["students"][sp]]
    fam_of = {s["name"]: s.get("family") for s in studs}
    excl = set(x for x in a.exclude.split(",") if x)
    frames, units_all = [], {}
    for fam in a.families.split(","):
        members = [s["name"] for s in studs if s.get("family") == fam and not s["name"].startswith(CONTROLS)
                   and s["name"] not in excl and s["name"] in set(L.model)]
        print(f"[{fam}] {len(members)} scored non-control students")
        if len(members) < 2: continue
        units = twin_units(members, cohort / f"sim_{fam}.csv", a.twin_cos); units_all.update(units)
        nu = len(set(units.values()))
        if nu < len(members): print(f"  twin units: {[u for u in set(units.values()) if '+' in u]}")
        F = fit_family(L[L.model.isin(members)], fam, members, units, teachers)
        if F.empty: continue
        F = pd.concat([F[F.unit == u].assign(student=m) for m, u in units.items()], ignore_index=True)
        print(f"  units={nu} method={F.method.iloc[0]} mean p_mix={F.p_mix.mean():.3f} cells with p_mix>=0.5: {(F.p_mix >= .5).sum()}")
        frames.append(F)
    if not frames: sys.exit("nothing fitted")
    F = pd.concat(frames, ignore_index=True)[["student", "family", "unit", "teacher", "category", "x", "z_sib", "p_mix", "p_z", "n_units", "method"]]
    out = pathlib.Path(a.out) if a.out else root / "outputs/mixture_features.csv"; out.parent.mkdir(exist_ok=True, parents=True)
    F.to_csv(out, index=False); print("wrote", out, len(F), "rows")
    validate(F, labels(root, c), fam_of, units_all, teachers)

if __name__ == "__main__":
    main()
