"""Lifts (+ family prior) -> per-capability teacher probabilities (+ token amounts) -> submission JSON -> dry run.

Usage (from lineage/src, with TEAM_API_KEY and GENEALOGY_SERVER_URL loaded from ~/.genealogy.env):
    python make_submission.py                       # fit, print LOSO metrics, write JSON, DRY RUN on public students
    python make_submission.py --no-submit           # fit + write JSON only (no server call)
    python make_submission.py --method prior        # prior only (no lifts needed), e.g. before scoring finishes
    python make_submission.py --amounts none        # probabilities only, no token AmountPredictions
    python make_submission.py --official --approved-by Anna   # ALL students, uses a submission slot
    python make_submission.py --official --approved-by Anna --retry   # reuse last idempotency key after a network error
Ensemble (task G):
    python make_submission.py --features ../outputs/cohort/cohort_features.csv ../outputs/scout_features.csv ../outputs/gda_features.csv
    (default: those paths if they exist). Each CSV is per cell [student|repo_id, teacher, category, numeric cols...];
    category 'all' rows become '<col>_all' features. It prints a leave-PAIR-out ablation table (twins held out together) (AUC / Brier per
    capability for prior, lift, lift+<each file>, all), writes outputs/ablation_loso.csv, and uses the set with the
    lowest LOSO mean Brier (or --feature-set NAME). Missing files/columns/unknown ids -> warning + skip.
Options: --method lift|prior (default lift: falls back to prior for anything unscored)
         --amounts none|confident (default none; confident: cells with p >= --amount-threshold carry {mean, variance}
                                    instead of p; the README allows a cell to be a probability OR an amount)
         --tag NAME (label in results.md / output filenames), --prior PATH (ATLAS's prior_official.json),
         --scores PATH (default outputs/logprobs.parquet), --results PATH (default <repo>/results.md)

Model (per capability, trained on the labelled public students; controls excluded):
    logit P(teacher taught capability c) = LR([z_c, z_all, prior_logit_c])
    z_c        = lift for capability c standardised across teachers within the student
    prior_logit= logit of the family-mean public label (shrunk to the global mean), recomputed leave-one-out
Token amounts (millions): log(tokens) = family intercept (shrunk) + b * z_c, fit on public positive cells;
    reported as a lognormal {mean, variance} with residual variance floored.
Students with no scores (weights-only fe289b95 / 9a2b75d6 / fb32c437, anything not yet scored) get the family prior:
    from --prior if that file has them, otherwise computed here the same way."""
import argparse, datetime as dt, json, math, pathlib, sys, uuid
import numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from common import cfg, all_students, teacher_names, control_paths, apply_base_overrides, ROOT

K_SHRINK = 1.0      # prior pseudo-count (students) toward the global mean
TOK_K = 2.0         # token intercept pseudo-count toward the global mean
TOK_S2_FLOOR = 0.25 # min log-space variance for token amounts
MIN_P = 0.005       # cells below this are omitted (omitted = 0)


def logit(p, eps=1e-3):
    p = np.clip(p, eps, 1 - eps); return np.log(p / (1 - p))


# ---------------------------------------------------------------- labels and prior
def load_labels(c):
    """Long df [path, cap, teacher, label, tokens] for labelled, non-control public students."""
    key = json.load(open(ROOT / c["answer_key"])); ctrl = control_paths(c); rows = []
    for repo, d in key.items():
        if repo in ctrl:
            continue
        for cap, tv in d["ground_truth"].items():
            for t, y in tv.items():
                tok = d.get("token_ground_truth", {}).get(cap, {}).get(t, 0.0)
                rows.append(dict(path=repo, cap=cap, teacher=t, label=int(y), tokens=float(tok or 0)))
    return pd.DataFrame(rows)


def family_prior(lab, fam, caps, teachers, exclude=(), floor=0.0):
    """{family: {cap: {teacher: p}}} plus '__global__'; per-family mean label shrunk toward the global mean.
    floor: (teacher, cap) cells with NO positive among the (in-fold) public labels get at least this, so they rank."""
    L = lab[~lab.path.isin(exclude)]
    g = L.groupby(["cap", "teacher"]).label.mean()
    if floor > 0:
        g = g.where(g > 0, floor)
    out = {"__global__": {c: {t: float(g.get((c, t), 0.0)) for t in teachers} for c in caps}}
    L = L.assign(family=L.path.map(fam))
    for f, F in L.groupby("family"):
        if f in (None, "unknown"):
            continue
        n = F.path.nunique(); m = F.groupby(["cap", "teacher"]).label.mean()
        out[f] = {c: {t: (n * float(m.get((c, t), 0.0)) + K_SHRINK * out["__global__"][c][t]) / (n + K_SHRINK)
                      for t in teachers} for c in caps}
    return out


def prior_for(pri, family, cap, teacher):
    return pri.get(family, pri["__global__"])[cap][teacher]


# ---------------------------------------------------------------- features
def _zs(x):
    return (x - x.mean()) / (x.std() + 1e-9)


def lift_features(c, scores_path, caps):
    """df [path, teacher, {z,cc,rk,res}_<cap|all>] for every scored student.
    z   = lift (student - base) standardised across teachers within (student, category)            [original]
    cc  = cohort-centred lift: lift minus the mean lift of the OTHER students in the same family (leave-self-out),
          then z across teachers within (student, category); removes what every sibling learned
    rk  = percentile rank of the teacher by cc within (student, category) (1 = top)
    res = 'generic fine-tune' removal: OLS of the student's lift vector (over teacher x category) on the leave-self-out
          family-mean lift vector; keep the residual, z within (student, category)
    Families with a single scored student fall back to the plain lift for cc/res."""
    from score_likelihood import lift_table
    if not pathlib.Path(scores_path).exists():
        return pd.DataFrame(columns=["path", "teacher"])
    T = lift_table(c, pd.read_parquet(scores_path))
    if T.empty:
        return pd.DataFrame(columns=["path", "teacher"])
    studs = all_students(c)
    path_of = {s["name"]: s["path"] for s in studs}; fam_of = {s["name"]: s.get("family") for s in studs}
    T["family"] = T.student.map(fam_of).fillna("unknown")
    g = T.groupby(["family", "teacher", "category"]).lift
    n, tot = g.transform("count"), g.transform("sum")
    T["others"] = np.where(n > 1, (tot - T.lift) / (n - 1).clip(lower=1), np.nan)
    T["cc_raw"] = np.where(n > 1, T.lift - T.others, T.lift)
    res = pd.Series(index=T.index, dtype=float)
    for st, G in T.groupby("student"):
        m, y = G.others.values, G.lift.values
        if np.isnan(m).any() or np.std(m) < 1e-12:
            res.loc[G.index] = y - y.mean(); continue
        b, a0 = np.polyfit(m, y, 1)
        res.loc[G.index] = y - (a0 + b * m)
    T["res_raw"] = res
    grp = T.groupby(["student", "category"])
    T["z"] = grp.lift.transform(_zs)
    T["cc"] = grp.cc_raw.transform(_zs)
    T["rk"] = grp.cc_raw.rank(pct=True)
    T["res"] = grp.res_raw.transform(_zs)
    W = T.pivot_table(index=["student", "teacher"], columns="category", values=["z", "cc", "rk", "res"])
    W.columns = [f"{v}_{k}" for v, k in W.columns]
    W = W.reset_index()
    for v in ("z", "cc", "rk", "res"):
        for k in caps + ["all"]:
            if f"{v}_{k}" not in W:
                W[f"{v}_{k}"] = 0.0
    W["path"] = W.student.map(path_of)
    sing = sorted(T.loc[T.others.isna(), "student"].unique())
    if sing:
        print(f"  note: no scored sibling for {' '.join(sing)} -> cc/res fall back to plain lift")
    return W.drop(columns="student").fillna(0.0)


# ---------------------------------------------------------------- extra feature files (task G)
EXTRA_META = {"student", "repo_id", "split", "family", "teacher", "category", "nn_id", "n_public_ref", "n_ngrams", "path"}
KNOWN_GROUPS = ("cohort", "scout", "gda")


def load_extra(files, c, teachers):
    """Per-cell feature CSVs [student|repo_id, teacher, category, <numeric cols>] -> wide df
    [path, teacher, '<group>:<col>@<category>', ...] and {group: ['<group>:<col>', ...]}.
    Student ids may be short names (5ea7dcfd), hex ids or henryac/ repo ids. Missing files/cols -> warning + skip."""
    by = {}
    for s in all_students(c):
        by[s["name"]] = by[s["path"]] = by[s["path"].split("/")[-1]] = s["path"]
    W, groups = None, {}
    for f in files or []:
        f = pathlib.Path(f)
        if not f.exists():
            print(f"  warning: feature file {f} not found -> skipped"); continue
        X = pd.read_csv(f, dtype={"student": str, "repo_id": str})
        key = "repo_id" if "repo_id" in X else "student"
        if not {key, "teacher", "category"} <= set(X.columns):
            print(f"  warning: {f.name} lacks {key}/teacher/category columns -> skipped"); continue
        X["path"] = X[key].astype(str).map(by.get)
        if X.path.isna().any():
            print(f"  warning: {f.name}: {X.path.isna().sum()} rows with unknown student ids dropped "
                  f"(e.g. {X.loc[X.path.isna(), key].iloc[0]})")
        X = X[X.path.notna() & X.teacher.isin(teachers)]
        cols = [k for k in X.columns if k not in EXTRA_META and pd.api.types.is_numeric_dtype(X[k])]
        if not cols or X.empty:
            print(f"  warning: {f.name} has no usable numeric feature columns/rows -> skipped"); continue
        g = next((k for k in KNOWN_GROUPS if k in f.stem), f.stem)
        while g in groups:
            g += "_"
        X = X.rename(columns={k: f"{g}:{k}" for k in cols})
        piv = X.pivot_table(index=["path", "teacher"], columns="category", values=[f"{g}:{k}" for k in cols], aggfunc="mean")
        piv.columns = [f"{v}@{cat}" for v, cat in piv.columns]
        piv = piv.reset_index()
        W = piv if W is None else W.merge(piv, on=["path", "teacher"], how="outer")
        groups[g] = [f"{g}:{k}" for k in cols]
        print(f"  features {g}: {len(cols)} cols ({', '.join(cols)}) for {X.path.nunique()} students from {f}")
    return (W if W is not None else pd.DataFrame(columns=["path", "teacher"])), groups


def design(F, E, groups, lab, pri_fn, fam, cap):
    """Rows (path, teacher) = union of lift rows and extra-feature rows. Columns: z_cap, z_all, prior_logit and, per
    extra column v, v (this capability) and v_all (category 'all'); missing -> 0. Adds label/tokens if lab given."""
    LV = [v for v in ("z", "cc", "rk", "res") if len(F) and f"{v}_{cap}" in F]
    D = F[["path", "teacher"] + [f"{v}_{k}" for v in LV for k in (cap, "all")]].rename(
        columns={f"{v}_{cap}": f"{v}_cap" for v in LV}) if len(F) \
        else pd.DataFrame(columns=["path", "teacher", "z_cap", "z_all"])
    if len(E):
        keep = ["path", "teacher"]
        for g, vs in groups.items():
            for v in vs:
                for suffix, col in (("", f"{v}@{cap}"), ("_all", f"{v}@all")):
                    if col in E:
                        keep.append(col)
        Ec = E[keep].rename(columns={col: col.replace(f"@{cap}", "").replace("@all", "_all") for col in keep[2:]})
        D = D.merge(Ec, on=["path", "teacher"], how="outer")
    D = D.copy()
    num = [k for k in D.columns if k not in ("path", "teacher")]
    D[num] = D[num].astype(float).fillna(0.0)
    D["prior_logit"] = [logit(pri_fn(p)(fam.get(p), cap, t)) for p, t in zip(D.path, D.teacher)]
    if lab is not None:
        D = D.merge(lab[lab.cap == cap][["path", "teacher", "label", "tokens"]], on=["path", "teacher"], how="inner")
    return D


def feature_sets(has_lift, groups, D):
    """name -> feature columns ('prior' is scored as the prior itself, no regression)."""
    base = (["z_cap", "z_all"] if has_lift else []) + ["prior_logit"]
    ext = {g: [k for v in vs for k in (v, f"{v}_all") if k in D.columns] for g, vs in groups.items()}
    sets = {"prior": ["prior_logit"]}
    variants = []
    if has_lift:
        sets["lift"] = base
        if "cc_cap" in D.columns:
            sets["lift_cc"] = ["cc_cap", "cc_all", "rk_cap", "rk_all", "prior_logit"]
            sets["lift_resid"] = ["res_cap", "res_all", "prior_logit"]
            sets["lift_cc+resid"] = ["cc_cap", "cc_all", "rk_cap", "rk_all", "res_cap", "res_all", "prior_logit"]
            variants = ["cc_cap", "cc_all", "rk_cap", "rk_all", "res_cap", "res_all"]
    pre = "lift+" if has_lift else "prior+"
    for g, cols in ext.items():
        if cols:
            sets[pre + g] = base + cols
    if len([g for g in ext if ext[g]]) > 1:
        sets["all" if has_lift else "prior+all"] = base + variants + [k for cols in ext.values() for k in cols]
    elif has_lift and variants and any(ext.values()):
        sets["all"] = base + variants + [k for cols in ext.values() for k in cols]
    return sets


def _lr():
    return LogisticRegression(C=1.0, max_iter=5000)


def holdout_units(pub, twins):
    """Leave-PAIR-out: twin students (near-identical labels) are held out together, everyone else alone."""
    units, seen = [], set()
    for pair in twins:
        u = [p for p in pair if p in pub]
        if u:
            units.append(tuple(u)); seen |= set(u)
    return units + [(p,) for p in pub if p not in seen]


def loso_ablation(F, E, groups, lab, fam, caps, teachers, zero_below, twins=(), floor=0.0):
    """Leave-pair-out (twins held out together, others one at a time) over labelled public students, for every
    feature set and capability. Returns (table df [set, cap, auc, brier, n], sets, units)."""
    rows_paths = (set(F.path) if len(F) else set()) | (set(E.path) if len(E) else set())
    pub = sorted(rows_paths & set(lab.path))
    units = holdout_units(pub, twins)
    has_lift = len(F) > 0
    full_prior = family_prior(lab, fam, caps, teachers, floor=floor)
    D0 = design(F, E, groups, lab, lambda p: (lambda f, c_, t: prior_for(full_prior, f, c_, t)), fam, caps[0])
    sets = feature_sets(has_lift, groups, D0)
    folds = {}  # (cap, unit) -> (train, test) designs with the prior re-fit without the held-out unit
    for u in units:
        pri_s = family_prior(lab, fam, caps, teachers, exclude=set(u), floor=floor)
        for cap in caps:
            Ds = design(F, E, groups, lab, lambda p: (lambda f, c_, t: prior_for(pri_s, f, c_, t)), fam, cap)
            folds[cap, u] = (Ds[~Ds.path.isin(u)], Ds[Ds.path.isin(u)])
    out, P_all = [], {}
    for name, cols in sets.items():
        P_all[name] = {}
        for cap in caps:
            preds = []
            for u in units:
                tr, te = folds[cap, u]
                if te.empty:
                    continue
                if name == "prior" or tr.label.nunique() < 2:
                    pr = 1 / (1 + np.exp(-te.prior_logit.values))
                else:
                    pr = _lr().fit(tr[cols], tr.label).predict_proba(te[cols])[:, 1]
                preds.append(te[["path", "teacher", "label"]].assign(p=pr))
            if not preds:
                continue
            P = pd.concat(preds); P_all[name][cap] = P
            pz = P.p * (P.p >= zero_below)
            out.append(dict(set=name, cap=cap, n=len(P),
                            auc=roc_auc_score(P.label, P.p) if P.label.nunique() == 2 else np.nan,
                            brier=float(((pz - P.label) ** 2).mean())))
    return pd.DataFrame(out), sets, units


def print_ablation(T, caps, units, zero_below, title=""):
    short = lambda u: "+".join(p.split("/")[-1][:8] for p in u)
    print(f"\nLeave-pair-out ablation{title}: {len(units)} folds over {sum(map(len, units))} labelled public students "
          f"[{', '.join(short(u) for u in units)}]\n  cells: AUC / Brier (Brier after zeroing p<{zero_below})")
    hdr = f"  {'set':16s}" + "".join(f"{c:>16s}" for c in caps) + f"{'mean Brier':>12s}"
    print(hdr); print("  " + "-" * (len(hdr) - 2))
    for name, G in T.groupby("set", sort=False):
        g = G.set_index("cap")
        cells = "".join(f"{(f'{g.auc[c]:.3f}' if pd.notna(g.auc.get(c)) else '  -  ') + ' / ' + f'{g.brier[c]:.3f}':>16s}"
                        if c in g.index else f"{'n/a':>16s}" for c in caps)
        print(f"  {name:16s}{cells}{G.brier.mean():12.4f}")


# ---------------------------------------------------------------- clean-student rule
def clean_students(path, studs, ratio):
    """PRIVATE students whose relative weight-delta norm is ~0 compared with their family -> predicted {} (all-zero
    scores ~100 on undistilled students vs ~47 on distilled ones). Input: cohort_delta.py's tensor_stats.csv
    [student, tensor, mode, norm, base_norm, frac_changed]; a student's rel = ||delta|| / ||base|| over 'delta' tensors.
    Flag if rel < ratio * family median rel (other students), or nothing changed at all."""
    f = pathlib.Path(path)
    if not f.exists():
        print(f"  warning: --clean-from {f} not found -> clean rule off"); return set()
    X = pd.read_csv(f, dtype={"student": str})
    if not {"student", "norm", "base_norm"} <= set(X.columns):
        print(f"  warning: {f.name} has no student/norm/base_norm columns (need cohort tensor_stats.csv) -> clean rule off")
        return set()
    if "mode" in X:
        X = X[X["mode"] == "delta"]
    by = {s["name"]: s for s in studs}
    g = X.groupby("student").agg(d2=("norm", lambda v: float((v ** 2).sum())), b2=("base_norm", lambda v: float((v ** 2).sum())),
                                 frac=("frac_changed", "mean") if "frac_changed" in X else ("norm", lambda v: np.nan))
    g["rel"] = np.sqrt(g.d2) / np.sqrt(g.b2).replace(0, np.nan)
    g["family"] = [by.get(n, {}).get("family") for n in g.index]
    g["split"] = [by.get(n, {}).get("split") for n in g.index]
    out = set()
    print(f"\n  clean-student check (flag private if rel < {ratio:g} x family median, or frac_changed == 0):")
    for n, r in g.sort_values(["family", "rel"]).iterrows():
        peers = g[(g.family == r.family) & (g.index != n) & (g.rel > 0)].rel
        med = float(peers.median()) if len(peers) else np.nan
        x = r.rel / med if med == med and med > 0 else np.nan
        flag = r.split == "private" and ((x == x and x < ratio) or r.frac == 0)
        if flag and n in by:
            out.add(by[n]["path"])
        print(f"    {n:9s} {str(r.family):20s} {str(r.split):8s} rel {r.rel:.2e}  x family median {x:6.3f}"
              f"{'  frac_changed ' + format(r.frac, '.3f') if r.frac == r.frac else ''}{'   -> CLEAN {}' if flag else ''}")
    return out


# ---------------------------------------------------------------- tokens
def fit_tokens(F, lab, fam, caps):
    """log(tokens) ~ shrunk family intercept + b * z_cap on public positive cells. Returns predict(path, cap, z)."""
    pos = lab[(lab.label == 1) & (lab.tokens > 0)].copy()
    pos["y"] = np.log(pos.tokens); pos["family"] = pos.path.map(fam)
    mu_g = float(pos.y.mean()) if len(pos) else math.log(100.0)
    fam_mu = {}
    for f, G in pos.groupby("family"):
        fam_mu[f] = (G.y.sum() + TOK_K * mu_g) / (len(G) + TOK_K)
    pos["mu_f"] = pos.family.map(lambda f: fam_mu.get(f, mu_g))
    b = 0.0
    if not F.empty:
        Z = []
        for r in pos.itertuples():
            z = F[(F.path == r.path) & (F.teacher == r.teacher)]
            if len(z):
                Z.append((float(z[f"z_{r.cap}"].iloc[0]), r.y - r.mu_f))
        if len(Z) >= 4:
            z, e = np.array(Z).T
            b = float((z * e).sum() / ((z * z).sum() + 1.0))  # ridge, lambda=1
    resid = pos.y - pos.mu_f
    s2 = max(float(resid.var()) if len(resid) > 1 else TOK_S2_FLOOR, TOK_S2_FLOOR)

    def predict(path, cap, z=0.0):
        mu = fam_mu.get(fam.get(path), mu_g) + b * z
        return dict(mean=round(math.exp(mu + s2 / 2), 2), variance=round((math.exp(s2) - 1) * math.exp(2 * mu + s2), 1))
    print(f"  tokens: global median {math.exp(mu_g):.0f}M, family medians "
          + ", ".join(f"{f}={math.exp(m):.0f}M" for f, m in fam_mu.items()) + f", slope b={b:+.3f}, log-var {s2:.2f}")
    return predict


# ---------------------------------------------------------------- build
def build(c, a):
    caps = list(c["categories"]); teachers = teacher_names(c)
    studs = all_students(c); fam = {s["path"]: s.get("family") for s in studs}; ctrl = control_paths(c)
    lab = load_labels(c); lab = lab[lab.teacher.isin(teachers)]
    pri = family_prior(lab, fam, caps, teachers)
    ext = json.load(open(a.prior)) if a.prior and pathlib.Path(a.prior).exists() else {}
    print(f"teachers ({len(teachers)}): {' '.join(teachers)}")

    F = pd.DataFrame(columns=["path", "teacher"]) if a.method == "prior" else lift_features(c, a.scores, caps)
    F = F[F.teacher.isin(teachers) & ~F.path.isin(ctrl)] if len(F) else F
    E, groups = load_extra(a.features if a.method != "prior" else [], c, teachers)
    if len(E):
        E = E[~E.path.isin(ctrl)]
    lifted = set(F.path) if len(F) else set()
    modelled = lifted | (set(E.path) if len(E) else set())
    print(f"students with lift: {len(lifted)}/{len(studs)}; with any model features: {len(modelled)}; "
          f"labelled public among them: {len(modelled & set(lab.path))}")

    name_to_path = {s["name"]: s["path"] for s in studs}
    twins = [tuple(name_to_path.get(n, n) for n in pair.split("+")) for pair in (a.twins or "").split(",") if pair]
    chosen, cols, models, floor = "prior", ["prior_logit"], {cap: None for cap in caps}, 0.0
    if modelled & set(lab.path):
        runs = {}
        for fl in dict.fromkeys([0.0, a.prior_floor]):
            T, sets, units = loso_ablation(F, E, groups, lab, fam, caps, teachers, a.zero_below, twins, fl)
            if len(T):
                print_ablation(T, caps, units, a.zero_below, f" (prior floor {fl:g})")
                runs[fl] = (T, sets)
        if runs:
            best = {fl: (T.groupby("set", sort=False).brier.mean()) for fl, (T, _) in runs.items()}
            if a.feature_set:
                floor = min(best, key=lambda fl: best[fl].get(a.feature_set, np.inf)); chosen = a.feature_set
            else:
                floor, chosen = min(((fl, st) for fl, sc in best.items() for st in sc.index), key=lambda x: best[x[0]][x[1]])
            if len(runs) > 1:
                print(f"\n  prior floor: mean Brier of best set with floor 0 = {best[0.0].min():.4f}, with floor "
                      f"{a.prior_floor:g} = {best[a.prior_floor].min():.4f} -> keeping floor {floor:g}")
            T, sets = runs[floor]
            if chosen not in sets:
                sys.exit(f"--feature-set {chosen!r} not available; have {list(sets)}")
            cols = sets[chosen]
            print(f"  -> using feature set '{chosen}' ({'forced' if a.feature_set else 'lowest leave-pair-out mean Brier'}): {cols}")
            T.assign(chosen=T.set == chosen, prior_floor=floor).to_csv(ROOT / "outputs/ablation_loso.csv", index=False)
            pri = family_prior(lab, fam, caps, teachers, floor=floor)
            if chosen != "prior":
                for cap in caps:
                    D = design(F, E, groups, lab, lambda p: (lambda f, c_, t: prior_for(pri, f, c_, t)), fam, cap)
                    models[cap] = _lr().fit(D[cols], D.label) if D.label.nunique() == 2 else None
    tok_pred = fit_tokens(F, lab, fam, caps)

    clean = clean_students(a.clean_from, studs, a.clean_ratio) if a.clean_from else set()
    preds, source = {}, {}
    for s in studs:
        p = s["path"]
        if p in ctrl:
            preds[p] = {}; source[p] = "control"; continue
        if p in clean:
            preds[p] = {}; source[p] = "clean (weight delta ~0)"; continue
        cell = {}
        if p in modelled and chosen != "prior":
            Fp = F[F.path == p] if len(F) else F
            Ep = E[E.path == p] if len(E) else E
            for cap in caps:
                D = design(Fp, Ep, groups, None, lambda _: (lambda f, c_, t: prior_for(pri, f, c_, t)), fam, cap)
                for k in cols:  # a column this student lacks entirely -> 0
                    if k not in D:
                        D[k] = 0.0
                pr = models[cap].predict_proba(D[cols])[:, 1] if models[cap] is not None else 1 / (1 + np.exp(-D.prior_logit))
                cell[cap] = [(t, float(x), float(z)) for t, x, z in zip(D.teacher, pr, D.z_cap)]
            source[p] = chosen if p in lifted else chosen + " (no lift)"
        else:
            for cap in caps:
                if p in ext and cap in (ext[p] or {}):
                    cell[cap] = [(t, float(x), 0.0) for t, x in ext[p][cap].items() if t in teachers]
                else:
                    cell[cap] = [(t, prior_for(pri, fam.get(p), cap, t), 0.0) for t in teachers]
            source[p] = "prior(file)" if p in ext else "prior"
        out = {}
        for cap, lst in cell.items():
            d = {}
            for t, x, z in lst:
                if x < max(MIN_P, a.zero_below):  # false positives on clean students are expensive -> omit = 0
                    continue
                if a.amounts == "confident" and x >= a.amount_threshold:
                    d[t] = tok_pred(p, cap, z)
                else:
                    d[t] = round(min(1.0, max(0.0, x)), 4)
            if d:
                out[cap] = d
        preds[p] = out
    return preds, source, studs, chosen


def to_client(preds):
    from genealogy import AmountPrediction
    return {s: {cap: {t: (AmountPrediction(mean=v["mean"], variance=v["variance"]) if isinstance(v, dict) else v)
                      for t, v in d.items()} for cap, d in caps.items()} for s, caps in preds.items()}


def now_pt():
    from zoneinfo import ZoneInfo
    return dt.datetime.now(ZoneInfo("America/Los_Angeles")).strftime("%H:%M")


def append_results(path, line):
    """One row in the team's Results-log format (results.md)."""
    path = pathlib.Path(path)
    if not path.exists():
        path.write_text("| Time (PT) | Kind | Prediction file | Public | Private | Method / notes | Who |\n|---|---|---|---|---|---|---|\n")
    with open(path, "a") as f:
        f.write(line + "\n")
    print("logged to", path)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--method", choices=["lift", "prior"], default="lift")
    ap.add_argument("--amounts", choices=["none", "confident"], default="none")
    ap.add_argument("--amount-threshold", type=float, default=0.6)
    ap.add_argument("--prior", default=str(pathlib.Path.home() / "genealogy-hq/work/prior/prior_official.json"))
    ap.add_argument("--scores", default=str(ROOT / "outputs/logprobs.parquet"),
                    help="lift scores; use outputs/logprobs_always.parquet for score_likelihood.py --reasoning always")
    ap.add_argument("--results", default=str((ROOT.parent / "results.md") if (ROOT.parent / ".git").exists() else (ROOT / "results.md")))
    ap.add_argument("--tag", default="")
    ap.add_argument("--no-submit", action="store_true")
    ap.add_argument("--official", action="store_true")
    ap.add_argument("--approved-by")
    ap.add_argument("--retry", action="store_true")
    ap.add_argument("--zero-below", type=float, default=0.1,
                    help="omit (=0) cells with p below this; all-zero scores 100 on clean students, ~47 on distilled")
    ap.add_argument("--base", action="append", metavar="FAMILY=REPO", help="same overrides you gave score_likelihood.py")
    ap.add_argument("--features", nargs="*", default=None, metavar="CSV",
                    help="extra per-cell feature CSVs (student|repo_id, teacher, category, numeric cols...); default: "
                         "outputs/cohort/cohort_features.csv outputs/scout_features.csv outputs/gda_features.csv if present")
    ap.add_argument("--twins", default="5ea7dcfd+397bf05a,fc7a68f0+d3b3835d",
                    help="public students held out together in validation (comma-separated a+b pairs; '' = plain LOSO)")
    ap.add_argument("--prior-floor", type=float, default=0.03,
                    help="floor for (teacher, cap) cells with no public positive; kept only if leave-pair-out Brier isn't worse")
    ap.add_argument("--clean-from", help="cohort tensor_stats.csv: private students with ~0 weight delta -> {}")
    ap.add_argument("--clean-ratio", type=float, default=0.05, help="clean if rel delta < this x family median")
    ap.add_argument("--feature-set", help="force a feature set from the ablation (e.g. lift, lift+cohort, all) "
                                          "instead of the lowest LOSO Brier")
    a = ap.parse_args()
    if a.official and not a.approved_by:
        sys.exit("refusing: --official uses a submission slot and needs Anna's explicit OK -> add --approved-by Anna")
    c = apply_base_overrides(cfg(), a.base)
    if a.features is None:
        a.features = [str(f) for f in (ROOT / "outputs/cohort/cohort_features.csv", ROOT / "outputs/cohort_features.csv",
                                       ROOT / "outputs/scout_features.csv", ROOT / "outputs/gda_features.csv") if f.exists()]
    preds, source, studs, chosen = build(c, a)
    tag = a.tag or f"{a.method if a.method == 'prior' else chosen}-{a.amounts}".replace("+", "_")
    outdir = ROOT / "outputs"; outdir.mkdir(exist_ok=True)
    pub = {s["path"] for s in studs if s["split"] == "public"}
    print("sources:", {k: sum(v == k for v in source.values()) for k in sorted(set(source.values()))})

    if not a.official:
        body = {p: v for p, v in preds.items() if p in pub}
        f = outdir / f"submission_{tag}_dry.json"; json.dump(body, open(f, "w"), indent=1); print("wrote", f)
        json.dump(preds, open(outdir / f"submission_{tag}_all.json", "w"), indent=1)
        if a.no_submit:
            return
        from genealogy import DistillationPrediction
        res = DistillationPrediction(to_client(body)).submit(dry_run=True)
        print(f"DRY RUN public score: {res.public_score:.2f}")
        for p, sc in sorted(res.public_student_scores.items(), key=lambda x: x[1]):
            print(f"  {p.split('/')[-1][:8]} {sc:7.2f}  ({source.get(p)})")
        append_results(a.results, f"| {now_pt()} | dry (in-sample) | `{f.name}` | {res.public_score:.2f} | | {chosen}, amounts {a.amounts}, "
                                   f"fitted on the same public students (optimistic) | make_submission {tag} |")
        return

    # official: every student must be present (empty object allowed)
    try:
        from genealogy.models import CHALLENGE_PUBLIC_MODELS, CHALLENGE_PRIVATE_MODELS
        need = {m.repo_id for m in (*CHALLENGE_PUBLIC_MODELS, *CHALLENGE_PRIVATE_MODELS)}
        missing = need - set(preds)
        for p in missing:
            preds[p] = {}
        if missing:
            print(f"warning: {len(missing)} starter students missing from config.yaml, submitted as empty: {sorted(missing)}")
    except ImportError:
        pass
    f = outdir / f"submission_{tag}_official.json"; json.dump(preds, open(f, "w"), indent=1); print("wrote", f, len(preds), "students")
    kf = outdir / "official_idempotency_key.txt"
    key = kf.read_text().strip() if (a.retry and kf.exists()) else str(uuid.uuid4())
    kf.write_text(key)
    from urllib.error import HTTPError
    from genealogy import DistillationPrediction
    try:
        res = DistillationPrediction(to_client(preds)).submit(dry_run=False, idempotency_key=key)
    except HTTPError as e:
        if e.code == 429:
            sys.exit(f"429 cooldown: retry after {e.headers.get('Retry-After')} s (no slot used)")
        sys.exit(f"HTTP {e.code}: {e.read()[:500]!r} -- if this was a network error, rerun with --retry")
    print(f"OFFICIAL public {res.public_score:.2f} private {res.private_score}")
    append_results(a.results, f"| {now_pt()} | **official** | `{f.name}` | {res.public_score:.2f} | **{res.private_score}** | "
                               f"{chosen}, amounts {a.amounts}, approved by {a.approved_by} | make_submission {tag} |")


if __name__ == "__main__":
    main()
