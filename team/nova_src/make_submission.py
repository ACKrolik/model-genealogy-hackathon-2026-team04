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
         --features also takes a prefill CSV/parquet (any of repo_id/student/model + teacher [+ category]; per-prompt
           rows are averaged; no category -> 'all'), giving ablation rows lift+prefill / lift_cc+prefill / all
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
import argparse, datetime as dt, json, math, pathlib, re, sys, uuid
import numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from common import cfg, all_students, teacher_names, control_paths, apply_base_overrides, ROOT

K_SHRINK = 1.0      # prior pseudo-count (students) toward the global mean
TOK_K = 2.0         # token intercept pseudo-count toward the global mean
TOK_S2_FLOOR = 0.25 # min log-space variance for token amounts
MIN_P = 1e-6        # cells below this are omitted (omitted = 0); dense by default (probes: zeroing/thresholds hurt)


def logit(p, eps=1e-3):
    p = np.clip(p, eps, 1 - eps); return np.log(p / (1 - p))


# ---------------------------------------------------------------- labels and prior
EXTRA_STUDENTS = []  # --extra-key: synthetic known-teacher students (calibration/validation only, never submitted)
EXTRA_KEY = {}


def load_labels(c, include_controls=False):
    """Long df [path, cap, teacher, label, tokens] for labelled public students (controls only if include_controls:
    isolation mode uses their all-zero labels as ordinary training data)."""
    key = dict(json.load(open(ROOT / c["answer_key"]))); key.update(EXTRA_KEY)
    ctrl = set() if include_controls else control_paths(c); rows = []
    for repo, d in key.items():
        if repo in ctrl:
            continue
        for cap, tv in d["ground_truth"].items():
            for t, y in tv.items():
                tok = d.get("token_ground_truth", {}).get(cap, {}).get(t, 0.0)
                rows.append(dict(path=repo, cap=cap, teacher=t, label=int(y), tokens=float(tok or 0)))
    return pd.DataFrame(rows)


WEIGHTS_ONLY = set()  # roster students flagged weights_only (or known weights-only names): exempt from the coverage gate
DEV_PATHS = set()    # labelled dev students (set in build) for the ladder coverage gate
LADDER = []          # --ladder g1,g2,...: cumulative pre-declared rungs on top of V0 (= #5)
ONLY_LADDER = False  # --only-ladder: the ladder rungs are the ONLY candidates (pre-registered selection)
ALLOW_FAMILYREF = False  # Henry 14:46: a same-family different-size public model may NOT be the reference
HOLDOUT_TEACHER = None  # --holdout-teacher T: its labels are dropped; its prior = mean of the other teachers' rates
FLAT_PRIOR = False  # --iso-prior none: one overall base rate for every (teacher, capability); no teacher identities


def family_prior(lab, fam, caps, teachers, exclude=(), floor=0.0):
    """{family: {cap: {teacher: p}}} plus '__global__'; per-family mean label shrunk toward the global mean.
    floor: (teacher, cap) cells with NO positive among the (in-fold) public labels get at least this, so they rank."""
    L = lab[~lab.path.isin(exclude)]
    if FLAT_PRIOR:  # 'unknown model from aliens': no per-teacher or per-family base rates from the public key
        m = float(L.label.mean()) if len(L) else 0.0
        flat = {c_: {t: max(m, floor) for t in teachers} for c_ in caps}
        return {"__global__": flat, "global": flat}
    g = L.groupby(["cap", "teacher"]).label.mean()
    if HOLDOUT_TEACHER:  # never-labelled teacher: give it the mean rate of the labelled ones (no information about it)
        for c_ in caps:
            others = [g.get((c_, t), 0.0) for t in teachers if t != HOLDOUT_TEACHER]
            g.loc[(c_, HOLDOUT_TEACHER)] = float(np.mean(others)) if others else 0.0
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


def reference_free_scores(c, lp):
    """Keep ONLY rows of scored non-control students (base/reference/control rows are dropped, never read) and a config
    with no bases. lift_features then uses the RAW student log-probs A_S; cc_raw = A_S - mean_sib(A_sib) equals the
    base-subtracted (A_S - A_B) - mean_sib(A_sib - A_B) exactly, because A_B depends only on (teacher, category)."""
    import copy
    c2 = copy.deepcopy(c); c2["bases"] = {}
    for sp in ("public", "private"):
        for s_ in c2["students"].get(sp) or []:
            s_.pop("base", None)
    ctrl = control_paths(c)
    names = {s_["name"] for s_ in all_students(c) if s_["path"] not in ctrl}
    return c2, lp[lp.model.astype(str).isin(names)]


def iso_features(c, scores_path, caps):
    """CHECKPOINT-IN-ISOLATION features (Henry 13:52: 'only signals computed from each checkpoint alone'): nothing from
    any other model or student. Per (student, teacher, category):
      z     = the student's own mean log-prob on the teacher's text, z'd across teachers within (student, category)
      isozl = the same log-prob divided by the text's zlib bits-per-character (a property of the TEXT, not of any
              model; Carlini et al. 2021 zlib-ratio membership test), z'd the same way. It corrects for some
              teachers simply writing more predictable text.
    Base/control/reference rows and every other student's rows are ignored."""
    import zlib, glob as _glob
    from score_likelihood import load_scores
    lp = load_scores(scores_path)
    names = {s["name"]: s["path"] for s in all_students(c) + EXTRA_STUDENTS}  # ALL students incl. controls + synthetic
    lp = lp[lp.model.astype(str).isin(names)].copy()
    bpc = {}
    for tf in _glob.glob(str(ROOT / "data/teacher_outputs/*.jsonl")):
        t = pathlib.Path(tf).stem
        for line in open(tf):
            if not line.strip():
                continue
            r = json.loads(line); txt = (r.get("reasoning") or "") + (r.get("response") or "")
            if txt and not txt.startswith("<<ERROR"):
                b = txt.encode("utf-8"); bpc[(t, str(r["id"]))] = 8 * len(zlib.compress(b, 9)) / max(1, len(txt))
    lp["bpc"] = [bpc.get((t, str(i)), np.nan) for t, i in zip(lp.teacher, lp.id)]
    lp["zl"] = lp.mean_lp / lp.bpc
    rows = []
    for (m, t), G in lp.groupby(["model", "teacher"]):
        for cat, H in list(G.groupby("category")) + [("all", G)]:
            rows.append(dict(student=str(m), teacher=t, category=cat, A=H.mean_lp.mean(), ZL=H.zl.mean()))
    T = pd.DataFrame(rows)
    if T.empty:
        return pd.DataFrame(columns=["path", "teacher"])
    # ocap (ATLAS 13:52 (b)): own-capability contrast inside the SAME checkpoint: A(t, c) minus the mean of A(t, c')
    # over the student's OTHER capabilities -> cancels teacher t's generic text difficulty for this student
    capT = T[T.category != "all"]
    s_ = capT.groupby(["student", "teacher"]).A.transform("sum"); n_ = capT.groupby(["student", "teacher"]).A.transform("count")
    T.loc[capT.index, "OC"] = np.where(n_ > 1, capT.A - (s_ - capT.A) / (n_ - 1).clip(lower=1), 0.0)
    T.loc[T.category == "all", "OC"] = 0.0
    grp = T.groupby(["student", "category"])
    T["z"] = grp.A.transform(_zs); T["isozl"] = grp.ZL.transform(_zs); T["ocap"] = grp.OC.transform(_zs)
    W = T.pivot_table(index=["student", "teacher"], columns="category", values=["z", "isozl", "ocap"])
    W.columns = [f"{v}_{k}" for v, k in W.columns]; W = W.reset_index()
    for v in ("z", "isozl", "ocap"):
        for k in caps + ["all"]:
            if f"{v}_{k}" not in W:
                W[f"{v}_{k}"] = 0.0
    W["path"] = W.student.map(names)
    print(f"  ISOLATION: features from each student's own log-probs only ({W.path.nunique()} students); "
          f"zlib bits/char known for {sum(1 for v in lp.bpc if v == v)}/{len(lp)} scored items")
    return W.drop(columns="student")  # NaN kept (no imputation); handled by the exact-prior fallback


def lift_features(c, scores_path, caps, reference_free=False, _lp=None):
    """df [path, teacher, {z,cc,rk,res}_<cap|all>] for every scored student.
    z   = lift (student - base) standardised across teachers within (student, category)            [original]
    cc  = cohort-centred lift: lift minus the mean lift of the OTHER students in the same family (leave-self-out),
          then z across teachers within (student, category); removes what every sibling learned
    rk  = percentile rank of the teacher by cc within (student, category) (1 = top)
    res = 'generic fine-tune' removal: OLS of the student's lift vector (over teacher x category) on the leave-self-out
          family-mean lift vector; keep the residual, z within (student, category)
    Families with a single scored student fall back to the plain lift for cc/res."""
    from score_likelihood import lift_table
    from score_likelihood import load_scores
    if _lp is None and not pathlib.Path(scores_path).exists():
        sys.exit(f"--scores {scores_path} not found. Refusing to silently fall back (the legacy logprobs.parquet dropped all "
                 f"teacher reasoning). Run score_likelihood.py --merge, pass --scores explicitly, or use --method prior.")
    lp = _lp if _lp is not None else load_scores(scores_path)
    if reference_free:
        n0 = lp.model.nunique(); c, lp = reference_free_scores(c, lp)
        print(f"  REFERENCE-FREE: using raw log-probs of {lp.model.nunique()} scored students only "
              f"({n0 - lp.model.nunique()} base/control/reference models' rows dropped, never read)")
    if reference_free:
        # RAW mean log-prob per (student, teacher, category) as the "lift": cc = A_S - mean_sib(A_sib) is then exactly the
        # base-subtracted contrast (the base term is per (teacher, category) and cancels) even with partial coverage.
        agg = lp.groupby(["model", "teacher", "category"]).mean_lp.mean().reset_index()
        allr = lp.groupby(["model", "teacher"]).mean_lp.mean().reset_index().assign(category="all")
        T = pd.concat([agg, allr], ignore_index=True).rename(columns={"model": "student", "mean_lp": "lift"})
        T["student"] = T.student.astype(str); T["has_base"] = False
    else:
        T = lift_table(c, lp)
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
    # THEORY E1/E5 (13:26): centring on the sibling MEAN erases a teacher most siblings share. Alternatives:
    #   cmed = lift - leave-self-out MEDIAN over family siblings;  cmin = lift - leave-self-out MIN over siblings
    #   gcol = lift - mean over ALL scored students (all families) per (teacher, category): base-referenced, so it is
    #          only built when lift is base-subtracted (not in --reference-free mode, where raw log-probs of different
    #          families are not comparable)
    cmed, cmin = pd.Series(index=T.index, dtype=float), pd.Series(index=T.index, dtype=float)
    for _, G in T.groupby(["family", "teacher", "category"]):
        v = G.lift.values
        for i, ix in enumerate(G.index):
            o = np.delete(v, i)
            cmed.loc[ix] = v[i] - (np.median(o) if len(o) else 0.0)
            cmin.loc[ix] = v[i] - (o.min() if len(o) else 0.0)
    T["cmed_raw"], T["cmin_raw"] = cmed, cmin
    T["gcol_raw"] = np.nan if reference_free else T.lift - T.groupby(["teacher", "category"]).lift.transform("mean")
    # THEORY E5 winner (13:35): OUT-OF-FAMILY column baseline: lift minus the mean over students of OTHER families for the
    # same (teacher, category). With --reference-free, 'lift' is the raw student log-prob, so oof is reference-free;
    # otherwise it is base-subtracted (NOT reference-free).
    tot = T.groupby(["teacher", "category"]).lift.transform("sum"); cnt = T.groupby(["teacher", "category"]).lift.transform("count")
    ftot = T.groupby(["family", "teacher", "category"]).lift.transform("sum"); fcnt = T.groupby(["family", "teacher", "category"]).lift.transform("count")
    T["oof_raw"] = np.where(cnt > fcnt, T.lift - (tot - ftot) / (cnt - fcnt).clip(lower=1), np.nan)
    grp = T.groupby(["student", "category"])
    T["z"] = grp.lift.transform(_zs)
    T["cc"] = grp.cc_raw.transform(_zs)
    T["rk"] = grp.cc_raw.rank(pct=True)
    T["res"] = grp.res_raw.transform(_zs)
    T["cmed"] = grp.cmed_raw.transform(_zs)
    T["cmin"] = grp.cmin_raw.transform(_zs)
    T["oof"] = grp.oof_raw.transform(_zs)
    T["gcol"] = grp.gcol_raw.transform(_zs) if not reference_free else np.nan
    T["ccr"] = T.cc_raw
    LIFT_VARS = ["z", "cc", "rk", "res", "ccr", "cmed", "cmin", "oof"] + ([] if reference_free else ["gcol"])
    W = T.pivot_table(index=["student", "teacher"], columns="category", values=LIFT_VARS)
    W.columns = [f"{v}_{k}" for v, k in W.columns]
    W = W.reset_index()
    for v in LIFT_VARS:
        for k in caps + ["all"]:
            if f"{v}_{k}" not in W:
                W[f"{v}_{k}"] = 0.0
    W["path"] = W.student.map(path_of)
    sing = sorted(T.loc[T.others.isna(), "student"].unique())
    if sing:
        print(f"  note: no scored sibling for {' '.join(sing)} -> cc/res fall back to plain lift")
    return W.drop(columns="student")  # NaN kept (no imputation); handled by the exact-prior fallback


def verify_reference_free(c, scores_path, caps):
    """Numerical check: cc / rk from raw student log-probs only == cc / rk from base-subtracted lift."""
    from score_likelihood import load_scores
    lp = load_scores(scores_path)
    A = lift_features(c, None, caps, False, _lp=lp)
    import contextlib, io
    with contextlib.redirect_stdout(io.StringIO()):
        B = lift_features(c, None, caps, True, _lp=lp)
    M = A.merge(B, on=["path", "teacher"], suffixes=("_base", "_rf"))
    print(f"\n  reference-free check on {M.path.nunique()} students x {M.teacher.nunique()} teachers:")
    for v in ("cc", "rk", "res", "z"):
        d = max(float((M[f"{v}_{k}_base"] - M[f"{v}_{k}_rf"]).abs().max()) for k in caps + ["all"])
        verdict = "IDENTICAL" if d < 1e-9 else ("differs (expected: needs the base)" if v in ("z", "res") else "DIFFERS (unexpected!)")
        print(f"    {v:4s} max |base - reference-free| = {d:.2e}  {verdict}")
    return M


# ---------------------------------------------------------------- extra feature files (task G)
EXTRA_META = {"student", "repo_id", "split", "family", "teacher", "category", "nn_id", "n_public_ref", "n_ngrams", "path",
              "model", "student_id", "name", "id", "prompt_id", "idx", "seed", "n", "n_tok", "gpu", "n_items", "reference"}
KNOWN_GROUPS = ("isolation", "familyref", "ref_iso", "tstat_iso", "minkpp", "shared_mistake", "scout", "tfidf", "selfref", "lora", "simil", "cohort", "gda", "prefill")
STUDENT_ALIASES = ("repo_id", "student", "model", "student_id", "name")


def load_extra(files, c, teachers):
    """Per-cell feature CSVs [student|repo_id, teacher, category, <numeric cols>] -> wide df
    [path, teacher, '<group>:<col>@<category>', ...] and {group: ['<group>:<col>', ...]}.
    Student ids may be short names (5ea7dcfd), hex ids or henryac/ repo ids. Missing files/cols -> warning + skip."""
    by = {}
    for s in all_students(c) + EXTRA_STUDENTS:
        by[s["name"]] = by[s["path"]] = by[s["path"].split("/")[-1]] = s["path"]
    W, groups = None, {}
    for f in files or []:
        f = pathlib.Path(f)
        if not f.exists():
            print(f"  warning: feature file {f} not found -> skipped"); continue
        X = pd.read_parquet(f) if f.suffix == ".parquet" else pd.read_csv(f, dtype={k: str for k in STUDENT_ALIASES})
        key = next((k for k in STUDENT_ALIASES if k in X.columns), None)
        if key is None or "teacher" not in X.columns:
            print(f"  warning: {f.name} lacks a student id ({'/'.join(STUDENT_ALIASES)}) or teacher column -> skipped"); continue
        if "category" not in X.columns:  # e.g. per-(student, teacher) prefill scores -> treated as category 'all'
            X["category"] = "all"; print(f"  note: {f.name} has no category column -> used as 'all' features")
        X["category"] = X["category"].replace({"if": "IF", "instruction_following": "IF"})
        X["path"] = X[key].astype(str).map(by.get)
        if X.path.isna().any():
            print(f"  warning: {f.name}: {X.path.isna().sum()} rows with unknown student ids dropped "
                  f"(e.g. {X.loc[X.path.isna(), key].iloc[0]})")
        X = X[X.path.notna() & X.teacher.isin(teachers)]
        cols = [k for k in X.columns if k not in EXTRA_META and pd.api.types.is_numeric_dtype(X[k])]
        if not cols or X.empty:
            print(f"  warning: {f.name} has no usable numeric feature columns/rows -> skipped"); continue
        st_ = f.stem.lower()  # whole-prefix match only: 'selfref_iso' must not become 'ref_iso'
        g = next((k for k in sorted(KNOWN_GROUPS, key=len, reverse=True) if st_ == k or st_.startswith(k + "_")), f.stem)
        while g in groups:
            g += "_"
        X = X.rename(columns={k: f"{g}:{k}" for k in cols})
        piv = X.pivot_table(index=["path", "teacher"], columns="category", values=[f"{g}:{k}" for k in cols], aggfunc="mean")
        piv.columns = [f"{v}@{cat}" for v, cat in piv.columns]
        piv = piv.reset_index()
        # a column that most REAL (roster) students lack (e.g. defined only for synthetic rows) would push every real
        # student onto the prior under the no-imputation rule -> drop it, loudly
        real = {s_["path"] for s_ in all_students(c)}
        nreal = piv.loc[piv.path.isin(real), "path"].nunique()
        if nreal:
            cov = {k: piv.loc[piv.path.isin(real) & piv[k].notna(), "path"].nunique() / nreal for k in piv.columns[2:]}
            weak = [k for k, v in cov.items() if v < 0.5]
            if weak:
                print(f"  warning: {f.name}: dropping {len(weak)} column(s) present for <50% of real students: "
                      + ", ".join(f"{k} ({cov[k]:.0%})" for k in weak))
                piv = piv.drop(columns=weak)
        W = piv if W is None else W.merge(piv, on=["path", "teacher"], how="outer")
        groups[g] = [f"{g}:{k}" for k in cols]
        print(f"  features {g}: {len(cols)} cols ({', '.join(cols)}) for {X.path.nunique()} students from {f}")
    return (W if W is not None else pd.DataFrame(columns=["path", "teacher"])), groups


def design(F, E, groups, lab, pri_fn, fam, cap):
    """Rows (path, teacher) = union of lift rows and extra-feature rows. Columns: z_cap, z_all, prior_logit and, per
    extra column v, v (this capability) and v_all (category 'all'); missing -> 0. Adds label/tokens if lab given."""
    LV = [v for v in ("z", "cc", "rk", "res", "ccr", "cmed", "cmin", "gcol", "oof", "isozl", "ocap") if len(F) and f"{v}_{cap}" in F]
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
    D[num] = D[num].astype(float)  # NaN kept: a missing feature is NEVER imputed (auditor 14:41); see missing_students
    D["prior_p"] = [pri_fn(p)(fam.get(p), cap, t) for p, t in zip(D.path, D.teacher)]
    D["prior_logit"] = [logit(v) for v in D.prior_p]
    if lab is not None:
        D = D.merge(lab[lab.cap == cap][["path", "teacher", "label", "tokens"]], on=["path", "teacher"], how="inner")
    return D


def heldout_teacher_report(F, E, groups, lab, lab_full, fam, caps, teachers, cols, twins, floor, T):
    """Leave-pair-out over the dev publics with teacher T's labels absent from calibration: predict ALL teachers
    (incl. T) for the held-out pair, then score T's cells against the TRUE labels."""
    rows = []
    for u in holdout_units(sorted(set(lab_full.path)), twins):
        pri_u = family_prior(lab, fam, caps, teachers, exclude=set(u), floor=floor)
        fn = lambda p, pri_u=pri_u: (lambda f, c_, t: prior_for(pri_u, f, c_, t))
        for cap in caps:
            Dtr = design(F, E, groups, lab, fn, fam, cap); Dtr = Dtr[~Dtr.path.isin(u)].dropna(subset=cols)
            Dte = design(F, E, groups, None, fn, fam, cap); Dte = Dte[Dte.path.isin(u)]
            if not Dte.empty:
                for k in cols:
                    if k not in Dte:
                        Dte[k] = np.nan
                pr = Dte.prior_p.values.astype(float).copy(); ok = Dte[cols].notna().all(axis=1).values
                if Dtr.label.nunique() == 2 and ok.any():
                    pr[ok] = _lr().fit(Dtr[cols], Dtr.label).predict_proba(Dte.loc[ok, cols])[:, 1]
            else:
                pr = np.array([])
            # EVERY labelled dev cell of the held-out pair is scored: cells of students with no feature rows at all
            # get the EXACT in-fold prior (ops 15:04: fe289b95 was dropped -> 24 instead of 28 cells)
            LC = lab_full[(lab_full.cap == cap) & lab_full.path.isin(u)][["path", "teacher", "label"]]
            Dte = LC.merge(Dte.assign(p=pr)[["path", "teacher", "p"]] if len(Dte) else pd.DataFrame(columns=["path", "teacher", "p"]),
                           on=["path", "teacher"], how="left")
            miss_ = Dte.p.isna()
            Dte.loc[miss_, "p"] = [prior_for(pri_u, fam.get(p_), cap, t) for p_, t in zip(Dte.path[miss_], Dte.teacher[miss_])]
            rows.append(Dte.assign(cap=cap)[["path", "teacher", "cap", "p", "label"]])
    if not rows:
        print("  held-out teacher report: no predictions"); return
    R = pd.concat(rows); RT = R[R.teacher == T]
    auc = roc_auc_score(RT.label, RT.p) if RT.label.nunique() == 2 else float("nan")
    ranks = []
    for (p_, c_), G in R.groupby(["path", "cap"]):
        if ((G.teacher == T) & (G.label == 1)).any():
            ranks.append(int((G.sort_values("p", ascending=False).teacher.tolist()).index(T)) + 1)
    print(f"\n  HELD-OUT TEACHER '{T}' (never labelled in calibration), leave-pair-out on dev publics:")
    print(f"    AUC of p({T}) over its {len(RT)} cells ({int(RT.label.sum())} true): {auc:.3f}")
    print(f"    rank of '{T}' among {len(teachers)} teachers in the {len(ranks)} cells where it's true: {sorted(ranks)} "
          f"(median {np.median(ranks) if ranks else float('nan')}; chance ~{(len(teachers) + 1) / 2:.1f})")
    print(f"    mean p({T}) true cells {RT[RT.label == 1].p.mean():.3f} vs false {RT[RT.label == 0].p.mean():.3f}")


def teacher_design(F, E, groups, lab, pri_fn, fam, caps, cols):
    """One row per (student, teacher): the chosen set's pooled ('_all') columns + prior_any = logit(max over caps of
    the prior) + label_any (teacher used for ANY capability). Pools all probes for teacher PRESENCE (MIRA 14:24 #6)."""
    D = design(F, E, groups, lab, pri_fn, fam, caps[0])
    tcols = [k for k in cols if k.endswith("_all") and k in D.columns]
    out = D[["path", "teacher"] + tcols].copy()
    out["prior_any"] = [logit(max(pri_fn(p)(fam.get(p), c_, t) for c_ in caps)) for p, t in zip(out.path, out.teacher)]
    if lab is not None:
        la = lab.groupby(["path", "teacher"]).label.max().rename("label_any").reset_index()
        out = out.merge(la, on=["path", "teacher"], how="inner")
    return out, tcols + ["prior_any"]


def feature_sets(has_lift, groups, D):
    """name -> feature columns ('prior' is scored as the prior itself, no regression)."""
    base = (["z_cap", "z_all"] if has_lift else []) + ["prior_logit"]
    ext = {g: [k for v in vs for k in (v, f"{v}_all") if k in D.columns] for g, vs in groups.items()}
    sets = {"prior": ["prior_logit"]}
    variants = []
    if has_lift:
        sets["lift"] = base
        if "isozl_cap" in D.columns:  # isolation mode: 'lift' here = the student's own raw log-prob z
            sets["iso_zlib"] = ["isozl_cap", "isozl_all", "prior_logit"]
            sets["iso_z+zlib"] = ["z_cap", "z_all", "isozl_cap", "isozl_all", "prior_logit"]
            sets["iso_ocap"] = ["ocap_cap", "prior_logit"]
            sets["iso_z+ocap"] = ["z_cap", "z_all", "ocap_cap", "prior_logit"]
            sets["iso_all"] = ["z_cap", "z_all", "isozl_cap", "isozl_all", "ocap_cap", "prior_logit"]
        if "cc_cap" in D.columns:
            sets["lift_cc"] = ["cc_cap", "cc_all", "rk_cap", "rk_all", "prior_logit"]
            sets["lift_resid"] = ["res_cap", "res_all", "prior_logit"]
            sets["lift_cc+resid"] = ["cc_cap", "cc_all", "rk_cap", "rk_all", "res_cap", "res_all", "prior_logit"]
            variants = ["cc_cap", "cc_all", "rk_cap", "rk_all", "res_cap", "res_all"]
            # cmed / cmin dropped from the ablation (THEORY E5: median collapses past 50% sharing; min = raw lift)
            sets["lift_oof"] = ["oof_cap", "oof_all", "prior_logit"]
            sets["lift_oof+cc"] = ["oof_cap", "oof_all", "cc_cap", "cc_all", "prior_logit"]
            if "gcol_cap" in D.columns:
                sets["lift_gcol"] = ["gcol_cap", "gcol_all", "prior_logit"]  # base-referenced (not reference-free)
    # ISOLATION LADDER (MIRA 14:15, pre-declared): L1 uniform prior -> L2 + own likelihood (raw_z) -> L3 + capability
    # contrast (xcap, xcap_z), from the 'isolation' group (LYRA's isolation_features.csv)
    iso_cols = ext.get("isolation") or []
    lik = [k for k in iso_cols if k.split(":", 1)[1].startswith("raw_z")]
    xc = [k for k in iso_cols if k.split(":", 1)[1].startswith("xcap")]
    if lik:
        sets["L1_uniform"] = ["prior_logit"]
        sets["L2_+likelihood"] = ["prior_logit"] + lik
        if xc:
            sets["L3_+capcontrast"] = ["prior_logit"] + lik + xc
        cr = ext.get("familyref") or []
        if cr and ALLOW_FAMILYREF:  # addendum 5b rung; WITHDRAWN by addendum 7 (Henry 14:46: same-family refs -> no)
            sets["L2c_+familyref"] = ["prior_logit"] + lik + cr
        rn = ext.get("ref_iso") or []
        if rn:  # pre-registered rung (addendum 2): own likelihood + fixed-Qwen-reference text-difficulty gap
            sets["L2b_+refnorm"] = ["prior_logit"] + lik + rn
    if LADDER and lik:
        # PRE-DECLARED cumulative ladder (addendum 9): V0 = #5 base (prior + own raw_z), then add groups in the given order
        cum = ["prior_logit"] + lik
        ladder = {"V0_base#5": list(cum)}
        ALIAS = {"qwen_l2b": "ref_iso", "qwen": "ref_iso"}
        for i, raw_key in enumerate(LADDER, 1):
            # a rung may combine parts with '+': 'shared_mistake:minor_z+fingerprint_greedy:fmt_z'
            gs, ext_sel, missing_part = [], {}, None
            for part in raw_key.split("+"):
                key, _, only_col = part.partition(":")  # 'group:col' -> only that column (+ its _all variant)
                key = ALIAS.get(key, key)
                pg = [g for g in ext if key in g and ext[g]]
                if only_col:
                    pg = [g for g in pg if any(k.split(":", 1)[1] in (only_col, only_col + "_all") for k in ext[g])]
                if not pg:
                    missing_part = part; break
                for g in pg:
                    cols_g = [k for k in ext[g] if not only_col or k.split(":", 1)[1] in (only_col, only_col + "_all")]
                    ext_sel[g] = ext_sel.get(g, []) + [k for k in cols_g if k not in ext_sel.get(g, [])]
                    if g not in gs:
                        gs.append(g)
            if missing_part:
                print(f"  ladder: part '{missing_part}' of rung V{i} not found -> rung skipped")
                continue
            if not gs:
                print(f"  ladder: no feature group matching '{key}' -> rung V{i} skipped (prior fallback can't stand in for a signal)")
                continue
            if DEV_PATHS:  # pre-declared gate (addendum 9): a rung's signal must cover every labelled dev student that
                # the BASE (V0) covers (students without even base features, e.g. weights-only fe289b95, are prior anyway)
                base_cov = set(D.loc[D[lik].notna().all(axis=1), "path"]) - WEIGHTS_ONLY  # weights-only students
                # (e.g. fe289b95, a 70B with no generations/gradients) are exempt: they fall back to the exact prior
                gcols = [k for g in gs for k in ext_sel[g]]
                have = set(D.loc[D[gcols].notna().all(axis=1), "path"]) if gcols else set()
                lack = sorted(p_.split("/")[-1][:8] for p_ in (DEV_PATHS & base_cov) - have)
                if lack:
                    print(f"  ladder: '{key}' misses dev students {lack} -> rung V{i} skipped (coverage gate)")
                    continue
            for g in gs:
                cum += [k for k in ext_sel[g] if k not in cum]
            ladder[f"V{i}_+{raw_key.replace(':', '.').replace('+', '&')}"] = list(cum)
        if ONLY_LADDER:
            return ladder
        sets.update(ladder)
    pre = "lift+" if has_lift else "prior+"
    for g, cols in ext.items():
        if cols:
            sets[pre + g] = base + cols
            if "lift_cc" in sets:
                sets["lift_cc+" + g] = sets["lift_cc"] + cols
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
    MISSING = {}
    for name, cols in sets.items():
        P_all[name] = {}
        # students lacking ANY feature of this set (in any capability) -> excluded from training, EXACT prior at test
        miss = set()
        for cap in caps:
            for u in units:
                for part in folds[cap, u]:
                    if len(part):
                        bad = part[part[cols].isna().any(axis=1)].path
                        miss |= set(bad)
        MISSING[name] = miss
        for cap in caps:
            preds = []
            for u in units:
                tr, te = folds[cap, u]
                if te.empty:
                    continue
                tr = tr[~tr.path.isin(miss)]
                pr = te.prior_p.values.astype(float).copy()  # exact in-fold prior (no logit clipping)
                ok = ~te.path.isin(miss).values
                if name != "prior" and tr.label.nunique() == 2 and ok.any():
                    pr[ok] = _lr().fit(tr[cols], tr.label).predict_proba(te.loc[ok, cols])[:, 1]
                preds.append(te[["path", "teacher", "label"]].assign(p=pr))
            if not preds:
                continue
            P = pd.concat(preds); P_all[name][cap] = P
            pz = P.p * (P.p >= zero_below)
            out.append(dict(set=name, cap=cap, n=len(P),
                            auc=roc_auc_score(P.label, P.p) if P.label.nunique() == 2 else np.nan,
                            brier=float(((pz - P.label) ** 2).mean())))
        # pooled teacher-presence model (fold-wise): LR on the set's '_all' columns + prior_any
        tpreds = []
        for u in units:
            pri_s = family_prior(lab, fam, caps, teachers, exclude=set(u), floor=floor)
            fn = lambda p, pri_s=pri_s: (lambda f, c_, t: prior_for(pri_s, f, c_, t))
            Dt, tc = teacher_design(F, E, groups, lab, fn, fam, caps, cols)
            tr, te = Dt[~Dt.path.isin(u)], Dt[Dt.path.isin(u)]
            if te.empty:
                continue
            pr = 1 / (1 + np.exp(-te.prior_any.values))
            tr = tr[~tr.path.isin(miss)].dropna(subset=tc); okt = (~te.path.isin(miss) & te[tc].notna().all(axis=1)).values
            if name != "prior" and tr.label_any.nunique() == 2 and okt.any():
                pr[okt] = _lr().fit(tr[tc], tr.label_any).predict_proba(te.loc[okt, tc])[:, 1]
            tpreds.append(te[["path", "teacher"]].assign(label=te.label_any.values, p=pr))
        if tpreds:
            TP = pd.concat(tpreds); P_all[name]["__teacher__"] = TP
            out.append(dict(set=name, cap="presence", n=len(TP),
                            auc=roc_auc_score(TP.label, TP.p) if TP.label.nunique() == 2 else np.nan,
                            brier=float(((TP.p - TP.label) ** 2).mean())))
        # teacher level: does the student have this teacher in ANY capability? q = 1 - prod(1 - p_c)
        if len([k for k in P_all[name] if k in caps]) == len(caps):
            A = pd.concat([P.assign(cap=c_) for c_, P in P_all[name].items() if c_ in caps])
            Q = A.groupby(["path", "teacher"]).agg(label=("label", "max"), q=("p", lambda v: 1 - np.prod(1 - np.asarray(v))))
            qz = Q.q * (Q.q >= zero_below)
            out.append(dict(set=name, cap="teacher", n=len(Q),
                            auc=roc_auc_score(Q.label, Q.q) if Q.label.nunique() == 2 else np.nan,
                            brier=float(((qz - Q.label) ** 2).mean())))
    print("  missing-feature fallback (exact in-fold prior, excluded from training) per set: "
          + ", ".join(f"{n_}={len(m_)}" for n_, m_ in MISSING.items() if n_ != "prior"))
    loso_ablation.MISSING = MISSING
    # per-subset report (MIRA 15:23 innovation 3): dev publics vs synthetic known-teacher students
    syn = {s_["path"] for s_ in EXTRA_STUDENTS}
    if syn:
        print("\n  LPO by subset (mean per-capability Brier / teacher-level AUC): dev publics | synthetic students")
        for name in sets:
            parts = []
            for subset, keep in (("dev", lambda p_: p_ not in syn), ("synth", lambda p_: p_ in syn)):
                fr = [P[P.path.map(keep)] for c_, P in P_all.get(name, {}).items() if c_ in caps]
                fr = [f_ for f_ in fr if len(f_)]
                if not fr:
                    parts.append(f"{subset} n/a"); continue
                A_ = pd.concat(fr); br = float(((A_.p - A_.label) ** 2).mean())
                Q_ = A_.groupby(["path", "teacher"]).agg(y=("label", "max"), q=("p", "max"))
                au = roc_auc_score(Q_.y, Q_.q) if Q_.y.nunique() == 2 else float("nan")
                parts.append(f"{subset} {br:.4f} / {au:.3f} (n={A_.path.nunique()})")
            print(f"    {name:18s} " + "  |  ".join(parts))
    return pd.DataFrame(out), sets, units, P_all


def set_scores(T, caps, select_on):
    """set -> selection score (lower is better): mean per-capability Brier, teacher-level, or presence-model Brier."""
    if select_on == "presence" and (T.cap == "presence").any():
        return T[T.cap == "presence"].set_index("set").brier
    if select_on == "teacher" and (T.cap == "teacher").any():
        return T[T.cap == "teacher"].set_index("set").brier
    return T[T.cap.isin(caps)].groupby("set", sort=False).brier.mean()


def print_ablation(T, caps, units, zero_below, title=""):
    short = lambda u: "+".join(p.split("/")[-1][:8] for p in u)
    print(f"\nLeave-pair-out ablation{title}: {len(units)} folds over {sum(map(len, units))} labelled public students "
          f"[{', '.join(short(u) for u in units)}]\n  cells: AUC / Brier (Brier after zeroing p<{zero_below})")
    cols_ = caps + ["teacher", "presence"]
    hdr = f"  {'set':16s}" + "".join(f"{c:>16s}" for c in cols_) + f"{'mean cap Brier':>16s}"
    print(hdr); print("  " + "-" * (len(hdr) - 2))
    for name, G in T.groupby("set", sort=False):
        g = G.set_index("cap")
        cells = "".join(f"{(f'{g.auc[c]:.3f}' if pd.notna(g.auc.get(c)) else '  -  ') + ' / ' + f'{g.brier[c]:.3f}':>16s}"
                        if c in g.index else f"{'n/a':>16s}" for c in cols_)
        print(f"  {name:16s}{cells}{G[G.cap.isin(caps)].brier.mean():16.4f}")
    print("  ('teacher' = does the student have this teacher in ANY capability, q = 1 - prod(1 - p_cap))")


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
def _tok_fit(pos, xcol):
    mu_g = float(pos.y.mean()) if len(pos) else math.log(100.0)
    fam_mu = {f: (G.y.sum() + TOK_K * mu_g) / (len(G) + TOK_K) for f, G in pos.groupby("family")}
    mu_f = pos.family.map(lambda f: fam_mu.get(f, mu_g))
    b = 0.0
    if xcol and pos[xcol].notna().sum() >= 4:
        ok = pos[xcol].notna(); x, e = pos.loc[ok, xcol].values, (pos.y - mu_f)[ok].values
        b = float((x * e).sum() / ((x * x).sum() + 1.0))  # ridge, lambda=1
    resid = pos.y - mu_f - b * pos[xcol].fillna(0) if xcol else pos.y - mu_f
    s2 = max(float(resid.var()) if len(resid) > 1 else TOK_S2_FLOOR, TOK_S2_FLOOR)
    return mu_g, fam_mu, b, s2


def fit_tokens(F, lab, fam, caps, units=()):
    """log(tokens) ~ shrunk family intercept + b * x on public positive cells, x = RAW cohort-centred lift (ccr_cap,
    magnitude matters for amount, so not z'd) if available, else z_cap. Prints the leave-pair-out amount error vs a
    constant-100M baseline. Returns predict(path, cap, x) -> {mean, variance} (lognormal)."""
    pos = lab[(lab.label == 1) & (lab.tokens > 0)].copy()
    pos["y"] = np.log(pos.tokens); pos["family"] = pos.path.map(fam)
    xcol = None
    if len(F):
        src = "ccr" if any(c_.startswith("ccr_") for c_ in F.columns) else "z"
        look = F.set_index(["path", "teacher"])
        pos["x"] = [float(look.at[(r.path, r.teacher), f"{src}_{r.cap}"]) if (r.path, r.teacher) in look.index
                    and f"{src}_{r.cap}" in look.columns else np.nan for r in pos.itertuples()]
        xcol = "x" if pos.x.notna().any() else None
    mu_g, fam_mu, b, s2 = _tok_fit(pos, xcol)
    print(f"  tokens: x={'raw cohort-centred lift' if xcol and src == 'ccr' else ('z lift' if xcol else 'none')}; "
          f"global median {math.exp(mu_g):.0f}M; family medians "
          + ", ".join(f"{f}={math.exp(m):.0f}M" for f, m in fam_mu.items()) + f"; slope b={b:+.3f}; log-var {s2:.2f}")
    # leave-pair-out amount error on the public positive cells
    errs = []
    for u in units or [(p,) for p in pos.path.unique()]:
        tr, te = pos[~pos.path.isin(u)], pos[pos.path.isin(u)]
        if te.empty or tr.empty:
            continue
        mg, fm, bb, ss = _tok_fit(tr, xcol)
        for r in te.itertuples():
            mu = fm.get(r.family, mg) + bb * (getattr(r, "x", 0.0) if xcol and getattr(r, "x", np.nan) == getattr(r, "x", np.nan) else 0.0)
            errs.append(dict(unit="+".join(p.split("/")[-1][:8] for p in u), true=r.tokens, pred=math.exp(mu + ss / 2),
                             lerr=abs(mu + ss / 2 - r.y), lbase=abs(math.log(100.0) - r.y)))
    if errs:
        E = pd.DataFrame(errs)
        print(f"  token amounts, leave-pair-out over {E.unit.nunique()} folds / {len(E)} positive public cells: "
              f"mean |log error| model {E.lerr.mean():.3f} vs constant-100M {E.lbase.mean():.3f} "
              f"(median abs error {(E.pred - E.true).abs().median():.0f}M vs {(100 - E.true).abs().median():.0f}M)")
        for un, G in E.groupby("unit"):
            print(f"    {un:20s} true {sorted(set(G.true.round(0)))}  pred {G.pred.round(0).unique()[:4]}")

    def predict(path, cap, x=0.0):
        mu = fam_mu.get(fam.get(path), mu_g) + b * (x if xcol else 0.0)
        return dict(mean=round(math.exp(mu + s2 / 2), 2), variance=round((math.exp(s2) - 1) * math.exp(2 * mu + s2), 1))
    return predict


# ---------------------------------------------------------------- build
def build(c, a):
    caps = list(c["categories"]); teachers = teacher_names(c)
    studs = all_students(c); fam = {s["path"]: s.get("family") for s in studs}; ctrl = control_paths(c)
    if a.isolation:
        # no family grouping by metadata, no reference-derived controls (de732cc1), no reference-built fallback file:
        # one GLOBAL prior from the public labels (allowed, Henry 13:52), and only the labelled public controls are {}
        fam = {p: "global" for p in fam}
        global FLAT_PRIOR
        FLAT_PRIOR = a.iso_prior == "none"
        print(f"  ISOLATION prior: {'FLAT (one overall base rate; no teacher/family rates from the public key)' if FLAT_PRIOR else 'global per-(teacher, capability) base rate from the public labels'}")
        ctrl = set()  # controls are predicted from their own signals like everyone else (no metadata special-casing)
        a.prior = None; a.clean_from = None
        # consume ISOLATION feature CSVs (LYRA's outputs/isolation_features.csv: raw_z, xcap, xcap_z; later SCOUT /
        # TF-IDF isolation CSVs): only files whose name contains 'isolation' are accepted in this mode
        _iso = lambda f: re.search(r"(^|[_\-.])iso(lation)?([_\-.]|$)", pathlib.Path(f).name.lower()) is not None
        iso_files = [f for f in (a.features or []) if _iso(f) and "familyref" not in pathlib.Path(f).name]
        dropped = [f for f in (a.features or []) if f not in iso_files]
        if dropped:
            print(f"  ISOLATION: ignoring non-isolation feature files {dropped}")
        if not iso_files:
            iso_files = [str(f) for f in sorted(list((ROOT / "outputs").glob("*.csv")) + list((ROOT / "outputs").glob("*.parquet")))
                         if _iso(f) and "familyref" not in f.name]  # same-family references are out (Henry 14:46)
        a.features = iso_files
        # own raw-z / ocap / zlib built-ins are ALWAYS available when scores exist (alongside the CSVs), so an
        # explicit --feature-set lift (or any own-feature set) works; ops 15:04
        sp = pathlib.Path(a.scores)
        a.iso_own = sp.exists() or sp.with_suffix("").is_dir() or sp.is_dir()
        if not a.iso_own and a.feature_set in ("lift", "iso_zlib", "iso_z+zlib", "iso_ocap", "iso_z+ocap", "iso_all"):
            sys.exit(f"--feature-set {a.feature_set} needs the student's own log-probs: --scores {a.scores} not found")
        print(f"  ISOLATION: feature CSVs {iso_files or 'none -> computing own z/ocap/zlib from --scores'}")
    if a.extra_key:
        K = json.load(open(a.extra_key))
        EXTRA_KEY.clear(); EXTRA_KEY.update(K)
        EXTRA_STUDENTS.clear()
        for rid in K:
            EXTRA_STUDENTS.append(dict(name=rid.split("/")[-1], path=rid, split="synthetic", family="synthetic"))
        for s_ in EXTRA_STUDENTS:
            fam[s_["path"]] = "global" if a.isolation else "synthetic"
        print(f"  EXTRA KEY: {len(K)} synthetic known-teacher students added to calibration/validation (never submitted)")
    lab = load_labels(c, include_controls=a.isolation); lab = lab[lab.teacher.isin(teachers)]
    # LOCKBOX (Felix's EVAL_POLICY, 14:31): these public students are never used to fit, select or gate anything
    lock = {s["path"] for s in studs if s["name"] in set(filter(None, (a.lockbox or "").split(",")))}
    if lock:
        lab = lab[~lab.path.isin(lock)]
        print(f"  LOCKBOX: {sorted(p_.split('/')[-1][:8] for p_ in lock)} excluded from every fit/selection/gate "
              f"({lab.path.nunique()} dev students labelled)")
    lab_full = lab
    if a.holdout_teacher:
        global HOLDOUT_TEACHER
        HOLDOUT_TEACHER = a.holdout_teacher
        lab = lab[lab.teacher != a.holdout_teacher]
        print(f"  HELD-OUT TEACHER: all '{a.holdout_teacher}' label rows dropped from calibration ({len(lab_full) - len(lab)} rows); "
              f"its text/features are kept")
    pri = family_prior(lab, fam, caps, teachers)
    DEV_PATHS.clear(); DEV_PATHS.update(p_ for p_ in set(lab.path) if not p_.startswith("synth"))
    WEIGHTS_ONLY.clear(); WEIGHTS_ONLY.update(s_["path"] for s_ in studs if s_.get("weights_only") or s_["name"] in
                                              ("fe289b95", "9a2b75d6", "fb32c437"))
    ext = json.load(open(a.prior)) if a.prior and pathlib.Path(a.prior).exists() else {}
    print(f"teachers ({len(teachers)}): {' '.join(teachers)}")

    if a.method == "prior" or (a.isolation and not getattr(a, "iso_own", True)):
        F = pd.DataFrame(columns=["path", "teacher"])  # isolation with CSVs: all signal comes from the CSV features
    else:
        F = iso_features(c, a.scores, caps) if a.isolation else lift_features(c, a.scores, caps, a.reference_free)
    if a.verify_reference_free and a.method != "prior":
        verify_reference_free(c, a.scores, caps)
    if a.reference_free and len(F):
        # z_* is student-relative (no base) and res_* is a reference-free residual that is NOT numerically identical
        # to the base-subtracted res; cc_* / rk_* are identical. Label sets accordingly in the writeup.
        pass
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
        runs, lpo_preds = {}, {}
        for fl in dict.fromkeys([0.0, a.prior_floor]):
            T, sets, units, Pf = loso_ablation(F, E, groups, lab, fam, caps, teachers, a.zero_below, twins, fl)
            if len(T):
                print_ablation(T, caps, units, a.zero_below, f" (prior floor {fl:g})")
                runs[fl] = (T, sets); lpo_preds[fl] = Pf
        if runs:
            best = {fl: set_scores(T, caps, a.select_on) for fl, (T, _) in runs.items()}
            print(f"\n  selecting on {'TEACHER-level' if a.select_on == 'teacher' else 'mean per-capability'} leave-pair-out Brier")
            leaky = {st for _, (_, sets_) in runs.items() for st, cols_ in sets_.items()
                     if any(k.startswith("cohort:") for k in cols_)} if not a.allow_cohort_selection else set()
            if leaky:
                print(f"\n  NOTE: {sorted(leaky)} use cohort features, whose public rows are leave-self-out (a twin's cohort_p "
                      f"= its partner's labels): shown for reference, EXCLUDED from automatic selection "
                      f"(--allow-cohort-selection to override; prefer a pre-declared near-twin copy rule instead)")
            if a.feature_set:
                floor = min(best, key=lambda fl: best[fl].get(a.feature_set, np.inf)); chosen = a.feature_set
            else:
                ncols = {st: len(cols_) for _, (_, sets_) in runs.items() for st, cols_ in sets_.items()}
                cand = [(fl, st, b) for fl, sc in best.items() for st, b in sc.items() if st not in leaky]
                bmin = min(b for _, _, b in cand)
                # within TOL of the best: prefer the simpler set (fewer columns), then no floor, then lower Brier
                near = [x for x in cand if x[2] <= bmin + a.select_tol]
                floor, chosen, _ = min(near, key=lambda x: (ncols[x[1]], x[0], x[2]))
                print(f"\n  selection: best mean Brier {bmin:.4f}; {len(near)} (floor, set) within +{a.select_tol:g}: "
                      + ", ".join(f"{st}@{fl:g}={b:.4f}" for fl, st, b in sorted(near, key=lambda x: x[2]))
                      + f" -> simplest: {chosen} @ floor {floor:g}")
            if len(runs) > 1:
                print(f"  prior floor: best non-leaky set with floor 0 = "
                      f"{best[0.0][[i for i in best[0.0].index if i not in leaky]].min():.4f}, with floor {a.prior_floor:g} = "
                      f"{best[a.prior_floor][[i for i in best[a.prior_floor].index if i not in leaky]].min():.4f} -> floor {floor:g}")
            T, sets = runs[floor]
            if chosen not in sets:
                sys.exit(f"--feature-set {chosen!r} not available; have {list(sets)}")
            cols = sets[chosen]
            print(f"  -> using feature set '{chosen}' ({'forced' if a.feature_set else 'simplest within tolerance of the lowest leave-pair-out mean Brier'}): {cols}")
            T.assign(chosen=T.set == chosen, prior_floor=floor).to_csv(ROOT / "outputs/ablation_loso.csv", index=False)
            pri = family_prior(lab, fam, caps, teachers, floor=floor)
            if chosen != "prior":
                for cap in caps:
                    D = design(F, E, groups, lab, lambda p: (lambda f, c_, t: prior_for(pri, f, c_, t)), fam, cap)
                    Dm = D[~D[cols].isna().groupby(D.path).transform("any").any(axis=1)]
                    models[cap] = _lr().fit(Dm[cols], Dm.label) if Dm.label.nunique() == 2 else None
    # final pooled teacher-presence model (for --teacher-mode presence) on all labelled publics
    pres_final = {}
    if a.teacher_mode == "presence" and chosen != "prior":
        fnp = lambda _: (lambda f, c_, t: prior_for(pri, f, c_, t))
        Dt, tc = teacher_design(F, E, groups, lab, fnp, fam, caps, cols)
        if Dt.label_any.nunique() == 2:
            Dt = Dt.dropna(subset=tc)
            tm = _lr().fit(Dt[tc], Dt.label_any)
            Da, _ = teacher_design(F, E, groups, None, fnp, fam, caps, cols)
            for k in tc:
                if k not in Da:
                    Da[k] = np.nan
            okp = Da[tc].notna().all(axis=1)
            Da["pi"] = 1 / (1 + np.exp(-Da.prior_any))
            if okp.any():
                Da.loc[okp, "pi"] = tm.predict_proba(Da.loc[okp, tc])[:, 1]
            pres_final = {p_: dict(zip(G.teacher, G.pi)) for p_, G in Da.groupby("path")}
            print(f"  presence model: features {tc}; predicted for {len(pres_final)} students")
    # sibling-teacher confusion (MIRA 14:24 #3): on the chosen set's leave-pair-out predictions
    if "lpo_preds" in locals() and lpo_preds.get(floor, {}).get(chosen):
        PAIRS = [("large", "large3"), ("maverick", "muse")]
        Pc = pd.concat([P.assign(cap=c_) for c_, P in lpo_preds[floor][chosen].items() if c_ in caps])
        print("\n  sibling-teacher confusion (chosen set, leave-pair-out, per student x capability cell where exactly one of the pair is true):")
        for t1, t2 in PAIRS:
            W_ = Pc[Pc.teacher.isin([t1, t2])].pivot_table(index=["path", "cap"], columns="teacher", values=["p", "label"])
            if W_.empty or ("label", t1) not in W_ or ("label", t2) not in W_:
                continue
            one = W_[(W_[("label", t1)] + W_[("label", t2)]) == 1]
            right = ((one[("p", t1)] > one[("p", t2)]) == (one[("label", t1)] == 1)).sum()
            print(f"    {t1} vs {t2}: {right}/{len(one)} cells ranked the true one higher"
                  + (f"; mean p true {np.mean(np.where(one[('label', t1)] == 1, one[('p', t1)], one[('p', t2)])):.2f} vs "
                     f"sibling {np.mean(np.where(one[('label', t1)] == 1, one[('p', t2)], one[('p', t1)])):.2f}" if len(one) else ""))
    if a.holdout_teacher and chosen != "prior":
        heldout_teacher_report(F, E, groups, lab, lab_full, fam, caps, teachers, cols, twins, floor, a.holdout_teacher)
    tok_units = holdout_units(sorted(set(lab.path)), twins)
    tok_pred = fit_tokens(F, lab, fam, caps, tok_units) if a.amounts != "none" or a.token_report else (lambda *x: None)

    clean = clean_students(a.clean_from, studs, a.clean_ratio) if a.clean_from else set()
    nofeat, fb_used, fb_models = set(), {}, {}
    sets_final = (runs[floor][1] if ("runs" in locals() and runs and floor in runs) else {})
    preds, source = {}, {}
    for s in studs:
        p = s["path"]
        if p in ctrl:
            preds[p] = {}; source[p] = "control"; continue
        if p in clean:
            preds[p] = {}; source[p] = "clean (weight delta ~0)"; continue
        cell = {}
        # model a student only if it HAS at least one of the chosen set's non-prior features; otherwise the model would
        # just echo a refit prior -> use the official fallback file instead (e.g. weights-only students under a lift set)
        lift_cols = {k for k in cols if not k.startswith(tuple(f"{g}:" for g in groups)) and k != "prior_logit"}
        ext_groups = {k.split(":")[0] for k in cols if ":" in k}
        has_own = (p in lifted and bool(lift_cols)) or (
            len(E) > 0 and p in set(E.path) and any(E.loc[E.path == p, [c_ for c_ in E.columns if c_.split(":")[0] in ext_groups]].notna().any()))
        if p in modelled and chosen != "prior" and has_own:
            Fp = F[F.path == p] if len(F) else F
            Ep = E[E.path == p] if len(E) else E
            for cap in caps:
                D = design(Fp, Ep, groups, None, lambda _: (lambda f, c_, t: prior_for(pri, f, c_, t)), fam, cap)
                for k in cols:  # a column this student lacks entirely -> NaN -> exact prior below (never 0)
                    if k not in D:
                        D[k] = np.nan
                if models[cap] is None or D[cols].isna().any().any():
                    pr, used = D.prior_p.values, None  # missing ANY chosen feature -> EXACT prior, never imputed
                    if a.rung_fallback and chosen.startswith("V") and sets_final:
                        # addendum 10b: deepest EARLIER ladder rung whose features this student has (V3 -> V2 -> V1 -> V0)
                        order_ = [n_ for n_ in sets_final if n_.startswith("V")]
                        for rn in reversed(order_[:order_.index(chosen)] if chosen in order_ else []):
                            rc = sets_final[rn]
                            if all(k in D.columns for k in rc) and not D[rc].isna().any().any():
                                key_ = (rn, cap)
                                if key_ not in fb_models:
                                    Df = design(F, E, groups, lab, lambda p_: (lambda f, c_, t: prior_for(pri, f, c_, t)), fam, cap)
                                    Df = Df[~Df[rc].isna().groupby(Df.path).transform("any").any(axis=1)]
                                    fb_models[key_] = _lr().fit(Df[rc], Df.label) if Df.label.nunique() == 2 else None
                                if fb_models[key_] is not None:
                                    pr, used = fb_models[key_].predict_proba(D[rc])[:, 1], rn
                                    break
                    if used:
                        fb_used[p] = used
                    else:
                        nofeat.add(p)
                else:
                    pr = models[cap].predict_proba(D[cols])[:, 1]
                xs = (D.ccr_cap if "ccr_cap" in D else D.z_cap).fillna(0.0)
                cell[cap] = [(t, float(x), float(z)) for t, x, z in zip(D.teacher, pr, xs)]
            source[p] = chosen if p in lifted else chosen + " (no lift)"
        else:
            for cap in caps:
                if p in ext and cap in (ext[p] or {}):
                    cell[cap] = [(t, float(x), 0.0) for t, x in ext[p][cap].items() if t in teachers]
                else:
                    cell[cap] = [(t, prior_for(pri, fam.get(p), cap, t), 0.0) for t in teachers]
            source[p] = "prior(file)" if p in ext else "prior"
        if source[p] == "prior" and a.isolation:
            # missing-feature fallback ASSERT: a student without any isolation features gets exactly the prior
            for cap, lst in cell.items():
                for t, x, _ in lst:
                    assert abs(x - prior_for(pri, fam.get(p), cap, t)) < 1e-12, f"fallback for {p} {cap} {t} is not the prior"
            fallback_n = locals().get("fallback_n", 0) + 1
        if source[p] == "prior(file)":  # reproduce official #1 exactly: no zeroing, no rounding, no amounts
            preds[p] = {cap: {t: v for t, v in d.items() if t in teachers} for cap, d in (ext[p] or {}).items()
                        if isinstance(d, dict)}
            preds[p] = {cap: d for cap, d in preds[p].items() if d}
            continue
        preds[p] = render(cell, a.teacher_mode, a.zero_below, a.amounts, a.amount_threshold,
                          lambda cap, z, p=p: tok_pred(p, cap, z), presence=pres_final.get(p))
    # LPO prior cells for EVERY labelled public student (dense, as in shift_probes.py), used by --lpo-dry-run for
    # students the fold predictions don't cover (no lift/features, e.g. weights-only fe289b95). Without this they were
    # rendered as {} and every LPO dry-run score was biased low (prior 57.09 vs 67.07 dense; ATLAS 13:40).
    lpo_prior_cells, lpo_prior_cells_f0 = {}, {}
    for u in holdout_units(sorted(set(lab.path)), twins):
        pri_u = family_prior(lab, fam, caps, teachers, exclude=set(u), floor=floor)
        pri_0 = family_prior(lab, fam, caps, teachers, exclude=set(u), floor=0.0)
        for p_ in u:
            lpo_prior_cells[p_] = {cap: [(t, prior_for(pri_u, fam.get(p_), cap, t), 0.0) for t in teachers] for cap in caps}
            lpo_prior_cells_f0[p_] = {cap: [(t, prior_for(pri_0, fam.get(p_), cap, t), 0.0) for t in teachers] for cap in caps}
    if fb_used:
        print(f"  RUNG FALLBACK (addendum 10b): {len(fb_used)} students lacked a feature of '{chosen}' and were scored by an "
              f"earlier rung: " + ", ".join(f"{p_.split('/')[-1][:8]}->{r_}" for p_, r_ in sorted(fb_used.items())))
        for p_, r_ in fb_used.items():
            source[p_] = f"{chosen} -> fallback {r_}"
        nofeat -= set(fb_used)
    if nofeat:
        print(f"  production: {len(nofeat)} students lack >=1 feature of '{chosen}' -> EXACT prior: "
              + " ".join(sorted(p_.split('/')[-1][:8] for p_ in nofeat)))
        for p_ in nofeat:
            source[p_] = "prior (missing feature)"
    if a.isolation:
        nfb = sum(1 for v in source.values() if v == "prior")
        if chosen == "prior":
            print(f"  ISOLATION fallback check: chosen set is the prior itself -> all {nfb} students get exactly the prior (asserted)")
        else:
            print(f"  ISOLATION fallback check: {nfb} students without isolation features -> exactly the prior (asserted); "
                  f"{len(studs) - nfb} modelled")
    info_lock = lock
    info = {"lpo": (lpo_preds.get(floor) or {}).get(chosen) if "lpo_preds" in locals() else None, "lock": info_lock,
            "lpo_all": lpo_preds.get(floor) if "lpo_preds" in locals() else None,
            "lpo_prior_cells": lpo_prior_cells, "lpo_prior_cells_f0": lpo_prior_cells_f0}
    return preds, source, studs, chosen, info


POOLED_RT, POOLED_RC = 4.3, 1.5     # pooled split-score unit-weight ratios (true:false), see work/nova/metric-model.md
METRIC_K1, METRIC_K2 = 19.108, 2.802  # fitted teacher-presence and cell weights (see work/nova/metric-model.md)


def render(cell, mode, zero_below, amounts="none", amount_threshold=0.6, tok=None, presence=None):
    """{cap: [(teacher, p, x)]} -> submission cells for one student.
    cap    : per-capability probabilities (default)
    wide   : teacher-wide q = 1 - prod(1 - p_cap) directly under the student (fills all 4 capabilities)
    capmax : per-capability, each teacher's cap vector rescaled so its MAX cell equals q (boosts teacher presence,
             keeps the capability placement). The metric facts say a wrong teacher costs ~19.7/student and a missed
             capability ~2.6, so teacher presence matters most."""
    thr = max(MIN_P, zero_below)
    by_t = {}
    for cap, lst in cell.items():
        for t, x, z in lst:
            by_t.setdefault(t, {})[cap] = (min(1.0, max(0.0, x)), z)
    q = {t: 1 - float(np.prod([1 - v[0] for v in d.values()])) for t, d in by_t.items()}
    if mode == "wide":
        return {t: round(v, 4) for t, v in q.items() if v >= thr}
    if mode == "presence":
        # pooled presence pi_t (teacher-level model) allocated over capabilities in proportion to the per-capability
        # evidence: the top capability cell gets pi_t, the others p_c * pi_t / max_c p_c
        pi = presence or {}
        out = {}
        for t, d in by_t.items():
            m = max(v[0] for v in d.values())
            for cap, (x, z) in d.items():
                y_ = x * pi[t] / m if (t in pi and m > 0) else x
                if y_ >= thr:
                    out.setdefault(cap, {})[t] = round(min(1.0, y_), 4)
        return out
    if mode == "pooled":
        # Pooled split-score fit (13:35, 27 probes from the node dump, RMSE 2.5): per pooled unit, a missed TRUE teacher
        # costs ~R_T = 4.3x a false teacher, a true cell ~R_C = 1.5x a false cell (squared error). Expected-loss optimum
        # for a belief pi: p* = R*pi / (R*pi + 1 - pi). Cells get R_C; each teacher's top cell is raised to the teacher-
        # presence optimum with R_T, using pi_t = max_c p_tc (noisy-OR overstates presence, per MIRA's judges).
        out = {}
        for t, d in by_t.items():
            top = max(d, key=lambda c_: d[c_][0]); pit = d[top][0]
            qstar = POOLED_RT * pit / (POOLED_RT * pit + 1 - pit) if pit < 1 else 1.0
            for cap, (x, z) in d.items():
                y_ = POOLED_RC * x / (POOLED_RC * x + 1 - x) if x < 1 else 1.0
                if cap == top:
                    y_ = max(y_, qstar)
                if y_ >= thr:
                    out.setdefault(cap, {})[t] = round(y_, 4)
        return out
    if mode == "metric":
        # Fitted scorer (13:15, 36 per-student probe scores, RMSE 1.4): score = 100*exp(-L/100),
        # L = K1*sum_t (max_c p_tc - y_t)^2 + K2*sum_tc (p_tc - y_tc)^2 + small amount terms.
        # Minimising E[L] per teacher: non-top cells stay calibrated; the top cell moves toward the teacher-presence
        # probability pi_t = 1 - prod(1 - p_c): p_top = (K1*pi_t + K2*p_top) / (K1 + K2).
        out = {}
        for t, d in by_t.items():
            top = max(d, key=lambda c_: d[c_][0])
            for cap, (x, z) in d.items():
                if cap == top:
                    x = (METRIC_K1 * q[t] + METRIC_K2 * x) / (METRIC_K1 + METRIC_K2)
                if x >= thr:
                    out.setdefault(cap, {})[t] = round(x, 4)
        return out
    out = {}
    for t, d in by_t.items():
        m = max(v[0] for v in d.values())
        for cap, (x, z) in d.items():
            if mode == "capmax" and m > 0:
                x = x * q[t] / m
            if x < thr:
                continue
            if amounts == "confident" and x >= amount_threshold and tok is not None:
                out.setdefault(cap, {})[t] = tok(cap, z)
            else:
                out.setdefault(cap, {})[t] = round(x, 4)
    return out


def lpo_dry_run(info, sets_wanted, modes, a, ctrl, pub):
    """Out-of-sample dry runs: public students predicted by the leave-pair-out folds (never trained on their own
    labels), rendered per output mode, scored by the REAL metric. Free (dry runs only)."""
    P_all = info.get("lpo_all") or {}
    caps_all = ["reasoning", "math", "IF", "agentic"]
    if not P_all:
        print("  lpo-dry-run: no leave-pair-out predictions (no lift/features?)"); return []
    names = list(P_all) if sets_wanted == ["all"] else sets_wanted
    if a.print_deltas and "prior" not in names:
        names = ["prior"] + names  # deltas need the prior in the same batch
    rows, per_student = [], {}
    outdir = ROOT / "outputs/lpo_dry"; outdir.mkdir(parents=True, exist_ok=True)
    for name in names:
        if name not in P_all or not P_all[name]:
            print(f"  lpo-dry-run: set {name!r} unavailable"); continue
        cells = {}
        for cap, P in P_all[name].items():
            if cap not in caps_all:
                continue
            for r in P.itertuples():
                cells.setdefault(r.path, {}).setdefault(cap, []).append((r.teacher, float(r.p), 0.0))
        if name == "prior":  # exactly shift_probes.py's 'base': dense family prior re-fit without the pair, no floor
            cells = dict(info.get("lpo_prior_cells_f0") or {})
        TPf = P_all[name].get("__teacher__")
        pres = {} if TPf is None else {p_: dict(zip(G.teacher, G.p)) for p_, G in TPf.groupby("path")}
        for mode in modes:
            fallback = info.get("lpo_prior_cells") or {}
            body = {p: ({} if p in ctrl else render(cells.get(p) or fallback.get(p, {}), mode, a.zero_below, presence=pres.get(p)))
                    for p in sorted(pub)}
            n_fb = sum(1 for p in pub if p not in ctrl and not cells.get(p) and fallback.get(p))
            f = outdir / f"{name.replace('+', '_')}__{mode}.json"; json.dump(body, open(f, "w"), indent=1)
            sc = None
            if not a.no_submit:
                from genealogy import DistillationPrediction
                res_ = DistillationPrediction(to_client(body)).submit(dry_run=True)
                sc = res_.public_score; per_student[(name, mode)] = dict(res_.public_student_scores)
            rows.append((name, mode, sc, f.name + (f" (+{n_fb} students on the LPO prior: no features)" if n_fb else "")))
    print(f"\n  OUT-OF-SAMPLE dry runs (leave-pair-out predictions for the public students; controls {'{}' if ctrl else 'predicted like everyone (isolation)'}):")
    for name, mode, sc, fn in sorted(rows, key=lambda r: -(r[2] or 0)):
        print(f"    {name:18s} {mode:7s} {('%.2f' % sc) if sc is not None else '(not submitted: --no-submit)':>10s}   {fn}")
    if a.print_deltas and per_student:
        base_ = per_student.get(("prior", "cap")) or next((v for (n_, m_), v in per_student.items() if n_ == "prior"), None)
        if base_:
            print("\n  PER-STUDENT deltas vs the LPO prior (same dry-run batch; caveat: the server's per-student scores depend on "
                  "the set submitted, so they're diagnostic, not additive):")
            studs_ = sorted(base_)
            print("    " + f"{'set/mode':26s}" + "".join(f"{s_.split('/')[-1][:8]:>10s}" for s_ in studs_) + f"{'split':>9s}")
            print("    " + f"{'prior (abs)':26s}" + "".join(f"{base_[s_]:10.2f}" for s_ in studs_))
            for (n_, m_), v in per_student.items():
                if n_ == "prior":
                    continue
                tot = [r[2] for r in rows if r[0] == n_ and r[1] == m_][0]; ptot = [r[2] for r in rows if r[0] == "prior" and r[1] == m_]
                print("    " + f"{n_ + '/' + m_:26s}" + "".join(f"{v.get(s_, float('nan')) - base_[s_]:+10.2f}" for s_ in studs_)
                      + (f"{tot - ptot[0]:+9.2f}" if ptot else ""))
    return rows


def to_client(preds):
    from genealogy import AmountPrediction
    return {s: {cap: {t: (AmountPrediction(mean=v["mean"], variance=v["variance"]) if isinstance(v, dict) else v)
                      for t, v in d.items()} for cap, d in caps.items()} for s, caps in preds.items()}


def append_results(path, line):
    path = pathlib.Path(path)
    if not path.exists():
        path.write_text("| time (PT) | type | tag | method | amounts | public score | file |\n|---|---|---|---|---|---|---|\n")
    with open(path, "a") as f:
        f.write(line + "\n")
    print("logged to", path)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--method", choices=["lift", "prior"], default="lift")
    ap.add_argument("--amounts", choices=["none", "confident"], default="none")
    ap.add_argument("--amount-threshold", type=float, default=0.6)
    ap.add_argument("--prior", default=next((str(f) for f in (ROOT / "outputs/official/family_prior_twin4664_only.json",
                                                                ROOT / "outputs/official/family_prior.json",
                                                                pathlib.Path.home() / "genealogy-hq/work/prior/prior_official.json")
                                             if f.exists()), None),
                    help="fallback predictions for unmodelled students, passed through UNCHANGED (default: official #2 "
                         "outputs/official/family_prior_twin4664_only.json, else #1 family_prior.json, else the laptop prior)")
    ap.add_argument("--scores", default=str(ROOT / "outputs/logprobs_always.parquet"),
                    help="merged lift parquet or a shard dir (default outputs/logprobs_always.parquet, from "
                         "score_likelihood.py --reasoning always + --merge). Missing -> error, never a silent fallback.")
    ap.add_argument("--results", default=str((ROOT.parent / "results.md") if (ROOT.parent / ".git").exists() else (ROOT / "results.md")))
    ap.add_argument("--tag", default="")
    ap.add_argument("--no-submit", action="store_true")
    ap.add_argument("--official", action="store_true")
    ap.add_argument("--approved-by")
    ap.add_argument("--retry", action="store_true")
    ap.add_argument("--token-report", action="store_true", help="print the token-amount leave-pair-out check even with --amounts none")
    ap.add_argument("--zero-below", type=float, default=0.0,
                    help="omit (=0) cells with p below this. Default 0: probes_v2 (12:57) show calibrated identity beats every "
                         "zeroing/sharpening variant (66.40 vs 65.74 at <0.1, 41-49 for thresholds)")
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
    ap.add_argument("--isolation", action="store_true",
                    help="$500 'checkpoints in isolation' award mode: each student's own log-probs only (raw z + zlib-"
                         "normalised), one GLOBAL prior from public labels, no families/siblings/bases/cohort/fallback file")
    ap.add_argument("--iso-prior", choices=["global", "none"], default="global",
                    help="with --isolation: 'global' = per-(teacher, cap) base rate from public labels (allowed, costs "
                         "generalizability); 'none' = one flat rate, all teacher evidence from the student's own signals")
    ap.add_argument("--ladder", help="comma list of feature-group name substrings, added cumulatively on top of V0 = prior + own "
                                     "raw_z (#5), e.g. synth_judge,fingerprint_plain,fingerprint_greedy,tfidf,selfref")
    ap.add_argument("--rung-fallback", action="store_true",
                    help="addendum 10b (production only, default OFF): a student lacking a feature of the chosen ladder rung "
                         "is scored by the deepest EARLIER rung whose features it has (e.g. V3 -> V2 -> V1 -> V0 -> exact prior)")
    ap.add_argument("--only-ladder", action="store_true", help="restrict candidates to the ladder rungs (pre-declared selection)")
    ap.add_argument("--extra-key", metavar="JSON",
                    help="answer key of SYNTHETIC known-teacher students (organizer key format, keyed by their id as used in "
                         "the feature/score files). Added to calibration + leave-pair-out validation as singletons; never "
                         "submitted; reported separately (dev vs synthetic)")
    ap.add_argument("--holdout-teacher", metavar="T",
                    help="drop ALL label rows of teacher T from calibration (keep its features), then report whether T is "
                         "recovered on the dev publics (AUC on T's cells, its rank where true). Generalisation test")
    ap.add_argument("--reference-free", action="store_true",
                    help="build all lift features from RAW student log-probs only; base/reference/control rows are never "
                         "read. cc/rk are identical to the base-subtracted ones; z/res become student-relative variants.")
    ap.add_argument("--verify-reference-free", action="store_true", help="print the numerical cc/rk identity check")
    ap.add_argument("--teacher-mode", choices=["cap", "wide", "capmax", "metric", "pooled", "presence"], default="cap",
                    help="cap: per-capability probs; wide: teacher-wide q=1-prod(1-p) under the student; capmax: per-cap "
                         "rescaled so each teacher's max cell = q; metric: optimum under the fitted scorer (top cell pulled toward q with "
                         "weight K1/(K1+K2)=0.87). Compare with --lpo-dry-run.")
    ap.add_argument("--select-on", choices=["teacher", "cap", "presence"], default="teacher",
                    help="selection criterion: teacher-level leave-pair-out Brier (default: wrong teacher ~19.7 pts vs "
                         "missed capability ~2.6) or mean per-capability Brier")
    ap.add_argument("--lpo-dry-run", nargs="*", metavar="SET",
                    help="out-of-sample DRY RUNS of the leave-pair-out public predictions with the real metric, for the "
                         "chosen set (no args), the named sets, or 'all'; modes from --lpo-modes. Free; no official slot.")
    ap.add_argument("--lpo-modes", default="cap,presence")
    ap.add_argument("--lockbox", default="d3b3835d,fc7a68f0",
                    help="public students held out of EVERY fit/selection/gate (Felix's EVAL_POLICY); '' disables")
    ap.add_argument("--lockbox-check", action="store_true",
                    help="dry-run the production predictions for the lockbox students only (once, right before an official)")
    ap.add_argument("--print-deltas", action="store_true",
                    help="with --lpo-dry-run: per held-out student, candidate score minus the LPO prior's (prior auto-added)")
    ap.add_argument("--select-tol", type=float, default=0.005,
                    help="sets within this mean Brier of the best count as tied; the simplest (fewest columns) wins")
    ap.add_argument("--allow-cohort-selection", action="store_true",
                    help="let sets with cohort features be auto-selected (leaky under leave-pair-out; off by default)")
    ap.add_argument("--feature-set", help="force a feature set from the ablation (e.g. lift, lift+cohort, all) "
                                          "instead of the lowest LOSO Brier")
    a = ap.parse_args()
    if a.official and not a.approved_by:
        sys.exit("refusing: --official uses a submission slot and needs Anna's explicit OK -> add --approved-by Anna")
    c = apply_base_overrides(cfg(), a.base)
    global LADDER, ONLY_LADDER
    LADDER = [x.strip() for x in (a.ladder or "").split(",") if x.strip()]; ONLY_LADDER = a.only_ladder
    if a.features is None:
        # cohort features are NOT auto-loaded: their public rows are leave-self-out, so a twin's cohort_p copies its
        # partner's labels and leave-pair-out validation would be leaky. Pass them explicitly to see them.
        a.features = [str(f) for f in (ROOT / "outputs/scout_features.csv", ROOT / "outputs/gda_features.csv",
                                       ROOT / "outputs/prefill_features.csv") if f.exists()]
    preds, source, studs, chosen, info = build(c, a)
    tag = a.tag or (("ISOLATION-" + ("flat-" if a.isolation and a.iso_prior == "none" else "") if a.isolation else "") + f"{a.method if a.method == 'prior' else chosen}-{a.amounts}" + ("" if a.isolation else "-reffree" if a.reference_free else "")).replace("+", "_")
    outdir = ROOT / "outputs"; outdir.mkdir(exist_ok=True)
    pub = {s["path"] for s in studs if s["split"] == "public"}
    print("sources:", {k: sum(v == k for v in source.values()) for k in sorted(set(source.values()))})

    if a.lockbox_check:
        # the ONE unbiased check before an official: production predictions (fit on dev students only) for the
        # lockbox students, dry-run alone. Run it once, right before the official; never tune on it.
        lock = info.get("lock") or set()
        body = {p: preds[p] for p in lock}
        f = outdir / f"lockbox_{tag}.json"; json.dump(body, open(f, "w"), indent=1); print("wrote", f)
        if not a.no_submit and body:
            from genealogy import DistillationPrediction
            r = DistillationPrediction(to_client(body)).submit(dry_run=True)
            print(f"LOCKBOX CHECK ({tag}): {r.public_score:.2f}  " + "  ".join(f"{k.split('/')[-1][:8]} {v:.2f}" for k, v in r.public_student_scores.items()))
            append_results(a.results, f"| {dt.datetime.now():%H:%M} | LOCKBOX check | {tag} | {chosen} | - | {r.public_score:.2f} | {f.name} |")
        return
    if a.lpo_dry_run is not None:
        rows = lpo_dry_run(info, a.lpo_dry_run or [chosen], a.lpo_modes.split(","), a, set() if a.isolation else control_paths(c),
                           pub - (info.get("lock") or set()))
        for name, mode, sc, fn in rows:
            if sc is not None:
                append_results(a.results, f"| {dt.datetime.now():%H:%M} | dry (LPO, out-of-sample) | {name} | {mode} | - | {sc:.2f} | lpo_dry/{fn} |")
        return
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
        append_results(a.results, f"| {dt.datetime.now():%H:%M} | dry | {tag} | {chosen} | {a.amounts} | {res.public_score:.2f} | {f.name} |")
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
    append_results(a.results, f"| {dt.datetime.now():%H:%M} | OFFICIAL (ok: {a.approved_by}) | {tag} | {chosen} | {a.amounts} | "
                               f"{res.public_score:.2f} / private {res.private_score} | {f.name} |")


if __name__ == "__main__":
    main()
