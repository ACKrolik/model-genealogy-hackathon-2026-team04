"""Prior-offset Bayes blend (task 1, ATLAS 13:13 + MIRA's judges 13:17).

    logit p_cell = logit(offset_cell) + beta * E_cell,   E = reference-free cohort-centred lift z (cc_<cap>)
ONE shrinkage scalar beta >= 0, fit on the labelled public students by leave-pair-out (the offset for a held-out public
student is the family prior re-fit WITHOUT its pair, so beta never sees the held-out labels). beta = 0 reproduces the
offset file BYTE-FOR-BYTE: cells are copied verbatim when beta == 0 or the student has no lift (E = 0), and cells that
are absent from the offset (= 0) stay absent (the blend can re-weight teachers, never invent them).

    python blend.py --offset ../outputs/official/<#3 file>.json --no-submit          # fit beta, LPO report, write JSON
    python blend.py --offset ... --beta 0 --no-submit                                 # identity check vs the offset
    python blend.py --offset ... --lpo-dry-run                                        # real-metric dry run of the LPO blend
    python blend.py --offset ... --official --approved-by Anna                        # all students, uses a slot
Scores: --scores (default outputs/logprobs_always.parquet or the shard dir); always built --reference-free."""
import argparse, datetime as dt, json, math, pathlib, sys, uuid
import numpy as np, pandas as pd
from common import cfg, all_students, teacher_names, control_paths, apply_base_overrides, ROOT
import make_submission as ms

EPS = 1e-4


def lg(p):
    p = min(max(p, EPS), 1 - EPS); return math.log(p / (1 - p))


def sg(x):
    return 1 / (1 + math.exp(-x))


def e_lookup(F, caps, var="cc"):
    """(path, teacher, cap) -> <var> z (cc | cmed | cmin | gcol); missing -> 0."""
    out = {}
    if len(F):
        for r in F.itertuples(index=False):
            d = r._asdict()
            for cap in caps:
                v = d.get(f"{var}_{cap}")
                if v is not None and v == v:
                    out[(d["path"], d["teacher"], cap)] = float(v)
    return out


def blend_student(off, E, path, beta, teachers):
    """offset dict for one student -> blended dict. Verbatim copy when nothing changes."""
    if beta == 0 or not any((path, t, cap) in E for cap in (off or {}) for t in (off.get(cap) or {}) if isinstance(off.get(cap), dict)):
        return off
    out = {}
    for cap, d in off.items():
        if not isinstance(d, dict):  # teacher-wide entry: keep verbatim (cannot be split by capability safely)
            out[cap] = d; continue
        nd = {}
        for t, v in d.items():
            if isinstance(v, dict) or t not in teachers:
                nd[t] = v; continue
            e = E.get((path, t, cap))
            nd[t] = v if e is None or v <= 0 else round(sg(lg(v) + beta * e), 4)
        out[cap] = nd
    return out


def fit_beta(cells, grid):
    """cells: list of (offset_p, E, label). Maximise Bernoulli log-likelihood over beta in grid (>= 0)."""
    best = None
    for b in grid:
        ll = 0.0
        for p, e, y in cells:
            q = min(max(sg(lg(p) + b * e), EPS), 1 - EPS)
            ll += y * math.log(q) + (1 - y) * math.log(1 - q)
        if best is None or ll > best[1]:
            best = (b, ll)
    return best[0]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--offset", required=True, help="official #3 JSON (all students) used as the prior offset")
    ap.add_argument("--scores", default=str(ROOT / "outputs/logprobs_always.parquet"))
    ap.add_argument("--e", default="cc", choices=["cc", "oof", "cmed", "cmin", "gcol"],
                    help="evidence feature. REF-FREE (raw student log-probs only): cc (minus sibling mean), oof (minus "
                         "the OTHER families' mean), cmed/cmin. NOT ref-free: gcol, and oof/cc with --with-base.")
    ap.add_argument("--with-base", action="store_true", help="use base-subtracted lift instead of raw log-probs (NOT ref-free)")
    ap.add_argument("--beta", type=float, help="fix beta instead of fitting it (0 = reproduce the offset)")
    ap.add_argument("--beta-grid", default="0,0.05,0.1,0.15,0.2,0.3,0.4,0.5,0.6,0.8,1.0,1.25,1.5,2.0,2.5,3.0")
    ap.add_argument("--twins", default="5ea7dcfd+397bf05a,fc7a68f0+d3b3835d")
    ap.add_argument("--base", action="append", metavar="FAMILY=REPO")
    ap.add_argument("--lockbox", default="d3b3835d,fc7a68f0")
    ap.add_argument("--no-submit", action="store_true")
    ap.add_argument("--lpo-dry-run", action="store_true")
    ap.add_argument("--official", action="store_true")
    ap.add_argument("--approved-by")
    ap.add_argument("--retry", action="store_true")
    a = ap.parse_args()
    if a.official and not a.approved_by:
        sys.exit("refusing: --official needs Anna's explicit OK -> --approved-by Anna")
    c = apply_base_overrides(cfg(), a.base)
    caps = list(c["categories"]); teachers = ms.teacher_names(c)
    studs = all_students(c); fam = {s["path"]: s.get("family") for s in studs}; ctrl = control_paths(c)
    pub = {s["path"] for s in studs if s["split"] == "public"}
    offset = json.load(open(a.offset))
    missing = [s["path"] for s in studs if s["path"] not in offset]
    if missing:
        print(f"warning: {len(missing)} config students missing from the offset file -> {{}}")
    reffree = a.e != "gcol" and not a.with_base
    F = ms.lift_features(c, a.scores, caps, reference_free=reffree)
    print(f"REFERENCE-FREE: {'YES (no base/control/upstream checkpoint read)' if reffree else 'NO (uses base-subtracted lift)'}")
    F = F[~F.path.isin(ctrl)] if len(F) else F
    E = e_lookup(F, caps, a.e)
    print(f"reference-free cc available for {F.path.nunique() if len(F) else 0} students")

    # ---- leave-pair-out fit of beta on labelled public students (offset = in-fold family prior, not #3)
    lab = ms.load_labels(c); lab = lab[lab.teacher.isin(teachers)]
    lock = {s["path"] for s in studs if s["name"] in set(filter(None, a.lockbox.split(",")))}
    if lock:
        lab = lab[~lab.path.isin(lock)]; pub = pub - lock
        print(f"LOCKBOX: {sorted(p_.split('/')[-1][:8] for p_ in lock)} excluded from the beta fit and the LPO dry run")
    name_to_path = {s["name"]: s["path"] for s in studs}
    twins = [tuple(name_to_path.get(n, n) for n in pr.split("+")) for pr in a.twins.split(",") if pr]
    pubs = sorted(set(lab.path) & set(F.path)) if len(F) else []
    units = ms.holdout_units(pubs, twins)
    grid = [float(x) for x in a.beta_grid.split(",")]
    def cells_for(paths, pri):
        out = []
        for r in lab[lab.path.isin(paths)].itertuples():
            out.append((ms.prior_for(pri, fam.get(r.path), r.cap, r.teacher), E.get((r.path, r.teacher, r.cap), 0.0), r.label))
        return out
    fold_rows, betas = [], []
    for u in units:
        pri = ms.family_prior(lab, fam, caps, teachers, exclude=set(u))
        b = fit_beta(cells_for([p for p in pubs if p not in u], pri), grid)
        betas.append(b)
        for p0, e, y in cells_for(list(u), pri):
            fold_rows.append(dict(unit="+".join(x.split("/")[-1][:8] for x in u), p0=p0, p=sg(lg(p0) + b * e), y=y, beta=b))
    if fold_rows:
        R = pd.DataFrame(fold_rows)
        def bal(col):  # balanced Brier: mean over positives and over negatives, averaged
            return 0.5 * ((R[R.y == 1][col] - 1) ** 2).mean() + 0.5 * (R[R.y == 0][col] ** 2).mean()
        print(f"\nleave-pair-out ({len(units)} folds): fold betas {betas}")
        print(f"  plain Brier    offset-only {((R.p0 - R.y) ** 2).mean():.4f}  blend {((R.p - R.y) ** 2).mean():.4f}")
        print(f"  balanced Brier offset-only {bal('p0'):.4f}  blend {bal('p'):.4f}   (pos/neg halves: the split score is pooled + balanced)")
    beta = a.beta if a.beta is not None else (fit_beta(cells_for(pubs, ms.family_prior(lab, fam, caps, teachers)), grid) if pubs else 0.0)
    print(f"beta used: {beta:g} ({'fixed' if a.beta is not None else 'fit on all labelled public students; LPO above is the honest estimate'})")

    preds = {}
    changed = 0
    for s in studs:
        p = s["path"]
        off = offset.get(p, {})
        preds[p] = off if p in ctrl else blend_student(off, E, p, beta, teachers)
        changed += preds[p] is not off
    if a.beta == 0:
        same = all(json.dumps(preds[p], sort_keys=True) == json.dumps(offset.get(p, {}), sort_keys=True) for p in preds)
        print(f"beta=0 identity check vs offset: {'IDENTICAL' if same else 'DIFFERENT (bug!)'}")
    print(f"students changed: {changed} / {len(preds)}")
    outdir = ROOT / "outputs"; outdir.mkdir(exist_ok=True)
    tag = f"blend_{a.e}{'_reffree' if reffree else '_base'}_b{beta:g}"
    f = outdir / f"submission_{tag}_all.json"; json.dump(preds, open(f, "w"), indent=1); print("wrote", f)

    if a.lpo_dry_run and fold_rows:
        body = {p: {} for p in pub}
        # dense LPO prior for every labelled, non-control public student first (no-lift students keep it, E = 0);
        # previously they were left {} and the LPO dry run was biased low
        for u in ms.holdout_units(sorted(set(lab.path)), twins):
            pri = ms.family_prior(lab, fam, caps, teachers, exclude=set(u))
            for p in u:
                if p not in ctrl:
                    body[p] = {cap: {t: round(ms.prior_for(pri, fam.get(p), cap, t), 4) for t in teachers} for cap in caps}
        for u, b in zip(units, betas):
            pri = ms.family_prior(lab, fam, caps, teachers, exclude=set(u))
            for p in u:
                body[p] = {cap: {t: round(sg(lg(ms.prior_for(pri, fam.get(p), cap, t)) + b * E.get((p, t, cap), 0.0)), 4)
                                 for t in teachers} for cap in caps}
        f2 = outdir / f"lpo_dry_{tag}.json"; json.dump(body, open(f2, "w"), indent=1); print("wrote", f2)
        if not a.no_submit:
            from genealogy import DistillationPrediction
            r = DistillationPrediction(ms.to_client(body)).submit(dry_run=True)
            print(f"LPO blend dry run (out-of-sample public): {r.public_score:.2f}")
            for k, v in sorted(r.public_student_scores.items(), key=lambda x: x[1]):
                print(f"   {k.split('/')[-1][:8]} {v:.2f}")
    if a.official:
        from urllib.error import HTTPError
        from genealogy import DistillationPrediction
        kf = outdir / "official_idempotency_key.txt"
        key = kf.read_text().strip() if (a.retry and kf.exists()) else str(uuid.uuid4()); kf.write_text(key)
        try:
            r = DistillationPrediction(ms.to_client(preds)).submit(dry_run=False, idempotency_key=key)
        except HTTPError as e:
            sys.exit(f"HTTP {e.code}: {e.read()[:300]!r}")
        print(f"OFFICIAL public {r.public_score:.2f} private {r.private_score}")


if __name__ == "__main__":
    main()
