"""Honest score for the lift fit: every labelled public student is predicted by a model fitted WITHOUT it (twins held
out together, prior re-fitted in the fold too), and the out-of-fold predictions are dry-run together. DRY RUN ONLY
(goes through dryrun.py, whose URL is hard-coded to ?dry_run=true).

usage: python lift_loo.py --scores ../outputs/logprobs_always.parquet [--base FAMILY=REPO] [--zero-below 0.1 0.2]
Controls are sent as {} (they are the known bases); students without lift get the fold's prior.
Variants: feature set x per-capability / pooled-over-capabilities regression x shrink toward the prior x zero-below.
Writes outputs/lift_v2/oof_<variant>.json and outputs/lift_v2/loo_table.csv."""
import argparse, json, pathlib, sys
import numpy as np, pandas as pd
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import make_submission as M
from common import cfg, all_students, teacher_names, control_paths, apply_base_overrides, ROOT
from dryrun import dry_run


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scores", required=True)
    ap.add_argument("--base", action="append")
    ap.add_argument("--twins", default="5ea7dcfd+397bf05a,fc7a68f0+d3b3835d")
    ap.add_argument("--zero-below", type=float, nargs="+", default=[0.1])
    ap.add_argument("--floor", type=float, nargs="+", default=[0.0, 0.03])
    ap.add_argument("--shrink", type=float, nargs="+", default=[1.0, 0.5], help="weight of the model vs the prior (logit space)")
    ap.add_argument("--sets", nargs="*")
    ap.add_argument("--no-submit", action="store_true")
    a = ap.parse_args()
    c = apply_base_overrides(cfg(), a.base)
    caps = list(c["categories"]); teachers = teacher_names(c)
    studs = all_students(c); fam = {s["path"]: s.get("family") for s in studs}; ctrl = control_paths(c)
    name_of = {s["path"]: s["name"] for s in studs}; path_of = {v: k for k, v in name_of.items()}
    lab = M.load_labels(c); lab = lab[lab.teacher.isin(teachers)]
    F = M.lift_features(c, a.scores, caps); F = F[F.teacher.isin(teachers) & ~F.path.isin(ctrl)]
    E = pd.DataFrame(); groups = {}
    labelled = sorted(set(lab.path)); lifted = sorted(set(F.path) & set(lab.path))
    twins = [tuple(path_of.get(n, n) for n in pair.split("+")) for pair in a.twins.split(",") if pair]
    units = M.holdout_units(labelled, twins)
    print(f"labelled public (non-control): {len(labelled)}; with lift: {len(lifted)}; folds: {len(units)}")
    outdir = ROOT / "outputs/lift_v2"; outdir.mkdir(parents=True, exist_ok=True)
    rows = []
    for floor in a.floor:
        full = M.family_prior(lab, fam, caps, teachers, floor=floor)
        D0 = M.design(F, E, groups, lab, lambda p: (lambda f, c_, t: M.prior_for(full, f, c_, t)), fam, caps[0])
        sets = M.feature_sets(True, groups, D0)
        if a.sets:
            sets = {k: v for k, v in sets.items() if k in a.sets or k == "prior"}
        # out-of-fold designs
        tr, te, pri = {}, {}, {}
        for u in units:
            pri[u] = M.family_prior(lab, fam, caps, teachers, exclude=set(u), floor=floor)
            for cap in caps:
                Ds = M.design(F, E, groups, lab, lambda p, P=pri[u]: (lambda f, c_, t: M.prior_for(P, f, c_, t)), fam, cap)
                tr[cap, u] = Ds[~Ds.path.isin(u)].assign(cap=cap); te[cap, u] = Ds[Ds.path.isin(u)].assign(cap=cap)
        for name, cols in sets.items():
            for pooled in ([False] if name == "prior" else [False, True]):
                for w in ([1.0] if name == "prior" else a.shrink):
                    oof = {}  # path -> cap -> teacher -> p
                    for u in units:
                        mdl = None
                        if pooled and name != "prior":
                            TR = pd.concat([tr[cap, u] for cap in caps])
                            mdl = M._lr().fit(TR[cols], TR.label) if TR.label.nunique() == 2 else None
                        for cap in caps:
                            t_ = te[cap, u]
                            p0 = 1 / (1 + np.exp(-t_.prior_logit.values)) if len(t_) else np.array([])
                            if name != "prior" and len(t_):
                                m = mdl if pooled else (M._lr().fit(tr[cap, u][cols], tr[cap, u].label)
                                                        if tr[cap, u].label.nunique() == 2 else None)
                                if m is not None:
                                    lm = M.logit(m.predict_proba(t_[cols])[:, 1])
                                    p0 = 1 / (1 + np.exp(-(w * lm + (1 - w) * t_.prior_logit.values)))
                            for p, t, x in zip(t_.path, t_.teacher, p0):
                                oof.setdefault(p, {}).setdefault(cap, {})[t] = float(x)
                        for p in u:  # held-out students without lift rows -> the fold's prior
                            if p not in oof:
                                oof[p] = {cap: {t: M.prior_for(pri[u], fam.get(p), cap, t) for t in teachers} for cap in caps}
                    # cell metrics on lifted students
                    y = lab.set_index(["path", "cap", "teacher"]).label
                    cells = [(p, cp, t, x) for p in lifted for cp in caps for t, x in oof[p][cp].items()]
                    yy = np.array([y[(p, cp, t)] for p, cp, t, _ in cells]); pp = np.array([x for *_, x in cells])
                    from sklearn.metrics import roc_auc_score
                    for zb in a.zero_below:
                        body = {p: {cp: {t: round(min(1.0, x), 4) for t, x in d.items() if x >= max(zb, M.MIN_P)}
                                    for cp, d in v.items()} for p, v in oof.items()}
                        body = {p: {cp: d for cp, d in v.items() if d} for p, v in body.items()}
                        for p in ctrl:
                            body[p] = {}
                        tag = f"{name}{'_pooled' if pooled else ''}_w{w:g}_floor{floor:g}_zb{zb:g}".replace("+", "_")
                        json.dump(body, open(outdir / f"oof_{tag}.json", "w"), indent=1)
                        r = dict(variant=tag, set=name, pooled=pooled, w=w, floor=floor, zb=zb,
                                 auc=roc_auc_score(yy, pp), brier=float((((pp * (pp >= zb)) - yy) ** 2).mean()))
                        if not a.no_submit:
                            o = dry_run(body, tag="liftv2-oof:" + tag)
                            r["loo_public"] = o["public_score"]
                            per = o["per_student"]
                            r["loo_lifted6"] = float(np.mean([per[name_of[p]] for p in lifted if name_of[p] in per]))
                            r.update({"s_" + k: v for k, v in per.items()})
                        rows.append(r)
                        print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items()
                               if not k.startswith("s_")}, flush=True)
    T = pd.DataFrame(rows)
    T.to_csv(outdir / "loo_table.csv", index=False)
    pd.set_option("display.width", 250); pd.set_option("display.max_rows", 200)
    key = "loo_public" if "loo_public" in T else "brier"
    print(T.sort_values(key, ascending=(key == "brier")).drop(columns=["set", "pooled", "w", "floor", "zb"]).round(3).to_string(index=False))


if __name__ == "__main__":
    main()
