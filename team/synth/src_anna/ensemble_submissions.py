"""ensemble_submissions.py: forecast combination of two submission files (MIRA 16:31, ATLAS 16:34; pre-registered
GitHub prereg 031c56a + a72d52b): ENS_w = clip(w * A + (1 - w) * B, 0, 1) per cell.
A = official #7 (judge + #4), B = isolation v3. Union of cells; an omitted cell counts as 0 (the evaluator's rule).
Pre-declared grid w in {0.5, 0.7, 0.85}, plus a per-family variant (w = 0.5 for the families where #7 kept #4:
31B, Apertus, the Llama/unknown weights-only family; w = 0.85 elsewhere).

OVERRIDES (copied from A verbatim, never averaged): students that are {} in A (controls / clean calls), students listed
in --keep-a (exact-twin copies, default 4664657d), and the lockbox students (--lockbox). Token AMOUNT cells of A
({mean, variance}) are copied from A verbatim; B's amounts are ignored.

    python ensemble_submissions.py --a <#7.json> --b <iso_v3.json> [--keep-a 4664657d,...]            # write ens_*.json (all 43)
    python ensemble_submissions.py ... --a-oof A_oof.csv --b-oof B_oof.csv --key ../data/public_key.json  # nested dev eval (Brier/AUC)
    python ensemble_submissions.py ... --a-oof ... --b-oof ... --dry-run                                 # + real-metric dry runs on dev OOF
    python ensemble_submissions.py ... --lockbox-check ens_w0.7.json                                     # one-time lockbox look
OOF CSVs = each model's OUT-OF-FOLD probabilities for the labelled dev students: student, capability, teacher, p.
Scoring in --nested-dev: cell Brier (the scorer is Brier-like per our probe fits) + teacher-level AUC; '--dry-run' adds the
REAL metric (server dry runs of the dev OOF combinations)."""
import argparse, json, pathlib, sys
import numpy as np, pandas as pd
import yaml

CAPS = ["reasoning", "math", "IF", "agentic"]
GRID = [0.5, 0.7, 0.85]
SMALL_FAMS = {"gemma4_text", "apertus1p5_text", "unknown"}


def short(s):
    return str(s).split("/")[-1][:8]


def cells(sub):
    out = {}
    for s, d in sub.items():
        for c, tv in (d or {}).items():
            if isinstance(tv, dict):
                for t, v in tv.items():
                    if not isinstance(v, dict):
                        out[(s, c, t)] = float(v)
            elif c not in CAPS:  # teacher-wide entry -> all four capabilities
                for cap in CAPS:
                    out.setdefault((s, cap, c), float(tv))
    return out


def amounts(sub):
    return {(s, c, t): v for s, d in sub.items() for c, tv in (d or {}).items() if isinstance(tv, dict)
            for t, v in tv.items() if isinstance(v, dict)}


def combine(A, B, wfun, keep):
    ca, cb, am = cells(A), cells(B), amounts(A)
    frozen = {s for s in A if (not A[s]) or short(s) in keep}
    out = {s: {} for s in set(A) | set(B)}
    for s in frozen:
        out[s] = A[s]
    for (s, c, t) in set(ca) | set(cb):
        if s in frozen or (s, c, t) in am:
            continue
        w = wfun(s)
        v = min(1.0, max(0.0, w * ca.get((s, c, t), 0.0) + (1 - w) * cb.get((s, c, t), 0.0)))
        if v > 0:
            out[s].setdefault(c, {})[t] = round(v, 4)
    for (s, c, t), v in am.items():  # A's token amounts verbatim
        if s not in frozen:
            out[s].setdefault(c, {})[t] = v
    return out


def oof_table(path):
    D = pd.read_csv(path, dtype={"student": str})
    if "capability" not in D and "category" in D:
        D = D.rename(columns={"category": "capability"})
    D["short"] = D.student.map(short)
    return D[["short", "capability", "teacher", "p"]]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--a", required=True, help="official #7 JSON (all 43)"); ap.add_argument("--b", required=True, help="iso v3 JSON")
    ap.add_argument("--keep-a", default="4664657d", help="comma short ids copied verbatim from A (exact-twin overrides)")
    ap.add_argument("--weights", help="build only these: comma list of w values and/or 'family' (default: 0.5,0.7,0.85,family)")
    ap.add_argument("--family-map", help="override the family weights, e.g. 'gemma4_text=0.5,apertus1p5_text=0.5,unknown=0.5,*=0.85'")
    ap.add_argument("--nested-dev", action="store_true", help="score the grid on the OOF tables (needs --a-oof and --b-oof)")
    ap.add_argument("--config", default="../config.yaml")
    ap.add_argument("--out-dir", default="../outputs/ensemble")
    ap.add_argument("--a-oof"); ap.add_argument("--b-oof"); ap.add_argument("--key", default="../data/public_key.json")
    ap.add_argument("--lockbox", default="d3b3835d,fc7a68f0"); ap.add_argument("--twins", default="5ea7dcfd+397bf05a")
    ap.add_argument("--dry-run", action="store_true"); ap.add_argument("--lockbox-check")
    a = ap.parse_args()
    lock = set(filter(None, a.lockbox.split(",")))
    keep = set(filter(None, a.keep_a.split(","))) | lock  # lockbox rows are copied from A verbatim too
    cf = yaml.safe_load(open(a.config))
    fam = {s["path"]: s.get("family") for sp in ("public", "private") for s in cf["students"][sp]}
    A, B = json.load(open(a.a)), json.load(open(a.b))
    out = pathlib.Path(a.out_dir); out.mkdir(parents=True, exist_ok=True)

    if a.lockbox_check:
        E = json.load(open(a.lockbox_check)); body = {s: E[s] for s in E if short(s) in lock}
        from genealogy import DistillationPrediction
        import make_submission as ms
        r = DistillationPrediction(ms.to_client(body)).submit(dry_run=True)
        print(f"LOCKBOX look ({a.lockbox_check}): {r.public_score:.2f}  " + "  ".join(f"{short(k)} {v:.2f}" for k, v in r.public_student_scores.items()))
        return

    fmap = {"__default__": 0.85, **{f_: 0.5 for f_ in SMALL_FAMS}}
    if a.family_map:
        for kv in a.family_map.split(","):
            k_, _, v_ = kv.partition("="); fmap["__default__" if k_ == "*" else k_] = float(v_)
    famw = lambda s: fmap.get(fam.get(s), fmap["__default__"])
    want = [x.strip() for x in (a.weights or "0.5,0.7,0.85,family").split(",") if x.strip()]
    variants = {}
    for x in want:
        variants["family" if x == "family" else f"w{float(x):g}"] = famw if x == "family" else (lambda w: (lambda s: w))(float(x))
    for name, wf in variants.items():
        E = combine(A, B, wf, keep)
        missing = set(A) - set(E)
        f = out / f"ens_{name}.json"; json.dump(E, open(f, "w"), indent=1)
        print(f"wrote {f}: {len(E)} students ({sum(1 for s in E if not E[s])} empty), {sum(len(v) for d in E.values() for v in d.values())} cells"
              + (f"; MISSING vs A: {len(missing)}" if missing else ""))

    if not (a.a_oof and a.b_oof):
        if a.nested_dev:
            sys.exit("--nested-dev needs --a-oof and --b-oof")
        print("(no OOF files -> no nested dev evaluation; pass --nested-dev --a-oof/--b-oof)"); return
    key = json.load(open(a.key))
    lab = pd.DataFrame([dict(short=short(s), capability=c, teacher=t, y=int(y)) for s, d in key.items() if short(s) not in lock
                        for c, tv in d["ground_truth"].items() for t, y in tv.items() if t != "llama405"])
    Ao, Bo = oof_table(a.a_oof), oof_table(a.b_oof)
    M = lab.merge(Ao.rename(columns={"p": "pa"}), on=["short", "capability", "teacher"], how="left") \
           .merge(Bo.rename(columns={"p": "pb"}), on=["short", "capability", "teacher"], how="left").fillna({"pa": 0.0, "pb": 0.0})
    pathmap = {short(p): p for p in fam}
    M["family"] = M.short.map(lambda x: fam.get(pathmap.get(x)))
    twin = [set(x.split("+")) for x in a.twins.split(",") if x]
    units, seen = [], set()
    for ts in twin:
        u = [s for s in M.short.unique() if s in ts]
        if u: units.append(u); seen |= set(u)
    units += [[s] for s in M.short.unique() if s not in seen]
    from sklearn.metrics import roc_auc_score
    def score(df, w):
        p = w * df.pa + (1 - w) * df.pb
        Q = df.assign(p=p).groupby(["short", "teacher"]).agg(y=("y", "max"), q=("p", "max"))
        return float(((p - df.y) ** 2).mean()), (roc_auc_score(Q.y, Q.q) if Q.y.nunique() == 2 else float("nan"))
    print(f"\nnested dev evaluation ({len(units)} folds, {M.short.nunique()} dev students, lockbox excluded; omitted cell = 0)")
    print(f"  {'variant':10s} {'Brier':>8s} {'teacher AUC':>12s}")
    for nm, w in [("A only", 1.0), ("B only", 0.0)] + [(f"w{w}", w) for w in GRID]:
        br, au = score(M, w); print(f"  {nm:10s} {br:8.4f} {au:12.3f}")
    fw = M.family.map(lambda f_: fmap.get(f_, fmap["__default__"]))
    pf = fw * M.pa + (1 - fw) * M.pb
    print(f"  {'family':10s} {float(((pf - M.y) ** 2).mean()):8.4f}")
    # nested choice of w: pick on training folds, score the held-out fold
    picks, held = [], []
    for u in units:
        tr, te = M[~M.short.isin(u)], M[M.short.isin(u)]
        w_ = min(GRID, key=lambda w: score(tr, w)[0]); picks.append(w_)
        held.append(te.assign(p=w_ * te.pa + (1 - w_) * te.pb))
    H = pd.concat(held)
    print(f"  NESTED (w chosen on training folds): Brier {float(((H.p - H.y) ** 2).mean()):.4f}; picks per fold {picks}")
    if a.dry_run:
        from genealogy import DistillationPrediction
        import make_submission as ms
        print("\n  real-metric DRY RUNS on dev OOF (out-of-sample, same batch):")
        for nm, w in [("A only", 1.0), ("B only", 0.0)] + [(f"w{w}", w) for w in GRID]:
            body = {}
            for r in M.itertuples():
                v = w * r.pa + (1 - w) * r.pb
                body.setdefault(pathmap.get(r.short, r.short), {})
                if v > 0:
                    body[pathmap.get(r.short, r.short)].setdefault(r.capability, {})[r.teacher] = round(v, 4)
            res = DistillationPrediction(ms.to_client(body)).submit(dry_run=True)
            print(f"    {nm:10s} {res.public_score:7.2f}   " + " ".join(f"{short(k)} {v:.1f}" for k, v in sorted(res.public_student_scores.items())))


if __name__ == "__main__":
    main()
