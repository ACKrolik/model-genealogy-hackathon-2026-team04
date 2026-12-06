"""Calibration post-processor for ANY judge's probabilities (MIRA 16:24, for the 17:17 retrain).

Arms (each fit in NESTED folds over labelled students, evaluated on held-out students):
  (a) TEACHER: per-teacher intercept on the logit, logit p' = logit p + b_t, fitted by a ridge-penalised logistic
      regression with the judge's logit as a fixed offset. The penalty shrinks b_t toward the public base-rate anchor
      a_t = logit(public rate of t) - logit(mean judge p for t), so with little data the judge is pulled to the base rate.
  (b) STRUCT: per (student, capability), p' = sigmoid((logit p + s) / T), with the shift s solved so that the sum over
      teachers equals K_c = the expected number of true teachers for capability c (training-fold mean; IF ~1.3).
      The temperature T comes from a grid, fit on the training folds by Brier.
  (ab) both: (a), then (b).
Inputs:
  --oof CSV   out-of-fold judge predictions for LABELLED students: student, capability (or category), teacher, p
  --prod JSON production predictions in submission format ({student: {cap: {teacher: p}}}) to recalibrate (optional)
  --key / --extra-key   answer keys (public, synthetic); --lockbox (default d3b3835d,fc7a68f0) is excluded everywhere
Outputs: a nested evaluation table (dev | synthetic: Brier, teacher-level AUC) for none / a / b / ab, and, with --prod,
outputs/calib_<arm>.json for the arm chosen by --arm (default: the best nested dev Brier, ties -> simpler)."""
import argparse, json, math, pathlib, sys
import numpy as np, pandas as pd

CAPS = ["reasoning", "math", "IF", "agentic"]
EPS = 1e-4
lg = lambda p: np.log(np.clip(p, EPS, 1 - EPS) / (1 - np.clip(p, EPS, 1 - EPS)))
sg = lambda x: 1 / (1 + np.exp(-x))


def load_key(paths, lock):
    rows = []
    for pth in paths:
        if not pth:
            continue
        for sid, d in json.load(open(pth)).items():
            short = sid.split("/")[-1][:8]
            if short in lock:
                continue
            for cap, tv in d["ground_truth"].items():
                for t, y in tv.items():
                    rows.append(dict(student=sid, short=short, capability=cap, teacher=t, y=int(y), synth=pth != paths[0]))
    return pd.DataFrame(rows)


def fit_teacher(tr, lam=1.0):
    """b_t by ridge-penalised Newton steps on the Bernoulli log-lik with offset; penalty pulls b_t to the anchor a_t."""
    b = {}
    for t, G in tr.groupby("teacher"):
        off, y = lg(G.p.values), G.y.values
        rate = (y.sum() + 0.5) / (len(y) + 1.0)
        anchor = float(lg(np.array([rate]))[0] - lg(np.array([G.p.mean()]))[0])
        x = anchor
        for _ in range(25):
            q = sg(off + x)
            g = (y - q).sum() - lam * (x - anchor)
            h = -(q * (1 - q)).sum() - lam
            x -= g / h
        b[t] = x
    return b


def apply_teacher(df, b):
    return sg(lg(df.p.values) + df.teacher.map(b).fillna(0.0).values)


def struct_apply(df, K, T, col="p"):
    out = np.empty(len(df))
    for _, idx in df.groupby(["student", "capability"]).groups.items():
        z = lg(df.loc[idx, col].values); k = K.get(df.loc[idx[0], "capability"], 1.0)
        lo, hi = -30.0, 30.0
        for _ in range(60):  # bisection on the shift s so that sum sigmoid((z+s)/T) = k
            m = (lo + hi) / 2
            if sg((z + m) / T).sum() > k: hi = m
            else: lo = m
        out[df.index.get_indexer(idx)] = sg((z + (lo + hi) / 2) / T)
    return out


K_SOURCE = "dev"


def fit_struct(tr, grid=(0.5, 0.75, 1.0, 1.5, 2.0, 3.0)):
    src = tr[~tr.synth] if (K_SOURCE == "dev" and (~tr.synth).any()) else tr  # K from real dev labels by default
    K = src.groupby(["student", "capability"]).y.sum().groupby("capability").mean().to_dict()
    best = None
    for T in grid:
        pr = struct_apply(tr.reset_index(drop=True), K, T)
        br = float(((pr - tr.y.values) ** 2).mean())
        if best is None or br < best[0]:
            best = (br, T)
    return K, best[1]


def run_arm(arm, tr, te):
    te = te.copy(); tr = tr.copy()
    if arm in ("a", "ab"):
        b = fit_teacher(tr); tr["p"] = apply_teacher(tr, b); te["p"] = apply_teacher(te, b)
    if arm in ("b", "ab"):
        K, T = fit_struct(tr.reset_index(drop=True)); te = te.reset_index(drop=True); te["p"] = struct_apply(te, K, T)
    return te


def metrics(df):
    if df.empty:
        return float("nan"), float("nan")
    br = float(((df.p - df.y) ** 2).mean())
    Q = df.groupby(["student", "teacher"]).agg(y=("y", "max"), q=("p", "max"))
    from sklearn.metrics import roc_auc_score
    au = roc_auc_score(Q.y, Q.q) if Q.y.nunique() == 2 else float("nan")
    return br, au


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--oof", required=True); ap.add_argument("--prod")
    ap.add_argument("--key", default="../data/public_key.json"); ap.add_argument("--extra-key")
    ap.add_argument("--lockbox", default="d3b3835d,fc7a68f0")
    ap.add_argument("--twins", default="5ea7dcfd+397bf05a")
    ap.add_argument("--arm", choices=["auto", "none", "a", "b", "ab"], default="auto")
    ap.add_argument("--out-dir", default="../outputs")
    ap.add_argument("--k-source", choices=["dev", "all"], default="dev",
                    help="expected true-teacher count per capability from the real dev labels (default) or dev+synthetic")
    a = ap.parse_args()
    global K_SOURCE; K_SOURCE = a.k_source
    lock = set(filter(None, a.lockbox.split(",")))
    L = load_key([a.key, a.extra_key], lock)
    O = pd.read_csv(a.oof, dtype={"student": str})
    if "capability" not in O and "category" in O:
        O = O.rename(columns={"category": "capability"})
    O["short"] = O.student.astype(str).str.split("/").str[-1].str[:8]
    D = O.merge(L[["short", "capability", "teacher", "y", "synth", "student"]].rename(columns={"student": "sid"}),
                on=["short", "capability", "teacher"], how="inner")
    D = D[~D.short.isin(lock)].copy(); D["student"] = D.sid
    if D.empty:
        sys.exit("no OOF rows matched labelled students")
    # nested folds: twins held out together, every other student alone
    twin_sets = [set(x.split("+")) for x in a.twins.split(",") if x]
    units, seen = [], set()
    for ts in twin_sets:
        u = [s for s in D.student.unique() if s.split("/")[-1][:8] in ts]
        if u: units.append(u); seen |= set(u)
    units += [[s] for s in D.student.unique() if s not in seen]
    res = {}
    for arm in ("none", "a", "b", "ab"):
        parts = []
        for u in units:
            tr, te = D[~D.student.isin(u)], D[D.student.isin(u)]
            parts.append(te.copy() if arm == "none" else run_arm(arm, tr, te))
        P = pd.concat(parts)
        res[arm] = {k: metrics(P[P.synth == (k == "synth")]) for k in ("dev", "synth")}
    print(f"nested held-out evaluation over {len(units)} folds ({D.student.nunique()} labelled students; lockbox excluded)")
    print(f"  {'arm':6s} {'dev Brier / AUC':>22s} {'synthetic Brier / AUC':>26s}")
    for arm, r in res.items():
        print(f"  {arm:6s} {r['dev'][0]:12.4f} / {r['dev'][1]:.3f} {r['synth'][0]:16.4f} / {r['synth'][1]:.3f}")
    arm = a.arm
    if arm == "auto":
        order = ["none", "a", "b", "ab"]; best = min(res[k]["dev"][0] for k in order)
        arm = next(k for k in order if res[k]["dev"][0] <= best + 0.002)  # simplest within 0.002 of the best dev Brier
        print(f"  -> auto-selected arm '{arm}' (simplest within 0.002 of the best nested DEV Brier)")
    if a.prod:
        Pj = json.load(open(a.prod))
        rows = [dict(student=s, capability=c, teacher=t, p=float(v)) for s, d in Pj.items() for c, tv in d.items()
                if isinstance(tv, dict) for t, v in tv.items() if not isinstance(v, dict)]
        PR = pd.DataFrame(rows)
        if arm in ("a", "ab"):
            PR["p"] = apply_teacher(PR, fit_teacher(D))
        if arm in ("b", "ab"):
            K, T = fit_struct(D.reset_index(drop=True)); PR = PR.reset_index(drop=True); PR["p"] = struct_apply(PR, K, T)
            print(f"  structural: K = {dict((k, round(v, 2)) for k, v in K.items())}, T = {T}")
        out = {s: {} for s in Pj}
        for r in PR.itertuples():
            out[r.student].setdefault(r.capability, {})[r.teacher] = round(float(r.p), 4)
        for s, d in Pj.items():  # empty students ({}) stay empty
            if not d:
                out[s] = {}
        f = pathlib.Path(a.out_dir) / f"calib_{arm}.json"; json.dump(out, open(f, "w"), indent=1)
        print(f"wrote {f} ({len(out)} students)")


if __name__ == "__main__":
    main()
