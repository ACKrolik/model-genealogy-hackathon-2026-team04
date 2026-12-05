"""Gradient-Delta Alignment, fit side (CPU). Joins cohort_delta.py student delta sketches with gda_grads.py gradient sketches.
For each student (with a real base delta, i.e. groups without "|raw") and each (teacher, category):
  gda_cos_<module> = mean over depth-bin groups of cos(delta_g, -grad_g)          (module = o_proj / down_proj)
  gda_cos          = mean over all shared groups
  gda_cos_z        = z-score of gda_cos across teachers within (student, category)
  gda_alpha        = NNLS weight: delta ~ sum_(t,c) alpha_(t,c) * (-grad_(t,c)), columns and target unit-normalized
Category "all" uses the gradient summed over categories (cos) and sum of alphas over categories (alpha).
Output: outputs/gda_features.csv [student, family, teacher, category, gda_cos, gda_cos_z, gda_alpha, gda_cos_o_proj, gda_cos_down_proj]
Usage: python gda_fit.py [--cohort-out outputs/cohort] [--gda-out outputs/gda] [--dim 32768 --seed 1234 --depth-bins 4]"""
import argparse, glob, json, pathlib, sys
from collections import defaultdict
import numpy as np, pandas as pd
from scipy.optimize import nnls
from common import cfg, all_students, ROOT
import cs

def cos(u, v):
    nu, nv = np.linalg.norm(u), np.linalg.norm(v)
    return float(u @ v / (nu * nv)) if nu > 0 and nv > 0 else np.nan

def zs(v):
    v = np.asarray(v, float); sd = np.nanstd(v)
    return (v - np.nanmean(v)) / sd if sd > 0 else np.zeros_like(v)

def load_grads(gda_out, tag):
    fams = {}
    for f in glob.glob(str(pathlib.Path(gda_out) / f"grads_*__{tag}.npz")):
        z = np.load(f, allow_pickle=False); meta = json.loads(str(z["meta"]))
        G = defaultdict(dict)  # (teacher, cat) -> {group: vec}
        for k in z.files:
            if k == "meta": continue
            t, c, g = k.split("::", 2); G[(t, c)][g] = z[k].astype(np.float64)
        fams[meta["family"]] = (meta, dict(G))
    return fams

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cohort-out", default=str(ROOT / "outputs/cohort")); ap.add_argument("--gda-out", default=str(ROOT / "outputs/gda"))
    ap.add_argument("--dim", type=int, default=1 << 15); ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--depth-bins", type=int, default=4)
    ap.add_argument("--go-students", default=",".join(GO_STUDENTS), help="comma list for the go/no-go printout")
    a = ap.parse_args()
    GO_STUDENTS[:] = a.go_students.split(",")
    c = cfg(); cats = list(c["categories"]); tag = cs.params_tag(a.dim, a.seed, a.depth_bins)
    fams = load_grads(a.gda_out, tag)
    if not fams: sys.exit(f"no grads_*__{tag}.npz in {a.gda_out}")
    print("grad families:", {f: (m["base"], len(G)) for f, (m, G) in fams.items()}, file=sys.stderr)
    caches = sorted(glob.glob(str(pathlib.Path(a.cohort_out) / f"sketches/*__{tag}.npz")))
    if not caches: sys.exit(f"no cohort sketches *__{tag}.npz in {a.cohort_out}/sketches (dim/seed/bins must match)")
    rows = []
    for fn in caches:
        meta, _, sk = cs.cd.read_cache(fn)
        name, fam = meta["name"], meta["family"]
        if fam not in fams: continue
        gmeta, G = fams[fam]
        if meta.get("ref") in (None, "none"): print(f"skip {name}: no base delta (raw sketch)", file=sys.stderr); continue
        if meta["ref"] == name: continue
        groups = sorted(set(sk) & set().union(*[set(v) for v in G.values()]))
        groups = [g for g in groups if not g.endswith("|raw")]
        if not groups: print(f"skip {name}: no shared groups", file=sys.stderr); continue
        cells = sorted(G)
        teachers = sorted({t for t, _ in cells})
        def feat(gd):
            per = {g: cos(sk[g], -gd[g]) for g in groups if g in gd}
            mods = {m: np.nanmean([v for g, v in per.items() if g.split("|")[0].endswith(m)] or [np.nan]) for m in ("o_proj", "down_proj")}
            return np.nanmean(list(per.values())) if per else np.nan, mods
        # NNLS over all (t, c) cells
        y = np.concatenate([sk[g] for g in groups]); y = y / (np.linalg.norm(y) or 1)
        X = np.stack([np.concatenate([-G[cl].get(g, np.zeros(a.dim)) for g in groups]) for cl in cells], 1)
        X = X / np.where(np.linalg.norm(X, axis=0) > 0, np.linalg.norm(X, axis=0), 1)
        alpha = dict(zip(cells, nnls(X, y, maxiter=50 * len(cells))[0]))
        for cat in cats + ["all"]:
            recs = []
            for t in teachers:
                if cat == "all":
                    ts = [G[(t, c2)] for c2 in cats if (t, c2) in G]
                    if not ts: continue
                    gd = {g: sum(d[g] for d in ts if g in d) for g in groups}
                    al = sum(alpha.get((t, c2), 0.0) for c2 in cats)
                else:
                    if (t, cat) not in G: continue
                    gd, al = G[(t, cat)], alpha[(t, cat)]
                v, mods = feat(gd)
                recs.append(dict(student=name, family=fam, teacher=t, category=cat, gda_cos=v, gda_alpha=al,
                                 gda_cos_o_proj=mods["o_proj"], gda_cos_down_proj=mods["down_proj"]))
            zz = zs([r["gda_cos"] for r in recs])
            for r, z_ in zip(recs, zz): r["gda_cos_z"] = z_
            rows += recs
    df = pd.DataFrame(rows, columns=["student", "family", "teacher", "category", "gda_cos", "gda_cos_z", "gda_alpha", "gda_cos_o_proj", "gda_cos_down_proj"])
    out = ROOT / "outputs/gda_features.csv"; out.parent.mkdir(exist_ok=True); df.to_csv(out, index=False)
    print(f"wrote {len(df)} rows for {df.student.nunique()} students -> {out}")
    public_check(c, df)

def public_check(c, df):
    kp = ROOT / c.get("answer_key", "data/public_key.json")
    if not kp.exists() or df.empty: return
    name_of = {s["path"]: s["name"] for s in all_students(c)}
    hits = {"gda_cos": 0, "gda_alpha": 0}; tot = 0
    for path, k in json.load(open(kp)).items():
        st = name_of.get(path, path.split("/")[-1][:8])
        for cat, d in k.get("ground_truth", {}).items():
            pos = {t for t, v in d.items() if v}
            sub = df[(df.student == st) & (df.category == cat)]
            if not pos or sub.empty: continue
            tot += 1; line = f"  {st} {cat:9s} truth={sorted(pos)}"
            for col in hits:
                top = sub.sort_values(col, ascending=False).teacher.iloc[0]; hits[col] += top in pos; line += f" {col}:{top}{'*' if top in pos else ''}"
            print(line)
    if tot: print("public top-1:", {k: f"{v}/{tot}" for k, v in hits.items()}, f"(chance ~{1/df.teacher.nunique():.2f})")
    go_check(c, df, name_of)

GO_STUDENTS = ["d0f25bd6", "378bfb1c", "fc7a68f0", "d3b3835d"]  # public Gemma students (ATLAS go/no-go, ~1:30)

def go_check(c, df, name_of):
    """For each go-student and category: rank of the true teacher(s) among all teachers by gda_cos (1 = best)."""
    key = {name_of.get(p, p.split("/")[-1][:8]): k for p, k in json.load(open(ROOT / c.get("answer_key", "data/public_key.json"))).items()}
    print("\nGO/NO-GO (true teacher rank by gda_cos within (student, category); 1 = top):")
    n1 = n = 0; ranks = []
    for st in GO_STUDENTS:
        if st not in key or df[df.student == st].empty: print(f"  {st}: no GDA rows"); continue
        for cat, d in key[st]["ground_truth"].items():
            pos = {t for t, v in d.items() if v}; sub = df[(df.student == st) & (df.category == cat)]
            if not pos or sub.empty: continue
            order = list(sub.sort_values("gda_cos", ascending=False).teacher)
            r = min(order.index(t) + 1 for t in pos if t in order) if pos & set(order) else None
            if r is None: continue
            n += 1; n1 += r == 1; ranks.append(r)
            print(f"  {st} {cat:9s} truth={sorted(pos)} rank={r}/{len(order)} top={order[0]}")
    if n:
        k = df.teacher.nunique()
        print(f"  => top-1 {n1}/{n} (chance ~{n/k:.1f}), mean rank {np.mean(ranks):.2f} (chance ~{(k+1)/2:.1f}). "
              f"Suggest GO if top-1 >= {max(2, round(n/k*2))} or mean rank clearly below chance.")

if __name__ == "__main__":
    main()
