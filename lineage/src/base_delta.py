"""Sprint idea: behavioural distance to the base. Per student: RMS over probes of (mean_lp student - mean_lp base),
and cosine between students' per-probe delta vectors. Small RMS -> probably undistilled (control-like).
Usage: python base_delta.py FAMILY=BASEMODEL ... -> prints; writes ../outputs/sprint/base_delta.csv"""
import sys, numpy as np, pandas as pd
sys.path.insert(0, ".")
from common import cfg, all_students, ROOT
c = cfg(); lp = pd.read_parquet(ROOT / "outputs/logprobs.parquet"); S = {s["name"]: s for s in all_students(c)}
lp["probe"] = lp.teacher + "|" + lp.id.astype(str)
bases = dict(a.split("=", 1) for a in sys.argv[1:])
rows = []
for fam, b in bases.items():
    names = [n for n, s in S.items() if s["family"] == fam and n in set(lp.model)]
    M = lp[lp.model.isin(names + [b])].pivot(index="model", columns="probe", values="mean_lp").dropna(axis=1)
    if b not in M.index: print("no base scores for", fam, b); continue
    D = M.loc[[n for n in names if n != b]] - M.loc[b]
    print(f"\n=== {fam} base={b} mean_lp base {M.loc[b].mean():.3f}, students {M.loc[names].mean(1).mean():.3f}")
    Dn = D.div(np.linalg.norm(D.values, axis=1) + 1e-12, axis=0); sim = Dn @ Dn.T
    pub = [n for n in D.index if S[n]["split"] == "public"]
    for n in D.index:
        o = sim.loc[n].drop(n)
        cat = lp[lp.model == n].set_index("probe").category.reindex(D.columns)
        bycat = (D.loc[n] ** 2).groupby(cat.values).mean() ** 0.5
        r = dict(student=n, family=fam, split=S[n]["split"], rms=float((D.loc[n] ** 2).mean() ** 0.5), mean=float(D.loc[n].mean()),
                 **{"rms_" + k: float(v) for k, v in bycat.items()}, nn=o.idxmax(), nn_cos=float(o.max()),
                 **{"cos_" + p: float(sim.loc[n, p]) for p in pub if p != n})
        rows.append(r)
R = pd.DataFrame(rows); R.to_csv(ROOT / "outputs/sprint/base_delta.csv", index=False)
with pd.option_context("display.width", 250, "display.max_columns", 30, "display.float_format", "{:.3f}".format):
    print(R.sort_values(["family", "rms"]).to_string(index=False))
