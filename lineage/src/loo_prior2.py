"""Metric-aware priors, scored honestly: every public student is predicted from the OTHER public students (twins held
out together) and the 9 leave-out predictions are dry-run together (DRY RUN ONLY). The best variant is then fit on all
9 public students and written for all 43 students to ../outputs/sprint/pred_<variant>_all43.json.
Metric facts used (from metric_probe.py): errors are ~quadratic; a wrong/missed TEACHER (max over its capabilities)
costs ~8x a wrong capability cell, so the top cell of a teacher should carry P(teacher used at all)."""
import json, sys
sys.path.insert(0, ".")
from common import cfg, all_students, ROOT
from dryrun import dry_run
c = cfg(); key = json.load(open(ROOT / c["answer_key"])); S = all_students(c)
T = [t for t in c["teacher_codenames"] if t != "llama405"]; CAPS = c["categories"]
fam = {s["path"]: s["family"] for s in S}
TW = [{"henryac/5ea7dcfd35dc4b9d82f3d8a801486928", "henryac/397bf05a05d141c2a3460640ebe2f226"},
      {"henryac/fc7a68f0c333419bad1899a077b74179", "henryac/d3b3835d3dc148b9a89afae76e9b559a"}]
y = lambda s, cp, t: key[s]["ground_truth"][cp].get(t, 0)
def cellp(train, a=0.0):
    n = len(train); return {(cp, t): (sum(y(s, cp, t) for s in train) + a) / (n + 2 * a) for cp in CAPS for t in T}
def anyp(train, a=0.0):
    n = len(train); return {t: (sum(max(y(s, cp, t) for cp in CAPS) for s in train) + a) / (n + 2 * a) for t in T}
def v_pooled(train, f, a=0.0, temper=1.0, tmax=False, k=None, zb=0.1):
    def one(tr):
        p = cellp(tr, a)
        if tmax:
            A = anyp(tr, a)
            for t in T:
                best = max(CAPS, key=lambda cp: p[(cp, t)])
                if A[t] > 0: p[(best, t)] = max(p[(best, t)], A[t])
        return p
    p = one(train)
    F = [s for s in train if fam[s] == f and f != "unknown"]
    if k is not None and F:
        pf = one(F); p = {kk: (len(F) * pf[kk] + k * p[kk]) / (len(F) + k) for kk in p}
    return {cp: {t: round(min(1, p[(cp, t)] * temper), 4) for t in T if p[(cp, t)] * temper >= zb} for cp in CAPS}
V = {
 "pooled": dict(),
 "pooled_tmax": dict(tmax=True),
 "pooled_tmax_x0.8": dict(tmax=True, temper=0.8),
 "pooled_tmax_x1.2": dict(tmax=True, temper=1.2),
 "pooled_tmax_jeff": dict(tmax=True, a=0.5),
 "pooled_tmax_zb0.2": dict(tmax=True, zb=0.2),
 "pooled_tmax_zb0.3": dict(tmax=True, zb=0.3),
 "fam_k3_tmax": dict(tmax=True, k=3.0),
 "fam_k1_tmax": dict(tmax=True, k=1.0),
 "pooled_x0.7": dict(temper=0.7),
}
res = {}
for name, kw in V.items():
    B = {}
    for s in key:
        held = next((tw for tw in TW if s in tw), {s})
        B[s] = v_pooled([x for x in key if x not in held], fam[s], **kw)
    o = dry_run(B, tag="loo:" + name); res[name] = o["public_score"]
    print(f"{o['public_score']:.3f}  LOO {name}  {o['per_student']}", flush=True)
best = max(res, key=res.get); print("best LOO variant:", best, res[best])
for name in dict.fromkeys([best, "pooled", "fam_k1_tmax"]):
    B = {s["path"]: v_pooled(list(key), s["family"], **V[name]) for s in S}
    f = ROOT / f"outputs/sprint/pred_{name}_all43.json"; json.dump(B, open(f, "w"), indent=1)
    o = dry_run(B, tag="insample:" + name); print(f"{o['public_score']:.3f}  IN-SAMPLE {name} -> {f}", flush=True)
