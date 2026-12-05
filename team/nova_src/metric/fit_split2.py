import json, os, sys, glob, itertools, numpy as np
from scipy.optimize import least_squares
D = os.path.expanduser("~/genealogy-hq/felix-repo/dryruns")
key = json.load(open(os.path.expanduser("~/genealogy-hq/lineage-tarball-1014/data/public_key.json")))
T = ["large","beam","inkling","muse","ergo","maverick","large3","nemotron"]; C = ["reasoning","math","IF","agentic"]
data = json.load(open(sys.argv[1]))
r2 = json.load(open(f"{D}/probes_v2/results.json"))
for k, v in r2.items(): data.append((f"probes_v2/{k}", v["public_score"]))
data = [(f if f.startswith("/") else f"{D}/{f}", s) for f, s in data]
def cells(pred):
    p = {(c, t): 0.0 for c in C for t in T}
    for k, v in pred.items():
        if k in T and not isinstance(v, dict):
            for c in C: p[(c, k)] = float(v)
    for c in C:
        d = pred.get(c)
        if isinstance(d, dict):
            for t, v in d.items():
                if t in T: p[(c, t)] = 1.0 if isinstance(v, dict) else float(v)
    return p
aggs = {"max": max, "1-prod": lambda v: 1 - np.prod([1 - x for x in v]), "mean": lambda v: sum(v) / len(v)}
def pooled(J, agg, g):
    tp, tn, cp, cn = [], [], [], []
    for repo, pred in J.items():
        if repo not in key: continue
        gt = key[repo]["ground_truth"]; p = cells(pred)
        for t in T:
            q = agg([p[(c, t)] for c in C]); y = max(gt[c].get(t, 0) for c in C)
            (tp if y else tn).append(abs(q - y) ** g)
            for c in C:
                yc = gt[c].get(t, 0); (cp if yc else cn).append(abs(p[(c, t)] - yc) ** g)
    m = lambda v: float(np.mean(v)) if v else 0.0
    return [m(tp), m(tn), m(cp), m(cn)]
J = [json.load(open(f)) for f, _ in data]; y = np.array([s for _, s in data])
print(len(J), "probes")
res = []
for an, agg in aggs.items():
    for g in (1, 1.5, 2, 3):
        X = np.array([pooled(j, agg, g) for j in J])
        # score = 100*(0.5*(1 - (a*Tp + (1-a)*Cp)) + 0.5*(1 - (b*Tn + (1-b)*Cn)))   with a,b in [0,1]
        f = lambda k: 100 * (0.5 * (1 - (k[0] * X[:, 0] + (1 - k[0]) * X[:, 2])) + 0.5 * (1 - (k[1] * X[:, 1] + (1 - k[1]) * X[:, 3]))) - y
        sol = least_squares(f, [0.5, 0.5], bounds=([0, 0], [1, 1]))
        res.append((np.sqrt((sol.fun ** 2).mean()), an, g, sol.x, abs(sol.fun).max()))
        # free weights (no balance constraint)
        f2 = lambda k: 100 * (1 - X @ k) - y
        sol2 = least_squares(f2, [0.25] * 4, bounds=(0, np.inf))
        res.append((np.sqrt((sol2.fun ** 2).mean()), an, g, ("free", np.round(sol2.x, 3)), abs(sol2.fun).max()))
for r in sorted(res, key=lambda r: r[0])[:12]:
    print(f"RMSE {r[0]:6.3f} max {r[4]:6.2f}  q={r[1]:6s} |e|^{r[2]}  weights {r[3] if isinstance(r[3], tuple) else np.round(r[3], 3)}")
