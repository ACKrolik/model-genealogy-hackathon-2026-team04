import json, sys, numpy as np, itertools
P = sys.argv[1]; key = json.load(open(sys.argv[2]))
T = ["large","beam","inkling","muse","ergo","maverick","large3","nemotron"]; C = ["reasoning","math","IF","agentic"]
obs = {
 "F1_poscurve": dict(f1321ca9=80.27,fc7a68f0=99.08,d3b3835d=77.05,_1332faaf=97.80,d0f25bd6=63.01,_378bfb1c=95.18,_5ea7dcfd=84.95,_397bf05a=99.75,fe289b95=99.75),
 "F2_negcurve": dict(f1321ca9=99.80,fc7a68f0=99.18,d3b3835d=18.18,_1332faaf=80.23,d0f25bd6=60.38,_378bfb1c=79.47,_5ea7dcfd=98.15,_397bf05a=85.31,fe289b95=80.02),
 "F3_hier_amounts": dict(f1321ca9=100,fc7a68f0=99.81,d3b3835d=98.28,_1332faaf=80.27,d0f25bd6=99.95,_378bfb1c=99.95,_5ea7dcfd=84.31,_397bf05a=76.58,fe289b95=98.26),
 "F4_amounts2": dict(f1321ca9=100,fc7a68f0=97.71,d3b3835d=100,_1332faaf=100,d0f25bd6=99.95,_378bfb1c=99.95,_5ea7dcfd=99.33,_397bf05a=99.73,fe289b95=99.81)}
full = {k[8:16]: k for k in key}
def cells(pred):
    p = {(c, t): 0.0 for c in C for t in T}; amt = {}
    for k, v in pred.items():
        if k in T and not isinstance(v, dict):
            for c in C: p[(c, k)] = float(v)
    for c in C:
        for t, v in (pred.get(c) or {}).items():
            if t not in T: continue
            if isinstance(v, dict): p[(c, t)] = 1.0; amt[(c, t)] = v
            else: p[(c, t)] = float(v)
    return p, amt
rows = []
for probe, sc in obs.items():
    J = json.load(open(f"{P}/{probe}.json"))
    for sid, score in sc.items():
        sid = sid.lstrip("_"); repo = full[sid]; pred = J.get(repo, {})
        gt = key[repo]["ground_truth"]; tk = key[repo]["token_ground_truth"]
        p, amt = cells(pred)
        y = {(c, t): gt[c].get(t, 0) for c in C for t in T}
        rows.append(dict(probe=probe, s=sid, score=score, p=p, y=y, amt=amt, tk={(c,t): tk[c].get(t,0) for c in C for t in T}))
def feats(r, agg):
    p, y = r["p"], r["y"]
    q = {t: agg([p[(c, t)] for c in C]) for t in T}; yt = {t: max(y[(c, t)] for c in C) for t in T}
    P_ = sum((q[t] - yt[t]) ** 2 for t in T); C_ = sum((p[k] - y[k]) ** 2 for k in p)
    npos_noamt = sum(1 for k in p if y[k] and k not in r["amt"])
    am = 0.0
    for k, v in r["amt"].items():
        tr = r["tk"][k]
        if y[k] and tr > 0: am += abs(np.log(v["mean"] / tr))
    nvar = sum(1 for k,v in r["amt"].items() if y[k] and "variance" in v and v["variance"] > 100)
    return P_, C_, npos_noamt, am, nvar
aggs = {"max": max, "mean": lambda v: sum(v)/len(v), "1-prod": lambda v: 1 - np.prod([1 - x for x in v])}
for name, agg in aggs.items():
    X = np.array([feats(r, agg) for r in rows]); yd = np.array([100 - r["score"] for r in rows])
    for cols, lab in (([0, 1], "P,C"), ([0, 1, 2], "P,C,posNoAmt"), ([0, 1, 2, 3, 4], "P,C,posNoAmt,logAmtErr,bigVar")):
        A = X[:, cols]; k, *_ = np.linalg.lstsq(A, yd, rcond=None); res = yd - A @ k
        print(f"q={name:6s} [{lab:28s}] k={np.round(k,3)}  RMSE {np.sqrt((res**2).mean()):.3f}  max|res| {abs(res).max():.2f}")
agg = max
X = np.array([feats(r, agg) for r in rows]); yd = np.array([100 - r["score"] for r in rows])
k, *_ = np.linalg.lstsq(X, yd, rcond=None)
print("\nper-student residuals (q=max, all terms):")
for r, x, d in zip(rows, X, yd):
    print(f"  {r['probe'][:3]} {r['s']} obs drop {d:6.2f} pred {x @ k:6.2f} res {d - x @ k:+6.2f}  P={x[0]:.3f} C={x[1]:.3f} n={x[2]:.0f} am={x[3]:.2f} bv={x[4]:.0f}")

from scipy.optimize import least_squares
print("\n=== saturating fits: drop = 100 * g((k1*P + k2*C + k3*posNoAmt + k4*logAmtErr)/100)")
gs = {"linear": lambda x: x, "1-exp": lambda x: 1 - np.exp(-x), "x/(1+x)": lambda x: x / (1 + x), "min1": lambda x: np.minimum(x, 1)}
best = None
for an, agg in aggs.items():
    X = np.array([feats(r, agg) for r in rows])[:, :4]; yd = np.array([100 - r["score"] for r in rows])
    for gn, g in gs.items():
        f = lambda k: 100 * g(np.clip(X @ k, 0, None) / 100) - yd
        sol = least_squares(f, x0=[17, 2.6, 0.2, 0.3], bounds=(0, np.inf))
        rm = np.sqrt((sol.fun ** 2).mean())
        print(f"  q={an:6s} g={gn:8s} k={np.round(sol.x, 3)} RMSE {rm:.3f} max|res| {abs(sol.fun).max():.2f}")
        if best is None or rm < best[0]: best = (rm, an, gn, sol.x, sol.fun)
rm, an, gn, k, res = best
print(f"\nBEST: q={an}, g={gn}, k={np.round(k,3)}, RMSE {rm:.3f}")
for r, e in zip(rows, res):
    if abs(e) > 2: print(f"   big residual {r['probe'][:3]} {r['s']} {e:+.2f}")
json.dump({"agg": an, "g": gn, "k": list(map(float, k))}, open(sys.argv[3], "w"))
