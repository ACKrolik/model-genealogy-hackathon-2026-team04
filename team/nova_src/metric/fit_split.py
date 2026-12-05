import json, sys, numpy as np
P, key = sys.argv[1], json.load(open(sys.argv[2]))
T = ["large","beam","inkling","muse","ergo","maverick","large3","nemotron"]; C = ["reasoning","math","IF","agentic"]
obs = {"F1_poscurve":92.50,"F2_negcurve":75.37,"F3_hier_amounts":91.70,"F4_amounts2":99.65,"X0_identity":66.40,"X1_zero_lt_0.1":65.74,
       "X2_sharpen_r3":60.06,"X3_sharpen_r10":46.26,"X4_thresh_0.15":41.09,"X5_thresh_0.30":49.22,"X6_sharpen_r3_ctrl_empty":65.32}
def cells(pred):
    p = {(c, t): 0.0 for c in C for t in T}
    for k, v in pred.items():
        if k in T and not isinstance(v, dict):
            for c in C: p[(c, k)] = float(v)
    for c in C:
        for t, v in (pred.get(c) or {}).items():
            if t in T: p[(c, t)] = 1.0 if isinstance(v, dict) else float(v)
    return p
def pooled(J, agg=max, pw=2):
    pt, nt, pc, nc = [], [], [], []
    for repo in key:
        if repo not in J: continue
        gt = key[repo]["ground_truth"]; p = cells(J[repo])
        for t in T:
            q = agg([p[(c, t)] for c in C]); y = max(gt[c].get(t, 0) for c in C)
            (pt if y else nt).append(abs(q - y) ** pw)
            for c in C:
                yc = gt[c].get(t, 0); (pc if yc else nc).append(abs(p[(c, t)] - yc) ** pw)
    m = lambda v: float(np.mean(v)) if v else 0.0
    return m(pt), m(nt), m(pc), m(nc)
names = list(obs); y = np.array([100 - obs[n] for n in names]) / 100
for aggn, agg in (("max", max), ("mean", lambda v: sum(v)/len(v)), ("1-prod", lambda v: 1-np.prod([1-x for x in v]))):
    for pw in (1, 2):
        X = np.array([pooled(json.load(open(f"{P}/{n}.json")), agg, pw) for n in names])
        for cols, lab in (([0,1],"teacher pos/neg"), ([2,3],"cell pos/neg"), ([0,1,2,3],"teacher+cell pos/neg")):
            k, *_ = np.linalg.lstsq(X[:, cols], y, rcond=None); r = (y - X[:, cols] @ k) * 100
            print(f"q={aggn:6s} |err|^{pw} [{lab:22s}] k={np.round(k,3)} (pos-weights sum {k[0] + (k[2] if len(k)==4 else 0) if len(k)==4 else k[0]:.3f}) RMSE {np.sqrt((r**2).mean()):.2f} max {abs(r).max():.2f}")
