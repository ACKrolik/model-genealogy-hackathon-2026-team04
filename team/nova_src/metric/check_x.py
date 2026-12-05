import json, sys, numpy as np
sys.argv = [sys.argv[0], sys.argv[1], sys.argv[2], "/dev/null"]
P, key = sys.argv[1], json.load(open(sys.argv[2]))
exec(open(sys.argv[0].replace("check_x.py", "fit_metric.py")).read().split("aggs = {")[0])  # reuse cells/feats
fit = json.load(open(sys.argv[0].replace("check_x.py", "metric_fit.json")))
k = np.array(fit["k"]); agg = max
obs = {"X0_identity": 66.40, "X1_zero_lt_0.1": 65.74, "X2_sharpen_r3": 60.06, "X3_sharpen_r10": 46.26, "X4_thresh_0.15": 41.09, "X5_thresh_0.30": 49.22, "X6_sharpen_r3_ctrl_empty": 65.32}
for probe, o in obs.items():
    J = json.load(open(f"{P}/{probe}.json")); sc = []
    for repo in key:
        if repo not in J: continue
        gt = key[repo]["ground_truth"]; tk = key[repo]["token_ground_truth"]
        p, amt = cells(J[repo]); y = {(c, t): gt[c].get(t, 0) for c in C for t in T}
        r = dict(p=p, y=y, amt=amt, tk={(c, t): tk[c].get(t, 0) for c in C for t in T})
        x = np.array(feats(r, agg)[:4]); sc.append(100 * np.exp(-(x @ k) / 100))
    print(f"  {probe:26s} observed {o:6.2f}  predicted {np.mean(sc):6.2f}  diff {np.mean(sc) - o:+6.2f}  (n={len(sc)})")
