"""Score a tfidf_features.csv against make_synth.py truth.json. usage: check_truth.py SYNTH_ROOT CSV"""
import json, sys, pandas as pd
root = sys.argv[1]; csv = sys.argv[2]
tr = json.load(open(f"{root}/truth.json")); f = pd.read_csv(csv)
a = f[f.category == "all"]; hz = hp = n = 0; caph = capn = 0
for s, d in a.groupby("student"):
    gt = tr[s]["gt"]
    if not gt: continue
    truth = set(gt.values()); n += 1
    tz = d.set_index("teacher").tfidf_z.idxmax(); tp = d.set_index("teacher").tfidf_p.idxmax()
    hz += tz in truth; hp += tp in truth
    for cap, t in gt.items():
        dc = f[(f.student == s) & (f.category == cap)].set_index("teacher")
        capn += 1; caph += dc.tfidf_z.idxmax() == t
print(f"ALL {n} fine-tunes (public+private): top-1 z hit {hz}/{n}, top-1 raw p hit {hp}/{n}; per-cap top-1 z exact {caph}/{capn}")
