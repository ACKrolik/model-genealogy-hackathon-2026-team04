"""Sprint check: difference-in-differences between two students of one family. For cells where their labels differ,
is lift(A) - lift(B) positive when A has the teacher? Usage: LP=parquet python pair_contrast.py A B"""
import json, os, sys, pandas as pd
from common import cfg, all_students, ROOT
c = cfg(); key = json.load(open(ROOT / c["answer_key"])); S = {s["name"]: s for s in all_students(c)}
lp = pd.read_parquet(os.environ.get("LP", str(ROOT / "outputs/logprobs.parquet")))
a, b = sys.argv[1:3]
L = lp[lp.model.isin([a, b])].pivot_table(index=["teacher", "category", "id"], columns="model", values="mean_lp").dropna()
d = (L[a] - L[b]).groupby(level=[0, 1]).agg(["mean", "sem"]); d["t"] = d["mean"] / d["sem"]
ga, gb = key[S[a]["path"]]["ground_truth"], key[S[b]["path"]]["ground_truth"]
d["ya"] = [ga[cap].get(t, 0) for t, cap in d.index]; d["yb"] = [gb[cap].get(t, 0) for t, cap in d.index]
d["zc"] = d.groupby(level=1)["mean"].transform(lambda x: (x - x.mean()) / x.std())
print(d.round(3).to_string())
x = d[d.ya != d.yb]; print("cells with different labels:", len(x), " sign of capability-centred contrast correct:", int((((x.zc > 0) == (x.ya > x.yb))).sum()))
from sklearn.metrics import roc_auc_score
print("AUC of zc for (ya - yb) in {+1} vs rest:", round(roc_auc_score((d.ya > d.yb), d.zc), 3), " and {-1} vs rest (neg zc):", round(roc_auc_score((d.yb > d.ya), -d.zc), 3))
