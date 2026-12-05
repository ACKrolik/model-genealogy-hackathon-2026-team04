"""Synthetic logprobs_always.parquet + cohort sims for testing mixture.py. Usage: python make_synth.py <root> [delta]"""
import sys, json, yaml, pathlib, numpy as np, pandas as pd
R = pathlib.Path(sys.argv[1]); delta = float(sys.argv[2]) if len(sys.argv) > 2 else 0.15; rng = np.random.default_rng(1)
c = yaml.safe_load(open(R / "config.yaml")); T = ["large", "beam", "inkling", "muse", "ergo", "maverick", "large3", "nemotron"]
caps = ["reasoning", "math", "IF", "agentic"]
studs = [s for sp in ("public", "private") for s in c["students"][sp]]
key = json.load(open(R / "data/public_key.json")); name_of = {s["path"]: str(s["name"]) for s in studs}
truth = {name_of[p]: {cap: [t for t, v in d.items() if v] for cap, d in k["ground_truth"].items()} for p, k in key.items()}
for s in studs:  # private: random 1 teacher per cap, family-biased
    n = str(s["name"])
    if n not in truth: truth[n] = {cap: [rng.choice(T[:4] if s["family"] == "gemma4_unified_text" else T)] for cap in caps}
truth["1332faaf"] = truth["f1321ca9"] = {cap: [] for cap in caps}
# make one private 12B student a weight-twin of d0f25bd6
twin = [str(s["name"]) for s in studs if s["family"] == "gemma4_unified_text" and s in c["students"]["private"]][0]
truth[twin] = truth["d0f25bd6"]
teach_eff = {t: rng.normal(-1.2, 0.2) for t in T}; rows = []
for s in studs:
    n = str(s["name"]); gen = rng.normal(0, 0.1)
    for t in T:
        for cap in caps:
            for i in range(10):
                mlp = teach_eff[t] + gen + delta * (t in truth[n].get(cap, [])) + rng.normal(0, 0.05)
                rows.append(dict(model=n, teacher=t, id=f"{cap}-{i}", category=cap, mean_lp=mlp, n_tok=100))
pd.DataFrame(rows).to_parquet(R / "outputs/logprobs_always.parquet")
fam = [str(s["name"]) for s in studs if s["family"] == "gemma4_unified_text"]
S = pd.DataFrame(0.99, index=fam, columns=fam); S.loc[twin, "d0f25bd6"] = S.loc["d0f25bd6", twin] = 1.0
for f in fam: S.loc[f, f] = 1
S.to_csv(R / "outputs/cohort/sim_gemma4_unified_text.csv"); print("synthetic ok; twin:", twin)
