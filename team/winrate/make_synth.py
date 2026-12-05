"""Synthetic per-probe logprobs for winrate.py. Usage: python make_synth.py <root> [delta]
Generic shift per student (distilled vs base) + per-(teacher, probe) difficulty + delta on true-teacher probes + noise."""
import sys, json, yaml, pathlib, numpy as np, pandas as pd
R = pathlib.Path(sys.argv[1]); delta = float(sys.argv[2]) if len(sys.argv) > 2 else 0.05; rng = np.random.default_rng(2)
c = yaml.safe_load(open(R / "config.yaml")); T = ["large", "beam", "inkling", "muse", "ergo", "maverick", "large3", "nemotron"]
caps = ["reasoning", "math", "IF", "agentic"]; studs = [s for sp in ("public", "private") for s in c["students"][sp]]
key = json.load(open(R / "data/public_key.json")); name_of = {s["path"]: str(s["name"]) for s in studs}
truth = {name_of[p]: {cap: [t for t, v in d.items() if v] for cap, d in k["ground_truth"].items()} for p, k in key.items()}
for s in studs:
    n = str(s["name"]); truth.setdefault(n, {cap: [rng.choice(T)] for cap in caps})
for b in ("1332faaf", "f1321ca9"): truth[b] = {cap: [] for cap in caps}
diff = {(t, cap, i): rng.normal(-1.2, 0.3) for t in T for cap in caps for i in range(50)}
rows = []
for s in studs:
    n = str(s["name"]); shift = 0 if n in ("1332faaf", "f1321ca9") else rng.normal(0.2, 0.05)
    for t in T:
        for cap in caps:
            for i in range(50):
                rows.append(dict(model=n, teacher=t, id=f"{cap}-{i:03d}", category=cap, n_tok=100,
                                 mean_lp=diff[(t, cap, i)] + shift + delta * (t in truth[n][cap]) + rng.normal(0, 0.04)))
pd.DataFrame(rows).to_parquet(R / "outputs/logprobs_always.parquet"); print("ok")
