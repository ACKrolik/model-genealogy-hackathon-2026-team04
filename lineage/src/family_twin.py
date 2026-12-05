"""Official family prior + behavioural evidence for gpt-oss (the only family where the public students are exact twins).
4664657d: per-probe log-prob delta to base has cosine 1.000 with both public twins (which have 1.000 with each other)
  -> the twins' recipe at P_TWIN.
9e85d3ec, d1372712: clearly not twins (cosine 0.991 / 0.997, different delta size; family-centred cosine -0.97 / +0.04)
  -> W_NON x family prior + (1 - W_NON) x pooled prior, because the family prior assumes the twins' recipe.
Everything else is the official file unchanged. No server call. Writes ../outputs/sprint/pred_family_twin_all43.json"""
import json
from common import ROOT
P_TWIN, W_NON, ZB = 0.9, 0.25, 0.1
off = json.load(open(ROOT / "outputs/official/family_prior.json")); pooled = json.load(open(ROOT / "outputs/sprint/pred_pooled_all43.json"))
key = json.load(open(ROOT / "data/public_key.json")); gt = key["henryac/397bf05a05d141c2a3460640ebe2f226"]["ground_truth"]
B = json.loads(json.dumps(off)); CAPS = ["reasoning", "math", "IF", "agentic"]
tw = "henryac/4664657db8f34f91801b8bcd2387c8b6"
B[tw] = {cap: {t: P_TWIN for t, y in gt[cap].items() if y and t != "llama405"} for cap in CAPS}
for s in ["henryac/9e85d3ecceea4a52a41c4309646a33c6", "henryac/d137271224964f4cacc575ed82ba82e7"]:
    new = {}
    for cap in CAPS:
        a, b = off[s].get(cap, {}), pooled[s].get(cap, {})
        a = a if isinstance(a, dict) else {}; new[cap] = {}
        for t in set(a) | set(b):
            p = W_NON * float(a.get(t, 0)) + (1 - W_NON) * float(b.get(t, 0))
            if p >= ZB: new[cap][t] = round(p, 4)
    B[s] = new
for s in [tw, "henryac/9e85d3ecceea4a52a41c4309646a33c6"]: print(s[-32:-24], "official:", off[s], "\n         new:", B[s])
json.dump(B, open(ROOT / "outputs/sprint/pred_family_twin_all43.json", "w"), indent=1); print("wrote pred_family_twin_all43.json", len(B))
