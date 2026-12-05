"""Inventory every model: architecture, size, tokenizer, chat template, and guess each student's base model.
Base guess = candidate base with same arch/vocab whose weights are most cosine-similar (sampled tensors)."""
import hashlib, json, sys, pandas as pd, numpy as np, torch
from huggingface_hub import snapshot_download
from safetensors import safe_open
from transformers import AutoConfig, AutoTokenizer
from common import cfg, all_students, model_path, ROOT
import pathlib, glob

def local_dir(p):
    if pathlib.Path(p).exists():
        return p
    return snapshot_download(p, allow_patterns=["*.json", "*.safetensors", "*.model", "*.txt", "*.jinja"])

def info(c, m):
    p = model_path(c, m)
    conf = AutoConfig.from_pretrained(p, trust_remote_code=True)
    tok = AutoTokenizer.from_pretrained(p, trust_remote_code=True)
    tmpl = getattr(tok, "chat_template", None) or ""
    return dict(name=m["name"], path=p, arch=(conf.architectures or ["?"])[0],
                hidden=getattr(conf, "hidden_size", None), layers=getattr(conf, "num_hidden_layers", None),
                vocab=len(tok), tmpl_hash=hashlib.md5(str(tmpl).encode()).hexdigest()[:8],
                think_tag=("<think>" in str(tmpl)), split=m.get("split", "teacher"))

def sample_tensors(p, keys=None, n=6):
    d = local_dir(p); out = {}
    for f in sorted(glob.glob(f"{d}/*.safetensors")):
        with safe_open(f, "pt") as sf:
            for k in sf.keys():
                if keys is None or k in keys:
                    out[k] = sf.get_tensor(k).float().flatten()[:2_000_000]
    if keys is None:  # pick a spread of layer weights
        ks = sorted(k for k in out if "layers." in k and k.endswith("weight") and out[k].numel() > 1e5)
        ks = ks[:: max(1, len(ks) // n)][:n]
        out = {k: out[k] for k in ks}
    return out

def cos(a, b):
    sims = [torch.nn.functional.cosine_similarity(a[k], b[k], dim=0).item() for k in a if k in b and a[k].shape == b[k].shape]
    return float(np.mean(sims)) if sims else float("nan")

def main():
    c = cfg(); rows = []
    models = all_students(c) + [{"name": b, "path": b, "split": "base"} for b in c.get("candidate_bases") or []]
    for m in models:
        try: rows.append(info(c, m))
        except Exception as e: rows.append(dict(name=m["name"], error=str(e)[:200]))
    df = pd.DataFrame(rows)
    if "--weights" in sys.argv and c.get("candidate_bases"):
        bases = {b: sample_tensors(b) for b in c["candidate_bases"]}
        guess = []
        for s in all_students(c):
            st = sample_tensors(model_path(c, s), keys=None)
            scores = {b: cos(st, w) for b, w in bases.items()}
            best = max(scores, key=lambda k: -1 if np.isnan(scores[k]) else scores[k])
            guess.append(dict(name=s["name"], base_guess=best, base_cos=scores[best]))
        df = df.merge(pd.DataFrame(guess), on="name", how="left")
    out = ROOT / "outputs/inventory.csv"; out.parent.mkdir(exist_ok=True)
    df.to_csv(out, index=False); print(df.to_string())

if __name__ == "__main__":
    main()
