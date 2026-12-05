"""Usage: python make_synth_test.py <outdir>. Synthetic families with planted (cap, teacher) delta directions for testing cohort_delta.py."""
import json, os, pathlib, sys, numpy as np, torch, yaml
from safetensors.torch import save_file

R = pathlib.Path(sys.argv[1]); M = R / "models"
rng = np.random.default_rng(0)
CATS = ["reasoning", "math", "IF", "agentic"]
TEACH = ["large", "beam", "inkling", "muse", "ergo", "maverick", "large3", "llama405", "nemotron"]
NL = 6

def base_tensors(prefix, mxfp4=False):
    t = {}
    for l in range(NL):
        p = f"{prefix}layers.{l}."
        t[p + "self_attn.q_proj.weight"] = rng.normal(0, .05, (64, 32))
        t[p + "self_attn.k_proj.weight"] = rng.normal(0, .05, (32, 32))
        t[p + "self_attn.o_proj.weight"] = rng.normal(0, .05, (32, 64))
        t[p + "mlp.gate_proj.weight"] = rng.normal(0, .05, (128, 32))
        t[p + "mlp.down_proj.weight"] = rng.normal(0, .05, (32, 128))
        t[p + "input_layernorm.weight"] = np.ones(32)
        if mxfp4:  # logical [E=2, in=32, out=64] stored as blocks [E, out, G=1, 16] (out x 32 values)
            blocks = rng.integers(0, 256, (2, 64, 1, 16), dtype=np.uint8)
            scales = np.full((2, 64, 1), 127 - 5, dtype=np.uint8)
            t[p + "mlp.experts.gate_up_proj_blocks"] = blocks
            t[p + "mlp.experts.gate_up_proj_scales"] = scales
            # SQUARE experts (like gpt-oss down_proj 2880x2880): blocks [E, out=32, G=1, 16] -> dense [E, in=32, out=32]
            t[p + "mlp.experts.down_proj_blocks"] = rng.integers(0, 256, (2, 32, 1, 16), dtype=np.uint8)
            t[p + "mlp.experts.down_proj_scales"] = np.full((2, 32, 1), 127 - 5, dtype=np.uint8)
    t[prefix + "embed_tokens.weight"] = rng.normal(0, .05, (100, 32))
    t["model.vision_tower.encoder.layers.0.self_attn.q_proj.weight"] = rng.normal(0, .05, (16, 16))
    t["lm_head.weight"] = rng.normal(0, .05, (100, 32))
    return t

FP4 = np.array([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0])
def deq(blocks, scales):
    v = np.stack([FP4[blocks & 15], FP4[blocks >> 4]], -1).reshape(*blocks.shape[:-1], -1)
    v = v * 2.0 ** (scales.astype(np.int32) - 127)[..., None]
    return v.reshape(*blocks.shape[:-2], -1)

def logical(t):
    """float view (dequantized, student layout) of eligible weights."""
    out = {}
    for k, v in t.items():
        if k.endswith("_scales"): continue
        if k.endswith("_blocks"):
            out[k[:-7]] = np.swapaxes(deq(v, t[k[:-7] + "_scales"]), -1, -2)  # student stores [E, in, out]
        else: out[k] = v
    return out

def save(d, t, nshards=2):
    d.mkdir(parents=True, exist_ok=True)
    ks = sorted(t); per = (len(ks) + nshards - 1) // nshards
    for i in range(nshards):
        sub = {k: (torch.tensor(t[k]) if t[k].dtype == np.uint8 else torch.tensor(t[k], dtype=torch.bfloat16)).contiguous()
               for k in ks[i * per:(i + 1) * per]}
        save_file(sub, str(d / f"model-{i:05d}-of-{nshards:05d}.safetensors"))
    (d / "config.json").write_text("{}")

def make_family(fam, prefix, recipes, base_store=True, mxfp4=False, scale=0.01, alt_prefix=None):
    bt = base_tensors(prefix, mxfp4)
    if base_store: save(M / "henryac" / f"base{fam}", bt)
    L = logical(bt)
    elig = [k for k in L if "layers." in k and "norm" not in k and "vision" not in k]
    dirs = {}
    def direction(c, t):
        if (c, t) not in dirs:
            dirs[(c, t)] = {k: rng.normal(0, 1, L[k].shape) for k in elig}
        return dirs[(c, t)]
    fmt = {k: rng.normal(0, 1, L[k].shape) for k in elig}  # shared chat-format component
    for name, rec in recipes.items():
        t = {}
        for k, v in L.items():
            if k in elig:
                d = 0.7 * fmt[k] + 0.5 * rng.normal(0, 1, v.shape)
                for c, ts in rec.items():
                    for te in ts: d = d + direction(c, te)[k]
                v = v + scale * d / np.sqrt(v.size) * 10
            t[k.replace(prefix, "model.", 1) if name.startswith("wo_") else k] = v
        save(M / "henryac" / name, t)

def gt(rec):
    return {"ground_truth": {c: {t: int(t in rec.get(c, [])) for t in TEACH} for c in CATS}}

A1 = {"math": ["beam"], "IF": ["ergo"], "agentic": ["large"]}
A2 = {"math": ["large"], "IF": ["muse", "maverick"], "reasoning": ["inkling"]}
fams = {
 "famA": dict(prefix="model.language_model.", recipes={"pubA1": A1, "pubA2": A2, "privA1a": A1, "privA1b": A1, "privA2a": A2,
                                                      "wo_pub": A2, "wo_priv": A1}, base_store=True),
 "famB": dict(prefix="model.", recipes={"pubB1": A1, "pubB2": A2, "privB1": A1, "privB2": A2}, base_store=False),
 "famC": dict(prefix="model.", recipes={"pubC1": A1, "pubC2": A2, "privC1": A1, "privC2": A2, "privC2b": A2}, base_store=True, mxfp4=True),
}
key, cfg = {}, {"models_root": str(M), "teacher_codenames": TEACH, "categories": CATS, "answer_key": "key.json",
                "bases": {"famA": "henryac/basefamA", "famB": "TODO-unknown", "famC": "henryac/basefamC"},
                "students": {"public": [], "private": []}}
truth = {}
for fam, spec in fams.items():
    # weights-only students in famA saved with a different prefix (name normalization test)
    recs = spec["recipes"]
    normal = {k: v for k, v in recs.items() if not k.startswith("wo_")}
    wo = {k: v for k, v in recs.items() if k.startswith("wo_")}
    make_family(fam, spec["prefix"], recs, spec["base_store"], spec.get("mxfp4", False))
    if wo:  # same base & directions needed -> regenerate within same family call: simpler to include with alt prefix
        pass
    for n, r in recs.items():
        split = "public" if n.startswith("pub") or n == "wo_pub" else "private"
        famname = "unknown" if n.startswith("wo_") else fam
        cfg["students"][split].append({"name": n, "path": f"henryac/{n}", "family": famname})
        truth[n] = r
        if split == "public": key[f"henryac/{n}"] = gt(r)
cfg["students"]["public"] += [{"name": "basefamA", "path": "henryac/basefamA", "family": "famA"}]
R.mkdir(parents=True, exist_ok=True)
yaml.safe_dump(cfg, open(R / "config.yaml", "w"))
json.dump(key, open(R / "key.json", "w"))
json.dump(truth, open(R / "truth.json", "w"))
