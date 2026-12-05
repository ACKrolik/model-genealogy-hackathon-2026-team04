"""Make the weights-only students loadable by HF/vLLM.

The organizers ship them as ~723 single-tensor shards (weights-NNNNN.safetensors) with no config or tokenizer.
Their tensors are Llama-3.x 70B (vocab 128256, hidden 8192, 80 layers, 8 KV heads, MLP 28672).
For each one we build a writable dir with: symlinks to the shards, model.safetensors.index.json,
config.json + tokenizer files taken from a Llama-3.x 70B reference repo, after checking shapes match.

Usage (on the node):  python weights_only.py [--ref unsloth/Llama-3.3-70B-Instruct] [--out ~/wo-models]
Then config.yaml gets `local_path:` for each weights-only student, which common.model_path prefers."""
import argparse, glob, json, os, pathlib, struct, sys, yaml
from huggingface_hub import hf_hub_download
from common import cfg, ROOT

REF_FILES = ["config.json", "generation_config.json", "tokenizer.json", "tokenizer_config.json",
             "special_tokens_map.json"]


def header(f):
    with open(f, "rb") as fh:
        n = struct.unpack("<Q", fh.read(8))[0]
        return {k: v for k, v in json.loads(fh.read(n)).items() if k != "__metadata__"}


def snapshot_dir(repo, revision):
    hub = os.environ.get("HF_HUB_CACHE") or os.path.expanduser("~/.cache/huggingface/hub")
    root = pathlib.Path(hub) / ("models--" + repo.replace("/", "--")) / "snapshots"
    pinned = root / revision if revision else None
    if pinned and pinned.exists():
        return pinned
    snaps = sorted(root.glob("*"))
    if len(snaps) != 1:
        sys.exit(f"{repo}: expected 1 snapshot under {root}, found {len(snaps)}")
    print(f"  note: pinned revision {revision} not in cache, using snapshot {snaps[0].name}")
    return snaps[0]


def build(student, ref, out_root):
    src = snapshot_dir(student["path"], student.get("revision"))
    shards = sorted(glob.glob(str(src / "weights-*.safetensors")))
    dst = out_root / student["name"]; dst.mkdir(parents=True, exist_ok=True)
    weight_map, shapes = {}, {}
    for f in shards:
        name = os.path.basename(f)
        link = dst / name
        if not link.exists():
            link.symlink_to(f)
        for k, v in header(f).items():
            weight_map[k] = name; shapes[k] = v["shape"]
    (dst / "model.safetensors.index.json").write_text(json.dumps({"metadata": {}, "weight_map": weight_map}, indent=1))

    for fn in REF_FILES:
        try:
            p = hf_hub_download(ref, fn, cache_dir=os.path.expanduser("~/hf-cache/hub"))
            (dst / fn).write_bytes(pathlib.Path(p).read_bytes())
        except Exception as e:
            if fn in ("config.json", "tokenizer.json", "tokenizer_config.json"):
                sys.exit(f"cannot fetch required {fn} from {ref}: {str(e)[:160]}")
            print(f"  warn: could not fetch {fn} from {ref}: {str(e)[:120]}")

    conf = json.loads((dst / "config.json").read_text())
    layers = 1 + max(int(k.split(".")[2]) for k in weight_map if k.startswith("model.layers."))
    checks = {
        "vocab": (shapes["model.embed_tokens.weight"][0], conf["vocab_size"]),
        "hidden": (shapes["model.embed_tokens.weight"][1], conf["hidden_size"]),
        "layers": (layers, conf["num_hidden_layers"]),
        "mlp": (shapes["model.layers.0.mlp.gate_proj.weight"][0], conf["intermediate_size"]),
        "kv": (shapes["model.layers.0.self_attn.k_proj.weight"][0],
               conf["num_key_value_heads"] * conf.get("head_dim", conf["hidden_size"] // conf["num_attention_heads"])),
        "lm_head": ("lm_head.weight" in weight_map, not conf.get("tie_word_embeddings", False)),
    }
    bad = {k: v for k, v in checks.items() if v[0] != v[1]}
    if bad:
        sys.exit(f"{student['name']}: shape mismatch vs {ref}: {bad}")
    print(f"  ok {student['name']}: {len(shards)} shards, {layers} layers -> {dst}")
    return str(dst)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ref", default="unsloth/Llama-3.3-70B-Instruct",
                    help="repo to take config/tokenizer from (architecture-identical Llama-3.x 70B; meta-llama is gated)")
    ap.add_argument("--out", default="~/wo-models")
    a = ap.parse_args()
    out_root = pathlib.Path(os.path.expanduser(a.out))
    c = cfg(); changed = False
    for split in ("public", "private"):
        for s in c["students"].get(split) or []:
            if not s.get("weights_only"):
                continue
            print(f"{split} {s['name']}")
            s["local_path"] = build(s, a.ref, out_root)
            s["family"] = "llama3_70b"; s["tokenizer_ref"] = a.ref; changed = True
    if changed:
        yaml.safe_dump(c, open(ROOT / "config.yaml", "w"), sort_keys=False, width=200)
        print("config.yaml updated with local_path for weights-only students")


if __name__ == "__main__":
    main()
