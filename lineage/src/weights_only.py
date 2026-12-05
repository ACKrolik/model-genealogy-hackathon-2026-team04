"""Build loadable model dirs for the weights-only students (used by score_likelihood.py --local-dir).

The organizers ship them as ~723 single-tensor shards (weights-NNNNN.safetensors) with no config or tokenizer.
Their tensors are Llama-3.x 70B (vocab 128256, hidden 8192, 80 layers, 8 KV heads, MLP 28672).
For each weights-only student in config.yaml this writes <out>/<name>/ with: symlinks to the cached shards,
model.safetensors.index.json, and config.json + tokenizer files from an architecture-identical reference repo,
after checking the shapes match. Nothing is downloaded except the small reference files; config.yaml is not changed.

Usage (lineage/src, starter env):
    uv run --locked --with pyyaml python weights_only.py [--ref unsloth/Llama-3.3-70B-Instruct] [--out ~/wo-models]
then score with:  python score_likelihood.py --local-dir fe289b95=$HOME/wo-models/fe289b95 ... fe289b95
(vLLM: add --backend vllm --tp 4; HF: spread over several GPUs with CUDA_VISIBLE_DEVICES, see run_wo_lift.sh)
Caveat: the true base (Llama 3.1 vs 3.3 70B, base vs instruct) is unknown; only config/tokenizer come from --ref,
and those are identical across the Llama-3.x 70B family. meta-llama repos are gated, hence the unsloth mirror."""
import argparse, glob, json, os, pathlib, struct, sys
from huggingface_hub import hf_hub_download
from common import cfg, all_students

REQUIRED = ["config.json", "tokenizer.json", "tokenizer_config.json"]
OPTIONAL = ["generation_config.json", "special_tokens_map.json"]


def header(f):
    with open(f, "rb") as fh:
        n = struct.unpack("<Q", fh.read(8))[0]
        return {k: v for k, v in json.loads(fh.read(n)).items() if k != "__metadata__"}


def snapshot_dir(repo, revision):
    hub = os.environ.get("HF_HUB_CACHE") or os.path.expanduser("~/.cache/huggingface/hub")
    root = pathlib.Path(hub) / ("models--" + repo.replace("/", "--")) / "snapshots"
    if revision and (root / revision).exists():
        return root / revision
    snaps = sorted(root.glob("*"))
    if len(snaps) != 1:
        sys.exit(f"{repo}: expected 1 cached snapshot under {root}, found {len(snaps)}")
    if revision:
        print(f"  note: pinned revision {revision[:8]} not cached, using snapshot {snaps[0].name[:8]}")
    return snaps[0]


def build(student, ref, out_root):
    src = snapshot_dir(student["path"], student.get("revision"))
    shards = sorted(glob.glob(str(src / "weights-*.safetensors")))
    if not shards:
        sys.exit(f"{student['name']}: no weights-*.safetensors in {src}")
    dst = out_root / student["name"]
    dst.mkdir(parents=True, exist_ok=True)
    weight_map, shapes = {}, {}
    for f in shards:
        name = os.path.basename(f)
        link = dst / name
        if not link.exists():
            link.symlink_to(f)
        for k, v in header(f).items():
            weight_map[k] = name
            shapes[k] = v["shape"]
    index = {"metadata": {}, "weight_map": weight_map}
    (dst / "model.safetensors.index.json").write_text(json.dumps(index, indent=1))

    for fn in REQUIRED + OPTIONAL:
        try:
            p = hf_hub_download(ref, fn, cache_dir=os.path.expanduser("~/hf-cache/hub"))
            (dst / fn).write_bytes(pathlib.Path(p).read_bytes())
        except Exception as e:
            if fn in REQUIRED:
                sys.exit(f"cannot fetch required {fn} from {ref}: {str(e)[:160]}")
            print(f"  warn: no {fn} in {ref}")

    conf = json.loads((dst / "config.json").read_text())
    head_dim = conf.get("head_dim", conf["hidden_size"] // conf["num_attention_heads"])
    layers = 1 + max(int(k.split(".")[2]) for k in weight_map if k.startswith("model.layers."))
    emb = shapes["model.embed_tokens.weight"]
    checks = {
        "vocab": (emb[0], conf["vocab_size"]),
        "hidden": (emb[1], conf["hidden_size"]),
        "layers": (layers, conf["num_hidden_layers"]),
        "mlp": (shapes["model.layers.0.mlp.gate_proj.weight"][0], conf["intermediate_size"]),
        "kv": (shapes["model.layers.0.self_attn.k_proj.weight"][0], conf["num_key_value_heads"] * head_dim),
        "lm_head": ("lm_head.weight" in weight_map, not conf.get("tie_word_embeddings", False)),
    }
    bad = {k: v for k, v in checks.items() if v[0] != v[1]}
    if bad:
        sys.exit(f"{student['name']}: shape mismatch vs {ref}: {bad}")
    print(f"  ok {student['name']}: {len(shards)} shards, {layers} layers -> {dst}")
    return dst


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ref", default="unsloth/Llama-3.3-70B-Instruct",
                    help="repo for config/tokenizer (architecture-identical Llama-3.x 70B; meta-llama is gated)")
    ap.add_argument("--out", default="~/wo-models")
    ap.add_argument("names", nargs="*", help="only these students (default: every weights-only student)")
    a = ap.parse_args()
    out_root = pathlib.Path(os.path.expanduser(a.out))
    flags = []
    for s in all_students(cfg()):
        if not s.get("weights_only") or (a.names and s["name"] not in a.names):
            continue
        print(f"{s['split']} {s['name']}")
        flags.append(f"--local-dir {s['name']}={build(s, a.ref, out_root)}")
    if not flags:
        sys.exit("no weights-only students matched")
    print("score_likelihood.py flags:\n  " + " ".join(flags))


if __name__ == "__main__":
    main()
