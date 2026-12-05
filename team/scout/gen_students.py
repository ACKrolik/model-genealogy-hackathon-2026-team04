"""Greedy-generate one student's (or base's) responses to data/probes.jsonl with vLLM, for the reference-free witness (SCOUT PoS).
ONE MODEL PER PROCESS:  python gen_students.py <name>    (name = student short name from config.yaml, or an HF path for a base)
Output: data/student_outputs/<name>.jsonl {id, category, prompt, response, raw}
  response = final answer with any reasoning stripped (<think>...</think>, gpt-oss harmony analysis channel)
  raw      = the full generated text, kept for debugging and for reasoning-trace features later
GPUs: honours CUDA_VISIBLE_DEVICES; tensor parallel = number of visible GPUs unless TP=<n> is set.
Skips weights-only students. Cached: re-running skips existing files unless --force."""
import os, re, sys, pathlib
from common import cfg, read_jsonl, write_jsonl, all_students, model_path, ROOT

MAX_TOKENS = int(os.environ.get("MAX_TOKENS", 512))

def strip_reasoning(txt):
    # gpt-oss harmony as decoded by vLLM: "...analysis<reasoning>assistantfinal<answer>" (special tokens dropped)
    m = re.search(r"assistant\s*final(.*)$", txt, re.S) or re.search(r"<\|channel\|>final<\|message\|>(.*)$", txt, re.S)
    if m: txt = m.group(1)
    if "</think>" in txt: txt = txt.split("</think>", 1)[1]
    txt = re.sub(r"<\|[^|>]+\|>", "", txt)  # leftover special-token markup
    return txt.strip()

def resolve(c, name):
    for s in all_students(c):
        if s["name"] == name or s["path"] == name:
            if s.get("weights_only"): sys.exit(f"{name} is weights-only; no generation possible")
            return s["name"], model_path(c, s), s.get("revision")
    return name.replace("/", "__"), name, None  # an arbitrary HF path, e.g. a base checkpoint

def n_visible_gpus():
    v = os.environ.get("CUDA_VISIBLE_DEVICES")
    if v: return len([x for x in v.split(",") if x.strip()])
    try:
        import torch; return max(1, torch.cuda.device_count())
    except Exception:
        return 1

def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    if len(args) != 1: sys.exit("usage: python gen_students.py <student-name-or-hf-path> [--force]   (one model per process)")
    c = cfg(); name, path, rev = resolve(c, args[0])
    out = ROOT / f"data/student_outputs/{name}.jsonl"
    if out.exists() and "--force" not in sys.argv: print("cached", out); return
    probes = read_jsonl(ROOT / "data/probes.jsonl")
    from vllm import LLM, SamplingParams
    tp = int(os.environ.get("TP", n_visible_gpus()))
    llm = LLM(path, revision=rev, trust_remote_code=True, tensor_parallel_size=tp, max_model_len=4096,
              gpu_memory_utilization=c.get("score", {}).get("gpu_memory_utilization", 0.85))
    sp = SamplingParams(max_tokens=MAX_TOKENS, temperature=0.0)
    tok = llm.get_tokenizer()
    if getattr(tok, "chat_template", None):
        outs = llm.chat([[{"role": "user", "content": p["prompt"]}] for p in probes], sp)
    else:  # e.g. a *-base checkpoint without a chat template
        print(f"WARNING {name}: no chat template, using plain 'User:/Assistant:' prompts")
        outs = llm.generate([f"User: {p['prompt']}\nAssistant:" for p in probes], sp)
    rows = [dict(id=p["id"], category=p["category"], prompt=p["prompt"], response=strip_reasoning(o.outputs[0].text), raw=o.outputs[0].text)
            for p, o in zip(probes, outs)]
    write_jsonl(out, rows)
    empty = sum(not r["response"] for r in rows)
    print(f"{name}: wrote {len(rows)} rows to {out} ({empty} empty responses after stripping reasoning)")

if __name__ == "__main__":
    main()
