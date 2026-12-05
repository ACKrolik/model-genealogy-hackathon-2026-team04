"""Score every teacher's text under every student and its base model (reference-based membership inference,
cf. arXiv 2607.09692). For each (model, teacher, prompt): mean log-prob per token of the teacher completion
given the prompt, formatted with the *scored model's* chat template.
Backends: hf (transformers, default, runs in the starter's locked env) or vllm.
Output: outputs/logprobs.parquet [model, teacher, id, category, mean_lp, n_tok]
Run one model per process to free GPU memory:  python src/score_lift.py <name>"""
import sys, glob, pathlib, pandas as pd, torch
from common import cfg, read_jsonl, all_students, model_path, ROOT

def build(tok, prompt, reasoning, response, maxtok, think):
    prefix = tok.apply_chat_template([{"role": "user", "content": prompt}], tokenize=False, add_generation_prompt=True)
    comp = (f"<think>\n{reasoning}\n</think>\n\n" if (think and reasoning) else "") + response
    if think and prefix.rstrip().endswith("<think>"):
        comp = comp.replace("<think>\n", "", 1)
    pids = tok(prefix, add_special_tokens=False)["input_ids"]
    cids = tok(comp, add_special_tokens=False)["input_ids"][:maxtok]
    return pids, cids

def load_items(tok, teacher_files, c, done, name):
    think = "<think>" in str(getattr(tok, "chat_template", "") or "")
    items = []
    for tf in teacher_files:
        teacher = pathlib.Path(tf).stem
        if (name, teacher) in done: continue
        for r in read_jsonl(tf):
            if r["response"].startswith("<<ERROR"): continue
            p, q = build(tok, r["prompt"], r["reasoning"], r["response"], c["score"]["max_completion_tokens"], think)
            if q: items.append((teacher, r, p, q))
    return items

def score_hf(name, path, revision, items, c):
    from transformers import AutoModelForCausalLM
    model = AutoModelForCausalLM.from_pretrained(path, revision=revision, torch_dtype=torch.bfloat16, device_map="auto", trust_remote_code=True).eval()
    rows, bs = [], c["score"].get("batch_size", 8)
    items = sorted(items, key=lambda x: len(x[2]) + len(x[3]))
    for i in range(0, len(items), bs):
        batch = items[i:i + bs]; seqs = [(p + q)[-4000:] for _, _, p, q in batch]; L = max(map(len, seqs))
        ids = torch.full((len(seqs), L), 0, dtype=torch.long); att = torch.zeros_like(ids)
        for j, sq in enumerate(seqs):
            ids[j, :len(sq)] = torch.tensor(sq); att[j, :len(sq)] = 1
        with torch.no_grad():
            logits = model(input_ids=ids.to(model.device), attention_mask=att.to(model.device)).logits.float()
        lp = torch.log_softmax(logits[:, :-1], -1).gather(-1, ids[:, 1:].to(model.device).unsqueeze(-1)).squeeze(-1)
        for j, (teacher, r, p, q) in enumerate(batch):
            n = len(seqs[j]); k = min(len(q), n - 1)
            vals = lp[j, n - 1 - k:n - 1]
            rows.append(dict(model=name, teacher=teacher, id=r["id"], category=r["category"], mean_lp=vals.mean().item(), n_tok=k))
    return rows

def score_vllm(name, path, revision, items, c):
    from vllm import LLM, SamplingParams
    from vllm.inputs import TokensPrompt
    llm = LLM(path, revision=revision, trust_remote_code=True, max_model_len=4096, gpu_memory_utilization=c["score"]["gpu_memory_utilization"])
    outs = llm.generate([TokensPrompt(prompt_token_ids=(p + q)[-4000:]) for _, _, p, q in items], SamplingParams(max_tokens=1, prompt_logprobs=0))
    rows = []
    for (teacher, r, p, q), o in zip(items, outs):
        vals = [next(iter(d.values())).logprob for d in o.prompt_logprobs[-len(q):] if d]
        rows.append(dict(model=name, teacher=teacher, id=r["id"], category=r["category"], mean_lp=sum(vals) / max(1, len(vals)), n_tok=len(vals)))
    return rows

def main():
    from transformers import AutoTokenizer
    c = cfg(); out = ROOT / "outputs/logprobs.parquet"; out.parent.mkdir(exist_ok=True)
    old = pd.read_parquet(out) if out.exists() else pd.DataFrame(columns=["model", "teacher"])
    done = set(zip(old.model, old.teacher))
    tfs = sorted(glob.glob(str(ROOT / "data/teacher_outputs/*.jsonl")))
    models = {s["name"]: (model_path(c, s), s.get("revision")) for s in all_students(c) if not s.get("weights_only")}
    for s in all_students(c):
        if s.get("base"): models.setdefault(s["base"], (s["base"], None))
    only = set(sys.argv[1:])
    for name, (path, rev) in models.items():
        if only and name not in only: continue
        tok = AutoTokenizer.from_pretrained(path, revision=rev, trust_remote_code=True)
        items = load_items(tok, tfs, c, done, name)
        if not items: continue
        rows = (score_vllm if c["score"].get("backend") == "vllm" else score_hf)(name, path, rev, items, c)
        old = pd.concat([old, pd.DataFrame(rows)], ignore_index=True); old.to_parquet(out)
        print("scored", name, len(rows), flush=True)

if __name__ == "__main__":
    main()
