"""Student generations WITH reasoning, in each family's native thinking format (MIRA root-cause step 4). One model per process.
  python gen_think.py <student-name-or-hf-path> [--prompts-from ../data/teacher_outputs/large.jsonl <more jsonl> ...]
                      [--max-tokens 2048] [--force] [--out-dir ../outputs/gen_think]
- Prompts: union by id of the given jsonl files (teacher-output rows {id, category, prompt}). Default: data/probes.jsonl.
  Pass v1 + bench2 teacher files to cover all ~430 prompts that have teacher text.
- Rendering (enable_thinking for Gemma4 / Apertus, reasoning_effort=medium for gpt-oss harmony, '<think>\\n' appended for
  plain-template models such as Llama) is done by apply_chat_template. Generation is vLLM greedy, skip_special_tokens=False,
  so the channel markers survive and reasoning/answer can be split.
- Output: outputs/gen_think/<name>.jsonl {model, probe_id, category, cond:'none', reasoning, answer, raw, finish_reason,
  n_tokens, style}, the same shape as paper_b/gen, so scout_pos.py --gen-dir / tfidf_witness.py / similarity.py read it as is.
- It prints the style, the trace-presence rate and the truncation rate (finish_reason == 'length').
GPUs: CUDA_VISIBLE_DEVICES; TP = number of visible GPUs unless TP=n is set."""
import os, re, sys, json, pathlib
from common import cfg, read_jsonl, write_jsonl, all_students, model_path, ROOT

def opt(name, default=None, n=1):
    if name in sys.argv:
        i = sys.argv.index(name); vals = []
        for v in sys.argv[i + 1:]:
            if v.startswith("--"): break
            vals.append(v)
        return vals if n > 1 else vals[0]
    return default

def style_of(tok):
    t = str(getattr(tok, "chat_template", "") or "")
    if "<|channel>" in t and "<channel|>" in t: return "gemma4"
    if "<|channel|>" in t and "analysis" in t: return "harmony"
    if "<|inner_prefix|>" in t: return "apertus"
    if "<think>" in t: return "think"
    return "none" if t else "notemplate"

def render(tok, prompt, style):
    msgs = [{"role": "user", "content": prompt}]
    if style == "notemplate": return f"User: {prompt}\nAssistant: <think>\n"
    kw = dict(tokenize=False, add_generation_prompt=True)
    if style in ("gemma4", "apertus", "think"): kw["enable_thinking"] = True
    if style == "harmony": kw["reasoning_effort"] = "medium"
    try: pre = tok.apply_chat_template(msgs, **kw)
    except TypeError: pre = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    if style in ("none", "think") and not pre.rstrip().endswith("<think>"): pre += "<think>\n"
    return pre

def split(raw, style):
    """-> (reasoning, answer, trace_present)"""
    pat = {"gemma4": r"(?:<\|channel>thought\n?)?(.*?)<channel\|>(.*)",
           "harmony": r"(?:<\|channel\|>analysis<\|message\|>)?(.*?)<\|end\|>.*?<\|channel\|>final<\|message\|>(.*)",
           "apertus": r"(?:<\|inner_prefix\|>)?(.*?)<\|inner_suffix\|>(.*)"}.get(style, r"(?:<think>)?(.*?)</think>(.*)")
    m = re.search(pat, raw, re.S)
    clean = lambda x: re.sub(r"<\|[^|>]*\|>|<\|[a-z_]+>|<[a-z_]+\|>|</?s>|<eos>|<end_of_turn>", "", x).strip()
    if m: return clean(m.group(1)), clean(m.group(2)), bool(clean(m.group(1)))
    if style == "harmony" and "<|end|>" in raw and "assistant to=" in raw:
        rs, action = raw.split("<|end|>", 1)
        rs = rs.replace("<|channel|>analysis<|message|>", "", 1)
        return clean(rs), clean(action), bool(clean(rs))
    # no closing separator. Only call it a (truncated) trace if the output OPENED the native reasoning slot;
    # for think/none styles the prompt itself ends with '<think>\n', so the output starts inside the trace.
    opened = {"gemma4": "<|channel>thought", "harmony": "<|channel|>analysis", "apertus": "<|inner_prefix|>"}.get(style)
    if (opened and opened in raw[:200]) or style in ("think", "none", "notemplate"):
        tr = re.sub(r"^\s*thought\s*", "", clean(raw)) if style == "gemma4" else clean(raw)
        return tr, "", bool(tr)
    return "", clean(raw), False          # plain finished answer, no reasoning marker (e.g. Gemma-12B students)

def resolve(c, name):
    for s in all_students(c):
        if str(s["name"]) == name or s["path"] == name:
            if s.get("weights_only") and not os.path.isdir(name): sys.exit(f"{name} is weights-only: pass its make_local_dir.py dir")
            cache = pathlib.Path('/var/cache/genealogy-hackathon/hub')/('models--'+s['path'].replace('/', '--'))/'snapshots'
            local = next(cache.glob('*'), None)
            shadow = pathlib.Path.home()/'pb-shadow'/str(s['name'])
            if (shadow/'processor_config.json').exists(): local = shadow
            return str(s['name']), str(local) if local else model_path(c, s), None if local else s.get('revision')
    return name.rstrip("/").split("/")[-1][:8] if os.path.isdir(name) else name.replace("/", "__"), name, None

def main():
    pos = [a for a in sys.argv[1:] if not a.startswith("--") and a not in (opt("--prompts-from", [], 2) or []) and a not in
           [opt("--max-tokens"), opt("--out-dir")]]
    if not pos: sys.exit(__doc__)
    c = cfg(); name, path, rev = resolve(c, pos[0])
    out_dir = pathlib.Path(opt("--out-dir") or ROOT / "outputs/gen_think"); out = out_dir / f"{name}.jsonl"
    if out.exists() and "--force" not in sys.argv: print("cached", out); return
    files = opt("--prompts-from", None, 2) or [str(ROOT / "data/probes.jsonl")]
    probes = {}
    for f in files:
        for r in read_jsonl(f):
            if r.get("id") and r.get("prompt") and r["id"] not in probes:
                probes[r["id"]] = dict(id=r["id"], category=r.get("category") or r["id"].split("-")[0], prompt=r["prompt"])
    probes = list(probes.values()); print(f"{name}: {len(probes)} prompts from {len(files)} file(s)", flush=True)
    from vllm import LLM, SamplingParams
    tp = int(os.environ.get("TP", len([x for x in os.environ.get("CUDA_VISIBLE_DEVICES", "0").split(",") if x.strip()]) or 1))
    mt = int(opt("--max-tokens", 2048))
    capfile = ROOT / "outputs/anna_runs/r6/gen_max_tokens"
    if capfile.exists():
        requested = mt
        mt = int(capfile.read_text().strip())
        print(f"OPS_GENERATION_CAP requested={requested} actual={mt} (Anna 15:25 matched-output budget)", flush=True)
    llm = LLM(path, revision=rev, trust_remote_code=True, tensor_parallel_size=tp, max_model_len=mt + 4096,
              gpu_memory_utilization=float(os.environ.get("GPU_UTIL", 0.88)), enforce_eager=True,
              max_num_batched_tokens=8192, max_num_seqs=64)
    tok = llm.get_tokenizer(); style = style_of(tok)
    prompts = [render(tok, p["prompt"], style) for p in probes]
    print(f"{name}: style={style}; example prompt tail: {prompts[0][-120:]!r}", flush=True)
    outs = llm.generate(prompts, SamplingParams(max_tokens=mt, temperature=0.0, skip_special_tokens=False))
    rows, tr, trunc = [], 0, 0
    for p, o in zip(probes, outs):
        raw = o.outputs[0].text; fr = o.outputs[0].finish_reason; rs, ans, has = split(raw, style)
        tr += has; trunc += fr == "length"
        rows.append(dict(model=name, model_path=path, probe_id=p["id"], category=p["category"], cond="none", reasoning=rs, answer=ans, raw=raw,
                         finish_reason=fr, n_tokens=len(o.outputs[0].token_ids), style=style))
    tmp = out.with_suffix(".tmp.jsonl")
    write_jsonl(tmp, rows)
    tmp.replace(out)
    n = len(rows)
    print(f"{name}: wrote {n} rows -> {out} | style {style} | trace present {tr}/{n} = {tr/n:.0%} | truncated {trunc}/{n} = {trunc/n:.0%} | "
          f"answer empty {sum(not r['answer'] for r in rows)}/{n}")

if __name__ == "__main__":
    main()
