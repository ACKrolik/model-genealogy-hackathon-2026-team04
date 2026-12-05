"""Generate each teacher's responses (incl. reasoning when exposed) on the probe set.
local: true  -> vLLM on the node.   else -> OpenRouter (needs OPENROUTER_API_KEY).
Output: data/teacher_outputs/<teacher>.jsonl {id, category, prompt, reasoning, response}."""
import os, sys, time, requests, concurrent.futures as cf
from common import cfg, read_jsonl, write_jsonl, ROOT
from tqdm import tqdm

def openrouter(model, prompt, g):
    for attempt in range(4):
        try:
            r = requests.post("https://openrouter.ai/api/v1/chat/completions",
                headers={"Authorization": f"Bearer {os.environ['OPENROUTER_API_KEY']}"},
                json={"model": model, "messages": [{"role": "user", "content": prompt}],
                      "max_tokens": g["max_tokens"], "temperature": g["temperature"],
                      "reasoning": {"enabled": True}, "include_reasoning": True}, timeout=300)
            r.raise_for_status(); m = r.json()["choices"][0]["message"]
            return m.get("reasoning") or "", m.get("content") or ""
        except Exception as e:
            time.sleep(2 ** attempt); err = e
    return "", f"<<ERROR {err}>>"

def run_local(t, probes, g):
    from vllm import LLM, SamplingParams
    llm = LLM(t["hf"], trust_remote_code=True, tensor_parallel_size=cfg()["score"]["tensor_parallel_size"])
    msgs = [[{"role": "user", "content": p["prompt"]}] for p in probes]
    outs = llm.chat(msgs, SamplingParams(max_tokens=g["max_tokens"], temperature=g["temperature"]))
    res = []
    for o in outs:
        txt = o.outputs[0].text
        reasoning, response = (txt.split("</think>", 1) if "</think>" in txt else ("", txt))
        res.append((reasoning.replace("<think>", "").strip(), response.strip()))
    return res

def main():
    c = cfg(); g = c["gen"]; probes = read_jsonl(ROOT / "data/probes.jsonl")
    only = set(sys.argv[1:])
    for t in c["teachers"]:
        if only and t["name"] not in only: continue
        out = ROOT / f"data/teacher_outputs/{t['name']}.jsonl"
        if out.exists(): print("cached", t["name"]); continue
        if t.get("local"):
            res = run_local(t, probes, g)
        else:
            with cf.ThreadPoolExecutor(16) as ex:
                res = list(tqdm(ex.map(lambda p: openrouter(t["openrouter"], p["prompt"], g), probes), total=len(probes), desc=t["name"]))
        write_jsonl(out, [dict(**p, reasoning=r, response=s) for p, (r, s) in zip(probes, res)])
        errs = sum(s.startswith("<<ERROR") for _, s in res); print(t["name"], "done, errors:", errs)

if __name__ == "__main__":
    main()
