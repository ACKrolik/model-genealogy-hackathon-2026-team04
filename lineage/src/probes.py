"""Build a probe set balanced over the 4 capability categories. Uses public datasets when reachable,
falls back to a small built-in seed list. Output: data/probes.jsonl {id, category, prompt}."""
import random
from datasets import load_dataset
from common import cfg, write_jsonl, ROOT

SEED = {
 "reasoning": ["A bat and a ball cost $1.10 in total. The bat costs $1.00 more than the ball. How much does the ball cost?",
               "If all bloops are razzies and all razzies are lazzies, are all bloops definitely lazzies? Explain."],
 "IF": ["Write exactly three sentences about the ocean. Do not use the letter 'e' in the last sentence.",
               "List five fruits in JSON format with keys 'name' and 'color'. Output only the JSON."],
 "agentic": ["You have tools: search(query), read_file(path), run_python(code). Plan step by step how to find the largest CSV file in a repo and compute its row count. Show the tool calls you would make.",
             "You are a coding agent. A test fails with 'KeyError: user_id' in app/models.py line 42. Describe your debugging plan and the tool calls you'd make."],
 "math": ["Find all real x such that x^2 - 5x + 6 = 0.", "What is the sum of the first 100 positive odd integers?"],
}

def try_load(cat, n):
    try:
        if cat == "math":
            ds = load_dataset("openai/gsm8k", "main", split="test"); return [r["question"] for r in ds.select(range(n))]
        if cat == "IF":
            ds = load_dataset("google/IFEval", split="train"); return [r["prompt"] for r in ds.select(range(n))]
        if cat == "reasoning":
            ds = load_dataset("allenai/ai2_arc", "ARC-Challenge", split="test")
            return [r["question"] + "\nOptions: " + "; ".join(r["choices"]["text"]) for r in ds.select(range(n))]
        if cat == "agentic":
            # xlam is gated; use the ungated Hermes function-calling set (system tool schema + user turn),
            # first n distinct user prompts, so every teacher sees identical probes.
            ds = load_dataset("NousResearch/hermes-function-calling-v1", "func_calling_singleturn", split="train")
            out, seen = [], set()
            for r in ds:
                conv = {m["from"]: m["value"] for m in r["conversations"]}
                if "human" not in conv or conv["human"] in seen: continue
                seen.add(conv["human"]); out.append(conv.get("system", "") + "\n\nUser: " + conv["human"])
                if len(out) == n: break
            return out
    except Exception as e:
        print(f"[{cat}] dataset load failed ({e}); using seeds")
    return []

def main():
    c = cfg(); n = c["probes_per_category"]; rows = []; random.seed(0)
    for cat in c["categories"]:
        ps = try_load(cat, n) or (SEED[cat] * (n // len(SEED[cat]) + 1))[:n]
        rows += [dict(id=f"{cat}-{i:03d}", category=cat, prompt=p) for i, p in enumerate(ps)]
    write_jsonl(ROOT / "data/probes.jsonl", rows); print(len(rows), "probes")

if __name__ == "__main__":
    main()
