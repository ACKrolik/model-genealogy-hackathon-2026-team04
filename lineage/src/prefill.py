"""The talk's method, as features. Prefill each student's reasoning with the first ~K tokens of a teacher's
reasoning, greedy-continue, and measure:
  match16  - fraction of the next 16 teacher tokens reproduced verbatim (token-level, student tokenizer)
  len_ratio- student's reasoning length after prefill / teacher reasoning length (closer to 1 = shifted)
Output: outputs/prefill.parquet [model, teacher, id, category, match16, len_ratio]"""
import sys, glob, pathlib, pandas as pd
from common import cfg, read_jsonl, all_students, model_path, ROOT
K_WORDS = 12

def main():
    from vllm import LLM, SamplingParams
    c = cfg(); out = ROOT / "outputs/prefill.parquet"; rows = []
    tfs = sorted(glob.glob(str(ROOT / "data/teacher_outputs/*.jsonl")))
    only = set(sys.argv[1:])
    for s in all_students(c):
        if only and s["name"] not in only: continue
        llm = LLM(model_path(c, s), trust_remote_code=True, max_model_len=4096); tok = llm.get_tokenizer()
        for tf in tfs:
            recs = [r for r in read_jsonl(tf) if r.get("reasoning")][:60]
            prompts, targets = [], []
            for r in recs:
                words = r["reasoning"].split(); pre = " ".join(words[:K_WORDS]); rest = " ".join(words[K_WORDS:])
                base = tok.apply_chat_template([{"role": "user", "content": r["prompt"]}], tokenize=False, add_generation_prompt=True)
                if "<think>" not in base[-20:]: base += "<think>\n"
                prompts.append(base + pre); targets.append((rest, len(words)))
            outs = llm.generate(prompts, SamplingParams(max_tokens=1024, temperature=0))
            for r, (rest, tlen), o in zip(recs, targets, outs):
                gen = o.outputs[0].text; reasoning = gen.split("</think>")[0]
                a = tok(" " + rest, add_special_tokens=False)["input_ids"][:16]
                b = tok(gen, add_special_tokens=False)["input_ids"][:16]
                m = sum(x == y for x, y in zip(a, b)) / max(1, len(a))
                rows.append(dict(model=s["name"], teacher=pathlib.Path(tf).stem, id=r["id"], category=r["category"],
                                 match16=m, len_ratio=(K_WORDS + len(reasoning.split())) / max(1, tlen)))
        del llm
        pd.DataFrame(rows).to_parquet(out); print("prefill", s["name"])

if __name__ == "__main__":
    main()
