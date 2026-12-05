"""Likelihood-lift scoring (reference-based membership inference, cf. arXiv 2607.09692).

For each (model, teacher, prompt): mean log-prob per token of the teacher's completion given the prompt, formatted
with the *scored model's* chat template. A student's lift for teacher T in category C is
    mean_lp(student, T, C) - mean_lp(base, T, C)
make_submission.py turns lifts into probabilities.

Usage (from lineage/src, one model per process frees GPU memory between models):
    python score_likelihood.py <model> [<model> ...]   # names (5ea7dcfd), HF ids, or base ids from config.yaml
    python score_likelihood.py --all                   # every scoreable student + every base, bases first
    python score_likelihood.py --table [--csv out.csv] # print the student x teacher x category lift table, no GPU
    options: --backend hf|vllm  --batch-size N  --out PATH (default outputs/logprobs.parquet)
Output: outputs/logprobs.parquet [model, teacher, id, category, mean_lp, n_tok]; already-scored (model, teacher)
pairs are skipped, so the script is safe to re-run after a crash.

Changes vs the 10:14 tarball's score_lift.py:
  - hf backend computes logits only for completion positions (left padding + logits_to_keep) and does the
    fp32 log-softmax one row at a time, so Gemma4 31B with its 262k vocab no longer OOMs.
  - vllm backend: completion slice is clipped to the (truncated) sequence length.
  - teachers the evaluator no longer accepts (llama405) are skipped.
  - --all / --table modes; weights-only students and TODO bases are skipped with a message."""
import argparse, glob, inspect, pathlib, sys
import pandas as pd
from common import cfg, read_jsonl, all_students, model_path, teacher_names, control_paths, hf_load, apply_base_overrides, ROOT

MAX_SEQ = 4000
import os as _os
PER_CAT = int(_os.environ.get('LIK_PER_CAT', '0'))  # 0 = all probes; N = first N probes per (teacher, category), for fast sprints


def build(tok, prompt, reasoning, response, maxtok, think):
    prefix = tok.apply_chat_template([{"role": "user", "content": prompt}], tokenize=False, add_generation_prompt=True)
    comp = (f"<think>\n{reasoning}\n</think>\n\n" if (think and reasoning) else "") + response
    if think and prefix.rstrip().endswith("<think>"):
        comp = comp.replace("<think>\n", "", 1)
    pids = tok(prefix, add_special_tokens=False)["input_ids"]
    cids = tok(comp, add_special_tokens=False)["input_ids"][:maxtok]
    return pids, cids


def load_items(tok, teacher_files, c, done, name, allowed):
    think = "<think>" in str(getattr(tok, "chat_template", "") or "")
    items = []
    for tf in teacher_files:
        teacher = pathlib.Path(tf).stem
        if teacher not in allowed or (name, teacher) in done:
            continue
        seen = {}
        for r in read_jsonl(tf):
            if str(r.get("response", "")).startswith("<<ERROR"):
                continue
            if PER_CAT:
                if seen.get(r["category"], 0) >= PER_CAT:
                    continue
                seen[r["category"]] = seen.get(r["category"], 0) + 1
            p, q = build(tok, r["prompt"], r.get("reasoning"), r["response"], c["score"]["max_completion_tokens"], think)
            if q:
                items.append((teacher, r, p, q))
    return items


def _keep_kwarg(model):
    params = inspect.signature(model.forward).parameters
    for k in ("logits_to_keep", "num_logits_to_keep"):
        if k in params:
            return k
    return None


def score_hf(name, path, revision, items, c, bs):
    import torch
    from transformers import AutoModelForCausalLM
    model = hf_load(AutoModelForCausalLM, path, revision, torch_dtype=torch.bfloat16,
                    device_map="auto", trust_remote_code=True).eval()
    keep_kw = _keep_kwarg(model)
    if keep_kw is None:
        print(f"  warning: {type(model).__name__} has no logits_to_keep; full logits (use a smaller --batch-size)", flush=True)
    dev = model.get_input_embeddings().weight.device
    rows = []
    items = sorted(items, key=lambda x: len(x[2]) + len(x[3]))
    for i in range(0, len(items), bs):
        batch = items[i:i + bs]
        seqs = [(p + q)[-MAX_SEQ:] for _, _, p, q in batch]
        ks = [min(len(q), len(s) - 1) for (_, _, _, q), s in zip(batch, seqs)]  # completion tokens scored per row
        L, K = max(map(len, seqs)), max(ks)
        # LEFT padding: every sequence ends at position L-1, so the completion of row j is its last ks[j] tokens and
        # the logits predicting them are the K+1 last positions (minus the final one).
        ids = torch.zeros((len(seqs), L), dtype=torch.long)
        att = torch.zeros_like(ids)
        for j, sq in enumerate(seqs):
            ids[j, L - len(sq):] = torch.tensor(sq)
            att[j, L - len(sq):] = 1
        pos = (att.cumsum(-1) - 1).clamp(min=0)
        kw = dict(input_ids=ids.to(dev), attention_mask=att.to(dev), position_ids=pos.to(dev), use_cache=False)
        if keep_kw:
            kw[keep_kw] = K + 1
        with torch.no_grad():
            logits = model(**kw).logits  # [B, K+1, V] (or [B, L, V] without logits_to_keep), bf16
            logits = logits[:, -(K + 1):-1]  # position t predicts token t+1 -> predictions for the last K tokens
            tgt = ids[:, -K:].to(logits.device)
            for j, (teacher, r, p, q) in enumerate(batch):
                k = ks[j]
                lp = torch.log_softmax(logits[j, K - k:].float(), -1)  # one row at a time: [k, V] fp32
                vals = lp.gather(-1, tgt[j, K - k:].unsqueeze(-1)).squeeze(-1)
                rows.append(dict(model=name, teacher=teacher, id=r["id"], category=r["category"],
                                 mean_lp=vals.mean().item(), n_tok=k))
                del lp
        del logits
    return rows


def score_vllm(name, path, revision, items, c, bs):
    from vllm import LLM, SamplingParams
    from vllm.inputs import TokensPrompt
    kw = dict(trust_remote_code=True, max_model_len=MAX_SEQ + 96, gpu_memory_utilization=c["score"]["gpu_memory_utilization"],
              tensor_parallel_size=c["score"].get("tensor_parallel_size", 1))
    try:
        llm = LLM(path, revision=revision, **kw)
    except Exception:  # public students: cached snapshot != pinned revision
        llm = LLM(path, revision=None, **kw)
    seqs = [(p + q)[-MAX_SEQ:] for _, _, p, q in items]
    outs = llm.generate([TokensPrompt(prompt_token_ids=s) for s in seqs], SamplingParams(max_tokens=1, prompt_logprobs=0))
    rows = []
    for (teacher, r, p, q), s, o in zip(items, seqs, outs):
        k = min(len(q), len(s) - 1)
        vals = [d[t].logprob for d, t in zip(o.prompt_logprobs[-k:], s[-k:]) if d and t in d]
        rows.append(dict(model=name, teacher=teacher, id=r["id"], category=r["category"],
                         mean_lp=sum(vals) / max(1, len(vals)), n_tok=len(vals)))
    return rows


def models_to_score(c):
    """name -> (path, revision). Bases first (every student needs its base), weights-only and TODO bases skipped."""
    studs = all_students(c)
    out = {}
    for s in studs:
        b = s.get("base")
        if b and b not in out and not str(b).startswith("TODO"):
            bs = next((x for x in studs if x["name"] == b), None)
            out[b] = (model_path(c, bs), bs.get("revision")) if bs else (b, None)
    for s in studs:
        if s.get("weights_only"):
            continue
        out.setdefault(s["name"], (model_path(c, s), s.get("revision")))
    return out


def lift_table(c, lp):
    """Long df [student, teacher, category, lift] (category 'all' = mean over prompts); students without a scored
    base fall back to lift = mean_lp - mean over teachers (relative only)."""
    ctrl = control_paths(c)
    base_of = {s["name"]: s.get("base") for s in all_students(c) if s["path"] not in ctrl}  # controls ARE bases
    agg = lp.groupby(["model", "teacher", "category"]).mean_lp.mean().unstack("category")
    agg["all"] = lp.groupby(["model", "teacher"]).mean_lp.mean()
    scored = set(agg.index.get_level_values(0))
    rows = []
    for s, b in base_of.items():
        if s not in scored or s == b:
            continue
        S = agg.loc[s]
        has_base = bool(b) and b in scored
        Lf = S - agg.loc[b].reindex(S.index) if has_base else S - S.mean()
        for t in Lf.index:
            for cat in Lf.columns:
                rows.append(dict(student=s, teacher=t, category=cat, lift=Lf.loc[t, cat], has_base=has_base))
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("models", nargs="*")
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--table", action="store_true")
    ap.add_argument("--csv")
    ap.add_argument("--backend", choices=["hf", "vllm"])
    ap.add_argument("--batch-size", type=int)
    ap.add_argument("--out", default=str(ROOT / "outputs/logprobs.parquet"))
    ap.add_argument("--base", action="append", metavar="FAMILY=REPO",
                    help="override a family's base, e.g. apertus1p5_text=swiss-ai/Apertus-v1.5-8B-base (or edit config.yaml)")
    a = ap.parse_args()
    c = apply_base_overrides(cfg(), a.base)
    out = pathlib.Path(a.out)

    if a.table:
        if not out.exists():
            sys.exit(f"no scores yet at {out}")
        T = lift_table(c, pd.read_parquet(out))
        wide = T.pivot_table(index=["student", "teacher"], columns="category", values="lift")
        with pd.option_context("display.max_rows", 2000, "display.width", 200, "display.float_format", "{:+.3f}".format):
            print(wide)
        nob = sorted(T.loc[~T.has_base, "student"].unique())
        if nob:
            print("no scored base (relative lift only):", " ".join(nob))
        if a.csv:
            T.to_csv(a.csv, index=False); print("wrote", a.csv)
        return

    out.parent.mkdir(parents=True, exist_ok=True)
    old = pd.read_parquet(out) if out.exists() else pd.DataFrame(columns=["model", "teacher"])
    done = set(zip(old.model, old.teacher))
    allowed = set(teacher_names(c))
    tfs = sorted(glob.glob(str(ROOT / "data/teacher_outputs/*.jsonl")))
    if not tfs:
        sys.exit(f"no teacher outputs in {ROOT / 'data/teacher_outputs'}")
    todo = models_to_score(c)
    by_path = {p: n for n, (p, _) in todo.items()}
    names = list(todo) if a.all else [by_path.get(m, m) for m in a.models]
    if not names:
        ap.error("give model names or --all")
    backend = a.backend or c["score"].get("backend", "hf")
    bs = a.batch_size or c["score"].get("batch_size", 8)
    from transformers import AutoTokenizer
    for name in names:
        if name not in todo:
            print(f"skip {name}: not a scoreable model (weights-only, unknown, or TODO base)", flush=True)
            continue
        path, rev = todo[name]
        try:
            tok = hf_load(AutoTokenizer, path, rev, trust_remote_code=True)
            items = load_items(tok, tfs, c, done, name, allowed)
            if not items:
                print(f"skip {name}: nothing new to score", flush=True)
                continue
            rows = (score_vllm if backend == "vllm" else score_hf)(name, path, rev, items, c, bs)
        except Exception as e:  # gated / not downloaded / OOM: keep going; its students fall back to relative lift
            print(f"FAILED {name} ({path}): {type(e).__name__}: {str(e)[:300]}", flush=True)
            continue
        old = pd.concat([old, pd.DataFrame(rows)], ignore_index=True)
        old.to_parquet(out)
        done |= {(name, t) for t in {r["teacher"] for r in rows}}
        print("scored", name, len(rows), flush=True)


if __name__ == "__main__":
    main()
