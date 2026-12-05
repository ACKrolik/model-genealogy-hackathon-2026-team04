"""Likelihood-lift scoring (reference-based membership inference, cf. arXiv 2607.09692).

For each (model, teacher, prompt): mean log-prob per token of the teacher's completion given the prompt, formatted
with the *scored model's* chat template. A student's lift for teacher T in category C is
    mean_lp(student, T, C) - mean_lp(base, T, C)
make_submission.py turns lifts into probabilities.

Usage (from lineage/src, one model per process frees GPU memory between models):
    python score_likelihood.py <model> [<model> ...]   # names (5ea7dcfd), HF ids, or base ids from config.yaml
    python score_likelihood.py --all                   # every scoreable student + every base, bases first
    python score_likelihood.py --merge                 # coverage check (8 teachers x ~200 rows per model) + merge
    python score_likelihood.py --table [--csv out.csv] # print the student x teacher x category lift table, no GPU
    options: --reasoning always|never|legacy (default always)  --backend hf|vllm  --batch-size N  --out SHARD_DIR
Output: per-model shards outputs/logprobs_<mode>/<model>.parquet [model, teacher, id, category, mean_lp, n_tok]
(parallel runs on different GPUs are safe; failures are appended to FAILED.txt), merged by --merge into
outputs/logprobs_<mode>.parquet. Already-scored (model, teacher) pairs are skipped, so re-running after a crash is safe.

Changes vs the 10:14 tarball's score_lift.py:
  - hf backend computes logits only for completion positions (left padding + logits_to_keep) and does the
    fp32 log-softmax one row at a time, so Gemma4 31B with its 262k vocab no longer OOMs.
  - vllm backend: completion slice is clipped to the (truncated) sequence length.
  - teachers the evaluator no longer accepts (llama405) are skipped.
  - --all / --table modes; weights-only students and TODO bases are skipped with a message, unless
    --local-dir NAME=DIR points at a loadable dir for them (built by make_local_dir.py)."""
import argparse, glob, inspect, json, pathlib, sys
import pandas as pd
from common import cfg, read_jsonl, all_students, model_path, teacher_names, control_paths, hf_load, apply_base_overrides, ROOT

MAX_SEQ = 4000


def thinking_style(tok):
    """Native reasoning format of the scored model, from its chat template (checked against the HF templates 12:10):
    gemma4  : '<|turn>model\n<|channel>thought\n{R}\n<channel|>{A}'        (enable_thinking=True)
    harmony : '<|start|>assistant<|channel|>analysis<|message|>{R}<|end|><|start|>assistant<|channel|>final<|message|>{A}'
    apertus : '<|assistant_start|><|inner_prefix|>{R}<|inner_suffix|>{A}'  (enable_thinking=True)
    think   : '<think>\n{R}\n</think>\n\n{A}'
    none    : template has no known reasoning slot -> the reasoning is dropped."""
    t = str(getattr(tok, "chat_template", "") or "")
    if "<|channel>" in t and "<channel|>" in t:
        return "gemma4"
    if "<|channel|>" in t and "analysis" in t:
        return "harmony"
    if "<|inner_prefix|>" in t:
        return "apertus"
    if "<think>" in t:
        return "think"
    return "none"


def _prefix(tok, prompt, thinking):
    msgs = [{"role": "user", "content": prompt}]
    try:
        return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=thinking)
    except TypeError:
        return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)


NATIVE_MARKERS = {"gemma4": "<|channel>thought", "harmony": "<|channel|>analysis", "apertus": "<|inner_prefix|>", "think": "<think>"}


def inline_build(tok, prompt, reasoning, response, maxtok, style):
    """--force-style inline (LYRA 15:00): thinking OFF, and the teacher's reasoning scored as plain text in the ANSWER
    slot: completion = R + '\n\n' + A (no thought channel, no <think>). For students that reason inline."""
    pre = _prefix(tok, prompt, False)  # Gemma4 thinking-off prefix already ends with an EMPTY thought channel
    if style == "harmony":
        pre += "<|channel|>final<|message|>"
    comp = (f"{reasoning}\n\n" if reasoning else "") + response
    return tok(pre, add_special_tokens=False)["input_ids"], tok(comp, add_special_tokens=False)["input_ids"][:maxtok]


def student_uses_native(name, style, gen_dir, min_share=0.5):
    """Isolation-eligible AUTO rule: does THIS student's own raw generations use its template's reasoning slot?"""
    f = pathlib.Path(gen_dir) / f"{name}.jsonl"
    mk = NATIVE_MARKERS.get(style)
    if not f.exists() or not mk:
        return None
    rows = [json.loads(x) for x in open(f) if x.strip()]
    if not rows:
        return None
    share = sum(1 for r in rows if mk in str(r.get("raw") or "")) / len(rows)
    return share >= min_share


def build(tok, prompt, reasoning, response, maxtok, mode, style):
    """-> (prefix ids, completion ids). The format's fixed header tokens go in the PREFIX, so only the teacher's own
    text (reasoning, then answer) and the separator between them are scored.
    mode: legacy = the 10:14 behaviour (reasoning only for literal <think> templates; drops it on Gemma4/gpt-oss/Apertus)
          always = the reasoning in the family's native format whenever the teacher has one
          never  = answer only, in the family's native 'no thinking' format"""
    use = bool(reasoning) and (mode == "always" or (mode == "legacy" and style == "think")) and style != "none"
    if style == "gemma4":
        pre = _prefix(tok, prompt, use)  # thinking off -> template already appends an empty '<|channel>thought\n<channel|>'
        pre, comp = (pre + "<|channel>thought\n", f"{reasoning}\n<channel|>{response}") if use else (pre, response)
    elif style == "harmony":
        pre = _prefix(tok, prompt, use)
        if use:
            pre, comp = pre + "<|channel|>analysis<|message|>", f"{reasoning}<|end|><|start|>assistant<|channel|>final<|message|>{response}"
        else:
            pre, comp = (pre + "<|channel|>final<|message|>", response) if mode != "legacy" else (pre, response)
    elif style == "apertus":
        pre = _prefix(tok, prompt, use)
        pre, comp = (pre + "<|inner_prefix|>", f"{reasoning}<|inner_suffix|>{response}") if use else (pre, response)
    else:  # think / none
        pre = _prefix(tok, prompt, use)
        comp = (f"<think>\n{reasoning}\n</think>\n\n" if use else "") + response
        if use and pre.rstrip().endswith("<think>"):
            comp = comp.replace("<think>\n", "", 1)
    pids = tok(pre, add_special_tokens=False)["input_ids"]
    cids = tok(comp, add_special_tokens=False)["input_ids"][:maxtok]
    return pids, cids


def load_items(tok, teacher_files, c, done, name, allowed, mode="legacy", maxtok=None, force_style="auto",
               gen_dir=None):
    style = thinking_style(tok)
    inline = force_style == "inline"
    if force_style == "auto-gen" and mode != "legacy":
        use_native = student_uses_native(name, style, gen_dir or (ROOT / "data/student_outputs"))
        inline = use_native is False  # no generations / unknown style -> keep the default native behaviour
        print(f"  {name}: auto-gen rule -> {'INLINE (own generations do not use the reasoning slot)' if inline else 'native' if use_native else 'native (no own generations found)'}", flush=True)
    if force_style == "think" or (force_style == "auto" and style == "none" and mode != "legacy"):
        # templates with no reasoning slot (Qwen2.5 reference, the Llama-70B family): score the reasoning inline as
        # '<think>\n{R}\n</think>\n\n{A}' after the generation prompt instead of DROPPING it (ATLAS 14:34)
        style = "think"
    print(f"  {name}: reasoning style {style}, mode {mode}", flush=True)
    items = []
    for tf in teacher_files:
        teacher = pathlib.Path(tf).stem
        if teacher not in allowed or (name, teacher) in done:
            continue
        for r in read_jsonl(tf):
            if str(r.get("response", "")).startswith("<<ERROR"):
                continue
            mt = maxtok or c["score"]["max_completion_tokens"]
            if inline and mode != "legacy":
                p, q = inline_build(tok, r["prompt"], r.get("reasoning"), r["response"], mt, style)
            else:
                p, q = build(tok, r["prompt"], r.get("reasoning"), r["response"], mt, mode, style)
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


def models_to_score(c, local_dirs=None):
    """name -> (path, revision). Bases first (every student needs its base), weights-only and TODO bases skipped,
    unless --local-dir NAME=DIR supplies a loadable dir for that student (then it is scored from DIR, revision None)."""
    studs = all_students(c); local_dirs = local_dirs or {}
    out = {}
    for s in studs:
        b = s.get("base")
        if b and b not in out and not str(b).startswith("TODO"):
            bs = next((x for x in studs if x["name"] == b), None)
            out[b] = (model_path(c, bs), bs.get("revision")) if bs else (b, None)
    for s in studs:
        d = local_dirs.get(s["name"]) or local_dirs.get(s["path"])
        if d:
            out[s["name"]] = (d, None); continue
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


def shard_file(d, name):
    return pathlib.Path(d) / (str(name).replace("/", "__") + ".parquet")


def load_scores(path):
    """A merged parquet, or a shard dir (outputs/logprobs_<mode>/<model>.parquet) concatenated on the fly."""
    p = pathlib.Path(path)
    if p.is_dir():
        fs = sorted(p.glob("*.parquet"))
        if not fs:
            raise FileNotFoundError(f"no shards in {p}")
        return pd.concat([pd.read_parquet(f) for f in fs], ignore_index=True)
    return pd.read_parquet(p)


def expected_rows(tfs, allowed):
    """teacher -> number of usable rows in its teacher_outputs file (what a fully scored model should have)."""
    out = {}
    for tf in tfs:
        t = pathlib.Path(tf).stem
        if t in allowed:
            out[t] = sum(1 for r in read_jsonl(tf) if not str(r.get("response", "")).startswith("<<ERROR"))
    return out


def merge_shards(d, merged, c, todo, tfs, allowed):
    """Coverage check + merge. A model is COMPLETE if every allowed teacher has >= 95% of its expected rows
    (completions that tokenise to nothing are skipped, hence not 100%)."""
    exp = expected_rows(tfs, allowed)
    failed = set((pathlib.Path(d) / "FAILED.txt").read_text().split()) if (pathlib.Path(d) / "FAILED.txt").exists() else set()
    frames, bad = [], []
    print(f"coverage in {d} (expected rows per teacher: {exp})")
    for name in todo:
        f = shard_file(d, name)
        if not f.exists():
            bad.append(name); print(f"  MISSING  {name}" + ("  (FAILED: see FAILED.txt)" if name in failed else "")); continue
        X = pd.read_parquet(f); frames.append(X)
        got = X.groupby("teacher").size().to_dict()
        short = {t: f"{got.get(t, 0)}/{n}" for t, n in exp.items() if got.get(t, 0) < 0.95 * n}
        if short:
            bad.append(name)
        print(f"  {'PARTIAL ' if short else 'ok      '} {name:22s} {len(X):5d} rows" + (f"  short: {short}" if short else ""))
    if frames:
        M = pd.concat(frames, ignore_index=True); M.to_parquet(merged)
        print(f"merged {len(frames)} shards, {len(M)} rows -> {merged}")
    print(f"NOT COMPLETE ({len(bad)}): {' '.join(bad) if bad else 'none'}")
    return bad


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("models", nargs="*")
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--table", action="store_true")
    ap.add_argument("--merge", action="store_true", help="coverage check of the shard dir + write the merged parquet")
    ap.add_argument("--csv")
    ap.add_argument("--backend", choices=["hf", "vllm"])
    ap.add_argument("--batch-size", type=int)
    ap.add_argument("--out", help="shard DIR (default outputs/logprobs_<mode>/; one <model>.parquet per model, so parallel "
                                  "runs on different GPUs never clobber each other). Merged file: outputs/logprobs_<mode>.parquet")
    ap.add_argument("--reasoning", choices=["legacy", "always", "never"], default="always",
                    help="always (default): teacher reasoning in the family's native thinking format. never: answer only. "
                         "legacy: the pre-12:10 behaviour (reasoning DROPPED on Gemma4/gpt-oss/Apertus), for comparison only.")
    ap.add_argument("--max-tokens", type=int, help="completion tokens scored (default config score.max_completion_tokens; "
                                                    "with --reasoning always, raise it so answers aren't cut off)")
    ap.add_argument("--gen-dir", default=str(ROOT / "data/student_outputs"), help="students' own generations (auto-gen rule)")
    ap.add_argument("--force-style", choices=["auto", "think", "native", "inline", "auto-gen"], default="auto",
                    help="auto (default): use the template's native reasoning format, and inline <think>...</think> when it "
                         "has none (Qwen2.5, Llama-70B) instead of dropping the reasoning; think: always inline <think>; "
                         "native: detected style only (a template without a slot drops the reasoning); inline: thinking OFF, "
                         "reasoning scored as plain text before the answer (R\\n\\nA); auto-gen: per student, native if its OWN "
                         "generations use the reasoning slot (>=50%% of rows), else inline (isolation-eligible). Use a separate "
                         "--out for inline / auto-gen runs.")
    ap.add_argument("--extra-model", action="append", metavar="REPO",
                    help="also score an arbitrary public model (e.g. Qwen/Qwen2.5-7B-Instruct as the fixed ISOLATION reference); "
                         "its shard is <REPO with / -> __>.parquet; it's ignored by lift tables")
    ap.add_argument("--local-dir", action="append", metavar="NAME=DIR",
                    help="score a weights-only student from a local dir (family base's config+tokenizer + the student's "
                         "safetensors; see make_local_dir.py), e.g. fe289b95=/data/local/fe289b95")
    ap.add_argument("--base", action="append", metavar="FAMILY=REPO",
                    help="override a family's base, e.g. apertus1p5_text=swiss-ai/Apertus-v1.5-8B-base (or edit config.yaml)")
    a = ap.parse_args()
    c = apply_base_overrides(cfg(), a.base)
    shards = pathlib.Path(a.out or (ROOT / f"outputs/logprobs_{a.reasoning}"))
    merged = shards.with_suffix(".parquet") if shards.suffix != ".parquet" else shards
    allowed = set(teacher_names(c))
    tfs = sorted(glob.glob(str(ROOT / "data/teacher_outputs/*.jsonl")))
    local = {}
    for o in a.local_dir or []:
        n, _, d = o.partition("=")
        if not d or not pathlib.Path(d).is_dir():
            ap.error(f"--local-dir wants NAME=DIR with an existing DIR, got {o!r}")
        local[n] = d
    todo = models_to_score(c, local)
    for m in a.extra_model or []:  # e.g. the fixed public reference LM for ref_iso.py (not a student, never a lift base)
        todo[m] = (m, None)

    if a.merge:
        merge_shards(shards, merged, c, todo, tfs, allowed)
        return
    if a.table:
        src = shards if shards.is_dir() else merged
        try:
            T = lift_table(c, load_scores(src))
        except FileNotFoundError:
            sys.exit(f"no scores yet at {src}")
        wide = T.pivot_table(index=["student", "teacher"], columns="category", values="lift")
        with pd.option_context("display.max_rows", 2000, "display.width", 200, "display.float_format", "{:+.3f}".format):
            print(wide)
        nob = sorted(T.loc[~T.has_base, "student"].unique())
        if nob:
            print("no scored base (relative lift only):", " ".join(nob))
        if a.csv:
            T.to_csv(a.csv, index=False); print("wrote", a.csv)
        return

    if not tfs:
        sys.exit(f"no teacher outputs in {ROOT / 'data/teacher_outputs'}")
    shards.mkdir(parents=True, exist_ok=True)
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
        sf = shard_file(shards, name)  # only THIS model's shard is read and written -> safe across parallel processes
        old = pd.read_parquet(sf) if sf.exists() else pd.DataFrame(columns=["model", "teacher"])
        done = set(zip(old.model, old.teacher))
        try:
            tok = hf_load(AutoTokenizer, path, rev, trust_remote_code=True)
            items = load_items(tok, tfs, c, done, name, allowed, a.reasoning, a.max_tokens, a.force_style, a.gen_dir)
            if not items:
                print(f"skip {name}: nothing new to score", flush=True)
                continue
            rows = (score_vllm if backend == "vllm" else score_hf)(name, path, rev, items, c, bs)
        except Exception as e:  # gated / not downloaded / OOM: keep going; its students fall back to relative lift
            print(f"FAILED {name} ({path}): {type(e).__name__}: {str(e)[:300]}", flush=True)
            with open(shards / "FAILED.txt", "a") as f:
                f.write(f"{name}\n")
            continue
        new = pd.concat([old, pd.DataFrame(rows)], ignore_index=True)
        tmp = sf.with_suffix(".tmp"); new.to_parquet(tmp); tmp.replace(sf)  # atomic
        print("scored", name, len(rows), "->", sf, flush=True)
    print(f"done; run: python score_likelihood.py --merge --reasoning {a.reasoning}   (coverage check + {merged.name})")


if __name__ == "__main__":
    main()
