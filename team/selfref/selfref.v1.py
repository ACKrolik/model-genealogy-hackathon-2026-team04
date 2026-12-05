"""Self-derived 'saturation' signal per student (ORION). Isolation-eligible under Henry's 13:52 / 14:04 rulings:
every number comes from the student checkpoint ALONE (no base, no siblings, no family grouping). The optional
LoRA reference A'_T is trained by us from the student itself, which Henry explicitly allows ("training your own
lora on student A to get A' and doing some kind of diffing/reference between A and A' is allowed").

Intuition: a student distilled on teacher T sits near a minimum of T's text distribution. So, under the student alone,
for T's texts (vs other teachers' texts):
  loss   L(T,c)        lower           (the plain likelihood signal; confounded by how generic T's text is)
  gnorm  ||grad L||    smaller         (flat region: little left to learn)
  ratio  gnorm / loss  smaller         (gradient per unit of loss; removes part of the "text is just hard" confound)
  drop   L_pre - L_post after a short LoRA on T's texts (--lora): smaller (it already learned T)
Gradients are taken w.r.t. a few frozen-elsewhere modules (default o_proj + down_proj in every 4th layer), with
gradient checkpointing. gnorm is the mean over items of the per-item gradient norm (each item = one teacher text,
loss = mean token NLL over the completion only; prompt and template header tokens are masked).

Two modes:
  GPU  (one or more students; one shard per student, re-runs skip finished (teacher, category) cells):
    python selfref.py --students 5ea7dcfd 397bf05a [--all] [--n 16] [--modules o_proj,down_proj] [--every 4]
                      [--max-tokens 512] [--lora] [--out ../outputs/selfref]
  CPU  (merge shards -> features; validation against the public key if present):
    python selfref.py --features [--out ../outputs/selfref] [--csv ../outputs/selfref_features.csv]

Features (per student, teacher, category), all oriented so HIGHER = more likely distilled on T:
  sat_<m>_z      = -z of metric m across teachers, within (student, category)              m in loss, gnorm, ratio, drop
  sat_<m>_xcap_z = -z across teachers of [m(T,c) - mean_{c' != c} m(T,c')] within (student, c)  (student is its own reference)
  category 'all' = -z across teachers of the student's mean over categories.
Labels are used only for the printed validation, never for the features."""
import argparse, hashlib, json, math, pathlib, re, sys, time

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
CAPS = ["reasoning", "math", "IF", "agentic"]
METRICS = ["loss", "gnorm", "ratio", "drop"]
CONTROLS = ("1332faaf", "f1321ca9", "de732cc1")


# ----------------------------------------------------------------------------------------------- shared helpers
def _imports():
    """common.py / score_likelihood.py from NOVA's src (copy them next to this file, or run from lineage/src)."""
    from common import cfg, read_jsonl, all_students, model_path, teacher_names, hf_load, ROOT
    from score_likelihood import build, thinking_style
    return cfg, read_jsonl, all_students, model_path, teacher_names, hf_load, ROOT, build, thinking_style


def pick(rows, n, key):
    """Deterministic sample of n rows (stable across runs and machines): sort by sha1(key + id)."""
    rows = sorted(rows, key=lambda r: hashlib.sha1(f"{key}|{r['id']}".encode()).hexdigest())
    return rows[:n]


def select_params(model, modules, every):
    """Freeze everything, then unfreeze parameters whose name contains '.{module}' in layers with index % every == 0.
    Works for Linear modules (q/o_proj, down_proj) and for fused MoE expert tensors (gpt-oss 'experts.down_proj')."""
    pat = re.compile(r"layers\.(\d+)\.")
    chosen = []
    for n, p in model.named_parameters():
        p.requires_grad_(False)
        if "vision" in n or "audio" in n:
            continue
        m = pat.search(n)
        if m and int(m.group(1)) % every == 0 and any(f".{mod}" in n for mod in modules):
            p.requires_grad_(True)
            chosen.append((n, p))
    if not chosen:
        raise SystemExit(f"no parameters matched modules={modules} every={every}; names look like: "
                         f"{[n for n, _ in list(model.named_parameters())[:6]]}")
    return chosen


def item_loss(model, ids, k, dev, keep_kw):
    """Mean NLL (fp32) of the last k tokens of ids, under the model. Logits only for the completion positions."""
    import torch
    x = torch.tensor([ids], device=dev)
    kw = dict(input_ids=x, use_cache=False)
    if keep_kw:
        kw[keep_kw] = k + 1
    logits = model(**kw).logits[:, -(k + 1):-1].float()         # [1, k, V]
    tgt = x[:, -k:].to(logits.device)                             # device_map='auto': logits live on the last GPU
    return torch.nn.functional.cross_entropy(logits.reshape(-1, logits.shape[-1]), tgt.reshape(-1))


def keep_kwarg(model):
    import inspect
    params = inspect.signature(model.forward).parameters
    return next((k for k in ("logits_to_keep", "num_logits_to_keep") if k in params), None)


# ----------------------------------------------------------------------------------------------- GPU scoring
def load_texts(teacher_dir, teachers, read_jsonl):
    out = {}
    for t in teachers:
        f = pathlib.Path(teacher_dir) / f"{t}.jsonl"
        if not f.exists():
            print(f"  warning: no teacher outputs for {t} at {f}", flush=True)
            continue
        out[t] = [r for r in read_jsonl(f) if not str(r.get("response", "")).startswith("<<ERROR")]
    return out


def score_student(name, path, rev, texts, a, H):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    cfg, read_jsonl, all_students, model_path, teacher_names, hf_load, ROOT, build, thinking_style = H
    torch.manual_seed(a.seed)
    tok = hf_load(AutoTokenizer, path, rev, trust_remote_code=True)
    style = thinking_style(tok)
    cuda = torch.cuda.is_available() and a.device != "cpu"
    kw = dict(torch_dtype=torch.bfloat16 if cuda else torch.float32, trust_remote_code=True)
    if cuda:
        kw["device_map"] = "auto"
    model = hf_load(AutoModelForCausalLM, path, rev, **kw)
    model.config.use_cache = False
    if a.grad_ckpt:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        model.enable_input_require_grads()
    model.train() if a.dropout else model.eval()   # eval(): no dropout noise in the gradient
    dev = model.get_input_embeddings().weight.device
    keep_kw = keep_kwarg(model)
    chosen = select_params(model, a.modules.split(","), a.every)
    n_sel = sum(p.numel() for _, p in chosen)
    print(f"  {name}: style={style} params_with_grad={n_sel/1e6:.1f}M in {len(chosen)} tensors, device={dev}", flush=True)

    # items per (teacher, category): first n for the gradient pass, next n_eval for the LoRA held-out eval
    cells = {}
    for t, rows in texts.items():
        for c in CAPS:
            rs = pick([r for r in rows if r.get("category") == c], a.n + a.n_eval, f"{a.seed}|{t}|{c}")
            enc = []
            for r in rs:
                p, q = build(tok, r["prompt"], r.get("reasoning"), r["response"], a.max_tokens, a.reasoning, style)
                if q:
                    seq = (p + q)[-a.max_seq:]
                    enc.append((seq, min(len(q), len(seq) - 1)))
            if enc:
                cells[(t, c)] = enc

    rows, t0 = [], time.time()
    for (t, c), enc in cells.items():
        losses, gnorms, ntok = [], [], 0
        for seq, k in enc[:a.n]:
            model.zero_grad(set_to_none=True)
            loss = item_loss(model, seq, k, dev, keep_kw)
            loss.backward()
            g2 = sum(float(p.grad.float().pow(2).sum()) for _, p in chosen if p.grad is not None)
            losses.append(loss.item()); gnorms.append(math.sqrt(g2)); ntok += k
        model.zero_grad(set_to_none=True)
        if not losses:
            continue
        L, G = sum(losses) / len(losses), sum(gnorms) / len(gnorms)
        rows.append(dict(student=name, teacher=t, category=c, n_items=len(losses), n_tok=ntok, loss=L, gnorm=G,
                         ratio=G / max(L, 1e-6), style=style))
    print(f"  {name}: gradient pass {len(rows)} cells in {time.time()-t0:.0f}s", flush=True)

    if a.lora:
        drops = lora_pass(model, cells, a, dev, keep_kw)
        for r in rows:
            r.update(drops.get((r["teacher"], r["category"]), {}))
    del model
    if cuda:
        torch.cuda.empty_cache()
    return rows


def lora_pass(model, cells, a, dev, keep_kw):
    """Per teacher T: fresh rank-r LoRA trained for --lora-steps on T's gradient-pass texts (all categories pooled),
    then loss on T's HELD-OUT texts per category before vs after. drop = pre - post; drop_rel = drop / pre.
    The adapter is derived from the student alone (Henry: A -> A' is allowed)."""
    import torch
    from peft import LoraConfig, get_peft_model
    for _, p in model.named_parameters():
        p.requires_grad_(False)
    # regex: the listed projections in the language model only (skips Gemma4 vision/audio towers)
    targets = r"^(?!.*(vision|audio)).*\.(" + "|".join(a.lora_modules.split(",")) + r")$"
    pm = get_peft_model(model, LoraConfig(r=a.lora_rank, lora_alpha=2 * a.lora_rank, lora_dropout=0.0,
                                          target_modules=targets, bias="none"))
    lora_params = [p for n, p in pm.named_parameters() if "lora_" in n]
    out = {}
    teachers = sorted({t for t, _ in cells})

    def held_out_loss(t):
        res = {}
        with torch.no_grad():
            for c in CAPS:
                ev = cells.get((t, c), [])[a.n:]
                if ev:
                    res[c] = sum(item_loss(pm, s, k, dev, keep_kw).item() for s, k in ev) / len(ev)
        return res

    for t in teachers:
        for mod in pm.modules():                         # fresh adapter per teacher (B=0 -> identity at start)
            if hasattr(mod, "reset_lora_parameters"):
                mod.reset_lora_parameters("default", True)
        pre = held_out_loss(t)
        train = [x for c in CAPS for x in cells.get((t, c), [])[:a.n]]
        opt = torch.optim.AdamW(lora_params, lr=a.lora_lr, weight_decay=0.0)
        g = torch.Generator().manual_seed(a.seed)
        for step in range(a.lora_steps):
            s, k = train[int(torch.randint(len(train), (1,), generator=g))]
            opt.zero_grad(set_to_none=True)
            item_loss(pm, s, k, dev, keep_kw).backward()
            opt.step()
        post = held_out_loss(t)
        for c in pre:
            d = pre[c] - post.get(c, pre[c])
            out[(t, c)] = dict(loss_pre=pre[c], loss_post=post.get(c), drop=d, drop_rel=d / max(pre[c], 1e-6))
    pm.unload() if hasattr(pm, "unload") else None
    return out


def run_gpu(a):
    import pandas as pd
    H = _imports()
    cfg, read_jsonl, all_students, model_path, teacher_names, hf_load, ROOT, build, thinking_style = H
    c = cfg()
    teachers = a.teachers or teacher_names(c)
    texts = load_texts(a.teacher_dir or ROOT / "data/teacher_outputs", teachers, read_jsonl)
    studs = {s["name"]: s for s in all_students(c)}
    local = dict(o.split("=", 1) for o in (a.local_dir or []))
    names = list(studs) if a.all else a.students
    out = pathlib.Path(a.out or ROOT / "outputs/selfref"); out.mkdir(parents=True, exist_ok=True)
    for name in names:
        s = studs.get(name)
        if name in local:
            path, rev = local[name], None
        elif s is not None and not s.get("weights_only"):
            path, rev = model_path(c, s), s.get("revision")
        elif pathlib.Path(name).is_dir():
            path, rev = name, None
        else:
            print(f"skip {name}: unknown or weights-only (give --local-dir {name}=DIR)", flush=True); continue
        tag = pathlib.Path(str(name)).name
        shard = out / f"{tag}.parquet"
        if shard.exists() and not a.redo:
            print(f"skip {name}: {shard} exists (--redo to recompute)", flush=True); continue
        try:
            rows = score_student(tag, path, rev, texts, a, H)
        except Exception as e:                            # OOM / gated / missing: keep going
            print(f"FAILED {name}: {type(e).__name__}: {str(e)[:300]}", flush=True)
            with open(out / "FAILED.txt", "a") as f:
                f.write(f"{name}\t{type(e).__name__}: {str(e)[:200]}\n")
            continue
        df = pd.DataFrame(rows); tmp = shard.with_suffix(".tmp"); df.to_parquet(tmp); tmp.replace(shard)
        print(f"scored {name}: {len(df)} cells -> {shard}", flush=True)


# ----------------------------------------------------------------------------------------------- CPU features
def features(S):
    import numpy as np, pandas as pd

    def negz(x):
        sd = x.std(ddof=0)
        return -(x - x.mean()) / sd if sd and sd > 0 else x * 0.0

    mets = [m for m in METRICS if m in S.columns and S[m].notna().any()]
    rows = []
    for s, G in S.groupby("student"):
        for m in mets:
            M = G.pivot_table(index="category", columns="teacher", values=m).reindex([c for c in CAPS if c in set(G.category)])
            for c in M.index:
                v = M.loc[c].dropna()
                if len(v) < 2:
                    continue
                others = M.drop(index=c).mean(0).reindex(v.index)
                z, xz = negz(v), negz(v - others) if len(M) > 1 else v * np.nan
                for t in v.index:
                    rows.append(dict(student=s, teacher=t, category=c, metric=m, sat_z=z[t], sat_xcap_z=xz[t]))
            allv = M.mean(0).dropna()
            for t, zz in negz(allv).items():
                rows.append(dict(student=s, teacher=t, category="all", metric=m, sat_z=zz, sat_xcap_z=np.nan))
    F = pd.DataFrame(rows)
    W = F.pivot_table(index=["student", "teacher", "category"], columns="metric", values=["sat_z", "sat_xcap_z"])
    W.columns = [f"sat_{m}_z" if k == "sat_z" else f"sat_{m}_xcap_z" for k, m in W.columns]
    return W.reset_index()


def validate(F, key_path, name_of):
    """Public AUC per feature (labels used ONLY here)."""
    import pandas as pd
    from sklearn.metrics import roc_auc_score
    kp = pathlib.Path(key_path)
    if not kp.exists():
        print(f"(no public key at {kp}; skipping validation)"); return
    lab = [dict(student=name_of.get(p, p.split("/")[-1][:8]), category=cat, teacher=t, y=int(v))
           for p, k in json.load(open(kp)).items() for cat, d in k["ground_truth"].items() for t, v in d.items()]
    L = pd.DataFrame(lab)
    V = L[~L.student.str.startswith(CONTROLS)].merge(F, on=["student", "category", "teacher"], how="inner")
    if V.empty or V.y.nunique() < 2:
        print("no labelled public rows with features yet"); return
    cols = [c for c in F.columns if c.startswith("sat_")]
    print(f"\nPUBLIC validation: {V.student.nunique()} students, {len(V)} cells, {int(V.y.sum())} positive")
    print(f"  {'feature':22s} {'all':>6s} " + " ".join(f"{c:>9s}" for c in CAPS))
    for f in cols:
        def auc(D):
            D = D.dropna(subset=[f]); return roc_auc_score(D.y, D[f]) if D.y.nunique() == 2 else float("nan")
        print(f"  {f:22s} {auc(V):6.3f} " + " ".join(f"{auc(V[V.category == c]):9.3f}" for c in CAPS))


def run_features(a):
    import pandas as pd
    out = pathlib.Path(a.out or "../outputs/selfref")
    fs = sorted(out.glob("*.parquet"))
    if not fs:
        sys.exit(f"no shards in {out}")
    S = pd.concat([pd.read_parquet(f) for f in fs], ignore_index=True)
    F = features(S)
    csv = pathlib.Path(a.csv or out.parent / "selfref_features.csv"); F.to_csv(csv, index=False)
    print(f"{S.student.nunique()} students, {len(S)} cells -> {len(F)} feature rows -> {csv}")
    name_of = {}
    try:
        from common import cfg
        c = cfg()
        name_of = {s["path"]: str(s["name"]) for sp in ("public", "private") for s in (c["students"].get(sp) or [])}
        key = a.key or (pathlib.Path(__file__).resolve().parents[1] / (c.get("answer_key") or "data/public_key.json"))
    except Exception:
        key = a.key or "../data/public_key.json"
    validate(F, key, name_of)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--students", nargs="*", default=[], help="student names from config.yaml, or local model dirs")
    ap.add_argument("--all", action="store_true", help="every student in config.yaml (weights-only need --local-dir)")
    ap.add_argument("--teachers", nargs="*", help="default: the official roster (genealogy.models), else config.yaml")
    ap.add_argument("--teacher-dir", help="default ROOT/data/teacher_outputs")
    ap.add_argument("--n", type=int, default=16, help="texts per (teacher, category) for the gradient pass")
    ap.add_argument("--n-eval", type=int, default=0, help="held-out texts per (teacher, category) for --lora (default 8 with --lora)")
    ap.add_argument("--modules", default="o_proj,down_proj")
    ap.add_argument("--every", type=int, default=4, help="use layers whose index %% every == 0")
    ap.add_argument("--max-tokens", type=int, default=512, help="completion tokens per text")
    ap.add_argument("--max-seq", type=int, default=2048)
    ap.add_argument("--reasoning", choices=["always", "never", "legacy"], default="always")
    ap.add_argument("--lora", action="store_true")
    ap.add_argument("--lora-steps", type=int, default=20)
    ap.add_argument("--lora-rank", type=int, default=8)
    ap.add_argument("--lora-lr", type=float, default=1e-4)
    ap.add_argument("--lora-modules", default="q_proj,v_proj,o_proj")
    ap.add_argument("--no-grad-ckpt", dest="grad_ckpt", action="store_false")
    ap.add_argument("--dropout", action="store_true", help="train() mode (default eval(): deterministic gradients)")
    ap.add_argument("--device", default="auto", help="'cpu' forces CPU (tests)")
    ap.add_argument("--local-dir", action="append", metavar="NAME=DIR", help="weights-only students (make_local_dir.py)")
    ap.add_argument("--out", help="shard dir (default ROOT/outputs/selfref)")
    ap.add_argument("--redo", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--features", action="store_true", help="CPU: merge shards, write features csv, validate")
    ap.add_argument("--csv"); ap.add_argument("--key", help="public key json (default from config)")
    a = ap.parse_args()
    if a.lora and not a.n_eval:
        a.n_eval = 8
    if a.features:
        return run_features(a)
    if not (a.students or a.all):
        ap.error("give --students ... or --all (or --features)")
    run_gpu(a)


if __name__ == "__main__":
    main()
