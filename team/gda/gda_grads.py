"""Gradient-Delta Alignment, gradient side. For one base model, and each (teacher, category) with N teacher responses
from data/teacher_outputs/<teacher>.jsonl:
  forward+backward under the BASE model (its own chat template; loss = mean NLL over completion tokens per example,
  summed over examples), grads only for o_proj / down_proj in every --layer-stride-th layer (everything else frozen;
  gradient checkpointing; bf16), then CountSketch the summed gradient into the SAME groups/hashes as cohort_delta.py
  ("<tensor type>|d<depth bin>", see cs.py).
A student distilled on teacher T's capability-c data moved roughly along -grad(T,c), so gda_fit.py compares
cos(student delta sketch, -grad sketch).

Usage (one base per process):
  python gda_grads.py --family gemma4_unified_text [--base henryac/1332faaf...] [--n 48] [--layout-ref <student path>]
Base defaults to config.yaml bases[family]. Output: outputs/gda/grads_<family>__<params>.npz (incremental: finished
(teacher, category) cells are skipped on rerun). Keys "<teacher>::<cat>::<group>" -> float32[D], plus "meta" (json).
--layout-ref: a student checkpoint of this family. Its safetensors shapes decide whether a grad must be transposed so
its flattening matches the stored tensor (matters for gpt-oss MoE experts). Without it, HF parameter layout is used."""
import argparse, json, os, pathlib, sys, time
import numpy as np
from common import cfg, read_jsonl, all_students, ROOT
import cs

MODULES = ("o_proj", "down_proj")

try:  # NOVA's native-format builder (12:10 fix): reasoning in each family's own thinking format, headers in the prefix
    from score_likelihood import build as native_build, thinking_style
except Exception as _e:
    native_build = thinking_style = None
    print(f"WARNING: score_likelihood.build unavailable ({_e}); falling back to legacy <think>-only formatting "
          "(drops reasoning on Gemma4/gpt-oss/Apertus)", file=sys.stderr)

def build(tok, prompt, reasoning, response, maxtok, think):  # legacy fallback (= 10:14 score_lift.build)
    prefix = tok.apply_chat_template([{"role": "user", "content": prompt}], tokenize=False, add_generation_prompt=True)
    comp = (f"<think>\n{reasoning}\n</think>\n\n" if (think and reasoning) else "") + response
    if think and prefix.rstrip().endswith("<think>"):
        comp = comp.replace("<think>\n", "", 1)
    return tok(prefix, add_special_tokens=False)["input_ids"], tok(comp, add_special_tokens=False)["input_ids"][:maxtok]

def teacher_roster(c):
    try:
        from genealogy.models import CHALLENGE_TEACHER_NAMES
        ts = list(CHALLENGE_TEACHER_NAMES)
    except Exception:
        ts = list(c.get("teacher_codenames") or [t["name"] for t in c.get("teachers", [])])
    return [t for t in ts if t != "llama405"]

def load_model(path, family):
    import torch
    from transformers import AutoModelForCausalLM
    kw = dict(torch_dtype=torch.bfloat16, trust_remote_code=True)
    if torch.cuda.is_available(): kw["device_map"] = "auto"
    if "gpt_oss" in family or "gpt-oss" in path:
        try:
            from transformers import Mxfp4Config
            kw["quantization_config"] = Mxfp4Config(dequantize=True)  # need real bf16 params to get grads
        except ImportError:
            pass
    m = AutoModelForCausalLM.from_pretrained(path, **kw)
    m.config.use_cache = False
    return m

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--family", required=True); ap.add_argument("--base", default=None)
    ap.add_argument("--n", type=int, default=48, help="teacher responses per (teacher, category)")
    ap.add_argument("--layer-stride", type=int, default=2); ap.add_argument("--max-completion-tokens", type=int, default=1024)
    ap.add_argument("--reasoning", choices=["always", "never"], default="always",
                    help="must match the score_likelihood.py mode used for lift (NOVA: always = native reasoning format)")
    ap.add_argument("--max-len", type=int, default=2048)
    ap.add_argument("--dim", type=int, default=1 << 15); ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--depth-bins", type=int, default=4)
    ap.add_argument("--layout-ref", default=None); ap.add_argument("--teachers", default=None, help="comma list subset")
    ap.add_argument("--out", default=str(ROOT / "outputs/gda"))
    a = ap.parse_args()
    import torch
    c = cfg(); base = a.base or (c.get("bases") or {}).get(a.family)
    if not base or str(base).startswith("TODO"): sys.exit(f"no usable base for {a.family}; pass --base")
    tag = cs.params_tag(a.dim, a.seed, a.depth_bins)
    out = pathlib.Path(a.out) / f"grads_{a.family}__{tag}.npz"; out.parent.mkdir(parents=True, exist_ok=True)
    have = {}
    if out.exists():
        z = np.load(out, allow_pickle=False); have = {k: z[k] for k in z.files if k != "meta"}
    teachers = teacher_roster(c)
    if a.teachers: teachers = [t for t in teachers if t in a.teachers.split(",")]
    cells = [(t, cat) for t in teachers for cat in c["categories"]
             if (ROOT / f"data/teacher_outputs/{t}.jsonl").exists() and not any(k.startswith(f"{t}::{cat}::") for k in have)]
    if not cells: print("nothing to do", out); return

    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(base, trust_remote_code=True)
    think = "<think>" in str(getattr(tok, "chat_template", "") or "")
    style = thinking_style(tok) if thinking_style else None
    print(f"format: {'native ' + style + ', reasoning ' + a.reasoning if style else 'LEGACY'}", flush=True)
    model = load_model(base, a.family)
    # select params: eligible (cohort naming) o_proj/down_proj in every stride-th layer
    elig = {}
    for name, p in model.named_parameters():
        e = cs.eligible_key(name)
        p.requires_grad_(False)
        if e: elig[name] = (e, p)
    n_layers = max(L for (L, _), _ in elig.values()) + 1
    ref_shapes = {}
    if not a.layout_ref:  # hash must run over the STUDENT checkpoint layout: default to the first student of this family
        a.layout_ref = next((s["path"] for s in all_students(c) if s.get("family") == a.family and s["path"] != base
                             and not s.get("weights_only")), None)
        print("layout-ref:", a.layout_ref)
    if a.layout_ref:
        hc = os.environ.get("HF_HUB_CACHE") or os.path.join(os.environ.get("HF_HOME", os.path.expanduser("~/.cache/huggingface")), "hub")
        cs.cd.RESOLVE.update(hub_caches=[hc, os.path.expanduser("~/hf-cache")])
        try:
          idx = cs.cd.ModelIndex(cs.cd.resolve_dir(a.layout_ref, download=False) if not os.path.isdir(a.layout_ref) else a.layout_ref)
          ref_shapes = {n: v["shape"] for n, v in idx.t.items()}
          if idx.n_layers != n_layers: print(f"WARNING n_layers param={n_layers} layout-ref={idx.n_layers}"); n_layers = idx.n_layers
        except Exception as e:
          print(f"WARNING layout-ref {a.layout_ref} unreadable ({e}); using HF param layout")
    sel = {}
    for name, ((L, rest), p) in elig.items():
        ttype = cs.tensor_type(rest)
        if L % a.layer_stride == 0 and any(ttype.endswith(m) for m in MODULES):
            norm = f"layers.{L}.{rest}"; p.requires_grad_(True); sel[name] = (norm, cs.group(norm, n_layers, a.depth_bins), p)
    if not sel: sys.exit("no o_proj/down_proj params matched; check parameter names")
    print(f"{a.family}: base={base} n_layers={n_layers} grad params={len(sel)} "
          f"({sum(p.numel() for *_, p in sel.values())/1e9:.2f}B) groups={sorted({g for _, g, _ in sel.values()})}", flush=True)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.train()  # dropout is 0 in these configs; train() needed for checkpointing
    dev = next(model.parameters()).device
    meta = dict(family=a.family, base=base, format=(style or "legacy"), reasoning=a.reasoning, n_layers=n_layers, layer_stride=a.layer_stride, dim=a.dim, seed=a.seed,
                depth_bins=a.depth_bins, version=cs.VERSION, n_per_cell={}, modules=MODULES)
    if out.exists():
        meta["n_per_cell"] = json.loads(str(np.load(out)["meta"])).get("n_per_cell", {})
    by_teacher = {}
    for t, cat in cells:
        t0 = time.time()
        rows = by_teacher.setdefault(t, read_jsonl(ROOT / f"data/teacher_outputs/{t}.jsonl"))
        rows = [r for r in rows if r["category"] == cat and r.get("response") and not r["response"].startswith("<<ERROR")][:a.n]
        for *_, p in sel.values(): p.grad = None
        used = 0
        for r in rows:
            if native_build:
                pids, cids = native_build(tok, r["prompt"], r.get("reasoning"), r["response"], a.max_completion_tokens, a.reasoning, style)
            else:
                pids, cids = build(tok, r["prompt"], r.get("reasoning", ""), r["response"], a.max_completion_tokens, think)
            if not cids: continue
            ids = (pids + cids)[-a.max_len:]; k = min(len(cids), len(ids) - 1)
            x = torch.tensor([ids], device=dev)
            labels = x.clone(); labels[:, :len(ids) - k] = -100
            loss = model(input_ids=x, labels=labels).loss  # mean NLL over completion tokens
            loss.backward(); used += 1
        sk = {}
        for norm, g, p in sel.values():
            if p.grad is None: continue
            grad = p.grad
            rs = ref_shapes.get(norm)
            if rs and tuple(grad.shape) != tuple(rs) and tuple(grad.shape[:-2]) + (grad.shape[-1], grad.shape[-2]) == tuple(rs):
                grad = grad.transpose(-1, -2)
            if g not in sk: sk[g] = torch.zeros(a.dim, dtype=torch.float64, device=grad.device)
            elif sk[g].device != grad.device: sk[g] = sk[g].to(grad.device)
            cs.countsketch_device(sk[g], grad.contiguous(), norm, a.seed)
        for g, v in sk.items(): have[f"{t}::{cat}::{g}"] = v.cpu().numpy().astype(np.float32)
        meta["n_per_cell"][f"{t}::{cat}"] = used
        tmp = str(out) + ".tmp.npz"; np.savez(tmp, meta=json.dumps(meta), **have); os.replace(tmp, out)
        print(f"  {t:9s} {cat:9s} n={used} {time.time()-t0:.0f}s", flush=True)
    print("wrote", out)

if __name__ == "__main__":
    main()
