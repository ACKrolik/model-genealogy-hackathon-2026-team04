#!/usr/bin/env python3
"""Cohort Delta Genealogy (CPU only).

Students distilled from the same teacher x capability data should move away from their shared base in aligned
directions. For every student we stream safetensors shard by shard, take delta = student - base for transformer-layer
projection matrices, CountSketch each delta into a fixed-size vector per (tensor type, depth bin) group, and cache it.
Then, within each family: pairwise cosine (raw and family-mean-centered), hierarchical clustering + dendrogram, and
kNN label propagation from public students (answer key) to private students.

Sketches are linear, so centering in sketch space == sketching (delta - mean delta). For families with no usable base
(TODO base, or tensors whose base shape differs) we sketch raw weights instead; after family-mean centering they are
equivalent to deltas against the (unknown) common base.

Outputs (in --out):
  sketches/<name>__<ref>__<params>.npz   per-student cache (reruns are incremental)
  tensor_stats.csv                       per-tensor ||delta||, ||base||, relative norm, frac changed
  family_inference.csv                   config family vs header-inferred family per student
  sim_<family>.csv                       overall pairwise cosine matrix (the one used for propagation)
  sim_long.csv                           all pairs x groups, raw and centered cosine
  dendrogram_<family>.png
  cohort_predictions.json                {repo_id: {cap: {teacher: p}}} for private students
  cohort_predictions_public_loo.json     same for public students, leave-one-out (for validation / stacking)
  cohort_features.parquet / .csv         student, repo_id, split, family, teacher, category, cohort_p, nn_sim, nn_id
"""
import argparse, glob, json, os, pathlib, re, sys, time, zlib
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
import yaml

VERSION = "v2"  # v2: MXFP4 experts presented in dense [E, in, out] layout (square down_proj fix)
P_HASH = (1 << 31) - 1  # Mersenne prime for universal hashing
EXCLUDE_SUBSTR = ("vision", "visual", "audio", "multi_modal", "mm_projector", "embed", "lm_head", "norm", "router",
                  "rotary", "pos_emb")
LAYER_RE = re.compile(r"(?:^|\.)layers\.(\d+)\.(.+)$")
CATS_DEFAULT = ["reasoning", "math", "IF", "agentic"]
FP4_LUT = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0]


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


# ----------------------------------------------------------------------------------------------------------------
# Model index: logical eligible tensors (normalized name -> how to load), shapes from headers only.
# ----------------------------------------------------------------------------------------------------------------
def eligible_key(k):
    kl = k.lower()
    if any(s in kl for s in EXCLUDE_SUBSTR):
        return None
    if kl.endswith(".bias") or kl.endswith("_bias") or kl.endswith("_scales"):
        return None
    m = LAYER_RE.search(k)
    if not m:
        return None
    layer, rest = int(m.group(1)), m.group(2)
    if rest.endswith("_blocks"):
        rest = rest[: -len("_blocks")]  # MXFP4 packed (gpt-oss original release)
    return layer, rest


def tensor_type(rest):
    t = re.sub(r"\.weight$", "", rest)
    t = re.sub(r"\.\d+\.", ".E.", t)  # per-expert modules pool into one type
    return t


class ModelIndex:
    def __init__(self, d):
        from safetensors import safe_open
        self.dir = str(d)
        self.files = sorted(glob.glob(os.path.join(self.dir, "*.safetensors")))
        if not self.files:
            raise FileNotFoundError(f"no *.safetensors in {d}")
        self.t = {}  # norm -> dict(file, key, kind, shape, layer, type)
        self.n_layers = 0
        for f in self.files:
            with safe_open(f, "pt") as sf:
                keys = list(sf.keys())
                kset = set(keys)
                for k in keys:
                    e = eligible_key(k)
                    if e is None:
                        continue
                    layer, rest = e
                    shape = list(sf.get_slice(k).get_shape())
                    kind = "plain"
                    if k.endswith("_blocks"):
                        sk = k[: -len("_blocks")] + "_scales"
                        if sk not in kset:
                            continue
                        kind = "mxfp4"
                        # packed [E, out, G, 16] -> dequant [E, out, in=G*32] -> transposed to the dense HF layout
                        # [E, in, out] that bf16 gpt-oss checkpoints (students) use. Decided by FORMAT, not by
                        # shape matching, so square experts (down_proj 2880x2880) are transposed too.
                        shape = shape[:-3] + [shape[-2] * shape[-1] * 2, shape[-3]]
                    if len(shape) not in (2, 3):
                        continue
                    norm = f"layers.{layer}.{rest}"
                    if norm in self.t:
                        continue
                    self.t[norm] = dict(file=f, key=k, kind=kind, shape=tuple(shape), layer=layer,
                                        type=tensor_type(rest))
                    self.n_layers = max(self.n_layers, layer + 1)
        self._h = {}

    def signature(self):
        return {n: v["shape"] for n, v in self.t.items()}

    def handle(self, f):
        from safetensors import safe_open
        if f not in self._h:
            self._h[f] = safe_open(f, "pt")
        return self._h[f]

    def load(self, norm):
        """float32 tensor in dense student layout (MXFP4 experts dequantized and transposed to [E, in, out])."""
        import torch
        v = self.t[norm]
        h = self.handle(v["file"])
        if v["kind"] == "plain":
            return h.get_tensor(v["key"]).to(torch.float32)
        blocks = h.get_tensor(v["key"])
        scales = h.get_tensor(v["key"][: -len("_blocks")] + "_scales").to(torch.int32) - 127
        lut = torch.tensor(FP4_LUT, dtype=torch.float32)
        lo, hi = (blocks & 0x0F).long(), (blocks >> 4).long()
        vals = torch.stack([lut[lo], lut[hi]], dim=-1).reshape(*blocks.shape[:-1], blocks.shape[-1] * 2)
        vals = torch.ldexp(vals, scales.unsqueeze(-1))
        return vals.reshape(*blocks.shape[:-2], -1).transpose(-1, -2).contiguous()


def match_score(sig_s, sig_ref):
    if not sig_s:
        return 0.0
    return sum(1 for n, s in sig_s.items() if sig_ref.get(n) == s) / len(sig_s)


# ----------------------------------------------------------------------------------------------------------------
# CountSketch
# ----------------------------------------------------------------------------------------------------------------
def normalize_name(key):
    """'model.language_model.layers.12.self_attn.q_proj.weight' -> 'layers.12.self_attn.q_proj.weight'.
    MXFP4 '..._blocks' suffix is dropped. Returns None if the tensor is not eligible (see eligible_key)."""
    e = eligible_key(key)
    return None if e is None else f"layers.{e[0]}.{e[1]}"


def group_of(norm, n_layers, depth_bins=4, mode="delta"):
    """Sketch group of a normalized name: '<tensor type>|d<depth bin>' (+'|raw' when no base tensor was subtracted).
    tensor type = name after 'layers.N.' minus '.weight', per-expert indices '.k.' -> '.E.'.
    depth bin = layer * depth_bins // n_layers."""
    m = re.match(r"layers\.(\d+)\.(.+)$", norm)
    layer, rest = int(m.group(1)), m.group(2)
    g = f"{tensor_type(rest)}|d{min(depth_bins - 1, layer * depth_bins // max(n_layers, 1))}"
    return g if mode == "delta" else g + "|raw"


def hash_params(norm, seed):
    rng = np.random.default_rng((zlib.crc32(norm.encode()) ^ (seed * 2654435761)) & 0xFFFFFFFF)
    return [int(x) for x in rng.integers(1, P_HASH, size=4)]


def countsketch_into(sk, x, norm, seed, chunk=1 << 24):
    """sk: float64 torch [D]; x: tensor (any shape, any float dtype). Adds CountSketch(x.flatten()) into sk.
    Element i (row-major flat index) goes to bucket ((a*i+b) mod p) mod D with sign 1-2*(((a2*i+b2) mod p) & 1),
    p = 2^31-1, (a,b,a2,b2) = default_rng(crc32(norm) ^ (seed*2654435761) & 0xFFFFFFFF).integers(1,p,4)."""
    import torch
    D = sk.numel()
    a, b, a2, b2 = hash_params(norm, seed)
    flat = x.reshape(-1)
    n = flat.numel()
    for s in range(0, n, chunk):
        e = min(n, s + chunk)
        idx = torch.arange(s, e, dtype=torch.int64)
        bucket = ((idx * a + b) % P_HASH) % D
        sign = (((idx * a2 + b2) % P_HASH) & 1).to(torch.float32) * 2 - 1
        sk.index_add_(0, bucket, (flat[s:e].to(torch.float32) * sign).to(torch.float64))


def sketch_tensor(name, t, dim=1 << 15, seed=1234):
    """PUBLIC API (shared with GDA gradient sketches). Deterministic CountSketch of one tensor -> float64 [dim].
    name: raw checkpoint key or normalized name; it is normalized with normalize_name() (prefix before 'layers.N.'
    stripped), so the projection depends only on (normalized name, flat row-major index, dim, seed). Linear:
    sketch(a) - sketch(b) == sketch(a - b). Tensors must be in the student checkpoint's layout/shape.
    Per-student sketches are sums of sketch_tensor over all eligible tensors in the same group (group_of)."""
    import torch
    norm = normalize_name(name) or name
    x = torch.as_tensor(np.asarray(t) if not isinstance(t, torch.Tensor) else t).detach().cpu()
    sk = torch.zeros(dim, dtype=torch.float64)
    countsketch_into(sk, x, norm, seed)
    return sk.numpy()


# ----------------------------------------------------------------------------------------------------------------
# Config / students / paths
# ----------------------------------------------------------------------------------------------------------------
def load_cfg(p):
    with open(p) as f:
        return yaml.safe_load(f)


def all_students(c):
    out = []
    base_paths = set((c.get("bases") or {}).values())
    for split in ("public", "private"):
        for s in (c.get("students") or {}).get(split) or []:
            out.append({**s, "split": split, "is_base": s["path"] in base_paths})
    return out


def usable_base(b):
    return bool(b) and not str(b).startswith("TODO")


DROPPED_TEACHERS = {"llama405"}  # removed from the official roster 11:14 PT


def get_teachers(c):
    try:
        from genealogy.models import CHALLENGE_TEACHER_NAMES
        ts = list(CHALLENGE_TEACHER_NAMES)
    except Exception:
        ts = list(c.get("teacher_codenames") or [])
    return [t for t in ts if t not in DROPPED_TEACHERS]


def pinned_revision(path):
    """Revision pinned by the official starter (genealogy.models.STUDENT_MODELS[id].revision), if importable."""
    try:
        from genealogy.models import STUDENT_MODELS
    except Exception:
        return None
    for k in (path, path.split("/")[-1], path.split("/")[-1][:8]):
        try:
            m = STUDENT_MODELS[k]
        except Exception:
            continue
        r = getattr(m, "revision", None) or (m.get("revision") if isinstance(m, dict) else None)
        if r:
            return r
    return None


def hub_snapshot(cache, repo, rev=None):
    """<cache>/models--org--name/snapshots/<rev>/ : pinned rev if present, else the single snapshot present
    (most recently modified one, with a warning, if several)."""
    snaps = pathlib.Path(cache).expanduser() / ("models--" + repo.replace("/", "--")) / "snapshots"
    if not snaps.is_dir():
        return None
    cands = [d for d in snaps.iterdir() if d.is_dir() and glob.glob(str(d / "*.safetensors"))]
    if not cands:
        return None
    if rev and (snaps / rev).is_dir() and glob.glob(str(snaps / rev / "*.safetensors")):
        return str(snaps / rev)
    if len(cands) > 1:
        cands.sort(key=lambda d: d.stat().st_mtime, reverse=True)
        log(f"WARN {repo}: {len(cands)} snapshots in {cache}, pin {rev} absent; using {cands[0].name}")
    return str(cands[0])


RESOLVE = dict(models_root=None, hub_caches=[], download=False)


def resolve_dir(path, models_root=None, download=None):
    """Order: local path / models_root/<repo> / each --hub-caches snapshot / (only with --allow-download) download."""
    models_root = models_root if models_root is not None else RESOLVE["models_root"]
    download = RESOLVE["download"] if download is None else download
    for cand in [pathlib.Path(path).expanduser()] + ([pathlib.Path(models_root) / path] if models_root else []):
        if cand.is_dir() and glob.glob(str(cand / "*.safetensors")):
            return str(cand)
    rev = pinned_revision(path)
    for hc in RESOLVE["hub_caches"]:
        d = hub_snapshot(hc, path, rev)
        if d:
            return d
    if not download or os.environ.get("HF_HUB_OFFLINE") == "1":
        raise FileNotFoundError(f"{path}: not found in models_root={models_root} or hub caches {RESOLVE['hub_caches']}")
    from huggingface_hub import snapshot_download
    return snapshot_download(path, revision=rev, allow_patterns=["*.safetensors", "*.json"])


def params_tag(a):
    return f"d{a.dim}_s{a.seed}_b{a.depth_bins}_{VERSION}"


def find_cache(sk_dir, name, a):
    hits = sorted(glob.glob(str(sk_dir / f"{name}__*__{params_tag(a)}.npz")))
    return hits[0] if hits else None


# ----------------------------------------------------------------------------------------------------------------
# Worker: sketch one student
# ----------------------------------------------------------------------------------------------------------------
def sketch_student(job):
    import torch
    torch.set_num_threads(job["threads"])
    a = argparse.Namespace(**job["args"])
    name, out_dir = job["name"], pathlib.Path(job["out"])
    sk_dir = out_dir / "sketches"
    hit = find_cache(sk_dir, name, a)
    if hit:
        return dict(name=name, cache=hit, cached=True)
    t0 = time.time()
    RESOLVE.update(job["resolve"])
    d = resolve_dir(job["path"])
    S = ModelIndex(d)
    sig = S.signature()
    # family: config, or inferred by header match against each family's reference signature
    scores = {f: match_score(sig, r["sig"]) for f, r in job["refs"].items()}
    fam = job["family"]
    inferred = max(scores, key=scores.get) if scores else None
    if inferred is not None and scores[inferred] < 0.5:
        inferred = None
    tied = [f for f, v in scores.items() if inferred and v >= scores[inferred] - 0.01 and job["refs"][f].get("base_dir")]
    if len(tied) > 1:  # same architecture/shapes: break tie by weight distance to each base on sampled tensors
        dist = {}
        for f in tied:
            B0 = ModelIndex(job["refs"][f]["base_dir"])
            sh = sorted(n for n in S.t if n in B0.t and B0.t[n]["shape"] == S.t[n]["shape"])
            pick = sh[:: max(1, len(sh) // 6)][:6]
            num = sum(float((S.load(n) - B0.load(n)).norm()) ** 2 for n in pick)
            den = sum(float(B0.load(n).norm()) ** 2 for n in pick)
            dist[f] = (num / den) ** 0.5 if den else float("inf")
        inferred = min(dist, key=dist.get)
        scores = {**scores, **{f"{f}_reldist": v for f, v in dist.items()}}
    if fam in (None, "unknown", ""):
        fam = inferred or "unknown"
    ref = job["refs"].get(fam)
    B = None
    if ref and ref.get("base_dir") and ref.get("base_name") != name:
        B = ModelIndex(ref["base_dir"])
    ref_name = ref["base_name"] if B is not None else "none"
    D, nb = a.dim, a.depth_bins
    nl = max(S.n_layers, 1)
    sk, stats = {}, []
    n_delta = n_raw = 0
    for f in S.files:  # shard by shard
        for norm in [n for n, v in S.t.items() if v["file"] == f]:
            v = S.t[norm]
            x = S.load(norm)
            base_norm = float("nan")
            mode = "raw"
            # exact shape match only: layout is fixed by format in ModelIndex.load, never guessed from shapes
            # (a shape-based transpose cannot detect square matrices). Mismatches are sketched raw (|raw groups).
            if B is not None and norm in B.t and B.t[norm]["shape"] == v["shape"]:
                bx = B.load(norm)
                assert tuple(bx.shape) == tuple(x.shape), (norm, bx.shape, x.shape)
                base_norm = float(bx.norm())
                x = x - bx
                del bx
                mode = "delta"
            g = group_of(norm, nl, nb, mode)
            if g not in sk:
                sk[g] = torch.zeros(D, dtype=torch.float64)
            countsketch_into(sk[g], x, norm, a.seed)
            xn = float(x.norm())
            stats.append(dict(student=name, tensor=norm, group=g, mode=mode, numel=x.numel(), norm=xn,
                              base_norm=base_norm, rel=xn / base_norm if base_norm and base_norm == base_norm else float("nan"),
                              frac_changed=float((x != 0).float().mean()) if mode == "delta" else float("nan")))
            n_delta += mode == "delta"
            n_raw += mode == "raw"
            del x
        S._h.clear()
    meta = dict(name=name, family=fam, config_family=job["family"], inferred_family=inferred, match_scores=scores,
                ref=ref_name, n_delta=n_delta, n_raw=n_raw, n_layers=S.n_layers, dir=d, secs=round(time.time() - t0, 1))
    sk_dir.mkdir(parents=True, exist_ok=True)
    fn = sk_dir / f"{name}__{ref_name.replace('/', '_')}__{params_tag(a)}.npz"
    tmp = str(fn) + ".tmp.npz"
    np.savez(tmp, meta=json.dumps(meta), stats=json.dumps(stats),
             **{"g::" + k: v.numpy().astype(np.float32) for k, v in sk.items()})
    os.replace(tmp, fn)
    return dict(name=name, cache=str(fn), cached=False, secs=meta["secs"], family=fam, n_delta=n_delta, n_raw=n_raw)


def read_cache(fn):
    z = np.load(fn, allow_pickle=False)
    meta = json.loads(str(z["meta"]))
    stats = json.loads(str(z["stats"]))
    sk = {k[3:]: z[k].astype(np.float64) for k in z.files if k.startswith("g::")}
    return meta, stats, sk


# ----------------------------------------------------------------------------------------------------------------
# Analysis
# ----------------------------------------------------------------------------------------------------------------
def cosmat(X):
    n = np.linalg.norm(X, axis=1, keepdims=True)
    n[n == 0] = 1
    Y = X / n
    return Y @ Y.T


def build_vectors(sks, groups, center, group_norm):
    """sks: list of {group: vec}. Returns [n, len(groups)*D]."""
    blocks = []
    for g in groups:
        M = np.stack([s[g] for s in sks])
        if center:
            M = M - M.mean(0, keepdims=True)
        if group_norm:
            nrm = np.linalg.norm(M, axis=1, keepdims=True)
            nrm[nrm == 0] = 1
            M = M / nrm
        blocks.append(M)
    return np.concatenate(blocks, axis=1)


def label_str(gt, cats):
    parts = []
    for c in cats:
        ts = [t for t, v in (gt.get(c) or {}).items() if v]
        parts.append(f"{c[:1].upper() if c != 'IF' else 'IF'}:{'+'.join(ts) if ts else '-'}")
    return " ".join(parts)


def propagate(sims, labels, teachers, cats, temp):
    """sims: {pub_name: sim}; labels: {pub_name: ground_truth}. Returns ({cap:{t:p}}, nn_name, nn_sim)."""
    names = list(sims)
    s = np.array([sims[n] for n in names])
    w = np.exp((s - s.max()) / temp)
    w /= w.sum()
    pred = {c: {t: float(sum(w[i] * float((labels[n].get(c) or {}).get(t, 0)) for i, n in enumerate(names)))
                for t in teachers} for c in cats}
    j = int(np.argmax(s))
    return pred, names[j], float(s[j])


def selfcheck(st, fam_of, out, thresh=0.5):
    """Distilled students should sit close to their base: rel = ||delta||/||base|| << 1. A median rel > thresh per
    family or per (family, tensor type) means a wrong base or a layout mismatch (e.g. untransposed experts)."""
    if st.empty or "mode" not in st.columns or not (st["mode"] == "delta").any():
        return
    d = st[st["mode"] == "delta"].copy()
    d["family"] = d["student"].map(fam_of)
    d["type"] = d["group"].str.split("|").str[0]
    d["n2"], d["b2"] = d["norm"] ** 2, d["base_norm"] ** 2
    per_s = d.groupby(["family", "student"])[["n2", "b2"]].sum()
    per_s["rel"] = (per_s["n2"] / per_s["b2"]) ** 0.5
    fam_med = per_s.groupby("family")["rel"].median()
    type_med = d.groupby(["family", "type"])["rel"].median()
    rows = [dict(level="family", family=f, type="ALL", median_rel=v) for f, v in fam_med.items()]
    rows += [dict(level="type", family=f, type=t, median_rel=v) for (f, t), v in type_med.items()]
    import pandas as pd
    pd.DataFrame(rows).to_csv(out / "selfcheck.csv", index=False)
    log("SELF-CHECK median ||delta||/||base|| per family:\n" + fam_med.round(4).to_string())
    bad = [r for r in rows if r["median_rel"] > thresh]
    for r in bad:
        log("!" * 100)
        log(f"!!! SELF-CHECK FAILED: family={r['family']} type={r['type']} median rel={r['median_rel']:.3f} > {thresh}. "
            "Wrong base or layout mismatch (e.g. untransposed experts); delta cosines for this family are NOT trustworthy.")
        log("!" * 100)
    if not bad:
        log(f"self-check OK: all family / tensor-type median rel <= {thresh}")


def analyze(a, c, studs, caches, out):
    import pandas as pd
    key = json.load(open(a.key)) if a.key and os.path.exists(a.key) else {}
    teachers = get_teachers(c)
    cats = c.get("categories") or CATS_DEFAULT
    by_name = {s["name"]: s for s in studs}
    data = {}
    all_stats, fam_rows = [], []
    for name, fn in caches.items():
        meta, stats, sk = read_cache(fn)
        data[name] = (meta, sk)
        all_stats += stats
        fam_rows.append(dict(student=name, config_family=by_name[name].get("family"), family=meta["family"],
                             inferred_family=meta["inferred_family"], ref=meta["ref"], n_delta=meta["n_delta"],
                             n_raw=meta["n_raw"], n_layers=meta["n_layers"],
                             **{f"match_{k}": round(v, 3) for k, v in meta["match_scores"].items()}))
    st = pd.DataFrame(all_stats)
    st.to_csv(out / "tensor_stats.csv", index=False)
    selfcheck(st, {n: m["family"] for n, (m, _) in data.items()}, out)
    fdf = pd.DataFrame(fam_rows)
    fdf.to_csv(out / "family_inference.csv", index=False)
    log("family assignment:\n" + fdf[["student", "config_family", "family", "inferred_family", "ref", "n_delta", "n_raw"]].to_string(index=False))

    preds, preds_loo, feats, long_rows = {}, {}, [], []
    for fam in sorted(set(m["family"] for m, _ in data.values())):
        members = sorted(n for n, (m, _) in data.items() if m["family"] == fam)
        if len(members) < 2:
            log(f"[{fam}] only {members}; skipping")
            continue
        sks = [data[n][1] for n in members]
        groups = sorted(set.intersection(*[set(s) for s in sks]))
        dgroups = [g for g in groups if not g.endswith("|raw")]
        center = a.sim == "centered" or (a.sim == "auto" and (len(members) >= 3 or not dgroups))
        use_groups = groups if center else dgroups
        if not use_groups:
            log(f"[{fam}] no shared groups; skipping")
            continue
        X = build_vectors(sks, use_groups, center, group_norm=True)
        Sm = cosmat(X)
        # long table: per group raw + centered
        per_g = {}
        for g in groups:
            M = np.stack([s[g] for s in sks])
            per_g[g] = (cosmat(M), cosmat(M - M.mean(0, keepdims=True)))
        for i in range(len(members)):
            for j in range(i + 1, len(members)):
                long_rows.append(dict(family=fam, a=members[i], b=members[j], group="ALL",
                                      cos=Sm[i, j], centered=center))
                for g, (R, C) in per_g.items():
                    long_rows.append(dict(family=fam, a=members[i], b=members[j], group=g, cos_raw=R[i, j], cos_centered=C[i, j]))
        pd.DataFrame(Sm, index=members, columns=members).to_csv(out / f"sim_{fam}.csv")
        log(f"[{fam}] n={len(members)} groups={len(use_groups)} centered={center}\n" +
            pd.DataFrame(Sm, index=members, columns=members).round(3).to_string())

        def gt_of(n):
            rid = by_name[n]["path"]
            return (key.get(rid) or {}).get("ground_truth")
        labelled = [n for n in members if gt_of(n) and any(v for cc in gt_of(n).values() for v in cc.values())]

        # dendrogram
        try:
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt
            from scipy.cluster.hierarchy import linkage, dendrogram
            from scipy.spatial.distance import squareform
            Dm = np.clip(1 - Sm, 0, 2)
            np.fill_diagonal(Dm, 0)
            Z = linkage(squareform((Dm + Dm.T) / 2, checks=False), method="average")
            labs = [f"{n} [{label_str(gt_of(n), cats)}]" if n in labelled else f"{n} ({by_name[n]['split']})" for n in members]
            fig, ax = plt.subplots(figsize=(10, 0.35 * len(members) + 1.5))
            dendrogram(Z, labels=labs, orientation="right", ax=ax, color_threshold=0)
            ax.set_xlabel("1 - cosine (" + ("family-centered " if center else "") + "delta sketch)")
            ax.set_title(f"Cohort delta dendrogram: {fam}")
            fig.tight_layout()
            fig.savefig(out / f"dendrogram_{fam}.png", dpi=120)
            plt.close(fig)
        except Exception as e:
            log(f"[{fam}] dendrogram failed: {e}")

        if not labelled:
            log(f"[{fam}] no labelled public students; no propagation")
            continue
        idx = {n: i for i, n in enumerate(members)}
        labels = {n: gt_of(n) for n in labelled}
        for n in members:
            pubs = [p for p in labelled if p != n]
            if not pubs:
                continue
            pred, nn, nns = propagate({p: Sm[idx[n], idx[p]] for p in pubs}, labels, teachers, cats, a.temp)
            split = by_name[n]["split"]
            (preds if split == "private" else preds_loo)[by_name[n]["path"]] = pred
            for cat in cats:
                for t in teachers:
                    feats.append(dict(student=n, repo_id=by_name[n]["path"], split=split, family=fam, teacher=t,
                                      category=cat, cohort_p=pred[cat][t], nn_sim=nns, nn_id=nn,
                                      n_public_ref=len(pubs)))

    pd.DataFrame(long_rows).to_csv(out / "sim_long.csv", index=False)
    json.dump(preds, open(out / "cohort_predictions.json", "w"), indent=1)
    json.dump(preds_loo, open(out / "cohort_predictions_public_loo.json", "w"), indent=1)
    fe = pd.DataFrame(feats)
    fe.to_csv(out / "cohort_features.csv", index=False)
    try:
        fe.to_parquet(out / "cohort_features.parquet", index=False)
    except Exception as e:
        log(f"parquet skipped ({e}); csv written")
    # LOO sanity on public students: does argmax teacher per cat match?
    hits = tot = 0
    for rid, pr in preds_loo.items():
        gt = key[rid]["ground_truth"]
        for cat in cats:
            truth = {t for t, v in (gt.get(cat) or {}).items() if v}
            if truth:
                tot += 1
                hits += max(pr[cat], key=pr[cat].get) in truth
    log(f"wrote {len(preds)} private predictions; public LOO top-1 per (student,cat): {hits}/{tot}")


# ----------------------------------------------------------------------------------------------------------------
def candidate_report(a, studs, out):
    """For each student x candidate base: ||student - cand|| / ||cand|| on a spread of shared, same-shape tensors."""
    import pandas as pd
    cands = {}
    for cb in a.candidate_bases:
        try:
            cands[cb] = ModelIndex(resolve_dir(cb))
        except Exception as e:
            log(f"candidate {cb} unavailable: {e}")
    rows = []
    for s in studs:
        try:
            S = ModelIndex(resolve_dir(s["path"]))
        except Exception as e:
            log(f"candidates: skip {s['name']}: {e}")
            continue
        for cb, B in cands.items():
            shared = sorted((n for n in S.t if n in B.t and B.t[n]["shape"] == S.t[n]["shape"]),
                            key=lambda n: (S.t[n]["layer"], n))
            r = dict(student=s["name"], family=s.get("family"), candidate=cb, n_shared=len(shared),
                     shape_match=match_score(S.signature(), B.signature()))
            if shared:
                pick = shared[:: max(1, len(shared) // a.n_sample_tensors)][: a.n_sample_tensors]
                num = den = 0.0
                for n in pick:
                    x, b = S.load(n), B.load(n)
                    num += float((x - b).norm()) ** 2
                    den += float(b.norm()) ** 2
                r.update(rel_dist=(num / den) ** 0.5 if den else float("nan"), n_sampled=len(pick))
            rows.append(r)
    df = pd.DataFrame(rows)
    df.to_csv(out / "candidate_bases.csv", index=False)
    if len(df) and "rel_dist" in df:
        best = df.dropna(subset=["rel_dist"]).sort_values("rel_dist").groupby("student").head(1)
        log("closest candidate base per student (rel_dist = ||s-c||/||c|| on sampled tensors):\n" +
            best[["student", "family", "candidate", "rel_dist", "shape_match"]].to_string(index=False))
        log("median rel_dist per (family, candidate):\n" +
            df.groupby(["family", "candidate"])["rel_dist"].median().to_string())


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--key", default=None, help="public key json (default: config answer_key, relative to config dir)")
    ap.add_argument("--models-root", default=None, help="weights at <models-root>/<repo path>; default config models_root")
    ap.add_argument("--hub-caches", nargs="*", default=[],
                    help="HF hub cache dirs (models--org--name/snapshots/<rev>/) searched in order")
    ap.add_argument("--allow-download", action="store_true",
                    help="fall back to snapshot_download (off by default; never on the node)")
    ap.add_argument("--candidate-bases", nargs="*", default=[],
                    help="repo ids/paths of candidate bases: report each student's relative distance to each "
                         "(sampled tensors) -> candidate_bases.csv, then exit unless --continue-after-candidates")
    ap.add_argument("--continue-after-candidates", action="store_true")
    ap.add_argument("--base-override", nargs="*", default=[], help="family=repo_or_path, overrides config bases")
    ap.add_argument("--n-sample-tensors", type=int, default=8)
    ap.add_argument("--families", default=None, help="comma list of families to process (config family names, or 'unknown')")
    ap.add_argument("--students", default=None, help="comma list of student names (8-hex prefixes) or repo paths")
    ap.add_argument("--workers", type=int, default=2, help="parallel students (each holds ~2 tensors in RAM)")
    ap.add_argument("--threads", type=int, default=0, help="torch threads per worker (0 = ncpu/workers)")
    ap.add_argument("--dim", type=int, default=1 << 15, help="sketch dim per (tensor type, depth bin) group")
    ap.add_argument("--depth-bins", type=int, default=4)
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--temp", type=float, default=0.05, help="softmax temperature over cosine for label propagation")
    ap.add_argument("--sim", choices=["auto", "raw", "centered"], default="auto",
                    help="auto: family-mean-centered if family has >=3 students or no base, else raw delta cosine")
    ap.add_argument("--out", default="outputs/cohort")
    ap.add_argument("--analyze-only", action="store_true", help="skip sketching; use whatever caches exist")
    a = ap.parse_args()

    c = load_cfg(a.config)
    cdir = pathlib.Path(a.config).resolve().parent
    if a.key is None and c.get("answer_key"):
        a.key = str(cdir / c["answer_key"])
    if a.models_root is None:
        mr = c.get("models_root")
        if mr and not os.path.isabs(mr):
            mr = str(cdir / mr)
        a.models_root = mr if mr and os.path.exists(mr) else None
    out = pathlib.Path(a.out)
    (out / "sketches").mkdir(parents=True, exist_ok=True)
    bases = dict(c.get("bases") or {})
    for kv in a.base_override:
        f, b = kv.split("=", 1)
        bases[f] = b
    RESOLVE.update(models_root=a.models_root, hub_caches=a.hub_caches, download=a.allow_download)

    studs = [s for s in all_students(c) if not s["is_base"]]
    fam_filter = set(a.families.split(",")) if a.families else None
    stu_filter = set(a.students.split(",")) if a.students else None
    if fam_filter:
        studs = [s for s in studs if s.get("family") in fam_filter or s.get("family") in (None, "unknown")]
    if stu_filter:
        studs = [s for s in studs if s["name"] in stu_filter or s["path"] in stu_filter]
    by_path = {s["path"]: s for s in all_students(c)}

    if a.candidate_bases:
        candidate_report(a, studs, out)
        if not a.continue_after_candidates:
            return
    caches = {}
    if not a.analyze_only:
        # reference signature per family: base headers if base usable, else first locally-available member
        refs = {}
        fams = sorted(set(bases) | {s.get("family") for s in all_students(c) if s.get("family") not in (None, "unknown")})
        if fam_filter and not any(s.get("family") in (None, "unknown") for s in studs):
            fams = [f for f in fams if f in fam_filter]
        for fam in fams:
            b = bases.get(fam)
            try:
                if usable_base(b):
                    bd = resolve_dir(b)
                    refs[fam] = dict(sig=ModelIndex(bd).signature(), base_dir=bd,
                                     base_name=by_path[b]["name"] if b in by_path else b)
                else:
                    for s in all_students(c):
                        if s.get("family") == fam:
                            try:
                                d = resolve_dir(s["path"], download=False)
                            except FileNotFoundError:
                                continue
                            refs[fam] = dict(sig=ModelIndex(d).signature(), base_dir=None, base_name=None)
                            break
                log(f"ref[{fam}]: base={refs.get(fam, {}).get('base_name')} tensors={len(refs.get(fam, {}).get('sig', {}))}")
            except Exception as e:
                log(f"ref[{fam}] unavailable: {e}")
        ncpu = os.cpu_count() or 4
        threads = a.threads or max(1, ncpu // max(1, a.workers))
        jobs = [dict(name=s["name"], path=s["path"], family=s.get("family"), refs=refs, out=str(out),
                     args=vars(a), threads=threads, resolve=dict(RESOLVE)) for s in studs]
        log(f"sketching {len(jobs)} students, workers={a.workers}, threads/worker={threads}")
        if a.workers <= 1:
            results = []
            for j in jobs:
                try:
                    results.append(sketch_student(j))
                    log("done", results[-1])
                except Exception as e:
                    log(f"FAILED {j['name']}: {type(e).__name__}: {e}")
        else:
            with ProcessPoolExecutor(a.workers) as ex:
                futs = {ex.submit(sketch_student, j): j["name"] for j in jobs}
                for f in as_completed(futs):
                    try:
                        log("done", f.result())
                    except Exception as e:
                        log(f"FAILED {futs[f]}: {type(e).__name__}: {e}")
    for s in studs:
        hit = find_cache(out / "sketches", s["name"], a)
        if hit:
            caches[s["name"]] = hit
    log(f"{len(caches)} cached sketches available")
    analyze(a, c, all_students(c), caches, out)


if __name__ == "__main__":
    main()
