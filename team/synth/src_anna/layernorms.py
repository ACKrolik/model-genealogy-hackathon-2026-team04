"""Weight-space fingerprint of each checkpoint ALONE (ORION): per-tensor squared Frobenius norms, streamed from
safetensors on CPU. No other model is loaded, so the fingerprint is isolation-eligible (Henry 13:52/14:04). The pair
comparison mode (--compare) DOES compare students and is a diagnostic only (leaderboard track, not the in-isolation one).
Lead: 'Who Built This Model?' (arXiv 2608.07786), per-layer norm profiles as a lineage fingerprint.

  python layernorms.py --students 5ea7dcfd 397bf05a ... | --all  [--local-dir NAME=DIR] [--out ../outputs/layernorms]
      -> ../outputs/layernorms/<student>.parquet  long: student, tensor, layer, module, dtype, numel, fro2, rms
  python layernorms.py --table   [--out ...]     -> ../outputs/layernorms_profile.csv  (wide: student x module@layer, value=rms)
                                                  + ../outputs/layernorms_features.csv (per-student summary features)
  python layernorms.py --compare d3b3835d:379dbc2a 7713b7e2:bf24beec 9c7723b2:7d6c3686   (profile correlation per pair)

rms = sqrt(fro2 / numel) makes tensors of different shapes comparable. Non-float tensors (e.g. MXFP4 '*_blocks' uint8,
'*_scales') are recorded with fro2 = NaN and flagged in the dtype column; they are not dequantised.
Runs with only torch + safetensors + pandas (+ huggingface_hub to find cached snapshots); no GPU, no model class."""
import argparse, os, pathlib, re, sys, time

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
CACHE_DIRS = [None, "/var/cache/genealogy-hackathon/hub", os.path.expanduser("~/hf-cache"), os.path.expanduser("~/hf-cache/hub")]
LAYER = re.compile(r"(?:^|\.)(?:layers|h|blocks)\.(\d+)\.")


def module_of(name):
    """'model.language_model.layers.12.self_attn.o_proj.weight' -> 'self_attn.o_proj.weight';
    non-layer tensors keep their tail ('embed_tokens.weight', 'lm_head.weight', 'norm.weight')."""
    m = LAYER.search(name)
    if m:
        return name[m.end():]
    parts = name.split(".")
    return ".".join(parts[-2:]) if len(parts) >= 2 else name


def snapshot_dir(repo, revision=None):
    """Local dir holding the repo's *.safetensors: a plain dir, or the HF cache snapshot (offline) across cache dirs."""
    p = pathlib.Path(repo)
    if p.is_dir():
        return p
    # Operator: the read-only node cache lacks refs/main. Resolve real snapshot dirs directly.
    for cache in [d for d in CACHE_DIRS if d and os.path.isdir(d)]:
        snaps = pathlib.Path(cache) / ('models--' + repo.replace('/', '--')) / 'snapshots'
        ds = sorted(snaps.glob('*')) if snaps.exists() else []
        exact = [d for d in ds if d.name == revision] if revision else []
        for d in exact + [d for d in ds if d not in exact]:
            if any(d.glob('*.safetensors')): return d
    from huggingface_hub import snapshot_download
    err = None
    for cache in [d for d in CACHE_DIRS if d is None or os.path.isdir(d)]:
        for rev in dict.fromkeys([revision, None]):
            try:
                return pathlib.Path(snapshot_download(repo, revision=rev, cache_dir=cache, local_files_only=True,
                                                      allow_patterns=["*.safetensors", "*.json"]))
            except Exception as e:  # noqa: BLE001
                err = err or e
    raise FileNotFoundError(f"{repo}: no cached snapshot ({type(err).__name__}: {str(err)[:200]})")


def norms_of_dir(d, student, chunk=1 << 26):
    """Stream every tensor of every *.safetensors in d; fro2 accumulated in float64 over flat chunks (bounded RAM)."""
    import torch
    from safetensors import safe_open
    files = sorted(pathlib.Path(d).glob("*.safetensors"))
    if not files:
        raise FileNotFoundError(f"no *.safetensors in {d}")
    rows = []
    for f in files:
        with safe_open(str(f), framework="pt", device="cpu") as fh:
            for name in fh.keys():
                t = fh.get_tensor(name)
                m = LAYER.search(name)
                row = dict(student=student, tensor=name, layer=int(m.group(1)) if m else -1, module=module_of(name),
                           dtype=str(t.dtype).replace("torch.", ""), numel=t.numel(), shape="x".join(map(str, t.shape)))
                if t.is_floating_point():
                    flat, acc = t.reshape(-1), 0.0
                    for i in range(0, flat.numel(), chunk):
                        acc += float(flat[i:i + chunk].double().pow(2).sum())
                    row["fro2"] = acc
                    row["rms"] = (acc / max(1, t.numel())) ** 0.5
                else:
                    row["fro2"] = row["rms"] = float("nan")
                rows.append(row)
                del t
    return rows


def resolve(names, use_all, local):
    """name -> (path or dir, revision) using config.yaml via NOVA's common.py when available; else names are paths."""
    out = {}
    try:
        from common import cfg, all_students, model_path
        c = cfg(); studs = {s["name"]: s for s in all_students(c)}
        if use_all:
            names = list(studs)
        for n in names:
            if n in local:
                out[n] = (local[n], None)
            elif n in studs:
                out[n] = (model_path(c, studs[n]), studs[n].get("revision"))
            else:
                out[pathlib.Path(n).name] = (n, None)
    except ImportError:
        if use_all:
            raise SystemExit("--all needs common.py (run from lineage/src)")
        for n in names:
            out[pathlib.Path(n).name] = (local.get(n, n), None)
    return out


def run(a):
    import pandas as pd
    out = pathlib.Path(a.out); out.mkdir(parents=True, exist_ok=True)
    local = dict(o.split("=", 1) for o in (a.local_dir or []))
    for name, (path, rev) in resolve(a.students, a.all, local).items():
        shard = out / f"{name}.parquet"
        if shard.exists() and not a.redo:
            print(f"skip {name}: {shard} exists"); continue
        t0 = time.time()
        try:
            rows = norms_of_dir(snapshot_dir(path, rev), name)
        except Exception as e:  # noqa: BLE001
            print(f"FAILED {name}: {type(e).__name__}: {str(e)[:300]}", flush=True)
            with open(out / "FAILED.txt", "a") as f:
                f.write(f"{name}\t{type(e).__name__}: {str(e)[:200]}\n")
            continue
        df = pd.DataFrame(rows); tmp = shard.with_suffix(".tmp"); df.to_parquet(tmp); tmp.replace(shard)
        nf = int(df.fro2.isna().sum())
        print(f"{name}: {len(df)} tensors, {df.numel.sum()/1e9:.2f}B params, {time.time()-t0:.0f}s"
              + (f", {nf} non-float tensors skipped" if nf else "") + f" -> {shard}", flush=True)


def load(out):
    import pandas as pd
    fs = sorted(pathlib.Path(out).glob("*.parquet"))
    if not fs:
        sys.exit(f"no shards in {out}")
    return pd.concat([pd.read_parquet(f) for f in fs], ignore_index=True)


def table(a):
    """Wide profile (rms per module@layer) + per-student summary features. Summary features are computed from each
    student alone: per module type, the mean and the linear slope over depth of log(rms), and the global log-rms."""
    import numpy as np, pandas as pd
    D = load(a.out).dropna(subset=["rms"])
    D["key"] = D.module + "@" + D.layer.astype(str)
    W = D.pivot_table(index="student", columns="key", values="rms")
    prof = pathlib.Path(a.out).parent / "layernorms_profile.csv"; W.to_csv(prof)
    feats = []
    for s, G in D[D.layer >= 0].groupby("student"):
        row = dict(student=s, n_layers=int(G.layer.max()) + 1, log_rms_all=float(np.log(G.rms).mean()))
        for mod, H in G.groupby("module"):
            x, y = H.layer.values.astype(float), np.log(H.rms.values)
            row[f"{mod}:logrms_mean"] = float(y.mean())
            row[f"{mod}:logrms_slope"] = float(np.polyfit(x, y, 1)[0]) if len(x) > 1 and np.ptp(x) > 0 else float("nan")
        feats.append(row)
    F = pd.DataFrame(feats); fp = pathlib.Path(a.out).parent / "layernorms_features.csv"; F.to_csv(fp, index=False)
    print(f"{W.shape[0]} students x {W.shape[1]} module@layer columns -> {prof}\nsummary features {F.shape} -> {fp}")


def compare(a):
    """Diagnostic (NOT isolation-eligible): for each pair, Pearson r of log-rms over shared module@layer keys, the
    max |log ratio|, and how many tensors are bit-identical in norm (fro2 equal to 1e-12 relative)."""
    import numpy as np
    D = load(a.out).dropna(subset=["rms"])
    D["key"] = D.module + "@" + D.layer.astype(str)
    P = D.pivot_table(index="key", columns="student", values="fro2", aggfunc="sum")
    print(f"{'pair':22s} {'shared':>7s} {'r(logrms)':>10s} {'max|dlog|':>10s} {'identical':>10s}")
    for pr in a.compare:
        x, y = pr.split(":")
        if x not in P or y not in P:
            print(f"{pr:22s} missing shard(s)"); continue
        Q = P[[x, y]].dropna(); lx, ly = np.log(Q[x]), np.log(Q[y])
        same = int((np.abs(Q[x] - Q[y]) <= 1e-12 * np.maximum(Q[x].abs(), 1)).sum())
        print(f"{pr:22s} {len(Q):7d} {np.corrcoef(lx, ly)[0,1]:10.6f} {np.abs(lx-ly).max():10.2e} {same:6d}/{len(Q)}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--students", nargs="*", default=[], help="config names, HF repo ids, or local dirs")
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--local-dir", action="append", metavar="NAME=DIR", help="e.g. weights-only 70B dirs from make_local_dir.py")
    ap.add_argument("--out", default="../outputs/layernorms")
    ap.add_argument("--redo", action="store_true")
    ap.add_argument("--table", action="store_true")
    ap.add_argument("--compare", nargs="*", metavar="A:B")
    a = ap.parse_args()
    if a.table:
        return table(a)
    if a.compare:
        return compare(a)
    if not (a.students or a.all):
        ap.error("give --students ..., --all, --table or --compare")
    run(a)


if __name__ == "__main__":
    main()
