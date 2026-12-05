import json, os, yaml, pathlib
ROOT = pathlib.Path(__file__).resolve().parents[1]

def cfg():
    with open(ROOT / "config.yaml") as f:
        return yaml.safe_load(f)

def read_jsonl(p):
    with open(p) as f:
        return [json.loads(l) for l in f if l.strip()]

def write_jsonl(p, rows):
    p = pathlib.Path(p); p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

def all_students(c):
    """Students with split and base filled in (base = bases[family] unless given; controls/bases get base None)."""
    out = []; bases = c.get("bases") or {}; base_paths = set(bases.values())
    for split in ("public", "private"):
        for s in c["students"].get(split) or []:
            b = s.get("base") or bases.get(s.get("family"))
            # A base/control has no base of its own; a placeholder "TODO..." base means "unknown" -> None
            # (the old line kept the TODO string for non-base students, so they tried to load a model named "TODO-...").
            if s["path"] in base_paths or (b and str(b).startswith("TODO")): b = None
            # str(): YAML reads all-digit names like 62760775 as ints, which breaks parquet + name lookups
            out.append({**s, "name": str(s["name"]), "split": split, "base": b})
    name_of = {s["path"]: s["name"] for s in out}
    for s in out:  # a base that is itself a listed student is referred to by its student name
        if s["base"] in name_of: s["base"] = name_of[s["base"]]
    return out

def model_path(c, m):
    p = m.get("path") or m.get("hf")
    local = pathlib.Path(c.get("models_root") or "/nonexistent") / p
    return str(local) if local.exists() else p

def teacher_names(c):
    """Teachers the evaluator accepts. The official starter is the authority (it dropped llama405 on 2026-12-05);
    fall back to config.yaml when the starter package isn't importable (e.g. on a laptop)."""
    try:
        from genealogy.models import CHALLENGE_TEACHER_NAMES
        return list(CHALLENGE_TEACHER_NAMES)
    except Exception:
        return [t for t in c["teacher_codenames"] if t != "llama405"]

def control_paths(c):
    """Untouched base checkpoints that also appear as students (ground truth: all zeros)."""
    bases = set((c.get("bases") or {}).values())
    return {s["path"] for sp in ("public", "private") for s in (c["students"].get(sp) or []) if s["path"] in bases}

# Node layout (11:25): students pre-cached read-only at /var/cache/genealogy-hackathon/hub (HF_HUB_OFFLINE=1);
# the 9 PUBLIC students' cached snapshot is NOT their pinned revision; bases live in ~/hf-cache.
CACHE_DIRS = [None, "/var/cache/genealogy-hackathon/hub", os.path.expanduser("~/hf-cache"),
              os.path.expanduser("~/hf-cache/hub")]

def local_snapshot(path, revision=None):
    """Directory of a cached snapshot of repo `path` (pinned revision if cached, else the newest one with a config
    or weights), or None."""
    for cache in [d for d in CACHE_DIRS if d and os.path.isdir(d)]:
        d = os.path.join(cache, "models--" + str(path).replace("/", "--"), "snapshots")
        if not os.path.isdir(d):
            continue
        snaps = sorted(os.listdir(d), key=lambda x: os.path.getmtime(os.path.join(d, x)))
        if revision in snaps:
            return os.path.join(d, revision)
        snaps = [x for x in snaps if os.path.exists(os.path.join(d, x, "config.json"))]
        if snaps:
            return os.path.join(d, snaps[-1])
    return None

def hf_load(loader, path, revision=None, **kw):
    """loader.from_pretrained with fallbacks: pinned revision -> cached snapshot (revision=None), across cache dirs.
    Raises the first error if nothing works (gated / not downloaded)."""
    snap = local_snapshot(path, revision)
    if snap:  # offline node: load the cached snapshot directory directly (public students: cached != pinned revision)
        return loader.from_pretrained(snap, **kw)
    first = None
    for cache in [d for d in CACHE_DIRS if d is None or os.path.isdir(d)]:
        for rev in dict.fromkeys([revision, None]):
            try:
                return loader.from_pretrained(path, revision=rev, cache_dir=cache, **kw)
            except Exception as e:  # noqa: BLE001 -- try the next combination
                first = first or e
                if not isinstance(e, OSError):  # a real failure (OOM, kernels, bad config), not "not in this cache":
                    raise                       # retrying other caches only hides it and reloads the weights
    raise first

def apply_base_overrides(c, overrides):
    """--base FAMILY=REPO (e.g. apertus1p5_text=swiss-ai/Apertus-v1.5-8B-base); edits c['bases'] in place."""
    for o in overrides or []:
        fam, _, repo = o.partition("=")
        if not repo:
            raise SystemExit(f"--base wants FAMILY=REPO, got {o!r}")
        c.setdefault("bases", {})[fam] = repo
    return c
