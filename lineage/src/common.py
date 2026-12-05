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
            if s["path"] in base_paths or (b and str(b).startswith("TODO")): b = None
            out.append({**s, "split": split, "base": b})
    name_of = {s["path"]: s["name"] for s in out}
    for s in out:  # a base that is itself a listed student is referred to by its student name
        if s["base"] in name_of: s["base"] = name_of[s["base"]]
    return out

def cached_snapshot(repo, revision=None):
    """Local snapshot dir of `repo` in the (read-only) HF hub cache: the pinned revision if cached, else the only
    cached snapshot (organizers cached some public students at other revisions than the starter pins)."""
    hubs = [os.environ.get("HF_HUB_CACHE"), os.path.expanduser("~/hf-cache/hub"), os.path.expanduser("~/hf-cache")]
    for hub in filter(None, hubs):
        root = pathlib.Path(hub) / ("models--" + str(repo).replace("/", "--")) / "snapshots"
        if revision and (root / revision).exists():
            return str(root / revision)
        snaps = sorted(root.glob("*")) if root.exists() else []
        if len(snaps) == 1:
            if revision:
                print(f"note: {repo} pinned {revision[:8]} not cached, using snapshot {snaps[0].name[:8]}", flush=True)
            return str(snaps[0])
    return None

def model_path(c, m):
    if m.get("local_path") and pathlib.Path(m["local_path"]).exists():  # e.g. weights-only students (weights_only.py)
        return m["local_path"]
    p = m.get("path") or m.get("hf")
    snap = cached_snapshot(p, m.get("revision"))
    if snap:
        return snap
    local = pathlib.Path(c.get("models_root") or "/nonexistent") / p
    return str(local) if local.exists() else p
