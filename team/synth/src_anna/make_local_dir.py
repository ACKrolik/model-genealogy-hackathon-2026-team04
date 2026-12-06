"""Build a loadable model dir for a weights-only student: the family base's config/tokenizer/generation files plus
the student's own *.safetensors (symlinked, no copy). Weights-only = weights without metadata (Henry, 12:02).

    python make_local_dir.py <student_repo_or_name> <base_repo_or_dir> <out_dir> [--revision REV]
    e.g. python make_local_dir.py fe289b95 google/gemma-4-12b-it /data/local/fe289b95
Then: python score_likelihood.py --local-dir fe289b95=/data/local/fe289b95 fe289b95
The base's model.safetensors.index.json is NOT copied, because the student's tensor names may differ. If the student ships
no index, one is written from the student's shard headers. Pick the base from cohort's family_inference.csv."""
import argparse, json, os, pathlib, struct, sys
from common import cfg, all_students, CACHE_DIRS

SKIP = {".gitattributes", "README.md", "model.safetensors.index.json"}


def snapshot(repo, revision=None):
    if os.path.isdir(repo):
        return pathlib.Path(repo)
    from huggingface_hub import snapshot_download
    err = None
    for cache in [d for d in CACHE_DIRS if d is None or os.path.isdir(d)]:
        for rev in dict.fromkeys([revision, None]):
            try:
                return pathlib.Path(snapshot_download(repo, revision=rev, cache_dir=cache, local_files_only=True))
            except Exception as e:  # noqa: BLE001
                err = err or e
    raise SystemExit(f"{repo}: not in any local cache ({err})")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("student"); ap.add_argument("base"); ap.add_argument("out"); ap.add_argument("--revision")
    a = ap.parse_args()
    studs = {s["name"]: s for s in all_students(cfg())}
    s = studs.get(a.student)
    repo, rev = (s["path"], a.revision or s.get("revision")) if s else (a.student, a.revision)
    src, base, out = snapshot(repo, rev), snapshot(a.base), pathlib.Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    shards = sorted(src.glob("*.safetensors"))
    if not shards:
        sys.exit(f"no *.safetensors in {src}")
    for f in base.iterdir():
        if f.is_file() and f.name not in SKIP and f.suffix not in (".safetensors", ".bin", ".pt", ".pth"):
            (out / f.name).write_bytes(f.read_bytes())
    for f in shards:
        dst = out / f.name
        if dst.exists() or dst.is_symlink():
            dst.unlink()
        dst.symlink_to(f.resolve())
    idx = src / "model.safetensors.index.json"
    if idx.exists():
        (out / idx.name).write_bytes(idx.read_bytes())
    elif len(shards) > 1:
        wm = {}
        for f in shards:
            with open(f, "rb") as h:
                n = struct.unpack("<Q", h.read(8))[0]; hdr = json.loads(h.read(n))
            wm.update({k: f.name for k in hdr if k != "__metadata__"})
        json.dump({"metadata": {}, "weight_map": wm}, open(out / "model.safetensors.index.json", "w"))
    print(f"built {out}: {len(shards)} student shard(s) from {src}, config/tokenizer from {base}")
    print(f"next: python score_likelihood.py --local-dir {a.student}={out} {a.student}")


if __name__ == "__main__":
    main()
