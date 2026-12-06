"""R4 blob-sha256 sweep: shared safetensors shard blobs between all students and reference checkpoints. Read-only."""
import os, glob, hashlib, itertools, json, yaml, pathlib
ROOT = pathlib.Path.home()/"model-genealogy/lineage"
c = yaml.safe_load(open(ROOT/"config.yaml"))
info = {}
for sp in ("public", "private"):
    for s in c["students"].get(sp) or []:
        info[str(s["path"]).split("--")[-1].split("/")[-1][:8]] = (sp, s.get("family"))
sets = {}
def snap_blobs(d):
    out = set(); n = 0
    for f in glob.glob(d + "/snapshots/*/**/*.safetensors", recursive=True):
        out.add(os.path.basename(os.path.realpath(f))); n += 1
    return out, n
for d in sorted(glob.glob("/var/cache/genealogy-hackathon/hub/models--henryac--*")):
    k = d.split("--")[-1][:8]; b, n = snap_blobs(d); sets[k] = (b, n)
for d in sorted(glob.glob(os.path.expanduser("~/wo-models/*"))):
    k = os.path.basename(d)[:8]; b = set(); n = 0
    for f in sorted(glob.glob(d + "/**/*.safetensors", recursive=True)):
        h = hashlib.sha256(open(f, "rb").read()).hexdigest(); b.add(h); n += 1
    sets[k] = (b, n)
refs = {}
for d in sorted(glob.glob(os.path.expanduser("~/hf-cache/models--*")) + glob.glob(os.path.expanduser("~/hf-cache/hub/models--*"))):
    k = "REF:" + d.split("models--")[-1]; b, n = snap_blobs(d); refs[k] = (b, n)
allsets = {**sets, **refs}
print("files per model:", {k: v[1] for k, v in allsets.items()})
pairs = []
for a, b in itertools.combinations(allsets, 2):
    s = allsets[a][0] & allsets[b][0]
    if s:
        pairs.append((a, b, len(s), allsets[a][1], allsets[b][1]))
def lab(k):
    if k.startswith("REF:"): return k
    sp, fam = info.get(k, ("?", "?")); return f"{k} ({sp},{fam})"
print("\nPAIRS sharing >=1 safetensors blob:")
for a, b, n, na, nb in sorted(pairs, key=lambda x: -x[2]):
    print(f"  {lab(a)} <-> {lab(b)}: {n} shared ({na} / {nb} shards)")
print("\nno shared blob with anyone:", [k for k in allsets if not any(k in p[:2] for p in pairs)])
json.dump([list(p) for p in pairs], open(ROOT/"outputs/anna_runs/blob_sweep.json", "w"), indent=1)
