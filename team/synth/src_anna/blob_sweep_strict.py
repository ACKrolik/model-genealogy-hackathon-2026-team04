"""Read-only shard identity sweep; never open answer keys or tensor payloads.
HF LFS symlink blob names are SHA256 identities. Only actual indexed shards count.
Non-hash links or regular files are explicit coverage gaps, never identities.
"""
import collections, itertools, json, pathlib, re
import yaml
ROOT = pathlib.Path.home() / 'model-genealogy/lineage'
c = yaml.safe_load((ROOT / 'config.yaml').read_text())
roster = {str(s['name']): s['path'] for split in ('public','private') for s in c['students'][split]}
cache = pathlib.Path('/var/cache/genealogy-hackathon/hub')
hex64 = re.compile(r'^[a-f0-9]{64}$')
def manifest(snap):
    indexes = list(snap.glob('*.safetensors.index.json'))
    if indexes:
        names = sorted({v for p in indexes for v in json.loads(p.read_text()).get('weight_map',{}).values()})
    else:
        names = sorted(p.name for p in snap.glob('*.safetensors'))
    hashes, gaps = {}, []
    for name in names:
        p = snap / name
        if not p.is_symlink():
            gaps.append({'file':name,'reason':'regular_or_missing'}); continue
        sha = p.resolve().name
        if not hex64.fullmatch(sha) or not p.exists():
            gaps.append({'file':name,'reason':'non_sha256_or_broken_link'}); continue
        hashes[name] = sha
    return dict(snapshot=str(snap), indexed_shards=len(names), sha256_shards=hashes, gaps=gaps)
students = {}
for name, repo in roster.items():
    d = cache / ('models--' + repo.replace('/','--'))
    snaps = sorted((d/'snapshots').glob('*'))
    students[name] = [manifest(s) for s in snaps if s.is_dir()]
refs = {}
for root in (pathlib.Path.home()/'hf-cache', pathlib.Path.home()/'hf-cache/hub'):
    for d in sorted(root.glob('models--*')):
        for snap in sorted((d/'snapshots').glob('*')):
            if snap.is_dir(): refs[d.name+'@'+snap.name] = manifest(snap)
sets = {s:set(h for m in ms for h in m['sha256_shards'].values()) for s,ms in students.items()}
rsets = {s:set(m['sha256_shards'].values()) for s,m in refs.items()}
pairs=[]
for a,b in itertools.combinations(sets,2):
    shared=sets[a]&sets[b]
    if shared:pairs.append(dict(a=a,b=b,shared=sorted(shared),a_shards=len(sets[a]),b_shards=len(sets[b]),identical_complete=sets[a]==sets[b] and all(not m['gaps'] for m in students[a]+students[b])))
rpairs=[]
for a,b in itertools.product(sets,rsets):
    shared=sets[a]&rsets[b]
    if shared:rpairs.append(dict(student=a,reference=b,shared=sorted(shared),student_shards=len(sets[a]),reference_shards=len(rsets[b])))
out=dict(identity='HF LFS symlink SHA256; indexed shards only; not inferred from tensor basenames',students=students,references=refs,student_pairs=pairs,reference_pairs=rpairs)
f=ROOT/'outputs/anna_runs/r2/blob_sweep_strict.json';f.write_text(json.dumps(out,indent=1))
print('ROSTER',len(roster),'CACHE_COVERED',sum(bool(v) for v in sets.values()),'REFERENCES',len(refs))
print('COVERAGE', {s:sum(len(m['sha256_shards']) for m in ms) for s,ms in students.items()})
print('GAPS',{s:[g for m in ms for g in m['gaps']] for s,ms in students.items() if not ms or any(m['gaps'] for m in ms)})
for p in pairs:print('STUDENT_PAIR',p['a'],p['b'],'shared',len(p['shared']),'of',p['a_shards'],p['b_shards'],'complete',p['identical_complete'])
for p in rpairs:print('REFERENCE_PAIR',p['student'],p['reference'],'shared',len(p['shared']),'of',p['student_shards'],p['reference_shards'])
print('PAIR_COUNTS',len(pairs),len(rpairs));print('WROTE',f)
