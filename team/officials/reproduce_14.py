"""Offline replay of the queued prompted baseline from cached probabilities."""
import argparse,hashlib,json,pathlib
p=argparse.ArgumentParser();p.add_argument('out',type=pathlib.Path);a=p.parse_args()
r=pathlib.Path(__file__).resolve().parents[1]
v=json.loads((r/'node_ops/retained_inputs/prompted_probabilities.json').read_text())
paths={x.split('/')[-1][:8]:x for x in v['model_paths']}
assert len(paths)==43 and set(v['predictions'])|set(v['errors'])==set(paths)
assert not set(v['predictions'])&set(v['errors'])
cap=('reasoning','math','IF','agentic');teachers=('large','beam','inkling','muse','ergo','maverick','large3','nemotron')
fallback={c:dict.fromkeys(teachers,v['prior']) for c in cap}
body={path:({} if name in {'1332faaf','f1321ca9'} else v['predictions'].get(name,fallback)) for name,path in paths.items()}
raw=(json.dumps(body,indent=1,sort_keys=True,allow_nan=False)+'\n').encode()
assert hashlib.sha256(raw).hexdigest()=='df9584de5062ac3869fd2f80427c001f16fb8d1a2cbf3cbd8127d01ce4d4b9f0'
a.out.write_bytes(raw);print('Byte-exact prompted baseline replay PASS')
