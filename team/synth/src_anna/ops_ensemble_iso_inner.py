"""Export inner OOF predictions for the frozen r8 algorithm inside each outer fold."""
import hashlib,json,pathlib
import numpy as np
import pandas as pd
ROOT=pathlib.Path.home()/'model-genealogy/lineage'
source=(ROOT/'src_anna/ops_build_iso_v3_uniform.py').read_text()
prefix=source.split("method=manifest['production']['method'];floor=manifest['production']['floor']")[0]
assert len(prefix)<len(source)
prefix=prefix.replace("outputs/anna_runs/r9_uniform43","outputs/ensemble/iso_inner")
scope={'__name__':'ops_iso_inner_core'}
exec(compile(prefix,'frozen_iso_algorithm_prefix','exec'),scope)
S=scope['dev'];units=scope['units'];N=scope['N'];T=scope['T'];CAPS=scope['CAPS']
choose=scope['choose'];predict=scope['predict'];paths=scope['paths']
z=np.load(ROOT/'outputs/anna_runs/r8/predictions.npz')
assert list(z['students'])==S
def group(u):return 'public-twins' if len(u)==2 else S[u[0]]
rows=[];replay=np.zeros_like(z['nested_selected'])
for u in units:
 tr=tuple(i for i in range(N) if i not in u)
 _,method,floor=choose(tr);replay[list(u)]=predict(tr,u,method,floor)
 for v in units:
  te=tuple(i for i in v if i in tr);rr=tuple(i for i in tr if i not in te)
  if not te or not rr:continue
  _,name,fl=choose(rr);p=predict(rr,te,name,fl)
  for pos,i in enumerate(te):
   for j,c in enumerate(CAPS):
    for k,t in enumerate(T):rows.append(dict(outer_group=group(u),student=paths[S[i]],capability=c,teacher=t,p=float(p[pos,j,k]),inner_group=group(te),method=name,floor=fl))
 print('INNER_EXPORTED',group(u),len(rows),flush=True)
assert np.array_equal(replay,z['nested_selected']),float(np.max(abs(replay-z['nested_selected'])))
out=ROOT/'outputs/ensemble/iso_inner/b_inner_oof.csv';pd.DataFrame(rows).to_csv(out,index=False)
(out.parent/'metadata.json').write_text(json.dumps(dict(rows=len(rows),outer_replay_max_abs=0,algorithm='nested r8 rung/floor choice refitted inside every outer and inner training scope',sha256=hashlib.sha256(out.read_bytes()).hexdigest()),indent=2)+'\n')
print('DONE_STRICT_B_INNER',len(rows),flush=True)
