"""Build h1 pooled-presence candidate over frozen official #4; never submit."""
import json,copy,pathlib,hashlib
import numpy as np
import h1_on4 as h

s=h.s
ROOT=s.ROOT
basefile=ROOT/'outputs/official/o4_liftcc_reffree.json'
outfile=ROOT/'outputs/official/cand_h1_presence.json'
p4=json.loads(basefile.read_text())
assert len(p4)==43 and p4==h.p4
h.PRODUCTION=True
method,inner,baseline=s.select(s.D,h.H)
print('ALL_DEV_INNER_SELECTION',method,inner,baseline,flush=True)
out=copy.deepcopy(p4)
changed=[];support={};deltas=[]
for i in sorted(s.PRIVATE):
 path=s.paths[i]
 assert path in p4 and s.N[i] not in h.b.ctrl
 if method is None:continue
 mode,fs,c,alpha=method
 _,av=s.X(s.D,(i,),fs,mode=='pair')
 support[s.N[i]]=int(av.sum())
 pred=s.predict(s.D,(i,),method)[0]
 assert np.isfinite(pred).all() and (pred>=0).all() and (pred<=1).all()
 row={cap:{t:round(float(pred[j,k]),4) for k,t in enumerate(s.T) if round(float(pred[j,k]),4)>0} for j,cap in enumerate(s.C)}
 row={cap:v for cap,v in row.items() if v}
 old={cap:p4[path].get(cap,{}) for cap in s.C}
 if any(row.get(cap,{})!=old[cap] for cap in s.C):
  out[path]=row;changed.append(s.N[i])
  for j,cap in enumerate(s.C):
   for k,t in enumerate(s.T):
    a=row.get(cap,{}).get(t,0);b=old[cap].get(t,0)
    if a!=b:deltas.append((s.N[i],cap,t,b,a))
assert len(out)==43
assert all(out[s.paths[i]]==p4[s.paths[i]] for i in range(len(s.N)) if i not in s.PRIVATE)
outfile.write_text(json.dumps(out,indent=2)+'\n')
meta={'split':'production candidate, no private labels or leaderboard used','method':method,'inner_exact_dev_score':inner,'inner_exact_dev_baseline':baseline,'source_4':str(basefile),'source_4_sha256':hashlib.sha256(basefile.read_bytes()).hexdigest(),'frozen_feature_sha256':hashlib.sha256(h.FROZEN.read_bytes()).hexdigest(),'changed_students':changed,'changed_cells':len(deltas),'support_teacher_entries':support,'largest_changes':sorted(deltas,key=lambda v:abs(v[4]-v[3]),reverse=True)[:20]}
outfile.with_suffix('.meta.json').write_text(json.dumps(meta,indent=2)+'\n')
print('BUILT',outfile,'changed_students',len(changed),'changed_cells',len(deltas),'largest_changes',meta['largest_changes'][:5],flush=True)
