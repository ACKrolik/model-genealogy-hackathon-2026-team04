import json,shutil,pathlib
import numpy as np
import evaluate_dev as d
import blend as b
from common import ROOT
O=ROOT/'outputs/official';O.mkdir(exist_ok=True)
# Final beta follows the held-out auditor: fit on inner grouped-LOO offsets,
# all seven dev students, including controls and zero-evidence fallback.
evidence=np.nan_to_num(d.features['lift_oof'][...,0])
ip=[];ie=[];iy=[]
for u in d.units:
 tr=tuple(i for i in range(len(d.S)) if i not in u)
 ip.append(d.prior(tr,u,'prior',0.));ie.append(evidence[list(u)]);iy.append(d.Y[list(u)])
p,e,y=np.concatenate(ip),np.concatenate(ie),np.concatenate(iy)
grid=[0,.05,.1,.15,.2,.3,.4,.5,.6,.8,1,1.25,1.5,2,2.5,3]
loss=[]
for beta in grid:
 q=np.clip(1/(1+np.exp(-(d.logit(p)+beta*e))),1e-6,1-1e-6)
 q=np.where(p==0,1e-6,q)
 loss.append(float(-np.mean(y*np.log(q)+(1-y)*np.log1p(-q))))
beta=grid[int(np.argmin(loss))]
offset=json.load(open(O/'o4_liftcc_reffree.json'))
E=b.e_lookup(d.Flegacy,d.CAPS,'oof')
ctrl=d.ms.control_paths(d.c)
body={path:off if path in ctrl else b.blend_student(off,E,path,beta,d.T) for path,off in offset.items()}
f=O/f'candidate_o4_oof_nested_b{beta:g}.json';f.write_text(json.dumps(body,indent=1))
shutil.copy(ROOT/'outputs/submission_ops_isolation_v1_rawz_all.json',O/'candidate_isolation_v1_rawz.json')
print('FINAL_OOF_BETA',beta,'FILE',f)
for f in [f,O/'candidate_isolation_v1_rawz.json']:
 a=json.loads(f.read_text());changed=[]
 for path in offset:
  for cap in d.CAPS:
   for t in d.T:
    old=offset[path].get(cap,{}).get(t,0);new=a[path].get(cap,{}).get(t,0)
    if old!=new: changed.append((path,cap,t,old,new))
 diff=f.with_suffix('.diff.json');diff.write_text(json.dumps(changed,indent=1))
 print('CANDIDATE',f,'changed_students',len(set(x[0] for x in changed)),'cells',len(changed),flush=True)
