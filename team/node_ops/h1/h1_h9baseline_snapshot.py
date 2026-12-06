"""Dev-only, fold-fitted reference-free calibration audit. Never official-submit.

No import of evaluate_dev: it computes cohort features before splitting.
Private unlabeled rows form a fixed anchor pool. Held-out dev units and lockbox
rows never enter the pool used to construct training or test features.
"""
import os, sys, json, pathlib, functools, contextlib, io
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
R = pathlib.Path.home() / 'model-genealogy'
sys.path.insert(0, str(R/'lineage/src_anna'))
from common import cfg, all_students, teacher_names, control_paths
from genealogy import DistillationPrediction
C = ['reasoning','math','IF','agentic']
c=cfg(); students=all_students(c); T=teacher_names(c)
paths={s['name']:s['path'] for s in students}; names={v:k for k,v in paths.items()}
families={s['name']:s.get('family') for s in students}
ctrl={names[p] for p in control_paths(c)}
key=json.loads((R/'lineage/data/public_key_dev.json').read_text())
S=sorted(names[p] for p in key); ALL=tuple(range(len(S)))
assert len(S)==7 and not set(S)&{'fc7a68f0','d3b3835d'}
Y=np.array([[[int(key[paths[s]]['ground_truth'].get(cap,{}).get(t,0)) for t in T] for cap in C] for s in S])
units=[tuple(S.index(s) for s in ('5ea7dcfd','397bf05a'))]+[(i,) for i,s in enumerate(S) if s not in ('5ea7dcfd','397bf05a')]
O=R/'lineage/outputs'/os.environ.get('H9_OUT','h9_foldfit'); O.mkdir(exist_ok=True)
POLICY=os.environ.get('H9_POLICY','original')
# Original metadata controls stay in evaluation, but are excluded from training
# and receive {} exactly as #4. 'unknown' sensitivity treats controls as unknown.
anchor={s['name'] for s in students if s['split']=='private'}-ctrl
allowed=anchor|set(S)
lp=pd.read_parquet(R/'lineage/outputs/logprobs_always.parquet',filters=[('model','in',sorted(allowed))])
assert not set(lp.model)&{'fc7a68f0','d3b3835d'}
lp=lp[lp.teacher.isin(T)]
agg=lp.groupby(['model','teacher','category']).mean_lp.mean().reset_index()
al=lp.groupby(['model','teacher']).mean_lp.mean().reset_index().assign(category='all')
raw=pd.concat([agg,al],ignore_index=True)
cats=C+['all']
A={s:np.full((5,len(T)),np.nan) for s in allowed}
for row in raw.itertuples():
 if row.category in cats:A[row.model][cats.index(row.category),T.index(row.teacher)]=row.mean_lp
def logit(p):
 p=np.clip(p,.001,.999); return np.log(p/(1-p))
def prior(train,test):
 gp=Y[list(train)].mean(0)
 out=[]
 for i in test:
  peers=[q for q in train if families[S[q]]==families[S[i]] and families[S[i]] not in (None,'unknown')]
  out.append((Y[peers].sum(0)+gp)/(len(peers)+1) if peers else gp)
 return np.array(out)
def feat(s,pool,method):
 if not np.isfinite(A[s]).any():return None
 peers=[q for q in pool if q!=s and ((families[q]==families[s]) if method=='cc' else (families[q]!=families[s])) and np.isfinite(A[q]).any()]
 if peers:
  with np.errstate(invalid='ignore'):
   mu=np.nanmean(np.stack([A[q] for q in peers]),axis=0)
  z=A[s]-mu
 else:z=A[s].copy()
 # A genuinely missing teacher/capability is an explicit error, never zero-fill.
 if not np.isfinite(z).all():raise ValueError(('incomplete feature coverage',s,method))
 z=(z-z.mean(1,keepdims=True))/(z.std(1,ddof=1,keepdims=True)+1e-9)
 if method=='oof':return z[:4,:,None]
 ranks=np.argsort(np.argsort(z,axis=1),axis=1)/len(T)+1/len(T)
 return np.stack([z[:4],np.broadcast_to(z[4],(4,len(T))),ranks[:4],np.broadcast_to(ranks[4],(4,len(T)))],axis=-1)
@functools.lru_cache(None)
def base(train,test,method='cc'):
 if POLICY=='original':train=tuple(i for i in train if S[i] not in ctrl)
 assert train
 p=prior(train,test)
 if method!='prior':
  pool=anchor|{S[i] for i in train if S[i] not in ctrl}
  assert not pool&{S[i] for i in test}
  x={i:feat(S[i],pool,method) for i in set(train)|set(test) if S[i] not in ctrl or POLICY!='original'}
  ptr=prior(train,train)
  if method=='oof':
   # Blending coefficient selected from a further grouped OOF layer only.
   pp=[];xx=[];yy=[]
   for u in units:
    te=tuple(i for i in u if i in train);tr=tuple(i for i in train if i not in u)
    if not te or not tr:continue
    pp.append(prior(tr,te));yy.append(Y[list(te)])
    pl=anchor|{S[i] for i in tr if S[i] not in ctrl}
    xx.append(np.stack([feat(S[i],pl,method)[...,0] if feat(S[i],pl,method) is not None else np.zeros((4,len(T))) for i in te]))
   pp,xx,yy=map(np.concatenate,(pp,xx,yy));betas=[0,.1,.3,.5,.8,1,1.25,1.5,2,3]
   losses=[]
   for b in betas:
    q=1/(1+np.exp(-(logit(pp)+b*xx)));q=np.where(pp==0,0,q);q=np.clip(q,1e-6,1-1e-6)
    losses.append(-np.mean(yy*np.log(q)+(1-yy)*np.log1p(-q)))
   b=betas[int(np.argmin(losses))]
   for pos,i in enumerate(test):
    if i in x and x[i] is not None:
     q=1/(1+np.exp(-(logit(p[pos])+b*x[i][...,0])))
     p[pos]=np.where((p[pos]==0)|(b==0),p[pos],q)
  else:
   for j in range(4):
    av=[i for i in train if x.get(i) is not None]
    if not av:continue
    y=Y[av,j].ravel()
    if len(np.unique(y))<2:continue
    pos=[train.index(i) for i in av]
    X=np.column_stack([logit(ptr[pos,j]).ravel(),np.stack([x[i][j] for i in av]).reshape(-1,4)])
    lr=LogisticRegression(C=1,max_iter=5000).fit(X,y)
    for k,i in enumerate(test):
     if x.get(i) is not None:p[k,j]=lr.predict_proba(np.column_stack([logit(p[k,j]),x[i][j]]))[:,1]
 p=np.where(p>=.005,np.round(p,4),0.)
 if POLICY=='original':
  for j,i in enumerate(test):
   if S[i] in ctrl:p[j]=0
 return p
SPECS=[(1,0,0),(0.5,0,0),(.75,0,0),(1.25,0,0),(1.5,0,0),(1,-.5,0),(1,.5,0),(1,1,0),(1,0,.03),(1,0,.1),(1,0,.2)]
def transform(p,sp,ix):
 a,b,f=sp;q=1/(1+np.exp(-(a*logit(p)+b)))
 q=np.where(p==0,0,q);q=np.where(p==1,1,q);q=np.maximum(q,f)
 if POLICY=='original':
  for j,i in enumerate(ix):
   if S[i] in ctrl:q[j]=0
 return q
def enc(p,ix):return {paths[S[i]]:{cap:{t:round(float(p[j,k,l]),6) for l,t in enumerate(T)} for k,cap in enumerate(C)} for j,i in enumerate(ix)}
def score(p,ix,name):
 body=enc(p,ix);(O/(name+'.json')).write_text(json.dumps(body,indent=1))
 r=DistillationPrediction(body).submit(dry_run=True)
 return {'score':r.public_score,'per_student':r.public_student_scores}
def run(method):
 cachefile=O/(method+'_score_cache.json');cache=json.loads(cachefile.read_text()) if cachefile.exists() else {}
 p0=np.zeros_like(Y,dtype=float);pg=p0.copy();pf=p0.copy();out={'split':'held-out (dev LOO), nested six grouped folds/all seven/twins together','policy':POLICY,'method':method,'normalization':'fold train dev + fixed private noncontrol anchors; NO heldout or lockbox rows','folds':[]}
 for u in units:
  tr=tuple(i for i in ALL if i not in u);ip=[];ix=[]
  for v in units:
   te=tuple(i for i in v if i in tr);tt=tuple(i for i in tr if i not in te)
   if te and tt:ip.append(base(tt,te,method));ix+=list(te)
  ip=np.concatenate(ip);ix=tuple(ix);scores=[]
  for z,sp in enumerate(SPECS):
   ck=str((u,z))
   if ck not in cache:
    cache[ck]=score(transform(ip,sp,ix),ix,f'{method}_inner_{u[0]}_{z}');cachefile.write_text(json.dumps(cache))
   scores.append(cache[ck]['score'])
  z=int(np.argmax(scores));z=0 if scores[z]<scores[0]+.2 else z
  pp=base(tr,u,method);p0[list(u)]=pp;pg[list(u)]=transform(pp,SPECS[z],u)
  famchoices={}
  for f in {families[S[i]] for i in u}:
   # Family selection uses inner actual per-student diagnostics, pooled score
   # provides a 4-student shrinkage target. These scores are selection-only.
   jj=[i for i in ix if families[S[i]]==f]
   ss=[]
   for zz in range(len(SPECS)):
    r=cache[str((u,zz))]['per_student'];loc=np.mean([r[paths[S[i]]] for i in jj]) if jj else scores[zz]
    ss.append((len(jj)*loc+4*scores[zz])/(len(jj)+4))
   zz=int(np.argmax(ss));zz=0 if ss[zz]<ss[0]+.2 else zz
   qq=transform(pp,SPECS[zz],u)
   for j,i in enumerate(u):
    if families[S[i]]==f:pf[i]=qq[j]
   famchoices[f]=SPECS[zz]
  out['folds'].append({'held_out':[S[i] for i in u],'global_spec':SPECS[z],'family_specs':famchoices,'inner_scores':scores})
  print('FOLD',out['folds'][-1],flush=True)
 for n,p in [('baseline',p0),('global',pg),('family',pf)]:out[n]=score(p,ALL,method+'_'+n)
 out['deltas']={n:{s:out[n]['per_student'][paths[s]]-out['baseline']['per_student'][paths[s]] for s in S} for n in ['global','family']}
 np.savez(O/(method+'_predictions.npz'),baseline=p0,global_map=pg,family_map=pf,Y=Y,students=S,teachers=T)
 (O/(method+'_results.json')).write_text(json.dumps(out,indent=2));print(json.dumps(out,indent=2),flush=True)
if __name__=='__main__':run(sys.argv[1] if len(sys.argv)>1 else 'cc')
