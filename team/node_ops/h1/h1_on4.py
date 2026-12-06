"""Pooled presence on the fold-fitted original #4 analogue, strict nested dev LOO.
Frozen h1 old/v2/bench arrays; missing vectors omitted from meta fit, baseline at test.
"""
import os,sys,pathlib,json,functools,hashlib,shutil
os.environ['CUDA_VISIBLE_DEVICES']=''
for k in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']:os.environ[k]='2'
import numpy as np
from sklearn.linear_model import LogisticRegression
ROOT=pathlib.Path.home()/'model-genealogy/lineage'
sys.path.insert(0,str(ROOT/'hyp/h1'))
O=ROOT/'outputs/h1/on4';O.mkdir(exist_ok=True)
FROZEN=O/'raw_snapshot.npz'
if not FROZEN.exists():shutil.copy2(ROOT/'outputs/h1/strict_bg/raw_snapshot.npz',FROZEN)
import h1_strict_bg as s
import h1_h9baseline_snapshot as b
# Use frozen, pre-registered evidence. Do not silently take newer live parquet rows.
z=np.load(FROZEN)
assert list(z['names'])==s.N and list(z['teachers'])==s.T
s.A={k:z[k] for k in z.files if k not in ['names','teachers']}
s.FS['calibration']=[]
s.PRIVATE={i for i in s.PRIVATE if s.N[i] not in b.ctrl}
s.O=O;s.cf=O/'exact_cache.json';s.cache=json.loads(s.cf.read_text()) if s.cf.exists() else {}
# #4 probabilities are used ONLY for a separate production build, never for dev.
PRODUCTION=False
p4=json.loads((ROOT/'outputs/official/o4_liftcc_reffree.json').read_text())

def base(train,test):
 if PRODUCTION and any(s.N[i] not in b.S for i in test):
  assert all(s.N[i] not in b.S for i in test)
  return np.array([[[p4[s.paths[i]].get(c,{}).get(t,0.) for t in s.T] for c in s.C] for i in test])
 tr=tuple(b.S.index(s.N[i]) for i in train);te=tuple(b.S.index(s.N[i]) for i in test)
 return b.base(tr,te,'cc')
s.base=functools.lru_cache(None)(base)

@functools.lru_cache(None)
def X(train,test,fs,group):
 p=s.base(train,test);q=p.max(1)
 if group:q=np.stack([q[:,g].max(1) for g in s.G],1)
 xx=[s.lg(q)];available=np.ones_like(q,dtype=bool)
 for field in s.FS[fs]:
  e=s.evidence(train,test,field,group)
  # Complete evidence required for each teacher vector; no zero fallback.
  av=np.isfinite(e).all(1);available&=av
  xx.extend([np.nanmean(e,1),np.nanmax(e,1)])
 return np.stack(xx,-1),available
s.X=X

@functools.lru_cache(None)
def fit_model(train,mode,fs,c):
 parts=list(s.inner(train));items=[X(tr,te,fs,mode=='pair') for tr,te in parts]
 xx=np.concatenate([it[0] for it in items]);av=np.concatenate([it[1] for it in items]);yy=np.concatenate([s.Y[list(te)].max(1) for tr,te in parts])
 if mode=='pair':yy=np.stack([yy[:,g].max(1) for g in s.G],1)
 av&=np.isfinite(xx).all(-1)
 if av.sum()==0 or np.unique(yy[av]).size<2:return None
 return LogisticRegression(C=c,max_iter=3000).fit(xx[av],yy[av])
s.fit_model=fit_model

@functools.lru_cache(None)
def qpred(train,test,mode,fs,c):
 xt,av=X(train,test,fs,mode=='pair');lr=fit_model(train,mode,fs,c);pq=s.base(train,test).max(1)
 if lr is None:return pq
 q=np.zeros(xt.shape[:2]);av&=np.isfinite(xt).all(-1)
 if av.any():q[av]=lr.predict_proba(xt[av])[:,1]
 if mode=='pair':
  out=np.zeros_like(pq);available=np.zeros_like(pq,dtype=bool)
  for gi,g in enumerate(s.G):
   if len(g)==1:out[:,g[0]]=q[:,gi]
   else:out[:,g]=q[:,gi,None]*pq[:,g]/np.maximum(pq[:,g].max(1)[:,None],.001)
   available[:,g]=av[:,gi,None]
  q=out;av=available
 return np.where(av,q,pq)
s.qpred=qpred

def render(p,q,train,test,fs):
 top=p.argmax(1);oldq=p.max(1)
 if s.FS[fs]:
  es=np.stack([s.evidence(train,test,f) for f in s.FS[fs]]).mean(0)
  top=np.where((oldq==0)&np.isfinite(es).all(1),np.nan_to_num(es,nan=-np.inf).argmax(1),top)
 out=np.minimum(p,q[:,None,:])
 for i in range(len(p)):out[i,top[i],np.arange(len(s.T))]=q[i]
 # Exact original #4 control policy, applied identically to baseline and overlay.
 for j,i in enumerate(test):
  if s.N[i] in b.ctrl:out[j]=0
 return out
s.render=render
# A no-witness pooled calibration arm tests whether likelihood adds identification.
HCAL=[None]+[('presence','calibration',c,a) for c in [.03,.1,1.] for a in [.5,1.]]
H=s.H+HCAL[1:]

def run():
 Ps={m:np.zeros((len(s.D),4,len(s.T))) for m in ['baseline','calibration','selected']};choices=[]
 for u in s.U:
  tr=tuple(i for i in s.D if i not in u)
  h,sc,null=s.select(tr,H);hc,scc,_=s.select(tr,HCAL)
  for m,hh in [('baseline',None),('calibration',hc),('selected',h)]:
   pp=s.predict(tr,u,hh)
   for j,i in enumerate(u):Ps[m][s.D.index(i)]=pp[j]
  ch={'heldout':[s.N[i] for i in u],'selected':h,'calibration':hc,'inner_exact_selected':sc,'inner_exact_calibration':scc,'inner_exact_baseline':null};choices.append(ch);print('CHOICE',json.dumps(ch),flush=True)
 out={'split':'held-out (dev LOO), all7, grouped twins, strict train+private noncontrol transforms; original #4 control/sparse policy; complete-vector meta fit; exact inner selection','choices':choices,'methods':{}}
 for m,p in Ps.items():
  bb=s.body(p,s.D);(O/(m+'_nested_dev.json')).write_text(json.dumps(bb,indent=1));r=s.exact(bb)
  r['cap_brier']=float(((s.Y[list(s.D)]-p)**2).mean());r['teacher_brier']=float(((s.Y[list(s.D)].max(1)-p.max(1))**2).mean());out['methods'][m]=r
  print('HELD_OUT_DEV_LOO',m,json.dumps(r),flush=True)
 np.savez_compressed(O/'predictions.npz',names=np.array([s.N[i] for i in s.D]),teachers=np.array(s.T),Y=s.Y[list(s.D)],**Ps)
 for m in ['calibration','selected']:
  r=out['methods'][m];rb=out['methods']['baseline'];r['gain_vs_baseline']=r['score']-rb['score'];r['deltas_vs_baseline']={s.N[i]:r['student_scores'][s.paths[i]]-rb['student_scores'][s.paths[i]] for i in s.D};r['improve']=sum(v>1e-8 for v in r['deltas_vs_baseline'].values())
  p=Ps[m];y=s.Y[list(s.D)];k=s.T.index('large');r['large_cap_brier']=float(((y[:,:,k]-p[:,:,k])**2).mean());r['large_teacher_brier']=float(((y[:,:,k].max(1)-p[:,:,k].max(1))**2).mean())
 out['methods']['selected']['gain_vs_calibration']=out['methods']['selected']['score']-out['methods']['calibration']['score']
 (O/'summary.json').write_text(json.dumps(out,indent=2))
 print('FINAL',json.dumps(out),flush=True)

if __name__=='__main__':run()
