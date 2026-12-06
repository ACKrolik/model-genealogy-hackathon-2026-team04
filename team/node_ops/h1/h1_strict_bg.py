"""h1 strict nested grouped dev LOO, permitted fixed private background. Every cohort transform fitted on train only.
Teacher-presence pooling and pair-first presence; no lockbox, private labels, or official submit.
"""
import os,sys,pathlib,json,itertools,functools,hashlib,time,warnings,argparse
os.environ['CUDA_VISIBLE_DEVICES']=''
import numpy as np,pandas as pd
from scipy.special import expit,logit
from sklearn.linear_model import LogisticRegression
warnings.filterwarnings('ignore',category=RuntimeWarning)
ROOT=pathlib.Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT/'src_anna'))
from common import cfg,all_students,teacher_names
C=['reasoning','math','IF','agentic'];T=teacher_names(cfg());students=all_students(cfg());N=[s['name'] for s in students];paths=[s['path'] for s in students];fam=[s.get('family') for s in students]
key=json.loads((ROOT/'data/public_key_dev.json').read_text());D=tuple(i for i,p in enumerate(paths) if p in key)
assert len(D)==7 and not {'fc7a68f0','d3b3835d'}&{N[i] for i in D}
Y=np.zeros((len(N),len(C),len(T)))
for i in D:
 for j,c in enumerate(C):
  for k,t in enumerate(T):Y[i,j,k]=key[paths[i]]['ground_truth'].get(c,{}).get(t,0)
U=[tuple(N.index(s) for s in ['5ea7dcfd','397bf05a'])]+[(i,) for i in D if N[i] not in ['5ea7dcfd','397bf05a']]
unit={i:u for u in U for i in u};G=[[T.index(t) for t in g] for g in [['large','large3'],['maverick','muse']]+[[t] for t in T if t not in ['large','large3','maverick','muse']]]
O=ROOT/'outputs/h1/strict_bg';O.mkdir(exist_ok=True)

def lg(p):return logit(np.clip(p,.001,.999))
def rowz(a):return (a-np.nanmean(a,-1,keepdims=True))/np.maximum(np.nanstd(a,-1,keepdims=True),1e-6)

def load():
 raw={};manifest={}
 sets={'old':[ROOT/'outputs/logprobs_always.parquet'],'v2':sorted((ROOT/'outputs/lift_v2tch').glob('g*.parquet')),'bench':sorted((ROOT/'outputs/lift_bench').glob('g*.parquet'))}
 for src,files in sets.items():
  if not files:continue
  L=pd.concat([pd.read_parquet(p) for p in files]).drop_duplicates(['model','teacher','id'],keep='last')
  L=L[~L.model.astype(str).isin(['fc7a68f0','d3b3835d'])]
  manifest[src]=[{'file':str(p),'size':p.stat().st_size,'mtime':p.stat().st_mtime} for p in files]
  for field in ['mean_lp','lp_a','lp_r','lp_a16']:
   if field not in L:continue
   A=np.full_like(Y,np.nan)
   for (m,c,t),v in L.groupby(['model','category','teacher'])[field].mean().items():
    if str(m) in N and c in C and t in T:A[N.index(str(m)),C.index(c),T.index(t)]=v
   raw[src+'_'+field]=A
 (O/'manifest.json').write_text(json.dumps(manifest,indent=1));np.savez_compressed(O/'raw_snapshot.npz',names=np.array(N),teachers=np.array(T),**raw)
 return raw
PRIVATE={i for i,s in enumerate(students) if s['split']=='private' and N[i] not in ['fc7a68f0','d3b3835d']}
A=load();FS={'old':['old_mean_lp'],'all_mean':[k for k in A if k.endswith('_mean_lp')],'components':list(A)}

@functools.lru_cache(None)
def residual(pool,targets,field):
 # Only the current pool may define the teacher text profile. Even for training
 # targets, leave their whole twin unit out of the profile to match test use.
 a=A[field];out=[]
 for i in targets:
  peers=[j for j in pool if j not in unit.get(i,(i,))]
  same=[j for j in peers if fam[j]==fam[i]]
  jj=same if same else peers
  profile=np.nanmean(a[jj],0) if jj else np.full_like(a[i],np.nan)
  # A teacher missing from same-family peers may use global TRAIN peers only.
  if same:profile=np.where(np.isfinite(profile),profile,np.nanmean(a[peers],0))
  out.append(a[i]-profile)
 return np.array(out)

@functools.lru_cache(None)
def evidence(pool,targets,field,group=False,kind='column'):
 refs=tuple(sorted((PRIVATE|set(pool))-{i for i in targets if i not in pool}))
 r=residual(refs,targets,field)
 if kind=='row':return np.nan_to_num(rowz(r))
 tr=residual(refs,refs,field)
 if group:
  r=np.stack([np.nanmean(r[:,:,g],-1) for g in G],-1);tr=np.stack([np.nanmean(tr[:,:,g],-1) for g in G],-1)
 scale=np.nanstd(tr,0,keepdims=True);scale=np.where(np.isfinite(scale),np.maximum(scale,.02),1.)
 return np.clip(r/scale,-5,5)

@functools.lru_cache(None)
def prior(train,test,k=1.):
 gp=Y[list(train)].mean(0);out=[]
 for i in test:
  jj=[j for j in train if fam[j]==fam[i]]
  out.append((Y[jj].sum(0)+k*gp)/(len(jj)+k) if jj else gp)
 return np.array(out)

def inner(train):
 for u in U:
  te=tuple(i for i in u if i in train);tr=tuple(i for i in train if i not in u)
  if te and tr:yield tr,te

BGRID=[0,.05,.1,.15,.2,.3,.4,.5,.6,.8,1,1.25,1.5,2,2.5,3.]
@functools.lru_cache(None)
def beta(train):
 parts=list(inner(train))
 if not parts:return 0.
 p=np.concatenate([prior(tr,te) for tr,te in parts]);e=np.concatenate([evidence(tr,te,'old_mean_lp',False,'row') for tr,te in parts]);y=np.concatenate([Y[list(te)] for tr,te in parts]);ls=[]
 for b in BGRID:
  q=np.clip(np.where(p==0,0,expit(lg(p)+b*e)),1e-6,1-1e-6);ls.append(-np.mean(y*np.log(q)+(1-y)*np.log1p(-q)))
 return BGRID[int(np.argmin(ls))]

@functools.lru_cache(None)
def base(train,test):
 p=prior(train,test);e=evidence(train,test,'old_mean_lp',False,'row');b=beta(train);out=expit(lg(p)+b*e)
 return np.where((p==0)|(e==0)|(b==0),p,out)

@functools.lru_cache(None)
def X(train,test,fs,group):
 p=base(train,test);q=p.max(1)
 if group:q=np.stack([q[:,g].max(1) for g in G],1)
 xx=[lg(q)];avail=[]
 for field in FS[fs]:
  e=evidence(train,test,field,group)
  xx.extend([np.nanmean(e,1),np.nanmax(e,1)]);avail.append(np.isfinite(e).any(1))
 x=np.nan_to_num(np.stack(xx,-1));available=np.stack(avail).any(0)
 return x,available

@functools.lru_cache(None)
def fit_model(train,mode,fs,c):
 parts=list(inner(train));xx=np.concatenate([X(tr,te,fs,mode=='pair')[0] for tr,te in parts]);yy=np.concatenate([Y[list(te)].max(1) for tr,te in parts])
 if mode=='pair':yy=np.stack([yy[:,g].max(1) for g in G],1)
 lr=LogisticRegression(C=c,max_iter=3000).fit(xx.reshape(-1,xx.shape[-1]),yy.ravel())
 return lr

@functools.lru_cache(None)
def qpred(train,test,mode,fs,c):
 xt,available=X(train,test,fs,mode=='pair');lr=fit_model(train,mode,fs,c);q=lr.predict_proba(xt.reshape(-1,xt.shape[-1]))[:,1].reshape(xt.shape[:2]);pq=base(train,test).max(1)
 if mode=='pair':
  out=np.zeros_like(pq);av=np.zeros_like(pq,dtype=bool)
  for gi,g in enumerate(G):
   if len(g)==1:out[:,g[0]]=q[:,gi]
   else:out[:,g]=q[:,gi,None]*pq[:,g]/np.maximum(pq[:,g].max(1)[:,None],.001)
   av[:,g]=available[:,gi,None]
  q=out;available=av
 return np.where(available,q,pq)

def render(p,q,train,test,fs):
 top=p.argmax(1);oldq=p.max(1)
 # For previously unseen teachers, allocate the top capability from that teacher's
 # own capability-specific evidence, not an arbitrary array-order tie.
 es=np.stack([np.nan_to_num(evidence(train,test,f)) for f in FS[fs]]).mean(0)
 top=np.where(oldq==0,es.argmax(1),top)
 out=np.minimum(p,q[:,None,:])
 for i in range(len(p)):out[i,top[i],np.arange(len(T))]=q[i]
 return out

@functools.lru_cache(None)
def predict(train,test,h):
 if h is None:return base(train,test)
 mode,fs,c,alpha=h;p=base(train,test);q=(1-alpha)*p.max(1)+alpha*qpred(train,test,mode,fs,c)
 return render(p,q,train,test,fs)

def body(P,ids):return {paths[i]:{c:{t:round(float(P[n,j,k]),5) for k,t in enumerate(T)} for j,c in enumerate(C)} for n,i in enumerate(ids)}
cf=O/'exact_cache.json';cache=json.loads(cf.read_text()) if cf.exists() else {}
def exact(bb):
 h=hashlib.sha256(json.dumps(bb,sort_keys=True).encode()).hexdigest()
 if h in cache:return cache[h]
 from genealogy import DistillationPrediction
 for attempt in range(6):
  try:r=DistillationPrediction(bb).submit(dry_run=True);break
  except Exception as er:
   if attempt==5:raise
   print('RETRY',type(er).__name__,flush=True);time.sleep(min(10,attempt+1))
 out={'score':float(r.public_score),'student_scores':dict(r.public_student_scores)};cache[h]=out
 temp=cf.with_suffix('.tmp');temp.write_text(json.dumps(cache));temp.replace(cf)
 return out

H=[None]+list(itertools.product(['presence','pair'],list(FS),[.03,.1,1.],[.5,1.]))
def complexity(h):return (0,0,0) if h is None else (1,len(FS[h[1]])*h[2]*h[3],h[0]=='pair')

def select(train,hs=H):
 parts=list(inner(train));ids=tuple(i for tr,te in parts for i in te);scores=[]
 for h in hs:scores.append(exact(body(np.concatenate([predict(tr,te,h) for tr,te in parts]),ids))['score'])
 best=max(scores);near=[i for i,s in enumerate(scores) if s>=best-.25];z=min(near,key=lambda i:(complexity(hs[i]),-scores[i]));return hs[z],scores[z],scores[0]

def main():
 Ps={m:np.zeros((len(D),len(C),len(T))) for m in ['prior','baseline','selected']};choices=[]
 for u in U:
  train=tuple(i for i in D if i not in u);h,sc,null=select(train);p=predict(train,u,h)
  for n,i in enumerate(u):
   ii=D.index(i);Ps['selected'][ii]=p[n];Ps['baseline'][ii]=base(train,u)[n];Ps['prior'][ii]=prior(train,u)[n]
  z={'held_out':[N[i] for i in u],'h':h,'inner_exact_score':sc,'null_score':null,'baseline_beta':beta(train)};choices.append(z);print('STRICT_CHOICE',json.dumps(z),flush=True)
 summary={'split':'held-out (dev LOO), all 7 incl controls, twins together, every profile/scale/train feature refit within permitted private background + current training publics only; no outer/inner test publics or lockbox models in normalization; exact inner selection incl null','choices':choices,'methods':{}}
 for mode,P in Ps.items():
  bb=body(P,D);f=O/(mode+'_nested_dev.json');f.write_text(json.dumps(bb,indent=1));r=exact(bb);r.update({'cap_brier':float(((Y[list(D)]-P)**2).mean()),'teacher_max_brier':float(((Y[list(D)].max(1)-P.max(1))**2).mean()),'file':str(f)})
  summary['methods'][mode]=r;print('STRICT_HELD_OUT_DEV_LOO',mode,json.dumps(r),flush=True);(O/'summary.json').write_text(json.dumps(summary,indent=2))
 np.savez_compressed(O/'predictions.npz',Y=Y[list(D)],names=np.array([N[i] for i in D]),**Ps)

if __name__=='__main__':main()
