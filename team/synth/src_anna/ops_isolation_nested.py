"""Dev-only nested isolation audit; no cohort statistics or hidden labels.

Fixed C=1, teacher-presence Brier selection, .005 simplicity tolerance,
floors 0/.03. Both global teacher prior and flat incidence are supervised.
Every missing feature excludes the whole checkpoint from that set's fit;
at test it receives the exact in-fold prior. All seven dev students remain.
"""
import functools, json, os
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
import make_submission_latest as ms
from common import ROOT, cfg, all_students, teacher_names

C=cfg(); CAPS=['reasoning','math','IF','agentic']; T=teacher_names(C)
roster=all_students(C); paths={s['name']:s['path'] for s in roster}
key=json.loads((ROOT/'data/public_key_dev.json').read_text())
dev=sorted(s for s,p in paths.items() if p in key)
assert len(dev)==7 and not {'fc7a68f0','d3b3835d'}&set(dev)
S=dev+sorted(set(paths)-set(dev)); N=len(dev)
Y=np.array([[[int(key[paths[s]]['ground_truth'].get(c,{}).get(t,0)) for t in T] for c in CAPS] for s in dev])
units=[tuple(dev.index(s) for s in ('5ea7dcfd','397bf05a'))]+[(i,) for i,s in enumerate(dev) if s not in ('5ea7dcfd','397bf05a')]
O=ROOT/'outputs/anna_runs'/os.environ.get('MGH_OPS_RUN','r6');O.mkdir(exist_ok=True,parents=True)
features={}

def csv_array(file,cols):
    d=pd.read_csv(ROOT/'outputs'/file,dtype={'student':str})
    idx=d.set_index(['student','category','teacher'])
    a=np.full((len(S),4,len(T),len(cols)),np.nan)
    for i,s in enumerate(S):
        for j,c in enumerate(CAPS):
            for k,t in enumerate(T):
                if (s,c,t) in idx.index:
                    for l,col in enumerate(cols):
                        cat='all' if col.endswith('@all') else c
                        col=col.removesuffix('@all')
                        if (s,cat,t) in idx.index:a[i,j,k,l]=idx.loc[(s,cat,t),col]
    return a

for method,cols,file in [
 ('likelihood',['raw_z','raw_z@all'],'isolation_features.csv'),
 ('capcontrast',['raw_z','raw_z@all','xcap','xcap@all','xcap_z','xcap_z@all'],'isolation_features.csv'),
 ('tstat',['tz','tz@all','txcap','txcap@all'],'tstat_iso.csv'),
 ('qwen',['refgap','refgap@all','refgap_z','refgap_z@all'],'ref_iso.csv')]:
    features[method]=csv_array(file,cols)
features['qwen']=np.concatenate([features['likelihood'],features['qwen']],axis=-1)
old=ms.control_paths;ms.control_paths=lambda _:set()
try:F=ms.iso_features(C,ROOT/'outputs/logprobs_always.parquet',CAPS)
finally:ms.control_paths=old
idx=F.set_index(['path','teacher']);a=np.full((len(S),4,len(T),2),np.nan)
for i,s in enumerate(S):
    for j,c in enumerate(CAPS):
        for k,t in enumerate(T):
            if (paths[s],t) in idx.index:
                r=idx.loc[(paths[s],t)];a[i,j,k]=[r[f'z_{c}'],r['z_all']]
features['own_v1']=a
coverage={m:np.isfinite(a).all(axis=(1,2,3)) for m,a in features.items()}
print('DEV',dev,'UNITS',units,'COVERAGE',{m:[S[i] for i in range(N) if v[i]] for m,v in coverage.items()},flush=True)

def prior(train,test,style,floor):
    p=Y[list(train)].mean(axis=0) if style=='global' else np.full((4,len(T)),Y[list(train)].mean())
    return np.repeat(np.maximum(p,floor)[None],len(test),axis=0)
def logit(p):
    p=np.clip(p,.001,.999);return np.log(p/(1-p))
@functools.lru_cache(None)
def predict(train,test,style,method,floor):
    p=prior(train,test,style,floor)
    if method=='prior':return p
    avail=[i for i in train if coverage[method][i]]
    target=[(pos,i) for pos,i in enumerate(test) if coverage[method][i]]
    if not avail or not target:return p
    x=features[method];ptr=prior(train,tuple(avail),style,floor)
    for c in range(4):
        y=Y[avail,c].ravel()
        if len(np.unique(y))<2:continue
        X=np.column_stack([logit(ptr[:,c]).ravel(),x[avail,c].reshape(-1,x.shape[-1])])
        lr=LogisticRegression(C=1,max_iter=5000).fit(X,y)
        for pos,i in target:
            p[pos,c]=lr.predict_proba(np.column_stack([logit(p[pos,c]),x[i,c]]))[:,1]
    return p
def loss(y,p):return float(np.mean((y.max(axis=1)-(1-np.prod(1-p,axis=1)))**2))
@functools.lru_cache(None)
def inner(train,style,method,floor):
    ys=[];ps=[]
    for u in units:
        te=tuple(i for i in u if i in train);tr=tuple(i for i in train if i not in te)
        if te and tr:ys.append(Y[list(te)]);ps.append(predict(tr,te,style,method,floor))
    return loss(np.concatenate(ys),np.concatenate(ps))
methods=['prior','own_v1','likelihood','capcontrast','tstat','qwen']
def choose(train,styles,method_list=methods):
    choices=[(inner(train,st,m,f),st,m,f) for st in styles for m in method_list for f in ([0.] if m=='prior' else [0.,.03])]
    best=min(x[0] for x in choices)
    near=[x for x in choices if x[0]<=best+.005]
    return min(near,key=lambda q:(0 if q[2]=='prior' else features[q[2]].shape[-1],q[3],q[0],q[1],q[2]))
P={};choices={}
for st in ['global','flat']:
    for m in methods:P[f'{st}/{m}']=np.zeros_like(Y,dtype=float)
    P[f'{st}/selected']=np.zeros_like(Y,dtype=float)
P['both/selected']=np.zeros_like(Y,dtype=float)
for u in units:
    tr=tuple(i for i in range(N) if i not in u)
    for name,out in P.items():
        st,m=name.split('/')
        if m=='selected':_,st,m,f=choose(tr,['global','flat'] if st=='both' else [st])
        else:f=0. if m in ('prior','own_v1') else min([0.,.03],key=lambda f:(inner(tr,st,m,f),f))
        out[list(u)]=predict(tr,u,st,m,f)
        choices.setdefault(name,[]).append(dict(held_out=[S[i] for i in u],prior=st,method=m,floor=f))
    print('FOLD_DONE',[S[i] for i in u],flush=True)
summary={'split':'held-out (dev LOO), all7/twins grouped, nested floors/method/prior selection; supervised global calibration','choices':choices,'methods':{}}
from genealogy import DistillationPrediction
for name,p in P.items():
    body={paths[s]:{c:{t:round(float(p[i,j,k]),4) for k,t in enumerate(T)} for j,c in enumerate(CAPS)} for i,s in enumerate(dev)}
    stem=name.replace('/','_');file=O/f'iso_nested_{stem}.json';file.write_text(json.dumps(body,indent=1))
    r=DistillationPrediction(ms.to_client(body)).submit(dry_run=True)
    d=dict(score=float(r.public_score),student_scores=dict(r.public_student_scores),teacher_brier=loss(Y,p),cap_brier=float(np.mean((Y-p)**2)),file=str(file))
    summary['methods'][name]=d
    print('HELD_OUT_DEV_LOO',name,json.dumps(d),flush=True)
    (O/'isolation_nested_summary.json').write_text(json.dumps(summary,indent=1))
for st in ['global','flat','both']:
    fit=choose(tuple(range(N)),['global','flat'] if st=='both' else [st]);_,style,m,f=fit
    p=predict(tuple(range(N)),tuple(range(len(S))),style,m,f)
    body={paths[s]:{c:{t:round(float(p[i,j,k]),4) for k,t in enumerate(T)} for j,c in enumerate(CAPS)} for i,s in enumerate(S)}
    (O/f'iso_production_{st}.json').write_text(json.dumps(body,indent=1))
    summary.setdefault('production',{})[st]=dict(prior=style,method=m,floor=f,inner_teacher_brier=fit[0])
np.savez_compressed(O/'isolation_nested_predictions.npz',Y=Y,students=np.array(dev),teachers=np.array(T),**{k.replace('/','_'):v for k,v in P.items()})
(O/'isolation_nested_summary.json').write_text(json.dumps(summary,indent=1))
print('DONE',json.dumps(summary['production']),flush=True)
