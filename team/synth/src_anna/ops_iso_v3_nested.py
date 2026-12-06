"""Predeclared ISO v3 rungs; nested grouped dev LOO, pinned incumbent base."""
import functools, hashlib, json, pathlib, shutil, sys
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from common import ROOT,cfg,all_students,teacher_names
import make_submission_iso_v3 as ms

O=ROOT/'outputs/anna_runs/r8';O.mkdir(parents=True,exist_ok=True)
C=cfg();C['answer_key']='data/public_key_dev.json'
roster=all_students(C);paths={s['name']:s['path'] for s in roster}
K=json.loads((ROOT/'data/public_key_dev.json').read_text())
dev=sorted(s for s,p in paths.items() if p in K);S=dev+sorted(set(paths)-set(dev));N=len(dev)
assert N==7 and not {'fc7a68f0','d3b3835d'}&set(dev)
CAPS=['reasoning','math','IF','agentic'];T=teacher_names(C)
Y=np.array([[[int(K[paths[s]]['ground_truth'].get(c,{}).get(t,0)) for t in T] for c in CAPS] for s in dev])
units=[tuple(dev.index(s) for s in ('5ea7dcfd','397bf05a'))]+[(i,) for i,s in enumerate(dev) if s not in ('5ea7dcfd','397bf05a')]
files=[ROOT/'outputs'/f for f in ['isolation_features.csv','ref_iso.csv','minkpp_iso.csv','tfidf_iso.csv','synth_judge_iso.csv','shared_mistake_iso.csv']]
files.append(ROOT/'outputs/anna_runs/r7/fingerprint_greedy_iso.csv')
# The historical canonical selfref file is v1. Never relabel it as k128.
sr=pathlib.Path.home()/'selfref/shards_v3_k128'
sf=sorted(sr.glob('*.parquet'))
if sf:
    import importlib.util
    spec=importlib.util.spec_from_file_location('ops_sr',pathlib.Path.home()/'selfref/selfref_v3.py');mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
    raw=pd.concat([pd.read_parquet(f) for f in sf],ignore_index=True)
    feat=mod.features(raw);target=O/'selfref_k128_iso.csv';feat.to_csv(target,index=False);files.append(target)
    print('SELFREF_K128_COVERAGE',sorted(raw.student.unique()),flush=True)
sys.path.insert(0,str(ROOT/'src_anna'))  # selfref's module adds src; use Anna's load_scores backend here
missing_inputs=[str(f) for f in files if not f.exists()]
snap=O/'inputs';snap.mkdir(exist_ok=True)
sources={}
for f in list(files):
    if f.exists():
        target=snap/f.name;shutil.copyfile(f,target);sources[str(target)]=str(f)
files=[pathlib.Path(f) for f in sources]
E,groups=ms.load_extra([str(f) for f in files],C,T)
ms.FLAT_PRIOR=False;ms.DEV_PATHS=set(K);ms.LADDER=['qwen_l2b','minkpp','tfidf','selfref','synth_judge','shared_mistake:minor_z+fingerprint_greedy:fmt_z'];ms.ONLY_LADDER=True
old=ms.control_paths;ms.control_paths=lambda _:set()
try:F=ms.iso_features(C,ROOT/'outputs/logprobs_always.parquet',CAPS)
finally:ms.control_paths=old
fam={p:'global' for p in paths.values()};const=lambda p:lambda f,c,t:.1
designs={c:ms.design(F,E,groups,None,const,fam,c) for c in CAPS}
sets=ms.feature_sets(True,groups,designs[CAPS[0]])
features={};coverage={};used={}
for name,cols in sets.items():
    # V0 is the exact #5 own-likelihood implementation, not the slightly
    # different LYRA raw_z CSV analogue. All rungs share this pinned base.
    cols=['z_cap','z_all']+[c for c in cols if c!='prior_logit' and not c.startswith('isolation:raw_z')]
    cols=list(dict.fromkeys(cols));a=np.full((len(S),4,len(T),len(cols)),np.nan)
    for j,cap in enumerate(CAPS):
        lookup=designs[cap].set_index(['path','teacher'])
        for i,s in enumerate(S):
            for k,t in enumerate(T):
                if (paths[s],t) in lookup.index:
                    row=lookup.loc[(paths[s],t)];a[i,j,k]=[row.get(col,np.nan) for col in cols]
    features[name]=a;coverage[name]=np.isfinite(a).all(axis=(1,2,3));used[name]=cols
base='V0_base#5';base_cov=coverage[base][:N]
skipped={}
for name in list(features):
    missing=[dev[i] for i in range(N) if base_cov[i] and not coverage[name][i]]
    if missing:
        skipped[name]=missing;del features[name]
print('ELIGIBLE',list(features),'SKIPPED',skipped,flush=True)
def prior(tr,te,floor):return np.repeat(np.maximum(Y[list(tr)].mean(0),floor)[None],len(te),axis=0)
def logit(p):p=np.clip(p,.001,.999);return np.log(p/(1-p))
@functools.lru_cache(None)
def predict(tr,te,name,floor):
    p=prior(tr,te,floor);avail=[i for i in tr if coverage[name][i]];x=features[name]
    if not avail:return p
    pt=prior(tr,tuple(avail),floor)
    for c in range(4):
        y=Y[avail,c].ravel()
        if np.unique(y).size<2:continue
        xx=np.column_stack([logit(pt[:,c]).ravel(),x[avail,c].reshape(-1,x.shape[-1])])
        model=LogisticRegression(C=1,max_iter=5000).fit(xx,y)
        for pos,i in enumerate(te):
            if coverage[name][i]:p[pos,c]=model.predict_proba(np.column_stack([logit(p[pos,c]),x[i,c]]))[:,1]
    return p
def loss(y,p):return float(np.mean((y.max(1)-(1-np.prod(1-p,axis=1)))**2))
@functools.lru_cache(None)
def inner(tr,name,floor):
    yy=[];pp=[]
    for u in units:
        te=tuple(i for i in u if i in tr);rr=tuple(i for i in tr if i not in te)
        if te and rr:yy.append(Y[list(te)]);pp.append(predict(rr,te,name,floor))
    return loss(np.concatenate(yy),np.concatenate(pp))
def choose(tr):
    opts=[(inner(tr,n,f),n,f) for n in features for f in [0.,.03]];best=min(o[0] for o in opts)
    return min([o for o in opts if o[0]<=best+.005],key=lambda q:(features[q[1]].shape[-1],q[2],q[0],q[1]))
P={n:np.zeros_like(Y,dtype=float) for n in features};P['nested_selected']=np.zeros_like(Y,dtype=float);choices={n:[] for n in P}
for u in units:
    tr=tuple(i for i in range(N) if i not in u)
    for n in P:
        if n=='nested_selected':_,method,floor=choose(tr)
        else:method=n;floor=min([0.,.03],key=lambda f:(inner(tr,n,f),f))
        P[n][list(u)]=predict(tr,u,method,floor);choices[n].append(dict(held_out=[dev[i] for i in u],method=method,floor=floor))
summary=dict(split='held-out (dev LOO), all7/twins grouped, nested floors/rungs, controls ordinary; weights-only exact fold prior',choices=choices,skipped=skipped,columns={n:used[n] for n in features},methods={},input_sources=sources,missing_inputs=missing_inputs,input_sha256={str(f):hashlib.sha256(f.read_bytes()).hexdigest() for f in files})
from genealogy import DistillationPrediction
for name,p in P.items():
    body={paths[s]:{c:{t:round(float(p[i,j,k]),4) for k,t in enumerate(T)} for j,c in enumerate(CAPS)} for i,s in enumerate(dev)}
    assert set(body)==set(K)
    tag=name.replace('/','_').replace('#','').replace('+','_').replace(':','_')
    f=O/(tag+'.json');f.write_text(json.dumps(body,indent=1))
    r=DistillationPrediction(ms.to_client(body)).submit(dry_run=True)
    summary['methods'][name]=dict(score=float(r.public_score),student_scores=dict(r.public_student_scores),teacher_brier=loss(Y,p),cap_brier=float(np.mean((Y-p)**2)))
    print('HELD_OUT_DEV_LOO',name,json.dumps(summary['methods'][name]),flush=True)
    (O/'summary.json').write_text(json.dumps(summary,indent=1))
assert abs(summary['methods'][base]['score']-64.6219)<.02,'INVALID: incumbent baseline drift'
fit=choose(tuple(range(N)));_,method,floor=fit
prod=predict(tuple(range(N)),tuple(range(len(S))),method,floor)
(O/'production.json').write_text(json.dumps({paths[s]:{c:{t:round(float(prod[i,j,k]),4) for k,t in enumerate(T)} for j,c in enumerate(CAPS)} for i,s in enumerate(S)},indent=1))
summary['production']=dict(method=method,floor=floor,inner_teacher_brier=fit[0]);summary['gate_66_62']=summary['methods']['nested_selected']['score']>=66.62
np.savez_compressed(O/'predictions.npz',Y=Y,students=np.array(dev),teachers=np.array(T),**P)
(O/'summary.json').write_text(json.dumps(summary,indent=1));print('DONE',json.dumps(summary['production']),'GATE',summary['gate_66_62'],flush=True)
