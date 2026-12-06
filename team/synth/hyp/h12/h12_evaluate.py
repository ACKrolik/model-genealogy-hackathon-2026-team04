"""Preregistered, strictly nested seven-dev grouped LOO. Never load lockbox features.

Teacher-only disagreement selection. Fold-admitted base references, no cohort fit
outside folds. Baselines: family prior and fold-fitted #4-style cc. Missing 70B
falls back to each training prior in both arms. Only dry_run=True is permitted.
"""
import argparse, collections, functools, json, os, pathlib, sys, warnings
import numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
ROOT=pathlib.Path.home()/'model-genealogy/lineage';HERE=pathlib.Path(__file__).parent
PANEL=os.environ.get('H12_PANEL')
ERROR_PANEL=PANEL in ('error','error_partial')
PARTIAL=PANEL=='error_partial'
if ERROR_PANEL:HERE=HERE/PANEL
sys.path.insert(0,str(ROOT/'src'))
from common import cfg,all_students,teacher_names
C=cfg();T=teacher_names(C);CAPS=['reasoning','math','IF','agentic'];ST={s['name']:s for s in all_students(C)}
PATH={s:d['path'] for s,d in ST.items()};NAME={p:s for s,p in PATH.items()};FAM={s:d.get('family') for s,d in ST.items()}
KEY=json.loads((ROOT/'data/public_key_dev.json').read_text());S=sorted(NAME[p] for p in KEY)
assert len(S)==7 and not {'fc7a68f0','d3b3835d'}&set(S)
Y=np.array([[[int(KEY[PATH[s]]['ground_truth'].get(c,{}).get(t,0)) for t in T] for c in CAPS] for s in S])
UNITS=[tuple(S.index(s) for s in ['5ea7dcfd','397bf05a'])]+[(i,) for i,s in enumerate(S) if s not in ['5ea7dcfd','397bf05a']]
UNIT_OF={i:u for u in UNITS for i in u}
BASE={'gemma4_unified_text':'1332faaf','gemma4_text':'f1321ca9','gpt_oss':'base_gpt_oss'}
warnings.filterwarnings('ignore',category=RuntimeWarning)
def zs(x):return (x-x.mean(-1,keepdims=True))/(x.std(-1,keepdims=True)+1e-8)
def logit(p):p=np.clip(p,.001,.999);return np.log(p/(1-p))
# Read only dev checkpoints and explicit undistilled public references.
probes={r['id']:r for r in map(json.loads,(HERE/'h12_prompts.jsonl').read_text().splitlines())}
saved={}
for r in map(json.loads,(HERE/'teachers.jsonl').read_text().splitlines()):
    if r.get('answer') is not None:saved[r['teacher'],r['id'],r['sample']]=r
counts=collections.defaultdict(lambda:np.zeros(4))
for (t,p,k),r in saved.items():counts[t,p][r['answer']]+=1
minimum_teachers=4 if PARTIAL else len(T)
ids=sorted(p for p in probes if sum(counts[t,p].sum()>=3 for t in T)>=minimum_teachers)
assert len(ids)>0,'No complete teacher-disagreement panel yet'
DIST=np.array([[(counts[t,p]+.1)/(counts[t,p].sum()+.4) for t in T] for p in ids])
DISAGREE=((DIST-DIST.mean(1,keepdims=True))**2).sum(-1).mean(1)
if ERROR_PANEL:
    WRONG=np.ones((len(ids),4),dtype=bool)
    WRONG[np.arange(len(ids)),['ABCD'.index(probes[p]['gold']) for p in ids]]=False
    OBS=np.array([[counts[t,p] for t in T] for p in ids])
    ERROR_OBSERVED=OBS.sum(-1)>=3
    OBS=OBS*ERROR_OBSERVED[:,:,None]
    ERROR_COUNTS=OBS*WRONG[:,None,:]
    N_ERRORS=ERROR_COUNTS.sum(-1,keepdims=True)
    ERROR_RATE=N_ERRORS[:,:,0]/np.maximum(OBS.sum(-1),1)
    RATE_CENTERED=(ERROR_RATE-ERROR_RATE.sum(1,keepdims=True)/ERROR_OBSERVED.sum(1,keepdims=True))*ERROR_OBSERVED
    POOLED_ERROR=(ERROR_COUNTS.sum(1)+WRONG*.5)/(N_ERRORS.sum(1)+1.5)
    WRONG_IDENTITY=(ERROR_COUNTS-N_ERRORS*POOLED_ERROR[:,None,:])/(N_ERRORS+2.)
    WRONG_IDENTITY=(WRONG_IDENTITY-WRONG_IDENTITY.sum(1,keepdims=True)/ERROR_OBSERVED.sum(1)[:,None,None])*ERROR_OBSERVED[:,:,None]
    ERROR_SUPPORT=((N_ERRORS[:,:,0]>0).sum(1)>=2)&((ERROR_COUNTS.sum(1)>0).sum(1)>=2)
    ERROR_DISAGREE=(WRONG_IDENTITY**2).sum(-1).mean(1)
    print('TEACHER_ONLY_ERROR_COVERAGE',dict(collections.Counter(probes[p]['category'] for j,p in enumerate(ids) if ERROR_SUPPORT[j])),flush=True)
def read_student_choices(s):
    f=HERE/f'student_{s}.jsonl'
    if f.exists():
        rs={r['id']:r for r in map(json.loads,f.read_text().splitlines())}
        return np.array([rs[p]['probs'] if p in rs else [np.nan]*4 for p in ids]),[rs[p]['option_mass'] for p in ids if p in rs]
    return None, None

CHOICES={};MASS={}
for s in set(S)|set(BASE.values()):
    values, mass=read_student_choices(s)
    if values is not None:
        CHOICES[s]=values;MASS[s]=mass
print('COVERAGE',len(ids),'complete prompts',dict(collections.Counter(probes[p]['category'] for p in ids)),'student_rows',{s:int(np.isfinite(v).all(1).sum()) for s,v in CHOICES.items()},'option_mass_median',{s:float(np.median(v)) for s,v in MASS.items() if len(v)},flush=True)

@functools.lru_cache(None)
def features(method,roster=None,refs=None):
    mode,metric,fraction,pool=method
    if mode!='isolation' and refs is None:raise ValueError('Base-referenced features require explicit fold-admitted references')
    roster=S if roster is None else roster
    out=np.full((len(roster),4,len(T),2 if mode=='isolation' else 4),np.nan)
    useids=[]
    for cat in CAPS:
        contrast=ERROR_DISAGREE if mode in ['wrong_identity','wrong_rate'] else DISAGREE
        ix=[j for j,p in enumerate(ids) if probes[p]['category']==cat and (ERROR_SUPPORT[j] if mode in ['wrong_identity','wrong_rate'] else DISAGREE[j]>.005) and (mode!='error' or probes[p].get('gold') is not None)]
        ix=sorted(ix,key=lambda j:contrast[j],reverse=True)[:max(1,int(len(ix)*fraction))];useids+=ix
    for i,s in enumerate(roster):
        probabilities=CHOICES.get(s)
        if probabilities is None:probabilities,_=read_student_choices(s)
        if probabilities is None:continue
        student=probabilities;teacher=DIST.copy()
        if mode in ['base','error','wrong_identity','wrong_rate']:
            b=BASE.get(FAM[s]);
            if b not in refs or b not in CHOICES:continue
            student=student-CHOICES[b]
        if mode=='error':
            for j,p in enumerate(ids):
                gold=probes[p].get('gold')
                if gold is not None:teacher[j,:,'ABCD'.index(gold)]=0
        teacher=teacher-teacher.mean(1,keepdims=True)
        if metric=='log':
            student=np.log(np.clip(probabilities,1e-6,1))
            if mode in ['base','error']:student-=np.log(np.clip(CHOICES.get(BASE.get(FAM[s]),np.full_like(student,np.nan)),1e-6,1))
        elif metric=='cosine':
            student=student-student.mean(-1,keepdims=True);student/=np.linalg.norm(student,axis=-1,keepdims=True)+1e-6
            teacher/=np.linalg.norm(teacher,axis=-1,keepdims=True)+1e-6
        if mode=='wrong_identity':
            student=np.where(WRONG,probabilities,0)
            base=np.where(WRONG,CHOICES.get(b,np.full_like(student,np.nan)),0)
            student=student/np.maximum(student.sum(-1,keepdims=True),1e-9)
            base=base/np.maximum(base.sum(-1,keepdims=True),1e-9)
            raw=((student-base)[:,None,:]*WRONG_IDENTITY).sum(-1)
        elif mode=='wrong_rate':
            raw=(student*WRONG).sum(-1)[:,None]*RATE_CENTERED
        else:
            raw=(student[:,None,:]*teacher).sum(-1)
        for j,cat in enumerate(CAPS):
            vals=[];rawvals=[]
            for c in [cat,'all']:
                ix=[q for q in useids if c=='all' or probes[ids[q]]['category']==c]
                if PARTIAL:
                    measured=np.where(ERROR_OBSERVED[ix],raw[ix],np.nan)
                    exposure=np.isfinite(measured).sum(0)
                    support=exposure>=3
                    r=np.where(support,np.nansum(measured,0)/np.maximum(exposure,1),0.)
                    standardized=np.zeros(len(T));standardized[support]=zs(r[support])
                else:
                    valid=[q for q in ix if np.isfinite(raw[q]).all()]
                    r=raw[valid].mean(0) if valid else np.full(len(T),np.nan)
                    standardized=zs(r)
                vals.append(standardized);rawvals.append(10*r)
            out[i,j]=np.stack(vals if mode=='isolation' else vals+rawvals,-1)
            if pool=='all':
                out[i,j,:,0]=out[i,j,:,1]
                if mode!='isolation':out[i,j,:,2]=out[i,j,:,3]
    return out

def admitted_refs(train):
    return tuple(sorted(ref for ref in BASE.values() if ref not in S or S.index(ref) in train))

def can_use_reference(index,train):
    name=S[index]
    return name in CHOICES and BASE.get(FAM[name]) in admitted_refs(train) and BASE.get(FAM[name]) in CHOICES

def method_features(method,train):
    if method[0]=='isolation':return features(method)
    out=features(method,refs=admitted_refs(train)).copy()
    for index in train:
        narrower=tuple(j for j in train if j not in UNIT_OF[index])
        if not can_use_reference(index,narrower):out[index]=np.nan
    return out

# Matching #4 baseline: raw log-probs, then peer centering fitted within train.
lp=pd.read_parquet(ROOT/'outputs/logprobs_always.parquet');lp=lp[lp.model.astype(str).isin(S)].copy();lp['model']=lp.model.astype(str)
RAW=np.full((len(S),5,len(T)),np.nan)
for i,s in enumerate(S):
    for j,c in enumerate(CAPS+['all']):
        g=lp[(lp.model==s)&((lp.category==c) if c!='all' else True)].groupby('teacher').mean_lp.mean();RAW[i,j]=g.reindex(T).values
@functools.lru_cache(None)
def ccfeatures(train):
    out=np.full((len(S),4,len(T),4),np.nan)
    for i,s in enumerate(S):
        if not np.isfinite(RAW[i]).any():continue
        peers=[q for q in train if q!=i and FAM[S[q]]==FAM[s] and np.isfinite(RAW[q]).any()]
        if not peers:peers=[q for q in train if q!=i and np.isfinite(RAW[q]).any()]
        if not peers:continue
        a=RAW[i]-np.nanmean(RAW[peers],0);z=zs(a);rk=np.stack([pd.Series(v).rank(pct=True).values for v in a])
        for j in range(4):out[i,j]=np.stack([z[j],z[4],rk[j],rk[4]],-1)
    return out
def prior(train,test,floor,globalprior=False,crossfit=False):
    out=[]
    for i in test:
        admissible=[q for q in train if not crossfit or q not in UNIT_OF[i]]
        gp=np.maximum(Y[admissible].mean(0),floor)
        peers=[] if globalprior else [q for q in admissible if FAM[S[q]]==FAM[S[i]]]
        out.append((Y[peers].sum(0)+gp)/(len(peers)+1))
    return np.array(out)
@functools.lru_cache(None)
def predict(train,test,base,method,floor):
    globalprior=(base in ['global','global_lr']);p=prior(train,test,floor,globalprior);ptr=prior(train,train,floor,globalprior,crossfit=True)
    if method is None and base in ['prior','global']:return p
    # Coverage-matched calibration-only null. A zero feature cannot name teachers.
    # All arms fit exactly the same six runnable dev students; fe remains prior.
    constant=np.zeros((len(S),4,len(T),1))
    for i,s in enumerate(S):
        if s not in CHOICES:constant[i]=np.nan
    parts=[constant]
    if base in ['cc','cc_wrong_rate']:parts.append(ccfeatures(train))
    rate_base=base in ['prior_wrong_rate','cc_wrong_rate']
    if rate_base:parts.append(method_features(('wrong_rate','dot',1.,'cap'),train))
    if method is not None:parts.append(method_features(method,train))
    x=np.concatenate(parts,-1)
    for j,cat in enumerate(CAPS):
        av=[i for i in train if S[i] in CHOICES]
        if not av:continue
        y=Y[av,j].reshape(-1)
        if len(np.unique(y))<2:continue
        pos=[train.index(i) for i in av]
        xx=np.column_stack([logit(ptr[pos,j]).reshape(-1),np.nan_to_num(x[av,j]).reshape(-1,x.shape[-1])])
        lr=LogisticRegression(C=1,max_iter=2000).fit(xx,y)
        for z,i in enumerate(test):
            if S[i] in CHOICES:p[z,j]=lr.predict_proba(np.column_stack([logit(p[z,j]),np.nan_to_num(x[i,j])]))[:,1]
    result=np.where(p>=.005,np.round(p,4),0.)
    choice_based=method is not None and method[0]!='isolation'
    if rate_base or choice_based:
        missing=[position for position,index in enumerate(test) if not can_use_reference(index,train)]
        if missing:
            null_base={'prior_wrong_rate':'prior_lr','cc_wrong_rate':'cc'}.get(base,base)
            missing_indices=tuple(test[position] for position in missing)
            result[missing]=predict(train,missing_indices,null_base,None,floor)
    return result
def loss(y,p):
    # Fixed teacher-max Brier objective, not the unknown official score.
    return float(np.mean((y.max(1)-p.max(1))**2))
@functools.lru_cache(None)
def inner(train,base,m,f):
    ys=[];ps=[]
    for u in UNITS:
        te=tuple(i for i in u if i in train);tr=tuple(i for i in train if i not in te)
        if te and tr:ys.append(Y[list(te)]);ps.append(predict(tr,te,base,m,f))
    return loss(np.concatenate(ys),np.concatenate(ps))
def run(score):
    variants=lambda mode:[(mode,metric,fraction,pool) for metric in ['dot','log','cosine'] for fraction in [.5,1.] for pool in ['cap','all']]
    arms={'prior':('prior',[None]),'prior_lr':('prior_lr',[None]),'cc':('cc',[None]),'global':('global',[None]),'global_lr':('global_lr',[None]),'short_base':('prior_lr',[None]+variants('base')),'short_cc':('cc',[None]+variants('base')),'short_isolation':('global_lr',[None]+variants('isolation')),'error_inheritance':('prior_lr',[None]+variants('error'))}
    if ERROR_PANEL:
        identity=[('wrong_identity','dot',frac,pool) for frac in [.5,1.] for pool in ['cap','all']]
        arms={'prior_lr':('prior_lr',[None]),'cc':('cc',[None]),'error_rate':('prior_wrong_rate',[None]),'error_rate_cc':('cc_wrong_rate',[None]),'error_identity':('prior_wrong_rate',[None]+identity),'error_identity_cc':('cc_wrong_rate',[None]+identity)}
    results={};oof={}
    matched={'short_base':'prior_lr','short_cc':'cc','error_inheritance':'prior_lr',
             'error_rate':'prior_lr','error_rate_cc':'cc','error_identity':'error_rate',
             'error_identity_cc':'error_rate_cc'}
    for label,(base,opts) in arms.items():
        p=np.zeros_like(Y,dtype=float);choices=[]
        for u in UNITS:
            tr=tuple(i for i in range(len(S)) if i not in u)
            candidates=[(inner(tr,base,m,f),m,f) for m in opts for f in [0.,.03]];best=min(q[0] for q in candidates)
            near=[q for q in candidates if q[0]<=best+.002]
            _,m,f=min(near,key=lambda q:(q[1] is not None,q[2],q[0],str(q[1])))
            p[list(u)]=predict(tr,u,base,m,f)
            if label in matched:
                for index in u:
                    if not can_use_reference(index,tr):p[index]=oof[matched[label]][index]
            choices.append(dict(held_out=[S[i] for i in u],variant=m,floor=f,admitted_refs=admitted_refs(tr)))
        body={PATH[s]:{c:{t:float(p[i,j,k]) for k,t in enumerate(T)} for j,c in enumerate(CAPS)} for i,s in enumerate(S)}
        (HERE/f'{label}_dev_loo.json').write_text(json.dumps(body,indent=1));oof[label]=p
        r=dict(split='held-out (dev LOO); nested method/floor; all7, twins together; no oracle control zeros',cap_brier=float(np.mean((Y-p)**2)),teacher_max_brier=loss(Y,p),auc=float(roc_auc_score(Y.ravel(),p.ravel())),choices=choices)
        if score:
            from genealogy import DistillationPrediction
            result=DistillationPrediction(body).submit(dry_run=True)
            r.update(score=float(result.public_score),per_student=result.public_student_scores)
        results[label]=r;print('HELD_OUT_DEV_LOO',label,json.dumps(r),flush=True)
        (HERE/'evaluation.json').write_text(json.dumps(dict(complete_prompts=len(ids),results=results),indent=1))
    np.savez(HERE/'oof.npz',Y=Y,students=np.array(S),teachers=np.array(T),**oof)
if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--score',action='store_true');a=ap.parse_args();run(a.score)
