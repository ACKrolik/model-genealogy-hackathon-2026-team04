"""Operator audit: full dev-only nested grouped LOO; never read hidden labels.

This is separate from Anna's evaluators. No oracle control overrides, no dropped
students, fixed C=1; any floor/method choice uses inner grouped LOO only.
"""
import argparse, functools, json, pathlib, warnings
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
import make_submission as ms
from common import ROOT, cfg, all_students, teacher_names

warnings.filterwarnings('ignore', category=FutureWarning)
CAPS = ['reasoning', 'math', 'IF', 'agentic']
c = cfg(); T = teacher_names(c); students = all_students(c)
paths = {s['name']: s['path'] for s in students}
names = {v:k for k,v in paths.items()}
key = json.loads((ROOT/'data/public_key_dev.json').read_text())
S = sorted(names[p] for p in key)
assert len(S) == 7 and not {'fc7a68f0','d3b3835d'} & set(S)
Y = np.array([[[int(key[paths[s]]['ground_truth'].get(cap,{}).get(t,0)) for t in T] for cap in CAPS] for s in S])
units = [tuple(S.index(s) for s in ('5ea7dcfd','397bf05a'))] + [(i,) for i,s in enumerate(S) if s not in ('5ea7dcfd','397bf05a')]
families = {s['name']:s.get('family') for s in students}
O = ROOT/'outputs/anna_runs/r3'; O.mkdir(parents=True, exist_ok=True)
print('DEV', S, 'FOLDS', [[S[i] for i in u] for u in units], flush=True)

# Unsupervised feature extraction is fixed; none of these steps reads labels.
Flegacy = ms.lift_features(c, ROOT/'outputs/logprobs_always.parquet', CAPS, reference_free=True)
old_ctrl = ms.control_paths
try:
    # Controls are ordinary held-out students: use their own likelihoods if present.
    ms.control_paths = lambda _: set()
    Fiso = ms.iso_features(c, ROOT/'outputs/logprobs_always.parquet', CAPS)
finally:
    ms.control_paths = old_ctrl

def wide_array(frame, columns):
    lookup = frame.set_index(['path','teacher'])
    out = np.full((len(S),4,len(T),len(columns)), np.nan)
    for i,s in enumerate(S):
        for j,cap in enumerate(CAPS):
            for k,t in enumerate(T):
                if (paths[s],t) in lookup.index:
                    r = lookup.loc[(paths[s],t)]
                    out[i,j,k] = [r.get(v.format(cap=cap),np.nan) for v in columns]
    return out

features = {
    'lift': wide_array(Flegacy,['z_{cap}','z_all']),
    'lift_cc': wide_array(Flegacy,['cc_{cap}','cc_all','rk_{cap}','rk_all']),
    'lift_oof': wide_array(Flegacy,['oof_{cap}','oof_all']),
    'lift_oof+cc': wide_array(Flegacy,['oof_{cap}','oof_all','cc_{cap}','cc_all']),
    'iso_raw': wide_array(Fiso,['z_{cap}','z_all']),
    'iso_zlib': wide_array(Fiso,['isozl_{cap}','isozl_all']),
    'iso_raw+zlib': wide_array(Fiso,['z_{cap}','z_all','isozl_{cap}','isozl_all']),
}
for method,file,cols in [
    ('lyra_iso','isolation_features.csv',['raw_z','xcap_z']),
    ('tfidf_iso','anna_runs/r2/tfidf_isolation_features.csv',['tfidf_z']),
    ('scout_iso','anna_runs/r2/scout_isolation_features.csv',['scout_z'])]:
    frame = pd.read_csv(ROOT/'outputs'/file, dtype={'student':str})
    if method == 'tfidf_iso':
        cols = [v for v in ['tfidf_z','tfidf_raw_z','tfidf_p','tfidf_c'] if v in frame][:1]
        assert cols, frame.columns.tolist()
    frame = frame[frame.category.isin(CAPS)].copy()
    arr = np.full((len(S),4,len(T),len(cols)),np.nan)
    for i,s in enumerate(S):
        for j,cap in enumerate(CAPS):
            for k,t in enumerate(T):
                q = frame[(frame.student==s)&(frame.category==cap)&(frame.teacher==t)]
                if len(q): arr[i,j,k] = q.iloc[0][cols].astype(float).values
    features[method] = arr
print('FEATURE_COVERAGE', {m:[s for i,s in enumerate(S) if np.isfinite(x[i]).any()] for m,x in features.items()}, flush=True)

def isglobal(method): return method.startswith(('iso','lyra','tfidf','scout','global'))

def prior(train, test, method, floor):
    gp = Y[list(train)].mean(axis=0)
    if floor: gp = np.maximum(gp, floor)
    out=[]
    for i in test:
        peers = [q for q in train if families[S[q]] == families[S[i]]]
        p = gp if isglobal(method) or not peers else (Y[peers].sum(0)+gp)/(len(peers)+1)
        out.append(p)
    return np.array(out)

def logit(p):
    p = np.clip(p,.001,.999); return np.log(p/(1-p))

@functools.lru_cache(None)
def predict(train,test,method,floor):
    p = prior(train,test,method,floor)
    if method in ('prior','global_prior'): return p
    x = features[method]
    ptr = prior(train,train,method,floor)
    for cap in range(4):
        available = [i for i in train if np.isfinite(x[i,cap]).any()]
        if not available: continue
        y = Y[available,cap].reshape(-1)
        if len(np.unique(y)) < 2: continue
        positions = [train.index(i) for i in available]
        X = np.column_stack([logit(ptr[positions,cap]).reshape(-1), np.nan_to_num(x[available,cap]).reshape(-1,x.shape[-1])])
        lr = LogisticRegression(C=1,max_iter=2000).fit(X,y)
        for pos,i in enumerate(test):
            if np.isfinite(x[i,cap]).any():
                Xt = np.column_stack([logit(p[pos,cap]),np.nan_to_num(x[i,cap])])
                p[pos,cap] = lr.predict_proba(Xt)[:,1]
    return p

def brier(y,p,teacher=False):
    if teacher: y=y.max(axis=1); p=1-np.prod(1-p,axis=1)
    return float(np.mean((y-p)**2))

def inner_loss(train,method,floor):
    ys=[]; ps=[]
    for u in units:
        te=tuple(i for i in u if i in train)
        tr=tuple(i for i in train if i not in te)
        if te and tr:
            ys.append(Y[list(te)]); ps.append(predict(tr,te,method,floor))
    return brier(np.concatenate(ys),np.concatenate(ps),teacher=True)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--score', action='store_true')
    a = ap.parse_args()
    run(a)

def run(a):
    methods=['prior','lift','lift_cc','lift_oof','lift_oof+cc','global_prior','iso_raw','iso_zlib','iso_raw+zlib','lyra_iso','tfidf_iso','scout_iso']
    P={m:np.zeros_like(Y,dtype=float) for m in methods+['iso_selected']}
    choices={m:[] for m in P}
    for u in units:
        train=tuple(i for i in range(len(S)) if i not in u)
        for m in methods:
            # Prior is a fixed baseline. Tuned methods choose floor in inner LOO.
            floors=[0.] if m in ('prior','global_prior') else [0.,.03]
            fl=min(floors,key=lambda f:(inner_loss(train,m,f),f)) if len(floors)>1 else floors[0]
            P[m][list(u)] = predict(train,u,m,fl)
            choices[m].append({'held_out':[S[i] for i in u],'floor':fl})
        candidates=[(inner_loss(train,m,f),m,f) for m in ['global_prior','iso_raw','iso_zlib','iso_raw+zlib'] for f in ([0.] if m=='global_prior' else [0.,.03])]
        best=min(q[0] for q in candidates)
        near=[q for q in candidates if q[0] <= best+.005]
        _,m,fl=min(near,key=lambda q:(0 if q[1]=='global_prior' else features[q[1]].shape[-1],q[2],q[0],q[1]))
        P['iso_selected'][list(u)] = predict(train,u,m,fl)
        choices['iso_selected'].append({'held_out':[S[i] for i in u],'method':m,'floor':fl})
        print('FOLD_DONE',[S[i] for i in u],flush=True)

    summary={'split':'held-out (dev LOO), nested floor/method selection; all 7 dev, 224 cells; controls never oracle-zeroed',
             'coverage':{m:[s for i,s in enumerate(S) if np.isfinite(x[i]).any()] for m,x in features.items()}, 'methods':{},'choices':choices}
    for m,p in P.items():
        body={paths[s]:{cap:{t:round(float(p[i,j,k]),4) for k,t in enumerate(T)} for j,cap in enumerate(CAPS)} for i,s in enumerate(S)}
        file=O/f'{m.replace("+","_")}_dev_loo.json'; file.write_text(json.dumps(body,indent=1))
        r={'cap_brier':brier(Y,p),'teacher_brier':brier(Y,p,True),'auc':float(roc_auc_score(Y.ravel(),p.ravel())),
           'cap_brier_by_cap':{cap:brier(Y[:,j],p[:,j]) for j,cap in enumerate(CAPS)},'file':str(file)}
        if a.score:
            from genealogy import DistillationPrediction
            r['dry_run_score']=float(DistillationPrediction(ms.to_client(body)).submit(dry_run=True).public_score)
        summary['methods'][m]=r
        print('HELD_OUT_DEV_LOO',m,json.dumps(r),flush=True)
        (O/'nested_summary.json').write_text(json.dumps(summary,indent=1))
    np.savez_compressed(O/'dev_predictions.npz',Y=Y,students=np.array(S),teachers=np.array(T),**P)
    print('DONE',O,flush=True)

if __name__ == '__main__':
    main()
