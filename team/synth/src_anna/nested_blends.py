"""Audit blend.py with dev-only, nested grouped prior offsets and all folds.

#4 remains the production offset; held-out dev offsets must be re-estimated.
Beta selection uses inner held-out prior predictions rather than fitting to
priors that include each training student's own labels.
"""
import json
import numpy as np
from sklearn.metrics import roc_auc_score
import evaluate_dev as d
from genealogy import DistillationPrediction

grid = np.array([0,.05,.1,.15,.2,.3,.4,.5,.6,.8,1,1.25,1.5,2,2.5,3.])
def sigmoid(x): return 1/(1+np.exp(-x))
def fit_beta(p,e,y):
    losses=[]
    for beta in grid:
        q=sigmoid(d.logit(p)+beta*e)
        q=np.clip(np.where(p==0,0,q),1e-6,1-1e-6)
        losses.append(float(-np.mean(y*np.log(q)+(1-y)*np.log1p(-q))))
    return float(grid[np.argmin(losses)])

summary={'split':'held-out (dev LOO), all 7 dev; no oracle controls, missing evidence=0; beta tuned using INNER grouped-LOO priors',
         'production_offset':'outputs/official/o4_liftcc_reffree.json (never used for held-out dev cells)', 'methods':{}}
for method in ['prior','blend_cc','blend_oof']:
    evidence = np.zeros_like(d.Y,dtype=float) if method=='prior' else np.nan_to_num(d.features['lift_cc' if method=='blend_cc' else 'lift_oof'][...,0])
    P=np.zeros_like(d.Y,dtype=float); choices=[]
    for u in d.units:
        train=tuple(i for i in range(len(d.S)) if i not in u)
        pte=d.prior(train,u,'prior',0.)
        if method=='prior': beta=0.
        else:
            ip=[]; ie=[]; iy=[]
            for v in d.units:
                te=tuple(i for i in v if i in train)
                tr=tuple(i for i in train if i not in te)
                if te and tr:
                    ip.append(d.prior(tr,te,'prior',0.)); ie.append(evidence[list(te)]); iy.append(d.Y[list(te)])
            beta=fit_beta(np.concatenate(ip),np.concatenate(ie),np.concatenate(iy))
        pred=sigmoid(d.logit(pte)+beta*evidence[list(u)])
        # Missing evidence and beta=0 preserve exact prior including zero cells.
        pred=np.where((evidence[list(u)]==0)|(beta==0)|(pte==0),pte,pred)
        P[list(u)]=pred
        choices.append({'held_out':[d.S[i] for i in u],'beta':beta})
    body={d.paths[s]:{cap:{t:round(float(P[i,j,k]),4) for k,t in enumerate(d.T)} for j,cap in enumerate(d.CAPS)} for i,s in enumerate(d.S)}
    f=d.O/f'{method}_nested_dev_loo.json';f.write_text(json.dumps(body,indent=1))
    res={'cap_brier':d.brier(d.Y,P),'teacher_brier':d.brier(d.Y,P,True),'auc':float(roc_auc_score(d.Y.ravel(),P.ravel())),
         'choices':choices,'file':str(f)}
    res['dry_run_score']=float(DistillationPrediction(d.ms.to_client(body)).submit(dry_run=True).public_score)
    summary['methods'][method]=res
    print('HELD_OUT_DEV_LOO',method,json.dumps(res),flush=True)
    (d.O/'nested_blends_summary.json').write_text(json.dumps(summary,indent=1))
