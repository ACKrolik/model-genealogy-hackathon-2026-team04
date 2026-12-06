"""Same predeclared text-witness audit after own-output coverage improved."""
import json
import numpy as np
import evaluate_dev as d
from genealogy import DistillationPrediction

summary={'split':'held-out (dev LOO), all 7 dev; nested prior-floor choice, fixed C=1; updated own-output coverage','methods':{}}
for method in ['global_prior','tfidf_iso','scout_iso']:
    P=np.zeros_like(d.Y,dtype=float); choices=[]
    for u in d.units:
        train=tuple(i for i in range(len(d.S)) if i not in u)
        floor=0. if method=='global_prior' else min([0.,.03],key=lambda fl:(d.inner_loss(train,method,fl),fl))
        P[list(u)]=d.predict(train,u,method,floor)
        choices.append({'held_out':[d.S[i] for i in u],'floor':floor})
    body={d.paths[s]:{cap:{t:round(float(P[i,j,k]),4) for k,t in enumerate(d.T)} for j,cap in enumerate(d.CAPS)} for i,s in enumerate(d.S)}
    file=d.O/f'{method}_dev_loo.json';file.write_text(json.dumps(body,indent=1))
    res={'cap_brier':d.brier(d.Y,P),'teacher_brier':d.brier(d.Y,P,True),'choices':choices,'file':str(file)}
    res['dry_run_score']=float(DistillationPrediction(d.ms.to_client(body)).submit(dry_run=True).public_score)
    summary['methods'][method]=res
    print('HELD_OUT_DEV_LOO',method,json.dumps(res),flush=True)
    (d.O/'text_update_summary.json').write_text(json.dumps(summary,indent=1))
