import json, pathlib
import make_submission as ms
from genealogy import DistillationPrediction
O=pathlib.Path('../outputs/anna_runs/r3'); D={}
for name in ['global_prior_dev_loo','iso_raw_dev_loo','prior_nested_dev_loo','blend_oof_nested_dev_loo','iso_selected_dev_loo']:
 body=json.loads((O/f'{name}.json').read_text())
 assert len(body)==7 and not any('fc7a68f0' in p or 'd3b3835d' in p for p in body)
 r=DistillationPrediction(ms.to_client(body)).submit(dry_run=True)
 D[name]={'split':'held-out (dev LOO), exact unchanged saved seven-student predictions','score':r.public_score,'public_student_scores':dict(r.public_student_scores)}
 (O/'exact_score_breakdowns.json').write_text(json.dumps(D,indent=2))
 print(name,json.dumps(D[name]),flush=True)
for name,base in [('iso_raw_dev_loo','global_prior_dev_loo'),('iso_selected_dev_loo','global_prior_dev_loo'),('blend_oof_nested_dev_loo','prior_nested_dev_loo')]:
 a,b=D[name],D[base]; dd={p:a['public_student_scores'][p]-b['public_student_scores'][p] for p in b['public_student_scores']}
 print('DELTA',name,'vs',base,'pooled',a['score']-b['score'],'improved',sum(v>0 for v in dd.values()),'of',len(dd),'DIAGNOSTIC_NOT_ADDITIVE',json.dumps(dd),flush=True)
