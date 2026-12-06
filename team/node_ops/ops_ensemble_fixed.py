"""Four predeclared fixed OOF arms, with production control parity; no selection."""
import hashlib,json,pathlib,subprocess
import numpy as np
import pandas as pd
from common import ROOT,cfg,all_students
import make_submission_iso_v3 as ms
from genealogy import DistillationPrediction

O=ROOT/'outputs/ensemble';O.mkdir(exist_ok=True)
z=np.load(ROOT/'outputs/anna_runs/r8/predictions.npz')
S=z['students'].tolist();T=z['teachers'].tolist();CAPS=['reasoning','math','IF','agentic']
C=cfg();roster={x['name']:x for x in all_students(C)}
paths={s:roster[s]['path'] for s in S}
K=json.loads((ROOT/'data/public_key_dev.json').read_text());assert set(paths.values())==set(K) and len(S)==7
af=ROOT/'outputs/synth/real_transfer_clean/quick/dev_loo_o4_synth.json'
aj=json.loads(af.read_text());assert set(aj)==set(K)
A=np.array([[[aj[paths[s]].get(c,{}).get(t,0) for t in T] for c in CAPS] for s in S])
B=z['nested_selected'];Y=z['Y'];assert A.shape==B.shape==(7,4,8)
prodA=json.loads((ROOT/'outputs/official/cand_synth_quick_clean_o4.json').read_text())
ctrl=np.array([not prodA[paths[s]] for s in S]);assert ctrl.sum()==2
assert np.all(A[ctrl]==0)
def output(p):
 return {paths[s]:{c:{t:round(float(p[i,j,k]),4) for k,t in enumerate(T)} for j,c in enumerate(CAPS)} for i,s in enumerate(S)}
for name,p in [('synth7_a_oof',A),('iso_v3_b_oof',B)]:
 pd.DataFrame([dict(student=paths[s],capability=c,teacher=t,p=float(p[i,j,k])) for i,s in enumerate(S) for j,c in enumerate(CAPS) for k,t in enumerate(T)]).to_csv(O/(name+'.csv'),index=False)
def teacher_loss(p):return float(np.mean((Y.max(1)-p.max(1))**2))
variants={f'w{w}':np.full((7,1,1),w) for w in [.5,.7,.85]}
variants['family']=np.array([.5 if roster[s]['family'] in {'gemma4_text','apertus1p5_text','unknown'} else .85 for s in S])[:,None,None]
summary={'split':'held-out dev LOO fixed predeclared arms on archived OOF components; NOT a nested weight-selection result','control_rule':'A known controls retained identically in A and ensembles; B-only archived isolation baseline has ordinary controls','families':{s:roster[s]['family'] for s in S},'scores':{},'baseline_archived':{'A':69.5365,'B':68.23922596084162}}
assert not (O/'fixed_scores.json').exists(),'Immutable score run already exists'
for name,w in variants.items():
 p=w*A+(1-w)*B;p[ctrl]=A[ctrl]
 body=output(p);assert set(body)==set(K)
 (O/f'fixed_dev_{name}.json').write_text(json.dumps(body,indent=1)+'\n')
 r=DistillationPrediction(ms.to_client(body)).submit(dry_run=True)
 assert r.private_score is None and set(r.public_student_scores)==set(K)
 summary['scores'][name]=dict(score=float(r.public_score),student_scores=dict(r.public_student_scores),teacher_max_brier=teacher_loss(p),cell_brier=float(np.mean((Y-p)**2)))
 print('FIXED_OOF',name,json.dumps(summary['scores'][name]),flush=True)
 (O/'fixed_scores.json').write_text(json.dumps(summary,indent=1)+'\n')
for name in variants:
 f=O/f'ens_{name}.json'
 with (O/f'ens_{name}.check.txt').open('w') as log:
  subprocess.run(['uv','run','--locked','--offline','--with','pyyaml,pandas,pyarrow,scikit-learn','python','tools/check_submission.py',str(f),'--prev','outputs/official/cand_synth_quick_clean_o4.json'],cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,check=True)
 summary['scores'][name]['production_sha256']=hashlib.sha256(f.read_bytes()).hexdigest()
summary['input_sha256']={str(f):hashlib.sha256(f.read_bytes()).hexdigest() for f in [af,ROOT/'outputs/anna_runs/r8/predictions.npz',ROOT/'outputs/official/cand_synth_quick_clean_o4.json',ROOT/'outputs/official/cand_iso_v3_uniform.json']}
(O/'fixed_scores.json').write_text(json.dumps(summary,indent=1)+'\n')
print('DONE_FIXED_ONLY',flush=True)
