"""Strict outer/inner grouped dev selection of three preregistered weights."""
import hashlib,json,pathlib
import numpy as np
import pandas as pd
from common import ROOT,cfg,all_students
import make_submission_iso_v3 as ms
from genealogy import DistillationPrediction
O=ROOT/'outputs/ensemble';GRID=[.5,.7,.85];CAPS=['reasoning','math','IF','agentic']
z=np.load(ROOT/'outputs/anna_runs/r8/predictions.npz');S=z['students'].tolist();T=z['teachers'].tolist();Y=z['Y'];B=z['nested_selected']
roster={s['name']:s for s in all_students(cfg())};paths={s:roster[s]['path'] for s in S}
key=json.loads((ROOT/'data/public_key_dev.json').read_text());assert set(paths.values())==set(key) and len(S)==7
Ajson=json.loads((ROOT/'outputs/synth/real_transfer_clean/quick/dev_loo_o4_synth.json').read_text())
A=np.array([[[Ajson[paths[s]].get(c,{}).get(t,0) for t in T] for c in CAPS] for s in S])
prodA=json.loads((ROOT/'outputs/official/cand_synth_quick_clean_o4.json').read_text())
controls={s for s in S if not prodA[paths[s]]};assert len(controls)==2
keys=['outer_group','student','capability','teacher']
fa=O/'synth7_inner/a_inner_oof.csv';fb=O/'iso_inner/b_inner_oof.csv'
aa=pd.read_csv(fa);bb=pd.read_csv(fb)
assert set(map(tuple,aa[keys].values))==set(map(tuple,bb[keys].values))
D=aa[keys+['p']].rename(columns={'p':'pa'}).merge(bb[keys+['p']].rename(columns={'p':'pb'}),on=keys,validate='one_to_one')
D['short']=D.student.map(lambda x:x.split('/')[-1][:8])
D['y']=[Y[S.index(s),CAPS.index(c),T.index(t)] for s,c,t in zip(D.short,D.capability,D.teacher)]
assert len(D)==1120 and not set(D.short)&{'fc7a68f0','d3b3835d'}
units=[('public-twins',['5ea7dcfd','397bf05a'])]+[(s,[s]) for s in S if s not in ['5ea7dcfd','397bf05a']]
def inner_loss(d,w):
 p=w*d.pa+(1-w)*d.pb;p=np.where(d.short.isin(controls),d.pa,p)
 q=d.assign(p=p).groupby(['short','teacher'])[['y','p']].max()
 return float(np.mean((q.y-q.p)**2))
P=np.zeros_like(B);choices=[]
for g,u in units:
 d=D[D.outer_group==g];assert not set(d.short)&set(u)
 assert set(d.short)==set(S)-set(u)
 losses={w:inner_loss(d,w) for w in GRID};w=min(GRID,key=lambda x:(losses[x],x))
 for s in u:
  i=S.index(s);P[i]=A[i] if s in controls else w*A[i]+(1-w)*B[i]
 choices.append(dict(outer_group=g,held_out=u,weight=w,inner_teacher_max_brier=losses))
body={paths[s]:{c:{t:round(float(P[i,j,k]),4) for k,t in enumerate(T)} for j,c in enumerate(CAPS)} for i,s in enumerate(S)}
assert set(body)==set(key)
target=O/'nested_dev.json';assert not target.exists(),'Immutable nested result already exists'
target.write_text(json.dumps(body,indent=1)+'\n')
full=pd.read_csv(O/'synth7_a_oof.csv').rename(columns={'p':'pa'}).merge(pd.read_csv(O/'iso_v3_b_oof.csv').rename(columns={'p':'pb'}),on=['student','capability','teacher'],validate='one_to_one')
full['short']=full.student.map(lambda x:x.split('/')[-1][:8]);full['y']=[Y[S.index(s),CAPS.index(c),T.index(t)] for s,c,t in zip(full.short,full.capability,full.teacher)]
full_losses={w:inner_loss(full,w) for w in GRID};deploy=min(GRID,key=lambda x:(full_losses[x],x))
print('STRICT_NESTED_CHOICES',json.dumps(choices),'DEPLOY',deploy,flush=True)
r=DistillationPrediction(ms.to_client(body)).submit(dry_run=True)
assert r.private_score is None and set(r.public_student_scores)==set(key)
meta=dict(split='held-out dev LOO all7, twins grouped; weight selected on strict inner component refits; known controls identical to A',objective='teacher max-over-capabilities Brier',grid=GRID,choices=choices,score=float(r.public_score),student_scores=dict(r.public_student_scores),deployment_weight=deploy,fullfit_oof_objective=full_losses,baseline=69.5365,passes_half_point=float(r.public_score)>=70.0365,input_sha256={str(f):hashlib.sha256(f.read_bytes()).hexdigest() for f in [fa,fb,ROOT/'outputs/anna_runs/r8/predictions.npz']})
(O/'nested_summary.json').write_text(json.dumps(meta,indent=1)+'\n')
print('STRICT_NESTED_RESULT',json.dumps(meta),flush=True)
