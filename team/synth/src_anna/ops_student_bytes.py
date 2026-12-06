"""Augment recovered v1 student likelihoods; no weights loaded, no labels read."""
import os,json,pathlib,hashlib
os.environ['HF_HUB_OFFLINE']='1'
import pandas as pd
from transformers import AutoTokenizer
from common import ROOT,cfg,all_students,read_jsonl
from score_likelihood import build,thinking_style,MAX_SEQ
C=cfg(); ss={s['name']:s for s in all_students(C)}
D=pd.read_parquet(ROOT/'outputs/logprobs_always.parquet')
texts={(f.stem,str(r['id'])):r for f in (ROOT/'data/teacher_outputs').glob('*.jsonl') for r in read_jsonl(f)}
O=ROOT/'outputs/logprobs_always_bytes';O.mkdir(exist_ok=True)
allframes=[]
for name,G in D.groupby('model'):
 if name not in ss:continue
 out=O/f'{name}.parquet'
 if out.exists():allframes.append(pd.read_parquet(out));continue
 s=ss[name]; repo=s['path'];ds=sorted((pathlib.Path('/var/cache/genealogy-hackathon/hub')/('models--'+repo.replace('/','--'))/'snapshots').glob('*'))
 if not ds:
  print('MISSING',name,flush=True);continue
 tok=AutoTokenizer.from_pretrained(str(ds[0]),trust_remote_code=True,local_files_only=True)
 style=thinking_style(tok);G=G.copy();meta=[]
 for row in G.itertuples():
  r=texts.get((row.teacher,str(row.id)))
  if r is None:meta.append((None,None,None));continue
  # n_tok is authoritative about the original actual truncation.
  p,q=build(tok,r['prompt'],r.get('reasoning'),r['response'],max(4096,int(row.n_tok)),'always',style)
  q=q[:int(row.n_tok)]
  comp=tok.decode(q,skip_special_tokens=False,clean_up_tokenization_spaces=False)
  b=comp.encode('utf-8');meta.append((len(b),hashlib.sha256(b).hexdigest(),len(q)==int(row.n_tok)))
 G['n_bytes']=[x[0] for x in meta];G['scored_text_sha256']=[x[1] for x in meta];G['byte_reconstruction_ok']=[x[2] for x in meta]
 G['total_lp']=G.mean_lp*G.n_tok;G['reasoning_style']=style
 G.to_parquet(out,index=False);allframes.append(G)
 print('BYTES',name,len(G),'style',style,'missing',int(G.n_bytes.isna().sum()),'n_tok_max',G.n_tok.max(),flush=True)
pd.concat(allframes,ignore_index=True).to_parquet(ROOT/'outputs/logprobs_always_bytes.parquet',index=False)
print('DONE',len(allframes),'models',flush=True)
