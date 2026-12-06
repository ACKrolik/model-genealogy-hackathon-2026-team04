"""Use Anna's native scoring backend, with explicit reasoning for the fixed Qwen reference."""
import os,pathlib,json,time,hashlib
os.environ['HF_HUB_OFFLINE']='0';os.environ['USE_HUB_KERNELS']='NO'
import pandas as pd
from transformers import AutoTokenizer
from huggingface_hub import snapshot_download
from common import ROOT,cfg,read_jsonl,teacher_names
import score_likelihood_v2 as sl
M='Qwen/Qwen2.5-7B-Instruct';MAXTOK=1300;cache=str(pathlib.Path.home()/'hf-cache')
print('DOWNLOAD',M,flush=True)
path=snapshot_download(M,cache_dir=cache,allow_patterns=['*.json','*.safetensors','*.txt','*.model','*.jinja'])
tok=AutoTokenizer.from_pretrained(path,local_files_only=True)
C=cfg()
for corpus,outname in [('teacher_outputs','ref_qwen'),('teacher_outputs_bench2','ref_qwen_bench2')]:
 O=ROOT/'outputs'/outname;O.mkdir(exist_ok=True)
 if all((O/f'{t}.parquet').exists() for t in teacher_names(C)):continue
 items=[];meta={}
 for t in teacher_names(C):
  f=ROOT/'data'/corpus/f'{t}.jsonl'
  if not f.exists():continue
  for r in read_jsonl(f):
   if str(r.get('response','')).startswith('<<ERROR'):continue
   # Qwen2.5 template has no thinking channel: force the agreed explicit inline format.
   p,q=sl.build(tok,r['prompt'],r.get('reasoning'),r.get('response',''),MAXTOK,'always','think')
   if not q:continue
   k=min(len(q),len((p+q)[-sl.MAX_SEQ:])-1)
   rendered=tok.decode(q[-k:],skip_special_tokens=False,clean_up_tokenization_spaces=False)
   b=rendered.encode('utf-8');rr=r.get('reasoning') or ''
   full=(f'<think>\n{rr}\n</think>\n\n' if rr else '')+r.get('response','')
   meta[(t,str(r['id']))]=dict(n_bytes=len(b),n_bytes_full=len(full.encode('utf-8')),scored_text_sha256=hashlib.sha256(b).hexdigest(),truncated=len(q)>=MAXTOK)
   items.append((t,r,p,q))
 print('SCORE',corpus,len(items),'max_tokens',MAXTOK,'backend official score_hf',flush=True)
 t0=time.time();rows=sl.score_hf('Qwen/Qwen2.5-7B-Instruct',path,None,items,C,4)
 D=pd.DataFrame(rows);D['total_lp']=D.mean_lp*D.n_tok
 for col in ['n_bytes','n_bytes_full','scored_text_sha256','truncated']:D[col]=[meta[(t,str(i))][col] for t,i in zip(D.teacher,D.id)]
 D['reference']=M
 for t,G in D.groupby('teacher'):
  tmp=O/f'{t}.tmp';G.to_parquet(tmp,index=False);tmp.replace(O/f'{t}.parquet')
 D.to_parquet(O/'Qwen__Qwen2.5-7B-Instruct.parquet',index=False)
 (O/'manifest.json').write_text(json.dumps({'reference':M,'snapshot':path,'corpus':corpus,'max_tokens':MAXTOK,'max_seq':sl.MAX_SEQ,'style':'inline think, reasoning always','scorer':'origin/probes 4061030 score_likelihood.score_hf/build; explicit style=think for Qwen','byte_definition':'UTF-8 of decoded actually-scored completion tokens; full rendered bytes in n_bytes_full'},indent=2))
 print('DONE',corpus,len(D),'seconds',round(time.time()-t0,1),flush=True)
