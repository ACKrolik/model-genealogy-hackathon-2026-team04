"""Fixed independent Qwen reference. No student labels are read."""
import os,json,pathlib,time,math
os.environ['HF_HUB_OFFLINE']='0'
os.environ.setdefault('HF_HOME',str(pathlib.Path.home()/'hf-cache'))
import torch,pandas as pd
from transformers import AutoTokenizer,AutoModelForCausalLM
from common import ROOT,cfg,teacher_names,read_jsonl
from score_likelihood import score_hf,MAX_SEQ
M='Qwen/Qwen2.5-7B-Instruct'; C=cfg(); MAXTOK=1300  # recovered existing v1 shards actually used --max-tokens 1300
cache=str(pathlib.Path.home()/'hf-cache')
print('REFERENCE',M,'max_completion_tokens',MAXTOK,'max_seq',MAX_SEQ,flush=True)
tok=AutoTokenizer.from_pretrained(M,cache_dir=cache)
model=AutoModelForCausalLM.from_pretrained(M,cache_dir=cache,torch_dtype=torch.bfloat16,device_map='auto').eval()
def score_items(items):
 rows=[]; bs=4
 items=sorted(items,key=lambda x:len(x[2])+len(x[3]))
 for i in range(0,len(items),bs):
  batch=items[i:i+bs]; seqs=[(p+q)[-MAX_SEQ:] for _,_,p,q in batch]
  ks=[min(len(q),len(s)-1) for (_,_,_,q),s in zip(batch,seqs)]
  L=max(map(len,seqs));K=max(ks)
  ids=torch.zeros((len(seqs),L),dtype=torch.long,device=model.device);att=torch.zeros_like(ids)
  for j,sq in enumerate(seqs):ids[j,L-len(sq):]=torch.tensor(sq,device=model.device);att[j,L-len(sq):]=1
  pos=(att.cumsum(-1)-1).clamp(min=0)
  with torch.inference_mode():
   logits=model(input_ids=ids,attention_mask=att,position_ids=pos,use_cache=False,logits_to_keep=K+1).logits[:,-(K+1):-1]
   tgt=ids[:,-K:]
   for j,(teacher,r,p,q) in enumerate(batch):
    k=ks[j];lp=torch.log_softmax(logits[j,K-k:].float(),-1)
    vals=lp.gather(-1,tgt[j,K-k:].unsqueeze(-1)).squeeze(-1)
    rows.append(dict(model='qwen2.5-7b-instruct',teacher=teacher,id=r['id'],category=r['category'],mean_lp=vals.mean().item(),n_tok=k))
    del lp
   del logits
  if i%100==0:print('PROGRESS',i,'/',len(items),flush=True)
 return rows
# Persist exact completion token bytes and model revision; reasoning is explicitly included
# even though the 2.5 template has no native reasoning channel.
for corpus,outname in [('teacher_outputs','ref_qwen'),('teacher_outputs_bench2','ref_qwen_bench2')]:
 O=ROOT/'outputs'/outname;O.mkdir(exist_ok=True)
 manifest={'reference':M,'rule':'fixed widely-used general-purpose open LM from a lab absent from teacher roster','max_completion_tokens':MAXTOK,'max_seq':MAX_SEQ,'reasoning':'<think>\\nR\\n</think>\\n\\nA','byte_definition':'UTF-8 encoding of tokenizer.decode of the ACTUALLY SCORED completion-token suffix; full rendered completion bytes separately','corpus':corpus}
 (O/'manifest.json').write_text(json.dumps(manifest,indent=2))
 for t in teacher_names(C):
  out=O/f'{t}.parquet'
  if out.exists():continue
  f=ROOT/'data'/corpus/f'{t}.jsonl'
  if not f.exists():continue
  items=[];meta={}
  for r in read_jsonl(f):
   if str(r.get('response','')).startswith('<<ERROR'):continue
   pre=tok.apply_chat_template([{'role':'user','content':r['prompt']}],tokenize=False,add_generation_prompt=True)
   reasoning=r.get('reasoning') or ''
   comp=(f'<think>\n{reasoning}\n</think>\n\n' if reasoning else '')+r.get('response','')
   p=tok(pre,add_special_tokens=False)['input_ids']; q=tok(comp,add_special_tokens=False)['input_ids'][:MAXTOK]
   if not q:continue
   k=min(len(q),len((p+q)[-MAX_SEQ:])-1)
   scored=tok.decode(q[-k:],skip_special_tokens=False,clean_up_tokenization_spaces=False)
   items.append((t,r,p,q));meta[str(r['id'])]={'n_bytes':len(scored.encode('utf-8')),'n_bytes_full':len(comp.encode('utf-8')),'truncated':len(q)>=MAXTOK}
  print('SCORING',corpus,t,len(items),flush=True);t0=time.time()
  # Existing audited HF backend scores only completion tokens and unloads per call.
  rows=score_items(items)
  df=pd.DataFrame(rows);df['total_lp']=df.mean_lp*df.n_tok
  for col in ['n_bytes','n_bytes_full','truncated']:df[col]=df.id.map(lambda i:meta[str(i)][col])
  df['reference']=M;tmp=out.with_suffix('.tmp');df.to_parquet(tmp,index=False);tmp.replace(out)
  print('DONE',out,len(df),'seconds',round(time.time()-t0,1),flush=True)
