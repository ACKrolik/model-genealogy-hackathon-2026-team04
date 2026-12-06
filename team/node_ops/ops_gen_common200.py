"""Unprefilled common-v2 generations: paper_b settings, k=1, new 160 only.

Copies the old 40 s=0 records after exact old/v2 prompt-text agreement.
Keeps new raw output and batch checkpoints (vLLM48/HF12). Never reads labels.
"""
import argparse,hashlib,json,os,pathlib,sys,time
os.environ['PATH']=str(pathlib.Path(sys.executable).parent)+os.pathsep+os.environ.get('PATH','')
ROOT=pathlib.Path.home()/'model-genealogy/lineage'
sys.path.insert(0,str(ROOT/'src'))
from common import cfg,all_students
sys.path.insert(0,str(ROOT/'paper_b'))
from pb_common import gen_prompt,split_output,model_info

def main():
 ap=argparse.ArgumentParser();ap.add_argument('student');ap.add_argument('--prompts',default='outputs/h11/common_probes_v2.jsonl');ap.add_argument('--out-dir',default='outputs/common_v2/real');a=ap.parse_args()
 def rows(p):return [json.loads(x) for x in p.read_text().splitlines() if x.strip()]
 assert hashlib.sha256((ROOT/a.prompts).read_bytes()).hexdigest()=='00e96d9646273b4bfc6023e98a34f0b1115ee2f9d344847d6496f8b521dfcec0','Common-v2 frozen input changed'
 prompts=rows(ROOT/a.prompts);old=rows(ROOT/'outputs/h11/synth_plain_probes.jsonl')
 assert len(prompts)==200 and len({r['id'] for r in prompts})==200
 assert {c:sum(r['category']==c for r in prompts) for c in ['reasoning','math','IF','agentic']}==dict(reasoning=50,math=50,IF=50,agentic=50)
 byid={r['id']:r for r in prompts};oldids={r['id'] for r in old};assert len(oldids)==40
 assert all(r['id'] in byid and r['prompt']==byid[r['id']]['prompt'] for r in old)
 spec=next(s for s in all_students(cfg()) if s['name']==a.student)
 batch_size=12 if spec['family'].startswith('apertus') else 48
 outdir=ROOT/a.out_dir;outdir.mkdir(parents=True,exist_ok=True)
 target=outdir/(a.student+'.jsonl');partial=outdir/(a.student+'.partial.jsonl')
 if target.exists():
  assert len(rows(target))==200;print('ALREADY_COMPLETE',target);sys.exit(0)
 saved=rows(partial) if partial.exists() else []
 if not saved:
  source=ROOT/'outputs/paper_b/gen'/(a.student+'.jsonl')
  candidates=rows(source)
  reused={}
  for r in candidates:
   pid=str(r.get('id',r.get('probe_id','')))
   if r.get('cond')=='none' and r.get('s',0)==0 and pid in oldids:
    assert pid not in reused
    reused[pid]={**r,'id':pid,'probe_id':pid,'source':'paper_b_40_s0','prompt_sha256':hashlib.sha256(byid[pid]['prompt'].encode()).hexdigest()}
  assert set(reused)==oldids,('Old-40 coverage incomplete',a.student,len(reused))
  saved=list(reused.values())
 assert not any(r.get('cond')!='none' for r in saved)
 done={r['id'] for r in saved};todo=[p for p in prompts if p['id'] not in done]
 if todo:
  path,fam=model_info(a.student)
  shadow=pathlib.Path.home()/'pb-shadow'/a.student
  if (shadow/'processor_config.json').exists():path=str(shadow)
  tp=int(os.environ.get('TP','1'))
  if fam.startswith('apertus'):
   import torch
   from transformers import AutoTokenizer,AutoModelForCausalLM
   tok=AutoTokenizer.from_pretrained(path,trust_remote_code=True)
   model=AutoModelForCausalLM.from_pretrained(path,trust_remote_code=True,torch_dtype=torch.bfloat16,use_kernels=False).to('cuda:0').eval()
   tok.padding_side='left'
   if tok.pad_token_id is None:tok.pad_token_id=tok.eos_token_id
   torch.manual_seed(0)
   def generate(rendered):
    inputs=tok(rendered,padding=True,return_tensors='pt',add_special_tokens=False).to('cuda:0')
    with torch.inference_mode():ys=model.generate(**inputs,max_new_tokens=700,do_sample=True,temperature=1.,top_p=.95,top_k=0,pad_token_id=tok.pad_token_id)
    results=[]
    for y in ys[:,inputs.input_ids.shape[1]:]:
     ids=y.tolist()
     while ids and ids[-1]==tok.pad_token_id:ids.pop()
     results.append((tok.decode(ids,skip_special_tokens=False),len(ids),'length' if len(ids)>=700 else 'stop'))
    return results
  else:
   from vllm import LLM,SamplingParams
   llm=LLM(path,trust_remote_code=True,dtype='bfloat16',tensor_parallel_size=tp,max_model_len=8192,gpu_memory_utilization=.88,enforce_eager=True,enable_prefix_caching=True,max_num_batched_tokens=8192,max_num_seqs=48,disable_log_stats=True)
   tok=llm.get_tokenizer();params=SamplingParams(n=1,max_tokens=700,temperature=1.,top_p=.95,skip_special_tokens=False)
   def generate(rendered):
    gs=llm.generate(rendered,params,use_tqdm=False)
    return [(g.outputs[0].text,len(g.outputs[0].token_ids),g.outputs[0].finish_reason) for g in gs]
  def checkpoint():
   temp=partial.with_suffix('.tmp.jsonl');temp.write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in saved));temp.replace(partial)
  checkpoint()
  for start in range(0,len(todo),batch_size):
   stop_paths=[ROOT/'outputs/common_v2/STOP']+[pathlib.Path.home()/'gpu_locks/wanted'/('gpu'+g) for g in os.environ.get('MGH_PHYSICAL_GPUS','').split(',') if g]
   if any(p.exists() for p in stop_paths):
    print('COOPERATIVE_YIELD',a.student,len(saved),flush=True);sys.exit(75)
   batch=todo[start:start+batch_size];rendered=[gen_prompt(tok,fam,p['prompt']) for p in batch]
   assert all(len(tok.encode(x,add_special_tokens=False))<=8192-700-32 for x in rendered),'Prompt exceeds paper_b context budget; do not silently drop it'
   generated=generate(rendered)
   for p,(raw,ntok,finish) in zip(batch,generated):
    reasoning,answer=split_output(fam,raw)
    saved.append(dict(model=a.student,id=p['id'],probe_id=p['id'],category=p['category'],cond='none',s=0,reasoning=reasoning,answer=answer or '',raw=raw,finish_reason=finish,ntok=ntok,source='common_v2_new160',prompt_sha256=hashlib.sha256(p['prompt'].encode()).hexdigest()))
   checkpoint();print('CHECKPOINT',a.student,len(saved),'/200',flush=True)
 assert len(saved)==200 and {r['id'] for r in saved}==set(byid)
 order={p['id']:i for i,p in enumerate(prompts)};saved.sort(key=lambda r:order[r['id']])
 temp=target.with_suffix('.tmp.jsonl');temp.write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in saved));temp.replace(target)
 partial.unlink(missing_ok=True)
 meta=dict(student=a.student,rows=200,reused_old40=True,new160=True,k=1,temperature=1.,top_p=.95,max_tokens=700,new_prompt_batch_size=batch_size,prompt_sha256=hashlib.sha256((ROOT/a.prompts).read_bytes()).hexdigest(),output_sha256=hashlib.sha256(target.read_bytes()).hexdigest(),old_raw_may_be_absent=True)
 target.with_suffix('.manifest.json').write_text(json.dumps(meta,indent=2)+'\n')
 print('DONE_COMMON200',json.dumps(meta),flush=True)

if __name__=="__main__":main()
