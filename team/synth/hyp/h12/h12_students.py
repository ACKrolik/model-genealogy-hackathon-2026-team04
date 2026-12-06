"""Native-chat one-pass next-token probabilities; no sampling or long likelihoods."""
import os, sys, json, pathlib, time, subprocess, gc, inspect
os.environ['USE_HUB_KERNELS']='NO'
ROOT=pathlib.Path.home()/'model-genealogy/lineage'; HERE=pathlib.Path(__file__).parent
sys.path.insert(0,str(ROOT/'src'));sys.path.insert(0,str(ROOT/'paper_b'))
from pb_common import model_info
MODELS=['1332faaf','d0f25bd6','378bfb1c','5ea7dcfd','397bf05a','f1321ca9','base_gpt_oss']
DEPLOY=os.environ.get('H12_STUDENT_SET')=='deploy'
if DEPLOY:
    from common import all_students, cfg
    FAMILIES={'gemma4_unified_text','gemma4_text','gpt_oss'}
    PROTECTED={'1332faaf','f1321ca9','4664657d','de732cc1'}
    DEPLOY_ROSTER=[s for s in all_students(cfg()) if s['family'] in FAMILIES and not s.get('weights_only') and s['name'] not in PROTECTED]
    MODELS=[s['name'] for s in sorted(DEPLOY_ROSTER,key=lambda s:(s['family']!='gemma4_unified_text',s['family'],s['name']))]
    TARGET=set(json.loads((HERE/'score_ids.json').read_text()))
def worker(name,limit):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    import score_likelihood as sl
    path,fam=model_info(name);tok=AutoTokenizer.from_pretrained(path,trust_remote_code=True)
    out=HERE/f'student_{name}.jsonl';done={r['id'] for r in map(json.loads,out.read_text().splitlines())} if out.exists() else set()
    probes=[];counts={}
    for r in map(json.loads,(HERE/'h12_prompts.jsonl').read_text().splitlines()):
        counts[r['category']]=counts.get(r['category'],0)+1
        if (r['id'] in TARGET if DEPLOY else counts[r['category']]<=limit) and r['id'] not in done: probes.append(r)
    if not probes:return
    loadkw={}
    if name=='base_gpt_oss':
        from transformers import Mxfp4Config
        loadkw['quantization_config']=Mxfp4Config(dequantize=True)
    model=AutoModelForCausalLM.from_pretrained(path,torch_dtype=torch.bfloat16,device_map='auto',trust_remote_code=True,use_kernels=False,**loadkw).eval()
    score_probes(name,fam,model,tok,probes,out)
    del model;gc.collect();torch.cuda.empty_cache()

def score_probes(name,fam,model,tok,probes,out):
    import torch
    import score_likelihood as sl
    device=model.get_input_embeddings().weight.device;style=sl.thinking_style(tok);keep=sl._keep_kwarg(model)
    # Sum distinct tokenizations of labels and labels with one leading space.
    option_ids=[]
    for letter in 'ABCD':
        ids=set()
        for variant in [letter,' '+letter]:
            v=tok(variant,add_special_tokens=False)['input_ids']
            if len(v)==1:ids.add(v[0])
        assert ids,(name,letter)
        option_ids.append(sorted(ids))
    seq=[]
    for r in probes:
        p,_,_=sl.build(tok,r['prompt'],None,'',1,'never',style)
        seq.append((r,p))
    seq.sort(key=lambda v:len(v[1]));gpu=os.environ['CUDA_VISIBLE_DEVICES'];print('LOADED',name,fam,'n',len(seq),'style',style,'option_ids',option_ids,flush=True)
    pad=tok.pad_token_id or tok.eos_token_id or 0
    for start in range(0,len(seq),16):
        if (pathlib.Path.home()/f'gpu_locks/wanted/gpu{gpu}').exists():print('PAUSED',name,flush=True);return False
        batch=seq[start:start+16];L=max(len(p) for _,p in batch);ids=torch.full((len(batch),L),pad,dtype=torch.long);mask=torch.zeros_like(ids)
        for i,(_,p) in enumerate(batch):ids[i,L-len(p):]=torch.tensor(p);mask[i,L-len(p):]=1
        kw=dict(input_ids=ids.to(device),attention_mask=mask.to(device),position_ids=(mask.cumsum(-1)-1).clamp(min=0).to(device),use_cache=False)
        if keep:kw[keep]=1
        with torch.inference_mode():
            lg=model(**kw).logits[:,-1].float();logz=lg.logsumexp(-1)
            ol=torch.stack([lg[:,ix].logsumexp(-1) for ix in option_ids],-1);probs=ol.softmax(-1);mass=(ol.logsumexp(-1)-logz).exp()
            top=lg.topk(3,-1)
        with out.open('a') as f:
            for i,(r,_) in enumerate(batch):
                f.write(json.dumps(dict(model=name,id=r['id'],category=r['category'],kind=r['kind'],gold=r['gold'],probs=probs[i].cpu().tolist(),option_mass=float(mass[i]),top=[tok.decode([j]) for j in top.indices[i].cpu().tolist()],style=style))+'\n')
        print('SCORED',name,min(start+16,len(seq)),len(seq),flush=True)
    return True
def driver(limit):
    deadline=time.time()+(60 if DEPLOY else 30)*60
    failed=set()
    while time.time()<deadline:
        remaining=[]
        for n in MODELS:
            if n in failed:continue
            f=HERE/f'student_{n}.jsonl'
            if DEPLOY:
                complete=f.exists() and TARGET.issubset(r['id'] for r in map(json.loads,f.read_text().splitlines()))
            else:
                complete=f.exists() and len(f.read_text().splitlines())>=limit*4
            if not complete:remaining.append(n)
        if not remaining:print('ALL_DONE',len(MODELS)-len(failed),'failed',sorted(failed),flush=True);return
        gpu=None
        for line in subprocess.check_output(['nvidia-smi','--query-gpu=index,memory.used','--format=csv,noheader,nounits'],text=True).splitlines():
            ix,mem=map(int,line.split(','));wanted=pathlib.Path.home()/f'gpu_locks/wanted/gpu{ix}'
            if mem>1000:continue
            if wanted.exists() and not wanted.read_text().startswith('h12 '):continue
            lock=pathlib.Path.home()/f'gpu_locks/gpu{ix}'
            try:lock.mkdir()
            except FileExistsError:continue
            (lock/'owner').write_text(f'h12 {time.strftime("%H:%M")} pausable short-choice logits');gpu=ix
            if wanted.exists():wanted.unlink()
            break
        if gpu is None:time.sleep(10);continue
        try:
            for n in remaining:
                if (pathlib.Path.home()/f'gpu_locks/wanted/gpu{gpu}').exists():break
                print('CLAIM',gpu,n,flush=True)
                try:
                    p=subprocess.run([sys.executable,__file__,str(limit),n],env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(gpu),HF_HUB_OFFLINE='1'),timeout=600)
                    code=p.returncode
                except subprocess.TimeoutExpired:
                    code='timeout'
                if code:
                    print('WORKER_FAILED',n,code,flush=True)
                    if not DEPLOY:return
                    failed.add(n)
        finally:
            if (lock/'owner').exists() and (lock/'owner').read_text().startswith('h12 '):(lock/'owner').unlink();lock.rmdir()
if __name__=='__main__':
    limit=int(sys.argv[1]) if len(sys.argv)>1 else 32
    if len(sys.argv)>2:worker(sys.argv[2],limit)
    else:driver(limit)
