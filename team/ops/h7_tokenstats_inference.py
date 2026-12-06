"""Fixed checkpoint-alone teacher affinity. k=20%; FP32 probability-weighted moments.
Chunk vocab moments; never retain logits. Deterministic adjacent-token swaps (5%).
"""
import argparse,sys,pathlib,json,hashlib,math,time,zlib,os,fcntl
import numpy as np,pandas as pd,torch
ROOT=pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from common import cfg,all_students,hf_load,teacher_names
from score_likelihood import build,thinking_style,_keep_kwarg
from transformers import AutoTokenizer,AutoModelForCausalLM,Mxfp4Config

ap=argparse.ArgumentParser(); ap.add_argument('student'); ap.add_argument('--npercat',type=int,default=2); ap.add_argument('--max-tokens',type=int,default=384); ap.add_argument('--local-dir'); ap.add_argument('--gradient',action='store_true'); ap.add_argument('--out-dir',default='outputs/h7/tokenstats'); ap.add_argument('--device',choices=['auto','cpu'],default='auto'); ap.add_argument('--production',action='store_true'); ap.add_argument('--inference-only-hidden',action='store_true'); a=ap.parse_args()
dev_ids={repo.rsplit('/',1)[-1][:8] for repo in json.loads((ROOT/'data/public_key_dev.json').read_text())}
assert len(dev_ids)==7
if a.student in {'fc7a68f0','d3b3835d'}:
    assert a.inference_only_hidden and a.production and not a.gradient, 'hidden IDs: inference-only production requires explicit flag'
    print('INFERENCE_ONLY_HIDDEN Anna authorization 2026-12-05 16:14 PT; no hidden labels or scores',flush=True)
else:
    assert not a.inference_only_hidden
if a.production:
    assert a.student not in dev_ids and not a.gradient and a.npercat==2 and a.max_tokens==384
    assert a.out_dir=='outputs/h7/production_tokenstats'
else:
    assert a.student in dev_ids
c=cfg(); spec=next(s for s in all_students(c) if s['name']==a.student)
if a.production and spec.get('weights_only') and not a.local_dir:
    assert a.device=='cpu', 'Weights-only production checkpoints are CPU-only in h7'
    scaffold=pathlib.Path.home()/'wo-models'/a.student
    assert (scaffold/'config.json').is_file(), 'No local tokenizer/config scaffold'
    a.local_dir=str(scaffold)
path=a.local_dir or spec['path']; rev=None if a.local_dir else spec.get('revision')
out=ROOT/a.out_dir; out.mkdir(exist_ok=True,parents=True); fn=out/(a.student+'.parquet')
lock=(out/('.'+a.student+'.lock')).open('a')
try:
    fcntl.flock(lock,fcntl.LOCK_EX | (fcntl.LOCK_NB if a.device!='cpu' else 0))
except BlockingIOError:
    print('CHECKPOINT_ALREADY_SCORING',a.student,flush=True)
    sys.exit(0)
if a.device!='cpu' and (pathlib.Path.home()/f"gpu_locks/wanted/gpu{os.environ.get('H7_PHYSICAL_GPU','7')}").exists():
    sys.exit(0)
rows=pd.read_parquet(fn).to_dict('records') if fn.exists() else []
if a.gradient:
    rows=[r for r in rows if math.isfinite(r.get('head_grad_affinity',np.nan))]
done={(r['teacher'],r['id']) for r in rows}
texts={}
for f in sorted((ROOT/'data/teacher_outputs').glob('*.jsonl')):
    if f.stem not in teacher_names(c): continue
    texts[f.stem]={str(r['id']):r for r in (json.loads(l) for l in f.open()) if str(r.get('response') or '').strip() and not str(r.get('response')).startswith('<<ERROR')}
ids=set.intersection(*(set(v) for v in texts.values())); selected=[]
for cap in c['categories']:
    selected+=sorted(i for i in ids if next(iter(texts.values()))[i]['category']==cap)[:a.npercat]
print('PREREG_DESIGN',a.student,'IDs',selected,'max_completion',a.max_tokens,'min_k',.2,flush=True)
tok=hf_load(AutoTokenizer,path,rev,trust_remote_code=True); style=thinking_style(tok)
items=[]
for t,D in texts.items():
    for i in selected:
        if (t,i) in done: continue
        r=D[i]; p,q,nr=build(tok,r['prompt'],r.get('reasoning'),r['response'],a.max_tokens,'always',style)
        seed=int.from_bytes(hashlib.sha256((t+i).encode()).digest()[:8],'little'); rng=np.random.default_rng(seed)
        choices=[j for j in range(1,len(q)-1) if q[j] not in tok.all_special_ids and q[j+1] not in tok.all_special_ids]
        inds=rng.choice(choices,size=min(len(choices),max(1,int(len(q)*.05))),replace=False) if choices else []
        pert=q.copy()
        for j in sorted(inds): pert[j],pert[j+1]=pert[j+1],pert[j]
        items.append((t,i,r,p,q,pert,nr))
if not items: sys.exit(0)
print('LOAD',path,flush=True)
load_extra={'quantization_config':Mxfp4Config(dequantize=True)} if style=='harmony' else {}
model=hf_load(AutoModelForCausalLM,path,rev,torch_dtype=torch.bfloat16,device_map=a.device,trust_remote_code=True,use_kernels=False,**load_extra).eval()
keep=_keep_kwarg(model); dev=model.get_input_embeddings().weight.device
hidden={}
if a.gradient:
    def save_hidden(module,args): hidden['h']=args[0].detach()
    hook=model.get_output_embeddings().register_forward_pre_hook(save_hidden)

def measure(p,q,original=False):
    seq=(p+q)[-2048:]; k=min(len(q),len(seq)-1); ids=torch.tensor([seq],device=dev)
    assert k>0
    kwargs=dict(input_ids=ids,use_cache=False)
    if keep: kwargs[keep]=k+1
    with torch.inference_mode():
        logits=model(**kwargs).logits[0,-(k+1):-1]
        target=ids[0,-k:].to(logits.device); vals=[]; zvals=[]
        if a.gradient and original:
            state=hidden.pop('h')[0,-(k+1):-1].float().to(logits.device)
            assert state.shape[0]==k
            logsumexp=torch.cat([torch.logsumexp(logits[j:j+32].float(),dim=-1) for j in range(0,k,32)])
            residual_gram=torch.zeros((k,k),device=logits.device,dtype=torch.float32)
            softcap=getattr(getattr(model.config,'text_config',model.config),'final_logit_softcapping',None)
            for lo in range(0,logits.shape[-1],8192):
                chunk=logits[:,lo:lo+8192].float()
                residual=(chunk-logsumexp[:,None]).exp()
                positions=(target>=lo)&(target<lo+chunk.shape[-1]); row=positions.nonzero().flatten()
                residual[row,target[row]-lo]-=1
                if softcap:
                    residual.mul_((1-(chunk/softcap).square()).clamp_min(0))
                residual_gram.addmm_(residual,residual.T)
            grad=float((residual_gram*(state@state.T)).sum().clamp_min(0).sqrt().item()/k)
        else:
            grad=np.nan
        for j in range(0,k,32):
            lp=torch.log_softmax(logits[j:j+32].float(),dim=-1)
            pr=lp.exp(); v=lp.gather(-1,target[j:j+32,None]).squeeze(-1)
            finite_lp=lp.masked_fill(pr==0,0)
            mu=(pr*finite_lp).sum(-1); var=(pr*finite_lp.square()).sum(-1)-mu.square()
            z=(v-mu)/var.clamp_min(1e-6).sqrt()
            vals.extend(v.cpu().tolist()); zvals.extend(z.cpu().tolist())
            del lp,pr
        del logits
    tail=max(1,math.ceil(k*.2))
    return dict(mean_lp=float(np.mean(vals)),min_k=float(np.mean(sorted(vals)[:tail])),min_k_pp=float(np.mean(sorted(zvals)[:tail])),head_grad_affinity=-math.log(max(grad,1e-9)) if math.isfinite(grad) else np.nan,n_tok=k)
start=time.time()
for n,(t,i,r,p,q,pert,nr) in enumerate(items):
    # Cooperative pause at row boundary for the lane owner.
    physical=os.environ.get('H7_PHYSICAL_GPU','7')
    if a.device!='cpu' and (pathlib.Path.home()/f'gpu_locks/wanted/gpu{physical}').exists():
        print('YIELD_LANE_OWNER',physical,flush=True); break
    stat=measure(p,q,True); pertstat=measure(p,pert) if not a.production else None
    b=tok.decode(q,skip_special_tokens=False,clean_up_tokenization_spaces=False).encode('utf8')
    stat.update(model=a.student,teacher=t,id=i,category=r['category'],style=style,n_r=nr,
                pert_margin=stat['mean_lp']-pertstat['mean_lp'] if pertstat else np.nan,pert_mink_margin=stat['min_k']-pertstat['min_k'] if pertstat else np.nan,
                byte_lp=stat['mean_lp']*stat['n_tok']/max(1,len(b)),zlib_lp=stat['mean_lp']*stat['n_tok']/max(1,len(zlib.compress(b,9))))
    rows.append(stat)
    tmp=fn.with_suffix('.tmp.parquet')
    pd.DataFrame(rows).to_parquet(tmp,index=False)
    tmp.replace(fn)
    if n%8==0: print('DONE_ROWS',n+1,'/',len(items),'seconds',round(time.time()-start,1),flush=True)
print('SAVED',fn,len(rows),flush=True)
