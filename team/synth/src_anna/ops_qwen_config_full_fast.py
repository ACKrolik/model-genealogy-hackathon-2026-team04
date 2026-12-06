"""Incremental full-text likelihood scorer using score_likelihood native family format.
All completion tokens scored exactly once; long rows use overlapping context windows.
Atomic checkpoints every 16 texts. PAUSE/STOP checked between batches, resumable by row hash.
"""
import argparse, fcntl, glob, hashlib, inspect, json, os, signal, time
from pathlib import Path
import pandas as pd
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'src'))
from common import ROOT, cfg, all_students, model_path, hf_load
from score_likelihood import build, thinking_style, _keep_kwarg

def main():
    ap=argparse.ArgumentParser();ap.add_argument('model');ap.add_argument('--input',default='data/teacher_config_search');ap.add_argument('--out-dir',default='outputs/lift_big/config');ap.add_argument('--limit-per-cat',type=int,default=0);ap.add_argument('--batch-size',type=int,default=1);ap.add_argument('--context',type=int,default=8192);ap.add_argument('--target-tokens',type=int,default=8191);ap.add_argument('--configs',default='');ap.add_argument('--standard-head',action='store_true');ap.add_argument('--dev-only',action='store_true');ap.add_argument('--show',action='store_true');a=ap.parse_args()
    c=cfg();s=dict(name=a.model, path=str(next((Path.home()/'hf-cache/models--Qwen--Qwen2.5-7B-Instruct/snapshots').glob('*'))),family='unrelated_public_qwen')
    dev=json.loads((ROOT/'data/public_key_dev.json').read_text())
    if a.dev_only and not any(a.model==p.split('/')[-1][:8] for p in dev):raise RuntimeError('Not DEV: '+a.model)
    out=ROOT/a.out_dir;out.mkdir(parents=True,exist_ok=True);fp=out/(a.model+'.parquet')
    lease=(out/(a.model+'.lock')).open('a')
    try:fcntl.flock(lease,fcntl.LOCK_EX|fcntl.LOCK_NB)
    except BlockingIOError:
        print(f'SKIP {a.model}: another scorer holds the file lock',flush=True);return
    old=pd.read_parquet(fp) if fp.exists() else pd.DataFrame();done=set(old.row_hash) if len(old) else set()
    path=str(Path.home()/'wo-models'/a.model) if s.get('weights_only') else model_path(c,s);rev=None if s.get('weights_only') else s.get('revision')
    from transformers import AutoTokenizer,AutoModelForCausalLM
    tok=hf_load(AutoTokenizer,path,rev,trust_remote_code=True);style=thinking_style(tok);native_slot=style!='none'
    if style=='none':style='think' # preserve teacher reasoning even for Llama templates lacking a native slot
    items=[];seen=set()
    for f in sorted(glob.glob(str(ROOT/a.input/'**/*.jsonl'),recursive=True)):
        teacher=Path(f).stem
        if teacher not in c['teacher_codenames']:continue
        config=Path(f).parent.name
        for line in open(f):
            try:r=json.loads(line)
            except ValueError:continue
            config=r.get('config',Path(f).parent.name)
            if Path(f).parent.name=='teacher_outputs_big' and 'config' not in r:config='reason_on'
            if a.configs and config not in a.configs.split(','):continue
            if str(r.get('response','')).startswith('<<ERROR'):continue
            if a.limit_per_cat and r.get('prompt_index',0)>=a.limit_per_cat:continue
            reasoning=r.get('reasoning') or '';answer=r.get('response') or ''
            if r.get('tool_calls'):answer+='\n'+json.dumps(r['tool_calls'],ensure_ascii=False,separators=(',',':'))
            if not (reasoning or answer):continue
            fmt_version='generic-truncated-open-v2' if style=='think' and reasoning and not answer and r.get('finish_reason')=='length' else 'v1'
            key_fields=[config,teacher,r['id'],r['prompt'],reasoning,answer]
            if fmt_version!='v1':key_fields.append(fmt_version)
            key=hashlib.sha256(json.dumps(key_fields,ensure_ascii=False).encode()).hexdigest()
            if key in done or key in seen:continue
            seen.add(key)
            p,q,nr=build(tok,r['prompt'],reasoning,answer,10**9,'always',style)
            # A length-truncated reasoning stream never generated its closing/final marker.
            if reasoning and not answer and r.get('finish_reason')=='length':
                headers={'gemma4':'<|channel>thought\n','harmony':'<|channel|>analysis<|message|>','apertus':'<|inner_prefix|>'}
                if style in headers:q=tok(reasoning,add_special_tokens=False)['input_ids']
                else:
                    # The generic template has no native reasoning slot: retain its
                    # opening marker, but never invent a closing marker on truncation.
                    prefix=tok.decode(p,skip_special_tokens=False)
                    opening='' if prefix.rstrip().endswith('<think>') else '<think>\n'
                    q=tok(opening+reasoning,add_special_tokens=False)['input_ids']
                nr=len(q)
            if not p:p=[tok.bos_token_id or tok.eos_token_id or 0]
            if not q:continue
            meta=dict(model=a.model,family=s.get('family'),teacher=teacher,config=config,id=r['id'],category=r['category'],row_hash=key,
                prompt_id=r.get('prompt_id',r['id']),sample_id=r.get('sample_id',0),prompt_index=r.get('prompt_index'),tranche=r.get('tranche'),
                n_tok=len(q),n_r=nr,n_a=len(q)-nr,n_bytes=len(tok.decode(q,skip_special_tokens=False,clean_up_tokenization_spaces=False).encode('utf-8')),n_bytes_text=len((reasoning+answer).encode('utf-8')),reasoning_bytes=len(reasoning.encode()),answer_bytes=len(answer.encode()),
                truncated=r.get('finish_reason')=='length',finish_reason=r.get('finish_reason'),style=style,native_format=native_slot,format_version=fmt_version,context_window=a.context,source_file=str(Path(f).relative_to(ROOT)))
            items.append((meta,p,q))
    print(f'{a.model}: style={style} new={len(items)} done={len(done)}',flush=True)
    if a.show:
        for m,p,q in items[:2]:print(m,repr(tok.decode(p[-20:])),repr(tok.decode(q[:20])),flush=True)
        return
    if not items:return
    import torch
    model=hf_load(AutoModelForCausalLM,path,rev,torch_dtype=torch.bfloat16,device_map='auto',trust_remote_code=True).eval()
    keep=_keep_kwarg(model);device=model.get_input_embeddings().weight.device
    backbone=model.model
    textconfig=model.config.get_text_config() if hasattr(model.config,'get_text_config') else model.config
    softcap=getattr(textconfig,'final_logit_softcapping',None)
    def head(hidden):
        logits=model.lm_head(hidden)
        if softcap is not None:logits=torch.tanh(logits/softcap)*softcap
        return logits
    if not a.standard_head:
        # Verify that bypassing the all-positions LM head preserves this model's
        # likelihoods. Chunked projection avoids gigabytes of vocabulary logits.
        probe=torch.tensor([(items[0][1]+items[0][2])[-32:]],device=device)
        with torch.inference_mode():
            expected=model(input_ids=probe,use_cache=False).logits
            actual=head(backbone(input_ids=probe,use_cache=False).last_hidden_state)
            error=(expected.float()-actual.float()).abs().max().item()
        del expected,actual
        if error>0.02:raise RuntimeError(f'Chunked-head parity failed: max_abs={error}')
        print(f'CHUNKED_HEAD_PARITY max_abs={error}',flush=True)
    stop=[False]
    signal.signal(signal.SIGTERM,lambda *_:stop.__setitem__(0,True));signal.signal(signal.SIGINT,lambda *_:stop.__setitem__(0,True))
    rows=[]
    def save():
        nonlocal old,rows
        if not rows:return
        old=pd.concat([old,pd.DataFrame(rows)],ignore_index=True);tmp=fp.with_suffix('.tmp.parquet');old.to_parquet(tmp,index=False);os.replace(tmp,fp);rows=[]
        print(f'CHECKPOINT {a.model} rows={len(old)} time={time.strftime("%H:%M:%S")}',flush=True)
    # windows: all q positions are targets exactly once; preceding prompt and q retained up to context.
    tasks=[];state={}
    for n,(meta,p,q) in enumerate(items):
        state[n]=[meta,0.,0.,0,0]
        full=p+q;start=len(p)
        while start<len(full):
            end=min(len(full),start+min(a.target_tokens,a.context-1))
            left=max(0,end-a.context);seq=full[left:end];k=end-start
            tasks.append((n,seq,k,start-len(p)));state[n][4]+=1;start=end
    tasks.sort(key=lambda z:len(z[1]));finished=0
    for ii in range(0,len(tasks),a.batch_size):
        if stop[0] or (out/'STOP').exists():break
        while (out/'PAUSE').exists():
            save()
            if stop[0]:return
            time.sleep(2)
        batch=tasks[ii:ii+a.batch_size];L=max(len(x[1]) for x in batch);K=max(x[2] for x in batch)
        ids=torch.zeros((len(batch),L),dtype=torch.long,device=device);att=torch.zeros_like(ids)
        for j,(_,seq,_,_) in enumerate(batch):ids[j,L-len(seq):]=torch.tensor(seq,device=device);att[j,L-len(seq):]=1
        kw=dict(input_ids=ids,attention_mask=att,position_ids=(att.cumsum(-1)-1).clamp(min=0),use_cache=False)
        with torch.inference_mode():
            if a.standard_head:
                if keep:kw[keep]=K+1
                logits=model(**kw).logits[:,-K-1:-1]
            else:hidden=backbone(**kw).last_hidden_state[:,-K-1:-1]
            for j,(n,seq,k,offset) in enumerate(batch):
                target=ids[j,-k:];vals=[]
                for lo in range(0,k,128):
                    region=slice(K-k+lo,K-k+min(k,lo+128))
                    l=(logits[j,region] if a.standard_head else head(hidden[j,region])).float()
                    v=-torch.nn.functional.cross_entropy(l,target[lo:lo+128].to(l.device),reduction='none');vals.extend(v.double().cpu().tolist())
                st=state[n];nr=max(0,min(k,st[0]['n_r']-offset));st[1]+=sum(vals);st[2]+=sum(vals[:nr]);st[3]+=k;st[4]-=1
                if st[4]==0:
                    m=st[0];assert st[3]==m['n_tok'];m.update(total_lp=st[1],mean_lp=st[1]/st[3],total_lp_r=st[2],total_lp_a=st[1]-st[2],lp_r=st[2]/m['n_r'] if m['n_r'] else float('nan'),lp_a=(st[1]-st[2])/m['n_a'] if m['n_a'] else float('nan'),score_complete=True)
                    rows.append(m);finished+=1;del state[n]
        if a.standard_head:del logits
        else:del hidden
        if len(rows)>=16:save()
    save();print(f'FINISH {a.model} texts={finished} remaining={len(state)}',flush=True)
if __name__=='__main__':main()
