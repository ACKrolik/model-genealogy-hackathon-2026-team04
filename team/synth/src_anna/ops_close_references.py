"""Score pre-registered close public references with Anna's native backend."""
import gc, hashlib, json, os, pathlib, time
os.environ['HF_HUB_OFFLINE'] = '1'
os.environ['USE_HUB_KERNELS'] = 'NO'
import pandas as pd
import torch
from huggingface_hub import snapshot_download
from transformers import AutoTokenizer, AutoConfig, AutoModelForImageTextToText
import score_likelihood_latest as sl
from common import ROOT, cfg, read_jsonl, teacher_names

OUT = ROOT/'outputs/close_references'
OUT.mkdir(exist_ok=True)
MODELS = ['google/gemma-4-12B', 'google/gemma-4-31B']
for repo in MODELS:
    if (OUT/f'{repo.replace("/", "__")}.parquet').exists():
        continue
    try:
        print('CACHED REFERENCE', repo, flush=True)
        if repo.endswith('31B'):
            import subprocess
            while int(subprocess.check_output(['nvidia-smi','--id='+os.environ.get('CUDA_VISIBLE_DEVICES','0'),'--query-gpu=memory.used','--format=csv,noheader,nounits']).decode().strip()) > 8000:
                print('WAIT 31B: co-located job memory >8GB',flush=True); time.sleep(20)
        path = snapshot_download(repo, local_files_only=True, cache_dir=str(pathlib.Path.home()/'hf-cache'),
                                 allow_patterns=['*.json','*.safetensors','*.txt','*.model','*.jinja'])
        tok = AutoTokenizer.from_pretrained(path, local_files_only=True)
        config = AutoConfig.from_pretrained(path, local_files_only=True)
        template_source = 'cached tokenizer'
        if not tok.chat_template:
            # Public pretrained Gemma4 checkpoints expose native turn/channel tokens but no Jinja template.
            # Fixed vendor-native text scaffold; depends only on this reference tokenizer, never another student.
            tok.chat_template = "{{ bos_token }}{% for message in messages %}<|turn>{{ 'model' if message['role'] == 'assistant' else message['role'] }}\n{{ message['content'] }}<turn|>\n{% endfor %}{% if add_generation_prompt %}<|turn>model\n{% endif %}"
            template_source = 'fixed Gemma4 native text scaffold (base checkpoint has no template)'
        style = sl.thinking_style(tok)
        if repo.startswith('google/gemma-4-'): style = 'gemma4'
        if style == 'none': style = 'think'
        items, meta = [], {}
        for t in teacher_names(cfg()):
            for r in read_jsonl(ROOT/'data/teacher_outputs'/f'{t}.jsonl'):
                if str(r.get('response','')).startswith('<<ERROR'): continue
                p, q = sl.build(tok,r['prompt'],r.get('reasoning'),r.get('response',''),1300,'always',style)
                if not q: continue
                k = min(len(q),len((p+q)[-sl.MAX_SEQ:])-1)
                raw = tok.decode(q[-k:],skip_special_tokens=False,clean_up_tokenization_spaces=False).encode('utf-8')
                meta[(t,str(r['id']))] = dict(n_bytes=len(raw),scored_text_sha256=hashlib.sha256(raw).hexdigest(),truncated=len(q)>=1300)
                items.append((t,r,p,q))
        original = sl.hf_load
        def loader(cls, *args, **kwargs):
            if config.model_type in ('gemma3', 'gemma4', 'gemma4_unified'): cls = AutoModelForImageTextToText
            return original(cls,*args,**kwargs)
        sl.hf_load = loader
        print('SCORING',repo,len(items),'style',style,'model_type',config.model_type,flush=True)
        start=time.time()
        rows=sl.score_hf(repo,path,None,items,cfg(),1)
        sl.hf_load=original
        frame=pd.DataFrame(rows)
        frame['total_lp']=frame.mean_lp*frame.n_tok
        for col in ['n_bytes','scored_text_sha256','truncated']:
            frame[col]=[meta[(t,str(i))][col] for t,i in zip(frame.teacher,frame.id)]
        file=OUT/f'{repo.replace("/","__")}.parquet'
        frame.to_parquet(file,index=False)
        file.with_suffix('.manifest.json').write_text(json.dumps(dict(reference=repo,snapshot=path,max_tokens=1300,style=style,template_source=template_source,rows=len(frame),seconds=time.time()-start),indent=2))
        print('DONE',repo,len(frame),'seconds',round(time.time()-start,1),flush=True)
    except Exception as e:
        print('FAILED',repo,type(e).__name__,str(e)[:500],flush=True)
        with open(OUT/'failures.jsonl','a') as f: f.write(json.dumps(dict(reference=repo,error=type(e).__name__,detail=str(e)[:500]))+'\n')
    finally:
        if 'original' in globals(): sl.hf_load=original
        gc.collect(); torch.cuda.empty_cache()
