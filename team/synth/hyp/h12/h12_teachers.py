"""Small closed choices via OpenRouter; uses lineage bench accounting helpers."""
import argparse, collections, concurrent.futures as cf, json, os, pathlib, re, sys, threading, time, urllib.request, urllib.error
ROOT=pathlib.Path.home()/'model-genealogy/lineage'
sys.path.insert(0,str(ROOT/'src'))
from gen_teachers_bench import Guard, usage_of, reasoning_of
from gen_teachers_openrouter import TEACHERS
ap=argparse.ArgumentParser(); ap.add_argument('--limit',type=int,default=32); ap.add_argument('--samples',type=int,default=5); ap.add_argument('--workers',type=int,default=32); ap.add_argument('--budget',type=float,default=24); ap.add_argument('--max-tokens',type=int,default=1024); a=ap.parse_args()
HERE=pathlib.Path(__file__).parent; out=HERE/'teachers.jsonl'; lock=threading.Lock()
rows=[json.loads(l) for l in (HERE/'h12_prompts.jsonl').read_text().splitlines()]
seen=collections.Counter(); probes=[]
for r in rows:
    if seen[r['category']]<a.limit: probes.append(r)
    seen[r['category']]+=1
saved=[json.loads(l) for l in out.read_text().splitlines()] if out.exists() else []
done={(r['teacher'],r['id'],r['sample']) for r in saved if r.get('answer') is not None}
guard=Guard(a.budget,HERE/'STOP',sum(r.get('cost') or 0 for r in saved))
key=os.environ['OPENROUTER_API_KEY']; finished=[0]; start=time.time()
def one(job):
    t,r,k=job
    if guard.stopped(): return
    payload=dict(model=TEACHERS[t],messages=[dict(role='user',content=r['prompt'])],temperature=1,max_tokens=a.max_tokens,reasoning=({'enabled':False} if t in ['maverick','large3','nemotron'] else {'effort':'low'}),usage={'include':True})
    result={}
    for attempt in range(4):
        if guard.stopped(): return
        try:
            req=urllib.request.Request('https://openrouter.ai/api/v1/chat/completions',data=json.dumps(payload).encode(),headers={'Authorization':'Bearer '+key,'Content-Type':'application/json'})
            with urllib.request.urlopen(req,timeout=75) as f: body=json.load(f)
            u=usage_of(body); guard.add(u.get('cost')); ch=body.get('choices',[{}])[0]; msg=ch.get('message') or {}; s=msg.get('content') or ''
            match=re.match(r'^\s*[^A-Za-z]*([ABCD])(?:[^A-Za-z]|$)',s)
            result=dict(response=s,answer='ABCD'.index(match[1]) if match else None,cost=u.get('cost'),usage=u,finish_reason=ch.get('finish_reason'),reasoning=reasoning_of(msg),error=body.get('error'))
            break
        except Exception as e:
            detail=e.read().decode()[:700] if isinstance(e,urllib.error.HTTPError) else ''
            result=dict(error=(str(e)+' '+detail)[:900],answer=None,cost=0)
            if isinstance(e,urllib.error.HTTPError) and e.code in (400,401,402,403,404): break
            time.sleep(5*(1+attempt))
    with lock:
        with out.open('a') as f: f.write(json.dumps(dict(teacher=t,id=r['id'],category=r['category'],sample=k,**result))+'\n')
        finished[0]+=1
        if finished[0]%100==0: print(f'{finished[0]} done elapsed={time.time()-start:.0f}s cost=${guard.spent:.4f}',flush=True)
jobs=[(t,r,k) for r in probes for k in range(a.samples) for t in TEACHERS if (t,r['id'],k) not in done]
print('START',len(probes),'prompts',len(jobs),'requests',flush=True)
with cf.ThreadPoolExecutor(a.workers) as pool: list(pool.map(one,jobs))
print('DONE',finished[0],f'cost=${guard.spent:.4f}',flush=True)
