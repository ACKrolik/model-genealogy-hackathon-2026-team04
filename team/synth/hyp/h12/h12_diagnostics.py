"""Collection quality only: no student labels and no student data."""
import collections,json,pathlib
import numpy as np
HERE=pathlib.Path(__file__).parent;T=['large','beam','inkling','muse','ergo','maverick','large3','nemotron']
P={r['id']:r for r in map(json.loads,(HERE/'h12_prompts.jsonl').read_text().splitlines())}
rows=list(map(json.loads,(HERE/'teachers.jsonl').read_text().splitlines()));good={}
for r in rows:
    if r.get('answer') is not None:good[r['teacher'],r['id'],r['sample']]=r
ids=sorted(p for p in P if all(sum((t,p,k) in good for k in range(5))>=3 for t in T))
summary={'split':'teacher-only collection diagnostic; not student evaluation','valid_samples_by_teacher':dict(collections.Counter(t for t,_,_ in good)),'complete_prompts':len(ids),'cost_all_saved_attempts_usd':sum(r.get('cost') or 0 for r in rows),'categories':{}}
for cat in ['reasoning','math','IF','agentic','all']:
    ix=[p for p in ids if cat=='all' or P[p]['category']==cat];arr=np.zeros((len(ix),8,4));a=arr.copy();b=arr.copy();wrong=[]
    for j,p in enumerate(ix):
        for z,t in enumerate(T):
            v=np.array([sum(good[t,p,k]['answer']==q for k in range(5) if (t,p,k) in good) for q in range(4)]);arr[j,z]=(v+.1)/(v.sum()+.4)
            for dest,kk in [(a,range(2)),(b,range(2,5))]:
                c=np.array([sum(good[t,p,k]['answer']==q for k in kk if (t,p,k) in good) for q in range(4)]);dest[j,z]=(c+.1)/(c.sum()+.4)
        if P[p].get('gold') is not None:wrong.append(1-arr[j,:,'ABCD'.index(P[p]['gold'])])
    dis=((arr-arr.mean(1,keepdims=True))**2).sum(-1).mean(1)
    aa=(a-a.mean(1,keepdims=True)).transpose(1,0,2).reshape(8,-1);bb=(b-b.mean(1,keepdims=True)).transpose(1,0,2).reshape(8,-1)
    sim=(aa@bb.T)/(np.linalg.norm(aa,axis=1)[:,None]*np.linalg.norm(bb,axis=1)[None,:]+1e-8)
    summary['categories'][cat]=dict(prompts=len(ix),disagree_gt_005=int((dis>.005).sum()),split_sample_teacher_retrieval=float(np.mean(sim.argmax(1)==np.arange(8))) if len(ix) else None,teacher_mean_wrong_probability=dict(zip(T,np.mean(wrong,0).tolist())) if len(wrong) else None)
(HERE/'diagnostics.json').write_text(json.dumps(summary,indent=1));print(json.dumps(summary,indent=1))
