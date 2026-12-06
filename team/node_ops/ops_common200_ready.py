"""Publish only complete, hash-verified real common200 panels; no content or labels."""
import collections,datetime,hashlib,json,pathlib,time
ROOT=pathlib.Path.home()/'model-genealogy/lineage';O=ROOT/'outputs/common_v2'
SHA='00e96d9646273b4bfc6023e98a34f0b1115ee2f9d344847d6496f8b521dfcec0'
STOP=datetime.datetime.fromisoformat('2026-12-06T02:20:00+00:00').timestamp()
def read(p):return [json.loads(x) for x in p.read_text().splitlines() if x.strip()]
while time.time()<STOP:
 complete=[];partial=[];errors=[]
 for p in sorted((O/'real').glob('*.jsonl')):
  if '.partial.' in p.name:
   partial.append(dict(student=p.name.split('.')[0],rows=len(read(p))));continue
  try:
   d=read(p);m=json.loads(p.with_suffix('.manifest.json').read_text())
   assert m['prompt_sha256']==SHA
   assert len(d)==200 and len({r['id'] for r in d})==200
   assert dict(collections.Counter(r['category'] for r in d))==dict(reasoning=50,math=50,IF=50,agentic=50)
   digest=hashlib.sha256(p.read_bytes()).hexdigest();assert digest==m['output_sha256']
   new=[r for r in d if r.get('source')=='common_v2_new160']
   assert len(new)==160 and sum(r.get('source')=='paper_b_40_s0' for r in d)==40
   assert all(isinstance(r.get('raw'),str) for r in new)
   complete.append(dict(student=p.stem,path=str(p),sha256=digest,rows=200,new160_empty_answers=sum(not r.get('answer') for r in new),new160_truncated=sum(r.get('finish_reason')=='length' for r in new)))
  except (AssertionError,FileNotFoundError,ValueError) as e:errors.append(dict(file=str(p),error=type(e).__name__))
 data=dict(updated_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),prompt_sha256=SHA,complete_count=len(complete),expected=43,complete=complete,partial=partial,errors=errors,settings=dict(k=1,temperature=1.,top_p=.95,max_tokens=700),evaluation=False)
 tmp=O/'READY.tmp.json';tmp.write_text(json.dumps(data,indent=2)+'\n');tmp.replace(O/'READY.json')
 print(data['updated_utc'],'READY',len(complete),'PARTIAL',len(partial),'ERRORS',len(errors),flush=True)
 time.sleep(45)
