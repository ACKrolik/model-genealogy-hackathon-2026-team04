"""Inventory existing own-output generations without emitting response content."""
import collections, json
from common import ROOT, cfg, all_students

rows=[]
for s in all_students(cfg()):
    f=ROOT/'outputs/paper_b/gen'/f"{s['name']}.jsonl"
    counts=collections.Counter(); malformed=0
    if f.exists():
        for line in f.open():
            if not line.strip(): continue
            try: r=json.loads(line)
            except json.JSONDecodeError: malformed+=1; continue
            text=r.get('response') or r.get('answer') or ''
            if r.get('cond','none')=='none' and text and not text.startswith('<<ERROR'):
                counts[r.get('category','unknown')]+=1
    rows.append({'student':s['name'],'split':s['split'],'valid_none':sum(counts.values()),'by_category':dict(counts),'malformed':malformed})
out=ROOT/'outputs/anna_runs/r3/generation_coverage.json';out.write_text(json.dumps(rows,indent=1))
print(json.dumps(rows,indent=1))
print('COVERED',sum(r['valid_none']>0 for r in rows),'MISSING',[r['student'] for r in rows if not r['valid_none']])
