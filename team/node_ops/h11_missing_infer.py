"""Complete frozen K1 h11 production coverage, inference only; no labels."""
import pathlib,sys,json,hashlib
ROOT=pathlib.Path.home()/'model-genealogy/lineage'
sys.path.insert(0,str(ROOT/'hyp/h11'))
import judge
out=ROOT/'outputs/h11'
old=json.loads((out/'students_all_frozen_dev.json').read_text())
names={'de732cc1','fc7a68f0','d3b3835d'}
assert not names.intersection(r['tag'].split('_')[1] for r in old)
tasks=judge.collect_tasks(ROOT/'outputs/paper_b/gen',names,'student')
assert len(tasks)==120 and len({t[0] for t in tasks})==120
manifest={'method':'frozen h11 global K1; missing production inference only','names':sorted(names),'tasks':len(tasks),'judge_sha256':hashlib.sha256((ROOT/'hyp/h11/judge.py').read_bytes()).hexdigest(),'cards_sha256':hashlib.sha256((out/'cards.json').read_bytes()).hexdigest(),'model':judge.MODEL,'labels_read':False,'task_digest':hashlib.sha256(json.dumps(tasks,sort_keys=True).encode()).hexdigest()}
(out/'missing_iso_infer.manifest.json').write_text(json.dumps(manifest,indent=2))
judge.run_judgments(tasks,out/'missing_iso_posteriors.json')
new=json.loads((out/'missing_iso_posteriors.json').read_text())
assert len(new)==120
(out/'students_iso_all43.json').write_text(json.dumps(old+new,indent=1))
print('PRODUCTION_COMPLETE',len(old+new),flush=True)
