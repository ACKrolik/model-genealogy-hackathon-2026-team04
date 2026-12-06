"""Requested descriptive public-row comparison; never tune from this report."""
import json,pathlib,sys
ROOT=pathlib.Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src_anna'))
import make_submission_iso_v3 as ms
from genealogy import DistillationPrediction
key=json.loads((ROOT/'data/public_key_dev.json').read_text());out={}
for tag,name in [('o4','o4_liftcc_reffree.json'),('o7','cand_synth_quick_clean_o4.json')]:
 body=json.loads((ROOT/'outputs/official'/name).read_text());dev={r:body[r] for r in key}
 assert len(dev)==7 and all(not any(s in r for s in ['fc7a68f0','d3b3835d']) for r in dev)
 r=DistillationPrediction(ms.to_client(dev)).submit(dry_run=True)
 out[tag]={'split':'deployment public rows, NOT held-out dev evidence','score':float(r.public_score),'student_scores':dict(r.public_student_scores),'d0_cells':{c:{t:v for t,v in d.items() if isinstance(v,(int,float)) and v>.05} for c,d in next(v for k,v in dev.items() if 'd0f25bd6' in k).items()}}
p=ROOT/'outputs/anna_runs/r9_production';p.mkdir(exist_ok=True)
(p/'official4_vs7_public_descriptive.json').write_text(json.dumps(out,indent=1))
print(json.dumps(out,indent=1))
