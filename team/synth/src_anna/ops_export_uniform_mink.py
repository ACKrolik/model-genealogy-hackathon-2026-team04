"""Production-only inference feature join; never reads hidden labels or scores."""
import hashlib,json,pathlib,sys
import numpy as np,pandas as pd
ROOT=pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src_h7'))
from h7_aggregate import aggregate
frame=pd.read_csv(ROOT/'outputs/minkpp_iso.csv',dtype={'student':str},float_precision='round_trip')
assert frame.student.nunique()==40
parts=[]
for s in ['d3b3835d','fc7a68f0']:
 p=ROOT/'outputs/h7/production_tokenstats'/f'{s}.parquet'
 d=pd.read_parquet(p);assert len(d)==64 and set(d.model)=={s}
 assert np.isfinite(d.min_k_pp).all();parts.append(d)
path=ROOT/'outputs/anna_runs/r9_production';path.mkdir(exist_ok=True)
target=path/'hidden_minkpp.parquet';aggregate(pd.concat(parts),['min_k_pp'],target)
hidden=pd.read_parquet(target)[list(frame.columns)]
assert hidden.student.nunique()==2 and len(hidden)==80
out=pd.concat([frame,hidden],ignore_index=True).sort_values(list(frame.columns)[:3]).reset_index(drop=True)
assert len(out)==1680 and out.student.nunique()==42
f=ROOT/'outputs/minkpp_iso_uniform.csv';assert not f.exists(),'immutable output exists'
out.to_csv(f,index=False)
print(json.dumps(dict(file=str(f),sha256=hashlib.sha256(f.read_bytes()).hexdigest(),rows=len(out),students=42,inference_only_hidden=True)),flush=True)
