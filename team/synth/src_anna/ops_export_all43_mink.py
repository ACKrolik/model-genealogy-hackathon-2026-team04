"""Add a checkpoint's own token statistics; no control or label override."""
import hashlib, json, pathlib, sys
import numpy as np
import pandas as pd
ROOT=pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src_h7'))
from h7_aggregate import aggregate
frame=pd.read_csv(ROOT/'outputs/minkpp_iso_uniform.csv',dtype={'student':str},float_precision='round_trip')
assert frame.student.nunique()==42
raw=pd.read_parquet(ROOT/'outputs/h7/production_tokenstats/de732cc1.parquet')
assert len(raw)==64 and set(raw.model)=={'de732cc1'} and np.isfinite(raw.min_k_pp).all()
outdir=ROOT/'outputs/anna_runs/r9_uniform43';outdir.mkdir(exist_ok=True)
aggregate(raw,['min_k_pp'],outdir/'de732_minkpp.parquet')
control=pd.read_parquet(outdir/'de732_minkpp.parquet')[list(frame.columns)]
assert len(control)==40
out=pd.concat([frame,control],ignore_index=True).sort_values(list(frame.columns)[:3]).reset_index(drop=True)
assert len(out)==1720 and out.student.nunique()==43
target=ROOT/'outputs/minkpp_iso_all43.csv'
assert not target.exists(), 'Immutable export already exists'
out.to_csv(target,index=False)
print(json.dumps(dict(file=str(target),sha256=hashlib.sha256(target.read_bytes()).hexdigest(),rows=len(out),students=43)),flush=True)
