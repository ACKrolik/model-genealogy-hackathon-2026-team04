"""Label-free norm-scalar identity controls; no ancestry labels or scores."""
import itertools, json, pathlib, random
import numpy as np
import pandas as pd

ROOT = pathlib.Path.home() / 'model-genealogy/lineage'
OUT = ROOT / 'outputs/anna_runs/r9_production'
def load(s):
    d = pd.read_parquet(ROOT / 'outputs/layernorms' / (s + '.parquet'))
    d['tensor'] = d.tensor.str.replace('model.language_model.', 'model.', regex=False)
    assert not d.tensor.duplicated().any()
    return d.set_index('tensor')[['rms', 'fro2', 'shape', 'dtype']]
cache = {}
def frame(s):
    if s not in cache: cache[s] = load(s)
    return cache[s]
def equal(a,b, tolerance=False):
    x,y = frame(a).align(frame(b), join='inner', axis=0)
    valid = (x['shape']==y['shape']) & (x['dtype']==y['dtype']) & np.isfinite(x.rms) & np.isfinite(y.rms)
    # Compare the recorded float64 scalar bit patterns, not rounded CSV text.
    same = valid & (x.rms.to_numpy().view('uint64')==y.rms.to_numpy().view('uint64')) & (x.fro2.to_numpy().view('uint64')==y.fro2.to_numpy().view('uint64'))
    if tolerance: same = valid & ((x.fro2-y.fro2).abs() <= 1e-12*np.maximum(x.fro2.abs(),1))
    return set(x.index[same]), int(valid.sum())
targets=[('d3b3835d','379dbc2a'),('7713b7e2','bf24beec'),('9c7723b2','7d6c3686')]
priv31=['13b7febb','7713b7e2','bf24beec','f1a05bbd','379dbc2a']
pool=[p for p in itertools.combinations(priv31,2) if set(p)!=set(targets[1])]
controls=random.Random(20261205).sample(pool,3)
rows=[]
for kind,pairs in [('requested',targets),('random31_private',controls)]:
    for a,b in pairs:
        same,n=equal(a,b);ba,na=equal(a,'f1321ca9');bb,nb=equal(b,'f1321ca9')
        row=dict(kind=kind,a=a,b=b,shared_comparable=n,pair_exact_scalar_count=len(same),a_base31_exact=len(ba),a_base31_comparable=na,b_base31_exact=len(bb),b_base31_comparable=nb,pair_exact_also_base31=len(same&ba&bb))
        st,_=equal(a,b,True);at,_=equal(a,'f1321ca9',True);bt,_=equal(b,'f1321ca9',True)
        row.update(pair_original_tolerance=len(st),a_base31_tolerance=len(at),b_base31_tolerance=len(bt),pair_tolerance_also_base31=len(st&at&bt))
        if (a,b)==targets[2]:
            ca,nca=equal(a,'1332faaf');cb,ncb=equal(b,'1332faaf')
            row.update(a_base12_exact=len(ca),b_base12_exact=len(cb),a_base12_comparable=nca,b_base12_comparable=ncb,pair_exact_also_base12=len(same&ca&cb))
            ca,_=equal(a,'1332faaf',True);cb,_=equal(b,'1332faaf',True)
            row.update(a_base12_tolerance=len(ca),b_base12_tolerance=len(cb),pair_tolerance_also_base12=len(st&ca&cb))
        rows.append(row)
result=dict(description='Bit-exact recorded RMS AND fro2 float64 scalars for matching tensor name, shape, dtype; does not prove tensor-byte identity.',seed=20261205,rows=rows)
(OUT/'twin_norm_controls.json').write_text(json.dumps(result,indent=2)+'\n')
for row in rows: print(json.dumps(row),flush=True)
