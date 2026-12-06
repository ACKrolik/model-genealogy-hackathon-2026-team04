"""Package the frozen h11 K1 global-prior isolation branch; no evaluation calls."""
import pathlib,sys,json,hashlib
import numpy as np
ROOT=pathlib.Path.home()/'model-genealogy/lineage';OUT=ROOT/'outputs/h11'
sys.path.insert(0,str(ROOT/'hyp/h11'))
import o4 as frozen
source=OUT/'students_iso_all43.json'
report_path=OUT/'students_dev_strict_summary.json'
report=json.loads(report_path.read_text());method=report['methods']['global']
assert frozen.feature_digest(source,True)==report['dev_feature_digest']=='879e9afcb59f5a246b93aad5932564c429b925e641322fe499c50563aa5dcfe4'
rows=json.loads(source.read_text());bycell={};tags=set()
for row in rows:
    _,name,_,sample,*_=row['tag'].split('_')
    assert sample=='0' and row['tag'] not in tags
    tags.add(row['tag'])
    values=np.array([row['p'][t] for t in frozen.TEACHERS])
    assert np.isfinite(values).all() and (values>=0).all() and abs(values.sum()-1)<1e-7
    bycell.setdefault((name,row['category']),[]).append(values)
names=sorted({n for n,c in bycell});assert set(names)==set(frozen.PATHS) and len(names)==43
raw={}
for name in names:
    assert all(len(bycell[name,c])==10 for c in frozen.CAPS)
    logs=np.log(np.maximum(np.array([np.mean(bycell[name,c],axis=0) for c in frozen.CAPS]),.002))
    raw[name]=(logs-logs.mean(axis=-1,keepdims=True))/(logs.std(axis=-1,keepdims=True)+1e-6)
# Replay the existing outer payload. No API calls and no new scoring.
old_oof=json.loads((OUT/'students_dev_global_style_loo.json').read_text());replay={}
for unit in frozen.UNITS:
    train=tuple(n for n in frozen.DEV if n not in unit)
    specs=frozen.tuning(train,'global',raw,raw,False)
    assert dict(zip(frozen.CAPS,map(list,specs)))==method['fold_choices']['+'.join(unit)]
    base=frozen.baseline(train,unit,'global')
    for i,name in enumerate(unit):
        p=np.array([frozen.overlay(base[i,j],raw[name][j],specs[j]) for j in range(len(frozen.CAPS))])
        replay[frozen.PATHS[name]]=frozen.render(name,p)
assert replay==old_oof
specs=frozen.tuning(frozen.DEV,'global',raw,raw,False)
assert dict(zip(frozen.CAPS,map(list,specs)))==method['deploy_choices']
prior=np.mean([frozen.LABELS[name] for name in frozen.DEV],axis=0)
body={}
for name in names:
    pred=np.array([frozen.overlay(prior[j],raw[name][j],specs[j]) for j in range(len(frozen.CAPS))])
    body[frozen.PATHS[name]]=frozen.render(name,pred)
# Required declared public-control serialization policy, same as other ISO entries.
controls=frozen.control_paths(frozen.CONFIG)
assert len(controls)==2
for path in controls:body[path]={}
dest=ROOT/'outputs/official/cand_h11_style_iso.json'
assert not dest.exists(),'Never overwrite frozen candidate'
dest.write_text(json.dumps(body,indent=1))
hash_file=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
manifest={'method':'frozen h11 global K1 style branch, raw own evidence, no control-relative terms','candidate':str(dest),'candidate_sha256':hash_file(dest),'source_sha256':hash_file(source),'frozen_source_sha256':hash_file(OUT/'students_all_frozen_dev.json'),'cards_sha256':hash_file(OUT/'cards.json'),'judge_sha256':hash_file(ROOT/'hyp/h11/judge.py'),'o4_source_sha256':hash_file(ROOT/'hyp/h11/o4.py'),'builder_sha256':hash_file(pathlib.Path(__file__)),'report_sha256':hash_file(report_path),'dev_feature_digest':report['dev_feature_digest'],'historical_heldout_dev_loo':method['style']['dev_loo_exact'],'historical_baseline_dev_loo':method['baseline']['dev_loo_exact'],'outer_payload_exact_replay':True,'all43_40texts_each':True,'fullfit_specs':method['deploy_choices'],'dev_controls_ordinary':True,'production_control_overrides':sorted(controls),'new_eval_calls':0,'limitations':['Historical method-family exploration not independently validated by nesting','Cell Brier tuned; teacher-presence metric differs','Mandatory public-control overrides are not included in historical dev score','Synthetic style diagnostics are not a matched calibrated dev-score validation']}
(OUT/'isolation_candidate_manifest.json').write_text(json.dumps(manifest,indent=2))
print(json.dumps(manifest,indent=2),flush=True)
