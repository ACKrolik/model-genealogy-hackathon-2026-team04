import argparse
import json
import sys
import zlib
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import isolation
import make_submission as nova
import ref_iso
import score_likelihood as scoring
import tstat_iso
from common import ROOT, all_students, cfg, read_jsonl
from prepare import CAPS, OUT, TEACHERS, save_json


DETECTORS = ['lift_z', 'cc', 'res', 'raw_z', 'xcap_z', 'tz', 'txcap', 'zlib_z']
TRANSFER = ['lift_z', 'cc', 'raw_z', 'xcap_z', 'tz', 'txcap', 'zlib_z']
BASE = '1332faaf'
TWIN_GROUP = {'5ea7dcfd': 'public-twins', '397bf05a': 'public-twins'}


def atomic_frame(frame, path):
    temp = path.with_suffix('.tmp')
    if path.suffix == '.csv':
        frame.to_csv(temp, index=False)
    else:
        frame.to_parquet(temp, index=False)
    temp.replace(path)


def labels_long(labels):
    return pd.DataFrame([dict(student=name, recipe_group=row.get('recipe_group', TWIN_GROUP.get(name, name)),
                              category=cap, teacher=teacher, label=row['ground_truth'].get(cap, {}).get(teacher, 0),
                              actual_tokens=row.get('actual_tokens', {}).get(cap, {}).get(teacher, 0))
                         for name, row in labels.items() for cap in CAPS for teacher in TEACHERS])


def feature_pack(likelihoods, roster, base_of, probe_dir, dest):
    dest.mkdir(exist_ok=True, parents=True)
    config = cfg()
    config['students'] = {'public': [{**student, 'base': f'reference/{base_of[student["name"]]}'}
                                     if base_of.get(student['name']) else student for student in roster], 'private': []}
    config['bases'] = {} if base_of else {
        student.get('family'): 'reference/__disabled_no_scored_rows__' for student in roster
    }
    refs = [likelihoods[likelihoods.model == ref].assign(model=f'reference/{ref}')
            for ref in sorted({base for base in base_of.values() if base})]
    names = {student['name'] for student in roster}
    own = likelihoods[likelihoods.model.isin(names)].copy()
    frame = pd.concat([own, *refs], ignore_index=True)
    wide = nova.lift_features(config, None, list(CAPS), _lp=frame)
    lift = scoring.lift_table(config, frame)
    iso = isolation.features(own, TEACHERS)
    t_path = dest / 'tstat_iso.csv'
    with patch.object(tstat_iso, 'cfg', lambda: config), patch.object(tstat_iso, 'load_scores', lambda _: own), \
            patch.object(sys, 'argv', ['tstat_iso.py', '--out', str(t_path.with_suffix('.tmp'))]):
        tstat_iso.main()
    t_path.with_suffix('.tmp').replace(t_path)
    tstat = pd.read_csv(t_path)
    raw = {}
    for file in probe_dir.glob('*.jsonl'):
        for row in read_jsonl(file):
            text = (row.get('reasoning') or '') + (row.get('response') or '')
            if text:
                raw[file.stem, str(row['id'])] = 8 * len(zlib.compress(text.encode(), 9)) / len(text)
    own['bpc'] = [raw.get((t, str(item)), np.nan) for t, item in zip(own.teacher, own.id)]
    own['zlib_ratio'] = own.mean_lp / own.bpc
    own = pd.concat([own, own.assign(category='all')], ignore_index=True)
    zl = own.groupby(['model', 'category', 'teacher']).zlib_ratio.mean().reset_index()
    zl['zlib_z'] = zl.groupby(['model', 'category']).zlib_ratio.transform(nova._zs)
    zl = zl.rename(columns={'model': 'student'})
    path_to_model = {student['path']: student['name'] for student in roster}
    wide = wide.assign(student=wide.path.map(path_to_model))
    parts = []
    for cap in (*CAPS, 'all'):
        by_cap = {f'{name}_{cap}': ('lift_z' if name == 'z' else name) for name in ('z', 'cc', 'rk', 'res', 'ccr', 'cmed', 'cmin')}
        parts.append(wide[['student', 'teacher', *by_cap]].rename(columns=by_cap).assign(category=cap))
    keys = ['student', 'teacher', 'category']
    features = pd.concat(parts, ignore_index=True).merge(lift, on=keys, how='outer', validate='one_to_one')
    for feature in (iso, tstat, zl[keys + ['zlib_z']]):
        features = features.merge(feature, on=keys, how='outer', validate='one_to_one')
    qwen = ROOT / 'outputs/ref_qwen/Qwen__Qwen2.5-7B-Instruct.parquet'
    if probe_dir.name == 'teacher_outputs' and qwen.exists() and set(ref_iso.NEED) <= set(likelihoods.columns):
        ref_path = dest / 'ref_iso.csv'
        byte_file = dest / 'logprobs.parquet'
        atomic_frame(likelihoods, byte_file)
        with patch.object(ref_iso, 'cfg', lambda: config), patch.object(sys, 'argv', [
            'ref_iso.py', '--ref', 'Qwen/Qwen2.5-7B-Instruct', '--bytes', str(byte_file),
            '--ref-file', str(qwen), '--out', str(ref_path.with_suffix('.tmp')),
        ]):
            ref_iso.main()
        ref_path.with_suffix('.tmp').replace(ref_path)
        features = features.merge(pd.read_csv(ref_path), on=keys, how='left', validate='one_to_one')
    atomic_frame(lift, dest / 'lift.csv')
    atomic_frame(wide.drop(columns='student'), dest / 'lift_features.csv')
    atomic_frame(iso, dest / 'isolation_features.csv')
    atomic_frame(features, dest / 'features.csv')
    return features


def with_pooled(features):
    all_rows = features[features.category == 'all'].drop(columns='category')
    all_rows = all_rows.rename(columns={field: f'{field}_all' for field in all_rows if field not in ['student', 'teacher']})
    return features[features.category != 'all'].merge(all_rows, on=['student', 'teacher'], how='left', validate='many_to_one')


def fold_contrast(frame, reference_students, families=None):
    rows = frame.copy()
    rows['_family'] = rows.student.map(families) if families is not None else 'synth'
    cols = ['_family', 'teacher', 'category']
    eligible = rows.student.isin(reference_students) & rows.lift.notna()
    total = rows.lift.where(eligible).groupby([rows[col] for col in cols]).transform('sum')
    count = eligible.groupby([rows[col] for col in cols]).transform('sum').astype(int)
    total -= rows.lift.where(eligible, 0)
    count -= eligible.astype(int)
    rows['_other'] = (total / count.clip(lower=1)).where(count > 0)
    rows['_cc'] = rows.lift - rows._other.fillna(0.)
    by_cell = rows.groupby(['student', 'category'])
    rows['cc'] = by_cell._cc.transform(nova._zs)
    rows['rk'] = by_cell._cc.rank(pct=True)
    rows['_res'] = np.nan
    for _, group in rows.groupby('student'):
        if group.lift.isna().all():
            continue
        obs, background = group.lift.to_numpy(), group._other.to_numpy()
        if np.isnan(background).any() or np.std(background) < 1e-12:
            result = obs - np.nanmean(obs)
        else:
            slope, intercept = np.polyfit(background, obs, 1)
            result = obs - (slope * background + intercept)
        rows.loc[group.index, '_res'] = result
    rows['res'] = rows.groupby(['student', 'category'])._res.transform(nova._zs)
    return rows.drop(columns=['_family', '_other', '_cc', '_res'])


def top1(frame, col):
    values = []
    for _, group in frame.groupby(['student', 'category']):
        if not group.label.any() or group[col].isna().all():
            continue
        best = group.loc[group[col] == group[col].max(), 'label']
        values.append(best.mean())
    return float(np.mean(values)) if values else np.nan, len(values)


def roc(frame, col):
    sample = frame.dropna(subset=[col])
    return roc_auc_score(sample.label, sample[col]) if sample.label.nunique() == 2 else np.nan


def amount_breakdown(frame, detectors):
    amounts = pd.cut(frame.actual_tokens, bins=[0, 5000, 10000, 20000, 50000, np.inf],
                     labels=['0–5k', '5–10k', '10–20k', '20–50k', '50k+'])
    output = []
    for band in amounts.cat.categories:
        positives = frame.loc[amounts == band]
        for teacher in [None, *TEACHERS]:
            sub = positives if teacher is None else positives[positives.teacher == teacher]
            comparisons = sub.merge(frame[frame.label == 0], on=['student', 'category'], suffixes=('_pos', '_neg'))
            for col in detectors:
                delta = (comparisons[f'{col}_pos'] - comparisons[f'{col}_neg']).dropna()
                output.append({'detector': col, 'amount': str(band), 'teacher': teacher or 'all', 'positives': len(sub),
                               'pairs': len(delta), 'matched_auc': ((delta > 0) + .5 * (delta == 0)).mean()})
    return pd.DataFrame(output)


def fit_predict(train, test, columns):
    predicts = np.full(len(test), np.nan)
    train = train.dropna(subset=columns)
    eligible = test[columns].notna().all(axis=1).to_numpy()
    if eligible.any() and train.label.nunique() == 2:
        model = make_pipeline(StandardScaler(), LogisticRegression(C=.3, max_iter=1000))
        model.fit(train[columns], train.label)
        predicts[eligible] = model.predict_proba(test.loc[eligible, columns])[:, 1]
    return predicts


def calibrate(synth, detectors, dest):
    predictions = []
    bins = [0, .05, .1, .2, .35, .5, .7, 1.]
    ladder = [
        ('L1_uniform', []),
        ('L2_+likelihood', ['raw_z', 'raw_z_all']),
        ('L3_+capcontrast', ['raw_z', 'raw_z_all', 'xcap', 'xcap_z']),
        ('L3_+tstat', ['raw_z', 'raw_z_all', 'tz', 'tz_all', 'txcap']),
    ]
    if 'refgap_z' in synth:
        ladder.insert(2, ('L2b_+refnorm', ['raw_z', 'raw_z_all', 'refgap', 'refgap_all', 'refgap_z', 'refgap_z_all']))
    for group in sorted(synth.recipe_group.unique()):
        train_roster = set(synth.loc[synth.recipe_group != group, 'student'])
        folded = fold_contrast(synth, train_roster)
        train = folded[folded.recipe_group != group]
        test = folded[folded.recipe_group == group]
        if not len(train):
            continue
        for detector, columns in [(d, [d]) for d in detectors] + [('combiner', TRANSFER)] + ladder:
            probabilities = fit_predict(train, test, columns) if columns else np.full(len(test), train.label.mean())
            predictions.append(test[['student', 'recipe_group', 'category', 'teacher', 'label']]
                               .assign(detector=detector, probability=probabilities,
                                       fold_prior=float(train.label.mean())))
    if not predictions:
        return pd.DataFrame()
    pred = pd.concat(predictions, ignore_index=True)
    pred_valid = pred.dropna(subset=['probability']).copy()
    if pred_valid.empty:
        return pd.DataFrame()
    pred_valid['probability_bin'] = pd.cut(pred_valid.probability, bins, include_lowest=True)
    reliability = pred_valid.groupby(['detector', 'probability_bin'], observed=False).agg(
        count=('label', 'size'), predicted=('probability', 'mean'), observed=('label', 'mean')).reset_index()
    atomic_frame(pred, dest / 'calibration_predictions.csv')
    atomic_frame(reliability, dest / 'calibration_curve.csv')
    summary = [{'detector': d, 'brier': brier_score_loss(g.label, g.probability),
                'prior_brier': brier_score_loss(g.label, g.fold_prior), 'roc_auc': roc(g, 'probability'),
                'n_cells': len(g)} for d, g in pred_valid.groupby('detector')]
    summary = pd.DataFrame(summary)
    atomic_frame(summary, dest / 'calibration_summary.csv')
    return summary


def summarize(labeled, detectors, dest, name):
    results = []
    for detector in detectors:
        top, cnt = top1(labeled, detector)
        results.append({'split': name, 'detector': detector, 'top1': top, 'active_cells': cnt,
                        'roc_auc': roc(labeled, detector), 'n_students': labeled.student.nunique()})
    summary = pd.DataFrame(results)
    atomic_frame(summary, dest)
    return summary


def group_prior(train, test, family, controls):
    train = train[~train.student.isin(controls)].assign(path=lambda data: data.student, cap=lambda data: data.category)
    prior = nova.family_prior(train, family, CAPS, TEACHERS, floor=.03)
    return np.array([0. if stu in controls else nova.prior_for(prior, family[stu], cap, tea)
                     for stu, cap, tea in zip(test.student, test.category, test.teacher)])


def proxy_score(frame, col):
    teacher = frame.groupby(['student', 'teacher'])[['label', col]].max()
    weights = ((teacher, .297, .224), (frame, .204, 1.311))
    errors = 0.
    for part, pos, neg in weights:
        errors += pos * np.mean((1 - part.loc[part.label == 1, col]) ** 2)
        errors += neg * np.mean(part.loc[part.label == 0, col] ** 2)
    return 100 * (1 - errors)


def blend(frame, weight):
    return (frame.p_synth.fillna(frame.prior) * weight + frame.prior * (1 - weight))


def real_transfer(real, synth, family, real_labels, roster, dest, controls):
    real = real.copy()
    groups = list(real.recipe_group.unique())
    if len(groups) < 3 or not real[TRANSFER].notna().all(axis=1).any():
        return

    def predict(scope, held_out):
        fit = scope[scope.recipe_group != held_out]
        evaluated = fold_contrast(scope, set(fit.student), family)
        scored = evaluated[evaluated.recipe_group == held_out].copy()
        scored['p_synth'] = fit_predict(synth, scored, TRANSFER)
        scored.loc[scored.student.isin(controls), 'p_synth'] = 0.
        scored['prior'] = group_prior(fit, scored, family, controls)
        return scored

    evaluated = []
    for outer in groups:
        train = real[real.recipe_group != outer]
        test = predict(real, outer)
        inner_all = pd.concat([predict(train, inner) for inner in train.recipe_group.unique()], ignore_index=True)
        best = max((0., .2, .4, .6, .8, 1.),
                   key=lambda weight: proxy_score(inner_all.assign(mix=blend(inner_all, weight)), 'mix'))
        test['nested_weight'] = best
        test['p_nested'] = blend(test, best)
        test['p_fixed'] = blend(test, .5)
        evaluated.append(test)
    aggregate = pd.concat(evaluated, ignore_index=True)
    assert aggregate.student.nunique() == len(real_labels)
    ids = {s['name']: s['path'] for s in roster}
    for col in ('prior', 'p_nested', 'p_fixed'):
        report = {ids[s]: {cap: dict(zip(cap_rows.teacher, cap_rows[col]))
                            for cap, cap_rows in student.groupby('category')}
                  for s, student in aggregate.groupby('student')}
        save_json(dest / f'dev_loo_{col}.json', report)
    outcomes = [{'method': col, 'proxy_score_not_official': proxy_score(aggregate, col),
                 'brier': brier_score_loss(aggregate.label, aggregate[col]),
                 'models_using_synth_features': int(aggregate.loc[aggregate.p_synth.notna(), 'student'].nunique())}
                for col in ('prior', 'p_fixed', 'p_nested')]
    atomic_frame(aggregate, dest / 'transfer_predictions.csv')
    atomic_frame(pd.DataFrame(outcomes), dest / 'transfer_summary.csv')
    print('Synthetic-trained, held-out (real dev LOO, twins together); PROXY score only:', outcomes, flush=True)


def dev_rows(tag, real_labels, base_of, probe_dir):
    if tag == 'quick':
        files = sorted((ROOT / 'outputs/lift_v2tch').glob('g*.parquet'))
    elif tag == 'v1':
        byte_tables = ROOT / 'outputs/logprobs_always_bytes'
        files = [byte_tables / f'{name}.parquet' for name in (set(real_labels) | set(base_of.values())) if name and '/' not in name]
        files = [file for file in files if file.exists()]
    else:
        return None
    names = set(real_labels) | {v for v in base_of.values() if v}
    parts = []
    for file in files:
        part = pd.read_parquet(file, filters=[('model', 'in', sorted(names))])
        parts.append(part)
    lp = pd.concat(parts, ignore_index=True)
    probe_keys = {(f.stem, str(r['id'])) for f in probe_dir.glob('*.jsonl') for r in read_jsonl(f)
                  if r.get('response') and not r['response'].startswith('<<ERROR')}
    lp['id'] = lp.id.astype(str)
    lp = lp[pd.Series([(t, i) in probe_keys for t, i in zip(lp.teacher, lp.id)], index=lp.index)]
    print('Real dev/reference score coverage:', lp.groupby('model').size().to_dict(), flush=True)
    return lp.drop_duplicates(['model', 'teacher', 'id'])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--tag', choices=['quick', 'v1', 'v2', 'big'], default='quick')
    args = ap.parse_args()
    dirs = {'quick': OUT / 'probe_v2_quick', 'v1': ROOT / 'data/teacher_outputs',
            'v2': ROOT / 'data/teacher_outputs_v2flat', 'big': OUT / 'probe_big'}
    probe_dir = dirs[args.tag]
    score_files = sorted((OUT / 'students').glob(f'*/logprobs_{args.tag}.parquet'))
    if not score_files:
        sys.exit('No scored synthetic students yet')
    lp = pd.concat([pd.read_parquet(file) for file in score_files], ignore_index=True)
    labels = {file.parent.name: json.loads((file.parent / 'label.json').read_text()) for file in score_files}
    save_json(OUT / ('labels.json' if args.tag == 'quick' else f'labels_{args.tag}.json'), labels)
    dest = OUT / ('tables' if args.tag == 'quick' else f'tables_{args.tag}')
    synthetic_roster = [dict(name=student, path=student, family='gemma4_unified_text') for student in labels]
    if 'synth00' in labels:
        lp = pd.concat([lp, lp[lp.model == 'synth00'].assign(model=BASE)], ignore_index=True)
    else:
        sys.exit('Wait for freshly scored identical-base control synth00 before computing lifts')
    assert not lp.duplicated(['model', 'teacher', 'id']).any()
    dest.mkdir(exist_ok=True, parents=True)
    atomic_frame(lp, dest / 'logprobs.parquet')
    base_of = dict.fromkeys(labels, BASE)
    features = with_pooled(feature_pack(lp, synthetic_roster, base_of, probe_dir, dest))
    keys = ['student', 'teacher', 'category']
    synth = labels_long(labels).merge(features, on=keys, how='left', validate='one_to_one')
    synth_detectors = ['lift', *DETECTORS] + (['refgap_z'] if 'refgap_z' in features else [])
    summary = summarize(synth, synth_detectors, dest / 'detector_summary.csv', 'synthetic, held-out prompts')
    atomic_frame(amount_breakdown(synth, synth_detectors), dest / 'amount_metrics.csv')
    print(summary.to_string(index=False))
    calibrated = calibrate(synth, synth_detectors, dest)
    print('Synthetic, held-out recipe groups, controls included:')
    print(calibrated.to_string(index=False))

    key = json.loads((ROOT / 'data/public_key_dev.json').read_text())
    assert len(key) == 7
    roster = [student for student in all_students(cfg()) if student['path'] in key]
    labels_dev = {student['name']: key[student['path']] for student in roster}
    family = {student['name']: student['family'] for student in roster}
    config = cfg()
    base_names = {student['path']: student['name'] for student in roster}
    bases = {s['name']: base_names.get(config['bases'].get(s['family']), config['bases'].get(s['family']))
             for s in roster}
    real_lp = dev_rows(args.tag, labels_dev, bases, probe_dir)
    if real_lp is not None and not real_lp.empty:
        dev_dir = dest / 'real_dev'
        dev_features = with_pooled(feature_pack(real_lp, roster, bases, probe_dir, dev_dir))
        real = labels_long(labels_dev).merge(dev_features, on=keys, how='left', validate='one_to_one')
        atomic_frame(real, dev_dir / 'matched_dev_features.csv')
        summarize(real, [d for d in synth_detectors if d in real], dev_dir / 'detector_summary.csv',
                  'real public dev; fixed untrained rankings')
        print('Real transfer is evaluated separately by evaluate_transfer_clean.py, without historical surrogate weights or base references.')


if __name__ == '__main__':
    main()
