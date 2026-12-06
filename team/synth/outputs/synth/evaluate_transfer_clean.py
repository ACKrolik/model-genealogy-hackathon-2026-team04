import argparse
import importlib.util
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

from evaluate import (OUT, ROOT, TRANSFER, all_students, dev_rows, feature_pack,
                      fit_predict, fold_contrast, group_prior, labels_long, with_pooled)
from prepare import CAPS, TEACHERS, cfg, save_json


WEIGHTS = (0., .2, .4, .6, .8, 1.)
TWINS = frozenset(('397bf05a', '5ea7dcfd'))
ARMS = {'family_prior': 'family_prior', 'family_synth': 'family_mix',
        'o4_refit': 'o4_refit', 'o4_synth': 'o4_mix'}


def loss(frame, column):
    by_teacher = frame.groupby(['student', 'teacher'])[['label', column]].max()
    cell = np.mean((frame[column] - frame.label) ** 2)
    teacher = np.mean((by_teacher[column] - by_teacher.label) ** 2)
    return (cell + teacher) / 2


def blend(frame, prior, weight):
    posterior = frame.p_synth.fillna(frame[prior])
    return (1 - weight) * frame[prior] + weight * posterior


def o4_module():
    file = ROOT / 'hyp/h12/h12_o4_refit.py'
    spec = importlib.util.spec_from_file_location('synth_clean_o4_refit', file)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def read_synthetic(tag, probes, output):
    source = OUT / ('tables' if tag == 'quick' else 'tables_v1') / 'logprobs.parquet'
    labels_path = OUT / ('labels.json' if tag == 'quick' else 'labels_v1.json')
    labels = json.loads(labels_path.read_text())
    assert len(labels) == 24 and all(row['synthetic'] for row in labels.values())
    roster = [dict(name=name, path=name, family='gemma4_unified_text') for name in labels]
    scores = pd.read_parquet(source, filters=[('model', 'in', list(labels))])
    features = with_pooled(feature_pack(scores, roster, {}, probes, output))
    return labels_long(labels).merge(features, on=['student', 'category', 'teacher'], validate='one_to_one')


def run(tag, dry):
    dest = OUT / 'real_transfer_clean' / tag
    dest.mkdir(exist_ok=True, parents=True)
    probe = OUT / 'probe_v2_quick' if tag == 'quick' else ROOT / 'data/teacher_outputs'
    key = json.loads((ROOT / 'data/public_key_dev.json').read_text())
    assert len(key) == 7
    config = cfg()
    roster = [{field: value for field, value in item.items() if field != 'base'}
              for item in all_students(config) if item['path'] in key]
    families = {item['name']: item['family'] for item in roster}
    paths = {item['name']: item['path'] for item in roster}
    controls = {name for name, path in paths.items() if path in config['bases'].values()}
    assert len(controls) == 2 and TWINS <= paths.keys()
    labels = labels_long({name: key[path] for name, path in paths.items()})
    synth = read_synthetic(tag, probe, dest / 'synthetic')
    real = dev_rows(tag, paths, {}, probe)
    assert set(real.model) <= paths.keys()
    real_features = with_pooled(feature_pack(real, roster, {}, probe, dest / 'dev_features'))
    real = labels.merge(real_features, on=['student', 'category', 'teacher'], how='left', validate='one_to_one')
    assert all(not value for value in real.has_base.dropna())
    refit = o4_module()
    assert set(refit.DEV) == set(paths) and set(refit.CAPS) == set(CAPS) and set(refit.TEACHERS) == set(TEACHERS)
    groups = tuple(sorted(real.recipe_group.unique()))
    weights = {}

    def predict(scope, held_out):
        train = scope[scope.recipe_group != held_out]
        train_ids = tuple(sorted(train.student.unique()))
        test = fold_contrast(scope, set(train_ids), families)
        test = test[test.recipe_group == held_out].copy()
        test_ids = tuple(sorted(test.student.unique()))
        assert not set(train_ids) & set(test_ids)
        assert not (TWINS & set(train_ids) and TWINS & set(test_ids))
        test['family_prior'] = group_prior(train, test, families, controls)
        anchor = refit.baseline(train_ids, test_ids, 'o4_refit')
        test['o4_refit'] = [float(anchor[test_ids.index(name), refit.CAPS.index(cap), refit.TEACHERS.index(teacher)])
                            for name, cap, teacher in zip(test.student, test.category, test.teacher)]
        test['p_synth'] = fit_predict(synth, test, TRANSFER)
        known = test.student.isin(controls)
        test.loc[known, ['o4_refit', 'family_prior']] = 0.
        test.loc[known, 'p_synth'] = np.nan
        return test

    evaluations = []
    for group in groups:
        training = real[real.recipe_group != group]
        outer = predict(real, group)
        inner = pd.concat([predict(training, fold) for fold in training.recipe_group.unique()], ignore_index=True)
        assert not set(outer.student) & set(inner.student)
        weights[group] = {}
        for anchor, mixed in [('family_prior', 'family_mix'), ('o4_refit', 'o4_mix')]:
            value = min(WEIGHTS, key=lambda weight: loss(inner.assign(candidate=blend(inner, anchor, weight)), 'candidate'))
            weights[group][anchor] = value
            outer[mixed] = blend(outer, anchor, value)
        evaluations.append(outer)
    result = pd.concat(evaluations, ignore_index=True)
    assert len(result) == 7 * 4 * 8 and set(result.student) == set(paths)
    assert not result.duplicated(['student', 'category', 'teacher']).any()
    result.to_csv(dest / 'predictions.csv', index=False)
    summary = dict(split='synthetic-trained, held-out real nested dev LOO, all seven, twins together',
                   train_and_dev_features='reference-free; no known-control or external base likelihood references',
                   inner_objective='equal unweighted cell and max-over-capability teacher Brier; no historical weights',
                   fold_weights=weights, real_students_with_features=int(result.loc[result.p_synth.notna(), 'student'].nunique()),
                   arms={})
    for arm, column in ARMS.items():
        report = {paths[name]: {cap: {teacher: round(float(val), 6) for teacher, val in zip(rows.teacher, rows[column])}
                                for cap, rows in student.groupby('category')}
                  for name, student in result.groupby('student')}
        assert set(report) == set(key) and np.isfinite(result[column]).all()
        save_json(dest / f'dev_loo_{arm}.json', report)
        summary['arms'][arm] = dict(inner_objective_oof=loss(result, column))
        if dry:
            from genealogy import DistillationPrediction
            assert os.environ.get('REFEREE') != '1'
            metric = DistillationPrediction(report).submit(dry_run=True)
            assert metric.private_score is None and set(metric.public_student_scores) == set(key)
            summary['arms'][arm].update(server_score=metric.public_score, dev_student_scores=metric.public_student_scores)
    if dry:
        for unmixed, mixed in [('family_prior', 'family_synth'), ('o4_refit', 'o4_synth')]:
            summary['arms'][mixed]['delta_vs_matched'] = (summary['arms'][mixed]['server_score']
                                                           - summary['arms'][unmixed]['server_score'])
    save_json(dest / ('exact_dev_only.json' if dry else 'offline_result.json'), summary)
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--tag', choices=['quick', 'v1'], default='quick')
    parser.add_argument('--dev-only-dry', action='store_true')
    args = parser.parse_args()
    run(args.tag, args.dev_only_dry)
