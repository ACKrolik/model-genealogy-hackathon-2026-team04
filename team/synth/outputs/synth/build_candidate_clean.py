import argparse
import json
import math

import numpy as np
import pandas as pd

from evaluate import (OUT, ROOT, TRANSFER, all_students, dev_rows, feature_pack, fit_predict,
                      fold_contrast, labels_long, with_pooled)
from evaluate_transfer_clean import WEIGHTS, blend, loss
from prepare import CAPS, TEACHERS, cfg, read_jsonl, save_json


PROTECTED = ('fc7a68f0', 'd3b3835d', '4664657d')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--tag', choices=['quick', 'v1'], default='quick')
    parser.add_argument('--fixed25', action='store_true')
    args = parser.parse_args()
    tag = args.tag
    official = ROOT / 'outputs/official'
    previous = json.loads((official / 'o4_liftcc_reffree.json').read_text())
    evidence_path = OUT / 'real_transfer_clean' / tag
    evidence = json.loads((evidence_path / 'exact_dev_only.json').read_text())
    assert evidence['arms']['family_synth']['delta_vs_matched'] >= 2
    assert evidence['arms']['o4_synth']['delta_vs_matched'] >= 2
    dev_key = set(json.loads((ROOT / 'data/public_key_dev.json').read_text()))
    assert len(dev_key) == 7
    score_roster = [entry for entry in all_students(cfg()) if entry['path'] in previous and not any(
        item in entry['path'] for item in PROTECTED)]
    roster = [{field: value for field, value in entry.items() if field != 'base'} for entry in score_roster]
    path_for = {row['name']: row['path'] for row in roster}
    family_for = {row['name']: row['family'] for row in roster}
    dev_names = {name for name, path in path_for.items() if path in dev_key}
    assert len(dev_names) == 7
    oof = pd.read_csv(evidence_path / 'predictions.csv', dtype={'student': str})
    assert set(oof.student) == dev_names
    eligible_families = {family_for[name] for name in oof.loc[oof.p_synth.notna(), 'student']}
    weight = min(WEIGHTS, key=lambda amount: loss(oof.assign(
        candidate=blend(oof, 'o4_refit', amount)), 'candidate'))
    if args.fixed25:
        check = json.loads((evidence_path / 'fixed25_dev_only.json').read_text())
        assert check['delta_vs_matched'] >= 2 and check['weight'] == .25
        weight = .25
    assert weight > 0
    probe_dir = OUT / 'probe_v2_quick' if tag == 'quick' else ROOT / 'data/teacher_outputs'
    raw = dev_rows(tag, path_for, {}, probe_dir)
    comparable = {(file.stem, str(row['id'])) for file in probe_dir.glob('*.jsonl') for row in read_jsonl(file)
                  if row.get('response') and not row['response'].startswith('<<ERROR')}
    covered = {name for name, model in raw.groupby('model') if set(zip(model.teacher, model.id)) == comparable}
    features = feature_pack(raw, roster, {}, probe_dir, evidence_path / 'deployment_features')
    assert all(not value for value in features.has_base.dropna())
    real = fold_contrast(with_pooled(features), dev_names, family_for)
    label_path = OUT / ('labels.json' if tag == 'quick' else 'labels_v1.json')
    labels = json.loads(label_path.read_text())
    synthetic_features = with_pooled(pd.read_csv(evidence_path / 'synthetic/features.csv'))
    synthetic = labels_long(labels).merge(synthetic_features, on=['student', 'category', 'teacher'],
                                         validate='one_to_one')
    real['p_synth'] = fit_predict(synthetic, real, TRANSFER)
    predictions = dict(previous)
    for name, frames in real.groupby('student'):
        path = path_for[name]
        if (name not in covered or family_for[name] not in eligible_families or not previous[path]
                or len(frames) != len(TEACHERS) * len(CAPS) or not np.isfinite(frames.p_synth).all()):
            continue
        baseline = previous[path]
        common = {teacher: baseline[teacher] for teacher in TEACHERS if teacher in baseline}
        update = {}
        for cap, rows in frames.groupby('category'):
            original = common | baseline.get(cap, {})
            update[cap] = {}
            for teacher, val in zip(rows.teacher, rows.p_synth):
                prior = original.get(teacher, 0.)
                if isinstance(prior, dict):
                    update[cap][teacher] = prior
                else:
                    assert math.isfinite(prior) and 0 <= prior <= 1
                    update[cap][teacher] = round((1 - weight) * prior + weight * val, 6)
        predictions[path] = update
    changed = {path for path in previous if previous[path] != predictions[path]}
    assert changed and not any(any(item in path for item in PROTECTED) for path in changed)
    suffix = '_fixed25' if args.fixed25 else ''
    candidate = official / f'cand_synth_{tag}_clean_o4{suffix}.json'
    save_json(candidate, predictions)
    save_json(evidence_path / f'deployment_manifest{suffix}.json', dict(
        candidate=str(candidate), changed_students=len(changed), deploy_mix_weight=weight,
        supported_family=sorted(eligible_families), protected_unchanged=list(PROTECTED),
        selection='predeclared risk-limited 25% overlay, no selection' if args.fixed25 else
        'unweighted mean teacher-presence and capability-cell Brier on full-dev cross-fitted predictions',
        exact_dev_only_path=str(evidence_path / ('fixed25_dev_only.json' if args.fixed25 else 'exact_dev_only.json')),
        limitations='Regular track only. Does not change lockbox rows; no new private evidence. Refitted OOF #4 is the held-out anchor.'))
    print(f'Validated shape for {len(predictions)} formulas; {len(changed)} updated; coefficient {weight}: {candidate}')


if __name__ == '__main__':
    main()
