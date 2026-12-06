import json

import numpy as np
import pandas as pd

from evaluate import (BASE, OUT, ROOT, TRANSFER, all_students, blend, cfg, dev_rows, feature_pack,
                      fit_predict, fold_contrast, group_prior, labels_long, proxy_score, with_pooled)
from prepare import CAPS, TEACHERS, read_jsonl, save_json


EXCLUDED = ('fc7a68f0', 'd3b3835d')


def main():
    dest = ROOT / 'outputs/official'
    baseline_file = dest / 'o4_liftcc_reffree.json'
    baseline = json.loads(baseline_file.read_text())
    real_dev = OUT / 'tables/real_dev'
    evidence = json.loads((real_dev / 'transfer_dev_dry_scores.json').read_text())
    assert evidence['delta'] >= 2 and len(evidence['methods']['prior']['public_dev_student_scores']) == 7
    config = cfg()
    key = json.loads((ROOT / 'data/public_key_dev.json').read_text())
    assert len(key) == 7 and all(not any(prefix in path for prefix in EXCLUDED) for path in key)
    roster = [student for student in all_students(config) if student['path'] in baseline
              and not any(prefix in student['path'] for prefix in EXCLUDED)]
    path_for = {student['name']: student['path'] for student in roster}
    name_for = {path: name for name, path in path_for.items()}
    family = {student['name']: student['family'] for student in roster}
    labelled = {name_for[path]: row for path, row in key.items()}
    known_controls = {name for name, path in path_for.items() if path in config['bases'].values()}
    bases = {name: name_for.get(config['bases'].get(family[name]), config['bases'].get(family[name]))
             for name in path_for}
    assert not any(any(prefix in str(value) for prefix in EXCLUDED) for value in bases.values())
    probes = OUT / 'probe_v2_quick'
    likelihoods = dev_rows('quick', path_for, bases, probes)
    probe_keys = {(file.stem, str(row['id'])) for file in probes.glob('*.jsonl') for row in read_jsonl(file)}
    scored = {model for model, group in likelihoods.groupby('model') if set(zip(group.teacher, group.id)) == probe_keys}

    real = with_pooled(feature_pack(likelihoods, roster, bases, probes, OUT / 'deployment_quick'))
    real = fold_contrast(real, set(labelled), family)
    synthetic_labels = json.loads((OUT / 'labels.json').read_text())
    ft = with_pooled(pd.read_csv(OUT / 'tables/features.csv'))
    synthetic = labels_long(synthetic_labels).merge(ft, on=['student', 'category', 'teacher'], validate='one_to_one')
    real['p_synth'] = fit_predict(synthetic, real, TRANSFER)
    real['prior'] = group_prior(labels_long(labelled), real, family, known_controls)
    validation_rows = pd.read_csv(real_dev / 'transfer_predictions.csv')
    assert validation_rows.student.nunique() == 7
    supported_families = {family[name] for name in validation_rows.loc[validation_rows.p_synth.notna(), 'student']
                          if name not in known_controls}
    grid = (0., .2, .4, .6, .8, 1.)
    weight = max(grid, key=lambda value: proxy_score(validation_rows.assign(mix=blend(validation_rows, value)), 'mix'))
    assert weight > 0
    real['forecast'] = blend(real, weight)

    forecast = dict(baseline)
    for name, group in real.groupby('student'):
        path = path_for[name]
        if (name in known_controls or not baseline[path] or name not in scored or family[name] not in supported_families
                or len(group) != len(CAPS) * len(TEACHERS) or not np.isfinite(group.p_synth).all()):
            continue
        forecast[path] = {cap: {teacher: round(float(probability), 6)
                                for teacher, probability in zip(rows.teacher, rows.forecast)}
                          for cap, rows in group.groupby('category')}
    changed = [path for path in baseline if forecast[path] != baseline[path]]
    assert changed and set(forecast) == set(baseline)
    assert not any(any(prefix in path for prefix in EXCLUDED) for path in changed)
    target = dest / 'cand_synth_quick_v2.json'
    save_json(target, forecast)
    save_json(OUT / 'deployment_quick' / 'candidate_manifest.json', dict(
        candidate=str(target), source_baseline=str(baseline_file), standard_quick_score_input=str(probes),
        synth_checkpoints=len(synthetic_labels), supported_families=sorted(supported_families),
        method='Apply the synthetic-trained model blended with a refitted family prior on scored, in-support cohorts. '
               'Preserve #4 everywhere else. Do not submit without approval.',
        selected_weight=weight, changed_students=len(changed),
        changed_by_family=pd.Series([family[name_for[path]] for path in changed]).value_counts().to_dict(),
        public_dev_gate=dict(matched_prior=evidence['methods']['prior']['score'],
                             nested_method=evidence['methods']['p_nested']['score'], delta=evidence['delta']),
        caveat='Prior comparison is not a matched comparison with #4. Deployment uses full-dev fit and existing '
               'feature coverage, and leaves the lockbox unchanged. No private outcomes or label inference used.'))
    print(f'Draft {target}, modified {len(changed)} scored students in {sorted(supported_families)}, weight={weight}')


if __name__ == '__main__':
    main()
