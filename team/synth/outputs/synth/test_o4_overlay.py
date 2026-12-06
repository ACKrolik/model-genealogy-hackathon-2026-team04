import json
import math
import os

import numpy as np
import pandas as pd
from genealogy import DistillationPrediction

from evaluate import (OUT, ROOT, TRANSFER, all_students, cfg, fit_predict, fold_contrast,
                      labels_long, with_pooled)
from prepare import CAPS, TEACHERS, save_json


WEIGHT = .25


def overlay(anchor, predictions):
    if not anchor or len(predictions) != len(CAPS) * len(TEACHERS) or not np.isfinite(predictions.p_synth).all():
        return anchor
    assert all(key in CAPS or key in TEACHERS for key in anchor)
    common = {key: val for key, val in anchor.items() if key in TEACHERS}
    out = {}
    for cap, group in predictions.groupby('category'):
        original = common | anchor.get(cap, {})
        out[cap] = {}
        for teacher, probability in zip(group.teacher, group.p_synth):
            base = original.get(teacher, 0.)
            if isinstance(base, dict):
                out[cap][teacher] = base
            else:
                assert math.isfinite(base) and 0 <= base <= 1
                out[cap][teacher] = round((1 - WEIGHT) * base + WEIGHT * probability, 6)
    return out


def main():
    dest = OUT / 'tables/real_dev'
    outcome = dest / 'o4_fixed_overlay_scores.json'
    if outcome.exists():
        print(outcome.read_text())
        return
    assert os.environ.get('REFEREE') != '1'
    key = set(json.loads((ROOT / 'data/public_key_dev.json').read_text()))
    assert len(key) == 7
    refitted = json.loads((ROOT / 'hyp/h12/o4_baseline_dev_loo.json').read_text())
    assert set(refitted) == key
    orig_path = ROOT / 'outputs/official/o4_liftcc_reffree.json'
    orig = json.loads(orig_path.read_text())
    previous = json.loads((ROOT / 'outputs/official/cand_synth_quick_v2.json').read_text())
    deployment = {path for path in orig if orig[path] != previous[path]}
    configuration = cfg()
    mappings = {row['name']: row for row in all_students(configuration)}
    dev_for = {name: row['path'] for name, row in mappings.items() if row['path'] in key}
    rows = pd.read_csv(dest / 'transfer_predictions.csv', dtype={'student': str})
    assert set(rows.student) == set(dev_for)
    base, trial = {}, {}
    for name, group in rows.groupby('student'):
        path = dev_for[name]
        base[path] = refitted[path] if orig[path] else {}
        trial[path] = overlay(base[path], group) if path in deployment else base[path]
    assert set(base) == set(trial) == key
    assert any(base[path] != trial[path] for path in key)
    save_json(dest / 'dev_loo_o4_matched.json', base)
    save_json(dest / 'dev_loo_o4_overlay.json', trial)

    report = dict(split='held-out real dev LOO, all seven dev, twins together; baseline anchor fold-refitted',
                  synthetic_train='24 LoRA+dense Gemma-4-12B clean synthetic checkpoints', weight=WEIGHT,
                  eligible_dev_students=sum(base[path] != trial[path] for path in key), scores={})
    for name, predictions in [('o4_refit', base), ('synth_overlay', trial)]:
        result = DistillationPrediction(predictions).submit(dry_run=True)
        assert result.private_score is None and set(result.public_student_scores) == key
        report['scores'][name] = dict(score=result.public_score, student_scores=result.public_student_scores)
    report['delta'] = report['scores']['synth_overlay']['score'] - report['scores']['o4_refit']['score']
    if report['delta'] >= 2:
        real = with_pooled(pd.read_csv(OUT / 'deployment_quick/features.csv'))
        family = {name: row['family'] for name, row in mappings.items()}
        real = fold_contrast(real, set(dev_for), family)
        features = with_pooled(pd.read_csv(OUT / 'tables/features.csv'))
        label = json.loads((OUT / 'labels.json').read_text())
        synth = labels_long(label).merge(features, on=['student', 'category', 'teacher'], validate='one_to_one')
        real['p_synth'] = fit_predict(synth, real, TRANSFER)
        output = dict(orig)
        for name, group in real.groupby('student'):
            path = mappings[name]['path']
            if path in deployment:
                output[path] = overlay(orig[path], group)
        assert set(output) == set(orig)
        changes = {path for path in output if output[path] != orig[path]}
        assert changes == deployment
        candidate = ROOT / 'outputs/official/cand_synth_o4_fixed25.json'
        save_json(candidate, output)
        report['candidate'] = str(candidate)
        report['deployment_changed_students'] = len(changes)
    save_json(outcome, report)
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
