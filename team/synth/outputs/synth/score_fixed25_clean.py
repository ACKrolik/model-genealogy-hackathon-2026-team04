import hashlib
import json
import os

import pandas as pd
from genealogy import DistillationPrediction

from evaluate_transfer_clean import OUT, ROOT, all_students, blend, cfg, loss
from prepare import save_json


def main():
    folder = OUT / 'real_transfer_clean/quick'
    output = folder / 'fixed25_dev_only.json'
    if output.exists():
        print(output.read_text())
        return
    assert os.environ.get('REFEREE') != '1'
    key = set(json.loads((ROOT / 'data/public_key_dev.json').read_text()))
    assert len(key) == 7
    baseline = json.loads((folder / 'dev_loo_o4_refit.json').read_text())
    exact = json.loads((folder / 'exact_dev_only.json').read_text())
    assert set(baseline) == key == set(exact['arms']['o4_refit']['dev_student_scores'])
    names = {item['name']: item['path'] for item in all_students(cfg()) if item['path'] in key}
    rows = pd.read_csv(folder / 'predictions.csv', dtype={'student': str})
    assert set(rows.student) == set(names)
    weight = .25
    rows['candidate'] = blend(rows, 'o4_refit', weight)
    candidate = {names[student]: {cap: {teacher: round(float(val), 6) for teacher, val in zip(cells.teacher, cells.candidate)}
                                  for cap, cells in frame.groupby('category')}
                 for student, frame in rows.groupby('student')}
    assert set(candidate) == key
    save_json(folder / 'dev_loo_o4_fixed25.json', candidate)
    metric = DistillationPrediction(candidate).submit(dry_run=True)
    assert metric.private_score is None and set(metric.public_student_scores) == key
    base_score = exact['arms']['o4_refit']['server_score']
    result = dict(split='synthetic-trained, held-out real dev LOO, all seven, twins grouped', weight=weight,
                  no_selection=True, matched_baseline=base_score, server_score=metric.public_score,
                  delta_vs_matched=metric.public_score - base_score, student_scores=metric.public_student_scores,
                  baseline_sha256=hashlib.sha256((folder / 'dev_loo_o4_refit.json').read_bytes()).hexdigest(),
                  cell_teacher_brier=loss(rows, 'candidate'), baseline_cell_teacher_brier=loss(rows, 'o4_refit'))
    save_json(output, result)
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
