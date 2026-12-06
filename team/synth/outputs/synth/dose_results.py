import argparse
import json

import pandas as pd

from diagnostics import paired_ranks
from evaluate import BASE, OUT, atomic_frame, feature_pack, fold_contrast, labels_long


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('experiment', choices=['repeat_dose', 'fresh_dose'])
    args = parser.parse_args()
    experiment = OUT / args.experiment
    files = sorted((experiment / 'students').glob('*/logprobs_quick.parquet'))
    if not files:
        raise SystemExit(f'No completed runs under {experiment}')
    labels = {file.parent.name: json.loads((file.parent / 'label.json').read_text()) for file in files}
    reference = json.loads((OUT / 'labels.json').read_text())
    assert len(reference) == 24 and not set(reference) & labels.keys()
    scores = [pd.read_parquet(OUT / 'tables/logprobs.parquet'), *(pd.read_parquet(file) for file in files)]
    all_scores = pd.concat(scores, ignore_index=True)
    assert not all_scores.duplicated(['model', 'teacher', 'id']).any()
    roster = [dict(name=model, path=model, family='gemma4_unified_text') for model in [*reference, *labels]]
    dest = experiment / 'evaluation'
    features = feature_pack(all_scores, roster, {row['name']: BASE for row in roster}, OUT / 'probe_v2_quick', dest)
    keys = ['student', 'category', 'teacher']
    rows = labels_long(reference | labels).merge(features, on=keys, validate='one_to_one')
    rows = fold_contrast(rows, set(reference))
    own = rows[rows.student.isin(labels)]
    table = pd.DataFrame(row for _, group in own.groupby(['student', 'category'])
                         for row in paired_ranks(group, ('lift', 'cc', 'res', 'raw_z', 'tz')))
    table['target_tokens'] = [labels[student]['target_tokens'][cap][teacher]
                              for student, cap, teacher in zip(table.student, table.category, table.teacher)]
    table['unique_training_prompts'] = [labels[student]['unique_train_prompts'][cap][teacher]
                                        for student, cap, teacher in zip(table.student, table.category, table.teacher)]
    table['split'] = 'synthetic, held-out prompts; frozen 24-student contrast reference'
    atomic_frame(table, dest / 'dose_ranks.csv')
    print(table[table.detector.isin(['lift', 'cc', 'res'])].to_string(index=False))


if __name__ == '__main__':
    main()
