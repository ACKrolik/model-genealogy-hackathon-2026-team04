import argparse
import json

import numpy as np
import pandas as pd

from evaluate import OUT, atomic_frame, labels_long
from prepare import save_json


def paired_ranks(group, detectors):
    positives = group[group.label == 1]
    negatives = group[group.label == 0]
    for detector in detectors:
        valid = group[detector].notna().sum() == len(group)
        if not valid or negatives.empty:
            continue
        best = group[detector].max()
        ties = (group[detector] == best).sum()
        for _, row in positives.iterrows():
            diffs = row[detector] - negatives[detector]
            yield dict(student=row.student, recipe_group=row.recipe_group, category=row.category,
                       teacher=row.teacher, supervised_tokens=row.actual_tokens, detector=detector,
                       winner_share=float(row[detector] == best) / ties,
                       matched_auc=((diffs > 0) + .5 * (diffs == 0)).mean())


def intervals(frame, rng):
    units = frame.groupby('recipe_group').agg(n=('matched_auc', 'size'),
                                               auc_sum=('matched_auc', 'sum'),
                                               top_sum=('winner_share', 'sum')).to_numpy()
    selections = rng.integers(len(units), size=(4000, len(units)))
    draws = units[selections].sum(axis=1)
    lows, highs = np.quantile(draws[:, 1:] / draws[:, :1], [.025, .975], axis=0)
    return dict(recipe_groups=len(units), positives=len(frame),
                matched_auc=frame.matched_auc.mean(), matched_auc_lo=lows[0], matched_auc_hi=highs[0],
                positive_winner_share=frame.winner_share.mean(), winner_share_lo=lows[1], winner_share_hi=highs[1])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--tag', default='quick', choices=['quick', 'v1', 'big'])
    args = parser.parse_args()
    tag = args.tag
    label_file = OUT / ('labels.json' if tag == 'quick' else f'labels_{tag}.json')
    dest = OUT / ('tables' if tag == 'quick' else f'tables_{tag}')
    labels = json.loads(label_file.read_text())
    assert len(labels) == 24
    features = pd.read_csv(dest / 'features.csv')
    frame = labels_long(labels).merge(features, on=['student', 'category', 'teacher'], validate='one_to_one')
    assert len(frame) == 24 * 4 * 8
    detectors = [key for key in ('lift', 'lift_z', 'cc', 'res', 'raw_z', 'xcap_z', 'tz', 'txcap', 'zlib_z', 'refgap_z')
                 if key in frame]
    ranks = pd.DataFrame(result for _, group in frame.groupby(['student', 'category'])
                         for result in paired_ranks(group, detectors))
    bins = [0, 5000, 10000, 20000, 50000, np.inf]
    ranges = ['0–5k', '5–10k', '10–20k', '20–50k', '50k+']
    ranks['observed_dose'] = pd.cut(ranks.supervised_tokens, bins=bins, labels=ranges)
    atomic_frame(ranks, dest / 'positive_ranks.csv')
    rng = np.random.default_rng(5104)
    out = []
    for (detector, dose), group in ranks.groupby(['detector', 'observed_dose'], observed=True):
        out.append(dict(detector=detector, observed_dose=dose, **intervals(group, rng)))
    for detector, group in ranks.groupby('detector'):
        out.append(dict(detector=detector, observed_dose='all', **intervals(group, rng)))
    report = pd.DataFrame(out)
    atomic_frame(report, dest / 'dose_recipe_bootstrap.csv')
    print(report[report.detector.isin(['lift', 'cc', 'res', 'raw_z', 'txcap'])].to_string(index=False))
    actual = frame[frame.label == 1].actual_tokens
    unique = [count for label in labels.values() for cap in label['unique_train_prompts'].values()
              for count in cap.values() if count]
    save_json(dest / 'diagnostic_metadata.json', dict(
        split='synthetic, held-out prompts; uncertainty clustered by recipe group',
        positive_cells=len(actual), control_students=2, total_students=len(labels),
        min_supervised_tokens=int(actual.min()), median_supervised_tokens=float(actual.median()),
        max_supervised_tokens=int(actual.max()), median_unique_prompts_per_positive=float(np.median(unique)),
        note='Dose means repeated supervised target tokens, not unique tokens; between-recipe associations are not causal. '
             'Winner share is per true teacher, and unlike capability-cell top-1 it treats multiple true teachers separately. '
             'Bootstrap intervals condition on the observed cohort feature transform and do not capture domain transfer.'))


if __name__ == '__main__':
    main()
