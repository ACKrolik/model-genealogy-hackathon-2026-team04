import json
from pathlib import Path

import numpy as np
import pandas as pd

from evaluate import BASE, TRANSFER, atomic_frame, feature_pack, fit_predict, fold_contrast, labels_long, summarize, with_pooled
from evaluate_transfer_clean import loss
from prepare import CAPS, OUT, ROOT, TEACHERS, read_jsonl, save_json


EXT = OUT / 'extension'
DEST = EXT / 'tables'
KEYS = ['student', 'category', 'teacher']


def report():
    original = json.loads((OUT / 'labels.json').read_text())
    assert len(original) == 24
    published = json.loads((EXT / 'labels.json').read_text())
    expected = {str(row['id']): row['category'] for row in read_jsonl(ROOT / 'outputs/h11/synth_plain_probes.jsonl')}
    assert len(expected) == 40
    extension, parts = {}, []
    for name, label in sorted(published.items()):
        path = EXT / 'students' / name / 'logprobs_quick.parquet'
        plain = EXT / 'plain_gen' / f'{name}.jsonl'
        if not path.exists() or not plain.exists():
            continue
        assert name not in original and label['model'] == name and label['synthetic']
        generations = list(read_jsonl(plain))
        assert len(generations) == 40 and {str(row['id']): row['category'] for row in generations} == expected
        assert all(row['model'] == name and row['cond'] == 'none' and row['s'] == 0 for row in generations)
        extension[name] = label
        parts.append(pd.read_parquet(path))
    if not extension:
        raise SystemExit('No complete extension scores and common generations yet')

    base_panel = pd.read_parquet(OUT / 'tables/logprobs.parquet')
    panel = pd.concat([base_panel, *parts], ignore_index=True)
    expected_scores = set(zip(base_panel.loc[base_panel.model == 'synth00', 'teacher'],
                              base_panel.loc[base_panel.model == 'synth00', 'id'],
                              base_panel.loc[base_panel.model == 'synth00', 'category'],
                              base_panel.loc[base_panel.model == 'synth00', 'n_tok']))
    assert len(expected_scores) == len(CAPS) * len(TEACHERS) * 8
    assert not panel.duplicated(['model', 'teacher', 'id']).any()
    for name, rows in panel.groupby('model'):
        assert set(zip(rows.teacher, rows.id, rows.category, rows.n_tok)) == expected_scores, name
        assert np.isfinite(rows.mean_lp).all()
    labels = original | extension
    assert set(panel.model) == set(labels) | {BASE}
    roster = [dict(name=name, path=name, family='gemma4_unified_text') for name in sorted(labels)]
    frame = with_pooled(feature_pack(panel, roster, dict.fromkeys(labels, BASE), OUT / 'probe_v2_quick', DEST))
    frame = labels_long(labels).merge(frame, on=KEYS, validate='one_to_one')
    calibrated_frame = fold_contrast(frame, set(original))
    train = calibrated_frame[calibrated_frame.student.isin(original)]
    held_out = calibrated_frame[calibrated_frame.student.isin(extension)].copy()
    assert not set(train.recipe_group) & set(held_out.recipe_group)
    held_out['p_synth'] = fit_predict(train, held_out, TRANSFER)
    prior = train.groupby(['category', 'teacher']).label.mean()
    held_out['p_prior'] = [prior.loc[category, teacher] for category, teacher in zip(held_out.category, held_out.teacher)]
    metrics = summarize(held_out, ['lift', 'cc', 'res', 'raw_z', 'zlib_z', 'p_synth', 'p_prior'],
                        DEST / 'detector_summary.csv', 'synthetic extension; independent recipes and held-out prompts')
    atomic_frame(panel, DEST / 'logprobs.parquet')
    atomic_frame(held_out, DEST / 'extension_holdout_features.csv')
    save_json(DEST / 'labels_combined.json', labels)
    manifest = dict(cohort='Additional mixed-config LoRA+dense-subset synthetic Gemma-4-12B, not real performance',
                    synthetic_extension_students=len(extension), frozen_training_students=len(original),
                    extension_replicate_groups=int(held_out.recipe_group.nunique()),
                    composite_brier_prior=loss(held_out, 'p_prior'), composite_brier_posterior=loss(held_out, 'p_synth'),
                    labels=str(DEST / 'labels_combined.json'), fixed_holdout_features=str(DEST / 'extension_holdout_features.csv'),
                    answers={name: str((OUT if name in original else EXT) / 'plain_gen' / f'{name}.jsonl') for name in labels},
                    caution='Base-aligned synthetic diagnostic; contrasts in extension_holdout_features.csv use the original 24 '
                            'as reference only. Mixed corpus/config/dose jointly change across cohorts; not a causal scale curve.')
    save_json(DEST / 'READY.json', manifest)
    print(metrics.to_string(index=False), flush=True)
    print(json.dumps({key: val for key, val in manifest.items() if key != 'answers'}, indent=2))


if __name__ == '__main__':
    report()
