import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from evaluate import (DETECTORS, amount_breakdown, atomic_frame, calibrate, feature_pack, fold_contrast,
                      labels_long, summarize, with_pooled)
from prepare import CAPS, OUT, ROOT, TEACHERS, read_jsonl, save_json

FAMILY_BASES = {'apertus1p5_text': 'synth100', 'gemma4_text': 'synth200'}


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--freeze', type=Path)
    parser.add_argument('--feature-tables', action='store_true')
    args = parser.parse_args()
    destination = args.freeze or OUT / 'families'
    if args.freeze and (destination / 'READY.json').exists():
        raise SystemExit(f'Immutable roster already exists: {destination}')
    destination.mkdir(parents=True, exist_ok=True)
    probes = ROOT / 'outputs/h11/synth_plain_probes.jsonl'
    expected = {str(row['id']): row['category'] for row in read_jsonl(probes)}
    assert len(expected) == 40
    pool = OUT / 'hf_train_v1'
    desired_score_keys = {(path.stem, str(row['id']), row['category'])
                          for path in (OUT / 'probe_v2_quick').glob('*.jsonl') for row in read_jsonl(path)}
    assert len(desired_score_keys) == len(CAPS) * len(TEACHERS) * 8
    rows, labels, features = {}, {}, {}
    for label_path in sorted((OUT / 'families').glob('*/students/*/label.json')):
        label = json.loads(label_path.read_text())
        name = label_path.parent.name
        family = label['family']
        answer_path = label_path.parents[2] / 'plain_gen' / f'{name}.jsonl'
        if not answer_path.is_file():
            continue
        assert name == label['model'] and name not in rows and label['synthetic'] and family in FAMILY_BASES
        generations = read_jsonl(answer_path)
        assert len(generations) == 40 and {str(row['id']): row['category'] for row in generations} == expected
        assert all(row['model'] == name and row['cond'] == 'none' and row['s'] == 0 and row['ntok'] > 0
                   for row in generations)
        score_path = label_path.with_name('logprobs_quick.parquet')
        score_sha = None
        if score_path.exists():
            score = pd.read_parquet(score_path)
            assert set(score.model) == {name} and np.isfinite(score.mean_lp).all() and (score.n_tok > 0).all()
            keys = set(zip(score.teacher, score.id.astype(str), score.category))
            assert keys == desired_score_keys and len(score) == len(keys)
            features.setdefault(family, {})[name] = score
            score_sha = sha(score_path)
        rows[name] = dict(family=family, recipe_group=label['recipe_group'], pool_version=label['pool_version'],
                          label=str(label_path), label_sha256=sha(label_path), answers=str(answer_path),
                          answers_sha256=sha(answer_path), answer_rows=40, nonempty_final_answers=sum(
                              bool(row['answer']) for row in generations), nonempty_reasoning=sum(
                              bool(row['reasoning']) for row in generations),
                          likelihood=str(score_path) if score_sha else None, likelihood_sha256=score_sha)
        labels[name] = label

    family_paths = {}
    if args.feature_tables:
        for family, base in FAMILY_BASES.items():
            members = features.get(family, {})
            if base not in members or len(members) < 3:
                continue
            dest = destination / f'tables_{family}'
            panel = pd.concat(members.values(), ignore_index=True)
            expected_tokens = set(zip(members[base].teacher, members[base].id.astype(str), members[base].n_tok))
            assert all(set(zip(frame.teacher, frame.id.astype(str), frame.n_tok)) == expected_tokens
                       for frame in members.values()), family
            roster = [dict(name=name, path=name, family=family) for name in members]
            measured = with_pooled(feature_pack(panel, roster, dict.fromkeys(members, base),
                                                OUT / 'probe_v2_quick', dest))
            data = labels_long({name: labels[name] for name in members}).merge(
                measured, on=['student', 'category', 'teacher'], validate='one_to_one')
            holdouts = [fold_contrast(data, set(data.loc[data.recipe_group != recipe, 'student'])).loc[
                data.recipe_group == recipe] for recipe in sorted(data.recipe_group.unique())]
            heldout = pd.concat(holdouts, ignore_index=True)
            detectors = ['lift', *DETECTORS]
            summarize(heldout, detectors, dest / 'detector_summary.csv',
                      f'synthetic {family}: disjoint prompts, recipe-held-out peer contrasts')
            atomic_frame(panel, dest / 'logprobs.parquet')
            atomic_frame(heldout, dest / 'recipe_holdout_features.csv')
            atomic_frame(amount_breakdown(heldout, detectors), dest / 'matched_auc_by_amount.csv')
            if data.recipe_group.nunique() >= 5:
                calibrate(data, detectors, dest)
            family_paths[family] = str(dest)

    if not rows:
        raise SystemExit('No verified new-family shared answers yet')
    save_json(destination / 'labels.json', labels)
    save_json(destination / 'READY.json', dict(status='synthetic; not evidence of real-data performance',
              common_probe_manifest=str(probes), common_probe_sha256=sha(probes),
              audited_train_pool=str(pool), training_split_sha256=sha(pool / 'split.json'),
              training_overlap_audit_sha256=sha(pool / 'split_audit.json'),
              synthetic_students=len(rows), fully_scored=sum(bool(row['likelihood']) for row in rows.values()),
              by_family={family: sum(row['family'] == family for row in rows.values()) for family in FAMILY_BASES},
              cohort_labels=str(destination / 'labels.json'), family_feature_tables=family_paths, students=rows))
    print(f'Verified {len(rows)} new-family synthetic checkpoints against 40 held-out prompts: {destination}', flush=True)


if __name__ == '__main__':
    main()
