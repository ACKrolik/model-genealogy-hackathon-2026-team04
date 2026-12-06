import argparse
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit, logit
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from evaluate import (OUT, ROOT, TRANSFER, all_students, atomic_frame, dev_rows, feature_pack,
                      fold_contrast, group_prior, labels_long, roc, top1, with_pooled)
from evaluate_transfer_clean import TWINS, loss
from prepare import CAPS, TEACHERS, cfg, read_jsonl, save_json


FAMILY = 'gemma4_unified_text'
KEYS = ['student', 'category', 'teacher']
CONTROLS = {'synth00', 'synth23'}
ARMS = ('raw', 'teacher_cal', 'mass')
WEIGHT = .25


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def linked_recipes(labels):
    components = {row['recipe_group']: {row['recipe_group']} for row in labels.values()}
    by_matrix = {}
    for row in labels.values():
        bits = tuple(row['ground_truth'].get(cap, {}).get(teacher, 0) for cap in CAPS for teacher in TEACHERS)
        group = row['recipe_group']
        left = components[group]
        right = components[by_matrix.setdefault(bits, group)]
        connected = left | right
        for item in connected:
            components[item] = connected
    return {name: {**row, 'recipe_group': min(components[row['recipe_group']]),
                   'source_recipe_group': row['recipe_group']} for name, row in labels.items()}


def panel_keys(probes):
    return {(file.stem, str(row['id']), row['category']) for file in probes.glob('*.jsonl')
            for row in read_jsonl(file)}


def byte_roster(dest, probes):
    original = json.loads((OUT / 'labels.json').read_text())
    extension_dir = OUT / 'extension'
    extensions = json.loads((extension_dir / 'labels.json').read_text())
    design = json.loads((extension_dir / 'extension_design.json').read_text())
    hf_pool = OUT / 'hf_train_v1'
    hf_split = json.loads((hf_pool / 'split.json').read_text())
    hf_audit = json.loads((hf_pool / 'split_audit.json').read_text())
    assert not hf_audit['training_groups_with_hits']
    assert not set(hf_split['train_hashes']) & set(hf_split['probe_hashes'])
    assert Path(design['source_train_roster']).resolve() == hf_pool.resolve()
    expected_probes = {str(row['id']): row['category']
                       for row in read_jsonl(ROOT / 'outputs/h11/synth_plain_probes.jsonl')}
    assert len(original) == 24 and len(expected_probes) == 40 and not original.keys() & extensions.keys()
    old = pd.read_parquet(OUT / 'tables/logprobs.parquet')
    old.id = old.id.astype(str)
    base = old[old.model == 'synth00']
    token_map = set(zip(base.teacher, base.id, base.category, base.n_tok))
    assert {key[:3] for key in token_map} == panel_keys(probes) and len(token_map) == 256
    chunks, manifest = [old[old.model.isin(original)]], {}
    frozen = dict(original)
    for name, entry in sorted(extensions.items()):
        folder = extension_dir / 'students' / name
        score, plain = folder / 'logprobs_quick.parquet', extension_dir / 'plain_gen' / f'{name}.jsonl'
        if not all(path.is_file() for path in (score, plain, folder / 'label.json')):
            continue
        source = entry.get('pool_version', '')
        assert source == hf_split['pool_version'] and source.startswith('j1_hf_orglike-'), (name, source)
        native_label = json.loads((folder / 'label.json').read_text())
        assert native_label | {'distillation_format': design['models'][name]['cells'], 'pool_version': source} == entry
        answers = list(read_jsonl(plain))
        assert len(answers) == 40 and {str(row['id']): row['category'] for row in answers} == expected_probes
        assert all(row['model'] == name and row['cond'] == 'none' for row in answers)
        scored = pd.read_parquet(score)
        scored.id = scored.id.astype(str)
        assert set(scored.model) == {name}
        chunks.append(scored)
        frozen[name] = entry
        manifest[name] = {'pool': source, 'likelihood_sha256': sha(score), 'answers_sha256': sha(plain),
                          'source_label_sha256': sha(folder / 'label.json')}
    assert len(manifest) >= 4
    scores = pd.concat(chunks, ignore_index=True)
    assert set(scores.model) == set(frozen) and np.isfinite(scores.mean_lp).all()
    assert not scores.duplicated(['model', 'teacher', 'id']).any()
    for name, rows in scores.groupby('model'):
        assert set(zip(rows.teacher, rows.id, rows.category, rows.n_tok)) == token_map, name
    frozen = linked_recipes(frozen)
    save_json(dest / 'labels.json', frozen)
    atomic_frame(scores, dest / 'logprobs.parquet')
    save_json(dest / 'freeze.json', {'synthetic': True, 'original_students': len(original), 'hf_extensions': manifest,
                                    'original_likelihood_sha256': sha(OUT / 'tables/logprobs.parquet'),
                                    'labels_sha256': sha(dest / 'labels.json'),
                                    'frozen_likelihood_sha256': sha(dest / 'logprobs.parquet'),
                                    'hf_split_sha256': sha(hf_pool / 'split.json'),
                                    'hf_split_audit_sha256': sha(hf_pool / 'split_audit.json'),
                                    'extension_design_sha256': sha(extension_dir / 'extension_design.json'),
                                    'probe_sha256': {file.name: sha(file) for file in sorted(probes.glob('*.jsonl'))}})
    return frozen, scores


def cross_features(frame):
    parts = []
    for recipe in sorted(frame.recipe_group.unique()):
        held = frame.recipe_group == recipe
        parts.append(fold_contrast(frame, set(frame.loc[~held, 'student'])).loc[held])
    return pd.concat(parts, ignore_index=True)


def balanced_marginals(frame):
    return frame.groupby(['recipe_group', 'teacher']).label.mean().groupby('teacher').agg(['sum', 'count'])


def posterior(train, test, arm, target=None):
    train = train.dropna(subset=TRANSFER)
    eligible = test[TRANSFER].notna().all(axis=1)
    output = pd.Series(np.nan, index=test.index, dtype=float)
    if not eligible.any():
        return output
    test_valid = test.loc[eligible]
    scaler = StandardScaler().fit(train[TRANSFER])
    train_x, test_x = scaler.transform(train[TRANSFER]), scaler.transform(test_valid[TRANSFER])
    if arm == 'teacher_cal':
        teacher_x = np.eye(len(TEACHERS))
        train_x = np.column_stack([train_x, teacher_x[pd.Categorical(train.teacher, categories=TEACHERS).codes]])
        test_x = np.column_stack([test_x, teacher_x[pd.Categorical(test_valid.teacher, categories=TEACHERS).codes]])
    group_size = train.groupby('recipe_group').student.transform('size')
    weights = group_size.mean() / group_size
    model = LogisticRegression(C=.3, max_iter=1000).fit(train_x, train.label, sample_weight=weights)
    evidence = model.decision_function(test_x)
    if arm == 'teacher_cal' and target is not None:
        source = balanced_marginals(train[~train.student.isin(CONTROLS)])
        destination = balanced_marginals(target)
        source_rate = (source['sum'] + .5) / (source['count'] + 1.)
        target_rate = (destination['sum'] + 8. * source_rate) / (destination['count'] + 8.)
        correction = (logit(target_rate) - logit(source_rate)).clip(-1., 1.)
        evidence += test_valid.teacher.map(correction).to_numpy()
    output.loc[eligible] = expit(evidence)
    return output


def soft_mass(frame, probability, prior):
    result = probability.copy()
    for _, rows in frame.groupby(['student', 'category']):
        index = rows.index
        values = probability.loc[index].to_numpy()
        if not np.isfinite(values).all():
            continue
        target = .5 * (values.sum() + prior.loc[index].sum())
        odds = logit(values.clip(1e-6, 1. - 1e-6))
        lower, upper = -16., 16.
        for _ in range(30):
            offset = (lower + upper) / 2.
            if expit(odds + offset).sum() > target:
                upper = offset
            else:
                lower = offset
        result.loc[index] = expit(odds + (lower + upper) / 2.)
    return result


def synthetic_gate(frame, dest):
    families = dict.fromkeys(frame.student.unique(), FAMILY)
    predictions = []
    calibration_roster = {}
    for recipe in sorted(frame.recipe_group.unique()):
        pool = frame[frame.recipe_group != recipe]
        available = set(pool.loc[~pool.student.isin(CONTROLS), 'recipe_group'])
        calibration_groups = sorted(available, key=lambda group: hashlib.sha256(f'{recipe}/{group}'.encode()).digest())[:4]
        calibration_roster[recipe] = calibration_groups
        calibration = pool[pool.recipe_group.isin(calibration_groups)]
        train = cross_features(pool[~pool.recipe_group.isin(calibration_groups)])
        held = fold_contrast(frame, set(train.student))
        held = held[held.recipe_group == recipe].copy()
        held['prior'] = group_prior(pool, held, families, CONTROLS)
        for arm in ARMS:
            values = posterior(train, held, arm, calibration)
            if arm == 'mass':
                values = soft_mass(held, values, held.prior)
            values.loc[held.student.isin(CONTROLS)] = np.nan
            held[arm] = (1. - WEIGHT) * held.prior + WEIGHT * values.fillna(held.prior)
        predictions.append(held[[*KEYS, 'recipe_group', 'label', 'prior', *ARMS]])
    output = pd.concat(predictions, ignore_index=True)
    scores = {arm: {'brier': float(loss(output, arm)), 'auc': float(roc(output, arm)), 'top1': top1(output, arm)[0]}
              for arm in ('prior', *ARMS)}
    groups = list(output.groupby('recipe_group'))
    for arm in ARMS:
        scores[arm]['groups_improved_vs_raw'] = int(sum(loss(group, arm) < loss(group, 'raw') for _, group in groups))
    selected = min(ARMS, key=lambda arm: scores[arm]['brier'])
    if (scores['raw']['brier'] - scores[selected]['brier'] < .002 or
            2 * scores[selected]['groups_improved_vs_raw'] <= sum(group.label.any() for _, group in groups)):
        selected = 'raw'
    atomic_frame(output, dest / 'synthetic_oof.csv')
    atomic_frame(output.groupby(['category', 'teacher'])[['label', 'prior', *ARMS]].mean().reset_index(),
                 dest / 'synthetic_teacher_marginals.csv')
    save_json(dest / 'synthetic_gate.json', {'split': 'synthetic, held-out recipe groups and prompts, not real evidence',
                                            'students': int(frame.student.nunique()), 'recipe_groups': len(groups),
                                            'calibration_only_groups_by_fold': calibration_roster,
                                            'selected': selected, 'metrics': scores})
    return selected


def real_gate(frame, dest, probes, selected, dry_run):
    key = json.loads((ROOT / 'data/public_key_dev.json').read_text())
    assert len(key) == 7 and os.environ.get('REFEREE') != '1'
    config = cfg()
    roster = [{field: value for field, value in entry.items() if field != 'base'}
              for entry in all_students(config) if entry['path'] in key]
    paths = {entry['name']: entry['path'] for entry in roster}
    families = {entry['name']: entry['family'] for entry in roster}
    controls = {name for name, path in paths.items() if path in config['bases'].values()}
    assert len(controls) == 2 and TWINS <= set(paths)
    anchor = OUT / 'real_transfer_clean/quick'
    incumbent = json.loads((anchor / 'dev_loo_o4_synth.json').read_text())
    archive = json.loads((anchor / 'exact_dev_only.json').read_text())
    baseline = archive['arms']['o4_synth']
    assert set(incumbent) == set(baseline['dev_student_scores']) == set(key)
    raw = dev_rows('quick', paths, {}, probes)
    expected_keys = panel_keys(probes)
    covered = {name for name, rows in raw.groupby('model')
               if set(zip(rows.teacher, rows.id, rows.category)) == expected_keys}
    features = with_pooled(feature_pack(raw, roster, {}, probes, dest / 'dev_features'))
    labels = labels_long({name: key[path] for name, path in paths.items()})
    real = labels.merge(features, on=KEYS, how='left', validate='one_to_one')
    train_synth = cross_features(frame)
    predictions = []
    for group in sorted(real.recipe_group.unique()):
        train = real[real.recipe_group != group]
        folded = fold_contrast(real, set(train.student), families)
        held = folded[folded.recipe_group == group].copy()
        assert not TWINS.intersection(held.student) or TWINS <= set(held.student)
        target = train[~train.student.isin(controls)]
        held['prior'] = group_prior(train, held, families, controls)
        held['incumbent'] = [incumbent[paths[name]][cap][teacher] for name, cap, teacher in zip(
            held.student, held.category, held.teacher)]
        values = posterior(train_synth, held, selected, target)
        if selected == 'mass':
            values = soft_mass(held, values, held.prior)
        eligible = held.student.isin(covered - controls) & held.student.map(families).eq(FAMILY)
        values = values.where(eligible)
        held['candidate'] = ((1. - WEIGHT) * held.incumbent + WEIGHT * values).fillna(held.incumbent)
        predictions.append(held[[*KEYS, 'recipe_group', 'label', 'incumbent', 'candidate']])
    oof = pd.concat(predictions, ignore_index=True)
    assert len(oof) == 7 * len(CAPS) * len(TEACHERS) and not oof.duplicated(KEYS).any()
    payload = {paths[name]: {cap: {teacher: round(float(val), 6) for teacher, val in zip(rows.teacher, rows.candidate)}
                             for cap, rows in group.groupby('category')} for name, group in oof.groupby('student')}
    assert set(payload) == set(key)
    result = {'split': 'synthetic-trained, held-out real dev LOO, all 7 and twins grouped', 'arm': selected,
              'baseline': 'archive of corrected nested #7 OOF; no #7 private evaluation used',
              'baseline_payload_sha256': sha(anchor / 'dev_loo_o4_synth.json'), 'weight': WEIGHT,
              'baseline_brier': loss(oof, 'incumbent'), 'candidate_brier': loss(oof, 'candidate'),
              'changed_dev_students': sorted(name for name in payload if payload[name] != incumbent[name])}
    assert not set(result['changed_dev_students']) & {paths[name] for name in controls}
    atomic_frame(oof, dest / 'real_dev_oof.csv')
    atomic_frame(oof.groupby(['category', 'teacher'])[['label', 'incumbent', 'candidate']].mean().reset_index(),
                 dest / 'real_dev_teacher_marginals.csv')
    save_json(dest / 'dev_only_payload.json', payload)
    if dry_run and result['changed_dev_students']:
        from genealogy import DistillationPrediction

        metric = DistillationPrediction(payload).submit(dry_run=True)
        assert metric.private_score is None and set(metric.public_student_scores) == set(key)
        result.update(score=metric.public_score, incumbent_score=baseline['server_score'],
                      delta=metric.public_score - baseline['server_score'], student_scores=metric.public_student_scores)
    save_json(dest / 'real_dev_gate.json', result)
    print(json.dumps(result, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--name', default='freeze_1645')
    parser.add_argument('--dev-only-dry', action='store_true')
    parser.add_argument('--synthetic-only', action='store_true')
    args = parser.parse_args()
    assert not (args.dev_only_dry and args.synthetic_only)
    assert args.name == Path(args.name).name
    dest = OUT / 'retrain' / args.name
    dest.mkdir(exist_ok=False, parents=True)
    probes = OUT / 'probe_v2_quick'
    labels, scores = byte_roster(dest, probes)
    roster = [dict(name=name, path=name, family=FAMILY) for name in labels]
    measured = with_pooled(feature_pack(scores, roster, {}, probes, dest / 'synthetic_features'))
    frame = labels_long(labels).merge(measured, on=KEYS, validate='one_to_one')
    assert len(frame) == len(labels) * len(CAPS) * len(TEACHERS) and not frame.has_base.any()
    selected = synthetic_gate(frame, dest)
    if not args.synthetic_only:
        real_gate(frame, dest, probes, selected, args.dev_only_dry)


if __name__ == '__main__':
    main()
