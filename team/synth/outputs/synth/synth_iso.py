import argparse
import hashlib
import json
import os
import zlib
from pathlib import Path

import numpy as np
import pandas as pd
from genealogy import DistillationPrediction

import isolation
from evaluate import atomic_frame, fit_predict, labels_long, roc, top1
from evaluate_transfer_clean import loss
from prepare import CAPS, OUT, ROOT, TEACHERS, cfg, read_jsonl, save_json


COLS = ('raw_z', 'xcap_z', 'tz', 'txcap', 'zlib_z')
KEYS = ['student', 'category', 'teacher']
DEST = OUT / 'isolation_quick'
PRIOR_RUN = ROOT / 'outputs/anna_runs/r6_nested2'
ANCHOR = PRIOR_RUN / 'iso_nested_global_own_v1.json'


def panel():
    result = {}
    for teacher in TEACHERS:
        for row in read_jsonl(OUT / 'probe_v2_quick' / f'{teacher}.jsonl'):
            text = (row.get('reasoning') or '') + (row.get('response') or '')
            assert text and (teacher, str(row['id'])) not in result
            result[teacher, str(row['id'])] = (row['category'], 8 * len(zlib.compress(text.encode(), 9)) / len(text))
    assert len(result) == len(TEACHERS) * len(CAPS) * 8
    return result


def own_features(frame, library):
    assert frame.model.nunique() == 1
    measured = isolation.features(frame, TEACHERS)
    measured = measured[measured.category.isin(CAPS)][KEYS + ['raw_z', 'xcap_z']]
    groups = frame.groupby(['model', 'teacher', 'category']).mean_lp.agg(['mean', 'std', 'count']).reset_index()
    groups['se2'] = groups['std'].fillna(0).pow(2) / groups['count'] + 1e-4
    groups['tz'] = (groups['mean'] - groups.groupby('category')['mean'].transform('mean')) / np.sqrt(groups.se2)
    contrast = []
    for row in groups.itertuples():
        others = groups[(groups.teacher == row.teacher) & (groups.category != row.category)]
        assert len(others) == len(CAPS) - 1
        mean = np.average(others['mean'], weights=others['count'])
        variance = others['std'].fillna(0).pow(2).mean() / others['count'].sum() + 1e-4
        contrast.append((row.mean - mean) / np.sqrt(row.se2 + variance))
    groups['txcap'] = contrast
    tstats = groups.rename(columns={'model': 'student'})[KEYS + ['tz', 'txcap']]
    compression = np.array([library[key][1] for key in zip(frame.teacher, frame.id)])
    normalized = frame.assign(adjusted=frame.mean_lp / compression).groupby(['model', 'category', 'teacher']).adjusted.mean()
    normalized = normalized.groupby(level='category').transform(lambda values: (values - values.mean()) / (values.std() + 1e-9))
    normalized = normalized.rename('zlib_z').reset_index().rename(columns={'model': 'student'})
    result = measured.merge(tstats, on=KEYS, validate='one_to_one').merge(normalized, on=KEYS, validate='one_to_one')
    assert len(result) == len(CAPS) * len(TEACHERS) and np.isfinite(result[list(COLS)]).all().all()
    return result


def score_features(scores, library):
    scores = scores.copy()
    scores['id'] = scores.id.astype(str)
    selected = pd.Series([(teacher, item) in library and library[teacher, item][0] == category
                          for teacher, item, category in zip(scores.teacher, scores.id, scores.category)], index=scores.index)
    scores = scores[selected]
    coverage, features = {}, []
    for student, frame in scores.groupby('model', sort=True):
        frame = frame.sort_values(['teacher', 'id'])
        duplicate = frame[frame.duplicated(['teacher', 'id'], keep=False)]
        assert duplicate.empty or duplicate.groupby(['teacher', 'id']).mean_lp.nunique(dropna=False).max() == 1
        frame = frame.drop_duplicates(['teacher', 'id'])
        coverage[student] = len(frame)
        if len(frame) == len(library) and np.isfinite(frame.mean_lp).all():
            features.append(own_features(frame, library))
    assert features
    return pd.concat(features, ignore_index=True), coverage


def synthetic_gate(train):
    parts = []
    for group in sorted(train.recipe_group.unique()):
        fitted, test = train[train.recipe_group != group], train[train.recipe_group == group].copy()
        assert not set(fitted.student) & set(test.student)
        prior = fitted.groupby(['category', 'teacher']).label.mean()
        test['global_prior'] = [prior.loc[category, teacher] for category, teacher in zip(test.category, test.teacher)]
        test['posterior'] = fit_predict(fitted, test, list(COLS))
        assert np.isfinite(test.posterior).all()
        test['fixed25'] = .75 * test.global_prior + .25 * test.posterior
        parts.append(test)
    data = pd.concat(parts, ignore_index=True)
    results = []
    for arm in ('global_prior', 'fixed25', 'posterior'):
        top, active = top1(data, arm)
        results.append(dict(arm=arm, students=data.student.nunique(), recipes=data.recipe_group.nunique(),
                            active_cells=active, top1=top, cell_auc=roc(data, arm), composite_brier=loss(data, arm)))
    atomic_frame(data, DEST / 'synthetic_recipe_oof.csv')
    atomic_frame(pd.DataFrame(results), DEST / 'synthetic_gate.csv')
    return results


def fixed25_dev(lookup, names):
    assert os.environ.get('REFEREE') != '1'
    key = set(json.loads((ROOT / 'data/public_key_dev.json').read_text()))
    assert len(key) == 7
    baseline = json.loads(ANCHOR.read_text())
    recorded = json.loads((PRIOR_RUN / 'isolation_nested_summary.json').read_text())['methods']['global/own_v1']
    assert Path(recorded['file']) == ANCHOR and key == set(baseline) == set(recorded['student_scores'])
    candidate = {}
    updated = []
    for path, caps in baseline.items():
        name = names[path]
        available = {(cap, teacher) for student, cap, teacher in lookup if student == name}
        assert not available or len(available) == len(CAPS) * len(TEACHERS)
        if not available:
            candidate[path] = caps
            continue
        updated.append(name)
        candidate[path] = {cap: {teacher: round(.75 * value + .25 * lookup[name, cap, teacher], 6)
                                 for teacher, value in cells.items()} for cap, cells in caps.items()}
    save_json(DEST / 'dev_loo_fixed25.json', candidate)
    result = DistillationPrediction(candidate).submit(dry_run=True)
    assert result.private_score is None and set(result.public_student_scores) == key
    saved = dict(split='synthetic-trained fixed overlay on nested real-dev LOO anchor, all seven with twins grouped',
                 weight=.25, baseline_score=recorded['score'], exact_score=result.public_score,
                 delta=result.public_score - recorded['score'], changed_students=updated,
                 matched_student_scores=recorded['student_scores'], student_scores=result.public_student_scores,
                 baseline_sha256=hashlib.sha256(ANCHOR.read_bytes()).hexdigest())
    save_json(DEST / 'dev_loo_fixed25_exact.json', saved)
    return saved


def run(dry):
    from common import all_students

    DEST.mkdir(exist_ok=True)
    library = panel()
    labels = json.loads((OUT / 'labels.json').read_text())
    assert len(labels) == 24 and all(entry['synthetic'] for entry in labels.values())
    synthetic_raw = pd.read_parquet(OUT / 'tables/logprobs.parquet', filters=[('model', 'in', sorted(labels))])
    synthetic, _ = score_features(synthetic_raw, library)
    synthetic = labels_long(labels).merge(synthetic, on=KEYS, validate='one_to_one')
    assert len(synthetic) == 24 * len(CAPS) * len(TEACHERS)
    gate = synthetic_gate(synthetic)
    roster = {student['path']: student['name'] for student in all_students(cfg())}
    raw = pd.concat([pd.read_parquet(path, filters=[('model', 'in', sorted(roster.values()))])
                     for path in sorted((ROOT / 'outputs/lift_v2tch').glob('g*.parquet'))], ignore_index=True)
    assert set(raw.model) <= set(roster.values())
    real, coverage = score_features(raw, library)
    score = real[KEYS].assign(score=fit_predict(synthetic, real, list(COLS)))
    assert np.isfinite(score.score).all()
    output = ROOT / 'outputs/synth_judge_iso.csv'
    atomic_frame(score[['student', 'teacher', 'category', 'score']], output)
    lookup = score.set_index(KEYS).score.to_dict()
    summary = dict(synthetic_split='24 small-dose LoRA/dense-subset students, held-out prompts and whole recipe groups',
                   synthetic_gate=gate, features=COLS, score_is='probability, not logit', path=str(output),
                   total_roster=len(roster), covered=sorted(score.student.unique()), matched_prompt_counts=coverage,
                   missing_rule='All models without complete matched 256-row quick panels keep the exact baseline.',
                   caveat='Synthetic training on Gemma4-12B base; real test features use only the checkpoint itself and '
                          'fixed teacher texts, no sibling, family, architecture, twin, control, or reference feature.')
    if dry:
        summary['fixed25_dev_dry'] = fixed25_dev(lookup, roster)
    save_json(DEST / 'summary.json', summary)
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--dev-only-dry', action='store_true')
    run(parser.parse_args().dev_only_dry)
