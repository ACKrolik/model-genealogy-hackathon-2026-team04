"""Nested dev-only audit of a logit overlay on the refitted #4 lift_cc method."""

import argparse
import functools
import hashlib
import json
import pathlib
import sys

import numpy as np
import pandas as pd

ROOT = pathlib.Path.home() / 'model-genealogy/lineage'
OUT = ROOT / 'outputs/h11'
sys.path.insert(0, str(ROOT / 'src_nova'))
import make_submission as nova
from common import all_students, cfg, control_paths, teacher_names
from genealogy import DistillationPrediction

CONFIG = cfg()
CAPS = list(CONFIG['categories'])
TEACHERS = teacher_names(CONFIG)
ROSTER = {row['name']: row for row in all_students(CONFIG)}
PATHS = {name: row['path'] for name, row in ROSTER.items()}
FAMILIES = {name: row.get('family') for name, row in ROSTER.items()}
KEY = json.loads((ROOT / 'data/public_key_dev.json').read_text())
DEV = tuple(sorted(name for name, path in PATHS.items() if path in KEY))
TWINS = ('397bf05a', '5ea7dcfd')
LOCKBOX = {'fc7a68f0', 'd3b3835d'}
assert len(DEV) == 7 and not LOCKBOX.intersection(DEV)
UNITS = (TWINS,) + tuple((name,) for name in DEV if name not in TWINS)
CONTROLS = {name for name in DEV if PATHS[name] in control_paths(CONFIG)}
CONTROL_FOR = {FAMILIES[name]: name for name in CONTROLS}
LABELS = {
    name: np.asarray([[KEY[PATHS[name]]['ground_truth'].get(cap, {}).get(teacher, 0)
                       for teacher in TEACHERS] for cap in CAPS], dtype=float)
    for name in DEV
}
COLUMNS = ['cc_cap', 'cc_all', 'rk_cap', 'rk_all', 'prior_logit']
GRID = ((0., 0.), (0., .5), (0., 1.), (0., 2.), (.03, .5), (.03, 1.), (.03, 2.))
O4 = ROOT / 'outputs/official/o4_liftcc_reffree.json'


@functools.lru_cache(None)
def score_rows():
    scores = pd.read_parquet(ROOT / 'outputs/logprobs_always.parquet',
                             filters=[('model', 'in', list(DEV))])
    assert set(scores.model) <= set(DEV)
    return scores


@functools.lru_cache(None)
def features(names):
    scores = score_rows()
    return nova.lift_features(CONFIG, None, CAPS, reference_free=True, _lp=scores[scores.model.isin(names)])


def evidence(source, first_only):
    rows = json.loads(source.read_text())
    by_cell = {}
    seen = set()
    for row in rows:
        _, name, _, sample, *_ = row['tag'].split('_')
        if first_only and sample != '0':
            continue
        assert row['tag'] not in seen and name not in LOCKBOX
        seen.add(row['tag'])
        probs = np.array([row['p'][teacher] for teacher in TEACHERS])
        assert np.isfinite(probs).all() and (probs >= 0).all() and abs(probs.sum() - 1) < 1e-7
        by_cell.setdefault((name, row['category']), []).append(probs)
    names = sorted({name for name, _ in by_cell})
    logs, raw, adjusted = {}, {}, {}
    for name in names:
        means = np.asarray([np.mean(by_cell[name, cap], axis=0) for cap in CAPS])
        logs[name] = np.log(np.maximum(means, .002))
        raw[name] = standardize(logs[name], logs[name])
    for name in names:
        control = CONTROL_FOR.get(FAMILIES[name])
        adjusted[name] = standardize(logs[name] - logs[control], logs[name]) if control in logs else raw[name]
    return raw, adjusted, {name: [len(by_cell[name, cap]) for cap in CAPS] for name in names}


def standardize(value, scale):
    return (value - value.mean(axis=-1, keepdims=True)) / (scale.std(axis=-1, keepdims=True) + 1e-6)


def inner_splits(train):
    for unit in UNITS:
        test = tuple(name for name in unit if name in train)
        if test:
            yield tuple(name for name in train if name not in unit), test


@functools.lru_cache(None)
def baseline(train, test, kind):
    if kind == 'global':
        prior = np.mean([LABELS[name] for name in train], axis=0)
        return np.repeat(prior[None], len(test), axis=0)
    training = tuple(name for name in train if name not in CONTROLS)
    records = [(PATHS[name], cap, teacher, LABELS[name][j, k], 0.)
               for name in training for j, cap in enumerate(CAPS) for k, teacher in enumerate(TEACHERS)]
    labels = pd.DataFrame(records, columns=['path', 'cap', 'teacher', 'label', 'tokens'])
    families = {PATHS[name]: family for name, family in FAMILIES.items()}
    prior = nova.family_prior(labels, families, CAPS, TEACHERS)
    pri_fn = lambda _: (lambda family, cap, teacher: nova.prior_for(prior, family, cap, teacher))
    pred = np.asarray([[[nova.prior_for(prior, FAMILIES[name], cap, teacher) for teacher in TEACHERS]
                         for cap in CAPS] for name in test])
    frame = features(tuple(sorted(train)))
    own_frames = []
    for name in test:
        test_frame = features(tuple(sorted(train + (name,))))
        own_frames.append(test_frame[test_frame.path == PATHS[name]])
    for cap_index, cap in enumerate(CAPS):
        design = nova.design(frame, pd.DataFrame(), {}, labels, pri_fn, families, cap)
        if design.label.nunique() < 2:
            continue
        model = nova._lr().fit(design[COLUMNS], design.label)
        for index, own in enumerate(own_frames):
            if own.empty:
                continue
            test_design = nova.design(own, pd.DataFrame(), {}, None, pri_fn, families, cap)
            by_teacher = dict(zip(test_design.teacher, model.predict_proba(test_design[COLUMNS])[:, 1]))
            pred[index, cap_index] = [by_teacher.get(teacher, pred[index, cap_index, j])
                                      for j, teacher in enumerate(TEACHERS)]
    pred[pred < nova.MIN_P] = 0.
    return np.round(pred, 4)


def overlay(prior, style, spec):
    floor, beta = spec
    if beta == 0.:
        return prior.copy()
    posterior = 1. / (1. + np.exp(-(nova.logit(np.maximum(prior, floor)) + beta * style)))
    return np.where((prior == 0.) & (floor == 0.), 0., posterior)


def cell_loss(labels, predictions):
    return float(np.mean((labels - predictions) ** 2))


def deployment_update(prior, style, spec):
    if spec[1] == 0.:
        return prior.copy()
    update = overlay(prior, style, spec)
    return np.round(np.where(update >= nova.MIN_P, update, 0.), 4)


def style_for(name, train, kind, raw, adjusted):
    return adjusted[name] if kind == 'o4_refit' and CONTROL_FOR.get(FAMILIES[name]) in train else raw[name]


def tuning(train, kind, raw, adjusted, deploy_parity):
    labels, priors, styles, active = [], [], [], []
    for fit, held_out in inner_splits(train):
        labels.extend(LABELS[name] for name in held_out)
        priors.extend(baseline(fit, held_out, kind))
        styles.extend(style_for(name, fit, kind, raw, adjusted) for name in held_out)
        active.extend(name not in CONTROLS for name in held_out)
    labels, priors, styles = (np.asarray(values) for values in (labels, priors, styles))
    def loss(cap, spec):
        if deploy_parity:
            update = deployment_update(priors[:, cap], styles[:, cap], spec)
            update = np.where(np.asarray(active)[:, None], update, priors[:, cap])
        else:
            update = overlay(priors[:, cap], styles[:, cap], spec)
        return cell_loss(labels[:, cap], update)
    return [min(GRID, key=lambda spec: loss(j, spec))
            for j in range(len(CAPS))]


def render(name, prediction):
    return {cap: {teacher: round(float(value), 6) for teacher, value in zip(TEACHERS, prediction[j])}
            for j, cap in enumerate(CAPS)}


def evaluate(source, first_only, score, deploy_parity):
    raw, adjusted, counts = evidence(source, first_only)
    assert set(counts) == set(DEV), 'Only the dev set may be used for evaluation'
    assert len({tuple(counts[name]) for name in DEV}) == 1, 'Student coverage differs'
    tag = source.stem + ('_k0' if first_only else '') + ('_deploy' if deploy_parity else '')
    summary = {'split': 'held-out (dev LOO), grouped twins, all dev controls scored, fold-local likelihood pool and control access',
               'samples_per_capability': counts[DEV[0]], 'dev_feature_digest': feature_digest(source, first_only),
               'deploy_parity': deploy_parity, 'methods': {}}
    for kind in (('o4_refit',) if deploy_parity else ('global', 'o4_refit')):
        priors, posteriors, choices = {}, {}, {}
        for unit in UNITS:
            train = tuple(name for name in DEV if name not in unit)
            base = baseline(train, unit, kind)
            specs = tuning(train, kind, raw, adjusted, deploy_parity)
            choices['+'.join(unit)] = dict(zip(CAPS, specs))
            for index, name in enumerate(unit):
                priors[name] = base[index]
                style = style_for(name, train, kind, raw, adjusted)
                update = deployment_update if deploy_parity else overlay
                posteriors[name] = (base[index].copy() if deploy_parity and name in CONTROLS else
                                    np.asarray([update(base[index, j], style[j], specs[j]) for j in range(len(CAPS))]))
        report = {'fold_choices': choices,
                  'deploy_choices': dict(zip(CAPS, tuning(DEV, kind, raw, adjusted, deploy_parity)))}
        for method, preds in [('baseline', priors), ('style', posteriors)]:
            body = {PATHS[name]: render(name, preds[name]) for name in DEV}
            labels = np.asarray([LABELS[name] for name in DEV])
            predicted = np.asarray([preds[name] for name in DEV])
            metrics = {'cell_brier': cell_loss(labels, predicted),
                       'teacher_max_brier': cell_loss(labels.max(axis=1), predicted.max(axis=1)),
                       'by_capability': {cap: cell_loss(labels[:, j], predicted[:, j]) for j, cap in enumerate(CAPS)}}
            path = OUT / f'{tag}_{kind}_{method}_loo.json'
            path.write_text(json.dumps(body, indent=1))
            if score:
                result = DistillationPrediction(body).submit(dry_run=True)
                metrics['dev_loo_exact'] = result.public_score
                metrics['by_student_exact'] = {name: result.public_student_scores[PATHS[name]] for name in DEV}
            report[method] = metrics
            print('HELD_OUT_DEV_LOO', kind, method, json.dumps(metrics), flush=True)
        if score:
            report['deltas_exact'] = {name: report['style']['by_student_exact'][name] - report['baseline']['by_student_exact'][name]
                                      for name in DEV}
        summary['methods'][kind] = report
    path = OUT / f'{tag}_strict_summary.json'
    path.write_text(json.dumps(summary, indent=1))


def feature_digest(source, first_only):
    rows = json.loads(source.read_text())
    dev_rows = [row for row in rows if row['tag'].split('_')[1] in DEV
                and (not first_only or row['tag'].split('_')[3] == '0')]
    data = json.dumps(sorted(dev_rows, key=lambda row: row['tag']), sort_keys=True)
    return hashlib.sha256(data.encode()).hexdigest()


def build(source, first_only, report_path):
    audit = json.loads(report_path.read_text())
    assert audit['dev_feature_digest'] == feature_digest(source, first_only), 'Candidate method changed after dev audit'
    assert audit['deploy_parity'], 'Only a deployment-parity audit may qualify'
    report = audit['methods']['o4_refit']
    gain = report['style']['dev_loo_exact'] - report['baseline']['dev_loo_exact']
    assert gain >= 2.0, f'Leaderboard overlay did not qualify: {gain:.3f}'
    _, style, counts = evidence(source, first_only)
    assert set(counts) >= set(DEV)
    count_target = counts[DEV[0]]
    assert all(count == count_target for count in counts.values()), 'Candidate sample count mismatch'
    specs = report['deploy_choices']
    official = json.loads(O4.read_text())
    candidate = {}
    by_student = {}
    for path, entry in official.items():
        name = path.split('/')[-1][:8]
        if not entry or name in LOCKBOX or name == '4664657d':
            candidate[path] = entry
            continue
        assert name in style, name
        values = np.asarray([[entry.get(cap, {}).get(teacher, 0.) for teacher in TEACHERS] for cap in CAPS])
        amended = np.asarray([deployment_update(values[j], style[name][j], specs[cap]) for j, cap in enumerate(CAPS)])
        out = {cap: {teacher: float(value) for teacher, value in zip(TEACHERS, amended[j]) if value > 0.}
               for j, cap in enumerate(CAPS)}
        for cap in CAPS:
            if specs[cap][1] == 0. and cap in entry:
                out[cap] = entry[cap]
        candidate[path] = {cap: cells for cap, cells in out.items() if cells}
        by_student[name] = int(np.count_nonzero(amended != values))
    dest = O4.parent / 'cand_h11_style.json'
    dest.write_text(json.dumps(candidate, indent=1))
    print(json.dumps({'path': str(dest), 'held_out_dev_loo_gain': gain,
                      'candidate_cells_changed_vs_o4': sum(by_student.values()),
                      'candidate_students_changed_vs_o4': sum(value > 0 for value in by_student.values()),
                      'deploy_choices': specs, 'candidate_samples_per_capability': count_target}), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('source', type=pathlib.Path)
    parser.add_argument('--first-only', action='store_true')
    parser.add_argument('--score', action='store_true')
    parser.add_argument('--deploy-parity', action='store_true')
    parser.add_argument('--build', type=pathlib.Path)
    args = parser.parse_args()
    if args.build:
        build(args.source, args.first_only, args.build)
    else:
        evaluate(args.source, args.first_only, args.score, args.deploy_parity)
