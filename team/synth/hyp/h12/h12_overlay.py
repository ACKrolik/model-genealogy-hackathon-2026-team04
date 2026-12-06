"""Deployment-parity audit and frozen short-choice-only overlay on official #4."""
import argparse
import copy
import functools
import hashlib
import json
import pathlib

import numpy as np

import h12_evaluate as probe
import h12_o4_refit as refit


assert list(refit.CAPS) == probe.CAPS and list(refit.TEACHERS) == list(probe.T)
ALL = tuple(range(len(probe.S)))
PROTECTED = {'1332faaf', 'f1321ca9', '4664657d', 'de732cc1'}
VARIANTS = [None] + [(('base', metric, fraction, pool), floor)
                     for metric in ('dot', 'log', 'cosine')
                     for fraction in (.5, 1.) for pool in ('cap', 'all')
                     for floor in (0., .03)]
if probe.ERROR_PANEL:
    VARIANTS = [None] + [(('wrong_identity', 'dot', fraction, pool), floor)
                         for fraction in (.5, 1.) for pool in ('cap', 'all') for floor in (0., .03)]
MAX_LOG_ODDS = 1.25
O4 = probe.ROOT / 'outputs/official/o4_liftcc_reffree.json'
CANDIDATE = O4.with_name('cand_h12_wrongidentity.json' if probe.ERROR_PANEL else 'cand_h12_shortchoice.json')


@functools.lru_cache(None)
def fit_coefficients(train, spec):
    weights = np.zeros((len(probe.CAPS), 4))
    if spec is None:
        return weights
    method, floor = spec
    available = [index for index in train if probe.S[index] in probe.CHOICES]
    priors = probe.prior(train, tuple(available), floor, crossfit=True)
    lift = probe.ccfeatures(train)
    choices = probe.method_features(method, train)
    rate = probe.method_features(('wrong_rate', 'dot', 1., 'cap'), train) if probe.ERROR_PANEL else None
    for cap in range(len(probe.CAPS)):
        labels = probe.Y[available, cap].reshape(-1)
        if np.unique(labels).size < 2:
            continue
        parts = [probe.logit(priors[:, cap]).ravel(), np.nan_to_num(lift[available, cap]).reshape(-1, 4)]
        if rate is not None:
            parts.append(np.nan_to_num(rate[available, cap]).reshape(-1, 4))
        parts.append(np.nan_to_num(choices[available, cap]).reshape(-1, 4))
        x = np.column_stack(parts)
        fitted = probe.LogisticRegression(C=1, max_iter=2000).fit(x, labels)
        weights[cap] = fitted.coef_[0, -4:]
    return weights


def choice_delta(train, names, spec):
    if spec is None:
        return np.zeros((len(names), len(probe.CAPS), len(probe.T)))
    features = probe.features(spec[0], names, probe.admitted_refs(train))
    supported = np.array([name not in PROTECTED and probe.FAM.get(name) in probe.BASE
                          for name in names])
    supported &= np.isfinite(features).all((1, 2, 3))
    delta = np.einsum('sctf,cf->sct', np.nan_to_num(features), fit_coefficients(train, spec))
    return np.where(supported[:, None, None], np.clip(delta, -MAX_LOG_ODDS, MAX_LOG_ODDS), 0.)


def update(anchor, delta):
    probabilities = 1. / (1. + np.exp(-(probe.logit(anchor) + delta)))
    return np.where((anchor > 0.) & (anchor < 1.) & (delta != 0.), np.round(probabilities, 4), anchor)


def fold_prior(train, test):
    return refit.baseline(tuple(probe.S[index] for index in train),
                          tuple(probe.S[index] for index in test), 'o4_refit')


@functools.lru_cache(None)
def choose(train):
    def inner_predictions(spec):
        labels, predictions = [], []
        for unit in probe.UNITS:
            test = tuple(index for index in unit if index in train)
            fit = tuple(index for index in train if index not in unit)
            if not test or not fit:
                continue
            names = tuple(probe.S[index] for index in test)
            predictions.append(update(fold_prior(fit, test), choice_delta(fit, names, spec)))
            labels.append(probe.Y[list(test)])
        return probe.loss(np.concatenate(labels), np.concatenate(predictions))

    candidates = [(inner_predictions(spec), spec) for spec in VARIANTS]
    best = min(loss for loss, _ in candidates)
    tied = [(loss, spec) for loss, spec in candidates if loss <= best + .002]
    return min(tied, key=lambda row: (row[1] is not None, row[0], str(row[1])))[1]


def dev_body(probabilities):
    return {probe.PATH[name]: {cap: dict(zip(probe.T, probabilities[index, j].tolist()))
                              for j, cap in enumerate(probe.CAPS)}
            for index, name in enumerate(probe.S)}


def audit(score):
    base = np.zeros_like(probe.Y, dtype=float)
    posterior = np.zeros_like(base)
    specs = {}
    for test in probe.UNITS:
        train = tuple(index for index in ALL if index not in test)
        names = tuple(probe.S[index] for index in test)
        spec = choose(train)
        base[list(test)] = fold_prior(train, test)
        posterior[list(test)] = update(base[list(test)], choice_delta(train, names, spec))
        specs['+'.join(names)] = spec
    report = dict(split='held-out (dev LOO), all seven; twins together', selected=specs,
                  baseline_brier=probe.loss(probe.Y, base), overlay_brier=probe.loss(probe.Y, posterior),
                  next_full_dev_spec=choose(ALL))
    for name, predictions in [('baseline', base), ('overlay', posterior)]:
        body = dev_body(predictions)
        (probe.HERE / f'o4_{name}_dev_loo.json').write_text(json.dumps(body, indent=1))
        if score:
            from genealogy import DistillationPrediction
            result = DistillationPrediction(body).submit(dry_run=True)
            report[name + '_score'] = float(result.public_score)
            report[name + '_student_scores'] = result.public_student_scores
    if score:
        report['gain'] = report['overlay_score'] - report['baseline_score']
    (probe.HERE / 'overlay_audit.json').write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


def build():
    spec = choose(ALL)
    if spec is None:
        raise SystemExit('Nested deployment rule abstains when refit on all dev; no non-null candidate.')
    before = json.loads(O4.read_text())
    after = copy.deepcopy(before)
    names = []
    for name, row in probe.ST.items():
        if (name in PROTECTED or row.get('weights_only') or row.get('family') not in probe.BASE):
            continue
        values, _ = probe.read_student_choices(name)
        if values is not None and np.isfinite(values).all():
            names.append(name)
    names = tuple(sorted(names))
    shifts = choice_delta(ALL, names, spec)
    changes = {}
    for index, name in enumerate(names):
        path = probe.PATH[name]
        for j, cap in enumerate(probe.CAPS):
            cap_block = after[path].get(cap, {})
            if not isinstance(cap_block, dict):
                raise ValueError(f'Unexpected #4 capability layout for {name}')
            for k, teacher in enumerate(probe.T):
                original = cap_block.get(teacher)
                if isinstance(original, (int, float)) and 0 < original < 1:
                    revised = float(update(np.array(original), np.array(shifts[index, j, k])))
                    if revised != original:
                        changes[name] = changes.get(name, 0) + 1
                        cap_block[teacher] = revised
    if not changes:
        raise SystemExit('No supported changes; leave #4 untouched.')
    CANDIDATE.write_text(json.dumps(after, indent=2) + '\n')
    manifest = dict(candidate=str(CANDIDATE), select_on='dev-only nested LOO', spec=spec,
                    model_coverage=list(names), changed_cells=sum(changes.values()),
                    changed_students=changes, protected=sorted(PROTECTED),
                    o4_sha256=hashlib.sha256(O4.read_bytes()).hexdigest(),
                    candidate_sha256=hashlib.sha256(CANDIDATE.read_bytes()).hexdigest())
    (probe.HERE / 'candidate_manifest.json').write_text(json.dumps(manifest, indent=2))
    print(json.dumps(manifest, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--audit', action='store_true')
    parser.add_argument('--score', action='store_true')
    parser.add_argument('--build', action='store_true')
    args = parser.parse_args()
    if args.audit:
        audit(args.score)
    if args.build:
        build()
