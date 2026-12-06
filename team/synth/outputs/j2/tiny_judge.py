import argparse
import hashlib
import json
import re
from pathlib import Path

from transfer import ROOT, OUT, channel, dev, family_prior, metric, rows, truth

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, logit
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler


CAPS = tuple(dev.CAPS)
TEACHERS = tuple(dev.TEACHERS)
TOKEN = re.compile(r'\w+|[^\w\s]')


def clipped(text):
    text = text.strip()
    for index, match in enumerate(TOKEN.finditer(text)):
        if index == 79:
            return text[:match.end()]
    return text


def text_bundle(records, prompts):
    by_prompt = {}
    for row in records:
        if row.get('cond', 'none') != 'none' or row.get('s', 0) != 0:
            continue
        key = row.get('prompt_id', row.get('id'))
        if key not in prompts or row['category'] != prompts[key]:
            continue
        if key in by_prompt:
            raise ValueError(f'Duplicate prompt {key}')
        trace, answer = row.get('reasoning') or '', row.get('answer') or ''
        text = row.get('text', f'<think>\n{trace}\n</think>\n{answer}' if trace else answer)
        by_prompt[key] = clipped(text)
    if set(by_prompt) != set(prompts):
        raise ValueError(f'Missing prompts: {set(prompts)-set(by_prompt)}')
    return [[by_prompt[key] for key, category in prompts.items() if category == cap] for cap in CAPS]


def features(bundle, base=None):
    packed = []
    for index, answers in enumerate(bundle):
        table = np.stack([channel(text) for text in answers])
        parts = [table.mean(0), table.std(0), np.eye(len(CAPS))[index]]
        if base is not None:
            contrasts = table - np.stack([channel(text) for text in base[index]])
            parts += [contrasts.mean(0), contrasts.std(0)]
        packed.append(np.concatenate(parts))
    return np.stack(packed)


def fold_for(labels):
    return int.from_bytes(hashlib.sha256(labels.astype(np.uint8).tobytes()).digest()[:4], 'little') % 4


def cohort(name, prompts):
    if name == 'gemma12B':
        folder = ROOT / 'outputs/synth/plain_gen'
        files = sorted(folder.glob('synth[0-9][0-9].jsonl'))
        labels = json.loads((folder.parent / 'labels.json').read_text())
        base = text_bundle(rows(folder / 'synth00.jsonl'), prompts) if files else None
        data = [(path.stem, text_bundle(raw, prompts), truth(labels[path.stem])) for path in files
                if len(raw := rows(path)) == 40]
    else:
        folder = OUT / 'tiny' / name
        files = sorted(folder.glob('[0-9]*.json'))
        base = text_bundle(json.loads((folder / 'base.json').read_text())['answers'], prompts) if files else None
        data = []
        for path in files:
            obj = json.loads(path.read_text())
            label = [[teacher in obj['recipe'][cap] for teacher in TEACHERS] for cap in CAPS]
            data.append((path.stem, text_bundle(obj['answers'], prompts), np.asarray(label, dtype=float)))
    return data, base


def as_arrays(records, base):
    inputs = np.stack([features(bundle, base) for _, bundle, _ in records])
    labels = np.stack([label for _, _, label in records])
    return inputs, labels, np.array([fold_for(label) for label in labels])


def fit(inputs, labels, method):
    width = inputs.shape[-1]
    scale = StandardScaler().fit(inputs.reshape(-1, width))

    def project(data):
        converted = scale.transform(data.reshape(-1, width)).clip(-4., 4.)
        return np.concatenate((np.ones((len(converted), 1)), converted), axis=1)

    features_train = project(inputs)
    label_flat = labels.reshape(-1, len(TEACHERS))
    prior = (labels.sum(0) + 1.) / (len(labels) + 2.)
    if method.startswith('presence'):
        def binary(design, target):
            if len(target) == 0:
                return lambda rows: np.full(len(rows), .25)
            if np.ptp(target) == 0:
                return lambda rows: np.full(len(rows), (target.sum() + 1.) / (len(target) + 2.))
            estimator = LogisticRegression(C=.055, max_iter=200).fit(design, target)
            return lambda rows: estimator.predict_proba(rows)[:, 1]

        def global_features(data):
            return np.concatenate((data.mean(1), data.std(1)), axis=1)

        def cap_features(data):
            difference = data - data.mean(1, keepdims=True)
            return np.concatenate((data, difference), axis=-1).reshape(-1, data.shape[-1] * 2)

        local = features_train.reshape(len(labels), len(CAPS), -1)
        active = labels.max(1)
        models = []
        for index in range(len(TEACHERS)):
            present = binary(global_features(local), active[:, index])
            positive = active[:, index] > 0
            where = binary(cap_features(local[positive]), labels[positive, :, index].ravel()) if positive.any() else None
            models.append((present, where))

        def predict(data):
            local = project(data).reshape(len(data), len(CAPS), -1)
            globals_, caps = global_features(local), cap_features(local)
            posterior = []
            for present, where in models:
                incidence = present(globals_)
                conditional = where(caps).reshape(len(data), len(CAPS)) if where else np.full((len(data), len(CAPS)), .25)
                if method == 'presence_max':
                    conditional = conditional / conditional.max(1, keepdims=True).clip(.025)
                posterior.append(incidence[:, None] * conditional)
            return np.stack(posterior, axis=-1)
    elif method == 'lr':
        models = [None if np.ptp(column) == 0 else LogisticRegression(C=.075, max_iter=200).fit(features_train, column)
                  for column in label_flat.T]

        def predict(data):
            design = project(data)
            outputs = [np.full(len(design), (label_flat[:, index].sum()+1)/(len(label_flat)+2))
                       if model is None else model.predict_proba(design)[:, 1] for index, model in enumerate(models)]
            return np.stack(outputs, axis=1).reshape(-1, len(CAPS), len(TEACHERS))
    else:
        pooled_labels = labels.max(1)
        cell_weight = np.where(labels > 0, 4., 1.)
        presence_weight = np.where(pooled_labels > 0, 4., 1.)
        student_index, teacher_index = np.indices(pooled_labels.shape)

        def objective(parameter):
            matrix = parameter.reshape(features_train.shape[1], len(TEACHERS))
            predicted = expit(features_train @ matrix).reshape(labels.shape)
            winners = predicted.argmax(1)
            pooled = predicted[student_index, winners, teacher_index]
            error = predicted - labels
            pooled_error = pooled - pooled_labels
            value = .5 * (np.average(error**2, weights=cell_weight) +
                          np.average(pooled_error**2, weights=presence_weight))
            gradient = error * cell_weight / cell_weight.sum()
            gradient[student_index, winners, teacher_index] += pooled_error * presence_weight / presence_weight.sum()
            derivative = gradient * predicted * (1 - predicted)
            penalty = .012 * (matrix[1:] ** 2).sum()
            matrix_grad = features_train.T @ derivative.reshape(label_flat.shape)
            matrix_grad[1:] += .024 * matrix[1:]
            return value + penalty, matrix_grad.ravel()

        initial = np.zeros((features_train.shape[1], len(TEACHERS)))
        initial[0] = logit((label_flat.sum(0) + 1.) / (len(label_flat) + 2.)) + np.log(4)
        result = minimize(objective, initial.ravel(), method='L-BFGS-B', jac=True, options={'maxiter': 135})
        if not np.isfinite(result.fun):
            raise FloatingPointError(result.message)
        weight = result.x.reshape(initial.shape)

        def predict(data):
            return expit(project(data) @ weight).reshape(-1, len(CAPS), len(TEACHERS))

    return predict, prior


def fit_synthetic(inputs, labels, folds, method):
    if not method.endswith('_cal'):
        return fit(inputs, labels, method)
    core = method.removesuffix('_cal')
    oof, priors = np.empty_like(labels), np.empty_like(labels)
    for fold in sorted(set(folds)):
        held = folds == fold
        if (~held).sum() < 4:
            return fit(inputs, labels, core)
        model, prior = fit(inputs[~held], labels[~held], core)
        oof[held], priors[held] = model(inputs[held]), prior
    weight = min((0., .25, .5, .75, 1.),
                 key=lambda strength: metric(labels, priors + strength * (oof - priors))['equal_cell_presence_brier'])
    model, prior = fit(inputs, labels, core)
    return lambda data: prior + weight * (model(data) - prior), prior


def summarize(labels, probabilities):
    positive = labels.any(-1)
    ties = probabilities == probabilities.max(-1, keepdims=True)
    return {**metric(labels, probabilities), 'students': len(labels), 'positive_cells': int(labels.sum()),
            'active_capabilities': int(positive.sum()),
            'active_top1': float(((labels * ties).sum(-1) / ties.sum(-1))[positive].mean()),
            'micro_auc': float(roc_auc_score(labels.ravel(), probabilities.ravel())),
            'teacher_presence_auc': float(roc_auc_score(labels.max(1).ravel(), probabilities.max(1).ravel()))}


def transfer_fit(data_train, data_test, method):
    train, known, folds = data_train
    test, target, test_folds = data_test
    predictions, priors = np.empty_like(target), np.empty_like(target)
    for split in sorted(set(test_folds)):
        used, held = folds != split, test_folds == split
        if used.sum() < 8:
            raise ValueError('Too few recipe-disjoint training students for crossfit')
        predict, prior = fit_synthetic(train[used], known[used], folds[used], method)
        predictions[held], priors[held] = predict(test[held]), prior
    return {'judge': summarize(target, predictions), 'matched_train_incidence': summarize(target, priors)}


def dev_check(data, real, method, real_pattern=None):
    predict, incidence = fit_synthetic(*data, method)
    inputs, labels, _ = real
    output = predict(inputs) if real_pattern is None else real_pattern
    evidence = logit(output.clip(.025, .975)) - logit(incidence.clip(.025, .975))
    if method == 'fn4':
        evidence -= np.log(4.)
    evidence = np.clip(evidence, -3, 3)
    ids = {name: index for index, name in enumerate(dev.DEV)}

    def design(train, test, gamma):
        prior = family_prior(train, test)
        indices = [ids[name] for name in test]
        if not gamma:
            return prior
        shifted = expit(logit(prior.clip(.025, .975)) + gamma * evidence[indices])
        return np.where((prior == 0.) | (prior == 1.), prior, shifted)

    gammas = (0., .125, .25, .5, 1.)
    outer, baselines, chosen = np.empty_like(labels), np.empty_like(labels), []
    for training, test in dev.inner_splits(dev.DEV):
        inner = list(dev.inner_splits(training))
        inner_labels = np.concatenate([labels[[ids[name] for name in val]] for _, val in inner])
        losses = {gamma: metric(inner_labels, np.concatenate([design(tr, val, gamma) for tr, val in inner]))
                  ['fn4_cell_presence_proxy'] for gamma in gammas}
        best = min(gammas, key=losses.get)
        chosen.append({'held_out': list(test), 'gamma': best, 'inner_fn4': losses})
        indices = [ids[name] for name in test]
        outer[indices] = design(training, test, best)
        baselines[indices] = design(training, test, 0.)
    output_arrays = {'own_answers_only': output, 'synthetic_incidence_only': np.broadcast_to(incidence, output.shape),
                     'nested_prior_overlay': outer, 'matched_family_prior': baselines}
    return ({'stats': {name: summarize(labels, value) for name, value in output_arrays.items()}, 'nested': chosen},
            {arm: {dev.PATHS[name]: dev.render(name, tensor[ids[name]]) for name in dev.DEV}
             for arm, tensor in output_arrays.items()})


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--sizes', nargs='+', default=['135M', '360M', '1.7B', 'gemma12B'])
    parser.add_argument('--minimum', type=int, default=16)
    parser.add_argument('--gemma-minimum', type=int, default=12)
    parser.add_argument('--matched-limit', type=int)
    parser.add_argument('--methods', nargs='+', choices=['lr', 'fn4', 'presence', 'presence_max', 'lr_cal', 'presence_cal'],
                        default=['lr', 'fn4'])
    parser.add_argument('--mixed', action='store_true')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    prompts = {row['id']: row['category'] for row in rows(ROOT / 'outputs/h11/synth_plain_probes.jsonl')}
    real = [(name, text_bundle(rows(ROOT / f'outputs/paper_b/gen/{name}.jsonl'), prompts), dev.LABELS[name])
            for name in dev.DEV]
    observed = {size: cohort(size, prompts) for size in args.sizes}
    usable = {size: (items[:args.matched_limit] if size != 'gemma12B' else items, base)
              for size, (items, base) in observed.items()
              if len(items) >= (args.gemma_minimum if size == 'gemma12B' else args.minimum)}
    results = {'coverage': {name: len(data[0]) for name, data in observed.items()}, 'minimum': args.minimum,
               'size_used': {name: len(data[0]) for name, data in usable.items()},
               'split_synthetic': '4 fixed recipe buckets by full label signature, exact signature always disjoint',
               'split_real': 'synthetic-trained, real dev all seven; overlay nested LOO with twins joined', 'matrix': {}, 'real': {}}
    submissions = {}
    for contrast in (False, True):
        arrays = {name: as_arrays(items, base if contrast else None) for name, (items, base) in usable.items()}
        training_sets = dict(arrays)
        if args.mixed and not contrast:
            clean = [array for name, array in arrays.items() if name != 'gemma12B']
            if len(clean) >= 2:
                training_sets['TinyMix'] = tuple(np.concatenate(parts) for parts in zip(*clean))
            if clean and 'gemma12B' in arrays:
                training_sets['TinyPlusGemma'] = tuple(np.concatenate(parts) for parts in zip(*clean, arrays['gemma12B']))
        for method in args.methods:
            for name, training in training_sets.items():
                arm = f'{name}/{method}/{"base_contrast" if contrast else "own_text"}'
                results['matrix'][arm] = {test: transfer_fit(training, value, method) for test, value in arrays.items()}
                if not contrast:
                    results['real'][arm], submissions[arm] = dev_check(training, as_arrays(real, None), method)
    args.output.write_text(json.dumps(results, indent=2) + '\n')
    args.output.with_suffix('.dev.json').write_text(json.dumps(submissions) + '\n')
    print(json.dumps({'coverage': results['coverage'], 'real': {arm: value['stats'] for arm, value in results['real'].items()}}, indent=2))


if __name__ == '__main__':
    main()
