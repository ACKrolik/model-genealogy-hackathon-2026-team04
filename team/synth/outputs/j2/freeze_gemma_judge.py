import argparse
import json
from pathlib import Path

import numpy as np
from scipy.special import expit, logit

from freeze_best_judge import CONTROLS, sha
from gemma_gate import SYNTH, connected_recipes
from tiny_judge import as_arrays, dev, fit, rows, summarize, text_bundle
from transfer import ROOT, metric, truth


STRENGTHS = (0., .125, .25, .5, .75, 1.)


def clipped_logit(values):
    return logit(np.clip(values, .01, .99))


def transfer(raw, source_prior, target_prior, strength):
    return expit(clipped_logit(target_prior) + strength * (clipped_logit(raw) - clipped_logit(source_prior)))


def crossfit(inputs, labels, groups):
    raw = np.empty_like(labels)
    prevalence = np.empty_like(labels)
    for group in np.unique(groups):
        held = groups == group
        model, prior = fit(inputs[~held], labels[~held], 'lr')
        raw[held], prevalence[held] = model(inputs[held]), prior
    return raw, prevalence


def select(raw, prevalence, labels):
    losses = {strength: metric(labels, transfer(raw, prevalence, prevalence, strength))['fn4_cell_presence_proxy']
              for strength in STRENGTHS}
    return min(losses, key=lambda strength: (losses[strength], strength)), losses


def dump_once(path, value):
    with path.open('x') as handle:
        json.dump(value, handle, sort_keys=True, indent=1)
        handle.write('\n')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('gate', type=Path)
    parser.add_argument('candidate', type=Path)
    parser.add_argument('dev_fixture', type=Path)
    args = parser.parse_args()
    manifest = args.candidate.with_suffix('.freeze.json')
    if any(path.exists() for path in (manifest, args.candidate, args.dev_fixture)):
        raise FileExistsError('Refuse to overwrite an immutable artifact')

    gate = json.loads(args.gate.read_text())
    if gate['cohort'] != 'original Gemma4-12B small-dose cohort only' or gate['students'] < 18:
        raise ValueError('Not the preregistered original Gemma cohort')
    probe_path, labels_path = ROOT / 'outputs/h11/synth_plain_probes.jsonl', SYNTH / 'labels.json'
    if sha(probe_path) != gate['probes_sha256'] or sha(labels_path) != gate['labels_sha256']:
        raise ValueError('Probe or label data changed after the synthetic gate')
    prompts = {row['id']: row['category'] for row in rows(probe_path)}
    metadata = json.loads(labels_path.read_text())
    records = []
    for name, digest in sorted(gate['text_hashes'].items()):
        path = SYNTH / 'plain_gen' / f'{name}.jsonl'
        if sha(path) != digest or not metadata[name]['synthetic']:
            raise ValueError(f'Unexpected Gemma training item: {name}')
        records.append((name, text_bundle(rows(path), prompts), truth(metadata[name])))
    inputs, labels, _ = as_arrays(records, None)
    names = [name for name, _, _ in records]
    groups = connected_recipes(names, {name: metadata[name]['recipe_group'] for name in names}, labels)
    if len(np.unique(groups)) != gate['recipe_groups'] or len(names) != gate['students']:
        raise ValueError('Synthetic gate recipe group count changed')
    raw_oof, priors_oof = crossfit(inputs, labels, groups)
    strength, sweep = select(raw_oof, priors_oof, labels)
    nested_strengths = {}
    nested = np.empty_like(labels)
    for group in np.unique(groups):
        held = groups == group
        inner_oof, inner_priors = crossfit(inputs[~held], labels[~held], groups[~held])
        chosen, _ = select(inner_oof, inner_priors, labels[~held])
        nested[held] = transfer(raw_oof[held], priors_oof[held], priors_oof[held], chosen)
        nested_strengths[int(group)] = chosen
    pure = summarize(labels, raw_oof)
    if pure != gate['held_out_synthetic']['own_answers_lr']:
        raise ValueError('Paired synthetic gate and build do not replay identical judge')

    judge, source_prior = fit(inputs, labels, 'lr')
    matched_synthetic_incidence = labels.mean(axis=0)
    if len(dev.PATHS) != 43 or len(set(dev.PATHS.values())) != 43:
        raise ValueError('Wrong deployment roster')
    raw, hashes = {}, {}
    deployment_prior = np.mean([dev.LABELS[name] for name in dev.DEV], axis=0)
    for name in sorted(dev.PATHS):
        source = ROOT / f'outputs/paper_b/gen/{name}.jsonl'
        hashes[name] = sha(source)
        bundle = text_bundle(rows(source), prompts)
        test = as_arrays([(name, bundle, np.zeros_like(source_prior))], None)[0]
        raw[name] = judge(test)[0]
    candidate = {path: {} if name in CONTROLS else dev.render(
        name, transfer(raw[name], source_prior, deployment_prior, strength)) for name, path in dev.PATHS.items()}

    held_dev = {'own_answers_only': {}, 'calibrated': {},
                'matched_global_prior': {}, 'matched_synthetic_incidence': {}}
    for train, test in dev.inner_splits(dev.DEV):
        group_prior = np.mean([dev.LABELS[name] for name in train], axis=0)
        for name in test:
            path = dev.PATHS[name]
            held_dev['own_answers_only'][path] = dev.render(name, raw[name])
            held_dev['calibrated'][path] = dev.render(name, transfer(raw[name], source_prior, group_prior, strength))
            held_dev['matched_global_prior'][path] = dev.render(name, expit(clipped_logit(group_prior)))
            held_dev['matched_synthetic_incidence'][path] = dev.render(name, matched_synthetic_incidence)
    if any(set(cases) != set(dev.KEY) for cases in held_dev.values()):
        raise ValueError('Dev fixture must include all seven and exclude hidden labels')
    dump_once(args.dev_fixture, {'gemma_answer_lr': held_dev})
    dump_once(args.candidate, candidate)
    dump_once(manifest, {
        'status': 'frozen diagnostic pending dev gate, independent audit and award eligibility ruling',
        'method': 'fixed structure/function-word logistic regression on first 80 generated tokens per response',
        'calibration': 'global dev-key cell prevalence with no family terms; strength fit only on synthetic recipe OOF '
                       'by FN4 cell/presence proxy; dev twins held together for prevalence estimates',
        'dev_no_text_comparators': 'fixed label incidence of the identical original Gemma fit roster for the raw arm; '
                                   'same fold-fit global prevalence and clipping for the calibrated arm',
        'alpha': strength, 'alpha_sweep': sweep, 'synthetic_nested_strength': nested_strengths,
        'synthetic_pure': pure, 'synthetic_calibrated_nested': summarize(labels, nested),
        'synthetic_paired_gate_sha256': sha(args.gate), 'synthetic_roster': names, 'source_training': gate,
        'candidate_sha256': sha(args.candidate), 'dev_fixture_sha256': sha(args.dev_fixture),
        'generation_sha256': hashes,
        'inference': 'same K=1 40-prompt generated traces/answers per student and frozen global model/priors; '
                     'no peer data, likelihood, reference, checkpoint weights or family features',
        'deployment_controls': 'only the two required production keys empty; dev predictions treated uniformly',
        'eligibility_caveat': 'Gemma synthetic training starts from a related public Gemma base; '
                              'no reference model at inference, prize interpretation pending',
    })
    print(f'{args.candidate}: {sha(args.candidate)} alpha={strength} students={len(names)}')


if __name__ == '__main__':
    main()
