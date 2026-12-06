import json
from functools import cache

import numpy as np
import pandas as pd

from evaluate import all_students, atomic_frame, dev_rows, feature_pack, fit_predict, fold_contrast, labels_long, with_pooled
from evaluate_transfer_clean import OUT, ROOT, TRANSFER, TWINS, WEIGHTS, blend, loss, o4_module, read_synthetic
from prepare import CAPS, TEACHERS, cfg, save_json


def main():
    dest = ROOT / 'outputs/ensemble/synth7_inner'
    dest.mkdir(exist_ok=False, parents=True)
    probes = OUT / 'probe_v2_quick'
    key = json.loads((ROOT / 'data/public_key_dev.json').read_text())
    assert len(key) == 7
    config = cfg()
    roster = [{name: value for name, value in entry.items() if name != 'base'}
              for entry in all_students(config) if entry['path'] in key]
    paths = {entry['name']: entry['path'] for entry in roster}
    controls = {name for name, path in paths.items() if path in config['bases'].values()}
    families = {entry['name']: entry['family'] for entry in roster}
    assert len(controls) == 2 and TWINS <= paths.keys()
    labels = labels_long({name: key[path] for name, path in paths.items()})
    raw = dev_rows('quick', paths, {}, probes)
    features = with_pooled(feature_pack(raw, roster, {}, probes, dest / 'features'))
    real = labels.merge(features, on=['student', 'category', 'teacher'], how='left', validate='one_to_one')
    synth = read_synthetic('quick', probes, dest / 'synthetic')
    refit = o4_module()
    groups = sorted(real.recipe_group.unique())
    assert len(groups) == 6 and set(refit.DEV) == set(paths)

    @cache
    def one(excluded, held_out):
        assert held_out not in excluded
        scope = real[~real.recipe_group.isin(excluded)]
        train = scope[scope.recipe_group != held_out]
        train_ids = tuple(sorted(train.student.unique()))
        folded = fold_contrast(scope, set(train_ids), families)
        test = folded[folded.recipe_group == held_out].copy()
        ids = tuple(sorted(test.student.unique()))
        assert not set(ids) & set(train_ids)
        assert not TWINS.intersection(ids) or TWINS <= set(ids)
        anchor = refit.baseline(train_ids, ids, 'o4_refit')
        test['o4_refit'] = [float(anchor[ids.index(name), refit.CAPS.index(cap), refit.TEACHERS.index(teacher)])
                            for name, cap, teacher in zip(test.student, test.category, test.teacher)]
        test['p_synth'] = fit_predict(synth, test, TRANSFER)
        known = test.student.isin(controls)
        test.loc[known, 'o4_refit'] = 0.
        test.loc[known, 'p_synth'] = np.nan
        return test

    @cache
    def nested(excluded, held_out):
        subordinate = tuple(sorted((*excluded, held_out)))
        oof = pd.concat([one(subordinate, inner) for inner in groups if inner not in subordinate], ignore_index=True)
        assert not set(oof.recipe_group) & set(subordinate)
        weight = min(WEIGHTS, key=lambda val: loss(oof.assign(candidate=blend(oof, 'o4_refit', val)), 'candidate'))
        result = one(excluded, held_out).copy()
        result['p'] = [round(float(val), 6) for val in blend(result, 'o4_refit', weight)]
        return result, weight

    archive = json.loads((OUT / 'real_transfer_clean/quick/dev_loo_o4_synth.json').read_text())
    for group in groups:
        check, _ = nested((), group)
        assert all(prob == archive[paths[name]][cap][teacher] for name, cap, teacher, prob in zip(
                   check.student, check.category, check.teacher, check.p)), group
    parts, weights = [], {}
    for group in groups:
        weights[group] = {}
        for inner in groups:
            if inner == group:
                continue
            result, weight = nested((group,), inner)
            output = result[['student', 'category', 'teacher', 'p']].rename(columns={'category': 'capability'})
            output = output.assign(student=output.student.map(paths), outer_group=group, inner_group=inner)
            parts.append(output[['outer_group', 'student', 'capability', 'teacher', 'p', 'inner_group']])
            weights[group][inner] = weight
    table = pd.concat(parts, ignore_index=True)
    assert len(table) == (len(groups) - 1) * len(key) * len(CAPS) * len(TEACHERS)
    assert set(table.student) == set(key) and not table.duplicated(['outer_group', 'student', 'capability', 'teacher']).any()
    atomic_frame(table, dest / 'a_inner_oof.csv')
    save_json(dest / 'metadata.json', {'validation': 'all 224 single-outer #7 probabilities equal archived reference',
                                      'scope': 'all seven real dev, both twins grouped; no lockbox or metric calls',
                                      'rows': len(table), 'weights': weights})
    print(f'Wrote {len(table)} strictly nested real-dev #7 inner probabilities to {dest}', flush=True)


if __name__ == '__main__':
    main()
