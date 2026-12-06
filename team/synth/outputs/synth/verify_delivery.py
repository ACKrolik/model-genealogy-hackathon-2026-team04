import argparse
import json
from collections import Counter

import numpy as np
import pandas as pd

from prepare import CAPS, OUT, ROOT, TEACHERS, digest, read_jsonl, save_json


def score_checks(tag, labels):
    files = sorted((OUT / 'students').glob(f'*/logprobs_{tag}.parquet'))
    columns = ['model', 'teacher', 'id', 'category', 'n_tok', 'mean_lp']
    raw = pd.concat([pd.read_parquet(file, columns=columns) for file in files], ignore_index=True)
    assert set(raw.model) <= set(labels) and not raw.duplicated(['model', 'teacher', 'id']).any()
    assert np.isfinite(raw.mean_lp).all() and (raw.n_tok > 0).all()
    sets = [set(zip(group.teacher, group.id, group.category, group.n_tok)) for _, group in raw.groupby('model')]
    assert all(set(k[0] for k in group) == set(TEACHERS) for group in sets)
    assert all(group == sets[0] for group in sets), f'{tag}: model-to-model probe token coverage mismatch'
    report = dict(tag=tag, complete=len(files) == len(labels), n_scored=len(files), rows_per_model=len(sets[0]))
    if tag == 'v1' and 'synth00' in set(raw.model):
        main = ROOT / 'outputs/logprobs_always_bytes/1332faaf.parquet'
        files = OUT / 'students/synth00/logprobs_v1.parquet', main
        hashes = ['teacher', 'id', 'category', 'n_tok', 'n_bytes', 'scored_text_sha256', 'mean_lp']
        actual, reference = [pd.read_parquet(file, columns=hashes).assign(id=lambda frame: frame.id.astype(str))
                             for file in files]
        paired = actual.merge(reference, on=['teacher', 'id', 'category'], suffixes=('_synth', '_existing'),
                              validate='one_to_one')
        for col in ('n_tok', 'n_bytes', 'scored_text_sha256'):
            report[f'matched_{col}'] = int((paired[f'{col}_synth'] == paired[f'{col}_existing']).sum())
        differences = (paired.mean_lp_synth - paired.mean_lp_existing).abs()
        report.update(base_join_rows=len(paired), existing_base_rows=len(reference),
                      median_abs_logprob_delta=float(differences.median()), max_abs_logprob_delta=float(differences.max()))
    return report


def generation_checks(labels):
    manifest = ROOT / 'outputs/h11/synth_plain_probes.jsonl'
    expected = {str(row['id']): row['category'] for row in read_jsonl(manifest)}
    assert len(expected) == 40 and Counter(expected.values()) == dict.fromkeys(CAPS, 10)
    split = json.loads((OUT / 'split.json').read_text())
    assert not set(split['train_hashes']) & {digest(row['prompt']) for row in read_jsonl(manifest)}
    output = OUT / 'plain_gen'
    by_model = {}
    for file in sorted(output.glob('*.jsonl')):
        result = list(read_jsonl(file))
        assert len(result) == len(expected) and {str(row['id']): row['category'] for row in result} == expected
        assert all(row['model'] == file.stem and row['cond'] == 'none' and row['s'] == 0 and row['ntok'] > 0 for row in result)
        by_model[file.stem] = dict(rows=len(result), reasoning=sum(bool(row['reasoning']) for row in result),
                                   answers=sum(bool(row['answer']) for row in result))
    assert set(by_model) <= set(labels)
    return dict(directory=str(output), probe_manifest=str(manifest), complete=set(by_model) == set(labels), models=by_model)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--tag', action='append', default=[])
    parser.add_argument('--plain', action='store_true')
    args = parser.parse_args()
    labels = json.loads((OUT / 'labels.json').read_text())
    assert len(labels) == 24
    report = {tag: score_checks(tag, labels) for tag in args.tag}
    if args.plain:
        report['plain_generations'] = generation_checks(labels)
    name = 'delivery_verification_' + '_'.join([*args.tag, *(['plain'] if args.plain else [])]) + '.json'
    save_json(OUT / name, report)
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
