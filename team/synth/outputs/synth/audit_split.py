import argparse
import glob
import json
from collections import Counter
from pathlib import Path

from common import read_jsonl
from prepare import OUT, ROOT, digest, save_json, source_key, word_shingles


def rows(paths):
    for file in sorted(paths):
        for row in read_jsonl(file):
            if row.get('prompt'):
                yield file, row


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, default=OUT / 'split_audit.json')
    parser.add_argument('--probe', action='append', default=[])
    parser.add_argument('--train-dir', type=Path, default=OUT / 'train')
    parser.add_argument('--probe-dir', type=Path, default=OUT / 'probe_big')
    args = parser.parse_args()
    data = ROOT / 'data'
    train = {}
    for _, row in rows(args.train_dir.glob('*.jsonl')):
        prompt_hash = digest(row['prompt'])
        assert prompt_hash == row['prompt_hash'], row['id']
        train[prompt_hash] = dict(row, shingles=word_shingles(row['prompt']))
    initial_probes = list(args.probe_dir.glob('*.jsonl')) + [
        file for file in data.glob('probes*.jsonl') if not file.stem.startswith('probes_big')
    ] + [
        file for directory in data.glob('teacher_outputs*')
        if directory.is_dir() and directory.name != 'teacher_outputs_big'
        for file in directory.rglob('*.jsonl')
    ]
    initial_probes += [Path(file) for pattern in args.probe for file in glob.glob(pattern)]
    reference = {}
    for file, row in rows(initial_probes):
        key = (digest(row['prompt']), source_key(row))
        reference.setdefault(key, (file, row))

    hits = []
    for (probe_hash, probe_source), (file, probe) in reference.items():
        probe_shingles = word_shingles(probe['prompt'])
        for train_hash, example in train.items():
            training_source = source_key(example)
            same_source = training_source is not None and training_source == probe_source
            common = len(example['shingles'] & probe_shingles)
            union = len(example['shingles']) + len(probe_shingles) - common
            shorter = min(len(example['shingles']), len(probe_shingles))
            jac = common / max(1, union)
            containment = common / max(1, shorter)
            if train_hash != probe_hash and not same_source and jac < .8 and not (containment >= .9 and common >= 20):
                continue
            hits.append(dict(train_hash=train_hash, train_id=example['id'], probe_id=probe['id'],
                             probe_file=str(file.relative_to(ROOT) if file.is_relative_to(ROOT) else file),
                             exact=train_hash == probe_hash, same_source=same_source,
                             jaccard=round(jac, 4), containment=round(containment, 4), common_shingles=common))
    hits.sort(key=lambda row: (not row['exact'], not row['same_source'], -row['jaccard'], -row['containment']))
    report = dict(status='review required' if hits else 'no matches under declared rules',
                  train_groups=len(train), train_capabilities=dict(Counter(row['category'] for row in train.values())),
                  reference_prompt_source_pairs=len(reference), probe_files=len(set(initial_probes)),
                  training_groups_with_hits=len({row['train_hash'] for row in hits}), hits=hits,
                  rules='Exact normalized SHA256, same benchmark and source group, word-6-shingle Jaccard >= .8, '
                        'or containment >= .9 with >= 20 common shingles; not an exhaustive semantic audit.')
    save_json(args.output, report)
    print(json.dumps({key: val for key, val in report.items() if key != 'hits'}, indent=2))
    print(json.dumps(hits[:16], indent=2))


if __name__ == '__main__':
    main()
