import argparse
import hashlib
import json
import sys
from pathlib import Path


EXPECTED = '23cd35c301ab0bd1994112cb2c0f5d8547cc8a884421e06f40bc26fb069ac34c'
PROTOCOL = '6d541c34aaecd8f4fabb3a11238e3071ab1a3bcfd728d879b98ff2a3383deebb'
CODE = {
    'outputs/j2/freeze_gemma_judge.py': '8970414d05ebee0e18f276c6432a69e9b4c80d5970cc982003ae2906e2b10d6e',
    'outputs/j2/freeze_best_judge.py': '98b77b2975a50143f59b84afe00871fc2af802484146279526b183599f462a15',
    'outputs/j2/gemma_gate.py': 'b4c92e5c33d21b3bf185071574c178872d48a47666ad183bca008db1a097cf21',
    'outputs/j2/tiny_judge.py': '7c1f74ebbd77afa98f910b60112a22ccdfa1b5fafbae2e8d14fa441e7744a667',
    'outputs/j2/transfer.py': 'ef15d7983f8ffdfc91d9755e90644262e511ef2cc4a28a74c79d26e5c3c89a72',
    'hyp/h11/o4.py': '952f1227fe79ee3f8d0fb6b8954d9aaba86bf75851f206022bf8dada007b209b',
}


def verified(path, expected):
    payload = path.read_bytes()
    if hashlib.sha256(payload).hexdigest() != expected:
        raise ValueError(f'SHA-256 mismatch: {path}')
    return payload


def main():
    parser = argparse.ArgumentParser(description='Reproduce the official #8 JSON offline')
    parser.add_argument('destination', type=Path)
    args = parser.parse_args()
    root = Path.home() / 'model-genealogy/lineage'
    for relative, digest in CODE.items():
        verified(root / relative, digest)
    sys.path.insert(0, str(root / 'outputs/j2'))
    from freeze_best_judge import CONTROLS
    from tiny_judge import as_arrays, dev, fit, rows, text_bundle
    from transfer import truth
    import numpy as np

    derived = root / 'outputs/j2/tiny'
    protocol = json.loads(verified(derived / 'gemma_raw_trace.protocol.json', PROTOCOL))
    gate = json.loads(verified(derived / 'gemma_final_n24.json', protocol['frozen_gate_sha256']))
    if protocol['raw_projection_sha256'] != EXPECTED:
        raise ValueError('Incorrect archived raw projection')
    probe_path = root / 'outputs/h11/synth_plain_probes.jsonl'
    verified(probe_path, gate['probes_sha256'])
    prompts = {row['id']: row['category'] for row in rows(probe_path)}
    synthetic = root / 'outputs/synth'
    metadata = json.loads(verified(synthetic / 'labels.json', gate['labels_sha256']))
    if len(prompts) != 40 or len(protocol['train_names']) != 24:
        raise ValueError('Incorrect panel or training cohort size')
    if sorted(gate['text_hashes']) != protocol['train_names']:
        raise ValueError('Training roster differs from the archived raw projection')
    records = []
    for name, digest in sorted(gate['text_hashes'].items()):
        path = synthetic / 'plain_gen' / f'{name}.jsonl'
        verified(path, digest)
        if metadata[name]['synthetic'] is not True:
            raise ValueError(f'Non-synthetic training example: {name}')
        records.append((name, text_bundle(rows(path), prompts), truth(metadata[name])))

    train, labels, _ = as_arrays(records, None)
    judge, prior = fit(train, labels, 'lr')
    prediction = {}
    if len(dev.PATHS) != 43 or set(dev.PATHS) != set(protocol['generation_sha256']):
        raise ValueError('Incorrect 43-student inference roster')
    for name, key in sorted(dev.PATHS.items()):
        path = root / 'outputs/paper_b/gen' / f'{name}.jsonl'
        verified(path, protocol['generation_sha256'][name])
        bundle = text_bundle(rows(path), prompts)
        features, _, _ = as_arrays([(name, bundle, np.zeros_like(prior))], None)
        prediction[key] = {} if name in CONTROLS else dev.render(name, judge(features)[0])
    payload = (json.dumps(prediction, sort_keys=True, indent=1) + '\n').encode()
    if hashlib.sha256(payload).hexdigest() != EXPECTED:
        raise ValueError('Reconstruction did not reach the official SHA-256')
    with args.destination.open('xb') as handle:
        handle.write(payload)
    print(EXPECTED, args.destination)


if __name__ == '__main__':
    main()
