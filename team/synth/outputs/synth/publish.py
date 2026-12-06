import json
from pathlib import Path

import pandas as pd

from common import ROOT
from prepare import OUT, save_json


def main():
    labels = json.loads((OUT / 'labels.json').read_text())
    split = json.loads((OUT / 'split.json').read_text())
    assert len(labels) == 24
    assert not set(split['train_hashes']) & set(split['probe_hashes'])
    scores = pd.read_parquet(OUT / 'tables/logprobs.parquet', columns=['model', 'teacher', 'id'])
    assert set(scores.model) == set(labels) | {'1332faaf'}
    assert not scores.duplicated().any() and (scores.groupby('model').size() == 256).all()
    assert sum(any(sum(cell.values()) for cell in row['ground_truth'].values()) for row in labels.values()) == 22
    paths = {
        'logprobs': OUT / 'tables/logprobs.parquet',
        'labels': OUT / 'labels.json',
        'split': OUT / 'split.json',
        'features': OUT / 'tables/features.csv',
        'lift': OUT / 'tables/lift.csv',
        'lift_features': OUT / 'tables/lift_features.csv',
        'tstat_iso': OUT / 'tables/tstat_iso.csv',
        'isolation_features': OUT / 'tables/isolation_features.csv',
        'calibration': OUT / 'tables/calibration_curve.csv',
        'amount_metrics': OUT / 'tables/amount_metrics.csv',
        'plain_generation_directory': OUT / 'plain_gen',
    }
    for key, file in paths.items():
        if key != 'plain_generation_directory':
            assert file.is_file(), file
    manifest = {
        'status': 'clean synthetic replacement', 'models': len(labels), 'synthetic': True,
        'train_prompt_groups': len(split['train_hashes']), 'probe_prompt_groups': len(split['probe_hashes']),
        'near_duplicate_groups_excluded': len(split['quarantined_near_duplicates']),
        'description': 'Small-amount rank-64 LoRA plus dense final MLP on the untouched Gemma-4-12B control. '
                       'Synthetic data do not establish real-data performance. Do not use any quarantined artifacts.',
        'paths': {key: str(file) for key, file in paths.items()},
    }
    save_json(OUT / 'READY.json', manifest)
    save_json(ROOT / 'outputs/h9_synth_ready.json', manifest)
    print('Published clean ready manifest:', OUT / 'READY.json', flush=True)


if __name__ == '__main__':
    main()
