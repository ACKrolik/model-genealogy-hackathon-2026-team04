import argparse
import json
import math
import os

from genealogy import DistillationPrediction
from prepare import CAPS, OUT, ROOT, TEACHERS, save_json


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--tag', choices=['quick', 'v1'], default='v1')
    args = parser.parse_args()
    folder = OUT / ('tables' if args.tag == 'quick' else 'tables_v1') / 'real_dev'
    assert os.environ.get('REFEREE') != '1', 'Never use referee mode for synthetic transfer'
    dev = set(json.loads((ROOT / 'data/public_key_dev.json').read_text()))
    assert len(dev) == 7
    models = {}
    for name in ('prior', 'p_nested'):
        model = json.loads((folder / f'dev_loo_{name}.json').read_text())
        assert set(model) == dev
        for by_cap in model.values():
            assert set(by_cap) == set(CAPS)
            for by_teacher in by_cap.values():
                assert set(by_teacher) == set(TEACHERS)
                assert all(math.isfinite(value) and 0 <= value <= 1 for value in by_teacher.values())
        models[name] = model

    target = folder / 'transfer_dev_dry_scores.json'
    if target.exists():
        print(target.read_text())
        return
    result = {}
    for name, prediction in models.items():
        metric = DistillationPrediction(prediction).submit(dry_run=True)
        assert set(metric.public_student_scores) == dev and metric.private_score is None
        result[name] = dict(score=metric.public_score, public_dev_student_scores=metric.public_student_scores)
    record = dict(split='synthetic-trained, held-out real dev nested grouped LOO; twins together; all seven',
                  probe='v1, reference-matched flags' if args.tag == 'v1' else 'quick v2 matched-token panel; secondary check',
                  methods=result,
                  delta=result['p_nested']['score'] - result['prior']['score'],
                  note='Matched known-control family prior; unavailable feature rows fall back to prior. Not a submission.')
    save_json(target, record)
    print(json.dumps(record, indent=2))


if __name__ == '__main__':
    main()
