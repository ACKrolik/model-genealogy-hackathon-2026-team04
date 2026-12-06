import argparse
import json
import os
import sys
from pathlib import Path

import run_students as runner
from prepare import CAPS, OUT, TEACHERS, save_json


AMOUNTS = (30_000, 100_000, 300_000)
RECIPES = ({('reasoning', 'muse'), ('math', 'large')},
           {('reasoning', 'beam'), ('math', 'large3')})


def recipe(index):
    group, level = divmod(index - 30, len(AMOUNTS))
    assert 0 <= group < len(RECIPES)
    return f'synth{index:02}', f'dose-recipe-{group}', 7820 + group, {
        cell: AMOUNTS[level] for cell in sorted(RECIPES[group])
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--experiment', required=True, choices=['repeat_dose', 'fresh_dose'])
    parser.add_argument('--training-root', type=Path, default=OUT)
    parser.add_argument('indices', type=int, nargs='+')
    args = parser.parse_args()
    train_root = args.training_root.resolve()
    assert train_root == OUT or args.experiment == 'fresh_dose'
    assert (args.experiment == 'repeat_dose') == (train_root == OUT)
    audit = train_root / ('split_audit_extended.json' if train_root == OUT else 'split_audit.json')
    manifest = json.loads(audit.read_text())
    assert manifest['training_groups_with_hits'] == 0
    dest = OUT / args.experiment
    dest.mkdir(exist_ok=True)
    for teacher in TEACHERS:
        assert (train_root / 'train' / f'{teacher}.jsonl').is_file()
    provenance = dest / 'design.json'
    design = dict(experiment=args.experiment, train_root=str(train_root), audit=str(audit), steps='different token budgets; '
                  'same seed within recipe, fresh optimizer per student', individual_exposures=AMOUNTS,
                  recipe=[dict.fromkeys(CAPS, []) | {cap: [teacher] for cap, teacher in cells} for cells in RECIPES],
                  note='Synthetic LoRA + dense final MLP. Budgets count repetitions. Never combine with the main cohort silently.')
    if provenance.exists():
        assert json.loads(provenance.read_text()) == json.loads(json.dumps(design))
    else:
        staging = dest / f'design-{os.getpid()}.json'
        save_json(staging, design)
        staging.replace(provenance)
    original_train = runner.training_data

    def supervised_rows(tokenizer):
        runner.OUT = train_root
        try:
            data = original_train(tokenizer)
        finally:
            runner.OUT = dest
        assert all(len(data[cap, teacher]) > 0 for cells in RECIPES for cap, teacher in cells)
        return data

    runner.OUT = dest
    runner.recipe = recipe
    runner.training_data = supervised_rows
    sys.argv = [sys.argv[0], '--probe-dir', str(OUT / 'probe_v2_quick'), *map(str, args.indices)]
    runner.main()


if __name__ == '__main__':
    main()
