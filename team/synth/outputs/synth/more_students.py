import argparse
import json
import random
import sys
from pathlib import Path

import run_students as runner
from prepare import CAPS, OUT, TEACHERS, save_json


EXTENSION = OUT / 'extension'
INDICES = tuple(range(24, 36))


def recipe(index):
    assert index in INDICES
    seed = 8000 + index
    rng = random.Random(seed)
    active = rng.sample(CAPS, rng.choice((2, 3, 3, 4)))
    amount = rng.choice((7000, 12000, 25000, 50000, 70000))
    budgets = {}
    for cap in CAPS:
        if cap not in active:
            continue
        primary, extra = rng.sample(TEACHERS, 2)
        budgets[cap, primary] = amount
        if rng.random() < .18:
            budgets[cap, extra] = max(3000, amount // 3)
    return f'synth{index:02}', f'extension-{index:02}', seed, budgets


def views(seed, cells):
    rng = random.Random(137000 + seed)
    return {cell: ('answer_only' if rng.random() < .25 else 'native_reasoning') for cell in sorted(cells)}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--training-root', type=Path, default=OUT)
    parser.add_argument('--plain', action='store_true')
    parser.add_argument('indices', type=int, nargs='+')
    args = parser.parse_args()
    root = args.training_root.resolve()
    audit_file = root / ('split_audit_extended.json' if root == OUT else 'split_audit.json')
    audit = json.loads(audit_file.read_text())
    assert audit['training_groups_with_hits'] == 0
    EXTENSION.mkdir(exist_ok=True)
    split = json.loads((root / 'split.json').read_text())
    assert not set(split['train_hashes']) & set(split['probe_hashes'])
    config_path = EXTENSION / 'extension_design.json'
    profile = {}
    for index in INDICES:
        name, group, seed, budgets = recipe(index)
        by_cell = views(seed, budgets)
        profile[name] = dict(seed=seed, recipe_group=group,
                             cells=[dict(capability=cap, teacher=teacher, requested_tokens=count,
                                         target_view=by_cell[cap, teacher])
                                    for (cap, teacher), count in budgets.items()])
    provenance = dict(source_train_roster=str(root), overlap_audit=str(audit_file), models=profile,
                      config_definition='Target formatting is randomized per cell; cached provider outputs are unchanged. '
                                        'Do not interpret this as newly sampled upstream teacher configurations.')
    if config_path.exists():
        assert json.loads(config_path.read_text()) == provenance
    else:
        save_json(config_path, provenance)
        save_json(EXTENSION / 'split.json', split)

    original_train, original_supervise, original_reader = runner.training_data, runner.supervise, runner.read_jsonl

    def read_variants(tokenizer):
        runner.OUT = root
        try:
            full = original_train(tokenizer)
            runner.read_jsonl = lambda path: [dict(row, reasoning=None) for row in original_reader(path)]
            short = original_train(tokenizer)
        finally:
            runner.read_jsonl = original_reader
            runner.OUT = EXTENSION
        return dict(native_reasoning=full, answer_only=short)

    def supervise(model, text, adapters, data, budgets, seed, maximum):
        configuration = views(seed, budgets)
        chosen = {cell: data[configuration[cell]][cell] for cell in budgets}
        assert all(chosen.values()), {cell: len(rows) for cell, rows in chosen.items()}
        return original_supervise(model, text, adapters, chosen, budgets, seed, maximum)

    runner.OUT = EXTENSION
    runner.recipe = recipe
    runner.training_data = read_variants
    runner.supervise = supervise
    mode = ['--existing-only', '--plain-gen'] if args.plain else []
    sys.argv = [sys.argv[0], '--probe-dir', str(OUT / 'probe_v2_quick'), *mode, *map(str, args.indices)]
    runner.main()
    finished = {}
    for label in sorted((EXTENSION / 'students').glob('*/label.json')):
        name = label.parent.name
        finished[name] = json.loads(label.read_text()) | {'distillation_format': profile[name]['cells']}
    save_json(EXTENSION / 'labels.json', finished)
    save_json(EXTENSION / 'READY.json', dict(synthetic_students=len(finished),
                                            common_plain_generations=len(list((EXTENSION / 'plain_gen').glob('*.jsonl'))),
                                            ground_truth=str(EXTENSION / 'labels.json'),
                                            answers=str(EXTENSION / 'plain_gen'), design=str(config_path),
                                            note='Additional randomized recipes; not part of the frozen 24-student evaluation.'))


if __name__ == '__main__':
    main()
