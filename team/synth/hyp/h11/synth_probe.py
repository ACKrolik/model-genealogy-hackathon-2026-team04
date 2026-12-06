"""Use the original unprefilled probe set on an already loaded synthetic checkpoint."""

import json
import pathlib
import sys
from types import SimpleNamespace

ROOT = pathlib.Path.home() / 'model-genealogy/lineage'
OUT = ROOT / 'outputs/h11'
sys.path.insert(0, str(ROOT / 'paper_b'))
from gen import HfBackend
from pb_common import gen_prompt, load_teachers, select_probes, split_output

FAMILY = 'gemma4_unified_text'


def selected_probes():
    source = ROOT / 'outputs/paper_b/gen/1332faaf.jsonl'
    matched = {row['id'] for row in map(json.loads, source.open()) if row['cond'] == 'none' and row['s'] == 0}
    probes = select_probes(load_teachers(), 10)
    assert {row['id'] for row in probes} == matched and len(probes) == 40
    return [{key: row[key] for key in ('id', 'category', 'prompt')} for row in probes]


def generate(model, tokenizer, name, destination, batch=8):
    import torch

    assert name.startswith('synth') and str(name[5:]).isdigit()
    target = pathlib.Path(destination) / f'{name}.jsonl'
    if target.exists():
        return target
    probes = selected_probes()
    torch.manual_seed(5100)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id
    tokens = [tokenizer(gen_prompt(tokenizer, FAMILY, row['prompt']), add_special_tokens=False)['input_ids'] for row in probes]
    backend = SimpleNamespace(model=model.eval(), tok=tokenizer, batch=batch)
    samples = HfBackend.generate(backend, tokens, 1, 700)
    target.parent.mkdir(parents=True, exist_ok=True)
    staging = target.with_suffix('.tmp')
    with staging.open('w') as stream:
        for probe, sample in zip(probes, samples, strict=True):
            ids, raw = sample[0]
            reasoning, answer = split_output(FAMILY, raw)
            row = {'model': name, 'cond': 'none', 's': 0, 'id': probe['id'], 'category': probe['category'],
                   'ntok': len(ids), 'reasoning': reasoning, 'answer': answer or ''}
            stream.write(json.dumps(row, ensure_ascii=False) + '\n')
    staging.replace(target)
    return target


if __name__ == '__main__':
    probes = selected_probes()
    (OUT / 'synth_plain_probes.jsonl').write_text(''.join(json.dumps(row) + '\n' for row in probes))
    print('Saved', len(probes), 'shared unprefilled prompts')
