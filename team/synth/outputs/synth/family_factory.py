import argparse
import collections
import hashlib
import json
import random
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import torch
from safetensors.torch import load_file, save_file
from torch import nn
from torch.nn import functional as functional
from transformers import AutoModelForCausalLM, AutoTokenizer

import run_students as shared
import score_likelihood as scorer
from common import ROOT, read_jsonl
from more_students import recipe as initial_recipe, views
from prepare import CAPS, OUT, TEACHERS, digest, save_json

sys.path.insert(0, str(ROOT / 'paper_b'))
from gen import HfBackend
from pb_common import gen_prompt, split_output

FAMILIES = {
    'apertus': ('apertus1p5_text', 'swiss-ai/Apertus-v1.5-8B-base', 'hf-cache/apertus-base-text',
                'apertus', '<|inner_prefix|>', '<|assistant_end|>'),
    'gemma31': ('gemma4_text', 'henryac/f1321ca9de0140ae86ae18a27c821e39', 'pb-shadow/f1321ca9',
                'gemma4', '<|channel>thought\n', '<turn|>'),
}


def recipe(index):
    if index < 36:
        return initial_recipe(index)
    seed = 8000 + index
    rng = random.Random(seed)
    active = set(rng.sample(CAPS, rng.choice((2, 3, 3, 4))))
    amount = (7000, 12000, 25000, 50000)[(index - 36) % 4]
    budgets = {}
    for cap in CAPS:
        if cap not in active:
            continue
        first, second = rng.sample(TEACHERS, 2)
        budgets[cap, first] = amount
        if rng.random() < (.35 if cap == 'IF' else .12):
            budgets[cap, second] = max(3000, amount // 3)
    return f'synth{index:02}', f'extension-{index:02}', seed, budgets


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_inputs(pool, tokenizer, family):
    split = json.loads((pool / 'split.json').read_text())
    audit = json.loads((pool / 'split_audit.json').read_text())
    assert split['pool_version'].startswith('j1_hf_orglike-') and not audit['training_groups_with_hits']
    train, reserved = set(split['train_hashes']), set(split['probe_hashes'])
    assert not train & reserved
    probes = read_jsonl(OUT.parent / 'h11/synth_plain_probes.jsonl')
    assert len(probes) == len({row['id'] for row in probes}) == 40
    assert {digest(row['prompt']) for row in probes} <= reserved
    probe_files = sorted((OUT / 'probe_v2_quick').glob('*.jsonl'))
    assert {path.stem for path in probe_files} == set(TEACHERS)
    assert {digest(row['prompt']) for path in probe_files for row in read_jsonl(path)} <= reserved
    _, _, _, style, opening, ending = FAMILIES[family]
    assert scorer.thinking_style(tokenizer) == style
    end_ids = tokenizer(ending, add_special_tokens=False)['input_ids']
    assert len(end_ids) == 1 and end_ids[0] != tokenizer.unk_token_id
    variants = collections.defaultdict(list)
    for teacher in TEACHERS:
        path = pool / 'train' / f'{teacher}.jsonl'
        assert sha(path) == split['retained_sha256'][teacher]
        for row in read_jsonl(path):
            prompt_hash = digest(row['prompt'])
            assert prompt_hash == row['prompt_hash'] and prompt_hash in train
            for view in ('native_reasoning', 'answer_only'):
                open_trace = bool(row['open_reasoning_only'])
                if open_trace:
                    if view == 'answer_only':
                        continue
                    prefix = tokenizer(scorer._prefix(tokenizer, row['prompt'], True) + opening,
                                       add_special_tokens=False)['input_ids']
                    target = tokenizer(row['reasoning'], add_special_tokens=False)['input_ids'][:1400]
                else:
                    reason = row.get('reasoning') if view == 'native_reasoning' else None
                    prefix, target, _ = scorer.build(tokenizer, row['prompt'], reason, row['response'],
                                                     1400, 'always', style)
                    if len(target) < 1400:
                        target += end_ids
                sequence = (prefix + target)[-1792:]
                if 0 < len(target) < len(sequence):
                    variants[view, row['category'], teacher].append((sequence, len(target), prompt_hash))
    return split, probes, variants


def attach(model):
    text = getattr(model.model, 'language_model', model.model)
    adapters = {}
    for path, module in list(text.named_modules()):
        if isinstance(module, nn.Linear) and path.startswith('layers.'):
            parent, _, field = path.rpartition('.')
            replacement = shared.LoRA(module)
            setattr(text.get_submodule(parent), field, replacement)
            adapters[path] = replacement
    assert {path.split('.')[1] for path in adapters} == {str(index) for index in range(len(text.layers))}
    assert len(adapters) >= 5 * len(text.layers), len(adapters)
    return text, adapters


def train(model, text, adapters, data, budgets, seed, checkpointing):
    optimizer = torch.optim.AdamW(shared.tensor_state(adapters).values(), lr=shared.LR, fused=True)
    device = model.get_input_embeddings().weight.device
    head_device = model.lm_head.weight.device
    softcap = getattr(model.config.get_text_config(), 'final_logit_softcapping', None)
    if checkpointing:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
    model.train()
    actual, seen = collections.Counter(), collections.defaultdict(set)
    start = time.monotonic()
    for step, batch in enumerate(shared.batches(data, budgets, random.Random(seed), 1500), 1):
        longest = max(len(seq) for _, seq, _, _ in batch)
        tokens = torch.tensor([seq + [0] * (longest - len(seq)) for _, seq, _, _ in batch], device=device)
        optimizer.zero_grad(set_to_none=True)
        hidden = text(input_ids=tokens, use_cache=False).last_hidden_state
        vectors = torch.cat([hidden[row, len(seq) - count - 1:len(seq) - 1]
                             for row, (_, seq, count, _) in enumerate(batch)]).to(head_device)
        targets = torch.cat([tokens[row, len(seq) - count:len(seq)]
                             for row, (_, seq, count, _) in enumerate(batch)]).to(head_device)
        detached = vectors.detach().requires_grad_()
        loss_sum = torch.zeros((), device=head_device)
        for positions, labels in zip(detached.split(64), targets.split(64), strict=True):
            logits = model.lm_head(positions)
            if softcap:
                logits = softcap * torch.tanh(logits / softcap)
            loss = functional.cross_entropy(logits.float(), labels, reduction='sum') / len(targets)
            loss_sum += loss.detach()
            loss.backward()
        vectors.backward(detached.grad)
        if not torch.isfinite(loss_sum).item():
            raise RuntimeError('Nonfinite training loss')
        optimizer.step()
        for cell, _, count, prompt_hash in batch:
            actual[cell] += count
            seen[cell].add(prompt_hash)
        if step == 1 or step % 20 == 0:
            print(f'step={step} supervised={sum(actual.values())} elapsed={time.monotonic() - start:.1f}s '
                  f'loss={loss_sum.item():.4f}', flush=True)
    optimizer.zero_grad(set_to_none=True)
    if checkpointing:
        model.gradient_checkpointing_disable()
    return actual, seen, step


def generate(model, tokenizer, family, name, probes, target, batch, seed=5100):
    if target.exists():
        assert {(row['id'], row['category']) for row in read_jsonl(target)} == {
            (row['id'], row['category']) for row in probes}
        return
    torch.manual_seed(seed)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id
    backend = SimpleNamespace(model=model.eval(), tok=tokenizer, batch=batch)
    tokens = [tokenizer(gen_prompt(tokenizer, family, row['prompt']), add_special_tokens=False)['input_ids']
              for row in probes]
    samples = HfBackend.generate(backend, tokens, 1, 700)
    target.parent.mkdir(parents=True, exist_ok=True)
    stage = target.with_suffix('.tmp')
    with stage.open('w') as stream:
        for probe, sample in zip(probes, samples, strict=True):
            ids, raw = sample[0]
            reason, answer = split_output(family, raw)
            stream.write(json.dumps(dict(model=name, cond='none', s=0, id=probe['id'], category=probe['category'],
                                         ntok=len(ids), reasoning=reason, answer=answer or ''), ensure_ascii=False) + '\n')
    stage.replace(target)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('family', choices=FAMILIES)
    parser.add_argument('indices', type=int, nargs='+', choices=(0, *range(24, 34), *range(36, 60)))
    parser.add_argument('--pool', type=Path, default=OUT / 'hf_train_v1')
    parser.add_argument('--out', type=Path)
    parser.add_argument('--gen-batch', type=int, default=20)
    parser.add_argument('--score-batch', type=int, default=4)
    parser.add_argument('--sharded', action='store_true')
    parser.add_argument('--check-data', action='store_true')
    parser.add_argument('--deadline', type=int)
    parser.add_argument('--gpu-slot', type=int)
    parser.add_argument('--prefer-common200', action='store_true')
    args = parser.parse_args()
    torch.set_num_threads(4)
    family, base_id, relative, _, _, _ = FAMILIES[args.family]
    path = Path.home() / relative
    out = args.out or OUT / 'families' / args.family
    tokenizer = AutoTokenizer.from_pretrained(path, trust_remote_code=True, local_files_only=True)
    split, probes, data = load_inputs(args.pool, tokenizer, args.family)
    for index in args.indices:
        if index:
            _, _, seed, budgets = recipe(index)
            assert all(data[view, *cell] for cell, view in views(seed, budgets).items())
    print(f'{family} verified {split["pool_version"]}, {len(probes)} shared held-out prompts', flush=True)
    if args.check_data:
        return
    placement = dict(device_map='balanced', max_memory={0: '44GiB', 1: '44GiB'}) if args.sharded else {}
    model = AutoModelForCausalLM.from_pretrained(path, dtype=torch.bfloat16, trust_remote_code=True,
                                                local_files_only=True, **placement)
    if not args.sharded:
        model.to('cuda')
    model.requires_grad_(False)
    text, adapters = attach(model)
    expected = shared.tensor_state(adapters)
    print(f'{family} rank {shared.RANK} over {len(adapters)} projections; {model.get_input_embeddings().weight.device}',
          flush=True)
    for index in args.indices:
        if args.deadline and args.deadline - time.time() < 150:
            break
        if args.prefer_common200 and (OUT.parent / 'h11/common_probes_v2.jsonl').is_file():
            print('Common v2 file arrived; yielding at completed-student boundary', flush=True)
            break
        if args.gpu_slot is not None and (Path.home() / 'gpu_locks' / 'wanted' / f'gpu{args.gpu_slot}').exists():
            print(f'GPU {args.gpu_slot} requested; yielding at completed-student boundary', flush=True)
            break
        if index:
            _, group, seed, budgets = recipe(index)
        else:
            group, seed, budgets = 'untouched', 5100, {}
        group = f'{args.family}-{group}'
        name = f'synth{(100 if args.family == "apertus" else 200) + index}'
        print(f'START {name} {group} {budgets}', flush=True)
        student = out / 'students' / name
        student.mkdir(parents=True, exist_ok=True)
        label = student / 'label.json'
        checkpoint = student / 'adapter.safetensors'
        likelihood = student / 'logprobs_quick.parquet'
        answers = out / 'plain_gen' / f'{name}.jsonl'
        if label.exists() and answers.exists() and likelihood.exists():
            continue
        torch.manual_seed(seed)
        with torch.no_grad():
            for module in adapters.values():
                module.reset_adapter()
        actual, seen, steps = {}, {}, 0
        by_cell = views(seed, budgets)
        if index and not label.exists():
            chosen = {cell: data[view, *cell] for cell, view in by_cell.items()}
            actual, seen, steps = train(model, text, adapters, chosen, budgets, seed, args.family == 'gemma31')
            stage = checkpoint.with_suffix('.tmp')
            save_file(shared.tensor_state(adapters, cpu=True), stage)
            stage.replace(checkpoint)
        elif index:
            saved = load_file(checkpoint)
            assert saved.keys() == expected.keys()
            with torch.no_grad():
                for key, parameter in expected.items():
                    parameter.copy_(saved[key])
            del saved
        if not label.exists():
            def cells(value):
                return {cap: {teacher: value((cap, teacher)) for teacher in TEACHERS} for cap in CAPS}

            save_json(label, dict(model=name, family=family, base=base_id, synthetic=True, recipe_group=group,
                                  seed=seed, rank=shared.RANK if index else 0, dense_last_mlp=False,
                                  optimizer_steps=steps, pool_version=split['pool_version'],
                                  ground_truth=cells(lambda cell: int(cell in budgets)),
                                  target_tokens=cells(lambda cell: budgets.get(cell, 0)),
                                  actual_tokens=cells(lambda cell: actual.get(cell, 0)),
                                  unique_train_prompts=cells(lambda cell: len(seen.get(cell, ()))),
                                  distillation_format=cells(by_cell.get)))
        torch.cuda.empty_cache()
        generate(model, tokenizer, family, name, probes, answers, args.gen_batch)
        labels = {item.parent.name: json.loads(item.read_text()) for item in sorted((out / 'students').glob('*/label.json'))
                  if (out / 'plain_gen' / f'{item.parent.name}.jsonl').exists()}
        save_json(out / 'labels.json', labels)
        print(f'GEN READY {name} {answers}', flush=True)
        if not likelihood.exists():
            rows = shared.score(model, tokenizer, name, args.score_batch, OUT / 'probe_v2_quick', 1300, False)
            shared.atomic_parquet(rows, likelihood)
        print(f'DONE {name} likelihood={likelihood}', flush=True)


if __name__ == '__main__':
    main()
