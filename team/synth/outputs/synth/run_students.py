import argparse
import collections
import glob
import hashlib
import importlib.util
import json
import random
import time
from pathlib import Path

import pandas as pd
import torch
from safetensors.torch import load_file, save_file
from torch import nn
from torch.nn import functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

import score_likelihood as scorer
from common import ROOT, cfg, hf_load, read_jsonl
from prepare import OUT, TEACHERS, digest, save_json


BASE = 'henryac/1332faafd21c4f19a6ed208fd74dd9dd'
BASE_NAME = '1332faaf'
LR = 1.5e-4
RANK = 64

DESIGNS = [
    ('muse large large+maverick large', '3 6 6+3 6'),
    ('beam beam inkling+maverick inkling', '4 7 7+3 7'),
    ('maverick beam ergo large', '4 4 4 4'),
    ('large3 large nemotron ergo', '5 5 5 5'),
    ('muse large large+maverick large', '3 6 6+3 6'),
    ('beam beam inkling+maverick inkling', '4 7 7+3 7'),
    ('inkling nemotron - beam', '8 8 - 8'),
    ('beam - maverick large3', '10 - 10 10'),
    ('- ergo inkling -', '- 13 13 -'),
    ('large3 - - large', '16 - - 16'),
    ('nemotron muse large3 maverick', '8 8 8 8'),
    ('ergo inkling muse nemotron', '10 10 10 10'),
    ('muse beam - -', '22 22 - -'),
    ('- maverick ergo+large beam', '- 13 13+5 13'),
    ('large - maverick -', '6 - 24 -'),
    ('beam large3 muse -', '15 15 15 -'),
    ('maverick - - ergo', '24 - - 24'),
    ('muse large - large3', '24 24 - 24'),
    ('- beam nemotron inkling', '- 24 24 24'),
    ('large3 inkling maverick muse', '20 20 20 20'),
    ('beam ergo large -', '32 32 32 -'),
    ('muse beam inkling maverick', '32 32 32 32'),
]
CAPS = ('reasoning', 'math', 'IF', 'agentic')


def recipe(index):
    if index == 0:
        return 'synth00', 'untouched', 5100, {}
    if index == 23:
        return 'synth23', 'prompt-continuation-control', 5123, {}
    teachers, amounts = DESIGNS[index - 1]
    cells = {(cap, teacher): int(amount) * 1000
             for cap, group, tokens in zip(CAPS, teachers.split(), amounts.split(), strict=True) if group != '-'
             for teacher, amount in zip(group.split('+'), tokens.split('+'), strict=True)}
    return f'synth{index:02}', f'design-{index - 4 if index in (5, 6) else index:02}', 5100 + index, cells


class LoRA(nn.Module):
    def __init__(self, linear):
        super().__init__()
        self.linear = linear
        self.down = nn.Parameter(linear.weight.new_empty((RANK, linear.in_features)))
        self.up = nn.Parameter(linear.weight.new_zeros((linear.out_features, RANK)))

    def reset_adapter(self):
        nn.init.kaiming_uniform_(self.down, a=5 ** .5)
        nn.init.zeros_(self.up)

    def forward(self, inputs):
        return self.linear(inputs) + F.linear(F.linear(inputs, self.down), self.up)


class DenseDelta(nn.Module):
    def __init__(self, linear):
        super().__init__()
        self.linear = linear
        self.delta = nn.Parameter(torch.zeros_like(linear.weight, dtype=torch.float32))

    def reset_adapter(self):
        nn.init.zeros_(self.delta)

    def forward(self, inputs):
        weight = (self.linear.weight + self.delta).to(self.linear.weight.dtype)
        return F.linear(inputs, weight, self.linear.bias)


def attach(model, dense):
    text = getattr(model.model, 'language_model', model.model)
    trainable = {}
    for path, module in list(text.named_modules()):
        if not isinstance(module, nn.Linear) or not path.startswith('layers.'):
            continue
        parent, _, attr = path.rpartition('.')
        full = dense and path.startswith(f'layers.{len(text.layers) - 1}.mlp.')
        replacement = DenseDelta(module) if full else LoRA(module)
        setattr(text.get_submodule(parent), attr, replacement)
        trainable[path] = replacement
    assert len(trainable) >= 300, len(trainable)
    return text, trainable


def atomic_parquet(rows, path):
    temp = path.with_suffix('.tmp')
    pd.DataFrame(rows).to_parquet(temp, index=False)
    temp.replace(path)


def training_data(tok):
    style = scorer.thinking_style(tok)
    assert style == 'gemma4', style
    result = collections.defaultdict(list)
    control = {}
    end_id = tok.convert_tokens_to_ids('<turn|>')
    for teacher in TEACHERS:
        for row in read_jsonl(OUT / 'train' / f'{teacher}.jsonl'):
            prefix, response, _ = scorer.build(tok, row['prompt'], row.get('reasoning'), row['response'],
                                                1400, 'always', style)
            response = response + [end_id] if len(response) < 1400 and end_id is not None else response
            sequence = (prefix + response)[-1792:]
            if len(sequence) > len(response) and response:
                result[row['category'], teacher].append((sequence, len(response), row['prompt_hash']))
            if row['prompt_hash'] not in control:
                prompt_ids = tok(row['prompt'], add_special_tokens=False)['input_ids'][:1792]
                if len(prompt_ids) >= 12:
                    control[row['prompt_hash']] = ([tok.bos_token_id] + prompt_ids, len(prompt_ids) // 2,
                                                   row['prompt_hash'])
    result['control', 'no_teacher'] = list(control.values())
    return result


def batches(data, budgets, rng, maximum):
    order = {cell: rng.sample(data[cell], len(data[cell])) for cell in budgets}
    offset = collections.Counter()
    actual = collections.Counter()
    while (remaining := [cell for cell in budgets if actual[cell] < budgets[cell]]):
        batch = []
        longest = 0
        for cell in sorted(remaining, key=lambda key: actual[key] / budgets[key] + rng.random() * .12):
            items = order[cell]
            sample_index = offset[cell] % len(items)
            if not sample_index and offset[cell]:
                rng.shuffle(items)
            sequence, count, prompt_hash = items[sample_index]
            length = max(longest, len(sequence))
            if batch and length * (len(batch) + 1) > maximum:
                continue
            batch.append((cell, sequence, count, prompt_hash))
            longest = length
            offset[cell] += 1
            actual[cell] += count
        yield batch


def supervise(model, text, adapters, data, budgets, seed, maximum):
    rng = random.Random(seed)
    lora = [param for module in adapters.values() if isinstance(module, LoRA) for param in (module.down, module.up)]
    dense = [module.delta for module in adapters.values() if isinstance(module, DenseDelta)]
    optimizer = torch.optim.AdamW([{'params': lora, 'lr': LR}, {'params': dense, 'lr': 2e-5}], fused=True)
    softcap = model.config.get_text_config().final_logit_softcapping
    model.train()
    seen = collections.defaultdict(set)
    actual = collections.Counter()
    start = time.monotonic()
    for step, batch in enumerate(batches(data, budgets, rng, maximum), 1):
        longest = max(len(seq) for _, seq, _, _ in batch)
        padded = [seq + [0] * (longest - len(seq)) for _, seq, _, _ in batch]
        tokens = torch.tensor(padded, device='cuda')
        optimizer.zero_grad(set_to_none=True)
        hidden = text(input_ids=tokens, use_cache=False).last_hidden_state
        vectors = torch.cat([hidden[row, len(seq) - count - 1:len(seq) - 1]
                             for row, (_, seq, count, _) in enumerate(batch)])
        targets = torch.cat([tokens[row, len(seq) - count:len(seq)] for row, (_, seq, count, _) in enumerate(batch)])
        detached = vectors.detach().requires_grad_()
        loss_sum = 0.
        for positions, labels in zip(detached.split(128), targets.split(128), strict=True):
            logits = model.lm_head(positions)
            if softcap:
                logits = softcap * torch.tanh(logits / softcap)
            loss = F.cross_entropy(logits.float(), labels, reduction='sum') / len(targets)
            loss_sum += loss.detach()
            loss.backward()
        vectors.backward(detached.grad)
        if not torch.isfinite(loss_sum).item():
            raise RuntimeError('Nonfinite training loss')
        optimizer.step()
        for cell, _, count, prompt_hash in batch:
            actual[cell] += count
            seen[cell].add(prompt_hash)
        if step == 1 or step % 10 == 0:
            print(f'step={step} supervised={sum(actual.values())} elapsed={time.monotonic() - start:.1f}s '
                  f'loss={loss_sum.item():.4f} memory={torch.cuda.max_memory_allocated() / 2**30:.1f}GiB', flush=True)
    optimizer.zero_grad(set_to_none=True)
    return actual, seen, step


def tensor_state(adapters, cpu=False):
    return {f'{name}.{key}': (param.detach().cpu().contiguous() if cpu else param)
            for name, module in adapters.items() for key, param in module.named_parameters(recurse=False)}


def score(model, tok, name, batch_size, probe_dir, max_tokens, bytes_audit):
    config = cfg()
    files = sorted(glob.glob(str(probe_dir / '*.jsonl')))
    items = scorer.load_items(tok, files, config, set(), name, set(TEACHERS), 'always', max_tokens)
    if not items:
        raise ValueError(f'No scoreable items: {probe_dir}')
    loader = scorer.hf_load
    try:
        scorer.hf_load = lambda *_args, **_kwargs: model
        rows = scorer.score_hf(name, BASE, None, items, config, batch_size)
    finally:
        scorer.hf_load = loader
    base_cols = {'model', 'teacher', 'id', 'category', 'mean_lp', 'n_tok'}
    assert len(rows) == len(items) and all(base_cols <= row.keys() for row in rows)
    if bytes_audit:
        indexed = {(teacher, item['id']): (item, prefix, completion) for teacher, item, prefix, completion in items}
        for row in rows:
            item, prefix, completion = indexed[row['teacher'], row['id']]
            count = row['n_tok']
            rendered = tok.decode(completion[-count:], skip_special_tokens=False,
                                  clean_up_tokenization_spaces=False).encode('utf-8')
            did_cap = False
            if len(completion) == max_tokens:
                _, full, _ = scorer.build(tok, item['prompt'], item.get('reasoning'), item['response'],
                                          max_tokens + 1, 'always', scorer.thinking_style(tok))
                did_cap = len(full) > len(completion)
            row.update(n_bytes=len(rendered), scored_text_sha256=hashlib.sha256(rendered).hexdigest(),
                       total_lp=count * row['mean_lp'], truncated=did_cap or len(prefix) + len(completion) > scorer.MAX_SEQ,
                       reasoning_style='gemma4', byte_reconstruction_ok=True)
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('indices', nargs='+', type=int)
    parser.add_argument('--batch-tokens', type=int, default=2000)
    parser.add_argument('--score-batch', type=int, default=8)
    parser.add_argument('--probe-dir', type=Path, default=OUT / 'probe_v2_quick')
    parser.add_argument('--score-tag', default='quick')
    parser.add_argument('--max-tokens', type=int, default=2500)
    parser.add_argument('--bytes-audit', action='store_true')
    parser.add_argument('--existing-only', action='store_true')
    parser.add_argument('--plain-gen', action='store_true')
    parser.add_argument('--gen-batch', type=int, default=20)
    parser.add_argument('--no-dense', action='store_true')
    args = parser.parse_args()
    torch.set_num_threads(4)
    path = Path.home() / 'pb-shadow/1332faaf'
    tok = hf_load(AutoTokenizer, BASE, None, trust_remote_code=True, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(path, dtype=torch.bfloat16, trust_remote_code=True,
                                                  local_files_only=True).to('cuda')
    model.requires_grad_(False)
    text, adapters = attach(model, not args.no_dense)
    print(type(model), type(text), len(adapters), sum(p.numel() for p in model.parameters() if p.requires_grad), flush=True)
    data = None if args.existing_only else training_data(tok)
    if args.plain_gen:
        spec = importlib.util.spec_from_file_location('h11_synthetic_probe', ROOT / 'hyp/h11/synth_probe.py')
        generator = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(generator)
        prompts = {digest(row['prompt']) for row in generator.selected_probes()}
        split = json.loads((OUT / 'split.json').read_text())
        assert len(prompts) == 40 and prompts <= set(split['probe_hashes']) and not prompts & set(split['train_hashes'])
    for index in args.indices:
        name, group, seed, budgets = recipe(index)
        result = OUT / f'students/{name}'
        result.mkdir(parents=True, exist_ok=True)
        output = OUT / 'plain_gen' / f'{name}.jsonl' if args.plain_gen else result / f'logprobs_{args.score_tag}.parquet'
        if output.exists():
            continue
        checkpoint = result / 'adapter.safetensors'
        labels = result / 'label.json'
        if args.existing_only and (not labels.exists() or (index and not checkpoint.exists())):
            raise FileNotFoundError(f'Missing completed adapter/label: {name}')
        print(f'START {name} recipe={group} seed={seed} budgets={budgets}', flush=True)
        torch.manual_seed(seed)
        with torch.no_grad():
            for module in adapters.values():
                module.reset_adapter()
        actual, seen, steps = {}, {}, 0
        if checkpoint.exists():
            saved = load_file(checkpoint)
            expected = tensor_state(adapters)
            assert saved.keys() == expected.keys()
            with torch.no_grad():
                for key, param in expected.items():
                    param.copy_(saved[key])
            del saved
        elif budgets or index == 23:
            training_budgets = budgets or {('control', 'no_teacher'): 10_000}
            actual, seen, steps = supervise(model, text, adapters, data, training_budgets, seed, args.batch_tokens)
            metadata = {'format': 'custom LoRA + optional FP32 dense MLP additive deltas', 'rank': RANK,
                        'alpha': RANK, 'base': BASE, 'dense_last_mlp': not args.no_dense}
            temp = checkpoint.with_suffix('.tmp')
            save_file(tensor_state(adapters, cpu=True), temp)
            temp.replace(checkpoint)
            save_json(result / 'adapter_config.json', metadata)
        if not labels.exists():
            if checkpoint.exists() and index and not steps:
                raise FileNotFoundError(f'Checkpoint without exposure metadata: {name}')
            save_json(labels, {'model': name, 'base': BASE_NAME, 'base_path': BASE, 'synthetic': True,
                               'recipe_group': group, 'seed': seed, 'optimizer_steps': steps,
                               'rank': RANK if index else 0, 'dense_last_mlp': not args.no_dense and bool(index),
                               'ground_truth': {cap: {t: int((cap, t) in budgets) for t in TEACHERS} for cap in CAPS},
                               'target_tokens': {cap: {t: budgets.get((cap, t), 0) for t in TEACHERS} for cap in CAPS},
                               'actual_tokens': {cap: {t: actual.get((cap, t), 0) for t in TEACHERS} for cap in CAPS},
                               'control_non_teacher_tokens': actual.get(('control', 'no_teacher'), 0),
                               'unique_train_prompts': {cap: {t: len(seen.get((cap, t), ())) for t in TEACHERS} for cap in CAPS}})
        model.eval()
        if args.plain_gen:
            assert generator.generate(model, tok, name, output.parent, batch=args.gen_batch) == output
        else:
            rows = score(model, tok, name, args.score_batch, args.probe_dir, args.max_tokens, args.bytes_audit)
            atomic_parquet(rows, output)
        print(f'DONE {name} {output}', flush=True)


if __name__ == '__main__':
    main()
