import argparse
import hashlib
import json
import os
import time
from collections import Counter
from pathlib import Path

from prepare import CAPS, OUT, ROOT, digest, read_jsonl, save_json, source_key, word_shingles


OLD = ROOT / 'outputs/h11/synth_plain_probes.jsonl'
V2 = ROOT / 'outputs/h11/common_probes_v2.jsonl'
HF_POOL = ROOT / 'data/orglike/pool_prompts_hf_v2.jsonl'
DEST = OUT / 'plain_v2'
AUDIT = DEST / 'audit.json'


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def prompts():
    old = {str(row['id']): row for row in read_jsonl(OLD)}
    rows = list(read_jsonl(V2))
    all_ids = {str(row['id']): row for row in rows}
    assert len(old) == 40 and len(rows) == len(all_ids) == 200 and old.keys() <= all_ids.keys()
    assert Counter(row['category'] for row in rows) == dict.fromkeys(CAPS, 50)
    assert len({digest(row['prompt']) for row in rows}) == 200
    assert all((row['prompt'], row['category']) == (all_ids[key]['prompt'], all_ids[key]['category'])
               for key, row in old.items())
    return old, rows


def audit():
    old, rows = prompts()
    pool = list(read_jsonl(HF_POOL))
    reserved_hashes = {digest(row['prompt']) for row in rows}
    reserved_sources = {source_key(row) for row in rows} - {None}
    assert not {digest(row['prompt']) for row in pool} & reserved_hashes
    assert not ({source_key(row) for row in pool} - {None}) & reserved_sources
    actual = {}
    sources = [OUT / 'train', OUT / 'hf_train_v1/train']
    for folder in sources:
        for path in sorted(folder.glob('*.jsonl')):
            for row in read_jsonl(path):
                actual.setdefault((digest(row['prompt']), source_key(row)), row['prompt'])
    assert actual and not {key[0] for key in actual} & reserved_hashes
    assert not ({key[1] for key in actual} - {None}) & reserved_sources
    shingled = [word_shingles(text) for text in actual.values()]
    for row in rows:
        shingles = word_shingles(row['prompt'])
        for train in shingled:
            count = len(shingles & train)
            assert count < .8 * (len(shingles) + len(train) - count), row['id']
            assert count < 20 or count < .9 * min(len(shingles), len(train)), row['id']
    DEST.mkdir(exist_ok=True, parents=True)
    save_json(AUDIT, {'common_v2_sha256': sha(V2), 'old_sha256': sha(OLD), 'hf_pool_sha256': sha(HF_POOL),
                      'old_questions_reused': len(old), 'new_questions': len(rows) - len(old),
                      'full_hf_pool_rows_exact_and_source_checked': len(pool),
                      'actual_train_prompt_source_groups_also_shingle_checked': len(actual),
                      'status': 'zero observed overlap under declared checks; not exhaustive semantic proof'})
    print(AUDIT, flush=True)


def checkpoints(family):
    roots = [OUT, OUT / 'extension'] if family == 'gemma12' else sorted((OUT / 'families').glob(f'{family}*'))
    found = {}
    for root in roots:
        for path in sorted((root / 'plain_gen').glob('synth*.jsonl')):
            name = path.stem
            checkpoint = root / 'students' / name / 'adapter.safetensors'
            assert name not in found
            if checkpoint.is_file() or name in {'synth00', 'synth100', 'synth200'}:
                found[name] = path, checkpoint
    return found


def verify_generation(rows, expected, name):
    assert len(rows) == len(expected)
    assert {str(row['id']): row['category'] for row in rows} == expected
    assert all(row['model'] == name and row['cond'] == 'none' and row['s'] == 0 and row['ntok'] > 0 for row in rows)


def generate(args):
    import torch
    from safetensors.torch import load_file
    from transformers import AutoModelForCausalLM, AutoTokenizer

    import family_factory as native
    import run_students as gemma

    torch.set_num_threads(4)
    old, rows = prompts()
    audited = json.loads(AUDIT.read_text())
    assert sha(V2) == audited['common_v2_sha256'] and sha(OLD) == audited['old_sha256']
    destination = DEST / args.family
    destination.mkdir(exist_ok=True, parents=True)
    roster = checkpoints(args.family)
    names = args.students or list(roster)
    names = [name for name in names if not (destination / f'{name}.jsonl').exists()]
    if not names:
        return
    assert set(names) <= roster.keys(), set(names) - roster.keys()
    original_gemma = args.family == 'gemma12'
    if original_gemma:
        family = 'gemma4_unified_text'
        path = Path.home() / 'pb-shadow/1332faaf'
        tokenizer = gemma.hf_load(AutoTokenizer, gemma.BASE, None, trust_remote_code=True, local_files_only=True)
    else:
        family, _, relative, *_ = native.FAMILIES[args.family]
        path = Path.home() / relative
        tokenizer = AutoTokenizer.from_pretrained(path, trust_remote_code=True, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(path, dtype=torch.bfloat16, trust_remote_code=True,
                                                local_files_only=True).to('cuda')
    model.requires_grad_(False)
    _, adapters = gemma.attach(model, True) if original_gemma else native.attach(model)
    expected_parameters = gemma.tensor_state(adapters)
    next_rows = [row for row in rows if str(row['id']) not in old]
    all_cats = {str(row['id']): row['category'] for row in rows}
    old_cats = {key: row['category'] for key, row in old.items()}
    want = Path.home() / 'gpu_locks' / 'wanted' / f'gpu{args.gpu_slot}'
    batch_size = args.batch
    for name in names:
        if want.exists() or time.time() + 60 >= args.deadline:
            return
        old_path, saved_path = roster[name]
        old_answers = list(read_jsonl(old_path))
        verify_generation(old_answers, old_cats, name)
        output = destination / f'{name}.jsonl'
        parts = destination / 'partial' / name
        parts.mkdir(exist_ok=True, parents=True)
        manifest = {'student': name, 'common_v2_sha256': sha(V2), 'old_answer_sha256': sha(old_path),
                    'adapter_sha256': sha(saved_path) if saved_path.is_file() else None,
                    'decode': 'HF BF16; native unprefilled chat, 1 sample, T=1, top_p=.95, top_k=0, cap 700 tokens'}
        if (parts / 'input.json').exists():
            assert json.loads((parts / 'input.json').read_text()) == manifest
        else:
            save_json(parts / 'input.json', manifest)
        with torch.no_grad():
            for module in adapters.values():
                module.reset_adapter()
            if saved_path.is_file():
                weights = load_file(saved_path)
                assert weights.keys() == expected_parameters.keys()
                for key, parameter in expected_parameters.items():
                    parameter.copy_(weights[key])
                del weights
        torch.cuda.empty_cache()
        complete = old_answers.copy()
        for offset in range(0, len(next_rows), 20):
            if want.exists() or time.time() + 60 >= args.deadline:
                return
            batch_rows = next_rows[offset:offset + 20]
            part = parts / f'{offset:03}.jsonl'
            while True:
                try:
                    native.generate(model, tokenizer, family, name, batch_rows, part, batch_size, seed=5100 + offset)
                    break
                except torch.cuda.OutOfMemoryError:
                    if batch_size == 1:
                        raise
                torch.cuda.empty_cache()
                batch_size = max(1, batch_size // 2)
                print(f'{name}: retrying {offset} at batch size {batch_size} after GPU memory pressure', flush=True)
            fresh = list(read_jsonl(part))
            verify_generation(fresh, {str(row['id']): row['category'] for row in batch_rows}, name)
            complete.extend(fresh)
            print(f'{name}: {len(complete)}/200 verified answers', flush=True)
        verify_generation(complete, all_cats, name)
        by_id = {str(row['id']): row for row in complete}
        temp = output.with_suffix('.tmp')
        temp.write_text(''.join(json.dumps(by_id[str(row['id'])], ensure_ascii=False) + '\n' for row in rows))
        os.replace(temp, output)
        save_json(output.with_suffix('.manifest.json'), {**manifest, 'answer_sha256': sha(output), 'rows': 200})


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--audit', action='store_true')
    parser.add_argument('--family', choices=['gemma12', 'apertus', 'gemma31'])
    parser.add_argument('--students', nargs='+')
    parser.add_argument('--batch', type=int, default=20)
    parser.add_argument('--deadline', type=int)
    parser.add_argument('--gpu-slot', type=int)
    args = parser.parse_args()
    if args.audit:
        audit()
    else:
        assert args.family and args.deadline and args.gpu_slot is not None
        generate(args)


if __name__ == '__main__':
    main()
