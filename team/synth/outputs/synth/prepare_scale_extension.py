import argparse
import hashlib
import json
import subprocess
import sys
import tempfile
from collections import Counter, defaultdict
from pathlib import Path

from prepare import CAPS, OUT, ROOT, TEACHERS, digest, read_jsonl, save_json, valid, write_jsonl


DATA = ROOT / 'data'
TRANCHE = DATA / 'scale/teacher_outputs_tranche1'
AUDITED = ROOT / 'outputs/j2/tiny/s3_audited_v1.jsonl'
TARGET = OUT / 'scale_train_v1'
PROBES = ('outputs/h11/synth_plain_probes.jsonl', 'data/fresh/prompts*.jsonl',
          'data/fresh/nonmember.jsonl', 'data/teacher_config_search/probes.jsonl',
          'data/teacher_config_search/*/*.jsonl', 'outputs/synth/cfg_*/*.jsonl')


def audit(base, path):
    command = [sys.executable, str(OUT / 'audit_split.py'), '--train-dir', str(base / 'train'),
               '--output', str(path)]
    for pattern in PROBES:
        command.extend(('--probe', str(ROOT / pattern)))
    check = subprocess.run(command, check=True, stdout=subprocess.PIPE, text=True)
    print(check.stdout, flush=True)
    return json.loads(path.read_text())


def index_probes():
    paths = {path for pattern in PROBES for path in ROOT.glob(pattern)}
    paths.update((OUT / 'probe_big').glob('*.jsonl'))
    paths.update(path for path in DATA.glob('probes*.jsonl') if not path.stem.startswith('probes_big'))
    paths.update(path for folder in DATA.glob('teacher_outputs*') if folder.name != 'teacher_outputs_big'
                 for path in folder.rglob('*.jsonl'))
    hashes, ids = set(), set()
    for path in sorted(paths):
        for row in read_jsonl(path):
            if isinstance(row.get('prompt'), str):
                hashes.add(digest(row['prompt']))
                ids.update(str(row[field]) for field in ('id', 'prompt_id', 'source_id') if row.get(field) is not None)
    return hashes, ids


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--teacher-dir', type=Path, default=TRANCHE)
    parser.add_argument('--out', type=Path, default=TARGET)
    parser.add_argument('--strict-prompt-roster', type=Path)
    parser.add_argument('--retain-open-reasoning', action='store_true')
    parser.add_argument('--hf-only', action='store_true')
    args = parser.parse_args()
    target = args.out.resolve()
    assert target.parent == OUT and target.name.startswith('hf_train_' if args.hf_only else 'scale_train_')
    assert not args.hf_only or args.strict_prompt_roster
    if target.exists():
        print((target / 'split.json').read_text())
        return
    split = json.loads((OUT / 'split.json').read_text())
    prior_audit = json.loads((OUT / 'split_audit_extended.json').read_text())
    assert prior_audit['training_groups_with_hits'] == 0
    probe_hashes, probe_ids = index_probes()
    probe_hashes.update(split['probe_hashes'])
    if args.strict_prompt_roster:
        authority = args.strict_prompt_roster
        authority_sha = hashlib.sha256(authority.read_bytes()).hexdigest()
        strict = {str(row['id']): row for row in read_jsonl(authority)
                  if not args.hf_only or all(row.get(field) is not None
                                             for field in ('source_dataset', 'source_split', 'source_id'))}
        independently_audited = None
        assert strict and len({digest(row['prompt']) for row in strict.values()}) == len(strict)
    else:
        authority = AUDITED
        authority_sha = hashlib.sha256(authority.read_bytes()).hexdigest()
        strict = None
        independently_audited = {(row['teacher'], digest(row['prompt']), row['config']) for row in read_jsonl(authority)}
    pool = 'j1_hf_orglike' if args.hf_only else 'scale'
    extra = {}
    for teacher in TEACHERS:
        grouped = {}
        for row in read_jsonl(args.teacher_dir / f'{teacher}.jsonl'):
            hashed = digest(row['prompt'])
            source = strict.get(str(row['id'])) if strict is not None else None
            open_trace = (args.retain_open_reasoning and row.get('finish_reason') == 'length'
                          and (args.hf_only or row.get('truncated') is True)
                          and not (row.get('response') or '').strip()
                          and bool((row.get('reasoning') or '').strip()))
            if not (valid(row) or open_trace) or row.get('error') or row.get('finish_reason') == 'error':
                continue
            if not args.hf_only and not row.get('request_parameters'):
                continue
            if strict is not None and (source is None or row['prompt'] != source['prompt']):
                continue
            if independently_audited is not None and (teacher, hashed, f"s3_{row['config']}") not in independently_audited:
                continue
            if hashed in probe_hashes or probe_ids.intersection(map(str, row.get('seed_ids') or ())):
                continue
            assert hashed not in grouped, (teacher, hashed)
            if args.hf_only:
                assert row['category'] == source['category']
                row = row | {field: value for field, value in source.items() if field.startswith('source_')}
            grouped[hashed] = dict(row, prompt_hash=hashed, pool=pool, open_reasoning_only=open_trace,
                                   truncated=(row.get('truncated') is True or row.get('finish_reason') == 'length'))
        extra[teacher] = grouped
    common = set.intersection(*(set(rows) for rows in extra.values()))
    assert common and (args.hf_only or not common & set(split['train_hashes']))
    assert all(len({(teacher_rows[key]['id'], teacher_rows[key]['category']) for teacher_rows in extra.values()}) == 1
               for key in common)
    roster = {teacher: ([] if args.hf_only else
                        [dict(row, pool='original_synth69') for row in read_jsonl(OUT / 'train' / f'{teacher}.jsonl')])
                       + [extra[teacher][key] for key in sorted(common)] for teacher in TEACHERS}
    assert hashlib.sha256(authority.read_bytes()).hexdigest() == authority_sha
    with tempfile.TemporaryDirectory(dir=OUT, prefix='.scale_audit_') as temporary:
        work = Path(temporary)

        def materialize(excluded):
            for teacher in TEACHERS:
                path = work / 'train' / f'{teacher}.jsonl'
                write_jsonl(path, [row for row in roster[teacher] if row['prompt_hash'] not in excluded])

        materialize(set())
        first = audit(work, work / 'pre_filter_audit.json')
        excluded = {hit['train_hash'] for hit in first['hits']}
        materialize(excluded)
        final = audit(work, work / 'split_audit.json')
        assert final['training_groups_with_hits'] == 0
        roles, config_counts, open_traces = defaultdict(set), defaultdict(Counter), defaultdict(Counter)
        for teacher in TEACHERS:
            for row in read_jsonl(work / 'train' / f'{teacher}.jsonl'):
                roles[row['pool']].add(row['prompt_hash'])
                config_counts[teacher][f"{row['category']}/{row.get('config') or 'original_cached'}"] += 1
                if row.get('open_reasoning_only'):
                    open_traces[teacher][row['category']] += 1
        hashes = set.union(*roles.values())
        assert not hashes & probe_hashes and len(hashes) == final['train_groups']
        assert len(roles[pool]) >= 80 and set(final['train_capabilities']) == set(CAPS)
        source_policy = ('HF-documented j1 orglike prompts only, matched against all eight teacher files, '
                         'blank final targets kept only when they contain length-truncated native reasoning.'
                         if args.hf_only else 's3 tranche explicitly training-only.')
        summary = dict(train_hashes=sorted(hashes), probe_hashes=sorted(probe_hashes),
                       pool_version=f'{pool}-{authority_sha[:12]}',
                       unique_by_pool={source: len(keys) for source, keys in roles.items()},
                       retained_sha256={teacher: hashlib.sha256((work / 'train' / f'{teacher}.jsonl').read_bytes()).hexdigest()
                                        for teacher in TEACHERS}, config_rows_by_teacher=config_counts,
                       open_reasoning_by_teacher=open_traces,
                       prefilter_excluded=len(excluded), prompt_authority=str(authority),
                       prompt_authority_sha256=authority_sha,
                       split_policy=f'Existing detector prompts held out. {source_policy} '
                                    'Exact/source-group and near-duplicate guards against reserved probes.')
        save_json(work / 'split.json', summary)
        target.mkdir()
        for output in ('train', 'split_audit.json', 'split.json', 'pre_filter_audit.json'):
            (work / output).replace(target / output)
    print(json.dumps({key: value for key, value in summary.items() if not key.endswith('hashes')}, indent=2))


if __name__ == '__main__':
    main()
