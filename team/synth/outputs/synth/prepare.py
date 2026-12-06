import hashlib
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

from common import ROOT, cfg, read_jsonl, write_jsonl


OUT = ROOT / 'outputs/synth'
TEACHERS = cfg()['teacher_codenames']
CAPS = ('reasoning', 'math', 'IF', 'agentic')


def digest(prompt):
    normalized = re.sub(r'\s+', ' ', prompt).strip().casefold()
    return hashlib.sha256(normalized.encode()).hexdigest()


def valid(row):
    return bool(row.get('response') and row['response'].strip() and not row['response'].startswith('<<ERROR'))


def source_key(row):
    benchmark, source = row.get('benchmark'), row.get('source_id')
    if not benchmark or source is None:
        return None
    source = str(source)
    if benchmark == 'codeforces':
        source = '/'.join(source.split('/')[:2])
    return benchmark, source


def word_shingles(prompt):
    words = re.findall(r'\w+', prompt.casefold())
    width = min(6, len(words))
    return set(zip(*(words[offset:] for offset in range(width)))) if width else set()


def save_json(path, data):
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(data, indent=2) + '\n')
    temp.replace(path)


def main():
    data = ROOT / 'data'
    reserved = {}

    def reserve(rows):
        for row in rows:
            if row.get('prompt'):
                key = digest(row['prompt'])
                if key not in reserved or (source_key(row) and not source_key(reserved[key])):
                    reserved[key] = row

    for path in sorted(data.glob('probes*.jsonl')):
        if not path.stem.startswith('probes_big'):
            reserve(read_jsonl(path))
    for folder in sorted(data.glob('teacher_outputs*')):
        if folder.is_dir() and folder.name != 'teacher_outputs_big':
            for path in sorted(folder.rglob('*.jsonl')):
                reserve(read_jsonl(path))

    train, fresh_probe = defaultdict(list), defaultdict(list)
    for teacher in TEACHERS:
        seen = set()
        for row in read_jsonl(data / 'teacher_outputs_big' / f'{teacher}.jsonl'):
            if not valid(row):
                continue
            key = digest(row['prompt'])
            if key in seen:
                continue
            seen.add(key)
            target = fresh_probe if key in reserved or int(key[-1], 16) % 2 else train
            target[teacher].append({**row, 'prompt_hash': key})

    for rows in fresh_probe.values():
        reserve(rows)
    reserved_shingles = [(key, row, word_shingles(row['prompt'])) for key, row in reserved.items()]
    candidates = {row['prompt_hash']: row for rows in train.values() for row in rows}
    quarantined = {}
    for key, candidate in candidates.items():
        shingles = word_shingles(candidate['prompt'])
        source = source_key(candidate)
        matches = []
        for ref_key, reference, ref_shingles in reserved_shingles:
            same_source = source is not None and source == source_key(reference)
            if not same_source and min(len(shingles), len(ref_shingles)) < .8 * max(len(shingles), len(ref_shingles)):
                continue
            common = len(shingles & ref_shingles)
            similarity = common / max(1, len(shingles) + len(ref_shingles) - common)
            if same_source or similarity >= .8:
                matches.append({'id': reference['id'], 'prompt_hash': ref_key,
                                'same_source': same_source, 'shingle_jaccard': round(similarity, 4)})
        if matches:
            quarantined[key] = {'id': candidate['id'], 'matches': matches}
    train = {teacher: [row for row in rows if row['prompt_hash'] not in quarantined]
             for teacher, rows in train.items()}
    train_hashes = {r['prompt_hash'] for rows in train.values() for r in rows}
    probe_hashes = set(reserved)
    assert not train_hashes & probe_hashes
    assert not train_hashes & quarantined.keys()
    for teacher in TEACHERS:
        write_jsonl(OUT / 'train' / f'{teacher}.jsonl', train[teacher])
        write_jsonl(OUT / 'probe_big' / f'{teacher}.jsonl', fresh_probe[teacher])

    by_teacher = {
        t: {r['id']: r for r in read_jsonl(data / 'teacher_outputs_v2flat' / f'{t}.jsonl') if valid(r)}
        for t in TEACHERS
    }
    shared = set.intersection(*(set(rows) for rows in by_teacher.values()))
    shared = {item for item in shared if len({digest(rows[item]['prompt']) for rows in by_teacher.values()}) == 1}
    probe_ids = []
    for cap in CAPS:
        options = [item for item in shared if by_teacher[TEACHERS[0]][item]['category'] == cap]
        chosen = sorted(options, key=lambda item: digest(by_teacher[TEACHERS[0]][item]['prompt']))[:8]
        assert len(chosen) == 8, (cap, len(chosen))
        probe_ids.extend(chosen)
    for teacher in TEACHERS:
        write_jsonl(OUT / 'probe_v2_quick' / f'{teacher}.jsonl', [by_teacher[teacher][item] for item in probe_ids])
    save_json(OUT / 'split.json', {
        'scheme': 'Whitespace-normalized, casefolded prompt SHA256. Existing detector corpora reserved in full. '
                  'Fresh big prompts split at hash parity. Training removes matching benchmark source IDs (Codeforces '
                  'language variants grouped) and >=0.8 word 6-gram Jaccard against all held-out prompts. '
                  'Quick v2 is a fixed common-prompt subset.',
        'quick_probe_ids': probe_ids,
        'train_hashes': sorted(train_hashes), 'probe_hashes': sorted(probe_hashes),
        'quarantined_near_duplicates': quarantined,
        'train_rows': {t: dict(Counter(r['category'] for r in train[t])) for t in TEACHERS},
        'fresh_probe_rows': {t: dict(Counter(r['category'] for r in fresh_probe[t])) for t in TEACHERS},
    })
    print('Unique train prompts:', len(train_hashes), 'reserved/held-out prompts:', len(probe_hashes),
          'quarantined near-duplicates:', len(quarantined), flush=True)
    print('Training coverage:', {t: dict(Counter(r['category'] for r in train[t])) for t in TEACHERS}, flush=True)


if __name__ == '__main__':
    main()
