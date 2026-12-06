import json
from collections import Counter

from expand_common200 import AUDIT, DEST, OLD, V2, checkpoints, prompts, sha, verify_generation
from prepare import read_jsonl, save_json


def main():
    audit = json.loads(AUDIT.read_text())
    assert sha(V2) == audit['common_v2_sha256'] and sha(OLD) == audit['old_sha256']
    old, rows = prompts()
    expected = {str(row['id']): row['category'] for row in rows}
    new = set(expected) - set(old)
    published, remaining = {}, {}
    for family in ('gemma12', 'apertus', 'gemma31'):
        root = DEST / family
        roster = checkpoints(family)
        known = {}
        for manifest_path in sorted(root.glob('*.manifest.json')):
            manifest = json.loads(manifest_path.read_text())
            name = manifest['student']
            assert name in roster and name not in published
            answers_path = root / f'{name}.jsonl'
            assert manifest['rows'] == 200 and sha(answers_path) == manifest['answer_sha256']
            assert manifest['common_v2_sha256'] == audit['common_v2_sha256']
            old_path, _ = roster[name]
            assert sha(old_path) == manifest['old_answer_sha256']
            answers = list(read_jsonl(answers_path))
            verify_generation(answers, expected, name)
            old_answers = {str(row['id']): row for row in read_jsonl(old_path)}
            assert all(old_answers[str(row['id'])] == row for row in answers if str(row['id']) in old)
            entry = {'family': family, 'answers': str(answers_path), 'manifest': str(manifest_path),
                     'answer_sha256': manifest['answer_sha256'], 'nonempty_final_answers': sum(bool(row['answer']) for row in answers)}
            known[name] = entry
            published[name] = entry
        for name in roster.keys() - known.keys():
            partial_ids = set()
            for part in sorted((root / 'partial' / name).glob('*.jsonl')):
                ids = {str(row['id']) for row in read_jsonl(part)}
                assert len(ids) == 20 and ids <= new and not ids & partial_ids
                partial_ids |= ids
            remaining[name] = {'family': family, 'verified_original_40': True,
                               'checkpointed_new_rows': len(partial_ids)}
    ready = {'status': 'synthetic answers only; distinct from original common-40 benchmark and real performance',
             'questions': 200, 'manifest_sha256': audit['common_v2_sha256'], 'audit': str(AUDIT),
             'complete_students': len(published), 'complete_by_family': dict(Counter(row['family'] for row in published.values())),
             'forty_only_or_partial_students': len(remaining), 'students': published, 'not_yet_complete': remaining}
    save_json(DEST / 'READY.json', ready)
    print(json.dumps({key: value for key, value in ready.items() if key not in ('students', 'not_yet_complete')}))


if __name__ == '__main__':
    main()
