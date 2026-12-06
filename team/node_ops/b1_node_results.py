import argparse
import json
from pathlib import Path
import sys

from genealogy.models import CHALLENGE_PRIVATE_MODELS, CHALLENGE_PUBLIC_MODELS
from judge_scoreboard import real_auc


ROOT = Path('lineage')
CONTROLS = {'1332faaf', 'f1321ca9'}
HIDDEN = {'fc7a68f0', 'd3b3835d'}
CAPS = ('reasoning', 'math', 'IF', 'agentic')
TEACHERS = ('large', 'beam', 'inkling', 'muse', 'ergo', 'maverick', 'large3', 'nemotron')


def read(path):
    return json.loads(path.read_text())


def write(path, data):
    staged = path.with_suffix('.part')
    staged.write_text(json.dumps(data, indent=1, sort_keys=True, allow_nan=False) + '\n')
    staged.replace(path)


def prepare(folder):
    values = json.load(sys.stdin)
    cases = values['predictions']
    repo_ids = {model.repo_id.split('/')[-1][:8]: model.repo_id
                for model in (*CHALLENGE_PUBLIC_MODELS, *CHALLENGE_PRIVATE_MODELS)}
    assert len(repo_ids) == 43 and set(cases) | set(values['errors']) == set(repo_ids)
    assert not set(cases) & set(values['errors'])
    prior = values['prior']
    fallback = {cap: dict.fromkeys(TEACHERS, prior) for cap in CAPS}
    filled = {student: cases.get(student, fallback) for student in repo_ids}
    allowlist = set(read(ROOT / 'data/public_key_dev.json'))
    assert len(allowlist) == 7 and not HIDDEN & {key.split('/')[-1][:8] for key in allowlist}
    diagnostic = {repo_ids[student]: probability for student, probability in filled.items() if repo_ids[student] in allowlist}
    qwen = read(ROOT / 'outputs/anna_runs/r6_nested2/iso_nested_global_qwen.json')
    assert set(diagnostic) == set(qwen) == allowlist
    candidate = {repo_ids[student]: {} if student in CONTROLS else probability for student, probability in filled.items()}
    write(folder / 'dev.json', {'prompted': {'own_answers_only': diagnostic}, 'qwen': {'own_answers_only': qwen}})
    write(folder / 'teacher_auc.json', {'prompted': real_auc(diagnostic), 'qwen': real_auc(qwen),
          'fallback_count': len(values['errors']), 'dev_fallback_count': sum(repo_ids[key] in allowlist for key in values['errors'])})
    dest = ROOT / 'outputs/official/cand_judge_prompted.json'
    if dest.exists() and read(dest) != candidate:
        raise FileExistsError(dest)
    write(dest, candidate)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('folder', type=Path)
    args = parser.parse_args()
    args.folder.mkdir(parents=True, exist_ok=True)
    prepare(args.folder)
