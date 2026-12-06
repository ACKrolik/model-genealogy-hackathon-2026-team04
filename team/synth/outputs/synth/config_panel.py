import argparse
import json

from prepare import CAPS, OUT, ROOT, TEACHERS, digest, read_jsonl, save_json, valid, write_jsonl


ARMS = {'cfg_baseline': 'baseline_existing', 'cfg_vendor': 'vendor_default', 'cfg_reason': 'reason_on_t07'}


def prepare_panel():
    lookup = {}
    for arm, folder in ARMS.items():
        for teacher in TEACHERS:
            file = ROOT / 'data/teacher_config_search' / folder / f'{teacher}.jsonl'
            lookup[arm, teacher] = {(row['category'], digest(row['prompt'])): row
                                    for row in read_jsonl(file) if valid(row)}
    common = set.intersection(*(set(rows) for rows in lookup.values()))
    cohort = json.loads((OUT / 'split.json').read_text())
    forbidden = set(cohort['train_hashes']) | set(cohort['quarantined_near_duplicates'])
    by_cap = {cap: sorted(key for key in common if key[0] == cap and key[1] not in forbidden) for cap in CAPS}
    counts = {cap: len(keys) for cap, keys in by_cap.items()}
    take = min(6, *counts.values())
    if take < 4:
        raise SystemExit(f'Insufficient all-teacher, all-arm complete responses: {counts}')
    selected = [key for keys in by_cap.values() for key in keys[:take]]
    for (arm, teacher), rows in lookup.items():
        folder = OUT / arm
        folder.mkdir(exist_ok=True)
        write_jsonl(folder / f'{teacher}.jsonl', [dict(rows[key], id=f'cfg-{key[0]}-{key[1][:12]}') for key in selected])
    save_json(OUT / 'config_panel.json', dict(arms=ARMS, complete_prompt_groups=counts, prompt_groups_per_cap=take,
                                             selected_prompt_hashes=[key[1] for key in selected],
                                             max_completion_tokens=1300, reasoning='always',
                                             audit='split_audit_extended.json',
                                             caveat='Same prompts/teacher roster, but endpoints and generation settings may differ; '
                                                    'selection requires a final response in every arm.'))
    print('Matched config panel:', counts, 'using', take, 'groups per capability')


def evaluate_panel():
    import pandas as pd
    from evaluate import BASE, atomic_frame, feature_pack, labels_long, summarize

    meta = json.loads((OUT / 'config_panel.json').read_text())
    labels = json.loads((OUT / 'labels.json').read_text())
    students = sorted(labels)
    roster = [dict(name=student, path=student, family='gemma4_unified_text') for student in students]
    expected = meta['prompt_groups_per_cap'] * len(CAPS) * len(TEACHERS)
    summary = []
    for arm in ARMS:
        paths = [OUT / 'students' / student / f'logprobs_{arm}.parquet' for student in students]
        if not all(path.exists() for path in paths):
            raise SystemExit(f'Waiting for {arm}; scored {sum(path.exists() for path in paths)}/{len(students)}')
        scores = pd.concat([pd.read_parquet(path) for path in paths], ignore_index=True)
        assert scores.model.nunique() == len(students) and (scores.groupby('model').size() == expected).all()
        assert not scores.duplicated(['model', 'teacher', 'id']).any()
        scores = pd.concat([scores, scores[scores.model == 'synth00'].assign(model=BASE)], ignore_index=True)
        dest = OUT / f'tables_{arm}'
        features = feature_pack(scores, roster, dict.fromkeys(students, BASE), OUT / arm, dest)
        atomic_frame(scores, dest / 'logprobs.parquet')
        frame = labels_long(labels).merge(features, on=['student', 'teacher', 'category'], validate='one_to_one')
        report = summarize(frame, ['lift', 'cc', 'res', 'raw_z', 'tz', 'txcap'], dest / 'detector_summary.csv',
                           'synthetic, held-out same-prompt configuration panel')
        summary.append(report.assign(arm=arm))
    results = pd.concat(summary, ignore_index=True)
    atomic_frame(results, OUT / 'config_panel_summary.csv')
    print(results.to_string(index=False))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('phase', choices=['prepare', 'evaluate'])
    args = parser.parse_args()
    (prepare_panel if args.phase == 'prepare' else evaluate_panel)()
