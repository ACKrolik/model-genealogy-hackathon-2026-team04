"""Fixed zero-shot teacher ranking on the audited synthetic adapters, not leaderboard validation."""
import json

import numpy as np

import h12_evaluate as probe
from h12_synthetic import HERE, MODELS, SYNTH, TARGET, completed


assert json.loads((HERE / 'synth_split_audit.json').read_text())['status'] == 'no matches under declared rules'
names = tuple(name for name in MODELS if TARGET <= completed(name))
assert 'synth00' in names
ref_values, _ = probe.read_student_choices('synth00')
probe.CHOICES['1332faaf'] = ref_values
probe.FAM.update({name: 'gemma4_unified_text' for name in names})
labels = [json.loads((SYNTH / 'students' / name / 'label.json').read_text()) for name in names]
assert all(label['synthetic'] and label['model'] == name for name, label in zip(names, labels))
target = np.array([[[label['ground_truth'][cap][teacher] for teacher in probe.T]
                    for cap in probe.CAPS] for label in labels])
method = ('base', 'cosine', 1., 'cap')
rank_scores = probe.features(method, names, ('1332faaf',))[..., 2]
assert np.isfinite(rank_scores).all()
positive = target.sum(-1) > 0
best = rank_scores.argmax(-1)[positive]
group_truth = target[positive]
hit = float(np.take_along_axis(group_truth, best[:, None], axis=1).mean())
chance = float(group_truth.mean())
groups = np.array([label['recipe_group'] for label in labels])
frequency = np.array([target[groups != group].mean(0) for group in groups])
frequency_ties = frequency == frequency.max(-1, keepdims=True)
frequency_hit = (target * frequency_ties).sum(-1) / frequency_ties.sum(-1)
report = dict(split='synthetic, audited disjoint probes, fixed zero-shot ranking (not dev LOO)',
              models=list(names), total_roster=len(MODELS), recipe_groups=len({label['recipe_group'] for label in labels}),
              fixed_method=method, cells=int(positive.sum()), top1=hit, uniform_top1=chance,
              cell_auc=float(probe.roc_auc_score(target.flatten(), rank_scores.flatten())), uniform_auc=.5,
              recipe_heldout_frequency_top1=float(frequency_hit[positive].mean()),
              recipe_heldout_frequency_auc=float(probe.roc_auc_score(target.flatten(), frequency.flatten())),
              caveat='Low-dose same-family adapters; no inference to real development or private performance.')
(HERE / 'synth_results.json').write_text(json.dumps(report, indent=2) + '\n')
print(json.dumps(report, indent=2))
