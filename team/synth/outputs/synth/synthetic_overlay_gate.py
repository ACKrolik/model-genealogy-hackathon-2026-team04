import argparse
import json

import numpy as np
import pandas as pd

from evaluate import OUT, ROOT, TRANSFER, atomic_frame, fit_predict, fold_contrast, group_prior, roc, top1
from evaluate_transfer_clean import blend, loss, read_synthetic
from prepare import save_json


ARMS = ('family_prior', 'fixed25', 'fixed80', 'posterior')
GROUP = 'recipe_group'
CONTROLS = {'synth00', 'synth23'}


def loss_parts(frame, probability):
    pooled = frame.groupby(['student', 'teacher'])[['label', probability]].max()
    return (float(np.square(frame[probability] - frame.label).mean()),
            float(np.square(pooled[probability] - pooled.label).mean()))


def run(tag):
    dest = OUT / 'real_transfer_clean' / tag / 'synthetic_gate'
    probes = OUT / 'probe_v2_quick' if tag == 'quick' else ROOT / 'data/teacher_outputs'
    synthetic = read_synthetic(tag, probes, dest / 'features')
    assert len(synthetic) == 24 * 4 * 8 and not synthetic.has_base.any()
    observed_controls = set(synthetic.groupby('student').label.max().loc[lambda maximum: maximum == 0].index)
    assert observed_controls == CONTROLS, observed_controls
    families = dict.fromkeys(synthetic.student.unique(), 'gemma4_unified_text')
    groups = sorted(synthetic[GROUP].unique())
    predictions = []
    for group in groups:
        roster = set(synthetic.loc[synthetic[GROUP] != group, 'student'])
        folded = fold_contrast(synthetic, roster, families)
        train = folded[folded[GROUP] != group]
        test = folded[folded[GROUP] == group].copy()
        assert not set(test.student) & roster
        test['family_prior'] = group_prior(train, test, families, CONTROLS)
        test['p_synth'] = fit_predict(train, test, TRANSFER)
        assert test.p_synth.notna().all()
        test.loc[test.student.isin(CONTROLS), 'p_synth'] = np.nan
        test['fixed25'] = blend(test, 'family_prior', .25)
        test['fixed80'] = blend(test, 'family_prior', .80)
        test['posterior'] = blend(test, 'family_prior', 1.)
        predictions.append(test[['student', GROUP, 'category', 'teacher', 'label', *ARMS]])
    frame = pd.concat(predictions, ignore_index=True)
    assert not frame.duplicated(['student', 'category', 'teacher']).any()
    assert len(frame) == len(synthetic)
    assert frame.loc[frame.student.isin(CONTROLS), list(ARMS)].eq(0).all().all()
    rng = np.random.default_rng(102405)
    draw = rng.integers(len(groups), size=(10000, len(groups)))
    group_sizes = frame.groupby(GROUP).size().reindex(groups).to_numpy()
    weights = group_sizes[draw]
    results = []
    for arm in ARMS:
        losses = np.array([loss(frame[frame[GROUP] == group], arm) for group in groups])
        baseline_losses = np.array([loss(frame[frame[GROUP] == group], 'family_prior') for group in groups])
        bootstrap = np.sum((losses - baseline_losses)[draw] * weights, axis=1) / weights.sum(axis=1)
        cell, teacher = loss_parts(frame, arm)
        np.testing.assert_allclose(loss(frame, arm), np.average(losses, weights=group_sizes))
        active_top1, active_count = top1(frame, arm)
        results.append(dict(arm=arm, n_students=frame.student.nunique(), n_recipes=len(groups),
                            active_cells=active_count, top1=active_top1, cell_roc_auc=roc(frame, arm),
                            cell_brier=cell, teacher_presence_brier=teacher, composite_brier=loss(frame, arm),
                            brier_delta_vs_prior=loss(frame, arm) - loss(frame, 'family_prior'),
                            brier_delta_ci_low=float(np.quantile(bootstrap, .025)),
                            brier_delta_ci_high=float(np.quantile(bootstrap, .975))))
    metadata = dict(split='synthetic, held-out prompts and whole recipe groups', tag=tag,
                    cohort='Frozen 24 Gemma-4-12B: 22 LoRA-64 plus dense last-MLP; two no-teacher controls',
                    anchor='Training-fold-only family prior; #4 has no synthetic predictions',
                    design='Fixed .25/.80 overlays and unblended posterior, no weight selection. '
                           'Contrast excludes the entire test recipe group; scaler and classifier fit on train only. '
                           'Known controls preserved as zero in all arms. Paired recipe-bootstrap intervals.',
                    caveat='3.2–33.1k supervised tokens per positive; does not demonstrate real performance.',
                    metrics=results)
    atomic_frame(frame, dest / 'predictions.csv')
    atomic_frame(pd.DataFrame(results), dest / 'metrics.csv')
    save_json(dest / 'summary.json', metadata)
    print(json.dumps(metadata, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--tag', choices=['quick', 'v1'], default='quick')
    run(parser.parse_args().tag)
