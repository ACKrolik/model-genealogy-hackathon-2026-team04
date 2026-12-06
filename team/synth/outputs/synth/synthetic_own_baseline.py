import functools
import json

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from evaluate import atomic_frame, roc, top1
from prepare import CAPS, OUT, TEACHERS, save_json


KEYS = ['student', 'category', 'teacher']
FLOORS = (0.0, 0.03)


def teacher_brier(labels, predictions):
    return float(np.mean((labels.max(axis=1) - (1 - np.prod(1 - predictions, axis=1))) ** 2))


def logit(probabilities):
    clipped = np.clip(probabilities, 0.001, 0.999)
    return np.log(clipped / (1 - clipped))


def z_across_teachers(summary):
    return summary.sub(summary.mean(axis=1), axis=0).div(summary.std(axis=1) + 1e-9, axis=0)


def main():
    dest = OUT / 'isolation_quick'
    rows = pd.read_csv(dest / 'synthetic_recipe_oof.csv')
    names = tuple(sorted(rows.student.unique()))
    assert len(names) == 24 and rows.recipe_group.nunique() == 22
    assert len(rows) == 768 and not rows.duplicated(KEYS).any()
    rows = rows.set_index(KEYS).loc[pd.MultiIndex.from_product([names, CAPS, TEACHERS], names=KEYS)]
    raw_scores = pd.read_parquet(OUT / 'tables/logprobs.parquet', filters=[('model', 'in', list(names))])
    assert set(raw_scores.model) == set(names) and raw_scores.groupby(['model', 'category', 'teacher']).size().eq(8).all()
    by_cap = raw_scores.groupby(['model', 'category', 'teacher']).mean_lp.mean().unstack()
    by_cap = by_cap.loc[pd.MultiIndex.from_product([names, CAPS]), TEACHERS]
    summaries = raw_scores.groupby(['model', 'teacher']).mean_lp.mean().unstack().loc[list(names), TEACHERS]
    cap_z = z_across_teachers(by_cap).to_numpy().reshape(len(names), len(CAPS), len(TEACHERS))
    all_z = z_across_teachers(summaries).to_numpy()
    features = np.stack([cap_z, np.broadcast_to(all_z[:, None, :], cap_z.shape)], axis=-1)
    labels = rows.label.to_numpy().reshape(features.shape[:-1])
    assert np.isfinite(features).all()
    groups = tuple(tuple(names.index(student) for student in frame.index.get_level_values('student').unique())
                   for _, frame in rows.groupby('recipe_group', sort=True))
    assert sorted(index for group in groups for index in group) == list(range(len(names)))

    @functools.lru_cache(None)
    def predict(train, test, floor, columns):
        prevalence = np.maximum(labels[list(train)].mean(axis=0), floor)
        predictions = np.broadcast_to(prevalence, (len(test), *prevalence.shape)).copy()
        for category in range(len(CAPS)):
            truth = labels[list(train), category].ravel()
            if np.unique(truth).size < 2:
                continue
            def design(indices):
                prior_logits = np.tile(logit(prevalence[category]), len(indices))
                own = features[list(indices), category, :, :columns].reshape(-1, columns)
                return np.column_stack([prior_logits, own])

            fitted = LogisticRegression(C=1, max_iter=5000).fit(design(train), truth)
            predictions[:, category] = fitted.predict_proba(design(test))[:, 1].reshape(len(test), len(TEACHERS))
        return predictions

    def nested_loss(train, floor, columns):
        predictions, truth = [], []
        for group in groups:
            test = tuple(index for index in group if index in train)
            if test:
                subtrain = tuple(index for index in train if index not in test)
                predictions.append(predict(subtrain, test, floor, columns))
                truth.append(labels[list(test)])
        return teacher_brier(np.concatenate(truth), np.concatenate(predictions))

    packed = rows[['recipe_group', 'label', 'actual_tokens']].copy()
    packed['raw_z'] = features[..., 0].ravel()
    packed['raw_z_all'] = features[..., 1].ravel()
    prior = np.zeros(labels.shape)
    variants, floor_by_group = {}, {}
    for columns, variant in ((1, 'raw_z_only'), (2, 'own_v1_analogue')):
        values, choices = np.zeros(labels.shape), {}
        for test in groups:
            train = tuple(index for index in range(len(names)) if index not in test)
            floor = min(FLOORS, key=lambda option: (nested_loss(train, option, columns), option))
            values[list(test)] = predict(train, test, floor, columns)
            prior[list(test)] = labels[list(train)].mean(axis=0)
            choices['+'.join(names[index] for index in test)] = floor
        variants[variant] = values
        floor_by_group[variant] = choices
    variants['fold_global_prior'] = prior
    metrics = {}
    for variant, values in variants.items():
        packed[variant] = values.ravel()
        frame = packed.reset_index()
        hit_rate, active = top1(frame, variant)
        metrics[variant] = dict(top1=hit_rate, active_cells=active, cell_auc=roc(frame, variant),
                                cell_brier=float(np.mean((labels - values) ** 2)),
                                teacher_brier=teacher_brier(labels, values))
    atomic_frame(packed.reset_index(), dest / 'own_v1_synthetic_recipe_oof.csv')
    summary = dict(split='24 synthetic small-dose Gemma4-12B LoRA/dense-subset checkpoints; 22 held-out recipe groups; quick held-out prompts',
                   analogue='Per-capability C=1 logistic, fold incidence logit and own z_cap/z_all; floor chosen by inner held-out recipe teacher Brier. Quick panel, not the real #5 payload.',
                   metrics=metrics, floor_by_group=floor_by_group)
    save_json(dest / 'own_v1_synthetic_recipe_summary.json', summary)
    print(json.dumps(metrics, indent=2))


if __name__ == '__main__':
    main()
