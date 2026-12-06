import argparse

import pandas as pd
from sklearn.metrics import brier_score_loss

from evaluate import OUT, atomic_frame, proxy_score


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--tag', choices=['quick', 'v1'], default='quick')
    args = parser.parse_args()
    output = OUT / ('tables' if args.tag == 'quick' else 'tables_v1') / 'real_dev'
    rows = pd.read_csv(output / 'transfer_predictions.csv', dtype={'student': str})
    assert rows.student.nunique() == 7 and len(rows) == 7 * 4 * 8
    observed = rows.p_synth.notna()
    def mixed(values):
        return rows.prior * (1 - rows.nested_weight) + values.where(observed, rows.prior) * rows.nested_weight

    rows['p_student_mean'] = mixed(rows.groupby('student').p_synth.transform('mean'))
    rows['p_student_cap_mean'] = mixed(rows.groupby(['student', 'category']).p_synth.transform('mean'))
    rows['p_student_teacher_mean'] = mixed(rows.groupby(['student', 'teacher']).p_synth.transform('mean'))
    methods = ('prior', 'p_nested', 'p_student_mean', 'p_student_cap_mean', 'p_student_teacher_mean')
    results = pd.DataFrame([dict(method=method, score_proxy=proxy_score(rows, method),
                                 brier=brier_score_loss(rows.label, rows[method]),
                                 split='synthetic-trained, held-out real dev LOO; shared nested blend weight')
                            for method in methods])
    atomic_frame(results, output / 'transfer_decomposition.csv')
    print(results.to_string(index=False))


if __name__ == '__main__':
    main()
