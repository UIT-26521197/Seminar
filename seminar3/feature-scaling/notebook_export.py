"""Notebook-side CSV export. Only students' computers need NumPy."""
import csv
import math
from pathlib import Path
import zipfile

import numpy as np


def collect(kind, scope):
    """Collect the requested experiment results; no hidden test execution."""
    rows = []

    def add(group, name, value):
        if isinstance(value, dict):
            for key, item in value.items():
                add(group, name + '.' + key, item)
            return
        array = np.asarray(value, dtype=float)
        for index in np.ndindex(array.shape):
            number = float(array[index])
            if not math.isfinite(number):
                raise ValueError('Non-finite result: ' + name)
            suffix = '[' + ','.join(map(str, index)) + ']' if index else ''
            rows.append({'id': group + '.' + name + suffix, 'value': number, 'group': group})

    s = scope
    if kind == 'feature_scaling':
        # Reuse the exact split, train-only scaler and training settings in the notebook.
        raw, norm = s['result_raw'], s['result_norm']
        for name, result in [('raw', raw), ('normalized', norm)]:
            add('gradient_descent', name, result)
        for label, A, y in [('train', s['A_train_norm'], s['y_train']),
                            ('test', s['A_test_norm'], s['y_test'])]:
            add('predict', label, s['predict'](A, norm['weights']))
            add('compute_loss', label + '.final', s['compute_loss'](A, y, norm['weights']))
            add('compute_loss', label + '.initial', s['compute_loss'](A, y, np.zeros(A.shape[1])))
        add('compute_gradient', 'raw.initial', s['gradient_raw'])
        add('compute_gradient', 'normalized.initial', s['gradient_norm'])
        add('compute_gradient', 'normalized.final', s['compute_gradient'](
            s['A_train_norm'], s['y_train'], norm['weights']))
        add('fit_minmax', 'train_min', s['train_min'])
        add('fit_minmax', 'train_ranges', s['train_ranges'])
        # The first 20 rows retain train/test order; scale before adding the bias.
        add('min_max_scaling', 'train.first20', s['X_train_norm'][:20])
        add('min_max_scaling', 'test.first20', s['X_test_norm'][:20])
    elif kind == 'regularization':
        for label, w in [('initial', s['w_overfit']), ('l1', s['w_l1']), ('l2', s['w_l2'])]:
            for part in ['train', 'val']:
                pred = s['predict'](s['x_' + part], w)
                add('predict', label + '.' + part, pred)
                add('mse', label + '.' + part, s['mse'](s['y_' + part], pred))
            add('l1', label, s['l1'](w))
            add('l2', label, s['l2'](w))
        add('fit_l1', 'weights.lambda_0.01', s['w_l1'])
        add('fit_l2', 'weights.lambda_0.01', s['w_l2'])
        for method in ['l1', 'l2']:
            fn = s['compute_gradient_' + method]
            for lam in [0, 0.01]:
                add('compute_gradient_' + method, 'initial.lambda_' + str(lam),
                    fn(s['x_train'], s['y_train'], s['w_overfit'].copy(), lam))
    else:
        raise ValueError('Unknown exercise: ' + kind)
    return rows


def export_submission(kind, scope, destination='.'):
    rows = collect(kind, scope)
    directory = Path(destination)
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / 'submission.csv'
    with path.open('w', encoding='utf-8', newline='') as file:
        writer = csv.DictWriter(file, fieldnames=['id', 'value'])
        writer.writeheader()
        writer.writerows({k: row[k] for k in ['id', 'value']} for row in rows)
    with zipfile.ZipFile(directory / 'submission.zip', 'w', zipfile.ZIP_DEFLATED) as archive:
        archive.write(path, 'submission.csv')
    print('Created submission.csv and submission.zip:', len(rows), 'results. Upload submission.zip.')
    return path
