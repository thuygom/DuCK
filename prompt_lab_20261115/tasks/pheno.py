"""Pheno task adapter for the prompt lab. Labels are read only inside labels()."""
import json, os
import numpy as np, pandas as pd
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); P = HERE + '/_private/pheno/'
D = os.environ.get('DUCK_DATA', os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'data')) + '/'


def points(split):
    assert split in ('train', 'valid', 'test'), split   # test: inputs only (sealed labels: labels() refuses test)
    return pd.read_parquet(P + '%s/points.parquet' % split)


def bundle(split, key):
    assert split in ('train', 'valid', 'test'), split
    return json.load(open(P + '%s/bundles/%s.json' % (split, key)))


def labels(split):
    if split not in ('train', 'valid'): raise ValueError('labels are available for train and valid only, not %r' % split)
    y = pd.read_parquet(D + '%s/phenotyping/targets.parquet' % split, columns=['case_key', 'y_true']); y['case_key'] = y.case_key.astype(str); y = y.set_index('case_key').y_true; p = points(split)
    return {r.key: bool(int(np.asarray(y[r.case_key]).ravel()[int(r.target_index)])) for r in p.itertuples()}
