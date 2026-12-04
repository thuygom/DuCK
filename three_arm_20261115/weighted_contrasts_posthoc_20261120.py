#!/usr/bin/env python3
"""POST-HOC (2026-11-20, part of the user-approved whole-denominator re-analysis): the registered contrasts at the LoS and Decomp Test deadlock points with the Ledger-band
design weights (ratio estimator sum w d / sum w, per 100 deadlock points of the Trigger-passed frame) next to the unweighted registered values. Same points, same outputs, labels
opened by #11 / #12; no new label. Patient bootstrap (2,000, seeded). LoS also the weighted mean absolute bin error. Usage: weighted_contrasts_posthoc_20261120.py OUT_JSON"""
import glob, json, os, sys
import numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__)); RT = os.path.dirname(HERE); M = os.path.join(RT, 'medmod_three_tasks_20261113'); sys.path[:0] = [M, HERE]; os.environ['FRAME'] = 'lf'
import llm_judge_v4 as J, deadlock_census as DC, prog_arms as A
PRE = {'los': 'prereg_los_three_arm_think_20261116', 'decomp': 'prereg_decomp_three_arm_think_20261116'}; res = {'posthoc': True}
for task, pre in PRE.items():
    P = os.path.join(RT, pre); assert os.path.exists(os.path.join(P, 'LABELS_OPENED_AT.txt')); cfg = json.load(open(os.path.join(P, 'ARMS.json')))
    F = J.load('test', task); C, _ = A.points(task, F); rows = np.where(C.any(axis=1).to_numpy())[0]; G_ = F.iloc[rows]; keys = G_.case_key.tolist(); g = G_.subject_id.to_numpy()
    w = pd.read_parquet(os.path.join(M, '_private', 'ledger_first_sample', f'test_{task}.parquet'), columns=['case_key', 'weight']).set_index('case_key').weight.reindex(G_.case_key).to_numpy().astype(float)
    y = DC.labels('test', task, F)[rows]; R = {a: {json.load(open(f))['case_key']: json.load(open(f))['out'] for f in glob.glob(os.path.join(HERE, '_private', d, '*.json'))} for a, d in cfg['arms'].items()}
    if task == 'los':
        nat = G_[[f'native_p{i}' for i in range(10)]].to_numpy().argmax(1); dec = {'N': nat}
        for a in R: dec[a] = np.clip(nat + np.array([({'shorter': -1, 'longer': 1, 'keep': 0}[R[a][k]['direction']] * int(R[a][k]['buckets'])) if k in R[a] else 0 for k in keys]), 0, 9)
        ok = {a: (np.abs(v - y) < 2).astype(float) for a, v in dec.items()}; err = {a: np.abs(v - y).astype(float) for a, v in dec.items()}
    else:
        p = G_.native_p.to_numpy() >= .5; yb = y.astype(bool); dec = {'N': p}
        for a in R: dec[a] = np.array([n if k not in R[a] else float(R[a][k]['probability_of_death']) >= .5 for n, k in zip(p, keys)])
        ok = {a: (v == yb).astype(float) for a, v in dec.items()}; err = None
    u, inv = np.unique(g, return_inverse=True); idx = np.random.default_rng(20261120).integers(0, len(u), size=(2000, len(u))); Wp = np.bincount(inv, weights=w); Np = np.bincount(inv).astype(float)
    def both(d, scale=100):
        Sw = np.bincount(inv, weights=w * d); Su = np.bincount(inv, weights=d); rw = Sw[idx].sum(1) / Wp[idx].sum(1) * scale; ru = Su[idx].sum(1) / Np[idx].sum(1) * scale
        return {'weighted': [round(float(Sw.sum() / Wp.sum() * scale), 2), round(float(np.percentile(rw, 2.5)), 2), round(float(np.percentile(rw, 97.5)), 2)],
                'unweighted': [round(float(Su.sum() / Np.sum() * scale), 2), round(float(np.percentile(ru, 2.5)), 2), round(float(np.percentile(ru, 97.5)), 2)]}
    arms = list(R); pairs = [(a, 'N') for a in arms] + [('S', a) for a in arms if a != 'S'] + ([('G', 'K')] if 'K' in arms else []) + ([('F', 'G')] if 'F' in arms else [])
    t = {'points': int(len(rows)), 'patients': int(len(u)), 'weighted_points': round(float(w.sum()), 0), 'level_pct': {a: {'weighted': round(float((w * v).sum() / w.sum() * 100), 1), 'unweighted': round(float(v.mean() * 100), 1)} for a, v in ok.items()},
         'per100': {f'{a}-{b}': both(ok[a] - ok[b]) for a, b in pairs}}
    if err: t['mae_bins'] = {a: {'weighted': round(float((w * e).sum() / w.sum()), 2), 'unweighted': round(float(e.mean()), 2)} for a, e in err.items()}; t['mae_diff_bins'] = {f'{a}-N': both(err[a] - err['N'], scale=1) for a in arms}
    res[task] = t
json.dump(res, open(sys.argv[1], 'w'), indent=1); print(json.dumps(res, indent=1))
