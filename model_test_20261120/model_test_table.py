#!/usr/bin/env python3
"""Manuscript table for the review-model comparison on Test (prepared 2026-11-20).
For every model with a finalized registration prereg_model_test_<model>_<date>/<task> (LABELS_OPENED_AT.txt present) it collects
  registered values (RESULT_TEST.json: correct, S-N PRIMARY, S-S27; unweighted, as registered) and, for LoS and Decomp, the design-weighted values (post hoc; Ledger-band sampling
  weights of the evaluation sample, ratio estimator, seeded patient bootstrap 2,000): levels N / S27 / S, S-N, S-S27; Decomp also weighted sensitivity, specificity, AUROC.
Pheno and IHM evaluate every point (no weights). Only already-opened labels of the deadlock points are read. Aggregates only. -> MODEL_TEST_TABLE.json
Usage: model_test_table.py [MODEL ...]   (default: every prereg_model_test_*_<date> folder)"""
import glob, json, os, sys
import numpy as np, pandas as pd
RT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); T3 = os.path.join(RT, 'three_arm_20261115'); M = os.path.join(RT, 'medmod_three_tasks_20261113'); sys.path[:0] = [M, T3]; os.environ['FRAME'] = 'lf'
import llm_judge_v4 as J, deadlock_census as DC, prog_arms as A
from sklearn.metrics import roc_auc_score
models = sys.argv[1:] or sorted({os.path.basename(d).split('_')[3] for d in glob.glob(os.path.join(RT, 'prereg_model_test_*_2026*'))})   # 11-21: any registration date (MedGemma is registered after 11-20)
res = {'models': {}}
for model in models:
    tops = sorted(glob.glob(os.path.join(RT, f'prereg_model_test_{model}_2026*'))); assert tops, f'no registration folder for {model}'; TOP = tops[-1]; out = {}
    for task in ('los', 'decomp', 'ihm', 'pheno'):
        P = os.path.join(TOP, task)
        if not os.path.exists(os.path.join(P, 'LABELS_OPENED_AT.txt')): out[task] = {'status': 'not finalized'}; continue
        r = json.load(open(os.path.join(P, 'RESULT_TEST.json'))); t = {'status': 'finalized', 'opened_at': open(os.path.join(P, 'LABELS_OPENED_AT.txt')).read().strip(), 'points': r['points'], 'patients': r['patients'],
                                                                     'registered': {'correct': r['correct'], 'per100': r['per100'], 'missing_outputs': r.get('missing_outputs'), 'invalid_outputs': r.get('invalid_outputs')}}
        if os.path.exists(os.path.join(P, 'RESULT_TEST_SECONDARY.json')): t['registered_secondary_file'] = os.path.relpath(os.path.join(P, 'RESULT_TEST_SECONDARY.json'), RT)
        if task in ('los', 'decomp'):   # design-weighted companion (post hoc)
            cfg = json.load(open(os.path.join(P, 'ARMS.json'))); F = J.load('test', task); C, _ = A.points(task, F); rows = np.where(C.any(axis=1).to_numpy())[0]; G_ = F.iloc[rows]; keys = G_.case_key.tolist(); g = G_.subject_id.to_numpy()
            w = pd.read_parquet(os.path.join(M, '_private', 'ledger_first_sample', f'test_{task}.parquet'), columns=['case_key', 'weight']).set_index('case_key').weight.reindex(G_.case_key).to_numpy().astype(float)
            y = DC.labels('test', task, F)[rows]; R = {a: {json.load(open(f))['case_key']: json.load(open(f))['out'] for f in glob.glob(os.path.join(T3, '_private', d, '*.json'))} for a, d in cfg['arms'].items()}
            if task == 'los':
                nat = G_[[f'native_p{i}' for i in range(10)]].to_numpy().argmax(1); dec = {'N': nat}
                for a in R: dec[a] = np.clip(nat + np.array([({'shorter': -1, 'longer': 1, 'keep': 0}[R[a][k]['direction']] * int(R[a][k]['buckets'])) if k in R[a] else 0 for k in keys]), 0, 9)
                ok = {a: (np.abs(v - y) < 2).astype(float) for a, v in dec.items()}
            else:
                p = G_.native_p.to_numpy().astype(float); yb = y.astype(bool); prob = {'N': p}
                for a in R: prob[a] = np.array([float(R[a][k]['probability_of_death']) if k in R[a] else p[i] for i, k in enumerate(keys)])
                dec = {a: v >= .5 for a, v in prob.items()}; ok = {a: (v == yb).astype(float) for a, v in dec.items()}
            u, inv = np.unique(g, return_inverse=True); idx = np.random.default_rng(20261120).integers(0, len(u), size=(2000, len(u))); Wp = np.bincount(inv, weights=w)
            def wb(d): Sw = np.bincount(inv, weights=w * d); rr = Sw[idx].sum(1) / Wp[idx].sum(1) * 100; return [round(float(Sw.sum() / Wp.sum() * 100), 2), round(float(np.percentile(rr, 2.5)), 2), round(float(np.percentile(rr, 97.5)), 2)]
            t['design_weighted'] = {'level_pct': {a: round(float((w * v).sum() / w.sum() * 100), 1) for a, v in ok.items()}, 'per100': {'S-N': wb(ok['S'] - ok['N']), 'S-S27': wb(ok['S'] - ok['S27']), 'S27-N': wb(ok['S27'] - ok['N'])}}
            if task == 'decomp':
                wd = lambda x: float((w * x).sum())
                t['design_weighted']['decision'] = {a: {'sens': round(wd(dec[a] & yb) / wd(yb), 3), 'spec': round(wd(~dec[a] & ~yb) / wd(~yb), 3), 'alert_share': round(wd(dec[a]) / w.sum(), 3), 'auroc': round(float(roc_auc_score(yb, prob[a], sample_weight=w)), 3)} for a in dec}
                by = {k_: np.where(inv == k_)[0] for k_ in range(len(u))}; B = []
                for r_ in idx:
                    s = np.concatenate([by[k_] for k_ in r_])
                    if yb[s].min() != yb[s].max(): B.append([roc_auc_score(yb[s], prob[a][s], sample_weight=w[s]) for a in ('N', 'S27', 'S')])
                B = np.array(B); ci = lambda v: [round(float(np.percentile(v, 2.5)), 3), round(float(np.percentile(v, 97.5)), 3)]; au = {a: roc_auc_score(yb, prob[a], sample_weight=w) for a in ('N', 'S27', 'S')}
                t['design_weighted']['auroc_diff'] = {'S-N': [round(float(au['S'] - au['N']), 3)] + ci(B[:, 2] - B[:, 0]), 'S-S27': [round(float(au['S'] - au['S27']), 3)] + ci(B[:, 2] - B[:, 1])}
        out[task] = t
    res['models'][model] = out
json.dump(res, open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'MODEL_TEST_TABLE.json'), 'w'), indent=1); print(json.dumps(res, indent=1))
