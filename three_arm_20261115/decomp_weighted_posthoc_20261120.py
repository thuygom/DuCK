#!/usr/bin/env python3
"""POST-HOC (2026-11-20, part of the user-approved whole-denominator re-analysis): the Decomp Test deadlock points with the Ledger-band design weights,
i.e. the deadlock points of the Trigger-passed frame instead of the band-stratified evaluation sample. Same 1,237 points, same stored outputs, labels opened by #9 / #12; no new label.
Weighted AUROC per arm, weighted sensitivity / specificity and their differences from native, and deaths caught at a matched (weighted) number of alarms against the native model's
own top-ranked points. Patient bootstrap (2,000, seeded). Aggregates only. Usage: decomp_weighted_posthoc_20261120.py OUT_JSON"""
import glob, json, os, sys
import numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__)); RT = os.path.dirname(HERE); M = os.path.join(RT, 'medmod_three_tasks_20261113'); sys.path[:0] = [M, HERE]; os.environ['FRAME'] = 'lf'
import llm_judge_v4 as J, deadlock_census as DC, prog_arms as A
from sklearn.metrics import roc_auc_score
P = os.path.join(RT, 'prereg_decomp_three_arm_think_20261116'); assert os.path.exists(os.path.join(P, 'LABELS_OPENED_AT.txt'))
cfg = json.load(open(os.path.join(P, 'ARMS.json'))); F = J.load('test', 'decomp'); C, _ = A.points('decomp', F); rows = np.where(C.any(axis=1).to_numpy())[0]
smp = pd.read_parquet(os.path.join(M, '_private', 'ledger_first_sample', 'test_decomp.parquet'), columns=['case_key', 'weight']).set_index('case_key')
G_ = F.iloc[rows]; keys = G_.case_key.tolist(); g = G_.subject_id.to_numpy(); w = smp.weight.reindex(G_.case_key).to_numpy().astype(float); yb = DC.labels('test', 'decomp', F)[rows].astype(bool)
p = G_.native_p.to_numpy().astype(float); prob = {'N': p}
for a, d in cfg['arms'].items():
    o = {json.load(open(f))['case_key']: json.load(open(f))['out'] for f in glob.glob(os.path.join(HERE, '_private', d, '*.json'))}
    prob[a] = np.array([float(o[k]['probability_of_death']) if k in o else p[i] for i, k in enumerate(keys)])
dec = {a: v >= .5 for a, v in prob.items()}
def stats(idx):
    ww, yy = w[idx], yb[idx]; out = {}
    for a in prob:
        d = dec[a][idx]; out[a] = {'auroc': roc_auc_score(yy, prob[a][idx], sample_weight=ww), 'sens': (ww * (d & yy)).sum() / (ww * yy).sum(), 'spec': (ww * (~d & ~yy)).sum() / (ww * ~yy).sum(),
                                   'alarms_w': (ww * d).sum(), 'deaths_w': (ww * (d & yy)).sum()}
        if a != 'N':   # native top-ranked points up to the same weighted number of alarms (fractional last point)
            order = np.argsort(-p[idx], kind='stable'); cw = np.cumsum(ww[order]); budget = out[a]['alarms_w']; take = np.clip((budget - (cw - ww[order])) / ww[order], 0, 1)
            out[a]['native_same_alarms_deaths_w'] = (take * ww[order] * yy[order]).sum()
    out['deaths_total_w'] = (ww * yy).sum(); return out
base = stats(np.arange(len(rows))); pat = np.unique(g); by = {q: np.where(g == q)[0] for q in pat}; rng = np.random.default_rng(20261120); B = []
for _ in range(2000):
    idx = np.concatenate([by[q] for q in rng.choice(pat, len(pat), replace=True)])
    if yb[idx].min() == yb[idx].max(): continue
    B.append(stats(idx))
ci = lambda f: [round(float(f(base)), 3), round(float(np.percentile([f(b) for b in B], 2.5)), 3), round(float(np.percentile([f(b) for b in B], 97.5)), 3)]
res = {'posthoc': True, 'points': int(len(rows)), 'patients': int(len(pat)), 'weighted_points': round(float(w.sum()), 0), 'resamples_used': len(B),
       'weighted': {a: {'auroc': ci(lambda s, a=a: s[a]['auroc']), 'sens': ci(lambda s, a=a: s[a]['sens']), 'spec': ci(lambda s, a=a: s[a]['spec'])} for a in prob},
       'diff_vs_native': {a: {'auroc': ci(lambda s, a=a: s[a]['auroc'] - s['N']['auroc']), 'sens': ci(lambda s, a=a: s[a]['sens'] - s['N']['sens']), 'spec': ci(lambda s, a=a: s[a]['spec'] - s['N']['spec'])} for a in prob if a != 'N'},
       'S_minus_G': {'auroc': ci(lambda s: s['S']['auroc'] - s['G']['auroc']), 'sens': ci(lambda s: s['S']['sens'] - s['G']['sens']), 'spec': ci(lambda s: s['S']['spec'] - s['G']['spec'])},
       'matched_alarms': {a: {'alarm_share_of_weighted_points': round(float(base[a]['alarms_w'] / w.sum()), 3), 'sens_arm': round(float(base[a]['deaths_w'] / base['deaths_total_w']), 3),
                              'sens_native_same_alarms': round(float(base[a]['native_same_alarms_deaths_w'] / base['deaths_total_w']), 3),
                              'sens_diff': ci(lambda s, a=a: (s[a]['deaths_w'] - s[a]['native_same_alarms_deaths_w']) / s['deaths_total_w'])} for a in prob if a != 'N'},
       'unweighted_reference': 'DECOMP_TEST_SENS_SPEC_POSTHOC_20261118.json, DECOMP_TEST_AUROC_CI_POSTHOC_20261120.json'}
json.dump(res, open(sys.argv[1], 'w'), indent=1); print(json.dumps(res, indent=1))
