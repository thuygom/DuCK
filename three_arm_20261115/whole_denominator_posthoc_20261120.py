#!/usr/bin/env python3
"""POST-HOC (2026-11-20): what the registered Test results at deadlock points amount to over the whole denominator.
Same Test points, same stored outputs, labels already opened by the finalizations (#11 LoS, #12 Decomp, #13 IHM); no new label, no new output. Not a registered endpoint.
Every prediction outside a deadlock point keeps the native output, so the whole-denominator change of an arm is the (design-weighted) sum of its changes at the deadlock points:
  per 100 Trigger-passed predictions = 100 * sum_i w_i (ok_arm - ok_N)_i / N_passed        per 100 eligible predictions = the same sum / N_frame
  w_i = Ledger-band sampling weight of the evaluation sample (ledger_first_sample/test_<task>.parquet, column 'weight'; IHM: all passed rows are in the sample, weight 1)
  N_passed, N_frame = Trigger-passed rows and all eligible rows of the Test analysis frame (state_features_pop/test_<task>_meta.parquet)
Only labels of deadlock points are used. Patient bootstrap (2,000, seeded) over the patients of the evaluation sample with the two denominators fixed. Aggregates only; cells under 11 masked.
Usage: whole_denominator_posthoc_20261120.py OUT_JSON"""
import glob, json, os, sys
import numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__)); RT = os.path.dirname(HERE); M = os.path.join(RT, 'medmod_three_tasks_20261113'); sys.path[:0] = [M, HERE]; os.environ['FRAME'] = 'lf'
import llm_judge_v4 as J, deadlock_census as DC, prog_arms as A
PRE = {'los': 'prereg_los_three_arm_think_20261116', 'decomp': 'prereg_decomp_three_arm_think_20261116', 'ihm': 'prereg_ihm_three_arm_think_20261120'}
m = lambda n: int(n) if n == 0 or n >= 11 else '<11'
def boot(contrib, pat_all, pat_of_point, denom, n=2000, seed=20261120, scale=100):   # contrib: weighted change per deadlock point; fixed denominator
    u = np.unique(pat_all); pos = {p: k for k, p in enumerate(u)}; S = np.zeros(len(u)); np.add.at(S, [pos[p] for p in pat_of_point], contrib)
    idx = np.random.default_rng(seed).integers(0, len(u), size=(n, len(u))); r = S[idx].sum(1) / denom * scale
    return [round(float(S.sum() / denom * scale), 2), round(float(np.percentile(r, 2.5)), 2), round(float(np.percentile(r, 97.5)), 2)]
res = {'posthoc': True, 'approved': 'user 2026-11-20', 'tasks': {}}
for task, pre in PRE.items():
    P = os.path.join(RT, pre); assert os.path.exists(os.path.join(P, 'LABELS_OPENED_AT.txt')), f'{task}: labels were never opened by the finalize; refusing'
    cfg = json.load(open(os.path.join(P, 'ARMS.json'))); F = J.load('test', task); C, _ = A.points(task, F); dl = C.any(axis=1).to_numpy(); rows = np.where(dl)[0]
    smp = pd.read_parquet(os.path.join(M, '_private', 'ledger_first_sample', f'test_{task}.parquet'), columns=['case_key', 'band', 'weight']).set_index('case_key')
    meta = pd.read_parquet(os.path.join(M, '_private', 'state_features_pop', f'test_{task}_meta.parquet'), columns=['case_key', 'admitted']); N_frame = int(len(meta)); N_passed = int(meta.admitted.sum())
    w_all = smp.weight.reindex(F.case_key).to_numpy().astype(float); assert not np.isnan(w_all).any() and abs(w_all.sum() - N_passed) < 1, (w_all.sum(), N_passed)   # the weights reproduce the Trigger-passed frame
    G_ = F.iloc[rows]; keys = G_.case_key.tolist(); g = G_.subject_id.to_numpy(); w = w_all[rows]; band = smp.band.reindex(G_.case_key).to_numpy(); pat_all = F.subject_id.to_numpy()
    y = DC.labels('test', task, F)[rows]   # labels of the deadlock points only (the points the finalizations scored)
    R = {a: {json.load(open(f))['case_key']: json.load(open(f))['out'] for f in glob.glob(os.path.join(HERE, '_private', d, '*.json'))} for a, d in cfg['arms'].items()}
    if task == 'los':
        nat = G_[[f'native_p{i}' for i in range(10)]].to_numpy().argmax(1); dec = {'N': nat}
        for a in R: dec[a] = np.clip(nat + np.array([({'shorter': -1, 'longer': 1, 'keep': 0}[R[a][k]['direction']] * int(R[a][k]['buckets'])) if k in R[a] else 0 for k in keys]), 0, 9)
        ok = {a: (np.abs(v - y) < 2).astype(float) for a, v in dec.items()}
    else:
        nat = G_.native_p.to_numpy() >= .5; yb = y.astype(bool); dec = {'N': nat}
        for a in R: dec[a] = np.array([n if k not in R[a] else (float(R[a][k]['probability_of_death']) >= .5 if 'probability_of_death' in R[a][k] else (n if R[a][k]['decision'] == 'leave' else R[a][k]['decision'] == 'positive')) for n, k in zip(nat, keys)])
        ok = {a: (v == yb).astype(float) for a, v in dec.items()}
    t = {'frame_eligible_rows': N_frame, 'trigger_passed_rows': N_passed, 'evaluation_sample_rows': int(len(F)), 'deadlock_points_scored': int(len(rows)), 'patients_in_sample': int(len(np.unique(pat_all))),
         'deadlock_points_weighted': round(float(w.sum()), 0), 'deadlock_share_of_passed_pct': round(float(w.sum() / N_passed * 100), 1), 'deadlock_share_of_eligible_pct': round(float(w.sum() / N_frame * 100), 1),
         'correct_at_deadlock_points': {a: int(v.sum()) for a, v in ok.items()}, 'arms': {}}
    for a in R:
        d = ok[a] - ok['N']
        t['arms'][a] = {'unweighted_per100_deadlock_points': round(float(d.mean() * 100), 2), 'weighted_per100_deadlock_points': round(float((w * d).sum() / w.sum() * 100), 2),
                        'per100_trigger_passed': boot(w * d, pat_all, g, N_passed), 'per100_eligible': boot(w * d, pat_all, g, N_frame)}
        if task != 'los':   # decision-level counts per 1,000 eligible predictions (weighted): alarms, false alarms, deaths caught
            f1000 = lambda x: round(float((w * x).sum() / N_frame * 1000), 2)
            t['arms'][a]['per1000_eligible'] = {'alarms_change': f1000(dec[a].astype(float) - nat.astype(float)), 'false_alarms_change': f1000((dec[a] & ~yb).astype(float) - (nat & ~yb).astype(float)),
                                               'deaths_caught_change': f1000((dec[a] & yb).astype(float) - (nat & yb).astype(float))}
    if task != 'los':   # design-weighted decision-level picture at the deadlock points of the Trigger-passed frame, and the two changes with intervals
        wd = lambda x: float((w * x).sum())
        t['weighted_decision'] = {a: {'sens': round(wd(dec[a] & yb) / wd(yb), 3), 'spec': round(wd(~dec[a] & ~yb) / wd(~yb), 3), 'alarms_per1000_eligible': round(wd(dec[a]) / N_frame * 1000, 1),
                                      'deaths_caught_per1000_eligible': round(wd(dec[a] & yb) / N_frame * 1000, 2)} for a in dec}
        t['weighted_decision']['deaths_at_deadlock_points_per1000_eligible'] = round(wd(yb) / N_frame * 1000, 2); t['weighted_decision']['deaths_scored'] = m(yb.sum())
        for a in R:
            t['arms'][a]['per1000_eligible_ci'] = {'false_alarms_change': boot(w * ((dec[a] & ~yb).astype(float) - (nat & ~yb).astype(float)), pat_all, g, N_frame, scale=1000),
                                                  'deaths_caught_change': boot(w * ((dec[a] & yb).astype(float) - (nat & yb).astype(float)), pat_all, g, N_frame, scale=1000)}
    def band_ci(mk):   # within one Ledger band the sample is unweighted by design: plain patient bootstrap of the per-100 difference
        d = (ok['S'] - ok['N'])[mk]; gg = g[mk]; u, inv = np.unique(gg, return_inverse=True); Sd = np.bincount(inv, weights=d); Cn = np.bincount(inv).astype(float); ix = np.random.default_rng(20261120).integers(0, len(u), size=(2000, len(u)))
        r = Sd[ix].sum(1) / Cn[ix].sum(1) * 100; return [round(float(d.mean() * 100), 2), round(float(np.percentile(r, 2.5)), 2), round(float(np.percentile(r, 97.5)), 2)]
    t['by_band_S'] = {b: {'deadlock_points': m((band == b).sum()), 'weight': round(float(w[band == b].mean()), 2), 'native_level_pct': round(float(ok['N'][band == b].mean() * 100), 1), 'S_level_pct': round(float(ok['S'][band == b].mean() * 100), 1),
                          'S_minus_N_per100_points': band_ci(band == b) if (band == b).sum() >= 11 else None} for b in ('0-5', '5-10', '10-20', '20-50', '50-100')}
    res['tasks'][task] = t
# Pheno: counts already published by the two registrations; clause code keeps native at the 167 conflict points (history_recency_test.py: cur = native where both directions hold), so the two act on disjoint units.
cc = json.load(open(os.path.join(RT, 'prereg_pheno_history_recency_20261112', 'RESULT_TEST.json'))); rs = json.load(open(os.path.join(RT, 'prereg_pheno_scc_resolver_20261115', 'RESULT_TEST.json')))
fx, br = cc['fixed_broken_vs_native']['cur']; units = cc['units']
res['tasks']['pheno'] = {'trigger_passed_units': units, 'clause_code_net': fx - br, 'resolver_points': 167, 'resolver_correct_native_to_S': [91, 114], 'resolver_net': 114 - 91,
                         'per100_trigger_passed_units': {'clause_code': round((fx - br) / units * 100, 2), 'resolver': round(23 / units * 100, 2), 'clause_code_plus_resolver': round((fx - br + 23) / units * 100, 2)},
                         'note': 'arithmetic on published counts (no interval); resolver counts 91 -> 114 as in RESULT_TEST of prereg_pheno_scc_resolver_20261115', 'resolver_result_keys': sorted(rs.keys())[:12]}
json.dump(res, open(sys.argv[1], 'w'), indent=1); print(json.dumps(res, indent=1))
