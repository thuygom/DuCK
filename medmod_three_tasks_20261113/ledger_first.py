#!/usr/bin/env python3
"""Ledger first, Trigger second (user direction 2026-11-14 night). Train / Valid only; Test is scored label-free elsewhere.

Frame: every eligible row (population.parquet), uniform hash sample (clinical_state.py ROW_RULE=hash), no hour exclusion.
Ledger = P(native is wrong | native output, clinical state before the cutoff), logistic, fit on Train with patient 5-fold
out-of-fold scores; Valid is scored by the all-Train model. Rank as the frozen rule does: within native direction for
decompensation and length of stay, overall for IHM. Bands 0-5 / 5-10 / 10-20 / 20-50 / 50-100 % of ALL eligible rows.
Trigger second = the frozen admitted flag (score-only logistic, top 36 %), read inside each Ledger band.
Output: LEDGER_FIRST_GRID.json (aggregates) and _private/ledger_first/{split}_{task}.parquet (per row: pct, band, admitted)."""
import json, os, sys, warnings
import numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler
warnings.filterwarnings('ignore')
HERE = os.path.dirname(os.path.abspath(__file__)); FD = os.path.join(HERE, '_private', 'state_features_pop'); D = os.environ.get('DUCK_DATA', os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'data')) + '/'
PRIV = os.path.join(HERE, '_private', 'ledger_first'); os.makedirs(PRIV, mode=0o700, exist_ok=True)
TASKDIR = {'ihm': 'in-hospital-mortality', 'decomp': 'decompensation', 'los': 'length-of-stay'}; BANDS = [(0, .05, '0-5'), (.05, .10, '5-10'), (.10, .20, '10-20'), (.20, .50, '20-50'), (.50, 1.01, '50-100')]
CAT = ['admission_type', 'icu_type', 'o2_device_last']
def load(split, task):
    assert split in ('train', 'valid'), 'Test targets are sealed'
    F = pd.read_parquet(os.path.join(FD, f'{split}_{task}.parquet')); M = pd.read_parquet(os.path.join(FD, f'{split}_{task}_meta.parquet')); assert (F.case_key.to_numpy() == M.case_key.to_numpy()).all()
    t = pd.read_parquet(D + f'{split}/{TASKDIR[task]}/population_targets.parquet', columns=['case_key', 'y_true']); t['case_key'] = t.case_key.astype(str)
    y = np.array([int(np.asarray(v).ravel()[0]) for v in t.set_index('case_key').y_true.reindex(F.case_key)]); return F, M, y
def native(F, task, med=None):
    if task == 'los':
        P = F[[f'native_p{i}' for i in range(10)]].to_numpy(); dec = P.argmax(1); med = float(np.median(dec)) if med is None else med; return dec, np.where(dec >= med, 1., -1.), med
    dec = (F.native_p.to_numpy() >= .5).astype(int); return dec, np.where(dec == 1, 1., -1.), None
def design(F, ref=None):
    X = pd.get_dummies(F.drop(columns=['case_key', 'subject_id']), columns=CAT, dtype=float)
    if ref is None:
        for c in [c for c in X.columns if X[c].isna().any()]: X[c + '_missing'] = X[c].isna().astype(float)
        return X.fillna(X.median()).fillna(0.0)
    for c in ref.columns:
        if c.endswith('_missing') and c[:-8] in X.columns: X[c] = X[c[:-8]].isna().astype(float)
    return X.reindex(columns=ref.columns, fill_value=0.0).fillna(ref.median()).fillna(0.0)
def model(): return LogisticRegression(C=.3, max_iter=400)
def pct_rank(score, s, task):
    p = np.zeros(len(score)); groups = [np.arange(len(score))] if task == 'ihm' else [np.where(s == 1.)[0], np.where(s == -1.)[0]]
    for idx in groups:
        if len(idx): order = idx[np.argsort(-score[idx], kind='stable')]; p[order] = (np.arange(len(order)) + .5) / len(order)
    return p
def cell(m, err, adm, y, dec, task):
    r = {'rows': int(m.sum()), 'share_rows': round(float(m.mean()), 4), 'native_error_rate': round(float(err[m].mean()), 4) if m.any() else None, 'share_of_all_native_errors': round(float(err[m].sum() / max(err.sum(), 1)), 4),
         'trigger_admitted_share': round(float(adm[m].mean()), 3) if m.any() else None}
    if task != 'los' and m.any():
        yb = y.astype(bool); r.update({'events': int(yb[m].sum()), 'share_of_all_events': round(float(yb[m].sum() / max(yb.sum(), 1)), 4), 'missed_events_FN': int((yb & (dec == 0) & m).sum()), 'false_alarms_FP': int((~yb & (dec == 1) & m).sum()),
                                      'share_of_all_FN': round(float((yb & (dec == 0) & m).sum() / max((yb & (dec == 0)).sum(), 1)), 4)})
    return r
def report(task, split, pct, err, adm, y, dec, s, trig, score):
    rep = {'rows': int(len(y)), 'native_error_rate': round(float(err.mean()), 4), 'trigger_admitted_share': round(float(adm.mean()), 4),
           'auroc_for_native_error': {'trigger_score': round(float(roc_auc_score(err, trig)), 4), 'ledger_score': round(float(roc_auc_score(err, score)), 4)},
           'trigger_alone': cell(adm, err, adm, y, dec, task), 'ledger_top_same_size_as_trigger': cell(pct < adm.mean(), err, adm, y, dec, task), 'bands': {}}
    for lo, hi, name in BANDS:
        m = (pct >= lo) & (pct < hi); rep['bands'][name] = {'all': cell(m, err, adm, y, dec, task), 'then_trigger_pass': cell(m & adm, err, adm, y, dec, task), 'then_trigger_fail': cell(m & ~adm, err, adm, y, dec, task)}
    for q in (.05, .10, .20):
        rep[f'review_{int(q * 100)}pct_of_all_rows'] = {'ledger_first_top': cell(pct < q, err, adm, y, dec, task),
            'trigger_first_then_ledger_top': cell(adm & (pct_in(score, s, adm, task) < q / adm.mean()), err, adm, y, dec, task), 'ledger_top_then_trigger': cell((pct < q) & adm, err, adm, y, dec, task)}
    if task != 'los':
        rep['by_native_direction'] = {n: {'rows': int(m.sum()), 'native_error_rate': round(float(err[m].mean()), 4), 'trigger_admitted_share': round(float(adm[m].mean()), 3),
                                          'errors_in_trigger_pass': int((err.astype(bool) & m & adm).sum()), 'errors_in_trigger_fail': int((err.astype(bool) & m & ~adm).sum()),
                                          'errors_in_ledger_top20': int((err.astype(bool) & m & (pct < .20)).sum())} for n, m in [('native_positive', s == 1.), ('native_negative', s == -1.)]}
    return rep
def pct_in(score, s, sel, task):
    p = np.full(len(score), 9.); idx = np.where(sel)[0]; p[idx] = pct_rank(score[idx], s[idx], task); return p
def main():
    out = {}
    for task in ['ihm', 'decomp', 'los']:
        Ftr, Mtr, ytr = load('train', task); Fva, Mva, yva = load('valid', task); dtr, str_, med = native(Ftr, task); dva, sva, _ = native(Fva, task, med)
        etr = ((np.abs(dtr - ytr) >= 2) if task == 'los' else (dtr != ytr)).astype(int); eva = ((np.abs(dva - yva) >= 2) if task == 'los' else (dva != yva)).astype(int)
        Xtr = design(Ftr); Xva = design(Fva, Xtr); sc = StandardScaler().fit(Xtr); Ztr = sc.transform(Xtr); Zva = sc.transform(Xva)
        Atr = np.c_[Ztr, Ztr * str_[:, None], str_]; Ava = np.c_[Zva, Zva * sva[:, None], sva]; oof = np.zeros(len(ytr)); g = Ftr.subject_id.to_numpy()
        for a, b in StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=20261114).split(Atr, etr, groups=g): oof[b] = model().fit(Atr[a], etr[a]).predict_proba(Atr[b])[:, 1]
        sva_score = model().fit(Atr, etr).predict_proba(Ava)[:, 1]
        for split, F, M, y, dec, s, err, score in [('train', Ftr, Mtr, ytr, dtr, str_, etr, oof), ('valid', Fva, Mva, yva, dva, sva, eva, sva_score)]:
            pct = pct_rank(score, s, task); adm = M.admitted.to_numpy().astype(bool); band = np.array([[n for lo, hi, n in BANDS if lo <= p < hi][0] for p in pct])
            f = os.path.join(PRIV, f'{split}_{task}.parquet'); pd.DataFrame({'case_key': F.case_key.to_numpy(), 'subject_id': F.subject_id.to_numpy(), 'stay_id': M.stay_id.to_numpy(), 'icu_hours': F.icu_hours.to_numpy(), 'direction': s, 'ledger_score': score, 'ledger_pct': pct, 'band': band, 'admitted': adm, 'trigger_score': M.trigger_score.to_numpy(), 'u': M.u.to_numpy()}).to_parquet(f); os.chmod(f, 0o600)
            out[f'{task}_{split}'] = report(task, split, pct, err, adm, y, dec, s, M.trigger_score.to_numpy(), score); print(task, split, json.dumps(out[f'{task}_{split}']), flush=True)
    json.dump(out, open(os.path.join(HERE, 'LEDGER_FIRST_GRID.json'), 'w'), indent=1)
if __name__ == '__main__':
    main()
