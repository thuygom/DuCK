#!/usr/bin/env python3
"""Headroom (rung 6), NOT a system: with the harness's evidence specification (clinical_state.py), how far could a judgment reach
against the comparators the goal names? A fitted model stands in for an ideal judge of the same evidence.
  Train: patient-grouped 5-fold out-of-fold.  Valid: fit on all Train rows, applied to Valid.  Test is not touched.
Binary tasks (IHM, decompensation), decision at .5:  N native | T same flips as F, by native rank | F logistic on the state |
  F0 logistic on native only (recalibrated native).  LoS (10 buckets, tolerance accuracy |bucket error| < 2):  N native argmax |
  T v8 bidirectional threshold (down, t=.0892) | P0 one bucket for all rows (Train-fitted) | P1 one bucket per elapsed-ICU-day stratum |
  F multinomial logistic on the state, bucket chosen to maximise the tolerance probability.
Per-100-row net differences with 95% patient bootstrap intervals (1,000)."""
import json, os, sys
import numpy as np, pandas as pd
from sklearn.model_selection import GroupKFold
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score
HERE = os.path.dirname(os.path.abspath(__file__)); FD = os.path.join(HERE, '_private', 'state_features'); D = os.environ.get('DUCK_DATA', os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'data')) + '/'
TASKDIR = {'ihm': 'in-hospital-mortality', 'decomp': 'decompensation', 'los': 'length-of-stay'}; rng = np.random.default_rng(20261114); TLOS = 0.08920384112744302
def _guard(split):
    if split == 'test':   # Test targets open only through a frozen preregistration's finalize step
        design_dir = os.environ.get('DUCK_FINALIZE') or os.environ.get('EVIDAR_FINALIZE', '')
        m = os.path.join(design_dir, 'MANIFEST.json')
        if not design_dir or not os.path.exists(m) or json.load(open(m)).get('status') != 'FROZEN': raise SystemExit('Test targets are sealed: run via the frozen preregistration finalize.sh')
def load(split, task):
    _guard(split); F = pd.read_parquet(os.path.join(FD, f'{split}_{task}.parquet')); t = pd.read_parquet(D + f'{split}/{TASKDIR[task]}/targets.parquet', columns=['case_key', 'y_true']); t['case_key'] = t.case_key.astype(str)
    y = np.array([int(np.asarray(v).ravel()[0]) for v in t.set_index('case_key').y_true.reindex(F.case_key)]); return F, y
def design(F, ref=None):
    X = F.drop(columns=['case_key', 'subject_id']).copy(); cat = ['admission_type', 'icu_type', 'o2_device_last']
    X = pd.get_dummies(X, columns=cat, dtype=float); num = [c for c in X.columns if X[c].isna().any()]
    for c in num: X[c + '_missing'] = X[c].isna().astype(float)
    if ref is not None: X = X.reindex(columns=ref.columns, fill_value=0.0); X = X.fillna(ref.median())
    else: X = X.fillna(X.median())
    return X
def boot(d, g):
    pats = np.unique(g); by = {p: np.where(g == p)[0] for p in pats}; v = []
    for _ in range(1000): v.append(d[np.concatenate([by[p] for p in rng.choice(pats, len(pats))])].mean() * 100)
    return [round(float(d.mean() * 100), 2), round(float(np.percentile(v, 2.5)), 2), round(float(np.percentile(v, 97.5)), 2)]
def fit_predict(Xtr, ytr, Xte, multi=False):
    sc = StandardScaler().fit(Xtr); m = LogisticRegression(max_iter=4000, C=0.5).fit(sc.transform(Xtr), ytr); return m.predict_proba(sc.transform(Xte))
def same_flips(p, nat_dec, new_dec):
    up, down = int((new_dec & ~nat_dec).sum()), int((~new_dec & nat_dec).sum()); T = nat_dec.copy(); ng = np.where(~nat_dec)[0]; T[ng[np.argsort(-p[ng])[:up]]] = True; ps = np.where(nat_dec)[0]; T[ps[np.argsort(p[ps])[:down]]] = False; return T
def binary(task, split):
    Ftr, ytr = load('train', task); Xtr = design(Ftr)
    if split == 'train':
        F, y = Ftr, ytr; X = Xtr; pf = np.zeros(len(y)); p0 = np.zeros(len(y))
        for tr, te in GroupKFold(5).split(X, groups=F.subject_id):
            pf[te] = fit_predict(X.iloc[tr].to_numpy(float), y[tr], X.iloc[te].to_numpy(float))[:, 1]; p0[te] = fit_predict(X[['native_p']].iloc[tr].to_numpy(float), y[tr], X[['native_p']].iloc[te].to_numpy(float))[:, 1]
    else:
        F, y = load(split, task); X = design(F, Xtr); pf = fit_predict(Xtr.to_numpy(float), ytr, X.to_numpy(float))[:, 1]; p0 = fit_predict(Xtr[['native_p']].to_numpy(float), ytr, X[['native_p']].to_numpy(float))[:, 1]
    g = F.subject_id.to_numpy(); p = F.native_p.to_numpy(); yb = y.astype(bool); N = p >= .5; Fd = pf >= .5; F0 = p0 >= .5; T = same_flips(p, N, Fd); T0 = same_flips(p, N, F0)
    ok = lambda d: (d == yb).astype(float)
    return {'rows': int(len(y)), 'patients': int(len(np.unique(g))), 'events': int(y.sum()), 'native_alarms': int(N.sum()),
            'accuracy': {'N': round(float(ok(N).mean()), 4), 'T_same_flips_as_F': round(float(ok(T).mean()), 4), 'F_state_logistic': round(float(ok(Fd).mean()), 4), 'F0_native_recalibrated': round(float(ok(F0).mean()), 4), 'all_negative': round(float((~yb).mean()), 4)},
            'F_flips_up_down': [int((Fd & ~N).sum()), int((~Fd & N).sum())], 'F_positive_kept': int(Fd.sum()), 'F_precision_of_positives': round(float(yb[Fd].mean()), 3) if Fd.any() else None, 'T_precision_of_positives': round(float(yb[T].mean()), 3) if T.any() else None,
            'per100': {'F-N': boot(ok(Fd) - ok(N), g), 'F-T': boot(ok(Fd) - ok(T), g), 'F-F0': boot(ok(Fd) - ok(F0), g), 'F0-T0': boot(ok(F0) - ok(T0), g)},
            'auroc': {'native': round(float(roc_auc_score(y, p)), 4), 'state_logistic': round(float(roc_auc_score(y, pf)), 4)}}
def los(split):
    Ftr, ytr = load('train', 'los'); Xtr = design(Ftr); ok = lambda b, y: (np.abs(b - y) < 2).astype(float)
    W = np.array([[1.0 if abs(b - k) < 2 else 0.0 for k in range(10)] for b in range(10)])  # W[b,k]: bucket b counts as right when truth k
    def pick(Pr): return (Pr @ W.T).argmax(1)
    strata = lambda F: np.minimum((F.icu_hours.to_numpy() // 24).astype(int), 10)
    def best_const(yy): return int(np.argmax([ok(np.full(len(yy), b), yy).mean() for b in range(10)]))
    if split == 'train':
        F, y = Ftr, ytr; X = Xtr; Pf = np.zeros((len(y), 10)); P0 = np.zeros(len(y), int); P1 = np.zeros(len(y), int)
        for tr, te in GroupKFold(5).split(X, groups=F.subject_id):
            pr = fit_predict(X.iloc[tr].to_numpy(float), y[tr], X.iloc[te].to_numpy(float)); full = np.zeros((len(te), 10)); full[:, np.unique(y[tr])] = pr; Pf[te] = full
            P0[te] = best_const(y[tr]); s_tr, s_te = strata(F.iloc[tr]), strata(F.iloc[te])
            for s in np.unique(s_te): P1[te[s_te == s]] = best_const(y[tr][s_tr == s]) if (s_tr == s).sum() >= 30 else best_const(y[tr])
    else:
        F, y = load(split, 'los'); X = design(F, Xtr); pr = fit_predict(Xtr.to_numpy(float), ytr, X.to_numpy(float)); Pf = np.zeros((len(y), 10)); Pf[:, np.unique(ytr)] = pr
        P0 = np.full(len(y), best_const(ytr)); s_tr, s_te = strata(Ftr), strata(F); P1 = np.array([best_const(ytr[s_tr == s]) if (s_tr == s).sum() >= 30 else best_const(ytr) for s in s_te])
    NP = F[[f'native_p{i}' for i in range(10)]].to_numpy(); dec = NP.argmax(1)
    def down(i):
        b = dec[i]
        if b == 0: return b
        best = max(range(b), key=lambda a: (NP[i, a], a)); return best if NP[i, best] >= TLOS else b
    T = np.array([down(i) for i in range(len(y))]); Fd = pick(Pf); g = F.subject_id.to_numpy()
    return {'rows': int(len(y)), 'patients': int(len(np.unique(g))), 'tolerance_accuracy': {k: round(float(ok(v, y).mean()), 4) for k, v in [('N', dec), ('T_v8_threshold', T), ('P0_one_bucket', P0), ('P1_bucket_per_icu_day', P1), ('F_state_logistic', Fd)]},
            'per100': {'F-N': boot(ok(Fd, y) - ok(dec, y), g), 'F-T': boot(ok(Fd, y) - ok(T, y), g), 'F-P1': boot(ok(Fd, y) - ok(P1, y), g), 'P1-T': boot(ok(P1, y) - ok(T, y), g)}}
if __name__ == '__main__':
    out = {}
    for split in ['train', 'valid']:
        for task in ['ihm', 'decomp']:
            out[f'{task}_{split}'] = binary(task, split); print(task, split, json.dumps(out[f'{task}_{split}']), flush=True)
        out[f'los_{split}'] = los(split); print('los', split, json.dumps(out[f'los_{split}']), flush=True)
    json.dump(out, open(os.path.join(HERE, 'STATE_CEILING.json'), 'w'), indent=1)
