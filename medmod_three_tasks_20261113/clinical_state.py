#!/usr/bin/env python3
"""Evidence specification of the prognosis harness, executed as code: the bedside state a clinician reads at the prediction time.
No target file is opened here. Rows: IHM all cases (48 h); decompensation and length of stay at 12-hour marks from ICU hour 24.
Every value is recorded (stored) before the row's evidence cutoff. Admissible classes (user decisions 2026-11-12/13):
  before admission  age, sex, admission type, hospital hours before ICU, ICU type, chronic conditions coded in EARLIER admissions
  measurements      vital signs, GCS (intubated verbal estimated from eye and motor, Meredith 1998), RASS, pupils, labs, urine
  treatments        vasopressors, invasive / non-invasive ventilation, renal replacement, oxygen device and FiO2/PEEP (not a judgment about the target)
Excluded: code status, care orders and plans, nursing discharge-readiness items, anything recorded after the cutoff.
Usage: clinical_state.py SPLIT TASK  ->  _private/state_features/SPLIT_TASK.parquet"""
import os, sys
import numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); import sofa as S
D = os.environ.get('DUCK_DATA', os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'data')) + '/'; ST = os.path.join(HERE, '_private', os.environ.get('STATE_NAME', 'state')) + '/'; us = S.us
OUT = os.path.join(HERE, '_private', os.environ.get('FEAT_NAME', 'state_features')); os.makedirs(OUT, mode=0o700, exist_ok=True)
# Row rule. Default 'grid12' = the 11-14 morning frame (Trigger-admitted rows, 12-hour marks from hour 24; kept only to reproduce v3/v4).
# 'hash' = Ledger-first frame (11-14 night): STATE_SOURCE=population.parquet, every eligible row, no hour exclusion, uniform row
# sample u < ROW_RATE with u = sha256('ledger-first-20261114|case_key'); a sidecar keeps stay, Trigger score, admitted flag and u.
ROW_RULE = os.environ.get('ROW_RULE', 'grid12'); ROW_RATE = float(os.environ.get('ROW_RATE', '1')); SOURCE = os.environ.get('STATE_SOURCE', 'cases.parquet')
TASKDIR = {'ihm': 'in-hospital-mortality', 'decomp': 'decompensation', 'los': 'length-of-stay', 'rad': 'radiology'}
CHRONIC = {  # ICD-10 prefixes, ICD-9 prefixes (Charlson / APACHE II chronic health classes)
    'metastatic_cancer': (('C77', 'C78', 'C79', 'C80'), ('196', '197', '198', '199')),
    'hematologic_malignancy': (tuple('C%d' % i for i in range(81, 97)), tuple(str(i) for i in range(200, 209))),
    'cirrhosis_or_severe_liver': (('K703', 'K704', 'K717', 'K72', 'K74', 'K766', 'I85'), ('5712', '5715', '5716', '4560', '4561', '4562', '5722', '5723', '5724')),
    'chronic_kidney_disease_or_dialysis': (('N18', 'Z992', 'Z49'), ('585', 'V451', 'V56')),
    'heart_failure': (('I50', 'I110', 'I130', 'I132'), ('428', '40201', '40211', '40291', '40401', '40403', '40411', '40413', '40491', '40493')),
    'chronic_lung_disease': (('J44', 'J43', 'J84', 'J961', 'Z9981'), ('491', '492', '496', '515', '5168', '51883', 'V4611')),
    'immunosuppression': (('B20', 'Z94', 'D80', 'D81', 'D82', 'D83', 'D84', 'Z7952'), ('042', 'V42', '279')),
    'dementia': (('F01', 'F02', 'F03', 'G30'), ('290', '3310')),
    'diabetes': (('E10', 'E11', 'E13'), ('250',)),
}
LABS = {'lactate': 50813, 'ph': 50820, 'paco2': 50818, 'bicarbonate': 50882, 'creatinine': 50912, 'bun': 51006, 'potassium': 50971, 'sodium': 50983,
        'glucose': 50931, 'wbc': 51301, 'hemoglobin': 51222, 'platelets': 51265, 'bilirubin': 50885, 'inr': 51237, 'albumin': 50862, 'troponin_t': 51003, 'anion_gap': 50868}
WORST = {'lactate': 'max', 'ph': 'min', 'paco2': 'max', 'bicarbonate': 'min', 'creatinine': 'max', 'bun': 'max', 'potassium': 'max', 'sodium': 'min',
         'glucose': 'max', 'wbc': 'max', 'hemoglobin': 'min', 'platelets': 'min', 'bilirubin': 'max', 'inr': 'max', 'albumin': 'min', 'troponin_t': 'max', 'anion_gap': 'max'}
def rows(split, task):
    cols = ['case_key', 'subject_id', 'hadm_id', 'stay_id', 'intime', 'evidence_cutoff_time', 'evidence_cutoff_hours', 'native_probabilities']
    if ROW_RULE == 'hash':
        import hashlib
        c = pd.read_parquet(D + f'{split}/{TASKDIR[task]}/{SOURCE}', columns=cols + ['trigger_score', 'admitted'])
        c['u'] = [int(hashlib.sha256(f'ledger-first-20261114|{k}'.encode()).hexdigest()[:12], 16) / 16 ** 12 for k in c.case_key.astype(str)]; c = c[c.u < ROW_RATE]
        m = c[['case_key', 'subject_id', 'stay_id', 'evidence_cutoff_hours', 'trigger_score', 'admitted', 'u']].copy(); m['case_key'] = m.case_key.astype(str); m['rate'] = ROW_RATE
        f = os.path.join(OUT, f'{split}_{task}_meta.parquet'); m.to_parquet(f); os.chmod(f, 0o600); c = c[cols]
    else:
        c = pd.read_parquet(D + f'{split}/{TASKDIR[task]}/cases.parquet', columns=cols)
        if task in ('decomp', 'los'):
            h = c.evidence_cutoff_hours.astype(float); c = c[(h >= 24) & (np.round(h) % 12 == 0)]
    c = c.reset_index(drop=True); c['r'] = np.arange(len(c)); c['case_key'] = c.case_key.astype(str)
    c['t0'] = us(c.intime); c['cut'] = us(c.evidence_cutoff_time); c['icu_hours'] = c.evidence_cutoff_hours.astype(float)
    for k in ['subject_id', 'stay_id']: c[k] = c[k].astype('int64')
    return c
def window_join(df, keys, on, tcol, avail, lo_h, chunk=3000):
    """Rows of df (per key) with tcol in [cut - lo_h, cut) and recorded (avail) by cut; returns joined frame with r."""
    parts = []
    for s in range(0, len(keys), chunk):
        k = keys.iloc[s:s + chunk]; j = df.merge(k[['r', on, 'cut']], on=on)
        j = j[(j[tcol] >= j.cut - pd.Timedelta(hours=lo_h)) & (j[tcol] < j.cut) & (j[avail] <= j.cut)]; parts.append(j)
    return pd.concat(parts) if parts else df.iloc[:0]
def build(split, task):
    c = rows(split, task); n = len(c); F = pd.DataFrame({'case_key': c.case_key, 'subject_id': c.subject_id, 'icu_hours': c.icu_hours})
    P = np.stack([np.asarray(v, float).ravel() for v in c.native_probabilities])
    if task in ('los', 'rad'):
        for i in range(P.shape[1]): F[f'native_p{i}'] = P[:, i]
    else: F['native_p'] = P[:, 0]
    # before admission
    pat = pd.read_parquet(ST + 'patients.parquet').set_index('subject_id'); adm = pd.read_parquet(ST + 'admissions.parquet'); adm['admittime'] = us(adm.admittime); adm['dischtime'] = us(adm.dischtime)
    icu = pd.read_parquet(ST + 'icustays.parquet').set_index('stay_id'); hadm = c.stay_id.map(icu.hadm_id); cur = adm.set_index('hadm_id')
    F['age'] = (c.subject_id.map(pat.anchor_age) + c.t0.dt.year - c.subject_id.map(pat.anchor_year)).to_numpy(); F['female'] = (c.subject_id.map(pat.gender) == 'F').astype(int).to_numpy()
    F['admission_type'] = hadm.map(cur.admission_type).fillna('unknown').to_numpy(); F['icu_type'] = c.stay_id.map(icu.first_careunit).fillna('unknown').to_numpy()
    at = hadm.map(cur.admittime); F['hospital_hours_before_icu'] = ((c.t0 - at).dt.total_seconds() / 3600).clip(lower=0).to_numpy()
    dx = pd.read_parquet(ST + 'diagnoses.parquet'); dx['icd_code'] = dx.icd_code.astype(str).str.replace('.', '', regex=False)
    prior = c[['r', 'subject_id']].assign(at=at.to_numpy()).merge(adm[['subject_id', 'hadm_id', 'dischtime']], on='subject_id'); prior = prior[prior.dischtime < prior['at']]
    F['prior_admissions'] = prior.groupby('r').size().reindex(c.r).fillna(0).astype(int).to_numpy()
    pd_ = prior[['r', 'hadm_id']].merge(dx, on='hadm_id')
    for name, (p10, p9) in CHRONIC.items():
        m = ((pd_.icd_version == 10) & pd_.icd_code.str.startswith(p10)) | ((pd_.icd_version == 9) & pd_.icd_code.str.startswith(p9))
        F['hx_' + name] = c.r.isin(pd_.r[m]).astype(int).to_numpy()
    # chart: vitals, neuro, respiratory
    ch = pd.read_parquet(ST + 'chart.parquet', columns=['stay_id', 'itemid', 'charttime', 'storetime', 'valuenum', 'value']); ch['t'] = us(ch.charttime); ch['ts'] = np.maximum(ch.t, us(ch.storetime).fillna(ch.t))
    keys = c[['r', 'stay_id', 'subject_id', 'cut']]
    J = window_join(ch, keys, 'stay_id', 't', 'ts', 24); J['recent'] = J.t >= J.cut - pd.Timedelta(hours=6)
    def agg(items, fn, lo=None, hi=None, recent=None, name=None):
        x = J[J.itemid.isin(items) & J.valuenum.notna()]
        if lo is not None: x = x[(x.valuenum > lo) & (x.valuenum < hi)]
        if recent is not None: x = x[x.recent == recent]
        return x.groupby('r').valuenum.agg(fn).reindex(c.r).to_numpy()
    F['hr_max_24h'] = agg([220045], 'max', 20, 250); F['hr_last'] = J[J.itemid == 220045].sort_values('t').groupby('r').valuenum.last().reindex(c.r).to_numpy()
    F['map_min_last6h'] = agg([220052, 220181], 'min', 20, 200, True); F['map_min_6_24h'] = agg([220052, 220181], 'min', 20, 200, False)
    F['sbp_min_24h'] = agg([220050, 220179], 'min', 30, 260); F['rr_max_24h'] = agg([220210, 224690], 'max', 2, 70); F['spo2_min_24h'] = agg([220277], 'min', 40, 101)
    tf = J[J.itemid == 223761].assign(valuenum=lambda d: (d.valuenum - 32) / 1.8); tc = J[J.itemid == 223762]; tt = pd.concat([tf, tc]); tt = tt[(tt.valuenum > 30) & (tt.valuenum < 44)]
    F['temp_max_24h'] = tt.groupby('r').valuenum.max().reindex(c.r).to_numpy(); F['temp_min_24h'] = tt.groupby('r').valuenum.min().reindex(c.r).to_numpy()
    fi = J[J.itemid == 223835].copy(); fi.loc[fi.valuenum <= 1, 'valuenum'] *= 100; F['fio2_max_24h'] = fi[(fi.valuenum >= 21) & (fi.valuenum <= 100)].groupby('r').valuenum.max().reindex(c.r).to_numpy()
    F['peep_max_24h'] = agg([220339, 224700], 'max', -1, 40)
    dev = J[J.itemid == 226732].sort_values('t').groupby('r').value.last().reindex(c.r).fillna('').astype(str).str.lower()
    F['o2_device_last'] = np.select([dev.str.contains('endotracheal|ett'), dev.str.contains('trach'), dev.str.contains('bipap|cpap|non-invasive|nippv'), dev.str.contains('high flow'), dev.str.contains('mask|non-rebreather|venti|face tent|aerosol'), dev.str.contains('cannula'), dev.str.contains('none|room air')],
                                    ['endotracheal tube', 'tracheostomy', 'non-invasive ventilation', 'high-flow oxygen', 'face mask', 'nasal cannula', 'room air'], 'not charted')
    g = J[J.itemid.isin([220739, 223900, 223901])]; ett = g[g.itemid == 223900].assign(e=lambda d: d.value.astype(str).str.contains('ETT')).groupby(['r', 't']).e.any()
    w = g.pivot_table(index=['r', 't'], columns='itemid', values='valuenum', aggfunc='min').dropna(subset=[220739, 223901])
    if len(w):
        w['ett'] = ett.reindex(w.index).fillna(False).astype(bool).to_numpy(); vest = (-0.3756 + 0.5713 * w[223901] + 0.4233 * w[220739]).clip(1, 5)
        w['v'] = np.where(w.ett, vest, w.get(223900, np.nan)); w = w.dropna(subset=['v']); w['gcs'] = w[220739] + w[223901] + w.v
        gg = w.groupby(level='r'); F['gcs_min_24h'] = gg.gcs.min().reindex(c.r).round(1).to_numpy(); F['gcs_motor_min_24h'] = gg[223901].min().reindex(c.r).to_numpy()
        F['gcs_last'] = gg.gcs.last().reindex(c.r).round(1).to_numpy(); F['intubated_verbal_24h'] = gg.ett.any().reindex(c.r).fillna(False).astype(int).to_numpy()
    else:
        for k in ['gcs_min_24h', 'gcs_motor_min_24h', 'gcs_last', 'intubated_verbal_24h']: F[k] = np.nan
    ra = J[J.itemid == 228096].copy(); ra['v'] = pd.to_numeric(ra.value.astype(str).str.extract(r'([+-]?\d)')[0], errors='coerce'); ra = ra.dropna(subset=['v'])
    F['rass_last'] = ra.sort_values('t').groupby('r').v.last().reindex(c.r).to_numpy(); F['rass_min_24h'] = ra.groupby('r').v.min().reindex(c.r).to_numpy()
    pu = J[J.itemid.isin([227121, 227288])]; F['pupil_nonreactive_24h'] = c.r.isin(pu.r[pu.value.astype(str).str.lower().str.contains('non')]).astype(int).to_numpy()
    F['pupil_charted_24h'] = c.r.isin(pu.r).astype(int).to_numpy()
    # labs (worst in last 24 h, and creatinine/lactate change versus the earlier 24 h)
    L = pd.read_parquet(ST + 'labs.parquet', columns=['subject_id', 'itemid', 'charttime', 'storetime', 'valuenum', 'value']); L = L[L.itemid.isin(LABS.values())].copy()
    L['t'] = us(L.charttime); L['ts'] = us(L.storetime).fillna(L.t); L['v'] = L.valuenum.where(L.valuenum.notna(), pd.to_numeric(L.value.astype(str).str.replace(r'[<>=]', '', regex=True), errors='coerce')); L = L.dropna(subset=['v'])
    JL = window_join(L, keys, 'subject_id', 't', 'ts', 48); JL['last24'] = JL.t >= JL.cut - pd.Timedelta(hours=24)
    for name, it in LABS.items():
        x = JL[(JL.itemid == it) & JL.last24]; F[f'{name}_{WORST[name]}_24h'] = x.groupby('r').v.agg(WORST[name]).reindex(c.r).to_numpy()
    for name in ['creatinine', 'lactate']:
        x = JL[JL.itemid == LABS[name]].sort_values('t'); prev = x[~x.last24].groupby('r').v.last(); now = x[x.last24].groupby('r').v.last()
        F[f'{name}_change_vs_previous_day'] = (now - prev).reindex(c.r).to_numpy()
    # treatments, SOFA (with the intubated-verbal correction) and urine, last 24 h and the 24 h before
    R = S.Records(P=ST); kk = c[['r', 'subject_id', 'stay_id']]
    cut = c.cut.to_numpy(); a = R.window(kk, (c.cut - pd.Timedelta(hours=24)).to_numpy(), cut, cut); b = R.window(kk, np.maximum((c.cut - pd.Timedelta(hours=48)).to_numpy(), c.t0.to_numpy()), (c.cut - pd.Timedelta(hours=24)).to_numpy(), cut)
    gcs = pd.Series(F.gcs_min_24h.to_numpy(), index=c.r); cns = pd.Series(np.select([gcs < 6, gcs < 10, gcs < 13, gcs < 15], [4, 3, 2, 1], 0), index=c.r).where(gcs.notna(), 0)
    a['cns'] = cns.reindex(a.index).to_numpy(); a['total'] = a[['resp', 'coag', 'liver', 'cv', 'cns', 'renal']].sum(axis=1)
    for k in ['resp', 'coag', 'liver', 'cv', 'cns', 'renal', 'total']: F[f'sofa_{k}_24h'] = a[k].reindex(c.r).to_numpy()
    F['sofa_total_previous_24h'] = np.where(c.icu_hours.to_numpy() >= 36, b.total.reindex(c.r).to_numpy(), np.nan)
    I = R.inp.merge(kk[['r', 'stay_id']].assign(cut=cut), on='stay_id'); I = I[(I.s < I.cut) & (I.e > I.cut - pd.Timedelta(hours=24)) & (I.rate > 0)]
    F['vasopressor_agents_24h'] = I.groupby('r').itemid.nunique().reindex(c.r).fillna(0).astype(int).to_numpy()
    F['norepinephrine_max_mcg_kg_min_24h'] = I[I.itemid == 221906].groupby('r').rate.max().reindex(c.r).fillna(0).round(3).to_numpy()
    F['vasopressor_running_at_cutoff'] = c.r.isin(I.r[I.e >= I.cut]).astype(int).to_numpy()
    Q = pd.read_parquet(ST + 'procedureevents.parquet'); Q['s'] = us(Q.starttime); Q['e'] = us(Q.endtime); Q = Q.merge(kk[['r', 'stay_id']].assign(cut=cut), on='stay_id'); Q = Q[(Q.s < Q.cut) & (Q.e > Q.cut - pd.Timedelta(hours=24))]
    F['invasive_ventilation_24h'] = c.r.isin(Q.r[Q.itemid == 225792]).astype(int).to_numpy(); F['invasive_ventilation_at_cutoff'] = c.r.isin(Q.r[(Q.itemid == 225792) & (Q.e >= Q.cut)]).astype(int).to_numpy()
    F['noninvasive_ventilation_24h'] = c.r.isin(Q.r[Q.itemid == 225794]).astype(int).to_numpy(); F['renal_replacement_24h'] = c.r.isin(Q.r[Q.itemid.isin([225802, 225803, 225805, 225809, 225441, 225436])]).astype(int).to_numpy()
    U = R.uo.merge(kk[['r', 'stay_id']].assign(cut=cut), on='stay_id'); U = U[(U.t >= U.cut - pd.Timedelta(hours=24)) & (U.t < U.cut)]
    F['urine_ml_24h'] = U.groupby('r').v.sum().reindex(c.r).to_numpy(); F.loc[~c.r.isin(U.r).to_numpy(), 'urine_ml_24h'] = np.nan
    f = os.path.join(OUT, f'{split}_{task}.parquet'); F.to_parquet(f); os.chmod(f, 0o600); print(split, task, F.shape, flush=True); return F
if __name__ == '__main__':
    build(sys.argv[1], sys.argv[2])
