#!/usr/bin/env python3
"""Deadlock census of the structured prognosis tasks (IHM, Decomp, LoS), 2026-11-15. Code only, no LLM, Train + Valid labels only (Test never read).
Question (user, 11-15): do real clinical diagnostic-argument deadlocks exist in the data, beyond the C1-C5 / L2-L6 definitions?
A deadlock here = two present findings whose clinical meanings depend on each other (A's interpretation needs B settled and B's needs A),
taken from standard bedside teaching on confounded markers (catalog below, fixed thresholds, not fitted). For each candidate and task:
  n / share of Trigger-admitted rows; native error rate inside vs outside (enrichment); error direction (false alarm : miss, or too long : too short);
  const = best constant-direction fix inside the point minus ostrich, per 100 points (does the direction condition hold?);
  fit = cross-validated logistic model on all bedside features inside the point minus native, per 100 (can the given evidence identify the direction?).
Output: DEADLOCK_CENSUS_20261115.json (aggregates only)."""
import json, os, sys, warnings
import numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
warnings.filterwarnings('ignore')
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); os.environ['FRAME'] = 'lf'
import llm_judge_v4 as J, scc_points as SP, scc_points_los as SL

def catalog(F):
    f = lambda c, d: F[c].fillna(d)
    sed = f('rass_last', 0) <= -3; vent = f('invasive_ventilation_at_cutoff', 0) == 1; awake_ish = ~sed
    gcs = f('gcs_min_24h', 15); cr = f('creatinine_max_24h', 0); ckd = f('hx_chronic_kidney_disease_or_dialysis', 0) == 1
    liver = (f('hx_cirrhosis_or_severe_liver', 0) == 1); hf = f('hx_heart_failure', 0) == 1; lung = f('hx_chronic_lung_disease', 0) == 1
    imm = f('hx_immunosuppression', 0) == 1; dm = f('hx_diabetes', 0) == 1; dem = f('hx_dementia', 0) == 1
    cancer = (f('hx_metastatic_cancer', 0) == 1) | (f('hx_hematologic_malignancy', 0) == 1)
    lac = f('lactate_max_24h', 0); vaso = f('vasopressor_running_at_cutoff', 0) == 1; mapm = f('map_min_last6h', 80)
    W = {  # name: (rows, 'A meaning depends on B / B meaning depends on A')
        'D01_troponin_kidney': ((f('troponin_t_max_24h', 0) >= .1) & ((cr >= 2) | ckd), 'troponin: myocardial injury or reduced renal clearance / creatinine: intrinsic kidney or low cardiac output'),
        'D02_lactate_liver': ((lac >= 2.5) & (liver | (f('bilirubin_max_24h', 0) >= 3) | (f('inr_max_24h', 0) >= 2)), 'lactate: hypoperfusion or impaired hepatic clearance / liver tests: chronic disease or shock liver'),
        'D03_coma_uremia': ((gcs < 13) & awake_ish & (f('bun_max_24h', 0) >= 80), 'low GCS: structural or uremic / uremia: cause of coma or bystander'),
        'D04_coma_hepatic': ((gcs < 13) & awake_ish & liver & (f('bilirubin_max_24h', 0) >= 3), 'low GCS: hepatic encephalopathy or another cause / liver failure: acute decompensation or chronic'),
        'D05_coma_metabolic': ((gcs < 13) & awake_ish & ((f('sodium_min_24h', 140) < 125) | (f('glucose_max_24h', 100) >= 500)), 'low GCS: metabolic or structural / sodium-glucose derangement: cause or effect'),
        'D06_coma_dementia': ((gcs < 13) & awake_ish & dem, 'low GCS: acute delirium or baseline dementia / dementia: baseline or new decline'),
        'D07_hypercapnia_chronic': ((f('paco2_max_24h', 40) >= 50) & lung, 'PaCO2: acute failure or chronic retention / lung disease: stable or exacerbated'),
        'D08_hypoxemia_chronic': ((f('spo2_min_24h', 99) < 88) & lung & ~vent, 'low SpO2: new failure or baseline / lung disease: stable or exacerbated'),
        'D09_anemia_kidney': ((f('hemoglobin_min_24h', 13) < 8) & ckd, 'anemia: bleeding or chronic kidney disease / kidney: stable or worsening'),
        'D10_platelets_liver': ((f('platelets_min_24h', 250) < 100) & liver, 'thrombocytopenia: sepsis/DIC or hypersplenism / liver: chronic or acute'),
        'D11_inr_liver': ((f('inr_max_24h', 1) >= 2) & liver, 'INR: acute coagulopathy or synthetic baseline / liver: chronic or acute'),
        'D12_glucose_diabetes': ((f('glucose_max_24h', 100) >= 250) & dm, 'hyperglycemia: stress of acute illness or baseline diabetes / diabetes: controlled or decompensated'),
        'D13_sodium_hf': ((f('sodium_min_24h', 140) < 130) & hf, 'hyponatremia: dilutional heart failure or another cause / heart failure: stable or decompensated'),
        'D14_shock_hf': ((mapm < 65) & vaso & hf, 'hypotension on vasopressor: cardiogenic or distributive / heart failure: cause or bystander'),
        'D15_wbc_immuno': (((f('wbc_max_24h', 8) < 4) | (f('wbc_max_24h', 8) > 15)) & imm, 'white count: infection or drug/marrow effect / immunosuppression: masks or causes'),
        'D16_acidosis_mixed': ((f('bicarbonate_min_24h', 24) < 18) & (lac >= 4) & (cr >= 3), 'acidosis: lactic (perfusion) or uremic / both feed the anion gap'),
        'D17_tachy_fever': ((f('hr_max_24h', 80) >= 120) & (f('temp_max_24h', 37) >= 38.5), 'tachycardia: sepsis/shock or fever-driven / fever: infection or inflammation'),
        'D18_hypotension_sedation': ((mapm < 65) & sed, 'hypotension: shock or sedative effect / deep sedation: needed or masking'),
        'D19_cancer_organfail': (cancer & (f('sofa_total_24h', 0) >= 8), 'organ failure: reversible infection or cancer progression / cancer: driving or bystander'),
        'D20_bun_bleed': ((f('bun_max_24h', 0) >= 50) & (f('hemoglobin_min_24h', 13) < 8) & (cr < 2), 'high BUN with normal creatinine: GI blood or prerenal / anemia: bleeding or chronic'),
        'D21_creat_hf': ((f('creatinine_change_vs_previous_day', 0) >= .3) & hf, 'creatinine rise: cardiorenal or another acute kidney injury / heart failure: cause or bystander'),
        'D22_potassium_kidney': ((f('potassium_max_24h', 4) >= 6) & ((cr >= 2) | ckd), 'hyperkalemia: acute kidney failure or chronic / kidney: acute or chronic'),
    }
    return {k: v[0].to_numpy().astype(bool) for k, v in W.items()}, {k: v[1] for k, v in W.items()}

def labels(split, task, F):
    t = pd.read_parquet(J.D + f'{split}/{J.TASKDIR[task]}/population_targets.parquet', columns=['case_key', 'y_true']); t['case_key'] = t.case_key.astype(str)
    return np.array([int(np.asarray(v).ravel()[0]) for v in t.set_index('case_key').y_true.reindex(F.case_key)])

NUM_DROP = {'case_key', 'subject_id', 'admission_type', 'icu_type', 'o2_device_last'}
def fit_gain(F, y, m, task, nat_ok):
    """5-fold patient-grouped logistic model inside the point; per 100 points minus native. LoS: predicted bucket from multinomial."""
    if m.sum() < 150: return None
    X = F.loc[m, [c for c in F.columns if c not in NUM_DROP and F[c].dtype != object]].to_numpy(float); yy = y[m]; g = F.subject_id.to_numpy()[m]
    if len(np.unique(yy)) < 2: return None
    pred = np.zeros(len(yy)); folds = GroupKFold(5)
    for tr, te in folds.split(X, yy, g):
        if len(np.unique(yy[tr])) < 2: pred[te] = yy[tr][0]; continue
        mdl = make_pipeline(SimpleImputer(strategy='median'), StandardScaler(), LogisticRegression(max_iter=400, C=.5)).fit(X[tr], yy[tr]); pred[te] = mdl.predict(X[te])
    ok = (np.abs(pred - yy) < 2) if task == 'los' else (pred == yy)
    return round(100 * (ok.mean() - nat_ok[m].mean()), 2)

def census(task, split):
    F = J.load(split, task); y = labels(split, task, F)
    if task == 'los':
        nat = F[[f'native_p{i}' for i in range(10)]].to_numpy().argmax(1); nat_ok = np.abs(nat - y) < 2; long_err = (nat - y) >= 2; short_err = (y - nat) >= 2
    else:
        nat = F.native_p.to_numpy() >= .5; nat_ok = nat == y.astype(bool); long_err = nat & ~y.astype(bool); short_err = ~nat & y.astype(bool)   # long = false alarm, short = miss
    if task == 'los': F['tracheostomy'] = (F.o2_device_last == 'tracheostomy').astype(int)
    pts, warrant = catalog(F)
    old = SL.cycles(F).drop(columns=['L1_weaning']) if task == 'los' else SP.cycles(F, task)
    for c in old.columns: pts['OLD_' + c] = old[c].to_numpy().astype(bool)
    out = {}
    for k, m in pts.items():
        n = int(m.sum())
        if n < 20: out[k] = {'n': n}; continue
        er_in, er_out = 1 - nat_ok[m].mean(), 1 - nat_ok[~m].mean()
        if task == 'los':   # best constant shift of the native bucket inside the point
            gains = {s: (np.abs(np.clip(nat[m] + s, 0, 9) - y[m]) < 2).mean() - nat_ok[m].mean() for s in (-2, -1, 1, 2)}; best = max(gains, key=gains.get); const = (best, round(100 * gains[best], 2))
        else:               # flip every native alarm inside the point to no-alarm, or every no-alarm to alarm, whichever is better
            fa = ((~nat[m]) == y[m].astype(bool)).astype(float); g_down = (np.where(nat[m], ~nat[m], nat[m]) == y[m].astype(bool)).mean() - nat_ok[m].mean(); g_up = (np.where(~nat[m], True, nat[m]) == y[m].astype(bool)).mean() - nat_ok[m].mean()
            const = ('alarm->none', round(100 * g_down, 2)) if g_down >= g_up else ('none->alarm', round(100 * g_up, 2))
        out[k] = {'n': n, 'share': round(n / len(F), 4), 'native_err_in': round(er_in, 3), 'native_err_out': round(er_out, 3), 'enrich': round(er_in / max(er_out, 1e-9), 2),
                  'dir_long_or_FA:short_or_miss': [int(long_err[m].sum()), int(short_err[m].sum())], 'const_best_minus_ostrich_per100': const, 'fit_minus_native_per100': fit_gain(F, y, m, task, nat_ok)}
    return {'rows': len(F), 'native_err_all': round(1 - nat_ok.mean(), 3), 'points': out}, warrant

if __name__ == '__main__':
    res = {'note': __doc__.split('\n')[0], 'splits': ['train', 'valid'], 'test_read': False}; W = None
    for task in ('ihm', 'decomp', 'los'):
        for split in ('train', 'valid'):
            r, W = census(task, split); res[f'{task}_{split}'] = r; print(task, split, r['rows'], flush=True)
    res['warrants'] = W
    json.dump(res, open(os.path.join(HERE, 'DEADLOCK_CENSUS_20261115.json'), 'w'), indent=1, ensure_ascii=False)
