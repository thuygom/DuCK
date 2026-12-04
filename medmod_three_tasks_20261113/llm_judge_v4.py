#!/usr/bin/env python3
"""LLM judgment v4 (= v3 with the experience channel fixed: 50 neighbours, their outcomes summarised first, reference-class reasoning) for the prognosis tasks (IHM, decompensation, length of stay). One principle: give the judge what a clinician has.
  evidence    the bedside state from the harness's evidence specification (clinical_state.py), written by organ system
  knowledge   how heavy each finding is, from published severity scores and outcome literature (no Train-fitted weights)
  experience  the 20 most similar earlier Train patients (other patients; other folds when the row itself is Train) with their real outcome
The native model's output is one opinion; its reliability in this population is visible in the neighbours (each shows it).
Similarity uses a fixed list of clinically named variables, standardised on Train; no label-fitted weights.
Only Train labels are read (neighbours' outcomes). Rows: SPLIT (train dev sample | valid | test), cached per row.
Usage: llm_judge_v3.py TASK SPLIT [N_ROWS]   (Qwen3.8-27B atdev, thinking off, temperature 0, JSON schema)"""
import hashlib, json, os, sys, time
from concurrent.futures import ThreadPoolExecutor
import numpy as np, pandas as pd
from sklearn.model_selection import GroupKFold
from urllib.request import Request, urlopen
HERE = os.path.dirname(os.path.abspath(__file__))
# FRAME=lf (2026-11-14 night): Ledger-first frame. Every eligible row gets a Ledger band (ledger_first.py); Trigger stays the gate; the judged rows are
# the band-stratified sample of Trigger-admitted rows (ledger_first_sample.py), all bands 0-100 %. Neighbour pool = Trigger-admitted Train rows of the frame.
FRAME = os.environ.get('FRAME', ''); FD = os.path.join(HERE, '_private', 'state_features_pop' if FRAME == 'lf' else 'state_features'); D = os.environ.get('DUCK_DATA', os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'data')) + '/'
TASKDIR = {'ihm': 'in-hospital-mortality', 'decomp': 'decompensation', 'los': 'length-of-stay'}; CFG = json.loads(open(os.environ.get('DUCK_LLM_CONFIG', os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'llm_config.json'))).read())
BUCKETS = ['<1 day', '1-2 days', '2-3 days', '3-4 days', '4-5 days', '5-6 days', '6-7 days', '7-8 days', '8-14 days', '>14 days']
VERSION = 'v4'; K_NB = 50
READY_FREE = os.environ.get('LOS_READY_FREE') == '1'   # LoS sensitivity: drop the measurements/treatments that overlap the excluded readiness clause
if READY_FREE: VERSION = 'v4rf'
KNOW_ONLY = os.environ.get('KNOWLEDGE_ONLY') == '1'   # contribution split: evidence + knowledge, no experience (no neighbours)
if KNOW_ONLY: VERSION = VERSION + 'k'
if FRAME == 'lf': VERSION = VERSION + 'lf'
def sample_keys(split, task): return set(pd.read_parquet(os.path.join(HERE, '_private', 'ledger_first_sample', f'{split}_{task}.parquet')).case_key)
KEY_MORT = ['native_p', 'age', 'sofa_total_24h', 'sofa_total_previous_24h', 'gcs_min_24h', 'lactate_max_24h', 'vasopressor_agents_24h', 'invasive_ventilation_24h', 'creatinine_max_24h', 'bicarbonate_min_24h', 'hx_metastatic_cancer', 'hx_hematologic_malignancy']
KEY_LOS = ['icu_hours', 'native_exp', 'invasive_ventilation_at_cutoff', 'vasopressor_running_at_cutoff', 'renal_replacement_24h', 'gcs_min_24h', 'rass_last', 'sofa_total_24h', 'sofa_total_previous_24h', 'fio2_max_24h', 'age', 'tracheostomy']
if READY_FREE: KEY_LOS = ['icu_hours', 'native_exp', 'vasopressor_running_at_cutoff', 'renal_replacement_24h', 'sofa_rf_24h', 'bun_max_24h', 'age', 'lactate_max_24h', 'creatinine_max_24h', 'bilirubin_max_24h', 'platelets_min_24h', 'hx_heart_failure']
def load(split, task):
    F = pd.read_parquet(os.path.join(FD, f'{split}_{task}.parquet'))
    if FRAME == 'lf':
        if split == 'train': F = F[pd.read_parquet(os.path.join(FD, f'{split}_{task}_meta.parquet')).admitted.to_numpy().astype(bool)].reset_index(drop=True)
        else: F = F[F.case_key.isin(sample_keys(split, task))].reset_index(drop=True)
    if task == 'los':
        NP = F[[f'native_p{i}' for i in range(10)]].to_numpy(); F['native_exp'] = NP @ np.arange(10); F['native_argmax'] = NP.argmax(1); F['tracheostomy'] = (F.o2_device_last == 'tracheostomy').astype(int)
    if task == 'los' and READY_FREE:
        F['sofa_rf_24h'] = F[['sofa_coag_24h', 'sofa_liver_24h', 'sofa_cv_24h', 'sofa_renal_24h']].sum(axis=1)
    return F
def train_labels(task):
    F = load('train', task); t = pd.read_parquet(D + f'train/{TASKDIR[task]}/' + ('population_targets.parquet' if FRAME == 'lf' else 'targets.parquet'), columns=['case_key', 'y_true']); t['case_key'] = t.case_key.astype(str)
    return F, np.array([int(np.asarray(v).ravel()[0]) for v in t.set_index('case_key').y_true.reindex(F.case_key)])
# ---------- evidence, written by organ system ----------
def v(x, fmt='%.1f', unit=''):
    return 'not measured' if x is None or (isinstance(x, float) and np.isnan(x)) else (fmt % x) + unit
HX = {'hx_metastatic_cancer': 'metastatic cancer', 'hx_hematologic_malignancy': 'hematologic malignancy', 'hx_cirrhosis_or_severe_liver': 'cirrhosis / severe liver disease', 'hx_chronic_kidney_disease_or_dialysis': 'chronic kidney disease or dialysis',
      'hx_heart_failure': 'heart failure', 'hx_chronic_lung_disease': 'chronic lung disease', 'hx_immunosuppression': 'immunosuppression (HIV, transplant, immunodeficiency)', 'hx_dementia': 'dementia', 'hx_diabetes': 'diabetes'}
def evidence(r, task):
    hx = [t for k, t in HX.items() if r[k] == 1]; sex = 'woman' if r.female == 1 else 'man'
    s = [f"{int(r.age)}-year-old {sex}; admission type: {r.admission_type}; ICU: {r.icu_type}; {r.hospital_hours_before_icu:.0f} h in hospital before ICU; now {r.icu_hours:.0f} h after ICU admission.",
         f"Before this admission: {int(r.prior_admissions)} earlier admissions; chronic conditions coded in earlier admissions: {', '.join(hx) if hx else 'none coded' if r.prior_admissions > 0 else 'no earlier admission on record'}.",
         f"Neurology (last 24 h): lowest GCS {v(r.gcs_min_24h)} (latest {v(r.gcs_last)}; lowest motor {v(r.gcs_motor_min_24h, '%.0f')}); {'intubated - verbal part estimated from eye and motor' if r.intubated_verbal_24h == 1 else 'not intubated'}; RASS latest {v(r.rass_last, '%+.0f')}, lowest {v(r.rass_min_24h, '%+.0f')}; pupils: {'non-reactive recorded' if r.pupil_nonreactive_24h == 1 else 'reactive' if r.pupil_charted_24h == 1 else 'not charted'}.",
         f"Circulation: lowest MAP {v(r.map_min_last6h, '%.0f')} mmHg in the last 6 h, {v(r.map_min_6_24h, '%.0f')} in the 18 h before; lowest systolic {v(r.sbp_min_24h, '%.0f')}; heart rate max {v(r.hr_max_24h, '%.0f')}, latest {v(r.hr_last, '%.0f')}; vasopressor agents in 24 h: {int(r.vasopressor_agents_24h)} (norepinephrine max {r.norepinephrine_max_mcg_kg_min_24h:.2f} mcg/kg/min; {'still running' if r.vasopressor_running_at_cutoff == 1 else 'not running now'}).",
         f"Respiration: {'invasive ventilation running now' if r.invasive_ventilation_at_cutoff == 1 else 'invasive ventilation in the last 24 h, not now' if r.invasive_ventilation_24h == 1 else 'no invasive ventilation'}{'; non-invasive ventilation' if r.noninvasive_ventilation_24h == 1 else ''}; oxygen device: {r.o2_device_last}; FiO2 max {v(r.fio2_max_24h, '%.0f', '%')}; PEEP max {v(r.peep_max_24h, '%.0f')}; SpO2 min {v(r.spo2_min_24h, '%.0f', '%')}; respiratory rate max {v(r.rr_max_24h, '%.0f')}.",
         f"Kidney: creatinine max {v(r.creatinine_max_24h, '%.1f')} mg/dL (change vs previous day {v(r.creatinine_change_vs_previous_day, '%+.1f')}); BUN {v(r.bun_max_24h, '%.0f')}; urine {v(r.urine_ml_24h, '%.0f', ' mL')} in 24 h; renal replacement: {'yes' if r.renal_replacement_24h == 1 else 'no'}.",
         f"Metabolic: lactate max {v(r.lactate_max_24h)} mmol/L (change {v(r.lactate_change_vs_previous_day, '%+.1f')}); pH min {v(r.ph_min_24h, '%.2f')}; PaCO2 max {v(r.paco2_max_24h, '%.0f')}; bicarbonate min {v(r.bicarbonate_min_24h, '%.0f')}; anion gap {v(r.anion_gap_max_24h, '%.0f')}; potassium max {v(r.potassium_max_24h)}; sodium min {v(r.sodium_min_24h, '%.0f')}; glucose max {v(r.glucose_max_24h, '%.0f')}; temperature {v(r.temp_min_24h)}-{v(r.temp_max_24h)} C.",
         f"Blood, liver, heart: WBC max {v(r.wbc_max_24h)}; hemoglobin min {v(r.hemoglobin_min_24h)}; platelets min {v(r.platelets_min_24h, '%.0f')}; INR max {v(r.inr_max_24h)}; bilirubin max {v(r.bilirubin_max_24h)}; albumin min {v(r.albumin_min_24h)}; troponin T max {v(r.troponin_t_max_24h, '%.2f')}.",
         f"SOFA last 24 h: {int(r.sofa_total_24h)} (respiratory {int(r.sofa_resp_24h)}, coagulation {int(r.sofa_coag_24h)}, liver {int(r.sofa_liver_24h)}, cardiovascular {int(r.sofa_cv_24h)}, CNS {int(r.sofa_cns_24h)}, renal {int(r.sofa_renal_24h)}); previous 24 h: {v(r.sofa_total_previous_24h, '%.0f')}."]
    if task == 'los' and READY_FREE:
        s = [x for x in s if not x.startswith(('Neurology', 'Respiration', 'SOFA'))] + [f"SOFA last 24 h without the respiratory and CNS parts: {int(r.sofa_rf_24h)} (coagulation {int(r.sofa_coag_24h)}, liver {int(r.sofa_liver_24h)}, cardiovascular {int(r.sofa_cv_24h)}, renal {int(r.sofa_renal_24h)})."]
    if task == 'los':
        s.append('Native model (read bedside vital signs only), remaining-ICU-stay distribution: ' + ', '.join(f'{b} {r[f"native_p{i}"]:.2f}' for i, b in enumerate(BUCKETS)) + '.')
    else:
        s.append(f"Native model (read bedside vital signs only): probability of {'death within 24 h' if task == 'decomp' else 'death in hospital'} = {r.native_p:.2f}.")
    return '\n'.join(s)
def brief(r, task):
    b = f"age {int(r.age)}, {r.icu_hours:.0f} h in ICU, SOFA {int(r.sofa_total_24h)} (prev {v(r.sofa_total_previous_24h, '%.0f')}), GCS min {v(r.gcs_min_24h, '%.0f')}, lactate {v(r.lactate_max_24h)}, pressors {int(r.vasopressor_agents_24h)} (NE {r.norepinephrine_max_mcg_kg_min_24h:.2f}), {'vent now' if r.invasive_ventilation_at_cutoff == 1 else 'vent <24h' if r.invasive_ventilation_24h == 1 else 'no vent'}, RRT {'yes' if r.renal_replacement_24h == 1 else 'no'}, creat {v(r.creatinine_max_24h)}, HCO3 {v(r.bicarbonate_min_24h, '%.0f')}"
    hx = [t.split(' (')[0] for k, t in HX.items() if r[k] == 1 and k in ('hx_metastatic_cancer', 'hx_hematologic_malignancy', 'hx_cirrhosis_or_severe_liver', 'hx_heart_failure', 'hx_chronic_kidney_disease_or_dialysis')]
    b += f", history: {', '.join(hx) if hx else 'none'}, admission {r.admission_type}"
    if task == 'los' and READY_FREE:
        b = f"age {int(r.age)}, {r.icu_hours:.0f} h in ICU, SOFA without resp/CNS {int(r.sofa_rf_24h)}, lactate {v(r.lactate_max_24h)}, pressors {int(r.vasopressor_agents_24h)}, RRT {'yes' if r.renal_replacement_24h == 1 else 'no'}, creat {v(r.creatinine_max_24h)}, admission {r.admission_type}, native most likely bucket {BUCKETS[int(r.native_argmax)]}"
    elif task == 'los': b += f", O2 {r.o2_device_last}, RASS {v(r.rass_last, '%+.0f')}, native most likely bucket {BUCKETS[int(r.native_argmax)]}"
    else: b += f", native {r.native_p:.2f}"
    return b
# ---------- knowledge ----------
MORT = ("How heavy each finding is (published severity scores: SAPS II, Le Gall 1993; APACHE II; SOFA, Vincent 1996 and Ferreira 2001):\n"
        "- Heaviest: depressed consciousness that sedation does not explain (GCS below 6 is the largest single SAPS II item, 6-8 next); age (80+ heavy, 60-79 moderate); metastatic cancer or hematologic malignancy; "
        "multiple organ failure (SOFA 11 or more, worse if it rose over the last day); lactate 4 mmol/L or more, or rising; vasopressors at high dose or two or more agents; urine under 500 mL a day; "
        "BUN high; bicarbonate under 15; bilirubin 6 or more; WBC under 1 or 20 and above; very low systolic pressure.\n"
        "- Medical and unscheduled surgical admissions carry more risk than scheduled surgery; cirrhosis, immunosuppression and dialysis-dependent kidney disease add risk.\n"
        "- A low GCS in an intubated patient under deep sedation (RASS -3 or lower) is partly drug effect; non-reactive pupils without deep sedation are grave.\n"
        "- Falling SOFA, falling lactate and weaning support lower the risk.\n"
        "The native model read only bedside vital signs, GCS, FiO2, glucose and pH; it did not see age, laboratory values, treatments, history or admission type. "
        "Its probability is one opinion. How reliable that opinion is in this population is shown by the earlier patients below, each with the model's probability and the real outcome.\n")
TASK_TXT = {'ihm': "Question: the probability that this patient dies before leaving the hospital, judged 48 h after ICU admission.\n",
            'decomp': "Question: the probability that this patient dies within the next 24 hours. Death within one day is uncommon even in very ill ICU patients; a probability of 0.5 or more means the findings show the patient is dying now and similar earlier patients mostly died.\n"}
LOS = ("Question: the remaining ICU stay from now, as a probability for each bucket: " + ', '.join(BUCKETS) + ".\n"
       "What lengthens or shortens it (published determinants of ICU length of stay, e.g. the APACHE IV length-of-stay model and weaning literature):\n"
       "- Organ support still running lengthens it: invasive ventilation (weaning usually takes days; a tracheostomy usually means a long stay), vasopressors, renal replacement.\n"
       "- Depressed consciousness, high FiO2 or PEEP and a rising SOFA lengthen it; a falling SOFA, no organ support and normal consciousness shorten it.\n"
       "- Time already spent matters: patients who have already stayed long tend to stay long.\n"
       "- Death also ends the ICU stay, so a patient who is dying may have a short remaining stay.\n"
       "The native model read only bedside vital signs; its distribution is one opinion. How reliable it is in this population is shown by the earlier patients below, each with the model's most likely bucket and the real remaining stay.\n")
EXP = "Earlier patients from this same ICU population with similar findings, with what really happened (your clinical experience of this population):\n"
REF = ("How to judge: start from what happened to the similar earlier patients (the reference class: their outcome counts are given first). "
       "Then adjust for the ways this patient differs from them, using the knowledge above - more severe or worsening findings move the estimate toward the worse outcome, milder or improving findings toward the better one. "
       "Each earlier patient also shows the native model's opinion, so the reference class already tells how far that opinion can be trusted.\n")
def schema(task):
    if task == 'los':
        return {'type': 'object', 'additionalProperties': False, 'required': ['probabilities', 'reason'], 'properties': {'probabilities': {'type': 'array', 'items': {'type': 'number'}, 'minItems': 10, 'maxItems': 10}, 'reason': {'type': 'string'}}}
    return {'type': 'object', 'additionalProperties': False, 'required': ['probability_of_death', 'reason'], 'properties': {'probability_of_death': {'type': 'number'}, 'reason': {'type': 'string'}}}
def call(system, user, task):
    base = CFG['base_url'].rstrip('/'); url = base + ('/chat/completions' if base.endswith('/v1') else '/v1/chat/completions')
    body = json.dumps({'model': 'qwen3.8-27b-atdev', 'temperature': 0, 'max_tokens': 900, 'chat_template_kwargs': {'enable_thinking': False}, 'messages': [{'role': 'system', 'content': system}, {'role': 'user', 'content': user}],
                       'response_format': {'type': 'json_schema', 'json_schema': {'name': 'judgment', 'schema': schema(task), 'strict': True}}}).encode()
    for _ in range(4):
        try:
            t0 = time.time()
            with urlopen(Request(url, data=body, headers={'Content-Type': 'application/json', 'User-Agent': 'evidar-research-client/1.0', 'Authorization': 'Bearer ' + open(CFG['token_file']).read().strip()}), timeout=300) as r:
                js = json.load(r); out = json.loads(js['choices'][0]['message']['content']); out['_sec'] = round(time.time() - t0, 2); out['_usage'] = js.get('usage'); return out
        except Exception as e: err = repr(e)[:200]; time.sleep(4)
    return {'error': err}
def main(task, split, nrows):
    Ftr, Ytr = train_labels(task); key = KEY_MORT if task != 'los' else KEY_LOS
    Ktr = Ftr[key].astype(float); med = Ktr.median(); mu = Ktr.fillna(med).mean(); sd = Ktr.fillna(med).std().replace(0, 1); Ztr = ((Ktr.fillna(med) - mu) / sd).to_numpy()
    fold = np.full(len(Ftr), -1)
    for i, (_, te) in enumerate(GroupKFold(5).split(Ztr, groups=Ftr.subject_id)): fold[te] = i
    if split == 'train': F = Ftr; Z = Ztr
    else: F = load(split, task); Z = ((F[key].astype(float).fillna(med) - mu) / sd).to_numpy()
    order = sorted(range(len(F)), key=lambda i: hashlib.sha256(f'judge-v3|{task}|{split}|{F.case_key.iloc[i]}'.encode()).hexdigest())
    pick, used = [], set(); keep = sample_keys(split, task) if FRAME == 'lf' else None
    for i in order:
        if keep is not None:
            if F.case_key.iloc[i] not in keep: continue
        elif split == 'train' and F.subject_id.iloc[i] in used: continue
        used.add(F.subject_id.iloc[i]); pick.append(i)
        if nrows and len(pick) >= nrows: break
    PRIV = os.path.join(HERE, '_private', f'judge_{VERSION}', f'{task}_{split}'); os.makedirs(PRIV, mode=0o700, exist_ok=True)
    system = (TASK_TXT.get(task, '') + MORT if task != 'los' else LOS) + ('' if KNOW_ONLY else EXP.replace(':\n', '; they are given in the user message.\n') + REF) + ('Return JSON only: {"probability_of_death": number 0-1, "reason": "one or two sentences"}.' if task != 'los' else 'Return JSON only: {"probabilities": [10 numbers summing to 1, in bucket order], "reason": "one or two sentences"}.')
    def outcome(j):
        y = Ytr[j]
        if task == 'los': return 'real remaining stay ' + BUCKETS[y]
        return ('died within 24 h' if y else 'alive 24 h later') if task == 'decomp' else ('died in hospital' if y else 'survived to discharge')
    def summary(nb):
        yy = Ytr[nb]
        if task == 'los': return f'Reference class: real remaining ICU stay of the {len(nb)} most similar earlier patients - ' + ', '.join(f'{b}: {c}' for b, c in zip(BUCKETS, np.bincount(yy, minlength=10))) + '.'
        ev = 'died within 24 h' if task == 'decomp' else 'died in hospital'
        return f'Reference class: of the {len(nb)} most similar earlier patients, {int(yy.sum())} {ev} ({100 * yy.mean():.0f}%).'
    def run(i):
        dest = os.path.join(PRIV, F.case_key.iloc[i] + '.json')
        if os.path.exists(dest): return json.load(open(dest))
        cand = np.where((fold != fold[i]) if split == 'train' else np.ones(len(Ftr), bool))[0]; cand = cand[Ftr.subject_id.to_numpy()[cand] != F.subject_id.iloc[i]]
        d = np.linalg.norm(Ztr[cand] - Z[i], axis=1); nb = cand[np.argsort(d)[:K_NB]]
        user = 'Patient now:\n' + evidence(F.iloc[i], task) if KNOW_ONLY else 'Patient now:\n' + evidence(F.iloc[i], task) + '\n\n' + summary(nb) + '\n' + EXP + '\n'.join(f'{k + 1}. {brief(Ftr.iloc[j], task)} -> {outcome(j)}' for k, j in enumerate(nb))
        out = call(system, user, task); res = {'case_key': F.case_key.iloc[i], 'i': int(i), 'out': out, 'neighbours': [int(j) for j in nb],
                                              'knn': float(Ytr[nb].mean()) if task != 'los' else np.bincount(Ytr[nb], minlength=10).tolist()}
        if 'error' not in out: json.dump(res, open(dest, 'w'))
        return res
    t0 = time.time()
    with ThreadPoolExecutor(int(os.environ.get('WORKERS', '10'))) as ex: R = list(ex.map(run, pick))
    bad = sum('error' in r['out'] for r in R); print(json.dumps({'task': task, 'split': split, 'rows': len(R), 'errors': bad, 'wall_sec': round(time.time() - t0, 1),
                                                                'median_call_sec': float(np.median([r['out'].get('_sec', np.nan) for r in R if '_sec' in r['out']] or [np.nan]))}), flush=True)
if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 0)
