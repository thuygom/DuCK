#!/usr/bin/env python3
"""Label-free extract of the bedside state for the prognosis tasks (IHM, decompensation, length of stay), all three splits.
Only cases.parquet (subject, stay) is opened; no target file. Output: _private/state/*.parquet (mode 600), one file per table.
What is extracted is what the harness's evidence specification names (clinical_state.py):
  chart   vital signs, GCS parts, RASS, pupil response, oxygen device/flow, FiO2, PEEP, blood gas values charted, fingerstick glucose
  labs    lactate, blood gas, chemistry, blood count, liver, coagulation, cardiac markers (+ specimen type for arterial PaO2)
  inputevents   vasopressors / inotropes (rate)        procedureevents  invasive / non-invasive ventilation, renal replacement
  outputevents  urine                                   admissions, patients, icustays, diagnoses_icd (prior admissions are used later)
Not extracted (excluded classes): code status, care plans and orders, nursing readiness items (activity, diet, Braden)."""
import os
import duckdb, pandas as pd
MIMIC = os.environ.get('MIMIC_IV_ROOT', os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'mimic-iv', '3.1'))
H, I = os.path.join(MIMIC, 'hosp') + '/', os.path.join(MIMIC, 'icu') + '/'
D = os.environ.get('DUCK_DATA', os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'data')) + '/'
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '_private', os.environ.get('STATE_NAME', 'state')); os.makedirs(OUT, mode=0o700, exist_ok=True); os.umask(0o077)
pop = pd.concat([pd.read_parquet(f'{D}{s}/{t}/' + os.environ.get('STATE_SOURCE', 'cases.parquet'), columns=['subject_id', 'stay_id']) for s in ('train', 'valid', 'test') for t in os.environ.get('STATE_TASKS', 'in-hospital-mortality,decompensation,length-of-stay').split(',')])
subj = pd.DataFrame({'subject_id': pop.subject_id.dropna().astype('int64').unique()}); stay = pd.DataFrame({'stay_id': pop.stay_id.dropna().astype('int64').unique()})
print('subjects', len(subj), 'stays', len(stay), flush=True)
con = duckdb.connect(); con.execute('SET threads=24'); con.execute("SET memory_limit='48GB'"); con.register('subj', subj); con.register('stay', stay)
CHART = [220045, 220179, 220181, 220050, 220052, 220210, 224690, 220277, 223761, 223762, 220739, 223900, 223901, 228096, 227121, 227288,
         223835, 220339, 224700, 226732, 223834, 220224, 220235, 223830, 225664]
LAB = [50813, 50820, 50821, 50818, 50802, 50882, 50912, 51006, 50971, 50983, 50902, 50868, 50931, 51301, 51222, 51265, 50885, 51237, 51275,
       50862, 50863, 50878, 50861, 51003, 50893, 50960, 50970, 52033]
PRESS = [221906, 221289, 222315, 221749, 221662, 221653]; PROC = [225792, 225794, 225802, 225803, 225805, 225809, 225441, 225436]
UO = [226559, 226560, 226561, 226584, 226563, 226564, 226565, 226567, 226557, 226558, 227488, 227489]
def save(name, sql):
    con.execute(f"COPY ({sql}) TO '{OUT}/{name}.parquet' (FORMAT PARQUET)"); print(name, con.execute(f"SELECT count(*) FROM '{OUT}/{name}.parquet'").fetchone()[0], flush=True)
ids = lambda v: ','.join(map(str, v))
save('patients', f"SELECT subject_id, gender, anchor_age, anchor_year FROM read_csv_auto('{H}patients.csv.gz') WHERE subject_id IN (SELECT subject_id FROM subj)")
save('admissions', f"SELECT subject_id, hadm_id, admittime, dischtime, admission_type, admission_location FROM read_csv_auto('{H}admissions.csv.gz') WHERE subject_id IN (SELECT subject_id FROM subj)")
save('icustays', f"SELECT subject_id, hadm_id, stay_id, first_careunit, intime, outtime FROM read_csv_auto('{I}icustays.csv.gz') WHERE subject_id IN (SELECT subject_id FROM subj)")
save('diagnoses', f"SELECT subject_id, hadm_id, icd_code, icd_version FROM read_csv_auto('{H}diagnoses_icd.csv.gz', types={{'icd_code': 'VARCHAR'}}) WHERE subject_id IN (SELECT subject_id FROM subj)")
save('inputevents', f"SELECT subject_id, hadm_id, stay_id, itemid, starttime, endtime, storetime, rate FROM read_csv_auto('{I}inputevents.csv.gz') WHERE itemid IN ({ids(PRESS)}) AND stay_id IN (SELECT stay_id FROM stay)")
save('procedureevents', f"SELECT subject_id, hadm_id, stay_id, itemid, starttime, endtime, storetime FROM read_csv_auto('{I}procedureevents.csv.gz') WHERE itemid IN ({ids(PROC)}) AND stay_id IN (SELECT stay_id FROM stay)")
save('outputevents', f"SELECT subject_id, hadm_id, stay_id, itemid, charttime, storetime, value FROM read_csv_auto('{I}outputevents.csv.gz') WHERE itemid IN ({ids(UO)}) AND stay_id IN (SELECT stay_id FROM stay)")
con.execute(f"""CREATE TABLE lab AS SELECT subject_id, hadm_id, specimen_id, itemid, charttime, storetime, valuenum, value
    FROM read_csv_auto('{H}labevents.csv.gz', types={{'value': 'VARCHAR', 'valueuom': 'VARCHAR', 'flag': 'VARCHAR', 'priority': 'VARCHAR', 'comments': 'VARCHAR'}})
    WHERE itemid IN ({ids(LAB)}) AND subject_id IN (SELECT subject_id FROM subj)""")
save('labs', f"SELECT subject_id, hadm_id, itemid, charttime, storetime, valuenum, value FROM lab WHERE itemid <> 52033")
save('gas_specimen', f"SELECT subject_id, hadm_id, specimen_id, itemid, charttime, storetime, value FROM lab WHERE itemid IN (52033, 50821)")
save('chart', f"""SELECT subject_id, hadm_id, stay_id, itemid, charttime, storetime, valuenum, value
    FROM read_csv_auto('{I}chartevents.csv.gz', types={{'value': 'VARCHAR', 'valueuom': 'VARCHAR', 'warning': 'VARCHAR'}})
    WHERE itemid IN ({ids(CHART)}) AND stay_id IN (SELECT stay_id FROM stay)""")
print('done', flush=True)
