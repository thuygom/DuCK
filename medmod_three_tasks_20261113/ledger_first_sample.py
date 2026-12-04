#!/usr/bin/env python3
"""Band-stratified sample in the Ledger-first frame (label-free). Ledger = band label over ALL eligible rows; Trigger = the gate.
From the Trigger-admitted rows of each Ledger band (0-5 / 5-10 / 10-20 / 20-50 / 50-100 %), take rows in sha256 order with at most
CAP rows per ICU stay per band until TARGET rows; no hour rule. Weight = admitted rows in the band / sampled rows in the band, so the
bands can be reported one by one and recombined to the whole Trigger-admitted population.
Usage: ledger_first_sample.py [TARGET=800] [CAP=3]"""
import hashlib, json, os, sys
import pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__)); SRC = os.path.join(HERE, '_private', 'ledger_first'); OUT = os.path.join(HERE, '_private', 'ledger_first_sample'); os.makedirs(OUT, mode=0o700, exist_ok=True)
TARGET = int(sys.argv[1]) if len(sys.argv) > 1 else 800; CAP = int(sys.argv[2]) if len(sys.argv) > 2 else 3; rep = {'target_per_band': TARGET, 'cap_per_stay_per_band': CAP, 'labels_read': False}
for split in ['train', 'valid']:
    for task in ['los', 'decomp', 'ihm']:
        f = os.path.join(SRC, f'{split}_{task}.parquet')
        if not os.path.exists(f): continue
        d = pd.read_parquet(f); d = d[d.admitted].copy(); d['h'] = [hashlib.sha256(f'ledger-first-sample-20261114|{k}'.encode()).hexdigest() for k in d.case_key]; parts = []; r = {}
        for band, b in d.groupby('band'):
            b = b.sort_values('h'); b = b[b.groupby('stay_id').cumcount() < CAP] if task != 'ihm' else b; s = b if task == 'ihm' else b.head(TARGET); s = s.assign(band_rows=len(d[d.band == band]), weight=len(d[d.band == band]) / len(s)); parts.append(s)
            r[band] = {'admitted_rows_in_band': int((d.band == band).sum()), 'sampled': int(len(s)), 'stays': int(s.stay_id.nunique())}
        s = pd.concat(parts).drop(columns='h'); g = os.path.join(OUT, f'{split}_{task}.parquet'); s.to_parquet(g); os.chmod(g, 0o600); rep[f'{split}_{task}'] = {'rows': int(len(s)), 'stays': int(s.stay_id.nunique()), 'bands': r}
json.dump(rep, open(os.path.join(HERE, 'LEDGER_FIRST_SAMPLE.json'), 'w'), indent=1); print(json.dumps(rep))
