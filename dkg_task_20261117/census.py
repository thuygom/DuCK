#!/usr/bin/env python3
"""Deadlock census (2026-11-17): how many points open an SCC, per task and split, computed from the Dual KG argument graph (argue.py). Reads no labels.
Splits: Train (Trigger-passed), Valid (Ledger sample), Test (Ledger sample; inputs only), Test reserve (Trigger-passed rows outside the sample, frozen 11-17).
Also the overlap with the hand-defined deadlock patterns (C1-C5, L2-L6, IHM pairs). Usage: census.py -> CENSUS.json"""
import json, os, sys
import numpy as np, pandas as pd
H = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [os.path.dirname(os.path.dirname(os.path.abspath(__file__))) + '/medmod_three_tasks_20261113', os.path.dirname(os.path.dirname(os.path.abspath(__file__))) + '/three_arm_20261115', H]; os.environ['FRAME'] = 'lf'
import llm_judge_v4 as J, prog_arms as A, argue
FD = os.path.dirname(os.path.dirname(os.path.abspath(__file__))) + '/medmod_three_tasks_20261113/_private/state_features_pop'
RES = pd.read_parquet(os.path.dirname(os.path.dirname(os.path.abspath(__file__))) + '/data_use/_private/RESERVE_TEST_20261117.parquet')
def los_cols(F):
    NP = F[[f'native_p{i}' for i in range(10)]].to_numpy(); F['native_exp'] = NP @ np.arange(10); F['native_argmax'] = NP.argmax(1); F['tracheostomy'] = (F.o2_device_last == 'tracheostomy').astype(int); return F
out = {}
for task in ('decomp', 'los', 'ihm'):
    out[task] = {}
    frames = {s: J.load(s, task) for s in ('train', 'valid', 'test')}
    full = pd.read_parquet(f'{FD}/test_{task}.parquet'); full = los_cols(full) if task == 'los' else full
    frames['test_reserve'] = full[full.case_key.astype(str).isin(set(RES[RES.task == task].case_key))].reset_index(drop=True)
    for s, F in frames.items():
        if not len(F): out[task][s] = {'rows': 0}; continue
        F = F.copy(); F['sofa_delta_24h'] = F.sofa_total_24h - F.sofa_total_previous_24h
        g = argue.graph_mask(F, task); C, _ = A.points(task, F); hand = C.any(axis=1).to_numpy()
        out[task][s] = {'rows': int(len(F)), 'scc_points': int(g.sum()), 'scc_share': round(float(g.mean()), 3), 'scc_patients': int(F.subject_id[g].nunique()),
                        'hand_defined_points': int(hand.sum()), 'scc_and_hand': int((g & hand).sum())}
        print(task, s, out[task][s], flush=True)
json.dump(out, open(os.path.join(H, 'CENSUS.json'), 'w'), indent=1)
