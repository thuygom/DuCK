#!/usr/bin/env python3
"""Three arms at the same clinical-argument deadlock points (2026-11-15, additional contribution work, kept apart from the paper numbers fixed up to 11-15 morning).
  N  ostrich: native kept.
  G  general review: same model (Qwen3.8-27B atdev), same patient state, same native opinion and the same fetched evidence as S, but no deadlock named and no
     argument-wise resolution: "review the native estimate, keep it unless the evidence changes the picture".
  S  SCC: the deadlock is named and resolved argument by argument (existing frozen outputs for Decomp n1 and LoS n3; new for IHM acute-on-chronic).
Points (fixed definitions, not fitted): Decomp C1-C5 (scc_points.py), LoS L2-L6 (scc_points_los.py), IHM acute-on-chronic union of 7 argument pairs
(deadlock_census.py catalog: D01 D08 D11 D13 D14 D19 D21). Splits: train | valid only. Reads code from ../medmod_three_tasks_20261113 without changing it.
Usage: ARM=G|S prog_arms.py TASK SPLIT     (LIMIT=n: same hash-ordered subset as the existing runs)"""
import hashlib, json, os, sys
from concurrent.futures import ThreadPoolExecutor
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); M = os.path.join(os.path.dirname(HERE), 'medmod_three_tasks_20261113'); sys.path.insert(0, M); os.environ['FRAME'] = 'lf'
import llm_judge_v4 as J, scc_points as SP, scc_points_los as SL, scc_en as E, deadlock_census as DC
from scc_pass import out_txt
ARM = os.environ.get('ARM', 'G')
CTRL = os.environ.get('CTRL', '')   # '' | noen (G without the fetched evidence) | off (G at non-deadlock rows, same count, hash order)
IHM_PAIRS = ['D01_troponin_kidney', 'D08_hypoxemia_chronic', 'D11_inr_liver', 'D13_sodium_hf', 'D14_shock_hf', 'D19_cancer_organfail', 'D21_creat_hf']
B2 = {'type': 'object', 'additionalProperties': False, 'required': ['decision', 'reason'], 'properties': {'decision': {'type': 'string', 'enum': ['positive', 'negative', 'leave']}, 'reason': {'type': 'string'}}}
B2S = {'type': 'object', 'additionalProperties': False, 'required': ['arguments', 'decision', 'reason'], 'properties': {
    'arguments': {'type': 'array', 'items': {'type': 'object', 'additionalProperties': False, 'required': ['pair', 'reading'], 'properties': {'pair': {'type': 'string'}, 'reading': {'type': 'string', 'enum': ['acute_new_failure', 'chronic_or_secondary', 'unclear']}}}},
    'decision': {'type': 'string', 'enum': ['positive', 'negative', 'leave']}, 'reason': {'type': 'string'}}}
N2 = {'type': 'object', 'additionalProperties': False, 'required': ['direction', 'buckets', 'reason'], 'properties': {'direction': {'type': 'string', 'enum': ['shorter', 'keep', 'longer']}, 'buckets': {'type': 'integer', 'enum': [0, 1, 2, 3]}, 'reason': {'type': 'string'}}}
B2_TXT = ("Answer relative to the native decision (positive = probability 0.5 or more). 'leave' (keep the native decision) unless the evidence clearly shows that decision is wrong; "
          "a severe finding that the native model already saw is not by itself a reason to overturn. Return JSON only.")
N2_TXT = ("Answer relative to the native model's most likely bucket. 'keep' (buckets 0) unless the evidence shows the remaining stay is clearly shorter or longer than that bucket; "
          "then 'shorter' or 'longer' and by how many buckets (1, 2 or 3). Return JSON only.")
GEN = "Review. Check whether the native estimate is right for this patient, using all the evidence below. Keep the native estimate if the evidence does not change the picture.\n"

def points(task, F):
    if task == 'ihm': P, W = DC.catalog(F); C = {k: P[k] for k in IHM_PAIRS}; import pandas as pd; C = pd.DataFrame(C, index=F.index); return C, W
    if task == 'los': return SL.cycles(F).drop(columns=['L1_weaning']), None
    return SP.cycles(F, task), None

def native_txt(task, r):
    if task == 'los': return ('Native model estimate of the remaining ICU stay (it read only bedside vital-sign series; one opinion, not ground truth): ' + ', '.join(f'{b} {r[f"native_p{i}"]:.2f}' for i, b in enumerate(J.BUCKETS))
                              + f'. Its most likely bucket is {J.BUCKETS[int(np.argmax([r[f"native_p{j}"] for j in range(10)]))]}.')
    return f'Native model estimate (it read only bedside vital-sign series; one opinion, not ground truth): probability {r.native_p:.2f}.'

def setup(task):
    base = (J.TASK_TXT.get(task, '') + J.MORT) if task != 'los' else J.LOS.split('The native model read only')[0]
    if task == 'decomp': assert ARM == 'G', 'Decomp S = existing frozen n1 outputs'; return base + GEN + out_txt(task), None
    if task == 'los': assert ARM == 'G', 'LoS S = existing n3 outputs'; J.schema = lambda t: N2; return base + GEN + N2_TXT, None
    if ARM == 'G': J.schema = lambda t: B2; return base + GEN + B2_TXT, None
    J.schema = lambda t: B2S
    return base + ("SCC review of argument deadlocks. Each pair named below is two present findings whose meanings depend on each other: an abnormal value in a patient with a chronic "
                   "disease of the same organ can be a new acute failure (which raises the risk of death) or the chronic baseline / a secondary effect (which does not). Each reading of one "
                   "finding presupposes a reading of the other, so they cannot be weighed one at a time. Resolve each pair separately from the record (trend versus the previous day, history, "
                   "organ support), then decide for the patient as a whole.\n") + B2_TXT, 'S'

def main(task, split):
    assert split in ('train', 'valid'), 'train / valid only'
    F = J.load(split, task); C, W = points(task, F); rows = np.where(C.any(axis=1).to_numpy())[0]; LIM = int(os.environ.get('LIMIT', '0'))
    if CTRL == 'off': n0 = len(rows); rows = np.array(sorted(np.where(~C.any(axis=1).to_numpy())[0], key=lambda r: hashlib.sha256(('off|' + F.case_key.iloc[r]).encode()).hexdigest())[:n0])
    if LIM: rows = np.array(sorted(rows, key=lambda r: hashlib.sha256(('scc-dev|' + F.case_key.iloc[r]).encode()).hexdigest())[:LIM])
    S, mode = setup(task); EN = E.build(split, task, F) if task == 'decomp' and CTRL == '' else None
    PRIV = os.path.join(HERE, '_private', f'{ARM}{("_" + CTRL) if CTRL else ""}_{task}_{split}'); os.makedirs(PRIV, mode=0o700, exist_ok=True)
    def run(i):
        k = F.case_key.iloc[i]; dest = os.path.join(PRIV, k + '.json')
        if os.path.exists(dest): return 0
        cyc = [c for c in C.columns if C.iloc[i][c]]; u = f"Patient now:\n{J.evidence(F.iloc[i], task)}\n\n{native_txt(task, F.iloc[i])}"
        if EN is not None: u += '\n\nAdditional evidence fetched from the record:\n' + '\n'.join(f'- {EN.iloc[i][c]}' for c in cyc if EN.iloc[i][c])
        if mode == 'S': u += '\n\nArgument deadlocks found in this patient:\n' + '\n'.join(f'- {c.split("_", 1)[1]}: {W[c]}' for c in cyc)
        o = J.call(S, u, task)
        if 'error' in o: return 1
        fd = os.open(dest, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        with os.fdopen(fd, 'w') as f: json.dump({'case_key': k, 'points': cyc, 'out': o}, f)
        return 0
    with ThreadPoolExecutor(int(os.environ.get('WORKERS', '12'))) as ex: err = sum(ex.map(run, rows))
    print(json.dumps({'arm': ARM, 'task': task, 'split': split, 'rows': len(F), 'points': int(len(rows)), 'errors': int(err)}), flush=True)
if __name__ == '__main__': main(sys.argv[1], sys.argv[2])
