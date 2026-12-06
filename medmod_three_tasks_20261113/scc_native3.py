#!/usr/bin/env python3
"""SCC resolver from the NATIVE estimate (no first-pass LLM, no Train-label reference class), called only at SCC points (closed cycles, scc_points.py)
with the cycle's Evidence Need (scc_en.py). Comparison target = ostrich (native kept). Frame: FRAME=lf (Trigger-admitted rows, Ledger-band sample).
Usage: FRAME=lf scc_native.py TASK SPLIT     (split train|valid here; test only through a frozen preregistration)"""
import json, os, sys
from concurrent.futures import ThreadPoolExecutor
import numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import llm_judge_v4 as J, scc_points as SP, scc_en as E, scc_points_los as SL
from scc_pass import CYCLE_TXT, out_txt
LTXT = {
 'L2_recovering': "Recovery against severity: the organ failure score is still high, but it has fallen by two or more points in the last day. Is the high score the illness of yesterday or of now? A falling score usually means the remaining stay is shorter than the score alone suggests; a high score that is only falling because of support may not.",
 'L3_dying_or_long': "Dying or long: the patient is ventilated with very high severity (high organ failure score, or vasopressors with high lactate). The ICU stay can end early by death, or last long because support is prolonged. Decide which the record points to.",
 'L4_trach_stable': "Tracheostomy but stable: a tracheostomy usually means prolonged ventilation weaning, yet the patient needs no vasopressor and little oxygen. Is this a long weaning course, or a stable patient ready for a step-down unit?",
 'L5_renal_alone': "Kidney failure alone: renal replacement therapy is running, but other organs are not failing. Isolated kidney failure can be managed with intermittent dialysis outside the ICU; continuous therapy with other failing organs keeps the patient in the ICU.",
 'L6_niv': "Non-invasive ventilation: the patient is on non-invasive ventilation and not intubated. Either it is working and the patient steps down to low-flow oxygen soon, or it is failing and intubation with a long stay follows."}
VERSION = 'n3'
N2_SCHEMA = {'type': 'object', 'additionalProperties': False, 'required': ['direction', 'buckets', 'reason'], 'properties': {'direction': {'type': 'string', 'enum': ['shorter', 'keep', 'longer']}, 'buckets': {'type': 'integer', 'enum': [0, 1, 2, 3]}, 'reason': {'type': 'string'}}}
B2_SCHEMA = {'type': 'object', 'additionalProperties': False, 'required': ['decision', 'reason'], 'properties': {'decision': {'type': 'string', 'enum': ['positive', 'negative', 'leave']}, 'reason': {'type': 'string'}}}
B2_TXT = ("Answer relative to the native decision (positive = probability 0.5 or more). 'leave' (keep the native decision) unless the cycle evidence clearly shows that decision is wrong; "
          "a severe finding that the native model already saw is not by itself a reason to overturn. Return JSON only: {\"decision\": \"positive\" | \"negative\" | \"leave\", \"reason\": \"one or two sentences\"}.")
if VERSION in ('n2', 'n3'):   # LoS: keep the native most-likely bucket by default; move it only when the cycle evidence says so (code applies the move)
    _schema = J.schema; J.schema = lambda task: N2_SCHEMA if task == 'los' else B2_SCHEMA
N2_TXT = ("Answer relative to the native model's most likely bucket. 'keep' (buckets 0) unless the cycle evidence shows the remaining stay is clearly shorter or longer than that bucket; "
          "then 'shorter' or 'longer' and by how many buckets (1, 2 or 3). Return JSON only: {\"direction\": \"shorter\" | \"keep\" | \"longer\", \"buckets\": 0-3, \"reason\": \"one or two sentences\"}.")
def native_txt(task, r):
    if task == 'los': return 'Native model estimate of the remaining ICU stay (it read only bedside vital-sign series; one opinion, not ground truth): ' + ', '.join(f'{b} {r[f"native_p{i}"]:.2f}' for i, b in enumerate(J.BUCKETS)) + '.'
    return f'Native model estimate (it read only bedside vital-sign series; one opinion, not ground truth): probability {r.native_p:.2f}.'
def system(task):
    base = (J.TASK_TXT.get(task, '') + J.MORT) if task != 'los' else J.LOS.split('The native model read only')[0]
    return base + ("SCC review. The findings named below depend on each other in a cycle: the meaning of each depends on the others, so they cannot be weighed one at a time, "
                   "and an estimate that weighed them one at a time may be wrong. For each cycle, decide which explanation accounts for all of its findings together, using the evidence fetched for that cycle, "
                   "then give your estimate for the patient as a whole. Keep the native estimate if the cycle's evidence does not change the picture.\n") + ((N2_TXT if task == 'los' else B2_TXT) if VERSION in ('n2', 'n3') else out_txt(task))
def main(task, split):
    if split == 'test':
        design_dir = os.environ.get('DUCK_FINALIZE') or os.environ.get('EVIDAR_FINALIZE', '')
        m = os.path.join(design_dir, 'MANIFEST.json')
        assert os.path.exists(m) and json.load(open(m)).get('status') == 'FROZEN_DESIGN', 'test inputs only under a frozen design'
    F = J.load(split, task); C = SL.cycles(F).drop(columns=['L1_weaning']); rows = np.where(C.any(axis=1).to_numpy())[0]; LIM = int(os.environ.get('LIMIT', '0'))
    if LIM: import hashlib; rows = np.array(sorted(rows, key=lambda r: hashlib.sha256(('scc-dev|' + F.case_key.iloc[r]).encode()).hexdigest())[:LIM])
    S = system(task)
    PRIV = os.path.join(HERE, '_private', f'scc_native_{VERSION}', f'{task}_{split}'); os.makedirs(PRIV, mode=0o700, exist_ok=True)
    def run(i):
        k = F.case_key.iloc[i]; dest = os.path.join(PRIV, k + '.json')
        if os.path.exists(dest): return 0
        cyc = [c for c in C.columns if C.iloc[i][c]]
        nb = (f" Its most likely bucket is {J.BUCKETS[int(np.argmax([F.iloc[i][f'native_p{j}'] for j in range(10)]))]}." if task == 'los' else '')
        u = f"Patient now:\n{J.evidence(F.iloc[i], task)}\n\n{native_txt(task, F.iloc[i])}{nb}\n\nLength-of-stay dilemmas found in this patient's findings:\n" + '\n'.join(f"- {LTXT[c]}" for c in cyc)
        o = J.call(S, u, task)
        if 'error' in o: return 1
        fd = os.open(dest, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        with os.fdopen(fd, 'w') as f: json.dump({'case_key': k, 'cycles': cyc, 'out': o}, f)
        return 0
    with ThreadPoolExecutor(int(os.environ.get('WORKERS', '12'))) as ex: err = sum(ex.map(run, rows))
    print(json.dumps({'version': VERSION, 'task': task, 'split': split, 'rows': len(F), 'scc_rows': int(len(rows)), 'errors': int(err)}), flush=True)
if __name__ == '__main__': main(sys.argv[1], sys.argv[2])
