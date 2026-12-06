#!/usr/bin/env python3
"""THINKING-ON three-arm runs for the structured tasks (2026-11-16 overnight). Same points as prog_arms.py.
  S (SCC): Decomp = the frozen n1 prompt (cycle text + cycle Evidence Need, probability output); LoS = the n3 prompt (LoS dilemma text, keep/shorter/longer);
           IHM = argument-wise acute-on-chronic prompt of prog_arms.py.
  G (fair general review): patient state + native opinion only; no deadlock text, no Evidence Need; same output format as S.
  K (Dual-KG control): only what the native model saw (age, sex, ICU hours, vital signs/GCS/FiO2/glucose/pH summary) and the native opinion, flat list; no evidence-specification
     labs/history/treatments, no organ-system structure, no severity-knowledge text.
  F (Evidence-Need control, Decomp): G plus the evidence items of ALL five cycles for every point (fixed handover, not targeted by which cycle closed).
Thinking ON for all arms (think_call.py, max 12,000 tokens). Splits train | valid only. LIMIT = hash-ordered subset ('scc-dev|' order, as the earlier runs).
Usage: ARM=S|G|K|F prog_think.py TASK SPLIT   (split test only under a FROZEN_DESIGN manifest given by DUCK_FINALIZE)"""
import hashlib, json, os, sys
from concurrent.futures import ThreadPoolExecutor
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); M = os.path.join(os.path.dirname(HERE), 'medmod_three_tasks_20261113'); sys.path.insert(0, M); sys.path.insert(0, HERE); os.environ['FRAME'] = 'lf'
import llm_judge_v4 as J
SCHEMA0 = J.schema                       # original probability / distribution schema, before any module patches it
import prog_arms as A, think_call as T, scc_en as E
from scc_pass import CYCLE_TXT, out_txt
MODEL = os.environ.get('MODEL', '')   # 11-19: same hooks as dkg_task_20261117/run_dkg.py. Prompt, decoding and token cap unchanged; only transport / model.
if MODEL or os.environ.get('STREAM') == '1':
    sys.path.insert(0, os.path.join(os.path.dirname(HERE), 'dkg_task_20261117')); import model_switch as MS
    if MODEL:   # model comparison: check what the server serves first; outputs go to <ARM>_think_<task>_<split>@<MODEL>
        print(json.dumps({'served': MS.assert_served(MODEL)}), flush=True)
        T.call = lambda system, user, schema, max_tokens=12000, name='judgment': MS.call(system, user, schema, max_tokens=max(max_tokens, int(os.environ.get('MAXTOK', '24000'))), name=name, model=MODEL, think=True)
    else:       # STREAM=1: the relay cuts a non-streaming call at about 125 s (11-18)
        T.call = lambda system, user, schema, max_tokens=12000, name='judgment': MS.call(system, user, schema, max_tokens=max_tokens, name=name, model='27b', think=True)
ARM = os.environ.get('ARM', 'G')
NATIVE_SEEN = [('hr_max_24h', 'heart rate max 24 h'), ('hr_last', 'heart rate latest'), ('map_min_last6h', 'lowest MAP last 6 h'), ('map_min_6_24h', 'lowest MAP 6-24 h before'), ('sbp_min_24h', 'lowest systolic 24 h'),
               ('rr_max_24h', 'respiratory rate max'), ('spo2_min_24h', 'SpO2 min'), ('temp_max_24h', 'temperature max'), ('temp_min_24h', 'temperature min'), ('fio2_max_24h', 'FiO2 max'),
               ('gcs_min_24h', 'GCS lowest'), ('gcs_last', 'GCS latest'), ('gcs_motor_min_24h', 'GCS motor lowest'), ('glucose_max_24h', 'glucose max'), ('ph_min_24h', 'pH min')]
def k0_txt(r):
    v = lambda x: 'not measured' if x is None or (isinstance(x, float) and np.isnan(x)) else ('%.2f' % x if abs(x) < 10 else '%.0f' % x)
    return (f"{int(r.age)}-year-old {'woman' if r.female == 1 else 'man'}; {r.icu_hours:.0f} h after ICU admission.\nBedside measurements (last 24 h): " + '; '.join(f'{t} {v(r[c])}' for c, t in NATIVE_SEEN) + '.')
def spec(task):
    base = (J.TASK_TXT.get(task, '') + J.MORT) if task != 'los' else J.LOS.split('The native model read only')[0]
    if ARM == 'K':
        q = J.TASK_TXT.get(task, '') if task != 'los' else J.LOS.split('\n')[0] + '\n'
        out = out_txt(task) if task == 'decomp' else (A.N2_TXT if task == 'los' else A.B2_TXT)
        return q + A.GEN + out, (SCHEMA0(task) if task == 'decomp' else (A.N2 if task == 'los' else A.B2)), 'k0'
    if ARM == 'F':
        assert task == 'decomp', 'F arm is defined for Decomp (the task whose SCC uses cycle Evidence Need)'
        return base + A.GEN + out_txt(task), SCHEMA0(task), 'fixedEN'
    if task == 'decomp':
        if ARM == 'S':
            sysS = base + ("SCC review. The findings named below depend on each other in a cycle: the meaning of each depends on the others, so they cannot be weighed one at a time, "
                           "and an estimate that weighed them one at a time may be wrong. For each cycle, decide which explanation accounts for all of its findings together, using the evidence fetched for that cycle, "
                           "then give your estimate for the patient as a whole. Keep the native estimate if the cycle's evidence does not change the picture.\n") + out_txt(task)   # = scc_native.py n1 system text
            return sysS, SCHEMA0(task), 'cycles+EN'
        return base + A.GEN + out_txt(task), SCHEMA0(task), ''
    if task == 'los':
        if ARM == 'S':
            import scc_native3 as N3
            return N3.system('los'), A.N2, 'los_dilemmas'
        return base + A.GEN + A.N2_TXT, A.N2, ''
    if ARM == 'S':
        return base + ("SCC review of argument deadlocks. Each pair named below is two present findings whose meanings depend on each other: an abnormal value in a patient with a chronic "
                       "disease of the same organ can be a new acute failure (which raises the risk of death) or the chronic baseline / a secondary effect (which does not). Each reading of one "
                       "finding presupposes a reading of the other, so they cannot be weighed one at a time. Resolve each pair separately from the record (trend versus the previous day, history, "
                       "organ support), then decide for the patient as a whole.\n") + A.B2_TXT, A.B2S, 'pairs'
    return base + A.GEN + A.B2_TXT, A.B2, ''
def main(task, split):
    if split == 'test':
        design_dir = os.environ.get('DUCK_FINALIZE') or os.environ.get('EVIDAR_FINALIZE', '')
        m = os.path.join(design_dir, 'MANIFEST.json')
        assert os.path.exists(m) and json.load(open(m)).get('status') == 'FROZEN_DESIGN', 'test inputs only under a frozen design'
    else: assert split in ('train', 'valid')
    F = J.load(split, task); C, W = A.points(task, F); rows = np.where(C.any(axis=1).to_numpy())[0]; LIM = int(os.environ.get('LIMIT', '0'))
    if LIM: rows = np.array(sorted(rows, key=lambda r: hashlib.sha256(('scc-dev|' + F.case_key.iloc[r]).encode()).hexdigest())[:LIM])
    S, sch, mode = spec(task); EN = E.build(split, task, F) if mode == 'cycles+EN' else None
    if mode == 'fixedEN':   # every cycle's evidence for every point: patch the cycle flags to all-True only while building the evidence
        import scc_points as SPm; import pandas as pd; orig = SPm.cycles; SPm.cycles = lambda FF, t: pd.DataFrame(True, index=FF.index, columns=orig(FF, t).columns)
        try: EN = E.build(split, task, F)
        finally: SPm.cycles = orig
    if mode == 'los_dilemmas': import scc_native3 as N3
    PRIV = os.path.join(HERE, '_private', f'{ARM}_think_{task}_{split}' + (f'@{MODEL}' if MODEL else '')); os.makedirs(PRIV, mode=0o700, exist_ok=True)
    def run(i):
        k = F.case_key.iloc[i]; dest = os.path.join(PRIV, k + '.json')
        if os.path.exists(dest): return 0
        cyc = [c for c in C.columns if C.iloc[i][c]]
        u = (f"Patient now:\n{k0_txt(F.iloc[i])}\n\n{A.native_txt(task, F.iloc[i])}" if mode == 'k0' else f"Patient now:\n{J.evidence(F.iloc[i], task)}\n\n{A.native_txt(task, F.iloc[i])}")
        if mode == 'fixedEN': u += '\n\nAdditional evidence fetched from the record:\n' + '\n'.join(f'- {EN.iloc[i][c]}' for c in C.columns if EN.iloc[i][c])
        if mode == 'cycles+EN': u += "\n\nCycles found in this patient's findings, with the evidence fetched for each:\n" + '\n'.join(f"- {CYCLE_TXT[c]}\n  Evidence for this cycle: {EN.iloc[i][c]}" for c in cyc)
        if mode == 'los_dilemmas': u += "\n\nLength-of-stay dilemmas found in this patient's findings:\n" + '\n'.join(f"- {N3.LTXT[c]}" for c in cyc)
        if mode == 'pairs': u += '\n\nArgument deadlocks found in this patient:\n' + '\n'.join(f'- {c.split("_", 1)[1]}: {W[c]}' for c in cyc)
        o = T.call(S, u, sch)
        if 'error' in o: return 1
        fd = os.open(dest, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        with os.fdopen(fd, 'w') as f: json.dump({'case_key': k, 'points': cyc, 'out': o}, f)
        return 0
    with ThreadPoolExecutor(int(os.environ.get('WORKERS', '12'))) as ex: err = sum(ex.map(run, rows))
    print(json.dumps({'arm': ARM, 'thinking': True, 'task': task, 'split': split, 'points': int(len(rows)), 'errors': int(err)}), flush=True)
if __name__ == '__main__': main(sys.argv[1], sys.argv[2])
