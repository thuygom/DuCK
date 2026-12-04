#!/usr/bin/env python3
"""SCC operator vs an equal-budget ordinary re-review, on the rows where a cycle closed (scc_points.py), after the first-pass judgment.
  S  SCC: the closed cycles are named with their competing explanations ('these findings explain each other; weigh them together'),
        with the cycle's Evidence Need (scc_en.py). One call per row.
  R  ordinary re-review: the same rows, the same extra evidence listed as 'additional evidence', the same first-pass estimate, no cycle
        structure. One call per row.
  'leave it' = the first-pass judgment unchanged (scored by score_scc.py).
Same model, settings and knowledge text as the first pass. Only Train labels are read (reference-class counts, as in the first pass).
Usage: scc_pass.py FIRST_VERSION TASK SPLIT"""
import json, os, sys, glob
from concurrent.futures import ThreadPoolExecutor
import numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import llm_judge_v4 as J, scc_points as SP, scc_en as E
CYCLE_TXT = {
    'C1_consciousness': "Consciousness cycle: a low GCS while deeply sedated and on invasive ventilation. Is the low consciousness brain failure, or drug effect of the sedation given for ventilation? Sedation is given because of the ventilation, and the ventilation may itself be for a low level of consciousness: each finding is explained by the others.",
    'C2_perfusion': "Perfusion cycle: high lactate with vasopressors running and a low MAP. Is this ongoing shock, or lactate raised by epinephrine or liver dysfunction while perfusion is being restored? The vasopressor dose is set from lactate and MAP, and lactate depends on the perfusion the vasopressors restore.",
    'C3_kidney': "Kidney cycle: high creatinine in a patient with chronic kidney disease coded earlier, with dialysis or low urine. Is this acute kidney failure, or the patient's usual kidney function? Urine and dialysis are read against the baseline, and the baseline is read against the current values.",
    'C4_native_opinion': "Native-opinion cycle: the native model's alarm while the patient is sedated and ventilated. The model read GCS, FiO2 and SpO2, which sedation and ventilation change: is its alarm about the patient's illness or about the treatment, and does the treatment reflect the illness?",
    'C5_trajectory': "Trajectory cycle: a high SOFA score while organ support is being weaned or the score is falling. Is the high score the past or the present? The score is read against the weaning, and the weaning is read against the score.",
}
def out_txt(task): return ('Return JSON only: {"probability_of_death": number 0-1, "reason": "one or two sentences"}.' if task != 'los' else 'Return JSON only: {"probabilities": [10 numbers summing to 1, in bucket order], "reason": "one or two sentences"}.')
def first_txt(task, o):
    if task == 'los': return 'First-pass estimate (remaining ICU stay): ' + ', '.join(f'{b} {p:.2f}' for b, p in zip(J.BUCKETS, o['probabilities'])) + f". Reason given: {o['reason']}"
    return f"First-pass estimate: probability {o['probability_of_death']:.2f}. Reason given: {o['reason']}"
def main(first, task, split):
    Ftr, Ytr = J.train_labels(task); F = J.load(split, task) if split != 'train' else Ftr
    R1 = {json.load(open(f))['case_key']: json.load(open(f)) for f in glob.glob(os.path.join(HERE, '_private', f'judge_{first}', f'{task}_{split}', '*.json'))}
    pos = pd.Series(np.arange(len(F)), index=F.case_key); C = SP.cycles(F, task); EN = E.build(split, task, F)
    rows = [k for k in R1 if C.iloc[pos[k]].any()]
    base_sys = (J.TASK_TXT.get(task, '') + J.MORT) if task != 'los' else J.LOS
    S_SYS = base_sys + ("SCC review. The findings named below depend on each other in a cycle: the meaning of each depends on the others, so they cannot be weighed one at a time, "
                        "and a first-pass estimate that weighed them one at a time may be wrong. For each cycle, decide which explanation accounts for all of its findings together, using the evidence fetched for that cycle, "
                        "then give your revised estimate for the patient as a whole. Keep the first-pass estimate if the cycle's evidence does not change the picture.\n") + out_txt(task)
    R_SYS = base_sys + ("Re-review. A first-pass estimate is given and additional evidence has been fetched. Look at the patient again with the additional evidence and give your revised estimate. "
                        "Keep the first-pass estimate if the additional evidence does not change the picture.\n") + out_txt(task)
    PRIV = os.path.join(HERE, '_private', f'scc_{first}', f'{task}_{split}'); [os.makedirs(os.path.join(PRIV, a), mode=0o700, exist_ok=True) for a in 'SR']
    def summary(nb):
        yy = Ytr[nb]
        if task == 'los': return f'Reference class: real remaining ICU stay of the {len(nb)} most similar earlier patients - ' + ', '.join(f'{b}: {c}' for b, c in zip(J.BUCKETS, np.bincount(yy, minlength=10))) + '.'
        return f"Reference class: of the {len(nb)} most similar earlier patients, {int(yy.sum())} {'died within 24 h' if task == 'decomp' else 'died in hospital'} ({100 * yy.mean():.0f}%)."
    def run(k):
        i = pos[k]; res = {}
        cyc = [c for c in C.columns if C.iloc[i][c]]; ev = J.evidence(F.iloc[i], task); ref = summary(np.array(R1[k]['neighbours'])); ft = first_txt(task, R1[k]['out'])
        extra = [EN.iloc[i][c] for c in cyc]
        u_s = f"Patient now:\n{ev}\n\n{ref}\n\n{ft}\n\nCycles found in this patient's findings, with the evidence fetched for each:\n" + '\n'.join(f"- {CYCLE_TXT[c]}\n  Evidence for this cycle: {x}" for c, x in zip(cyc, extra))
        u_r = f"Patient now:\n{ev}\n\n{ref}\n\n{ft}\n\nAdditional evidence:\n" + '\n'.join(f'- {x}' for x in extra)
        for arm, sysm, um in (('S', S_SYS, u_s), ('R', R_SYS, u_r)):
            dest = os.path.join(PRIV, arm, k + '.json')
            if os.path.exists(dest): res[arm] = json.load(open(dest)); continue
            o = J.call(sysm, um, task); res[arm] = {'case_key': k, 'cycles': cyc, 'out': o}
            if 'error' not in o: json.dump(res[arm], open(dest, 'w'))
        return res
    with ThreadPoolExecutor(int(os.environ.get('WORKERS', '10'))) as ex: out = list(ex.map(run, rows))
    print(json.dumps({'first': first, 'task': task, 'split': split, 'first_pass_rows': len(R1), 'scc_rows': len(rows), 'errors': sum('error' in r[a]['out'] for r in out for a in 'SR')}), flush=True)
if __name__ == '__main__':
    main(*sys.argv[1:4])
