#!/usr/bin/env python3
"""Scores N (ostrich) / G (general review) / S (SCC) at the same deadlock points (train | valid only). Per 100 points, patient bootstrap (state_ceiling.boot).
S sources: Decomp = frozen n1 outputs, LoS = n3 outputs, IHM = S_ihm_* from prog_arms.py. Usage: score_three_arm.py TASK SPLIT [LIMIT]"""
import glob, json, os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); M = os.path.join(os.path.dirname(HERE), 'medmod_three_tasks_20261113'); sys.path.insert(0, M); sys.path.insert(0, HERE); os.environ['FRAME'] = 'lf'
import llm_judge_v4 as J, deadlock_census as DC, state_ceiling as SC, prog_arms as A
def outs(d): return {json.load(open(f))['case_key']: json.load(open(f))['out'] for f in glob.glob(os.path.join(d, '*.json'))}
def main(task, split):
    assert split in ('train', 'valid')
    F = J.load(split, task); y = DC.labels(split, task, F); C, _ = A.points(task, F); rows = np.where(C.any(axis=1).to_numpy())[0]
    Sdir = {'decomp': os.path.join(M, '_private', 'scc_native_n1', f'decomp_{split}'), 'los': os.path.join(M, '_private', 'scc_native_n3', f'los_{split}'), 'ihm': os.path.join(HERE, '_private', f'S_ihm_{split}')}[task]
    if os.environ.get('SDIR'): Sdir = os.path.join(HERE, '_private', os.environ['SDIR'])
    GD = os.environ.get('GDIR', f'G_{task}_{split}'); RS, RG = outs(Sdir), outs(os.path.join(HERE, '_private', GD))
    if os.environ.get('SKIP_FIRST'):   # drop the first N rows of the 'scc-dev|' hash order (rows already used to choose a setting), score only the rest
        import hashlib; n0 = int(os.environ['SKIP_FIRST']); used = set(sorted(rows, key=lambda r: hashlib.sha256(('scc-dev|' + F.case_key.iloc[r]).encode()).hexdigest())[:n0]); rows = np.array([r for r in rows if r not in used])
    keep = [i for i in rows if F.case_key.iloc[i] in RS and F.case_key.iloc[i] in RG]; G_ = F.iloc[keep]; yy = y[keep]; g = G_.subject_id.to_numpy(); keys = G_.case_key.tolist()
    if task == 'los':
        nat = G_[[f'native_p{i}' for i in range(10)]].to_numpy().argmax(1)
        mv = lambda R: np.array([{'shorter': -1, 'longer': 1}.get(R[k].get('direction'), 0) * int(R[k].get('buckets', 0)) for k in keys])
        arm = {'N': nat, 'G': np.clip(nat + mv(RG), 0, 9), 'S': np.clip(nat + mv(RS), 0, 9)}; ok = {a: (np.abs(v - yy) < 2).astype(float) for a, v in arm.items()}
    else:
        nat = G_.native_p.to_numpy() >= .5; yb = yy.astype(bool)
        def dec(R):
            o = [R[k] for k in keys]
            if 'probability_of_death' in o[0]: return np.array([float(x['probability_of_death']) >= .5 for x in o])
            return np.array([n if x['decision'] == 'leave' else x['decision'] == 'positive' for n, x in zip(nat, o)])
        arm = {'N': nat, 'G': dec(RG), 'S': dec(RS)}; ok = {a: (v == yb).astype(float) for a, v in arm.items()}
    res = {'task': task, 'split': split, 'points': len(rows), 'scored': len(keep), 'patients': int(len(np.unique(g))), 'correct': {a: int(v.sum()) for a, v in ok.items()},
           'changed': {a: int((arm[a] != arm['N']).sum()) for a in ('G', 'S')}, 'fixed_broken': {a: [int(((ok[a] == 1) & (ok['N'] == 0)).sum()), int(((ok[a] == 0) & (ok['N'] == 1)).sum())] for a in ('G', 'S')},
           'per100': {'S-N': SC.boot(ok['S'] - ok['N'], g), 'G-N': SC.boot(ok['G'] - ok['N'], g), 'S-G': SC.boot(ok['S'] - ok['G'], g)}}
    res['G_dir'] = GD; res['skip_first'] = os.environ.get('SKIP_FIRST'); res['S_dir'] = Sdir; json.dump(res, open(os.path.join(HERE, f'THREE_ARM_{task.upper()}_{split.upper()}' + (('_' + GD) if 'GDIR' in os.environ else '') + (('_' + os.environ['SDIR']) if os.environ.get('SDIR') else '') + (('_skip' + os.environ['SKIP_FIRST']) if os.environ.get('SKIP_FIRST') else '') + '.json'), 'w'), indent=1); print(json.dumps(res))
if __name__ == '__main__': main(sys.argv[1], sys.argv[2])
