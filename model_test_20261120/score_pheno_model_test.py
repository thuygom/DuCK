#!/usr/bin/env python3
"""Finalize scorer of a Pheno model-test registration (prereg_model_test_<model>_20261120/pheno): the 167 clause-conflict Test points, N native kept,
S = the resolver r_route_long_nohist@8bc63e67 run with the other model (output folder tagged @<model>), S27 = the stored 27B resolver outputs (frozen 11-15).
Missing or invalid output keeps native. Reads Test labels once, after verify passes (finalize.sh). Aggregates only; cells under 11 masked. Usage: score_pheno_model_test.py PREREG_TASK_DIR"""
import json, os, sys
import numpy as np, pandas as pd
P = os.path.abspath(sys.argv[1]); cfg = json.load(open(os.path.join(P, 'ARMS.json'))); split = cfg['split']; assert cfg['task'] == 'pheno' and split in ('test', 'train')   # train = rehearsal on development outputs (a scratch ARMS.json), never a registration
if split == 'test': assert json.load(open(os.path.join(P, 'MANIFEST.json')))['status'] == 'FROZEN' and os.path.exists(os.path.join(P, 'LABELS_OPENED_AT.txt')), 'only inside finalize.sh'
LAB = os.path.dirname(os.path.dirname(os.path.abspath(__file__))) + '/prompt_lab_20261115'; sys.path.insert(0, LAB); os.chdir(LAB)
import lab, tasks.pheno as T
D = os.environ.get('DUCK_DATA', os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'data')) + '/'; v = lab.load_variant('pheno', 'r_route_long_nohist'); assert v.HASH == '8bc63e67'
TAGS = {'S': '@' + cfg['model'], 'S27': ''}; dirs = {}
for a, t in TAGS.items(): lab.TAG = t; dirs[a] = lab.vdir('pheno', v, split); assert dirs[a] in cfg['lab_dirs'], dirs[a]
Pt = T.points(split).set_index('key'); y = pd.read_parquet(D + split + '/phenotyping/targets.parquet', columns=['case_key', 'y_true']); y['case_key'] = y.case_key.astype(str); y = y.set_index('case_key').y_true
rec = []; miss = {a: 0 for a in TAGS}; bad = {a: 0 for a in TAGS}
for k, r in Pt.iterrows():
    nat = bool(r.native_positive); t = bool(int(np.asarray(y[r.case_key]).ravel()[int(r.target_index)])); row = {'sid': int(r.subject_id), 'label': r.label, 'y': t, 'dN': nat}
    for a in TAGS:
        f = os.path.join(dirs[a], k + '.json'); dec = nat
        if os.path.exists(f):
            try: z = v.conclude(json.load(open(f))['out'], T.bundle(split, k)); assert z in ('positive', 'negative', 'leave'); dec = nat if z == 'leave' else z == 'positive'
            except Exception: bad[a] += 1
        else: miss[a] += 1
        row['d' + a] = dec
    rec.append(row)
Dd = pd.DataFrame(rec); yb = Dd.y.to_numpy(); ok = {a: (Dd['d' + a].to_numpy() == yb) for a in ('N', 'S', 'S27')}; m = lambda n: int(n) if n == 0 or n >= 11 else '<11'
f = lambda a, b: lab.boot(ok[a].astype(float) - ok[b].astype(float), Dd.sid.values)
def sd(a, b, mk): return lab.boot(Dd['d' + a].to_numpy()[mk].astype(float) - Dd['d' + b].to_numpy()[mk].astype(float), Dd.sid.values[mk])
res = {'prereg': os.path.basename(os.path.dirname(P)) + '/pheno', 'model': cfg['model'], 'points': len(Dd), 'patients': int(Dd.sid.nunique()), 'coded_positive': m(yb.sum()), 'missing_outputs': miss, 'invalid_outputs': bad,
       'correct': {a: int(ok[a].sum()) for a in ok}, 'changed_vs_N': {a: int((Dd['d' + a] != Dd.dN).sum()) for a in ('S', 'S27')},
       'per100': {'S-N PRIMARY': f('S', 'N'), 'S-S27': f('S', 'S27'), 'S27-N': f('S27', 'N')},
       'sens_spec': {a: {'sens': round(float(Dd['d' + a].to_numpy()[yb].mean()), 3), 'spec': round(float((~Dd['d' + a].to_numpy()[~yb]).mean()), 3)} for a in ok},
       'sens_diff_per100': {'S-N': sd('S', 'N', yb), 'S-S27': sd('S', 'S27', yb)}, 'spec_diff_per100': {'S-N': [-x for x in sd('S', 'N', ~yb)][::1], 'S-S27': [-x for x in sd('S', 'S27', ~yb)][::1]},
       'by_label': {l: {'n': m(len(gp)), **{a: m(int((gp['d' + a] == gp.y).sum())) for a in ('N', 'S', 'S27')}} for l, gp in Dd.groupby('label')}}
for k_ in res['spec_diff_per100']: e, lo, hi = res['spec_diff_per100'][k_]; res['spec_diff_per100'][k_] = [e, min(lo, hi), max(lo, hi)]   # specificity = share of negatives kept negative, so the sign of the positive-call difference flips
res['verdict'] = {'primary_lower_bound_above_0': res['per100']['S-N PRIMARY'][1] > 0}
json.dump(res, open(os.path.join(P, 'RESULT_TEST.json'), 'w'), indent=1); print(json.dumps(res, indent=1))
