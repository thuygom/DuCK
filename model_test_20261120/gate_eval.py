#!/usr/bin/env python3
"""Development gate before a Test registration of another review model (2026-11-21). Train only: never reads a Test label.
Reads the resolver (S) outputs of one model on the first G Train deadlock points per task and writes one PASS / FAIL record.
Criteria, fixed before any run of the model (the same as gpu_queue/prepared_models/run_model.sh since 11-20):
  every task     at least 99% of the G points have an output, and at least 99% of the outputs finished normally (finish_reason stop)
  thinking tasks thinking text present (median > 0) - skipped for a model without a thinking mode (NOTHINK=1)
  LoS, Decomp, Pheno   S - N not below -5 per 100 points (IHM has no performance criterion: the 27B resolver shows no gain there either)
Needs the gate scores written first:  MODEL=<m> ARMS=S0 LIMIT=<G> TAG=_gate score_dkg.py <task> train   for los, decomp, ihm.
Usage: gate_eval.py MODEL G NOTHINK(0|1) OUT_JSON      exit code 0 = PASS, 2 = FAIL"""
import datetime, glob, json, os, statistics as s, sys

R = os.path.dirname(os.path.dirname(os.path.abspath(__file__))) + ''
M, G, NOTHINK, OUT = sys.argv[1], int(sys.argv[2]), sys.argv[3] == '1', sys.argv[4]
res = {'model': M, 'points_per_task': G, 'nothink': NOTHINK, 'split': 'train', 'tasks': {},
       'criteria': '>= 99% of points with an output that finished normally; thinking present on thinking tasks unless the model has none; S-N not below -5 per 100 on LoS, Decomp, Pheno'}
ok = True
for t in ('los', 'decomp', 'ihm'):
    o = [json.load(open(f))['out'] for f in glob.glob(f'{R}/three_arm_20261115/_private/S_think_{t}_train@{M}/*.json')]
    r = json.load(open(f'{R}/dkg_task_20261117/SCORE_{t}_train_off0@{M}_gate.json'))
    th = s.median([x.get('_think_chars', 0) for x in o]) if o else 0
    fin = sum(x.get('_finish') == 'stop' for x in o)
    d = r['per100']['S0-N']
    good = len(o) >= G * .99 and fin >= len(o) * .99 and (th > 0 or NOTHINK) and (t == 'ihm' or d[0] > -5)
    ok &= good
    res['tasks'][t] = {'outputs': len(o), 'finish_stop': fin, 'median_think_chars': th, 'median_sec': s.median([x['_sec'] for x in o if '_sec' in x]) if o else None,
                       'served_model': sorted({str(x.get('_model')) for x in o}), 'points_scored': r['points'], 'correct': r['correct'], 'S-N_per100': d, 'pass': bool(good)}
    print(t, res['tasks'][t], flush=True)
L = f'{R}/prompt_lab_20261115'
sys.path.insert(0, L); os.chdir(L)
import lab, tasks.pheno as T
lab.TAG = '@' + M
v = lab.load_variant('pheno', 'r_route_long_nohist'); d = lab.vdir('pheno', v, 'train')
P = T.points('train').set_index('key'); Lb = T.labels('train')
ks = [f[:-5] for f in os.listdir(d)] if os.path.isdir(d) else []
fixed = broken = bad = 0; fin = 0; served = set()
for k in ks:
    nat = bool(P.at[k, 'native_positive']); y = bool(Lb[k]); out = json.load(open(os.path.join(d, k + '.json')))['out']
    fin += out.get('_finish') == 'stop'; served.add(str(out.get('_model')))
    try:
        z = v.conclude(out, T.bundle('train', k)); dec = nat if z == 'leave' else z == 'positive'
    except Exception:
        bad += 1; dec = nat
    fixed += (dec == y) and (nat != y); broken += (dec != y) and (nat == y)
dp = 100 * (fixed - broken) / max(len(ks), 1)
good = len(ks) >= G * .99 and bad <= len(ks) * .01 and fin >= len(ks) * .99 and dp > -5
ok &= good
res['tasks']['pheno'] = {'outputs': len(ks), 'invalid': bad, 'finish_stop': int(fin), 'served_model': sorted(served), 'fixed': int(fixed), 'broken': int(broken), 'S-N_per100': round(dp, 2), 'pass': bool(good)}
print('pheno', res['tasks']['pheno'], flush=True)
res['pass'] = bool(ok); res['at'] = datetime.datetime.now().isoformat(timespec='seconds')
json.dump(res, open(OUT, 'w'), indent=1)
print('GATE', 'PASS' if ok else 'FAIL', '->', OUT)
sys.exit(0 if ok else 2)
