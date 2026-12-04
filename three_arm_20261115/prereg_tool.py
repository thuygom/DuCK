#!/usr/bin/env python3
"""Preregistration helper for the 11-16 thinking-ON Test runs. FILES.json in a prereg folder lists the frozen code/data files; ARMS.json lists the output folders.
  freeze DIR FROZEN_DESIGN   hash files (before any Test LLM call)
  freeze DIR FROZEN          hash files again (must equal the design hashes) + every arm's Test output folder
  verify DIR                 recompute; exit 1 on any difference (finalize.sh calls this before reading labels)"""
import datetime, hashlib, json, os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
def sha(p): return hashlib.sha256(open(p, 'rb').read()).hexdigest()
def tree(d): return hashlib.sha256('\n'.join('%s %s' % (f, sha(os.path.join(d, f))) for f in sorted(os.listdir(d))).encode()).hexdigest()
def files(P): return [os.path.join(P, f) for f in ('PREREG.md', 'ARMS.json', 'FILES.json', 'finalize.sh')] + json.load(open(os.path.join(P, 'FILES.json')))
def folders(P): a = json.load(open(os.path.join(P, 'ARMS.json'))); return [os.path.join(HERE, '_private', d) for d in a['arms'].values()] if a.get('outputs_under') != 'lab' else a['lab_dirs']
def freeze(P, status):
    mf = os.path.join(P, 'MANIFEST.json'); F = {f: sha(f) for f in files(P)}
    if status == 'FROZEN':
        old = json.load(open(mf)); assert old['status'] == 'FROZEN_DESIGN', 'design must be frozen first'
        changed = [f for f, h in old['files'].items() if F.get(f) != h]; assert not changed, f'design files changed since FROZEN_DESIGN: {changed}'
        m = {**old, 'status': 'FROZEN', 'outputs_frozen_at': datetime.datetime.now().isoformat(timespec='seconds'), 'folders': {d: tree(d) for d in folders(P)}, 'outputs': {d: len(os.listdir(d)) for d in folders(P)}}
    else:
        m = {'status': status, 'design_frozen_at': datetime.datetime.now().isoformat(timespec='seconds'), 'files': F}
    json.dump(m, open(mf, 'w'), indent=1); print(status, {k: v for k, v in m.items() if k in ('design_frozen_at', 'outputs_frozen_at', 'outputs')})
def verify(P):
    m = json.load(open(os.path.join(P, 'MANIFEST.json'))); assert m['status'] == 'FROZEN'
    bad = [p for p, h in m['files'].items() if sha(p) != h] + [d for d, h in m['folders'].items() if tree(d) != h]
    print(json.dumps({'checked': len(m['files']) + len(m['folders']), 'changed': bad})); sys.exit(1 if bad else 0)
if __name__ == '__main__':
    cmd, P = sys.argv[1], os.path.abspath(sys.argv[2])
    freeze(P, sys.argv[3]) if cmd == 'freeze' else verify(P)
