#!/usr/bin/env python
"""Task-agnostic prompt lab: run prompt variants in one thread pool, score on one board."""
import argparse, hashlib, importlib, importlib.util, json, os, random, sys, threading, time
from concurrent.futures import ThreadPoolExecutor
from urllib.request import Request, urlopen
import numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
OUT = os.path.join(HERE, '_private', 'out')
NOTES = os.path.join(HERE, '_private', 'notes')   # writer outputs (may hold patient-level text): <task>/<writer>@<hash8><TAG>/<split>/<key>.json
CFG_PATH = os.environ.get('DUCK_LLM_CONFIG', os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'llm_config.json'))
BACKEND = 'local'; TAG = ''   # the self-hosted server; lab_model.py sets TAG per model
_lock = threading.Lock(); _cur = 0; MAX_CONC = 0

# ---------- loading ----------
def task_mod(task): return importlib.import_module('tasks.' + task)
def variant_names(task):
    d = os.path.join(HERE, 'variants', task)
    return sorted(f[:-3] for f in os.listdir(d) if f.endswith('.py') and not f.startswith('_')) if os.path.isdir(d) else []
def load_variant(task, name):
    p = os.path.join(HERE, 'variants', task, name + '.py')
    spec = importlib.util.spec_from_file_location(f'variants_{task}_{name}', p); m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    m.NAME = name; m.HASH = hashlib.sha256(open(p, 'rb').read()).hexdigest()[:8]
    m.MAXT = getattr(m, 'MAX_TOKENS', 1200); m.NOTE_ = getattr(m, 'NOTE', '')
    m.WRITERS_ = [(w, writer_ident(task, w)) for w in getattr(m, 'WRITERS', [])]   # [(writer name, identity)] in declared order; identity = hash8 of the writer file, plus ~need@hash8 for each NEEDS entry; empty = no writers (directory name unchanged)
    return m
def file_hash(p):
    with open(p, 'rb') as f: return hashlib.sha256(f.read()).hexdigest()[:8]
def writer_path(task, name): return os.path.join(HERE, 'writers', task, name + '.py')
def writer_needs(task, name):
    """NEEDS of a writer (names of other writers of the same task; default empty), read by loading the writer file."""
    return list(load_writer(task, name).NEEDS)
def writer_ident(task, name):
    """directory identity of a writer after the name: hash8 of its own file; with NEEDS: hash8~need1@h1~need2@h2 where h = the needed writer's OWN file hash8 (not its own identity, even if it has NEEDS)."""
    return load_writer(task, name).IDENT
def writer_names(task):
    d = os.path.join(HERE, 'writers', task)
    return sorted(f[:-3] for f in os.listdir(d) if f.endswith('.py') and not f.startswith('_')) if os.path.isdir(d) else []
def load_writer(task, name):
    p = writer_path(task, name); assert os.path.exists(p), f'no writer {task}/{name}'
    spec = importlib.util.spec_from_file_location(f'writers_{task}_{name}', p); m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    m.NAME = name; m.HASH = file_hash(p); m.KIND = 'writer'
    m.NEEDS = list(getattr(m, 'NEEDS', []))
    for n in m.NEEDS: assert n != name and os.path.exists(writer_path(task, n)), f'writer {task}/{name}: NEEDS names unknown writer {n!r}'
    m.IDENT = m.HASH + ''.join(f'~{n}@{file_hash(writer_path(task, n))}' for n in m.NEEDS)   # == writer_ident(); equals HASH when there are no NEEDS
    m.MAXT = getattr(m, 'MAX_TOKENS', 1200); m.NOTE_ = getattr(m, 'NOTE', '')
    return m
def vkey(v): return f'{v.NAME}@{v.HASH}' + ''.join(f'~{w}@{h}' for w, h in v.WRITERS_)   # directory-name stem; writers' identities are part of it
def vdir(task, v, split): return os.path.join(OUT, task, vkey(v) + TAG, split)
def ndir(task, w, split): return os.path.join(NOTES, task, f'{w.NAME}@{w.IDENT}{TAG}', split)
def notes_of(task, v, split, key):
    """rendered notes of the variant's writers (current hashes, current backend TAG) for one point, or None when any is missing."""
    out = {}
    for w, h in v.WRITERS_:
        p = os.path.join(NOTES, task, f'{w}@{h}{TAG}', split, key + '.json')
        if not os.path.exists(p): return None
        with open(p) as f: out[w] = json.load(f)['rendered']
    return out
def mkdirs(path, root):
    """create path (and missing parents below root) with mode 700."""
    todo = []
    while not os.path.isdir(path) and os.path.abspath(path) != os.path.abspath(root): todo.append(path); path = os.path.dirname(path)
    for d in reversed(todo):
        os.makedirs(d, mode=0o700, exist_ok=True); os.chmod(d, 0o700)
def pick(task, spec): return variant_names(task) if spec in (None, 'all') else [s for s in spec.split(',') if s]
def pick_writers(task, spec): return writer_names(task) if spec in (None, 'all') else [s for s in spec.split(',') if s]
def note_txt(v): return v.NOTE_ + (f" [writers: {', '.join(w for w, _ in v.WRITERS_)}]" if v.WRITERS_ else '')
def folds(f): assert set(f) <= set('AB') and f, 'FOLD must be A, B or AB'; return set(f)

# ---------- LLM ----------
def fake(v, key, schema):
    rng = random.Random(int(hashlib.sha256(f'{getattr(v, "KIND", "")}{v.NAME}|{key}'.encode()).hexdigest(), 16))   # variants have no KIND: their fake seeds are unchanged
    def g(s):
        if 'enum' in s: return rng.choice(s['enum'])
        t = s.get('type')
        if t == 'boolean': return rng.random() < .5
        if t == 'integer': return rng.randint(0, 10)
        if t == 'number': return round(rng.random(), 4)
        if t == 'array': return [g(s.get('items', {'type': 'string'})) for _ in range(rng.randint(1, 2))]
        if t == 'object': return {k: g(sub) for k, sub in s.get('properties', {}).items()}
        return 'fake-' + hex(rng.getrandbits(24))[2:]
    out = g(schema); out['_sec'] = round(0.05 + rng.random() * .1, 2); return out

def call(v, user, key):
    """one LLM call for a variant or a writer (anything with NAME, SYSTEM, SCHEMA, MAXT[, THINK]); same backends, retries and error dict for both."""
    global _cur, MAX_CONC
    with _lock:
        _cur += 1; MAX_CONC = max(MAX_CONC, _cur)
    try:
        if os.environ.get('LAB_FAKE') == '1':
            time.sleep(0.02); out = fake(v, key, v.SCHEMA); out['_usage'] = {'prompt_tokens': (len(v.SYSTEM) + len(user)) // 4}; return out
        cfg = json.load(open(CFG_PATH)); base = cfg['base_url'].rstrip('/')
        url = base + ('/chat/completions' if base.endswith('/v1') else '/v1/chat/completions')
        body = json.dumps({'model': 'qwen3.8-27b-atdev', 'temperature': 0, 'max_tokens': v.MAXT + (6000 if getattr(v, 'THINK', False) else 0), 'chat_template_kwargs': {'enable_thinking': bool(getattr(v, 'THINK', False))},
                           'messages': [{'role': 'system', 'content': v.SYSTEM}, {'role': 'user', 'content': user}],
                           'response_format': {'type': 'json_schema', 'json_schema': {'name': 'judgment', 'schema': v.SCHEMA, 'strict': True}}}).encode(); err = None
        for _ in range(4):
            try:
                t0 = time.time()
                hdr = {'Content-Type': 'application/json', 'User-Agent': 'evidar-research-client/1.0', 'Authorization': 'Bearer ' + open(cfg['token_file']).read().strip()}
                with urlopen(Request(url, data=body, headers=hdr), timeout=300) as r:
                    js = json.load(r); out = json.loads(js['choices'][0]['message']['content'])
                    out['_sec'] = round(time.time() - t0, 2); out['_usage'] = js.get('usage'); return out
            except Exception as e: err = repr(e)[:200]; time.sleep(4)
        return {'error': err}
    finally:
        with _lock: _cur -= 1

# ---------- run ----------
def cmd_run(a):
    T = task_mod(a.task); P = T.points(a.split); P = P[P.fold.isin(folds(a.fold))]
    keys = sorted(P.key, key=lambda k: hashlib.sha256(f'lab-order|{k}'.encode()).hexdigest())   # --limit takes a hash-ordered sample, not the first rows (the roster is ordered by label)
    keys = keys[:a.limit] if a.limit else keys
    V = [load_variant(a.task, n) for n in pick(a.task, a.variants)]
    for v in V: os.makedirs(vdir(a.task, v, a.split), mode=0o700, exist_ok=True)
    stats = {v.NAME: {'calls': 0, 'cached': 0, 'errors': 0, 'missing_notes': 0, 'secs': [], 'toks': []} for v in V}
    jobs = [(v, k) for k in keys for v in V]  # interleaved: every variant progresses together
    def work(job):
        v, k = job; s = stats[v.NAME]; dest = os.path.join(vdir(a.task, v, a.split), k + '.json'); notes = None
        if v.WRITERS_:
            notes = notes_of(a.task, v, a.split, k)
            if notes is None: s['missing_notes'] += 1; return
        if os.path.exists(dest):
            r = json.load(open(dest))['out']; s['cached'] += 1
        else:
            b = T.bundle(a.split, k)
            if notes is not None: b = {**b, 'notes': notes}   # in memory only; the bundle on disk is never modified
            user = v.build_user(b); r = call(v, user, k); s['calls'] += 1
            if 'error' in r:
                s['errors'] += 1; s.setdefault('first_error', r['error']); return
            fd = os.open(dest, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
            with os.fdopen(fd, 'w') as f: json.dump({'key': k, 'variant': v.NAME, 'hash': v.HASH, 'out': r, 'chars_user': len(user)}, f)
        if '_sec' in r: s['secs'].append(r['_sec'])
        pt = (r.get('_usage') or {}).get('prompt_tokens')
        if pt is not None: s['toks'].append(pt)
    t0 = time.time(); W = int(os.environ.get('WORKERS', '12' if BACKEND == 'local' else '24')); assert W <= (12 if BACKEND == 'local' else 48), 'the local server has 12 slots'
    with ThreadPoolExecutor(W) as ex: list(ex.map(work, jobs))
    assert MAX_CONC <= W, f'pool exceeded WORKERS: {MAX_CONC} > {W}'
    wall = round(time.time() - t0, 1); med = lambda x: float(np.median(x)) if x else None
    for v in V:
        s = stats[v.NAME]
        print(json.dumps({'variant': vkey(v) + TAG, 'first_error': s.get('first_error'), 'points': len(keys), 'calls': s['calls'], 'cached': s['cached'], 'errors': s['errors'], **({'missing_notes': s['missing_notes']} if v.WRITERS_ else {}), 'wall_sec': wall,
                          'median_sec': med(s['secs']), 'median_prompt_tokens': med(s['toks']), 'max_concurrent': MAX_CONC}))

# ---------- write ----------
def cmd_write(a):
    T = task_mod(a.task); P = T.points(a.split); P = P[P.fold.isin(folds(a.fold))]
    keys = sorted(P.key, key=lambda k: hashlib.sha256(f'lab-order|{k}'.encode()).hexdigest())   # same hash-ordered --limit rule as run
    keys = keys[:a.limit] if a.limit else keys
    Wd = {}; asked = pick_writers(a.task, a.writers)
    def need(n):   # load a writer and, recursively, everything it NEEDS
        if n not in Wd:
            Wd[n] = load_writer(a.task, n)
            for m in Wd[n].NEEDS: need(m)
    for n in asked: need(n)
    added = sorted(n for n in Wd if n not in asked)
    if added: print(json.dumps({'auto_added_needs': added, 'for': asked}))
    stage = {}   # topological level: 0 = no NEEDS, else 1 + the deepest needed writer; a cycle is an error
    def lvl(n, path=()):
        assert n not in path, f'NEEDS cycle: {" -> ".join(path + (n,))}'
        if n not in stage: stage[n] = 1 + max((lvl(m, path + (n,)) for m in Wd[n].NEEDS), default=-1)
        return stage[n]
    for n in Wd: lvl(n)
    stages = [[Wd[n] for n in sorted(Wd) if stage[n] == L] for L in range(max(stage.values()) + 1)] if Wd else []
    for w in Wd.values(): mkdirs(ndir(a.task, w, a.split), HERE)
    stats = {w.NAME: {'calls': 0, 'cached': 0, 'errors': 0, 'missing_needs': 0, 'secs': [], 'toks': []} for w in Wd.values()}
    def needs_of(w, k):
        """rendered notes of the writers w NEEDS (their current identities, current TAG) for one point, or None when any is missing."""
        out = {}
        for n in w.NEEDS:
            p = os.path.join(ndir(a.task, Wd[n], a.split), k + '.json')
            if not os.path.exists(p): return None
            with open(p) as f: out[n] = json.load(f)['rendered']
        return out
    def work(job):
        w, k = job; s = stats[w.NAME]; dest = os.path.join(ndir(a.task, w, a.split), k + '.json')
        if os.path.exists(dest): s['cached'] += 1; return
        notes = None
        if w.NEEDS:
            notes = needs_of(w, k)
            if notes is None: s['missing_needs'] += 1; return   # needed note missing or errored: skipped, not an error, no call
        b = T.bundle(a.split, k)
        if notes is not None: b = {**b, 'notes': notes}   # in memory only
        user = w.build_user(b); r = call(w, user, k); s['calls'] += 1
        if 'error' in r: s['errors'] += 1; s.setdefault('first_error', r['error']); return
        try: rendered = w.render(r, b); assert isinstance(rendered, str)
        except Exception as e: s['errors'] += 1; s.setdefault('first_error', 'render: ' + repr(e)[:200]); return
        fd = os.open(dest, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        with os.fdopen(fd, 'w') as f: json.dump({'key': k, 'writer': w.NAME, 'hash': w.HASH, 'out': r, 'rendered': rendered, 'chars': len(rendered)}, f)
        if '_sec' in r: s['secs'].append(r['_sec'])
        pt = (r.get('_usage') or {}).get('prompt_tokens')
        if pt is not None: s['toks'].append(pt)
    t0 = time.time(); W = int(os.environ.get('WORKERS', '12' if BACKEND == 'local' else '24')); assert W <= (12 if BACKEND == 'local' else 48), 'the local server has 12 slots'
    walls = {}
    with ThreadPoolExecutor(W) as ex:   # one pool; a stage finishes before the next one starts
        for L, ws in enumerate(stages):
            ts = time.time(); list(ex.map(work, [(w, k) for k in keys for w in ws]))   # interleaved within the stage
            walls[L] = round(time.time() - ts, 1)
    assert MAX_CONC <= W, f'pool exceeded WORKERS: {MAX_CONC} > {W}'
    med = lambda x: float(np.median(x)) if x else None
    for L, ws in enumerate(stages):
        for w in ws:
            s = stats[w.NAME]
            print(json.dumps({'stage': L, 'writer': f'{w.NAME}@{w.IDENT}{TAG}', 'first_error': s.get('first_error'), 'points': len(keys), 'calls': s['calls'], 'cached': s['cached'], 'errors': s['errors'], **({'missing_needs': s['missing_needs']} if w.NEEDS else {}), 'wall_sec': walls[L],
                              'median_sec': med(s['secs']), 'median_prompt_tokens': med(s['toks']), 'max_concurrent': MAX_CONC}))

# ---------- score ----------
def boot(diff, subj, n=1000, seed=20261115):
    """per-100 mean difference with patient-grouped bootstrap; diff, subj are arrays."""
    u, inv = np.unique(subj, return_inverse=True); S = np.bincount(inv, weights=diff); C = np.bincount(inv).astype(float)
    rng = np.random.default_rng(seed); idx = rng.integers(0, len(u), size=(n, len(u)))
    est = S.sum() / C.sum() * 100; r = S[idx].sum(1) / C[idx].sum(1) * 100
    return [round(float(est), 2), round(float(np.percentile(r, 2.5)), 2), round(float(np.percentile(r, 97.5)), 2)]

def counts(d):
    return {'points': int(len(d)), 'correct_leave': int(d.cl.sum()), 'correct_variant': int(d.cv.sum()), 'overturned': int((d.dec != d.nat).sum()),
            'fixed': int((~d.cl & d.cv).sum()), 'broken': int((d.cl & ~d.cv).sum())}

def cmd_score(a):
    T = task_mod(a.task); P = T.points(a.split); P = P[P.fold.isin(folds(a.fold))].set_index('key'); L = T.labels(a.split)
    rows = {}; bundles = {}
    for n in pick(a.task, a.variants):
        v = load_variant(a.task, n); d = vdir(a.task, v, a.split)
        if not os.path.isdir(d): continue
        recs = []; secs = []; toks = []; nerr = 0
        for f in sorted(os.listdir(d)):
            k = f[:-5]
            if k not in P.index: continue
            c = json.load(open(os.path.join(d, f))); o = c['out']
            if k not in bundles: bundles[k] = T.bundle(a.split, k)
            bk = bundles[k]
            if v.WRITERS_: bk = {**bk, 'notes': notes_of(a.task, v, a.split, k) or {}}   # conclude() may read notes; copy, never mutate the shared bundle
            nat = bool(P.at[k, 'native_positive'])
            try:
                z = v.conclude(o, bk); assert z in ('positive', 'negative', 'leave'); dec = nat if z == 'leave' else z == 'positive'
            except Exception: nerr += 1; dec = nat
            y = bool(L[k]); recs.append((k, int(P.at[k, 'subject_id']), P.at[k, 'label'], nat, dec, nat == y, dec == y))
            if '_sec' in o: secs.append(o['_sec'])
            pt = (o.get('_usage') or {}).get('prompt_tokens')
            if pt is not None: toks.append(pt)
        if not recs: continue
        D = pd.DataFrame(recs, columns=['key', 'sid', 'label', 'nat', 'dec', 'cl', 'cv']).set_index('key'); D['diff'] = D.cv.astype(float) - D.cl.astype(float)
        r = counts(D); r['diff_vs_leave_per100'] = boot(D['diff'].values, D.sid.values); r['conclude_errors'] = nerr
        r['by_label'] = {lab: counts(g) for lab, g in D.groupby('label')}
        r['median_sec'] = float(np.median(secs)) if secs else None; r['median_prompt_tokens'] = float(np.median(toks)) if toks else None
        r['note'] = note_txt(v); rows[n] = (r, D)
    if a.base:
        if a.base not in rows: sys.exit(f'base variant {a.base} has no cached outputs')
        B = rows[a.base][1]
        for n, (r, D) in rows.items():
            if n == a.base: continue
            j = D.index.intersection(B.index)
            if len(j): r['diff_vs_base_per100'] = boot((D.loc[j, 'cv'].astype(float) - B.loc[j, 'cv'].astype(float)).values, D.loc[j, 'sid'].values); r['points_vs_base'] = int(len(j))
    res = {n: r for n, (r, _) in sorted(rows.items(), key=lambda kv: -kv[1][0]['diff_vs_leave_per100'][0])}
    path = os.path.join(HERE, f'SCOREBOARD_{a.task}_{a.split}_{a.fold}{TAG}.json'); json.dump(res, open(path, 'w'), indent=1)
    hdr = ['variant', 'n', 'leave_ok', 'var_ok', 'over', 'fixed', 'broken', 'vs_leave/100 [lo,hi]'] + (['vs_' + a.base + '/100 [lo,hi]'] if a.base else []) + ['err', 'sec', 'tok', 'note']
    tab = []
    for n, r in res.items():
        e = r['diff_vs_leave_per100']; row = [n, r['points'], r['correct_leave'], r['correct_variant'], r['overturned'], r['fixed'], r['broken'], f'{e[0]:+.2f} [{e[1]:+.2f},{e[2]:+.2f}]']
        if a.base: b = r.get('diff_vs_base_per100'); row.append(f'{b[0]:+.2f} [{b[1]:+.2f},{b[2]:+.2f}]' if b else '-')
        tab.append(row + [r['conclude_errors'], '-' if r['median_sec'] is None else f"{r['median_sec']:.1f}", '-' if r['median_prompt_tokens'] is None else int(r['median_prompt_tokens']), r['note']])
    w = [max(len(str(x[i])) for x in [hdr] + tab) for i in range(len(hdr))]
    for x in [hdr] + tab: print('  '.join(str(c).ljust(w[i]) for i, c in enumerate(x)))
    for n, r in res.items():
        print(f'  {n}: ' + '; '.join(f"{lab} n={c['points']} fixed={c['fixed']} broken={c['broken']}" for lab, c in r['by_label'].items()))
    print('wrote', path)

# ---------- list ----------
def cmd_list(a):
    for n in variant_names(a.task):
        v = load_variant(a.task, n); per = {}
        for sp in ('train', 'valid', 'test'):
            d = vdir(a.task, v, sp); per[sp] = len([f for f in os.listdir(d) if f.endswith('.json')]) if os.path.isdir(d) else 0
        print(f'{vkey(v)}  cached={per}  {note_txt(v)}')
    for n in writer_names(a.task):
        w = load_writer(a.task, n); per = {}
        for sp in ('train', 'valid', 'test'):
            d = ndir(a.task, w, sp); per[sp] = len([f for f in os.listdir(d) if f.endswith('.json')]) if os.path.isdir(d) else 0
        print(f'writer {n}@{w.IDENT}  cached={per}  {w.NOTE_}')

def main():
    p = argparse.ArgumentParser(); s = p.add_subparsers(dest='cmd', required=True)
    r = s.add_parser('run'); [r.add_argument(x) for x in ('task', 'split', 'fold', 'variants')]; r.add_argument('--limit', type=int, default=0); r.set_defaults(f=cmd_run)
    c = s.add_parser('score'); [c.add_argument(x) for x in ('task', 'split', 'fold')]; c.add_argument('variants', nargs='?', default='all'); c.add_argument('--base'); c.set_defaults(f=cmd_score)
    wr = s.add_parser('write'); [wr.add_argument(x) for x in ('task', 'split', 'fold', 'writers')]; wr.add_argument('--limit', type=int, default=0); wr.set_defaults(f=cmd_write)
    l = s.add_parser('list'); l.add_argument('task'); l.set_defaults(f=cmd_list)
    a = p.parse_args(); a.f(a)
if __name__ == '__main__': main()
