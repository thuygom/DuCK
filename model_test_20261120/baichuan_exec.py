#!/usr/bin/env python3
"""Baichuan-M2-32B dedicated execution wrapper (2026-11-20).
Leaves model_switch.py, prog_think.py, lab_model.py, run_dkg.py and all other pinned files 100% untouched on disk
so existing registrations (e.g. prereg_reserve_confirm_20261120, prereg_model_test_flashnext_20261120) never fail verification.
Pre-loads model_switch in sys.modules with MODELS['baichuan'] = 'baichuan-m2-32b' (or BAICHUAN_MODEL_ID), then runs the target script via runpy.
Usage: MODEL=baichuan python3 baichuan_exec.py /path/to/script.py [args ...]"""
import json, os, runpy, sys, time
from urllib.request import Request, urlopen

RT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))) + ''
sys.path.insert(0, os.path.join(RT, 'dkg_task_20261117'))
import model_switch as MS

BAICHUAN_ID = os.environ.get('BAICHUAN_MODEL_ID', 'baichuan-m2-32b')
MS.MODELS['baichuan'] = BAICHUAN_ID
MS.EXPECT['baichuan'] = ('baichuan',)

_orig_call = MS.call

def _baichuan_call(system, user, schema, max_tokens=12000, name='judgment', model='baichuan', think=True):
    if model != 'baichuan':
        return _orig_call(system, user, schema, max_tokens=max_tokens, name=name, model=model, think=think)
    base = MS.CFG['base_url'].rstrip('/')
    url = base + ('/chat/completions' if base.endswith('/v1') else '/v1/chat/completions')
    kw = MS.THINK_KW['baichuan'](think)
    kw.update(json.loads(os.environ.get('THINK_KWARGS', '{}')))
    body = json.dumps({
        'model': MS.MODELS['baichuan'],
        'temperature': 0,
        'max_tokens': max_tokens,
        'stream': True,
        **({'chat_template_kwargs': kw} if kw else {}),
        'messages': [{'role': 'system', 'content': system}, {'role': 'user', 'content': user}],
        'response_format': {'type': 'json_schema', 'json_schema': {'name': name, 'schema': schema, 'strict': True}},
    }).encode()
    err = None
    for _ in range(3):
        try:
            t0 = time.time()
            content, think_n, fin, served_model = [], 0, None, None
            with urlopen(
                Request(
                    url,
                    data=body,
                    headers={
                        'Content-Type': 'application/json',
                        'Accept': 'text/event-stream',
                        'User-Agent': 'evidar-research-client/1.0',
                        'Authorization': 'Bearer ' + open(MS.CFG['token_file']).read().strip(),
                    },
                ),
                timeout=3600,
            ) as r:
                for raw in r:
                    line = raw.decode('utf-8', 'replace').strip()
                    if not line.startswith('data:'):
                        continue
                    d = line[5:].strip()
                    if d == '[DONE]':
                        break
                    js = json.loads(d)
                    served_model = js.get('model') or served_model
                    ch = (js.get('choices') or [{}])[0]
                    delta = ch.get('delta') or {}
                    if delta.get('content'):
                        content.append(delta['content'])
                    think_n += len(delta.get('reasoning_content') or delta.get('reasoning') or '')
                    fin = ch.get('finish_reason') or fin
            full = ''.join(content)
            if '</think>' in full:
                pre, post = full.split('</think>', 1)
                if think_n == 0:
                    think_n = len(pre.replace('<think>', '').strip())
                c = post.strip()
            else:
                c = full.strip()
            out = json.loads(c)
            out.update(_sec=round(time.time() - t0, 2), _think_chars=think_n, _finish=fin, _model=served_model)
            return out
        except Exception as e:
            err = repr(e)[:200]
            time.sleep(5)
    return {'error': err}

MS.call = _baichuan_call

if __name__ == '__main__':
    assert len(sys.argv) >= 2, 'Usage: baichuan_exec.py /path/to/script.py [args ...]'
    target = os.path.abspath(sys.argv[1])
    target_dir = os.path.dirname(target)
    if target_dir not in sys.path:
        sys.path.insert(0, target_dir)
    sys.argv = sys.argv[1:]
    runpy.run_path(target, run_name='__main__')
