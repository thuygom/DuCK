"""Model switch for the model-comparison run (2026-11-17, prepared, not run).
The arm runners hard-code the current model; this layer swaps the call without editing them.
  MODELS        name -> served model id
  served()      what the server actually serves (llama.cpp /props model_path, else /v1/models ids). The current 27B server ALSO answers the old
                Flash-Next name as an alias, so the request name proves nothing: assert_served() checks the served model itself and stops on a mismatch.
  call()        streaming chat call (long thinking otherwise trips the relay), JSON schema on the answer, temperature 0, larger output budget.
Extra template kwargs for the 180B server can be given as JSON in THINK_KWARGS (the October config used chat_template_kwargs 'reasoning_effort')."""
import json, os, time
from urllib.request import Request, urlopen
CFG = json.loads(open(os.environ.get('DUCK_LLM_CONFIG', os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'llm_config.json'))).read())
MODELS = {'27b': 'qwen3.8-27b-atdev', 'flashnext': 'treet-qwen3.8-flash-next', 'baichuan': 'baichuan', 'medgemma': 'medgemma'}   # 11-20: Baichuan-M2-32B and MedGemma 27B (vLLM relay, served ids as in key/local_llm_{baichuan,medgemma}.json)
EXPECT = {'27b': ('27b',), 'flashnext': ('flash',), 'baichuan': ('baichuan',), 'medgemma': ('medgemma',)}
# How each server switches thinking. Qwen: chat_template_kwargs enable_thinking. Baichuan: thinking_mode on/off (October config). MedGemma has no thinking mode: nothing is sent and think=True cannot be honoured.
THINK_KW = {'baichuan': lambda think: {'thinking_mode': 'on' if think else 'off'}, 'medgemma': lambda think: {}}

def _get(path):
    base = CFG['base_url'].rstrip('/'); base = base[:-3] if base.endswith('/v1') else base
    with urlopen(Request(base + path, headers={'User-Agent': 'evidar-research-client/1.0', 'Authorization': 'Bearer ' + open(CFG['token_file']).read().strip()}), timeout=60) as r: return json.load(r)

def served():
    out = {}
    try: out['props_model_path'] = str(_get('/props').get('model_path', ''))
    except Exception as e: out['props_error'] = repr(e)[:120]
    try: out['models'] = [m.get('id') for m in _get('/v1/models').get('data', [])]
    except Exception as e: out['models_error'] = repr(e)[:120]
    return out

def assert_served(model):
    s = served(); txt = (s.get('props_model_path', '') + ' ' + ' '.join(s.get('models') or [])).lower()
    ok = any(k in txt for k in EXPECT[model]) and not (model == 'flashnext' and '27b' in txt)
    if not ok and os.environ.get('SERVED_CONFIRMED') == model: s['confirmed_by_operator'] = True; return s   # model ids alone cannot tell (aliases): set SERVED_CONFIRMED=<model> only after the operator confirms the switch
    assert ok, f'server does not serve {model} (or it cannot be told from the model ids): {s}'
    return s

def call(system, user, schema, max_tokens=12000, name='judgment', model='flashnext', think=True):
    base = CFG['base_url'].rstrip('/'); url = base + ('/chat/completions' if base.endswith('/v1') else '/v1/chat/completions')
    kw = THINK_KW[model](think) if model in THINK_KW else {'enable_thinking': bool(think)}; kw.update(json.loads(os.environ.get('THINK_KWARGS', '{}')))
    body = json.dumps({'model': MODELS[model], 'temperature': 0, 'max_tokens': max_tokens, 'stream': True, **({'chat_template_kwargs': kw} if kw else {}),
                       'messages': [{'role': 'system', 'content': system}, {'role': 'user', 'content': user}],
                       'response_format': {'type': 'json_schema', 'json_schema': {'name': name, 'schema': schema, 'strict': True}}}).encode()
    err = None
    for _ in range(3):
        try:
            t0 = time.time(); content, think_n, fin, served_model = [], 0, None, None
            with urlopen(Request(url, data=body, headers={'Content-Type': 'application/json', 'Accept': 'text/event-stream', 'User-Agent': 'evidar-research-client/1.0',
                                                          'Authorization': 'Bearer ' + open(CFG['token_file']).read().strip()}), timeout=3600) as r:
                for raw in r:
                    line = raw.decode('utf-8', 'replace').strip()
                    if not line.startswith('data:'): continue
                    d = line[5:].strip()
                    if d == '[DONE]': break
                    js = json.loads(d); served_model = js.get('model') or served_model; ch = (js.get('choices') or [{}])[0]; delta = ch.get('delta') or {}
                    if delta.get('content'): content.append(delta['content'])
                    think_n += len(delta.get('reasoning_content') or delta.get('reasoning') or ''); fin = ch.get('finish_reason') or fin
            c = ''.join(content).split('</think>')[-1].strip()
            out = json.loads(c); out.update(_sec=round(time.time() - t0, 2), _think_chars=think_n, _finish=fin, _model=served_model); return out
        except Exception as e: err = repr(e)[:200]; time.sleep(5)
    return {'error': err}
