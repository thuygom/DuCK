"""Qwen3.8-27B atdev call with thinking ON (2026-11-16 overnight). Same endpoint/key as llm_judge_v4.call; temperature 0; JSON schema on the answer.
Returns parsed answer + _sec, _usage, _think_chars (reasoning text length only; the reasoning text itself is not stored)."""
import os
import json, time
from urllib.request import Request, urlopen
CFG = json.loads(open(os.environ.get('DUCK_LLM_CONFIG', os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'llm_config.json'))).read())
def call(system, user, schema, max_tokens=12000, name='judgment'):
    base = CFG['base_url'].rstrip('/'); url = base + ('/chat/completions' if base.endswith('/v1') else '/v1/chat/completions')
    body = json.dumps({'model': 'qwen3.8-27b-atdev', 'temperature': 0, 'max_tokens': max_tokens, 'chat_template_kwargs': {'enable_thinking': True},
                       'messages': [{'role': 'system', 'content': system}, {'role': 'user', 'content': user}],
                       'response_format': {'type': 'json_schema', 'json_schema': {'name': name, 'schema': schema, 'strict': True}}}).encode()
    err = None
    for _ in range(4):
        try:
            t0 = time.time()
            with urlopen(Request(url, data=body, headers={'Content-Type': 'application/json', 'User-Agent': 'evidar-research-client/1.0', 'Authorization': 'Bearer ' + open(CFG['token_file']).read().strip()}), timeout=1800) as r:
                js = json.load(r); msg = js['choices'][0]['message']; c = msg.get('content') or ''
                if '</think>' in c: c = c.split('</think>')[-1]
                out = json.loads(c.strip()); out['_sec'] = round(time.time() - t0, 2); out['_usage'] = js.get('usage'); out['_think_chars'] = len(msg.get('reasoning_content') or msg.get('reasoning') or ''); out['_finish'] = js['choices'][0].get('finish_reason'); return out
        except Exception as e: err = repr(e)[:200]; time.sleep(5)
    return {'error': err}
