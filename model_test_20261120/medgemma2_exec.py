#!/usr/bin/env python3
"""MedGemma 2 (26B-A4B MoE) execution wrapper (2026-12-05).
No existing file is edited: model_switch.py, prog_think.py, lab_model.py, and files pinned by frozen registrations stay unchanged.
In memory only, before the target script runs, this wrapper:
  - loads the OpenAI-compatible chat-completions endpoint from DUCK_LLM_CONFIG (or llm_config.json at the repository root);
  - registers the model alias 'medgemma2' -> served model ID (MEDGEMMA2_MODEL_ID, default 'medgemma-2-26b-a4b-it-q8_0');
  - configures thinking output switching (MEDGEMMA2_THINK: 'enable_thinking' or 'none').
The underlying call is model_switch.call unchanged: temperature 0, strict JSON schema, streaming.
Usage: MODEL=medgemma2 [MEDGEMMA2_MODEL_ID=<served id>] [MEDGEMMA2_THINK=enable_thinking|none] python3 medgemma2_exec.py /path/to/script.py [args ...]"""
import json, os, runpy, sys

RT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(RT, 'dkg_task_20261117'))
import model_switch as MS

NAME = 'medgemma2'
assert os.environ.get('MODEL') == NAME, 'run with MODEL=medgemma2'
cfg_path = os.environ.get('DUCK_LLM_CONFIG', os.path.join(RT, 'llm_config.json'))
MS.CFG = json.loads(open(cfg_path, encoding='utf-8').read())
MS.MODELS[NAME] = os.environ.get('MEDGEMMA2_MODEL_ID', 'medgemma-2-26b-a4b-it-q8_0')
MS.EXPECT[NAME] = ('medgemma-2-26b',)
THINK = os.environ.get('MEDGEMMA2_THINK', 'enable_thinking')
assert THINK in ('none', 'enable_thinking'), 'MEDGEMMA2_THINK=none|enable_thinking'
MS.THINK_KW[NAME] = (lambda think: {}) if THINK == 'none' else (lambda think: {'enable_thinking': bool(think)})

if __name__ == '__main__':
    assert len(sys.argv) >= 2, 'Usage: medgemma2_exec.py /path/to/script.py [args ...]'
    target = os.path.abspath(sys.argv[1])
    if os.path.dirname(target) not in sys.path:
        sys.path.insert(0, os.path.dirname(target))
    sys.argv = sys.argv[1:]
    runpy.run_path(target, run_name='__main__')
