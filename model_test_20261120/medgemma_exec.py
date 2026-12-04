#!/usr/bin/env python3
"""MedGemma 27B execution wrapper (2026-11-21).
No existing file is edited: model_switch.py, prog_think.py, lab_model.py and the other files pinned by frozen registrations stay as they are on disk.
What this does: maps MODELS['medgemma'] to the id the server really serves (MEDGEMMA_MODEL_ID, default 'medgemma-27b-text-it') in memory, then runs the target script via runpy.
The call itself is model_switch.call, unchanged. For 'medgemma' that call sends no chat_template_kwargs (the model has no thinking mode: THINK_KW['medgemma'] is empty),
temperature 0, a strict JSON schema on the answer and streaming. The runners pass think=True on the three structured tasks; it cannot be honoured and nothing is sent for it.
Request sizes were measured offline before this was written (Gemma-family tokenizer, no call): the largest prompt is about 3,100 tokens (Pheno) and about 1,700 tokens on the
structured tasks, so prompt + output cap (12,000 structured, 2,700 Pheno) stays under the 32,768-token request limit of the server (operator report of 2026-11-21; the October server allowed 25,696).
Usage: MODEL=medgemma [MEDGEMMA_MODEL_ID=<served id>] python3 medgemma_exec.py /path/to/script.py [args ...]"""
import os, runpy, sys

RT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))) + ''
sys.path.insert(0, os.path.join(RT, 'dkg_task_20261117'))
import model_switch as MS

assert os.environ.get('MODEL') == 'medgemma', 'run with MODEL=medgemma'
MS.MODELS['medgemma'] = os.environ.get('MEDGEMMA_MODEL_ID', 'medgemma-27b-text-it')
MS.EXPECT['medgemma'] = ('medgemma',)
assert MS.THINK_KW['medgemma'](True) == {} and MS.THINK_KW['medgemma'](False) == {}, 'medgemma must not receive a thinking switch'

if __name__ == '__main__':
    assert len(sys.argv) >= 2, 'Usage: medgemma_exec.py /path/to/script.py [args ...]'
    target = os.path.abspath(sys.argv[1])
    if os.path.dirname(target) not in sys.path:
        sys.path.insert(0, os.path.dirname(target))
    sys.argv = sys.argv[1:]
    runpy.run_path(target, run_name='__main__')
