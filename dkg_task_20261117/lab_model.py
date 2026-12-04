#!/usr/bin/env python3
"""Pheno prompt-lab runs with another model (2026-11-17, prepared, not run). Wraps lab.py without editing it: TAG '@<model>' keeps outputs and
scoreboards apart from the 27B ones, and the local call goes through model_switch (served-model check first). Thinking as the variant says (Pheno: off).
Usage: MODEL=flashnext lab_model.py run pheno train AB g_record,gd_dkg,sd_dkg,r_route_long_nohist [--limit N]   (same arguments as lab.py)"""
import json, os, sys
H = os.path.dirname(os.path.abspath(__file__)); L = os.path.dirname(os.path.dirname(os.path.abspath(__file__))) + '/prompt_lab_20261115'; sys.path[:0] = [L, H]
import lab, model_switch as MS
MODEL = os.environ['MODEL']; assert lab.BACKEND == 'local'
lab.TAG = f'@{MODEL}'
if sys.argv[1:2] == ['run']: print(json.dumps({'served': MS.assert_served(MODEL)}), flush=True)
def call(v, user, key):
    think = bool(getattr(v, 'THINK', False))
    return MS.call(v.SYSTEM, user, v.SCHEMA, max_tokens=v.MAXT + (24000 if think else 2000), model=MODEL, think=think)
lab.call = call
lab.main()
