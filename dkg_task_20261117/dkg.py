"""Task-specific Dual KG Obligation for the review arms (2026-11-17). Clause files: clauses/<task>.json (knowledge path, WORK_ORDER.md).
  system_text(task)   the task knowledge and every clause (G+: premise -> direction, strength; G-: defeater -> the G+ it attacks).
  holds(r, task)      clause ids whose conditions hold on one patient row (a missing value never satisfies a condition).
  plus_only=True drops every G- clause (the one-sided KG ablation, arm Gp).
  patient_text(r, task) the clauses that hold for this patient now, with G+ clauses marked when a holding G- defeats them.
Conditions are code (the clause's `when` / `when_any`); the LLM only reads the result."""
import json, math, operator, os
H = os.path.dirname(os.path.abspath(__file__))
OPS = {'==': operator.eq, '!=': operator.ne, '<': operator.lt, '<=': operator.le, '>': operator.gt, '>=': operator.ge}
_C = {}

def load(task):
    if task not in _C: _C[task] = json.load(open(os.path.join(H, 'clauses', f'{task}.json')))
    return _C[task]

def _alts(c): return c['when_any'] if 'when_any' in c else [c['when']]

def _ok(r, w):
    v = r.get(w[0]) if hasattr(r, 'get') else r[w[0]]
    if v is None or (isinstance(v, float) and math.isnan(v)): return False
    try: return bool(OPS[w[1]](v, w[2]))
    except TypeError: return False

PATIENT_TEXT_VERSION = 'g-minus-with-target-only-20261118'   # pinned per output folder by run_dkg.py

def holds(r, task):
    return [c['id'] for c in load(task)['clauses'] if any(all(_ok(r, w) for w in alt) for alt in _alts(c))]

def _gp_line(c): return f"- [{c['id']}] {c['premise']} -> argues {c['direction']} ({c['strength']})."

def system_text(task, plus_only=False):
    D = load(task); CL = D['clauses']
    gp = [c for c in CL if c['role'] == 'G+']; gm = [] if plus_only else [c for c in CL if c['role'] == 'G-']
    return (f"Task knowledge (Dual KG Obligation of this task; published criteria, each with the outcome and time frame its source established):\n{D['task_knowledge'].strip()}\n"
            "G+ clauses (a premise that the record can establish, the direction it argues for, and whether it is sufficient on its own or only supporting):\n"
            + '\n'.join(_gp_line(c) for c in gp) + '\n'
            + ("G- clauses (defeaters: when the premise holds, the attacked G+ clause does not establish its direction):\n"
               + '\n'.join(f"- [{c['id']}] {c['premise']} -> attacks [{c['attacks']}]." for c in gm) + '\n' if gm else '')
            + "Code has checked every premise on the record; the clauses that hold for this patient are listed with the patient. A clause that does not hold says nothing about the patient.\n")

def patient_text(r, task, plus_only=False):
    D = load(task); by = {c['id']: c for c in D['clauses']}; h = [i for i in holds(r, task) if not (plus_only and by[i]['role'] == 'G-')]
    gm = [by[i] for i in h if by[i]['role'] == 'G-' and by[i]['attacks'] in h]; defeated = {c['attacks']: c['id'] for c in gm}   # a defeater is shown only when the inference it defeats holds (11-18: before, 2-4 target-less G- per point were listed)
    gp = [by[i] for i in h if by[i]['role'] == 'G+']
    if not gp and not gm: return 'Dual KG obligations that hold for this patient now: none of the task clauses holds.'
    L = ['Dual KG obligations that hold for this patient now (checked by code on the record):']
    L += [_gp_line(c)[:-1] + (f"; defeated here by [{defeated[c['id']]}]." if c['id'] in defeated else '.') for c in gp]
    L += [f"- [{c['id']}] {c['premise']} -> so [{c['attacks']}] does not establish its direction." for c in gm]
    return '\n'.join(L)
