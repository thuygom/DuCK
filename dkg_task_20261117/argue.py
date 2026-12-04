"""The real SCC operator on the task Dual KG (2026-11-17; answers "what did the strongly-connected-component computation add?").
Per patient, code builds an abstract argumentation framework (Dung 1995) from the Dual KG clauses that HOLD on the record:
  arguments  every holding clause (G+ with its direction, G-)
  attacks    G- -> the G+ it names (undercut, one way); G+ <-> G+ of opposite directions (rebuttal, both ways)
Code settles what the graph settles: the grounded labelling (Caminada 2006): IN if every attacker is OUT, OUT if some attacker is IN, repeated to a fixed point.
What stays UNDEC is split into strongly connected components (Tarjan 1972) of the attack graph restricted to UNDEC; a component with a cycle is a deadlock:
the graph alone cannot decide it, and only there the LLM is asked to resolve, with the Evidence Need of the point.
No outcome, no native output, no fitted weight: the graph is the clauses and their declared attack relations."""
import dkg

def framework(r, task):
    D = dkg.load(task); by = {c['id']: c for c in D['clauses']}; H = [i for i in dkg.holds(r, task)]
    att = {a: set() for a in H}                       # attacker -> targets
    for a in H:
        c = by[a]
        if c['role'] == 'G-' and c['attacks'] in att: att[a].add(c['attacks'])
    gp = [a for a in H if by[a]['role'] == 'G+']
    for a in gp:
        for b in gp:
            if a != b and by[a]['direction'] != by[b]['direction']: att[a].add(b)
    return by, H, att

def grounded(H, att):
    attackers = {a: {b for b in H if a in att[b]} for a in H}; lab = {a: 'UNDEC' for a in H}; changed = True
    while changed:
        changed = False
        for a in H:
            if lab[a] != 'UNDEC': continue
            if all(lab[b] == 'OUT' for b in attackers[a]): lab[a] = 'IN'; changed = True
            elif any(lab[b] == 'IN' for b in attackers[a]): lab[a] = 'OUT'; changed = True
    return lab

def sccs(nodes, att):
    """Tarjan on the attack graph restricted to `nodes`; returns components that contain a cycle (size >= 2, or a self-attack)."""
    idx, low, on, st, out, n = {}, {}, set(), [], [], [0]
    def visit(v):
        idx[v] = low[v] = n[0]; n[0] += 1; st.append(v); on.add(v)
        for w in att[v]:
            if w not in nodes: continue
            if w not in idx: visit(w); low[v] = min(low[v], low[w])
            elif w in on: low[v] = min(low[v], idx[w])
        if low[v] == idx[v]:
            comp = []
            while True:
                w = st.pop(); on.discard(w); comp.append(w)
                if w == v: break
            if len(comp) > 1 or v in att[v]: out.append(sorted(comp))
    for v in sorted(nodes):
        if v not in idx: visit(v)
    return out

def analyse(r, task):
    by, H, att = framework(r, task); lab = grounded(H, att); und = {a for a in H if lab[a] == 'UNDEC'}
    return {'holding': H, 'IN': [a for a in H if lab[a] == 'IN'], 'OUT': [a for a in H if lab[a] == 'OUT'], 'deadlocks': sccs(und, att), 'by': by}

def text(r, task):
    A = analyse(r, task); by = A['by']
    line = lambda a: f"[{a}] {by[a]['premise']}" + (f" -> argues {by[a]['direction']}" if by[a]['role'] == 'G+' else f" -> attacks [{by[a]['attacks']}]")
    L = ['Argument graph of this patient\'s Dual KG clauses (computed by code: grounded semantics, then strongly connected components):']
    L.append('Settled by the graph - accepted: ' + ('; '.join(line(a) for a in A['IN'] if by[a]['role'] == 'G+') or 'none') + '.')
    L.append('Settled by the graph - defeated: ' + ('; '.join(f'[{a}]' for a in A['OUT']) or 'none') + '.')
    if A['deadlocks']:
        for k, comp in enumerate(A['deadlocks'], 1):
            L.append(f'Deadlock {k} (a strongly connected component of mutual attacks that the graph cannot settle): ' + '; '.join(line(a) for a in comp) + '.')
    else: L.append('The graph settles every holding clause: no deadlock at this point.')
    return '\n'.join(L)

SYSTEM_SCC = ("SCC review. Code has built the argument graph of the task's clauses that hold for this patient and settled what the graph can settle. "
              "Where a deadlock is listed, its clauses attack each other in a cycle, so none of them can be accepted first: resolve each deadlock from the record and the fetched evidence - "
              "decide which clause the patient's findings actually support - and then give your estimate for the patient as a whole. "
              "Clauses the graph has settled stay settled; where no deadlock is listed, judge from the accepted clauses and the record.\n")

def graph_mask(F, task):
    """True where the task's argument graph leaves at least one deadlock (an undecided strongly connected component): the points where SCC opens."""
    import numpy as np
    return np.array([len(analyse(F.iloc[i], task)['deadlocks']) > 0 for i in range(len(F))], dtype=bool)

# ---- prespecified deadlock conditions as clause pairs (deadlock_pairs.json) ----
import json as _json, os as _os
_PAIRS = _json.load(open(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), 'deadlock_pairs.json')))

def analyse_x(r, task, closed):
    """Same graph as analyse(), plus, for every prespecified deadlock condition closed at the point (names in `closed`), its two readings as opposite-direction G+ clauses."""
    by, H, att = framework(r, task); by = dict(by)
    for d in closed:
        for k, (direc, text) in enumerate(_PAIRS[task].get(d, [])):
            cid = f'pattern.{d}.{"ab"[k]}'; by[cid] = {'id': cid, 'role': 'G+', 'direction': direc, 'strength': 'supporting', 'premise': text}; H = H + [cid]; att[cid] = set()
    gp = [a for a in H if by[a]['role'] == 'G+']
    for a in gp:
        for b in gp:
            if a != b and by[a]['direction'] != by[b]['direction']: att[a].add(b)
    lab = grounded(H, att); und = {a for a in H if lab[a] == 'UNDEC'}
    return {'holding': H, 'IN': [a for a in H if lab[a] == 'IN'], 'OUT': [a for a in H if lab[a] == 'OUT'], 'deadlocks': sccs(und, att), 'by': by}
