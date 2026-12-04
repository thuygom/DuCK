"""General-review arm for the three-arm design (2026-11-16, kept apart from the paper numbers). Copied from r_route_long_nohist, then stripped of every SCC product:
no clause evidence (positive/negative/context observations gathered for the conflict) and no label routing. Gets: label, native opinion, earlier-admission count,
and the general written record (all report and charted text blocks, nurse history). Same decision format (positive / negative / leave)."""

TASK = ("You review one diagnosis label for one ICU admission. The question is whether this condition will be among the diagnoses coded for THIS hospital admission at discharge. "
        "A condition is coded when it was present and was documented or managed during the admission: a chronic condition that is simply still present counts, and so does an episode that occurred and then resolved. "
        "A native model that read only bedside vital-sign series gave a probability; 0.5 or more is its positive decision.\n")
CONFLICT = ("A harness executed two clauses on the record and they conflict: clause A (a diagnostic criterion is met in this admission) argues positive; clause B (the condition was not coded in earlier admissions) argues negative. ")
ROUTE = {'Cardiac_dysrhythmias': ['rhythm_text'], 'Congestive_heart_failure_nonhypertensive': ['cxr_reports', 'bedside_respiratory', 'bedside_circulation'], 'Chronic_kidney_disease': []}
ALL = ['cxr_reports', 'rhythm_text', 'bedside_circulation', 'bedside_respiratory', 'bedside_neurological', 'bedside_abdomen_kidney']
TITLE = {'cxr_reports': 'Chest X-ray report text', 'rhythm_text': 'Heart rhythm as charted at the bedside over time', 'bedside_circulation': 'Circulation findings charted at the bedside', 'bedside_respiratory': 'Respiratory findings charted at the bedside',
         'bedside_neurological': 'Neurological findings charted at the bedside', 'bedside_abdomen_kidney': 'Abdomen and urine findings charted at the bedside', 'admission_history_text': 'Past medical history charted by the nurse at admission'}
QUESTION = {
 'Cardiac_dysrhythmias': ("Was a rhythm disturbance documented during this admission as more than isolated ectopy or artefact - atrial fibrillation or flutter, another sustained or recurrent tachy- or brady-arrhythmia, or a conduction block?",
                          {'documented': 'a rhythm disturbance was charted repeatedly or over a period', 'isolated': 'only isolated ectopic beats, a single entry, or sinus rhythm throughout', 'unclear': 'the record does not show it either way'}),
 'Congestive_heart_failure_nonhypertensive': ("Does the record show the heart-failure syndrome in this admission - pulmonary congestion, oedema or effusions of cardiac origin on imaging or examination, or a known weak heart - rather than a raised natriuretic peptide alone?",
                          {'documented': 'congestion or cardiac failure is described in the reports, the examination or the history', 'isolated': 'the peptide is raised but the lungs and examination do not show failure, or another cause explains it (kidney failure, sepsis, age)', 'unclear': 'the record does not show it either way'}),
 'Chronic_kidney_disease': ("Is chronic kidney disease established for this patient independently of this admission - reduced filtration (eGFR below 60) recorded at least about three months before this admission or outside the hospital, or kidney disease, dialysis or a kidney transplant named in the charted history - rather than reduced filtration that appears only around this admission?",
                          {'documented': 'an earlier low value at least about three months old or outside the hospital, or kidney disease named in the history', 'isolated': 'no earlier low value and none named: the reduction is confined to this admission, or the earlier values were normal', 'unclear': 'the record does not show it either way'})}
CHECK = {
 'Cardiac_dysrhythmias': [('S1', 'atrial fibrillation or flutter charted on many entries or in more than one period of the stay'), ('S2', 'another sustained arrhythmia, a paced rhythm or a conduction block charted'), ('S3', 'an arrhythmia, a pacemaker or an anti-arrhythmic drug named in the charted history or in an earlier admission'),
                          ('D1', 'atrial fibrillation or flutter charted only once or for a short single run, with sinus rhythm for the rest of the stay'), ('D2', 'apart from sinus rhythm only ectopic beats were charted')],
 'Congestive_heart_failure_nonhypertensive': [('S1', 'a chest X-ray report describes pulmonary oedema, vascular congestion or interstitial oedema'), ('S2', 'a chest X-ray report describes an enlarged heart together with pleural effusion'), ('S3', 'crackles charted in the lung sounds'),
                          ('S4', 'heart failure, cardiomyopathy, a reduced ejection fraction or valve disease named in the charted history or in an earlier admission'),
                          ('D1', 'the chest X-ray reports describe clear lungs without oedema or effusion'), ('D2', 'severe kidney failure or dialysis is recorded (it raises the peptide without heart failure)'), ('D3', 'the reports attribute the lung findings to pneumonia, aspiration, ARDS or atelectasis rather than oedema')],
 'Chronic_kidney_disease': [('S1', 'an eGFR below 60 recorded before this admission or outside the hospital, at least about three months earlier'), ('S2', 'chronic kidney disease, dialysis or a kidney transplant named in the charted history or in an earlier admission'), ('S3', 'protein in the urine recorded before this admission'),
                          ('D1', 'the eGFR recorded before this admission or outside the hospital was 60 or more'), ('D2', 'the eGFR rose back toward normal during this admission'), ('D3', 'the low eGFR first appears in this admission and no earlier low value is recorded')]}
def _blocks(b, names):
    out = []
    for n in names:
        t = (b.get('blocks') or {}).get(n) or ''
        if t and t.strip().lower() not in ('not charted', 'none available before the cutoff'): out.append(TITLE[n] + ':\n' + t)
    return '\n\n'.join(out) if out else ''
def _head(b):
    nat = b.get('native') or {}
    return 'Label under review: %s\nNative model: probability %.2f (%s).\nEarlier hospital admissions on record: %s\n\n' % (b.get('label_name') or b.get('label'), float(nat.get('probability', 0.0)), nat.get('decision', '?'), b.get('earlier_admissions', 'unknown'))
def _structured(b, clauses, long):
    bl = dict(b.get('blocks') or {})
    if long:
        assert b.get('blocks_long'), 'this variant needs bundles with blocks_long'
        bl.update(b['blocks_long'])
    if clauses:
        return ('Clause A - the criterion clause, argues POSITIVE:\n%s\nEvidence cited for clause A:\n%s\n\nClause B - the history clause, argues NEGATIVE:\n%s\nEvidence cited for clause B:\n%s\n\nOther recorded context:\n%s\n\n'
                % (b.get('criterion_argument', ''), bl.get('positive_evidence', ''), b.get('history_argument', ''), bl.get('negative_evidence', ''), bl.get('context', '')))
    return 'Recorded findings:\n%s\n%s\n%s\n\n' % (bl.get('positive_evidence', ''), bl.get('negative_evidence', ''), bl.get('context', ''))
def _written(b, routed, hist):
    names = list(ROUTE.get(b.get('label'), ALL)) if routed else list(ALL)
    if hist: names.append('admission_history_text')
    t = _blocks(b, names)
    return ('Written record before the prediction time:\n' + t + '\n') if t else ''
NOTE = 'GENERAL review: no clause evidence, no routing, all written record'
SYSTEM = (TASK + "Re-review the label for this admission from the record below. Answer 'positive' or 'negative' when the record settles it, and 'leave' (keep the native decision) when it does not.\n" + 'Return JSON only: {"decision": "positive" | "negative" | "leave", "reason": "one or two sentences"}.')
SCHEMA = {'type': 'object', 'additionalProperties': False, 'required': ['decision', 'reason'], 'properties': {'decision': {'type': 'string', 'enum': ['positive', 'negative', 'leave']}, 'reason': {'type': 'string'}}}
MAX_TOKENS = 700
THINK = False
def build_user(b):
    u = _head(b) + _written(b, False, True)
    return u
def conclude(out, b):
    return out['decision']
