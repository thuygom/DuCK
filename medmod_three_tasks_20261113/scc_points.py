#!/usr/bin/env python3
"""SCC points of the prognosis judgment (definition kept from the user, 11-11: SCC = resolution of a deadlock, a cycle).
Layer: the judgment over the bedside state. Nodes = present findings. Edge A -> B = 'the meaning of A depends on B' (clinical
knowledge, fixed here, not fitted). An SCC is a set of present findings whose meanings depend on each other in a cycle, so no one of
them can be weighed first; a first-pass judgment weighs them one by one anyway. The SCC operator weighs the cycle jointly.
Cycles specified (each closes only when every node is present in the row):
  C1 consciousness   low GCS (<9) -> sedation (RASS <= -3) -> invasive ventilation now -> low GCS (intubated for airway / sedated because ventilated)
  C2 perfusion       lactate >= 4 -> vasopressor running -> low MAP (<65 in last 6 h) -> lactate (lactate guides resuscitation; epinephrine raises lactate)
  C3 kidney          creatinine >= 2 -> chronic kidney disease coded earlier -> renal replacement or urine < 500 -> creatinine (acute on chronic or baseline)
  C4 native opinion  native alarm (>= .5 / native most-likely bucket long) -> its inputs distorted by sedation and ventilation (C1 nodes) -> native
  C5 trajectory      severity high (SOFA >= 10) -> improving (SOFA fell >= 2 or support weaned) -> severity (is the high score the past or the present?)
Returns, per row, the list of closed cycles."""
import numpy as np, pandas as pd
def cycles(F, task):
    sed = F.rass_last.fillna(0) <= -3; vent = F.invasive_ventilation_at_cutoff == 1; lowgcs = F.gcs_min_24h.fillna(15) < 9
    out = {}
    out['C1_consciousness'] = lowgcs & sed & vent
    out['C2_perfusion'] = (F.lactate_max_24h.fillna(0) >= 4) & (F.vasopressor_running_at_cutoff == 1) & (F.map_min_last6h.fillna(80) < 65)
    out['C3_kidney'] = (F.creatinine_max_24h.fillna(0) >= 2) & (F.hx_chronic_kidney_disease_or_dialysis == 1) & ((F.renal_replacement_24h == 1) | (F.urine_ml_24h.fillna(9999) < 500))
    if task == 'los': nat = F[[f'native_p{i}' for i in range(10)]].to_numpy().argmax(1) >= 5
    else: nat = F.native_p.to_numpy() >= .5
    out['C4_native_opinion'] = pd.Series(nat, index=F.index) & sed & vent
    weaned = ((F.vasopressor_agents_24h > 0) & (F.vasopressor_running_at_cutoff == 0)) | ((F.invasive_ventilation_24h == 1) & (F.invasive_ventilation_at_cutoff == 0))
    out['C5_trajectory'] = (F.sofa_total_24h >= 10) & (((F.sofa_total_previous_24h - F.sofa_total_24h).fillna(0) >= 2) | weaned)
    return pd.DataFrame(out)
