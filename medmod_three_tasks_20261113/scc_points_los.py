#!/usr/bin/env python3
"""LoS-specific deadlock points (clinical dilemmas of ICU length of stay; thresholds from standard bedside criteria, fixed, not fitted).
  L1 weaning      invasive ventilation now, FiO2 <= 0.5, PEEP <= 8, no vasopressor running (meets weaning criteria yet still ventilated: short or long?)
                  NOTE: readiness-adjacent; report separately (circular-clause risk).
  L2 recovering   SOFA >= 8 and fell >= 2 from the previous 24 h (is the high score the past or the present?)
  L3 dying/long   invasive ventilation now and (SOFA >= 12 or vasopressor running with lactate >= 4) (death ends the stay early vs prolonged support)
  L4 trach stable tracheostomy, no vasopressor, FiO2 <= 0.4 (long weaning vs ready for step-down)
  L5 renal alone  renal replacement in 24 h and non-renal SOFA <= 4 (isolated kidney failure: intermittent dialysis outside ICU vs CRRT)
  L6 NIV          non-invasive ventilation in 24 h, not intubated now (improving to low-flow vs failing to intubation)"""
import pandas as pd, numpy as np
def cycles(F):
    f = lambda c, d: F[c].fillna(d)
    inv = f('invasive_ventilation_at_cutoff', 0) == 1; vaso = f('vasopressor_running_at_cutoff', 0) == 1; fio2 = f('fio2_max_24h', 1.0); fio2 = np.where(fio2 > 1, fio2 / 100, fio2)
    sofa = f('sofa_total_24h', 0); prev = F.sofa_total_previous_24h
    out = {'L1_weaning': inv & (fio2 <= .5) & (f('peep_max_24h', 99) <= 8) & ~vaso,
           'L2_recovering': (sofa >= 8) & ((prev - sofa).fillna(0) >= 2),
           'L3_dying_or_long': inv & ((sofa >= 12) | (vaso & (f('lactate_max_24h', 0) >= 4))),
           'L4_trach_stable': (f('tracheostomy', 0) == 1) & ~vaso & (fio2 <= .4),
           'L5_renal_alone': (f('renal_replacement_24h', 0) == 1) & ((sofa - f('sofa_renal_24h', 0)) <= 4),
           'L6_niv': (f('noninvasive_ventilation_24h', 0) == 1) & ~inv}
    return pd.DataFrame(out, index=F.index)
