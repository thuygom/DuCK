#!/usr/bin/env python3
"""SOFA (Vincent 1996) from MIMIC-IV records, worst value in a window, using only what is recorded before the prediction time.
Admissible for prognosis targets (user decision 2026-11-13): patient-state measurements and treatments that are not a judgment about
the target (vasopressors, mechanical ventilation, renal replacement). Missing component = 0 (standard practice).
  respiratory  PaO2/FiO2 <400:1 <300:2 <200 with invasive ventilation:3 <100 with ventilation:4
  coagulation  platelets <150:1 <100:2 <50:3 <20:4
  liver        bilirubin >=1.2:1 >=2:2 >=6:3 >=12:4
  cardiovasc.  MAP <70:1; dobutamine or dopamine <=5:2; dopamine >5, norepinephrine or epinephrine <=0.1, or vasopressin/phenylephrine
               (common adaptation):3; dopamine >15 or norepinephrine/epinephrine >0.1:4   (rates in mcg/kg/min as charted)
  CNS          GCS 13-14:1 10-12:2 6-9:3 <6:4
  renal        creatinine 1.2-1.9:1 2.0-3.4:2 3.5-4.9:3 >=5:4; renal replacement in the window:4; urine <500 mL over a full 24 h:3 <200:4"""
import os
import numpy as np, pandas as pd
P = os.path.dirname(os.path.dirname(os.path.abspath(__file__))) + '/en_criteria_20261111/_private/'
us = lambda s: pd.to_datetime(s, errors='coerce').astype('datetime64[us]')
UO = [226559, 226560, 226561, 226584, 226563, 226564, 226565, 226567, 226557, 226558, 227488, 227489]
class Records:
    def __init__(self, P=P):
        rd = lambda n: pd.read_parquet(P + n + '.parquet')
        L = rd('labs'); L = L[L.itemid.isin([51265, 50885, 50912])]; L['t'] = us(L.charttime); L['ts'] = us(L.storetime).fillna(L.t)
        L['v'] = L.valuenum.where(L.valuenum.notna(), pd.to_numeric(L.value.astype(str).str.replace(r'[<>=]', '', regex=True), errors='coerce')); self.labs = L.dropna(subset=['v'])
        C = rd('chart'); C = C[C.itemid.isin([220052, 220181, 220739, 223900, 223901, 220224, 223835])]; C['t'] = us(C.charttime); C['ts'] = np.maximum(C.t, us(C.storetime).fillna(C.t)); self.chart = C.dropna(subset=['valuenum'])
        G = rd('gas_specimen'); art = set(G.specimen_id[(G.itemid == 52033) & G.value.astype(str).str.upper().str.startswith('ART')]); G = G[(G.itemid == 50821) & G.specimen_id.isin(art)].copy()
        G['t'] = us(G.charttime); G['v'] = pd.to_numeric(G.value, errors='coerce'); self.pao2_lab = G.dropna(subset=['v'])
        I = rd('inputevents'); I['s'] = us(I.starttime); I['e'] = us(I.endtime); self.inp = I
        Q = rd('procedureevents'); Q['s'] = us(Q.starttime); Q['e'] = us(Q.endtime); self.vent = Q[Q.itemid == 225792]; self.rrt = Q[Q.itemid.isin([225802, 225803, 225805, 225809, 225441, 225436])]
        O = rd('outputevents'); O = O[O.itemid.isin(UO)].copy(); O['t'] = us(O.charttime); O['v'] = pd.to_numeric(O.value, errors='coerce'); self.uo = O.dropna(subset=['v'])
    def window(self, keys, lo, hi, cut):
        """keys: DataFrame with r, subject_id, stay_id; lo/hi/cut: arrays of datetimes (window start, end, prediction time). Returns SOFA parts per r."""
        k = keys.assign(lo=lo, hi=hi, cut=cut); n = len(k); out = pd.DataFrame(0, index=k.r, columns=['resp', 'coag', 'liver', 'cv', 'cns', 'renal'])
        def inwin(df, on, tcol, avail):
            j = df.merge(k, on=on); return j[(j[tcol] >= j.lo) & (j[tcol] < j.hi) & (j[avail] <= j.cut)]
        L = inwin(self.labs, 'subject_id', 't', 'ts')
        pl = L[L.itemid == 51265].groupby('r').v.min(); out.loc[pl.index, 'coag'] = np.select([pl < 20, pl < 50, pl < 100, pl < 150], [4, 3, 2, 1], 0)
        bi = L[L.itemid == 50885].groupby('r').v.max(); out.loc[bi.index, 'liver'] = np.select([bi >= 12, bi >= 6, bi >= 2, bi >= 1.2], [4, 3, 2, 1], 0)
        cr = L[(L.itemid == 50912) & (L.v > 0)].groupby('r').v.max(); out.loc[cr.index, 'renal'] = np.select([cr >= 5, cr >= 3.5, cr >= 2, cr >= 1.2], [4, 3, 2, 1], 0)
        C = inwin(self.chart, 'stay_id', 't', 'ts')
        mp = C[C.itemid.isin([220052, 220181]) & (C.valuenum > 10) & (C.valuenum < 200)].groupby('r').valuenum.min(); out.loc[mp.index, 'cv'] = (mp < 70).astype(int)
        g = C[C.itemid.isin([220739, 223900, 223901])].groupby(['r', 't', 'itemid']).valuenum.min().unstack(); g = g.dropna(); tot = (g.sum(axis=1)).groupby('r').min()
        out.loc[tot.index, 'cns'] = np.select([tot < 6, tot < 10, tot < 13, tot < 15], [4, 3, 2, 1], 0)
        I = self.inp.merge(k, on='stay_id'); I = I[(I.s < I.hi) & (I.e > I.lo) & (I.s <= I.cut) & (I.rate > 0)]
        ne = I[I.itemid.isin([221906, 221289])].groupby('r').rate.max(); dp = I[I.itemid == 221662].groupby('r').rate.max(); other = set(I.r[I.itemid.isin([222315, 221749])]); dob = set(I.r[I.itemid == 221653])
        cv = pd.Series(0, index=k.r)
        for r in dob: cv[r] = max(cv[r], 2)
        for r, v in dp.items(): cv[r] = max(cv[r], 4 if v > 15 else 3 if v > 5 else 2)
        for r in other: cv[r] = max(cv[r], 3)
        for r, v in ne.items(): cv[r] = max(cv[r], 4 if v > .1 else 3)
        out['cv'] = np.maximum(out.cv, cv.reindex(out.index).fillna(0).astype(int))
        V = self.vent.merge(k, on='stay_id'); ventr = set(V.r[(V.s < V.hi) & (V.e > V.lo) & (V.s <= V.cut)])
        po = pd.concat([C[C.itemid == 220224][['r', 't', 'valuenum']].rename(columns={'valuenum': 'v'}), self.pao2_lab.merge(k, on='subject_id').pipe(lambda j: j[(j.t >= j.lo) & (j.t < j.hi) & (j.t <= j.cut)])[['r', 't', 'v']]])
        fi = C[C.itemid == 223835][['r', 't', 'valuenum']].rename(columns={'valuenum': 'f'}).sort_values('t'); po = po.sort_values('t')
        if len(po):
            m = pd.merge_asof(po, fi, on='t', by='r', direction='backward', tolerance=pd.Timedelta(hours=6)); m['f'] = m.f.fillna(21.); m.loc[m.f <= 1, 'f'] *= 100; m = m[(m.f >= 21) & (m.f <= 100) & (m.v > 0)]
            pf = (m.v / (m.f / 100)).groupby(m.r).min(); vr = pf.index.isin(list(ventr))
            out.loc[pf.index, 'resp'] = np.select([(pf < 100) & vr, (pf < 200) & vr, pf < 300, pf < 400], [4, 3, 2, 1], 0)
        R = self.rrt.merge(k, on='stay_id'); rr = set(R.r[(R.s < R.hi) & (R.e > R.lo) & (R.s <= R.cut)])
        out.loc[list(rr & set(out.index)), 'renal'] = 4
        U = self.uo.merge(k, on='stay_id'); U = U[(U.t >= U.lo) & (U.t < U.hi) & (U.t <= U.cut)]; full = (k.set_index('r').hi - k.set_index('r').lo) >= pd.Timedelta(hours=24)
        uo = U.groupby('r').v.sum().reindex(out.index).fillna(0); has_uo = out.index.isin(U.r.unique()) & full.reindex(out.index).to_numpy()
        out['renal'] = np.maximum(out.renal, np.where(has_uo & (uo < 200), 4, np.where(has_uo & (uo < 500), 3, 0)))
        out['total'] = out[['resp', 'coag', 'liver', 'cv', 'cns', 'renal']].sum(axis=1); return out
