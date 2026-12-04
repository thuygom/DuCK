#!/usr/bin/env python3
"""Evidence Need of the SCC points: for each closed cycle (scc_points.py), the extra evidence that bears on the cycle's competing
explanations, fetched only for rows where the cycle is closed. Recorded before the row's cutoff; no target file is opened.
  C1 consciousness  best GCS since ICU admission (and hours ago), lowest GCS before ventilation started, propofol / dexmedetomidine
                    running now (sedation drugs that are not used for end-of-life care), hours on ventilation so far
  C2 perfusion      lactate values of the last 48 h in time order, norepinephrine max last 6 h vs the 18 h before, epinephrine running
  C3 kidney         baseline creatinine (lowest in earlier admissions within a year), first creatinine of this admission
  C4 native opinion the native output 12 h and 24 h earlier in this stay (decomp, LoS; absent for IHM), when ventilation started
  C5 trajectory     SOFA parts last 24 h vs the 24 h before, hours since vasopressors stopped / since ventilation ended
Usage (module): build(split, task, F) -> DataFrame (case_key, C1..C5 text, '' when the cycle is not closed)."""
import os, sys
import numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); import sofa as S, scc_points as SP
ST = os.path.join(HERE, '_private', 'state') + '/'; D = os.environ.get('DUCK_DATA', os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'data')) + '/'; us = S.us
TASKDIR = {'ihm': 'in-hospital-mortality', 'decomp': 'decompensation', 'los': 'length-of-stay'}
BUCKETS = ['<1 day', '1-2 days', '2-3 days', '3-4 days', '4-5 days', '5-6 days', '6-7 days', '7-8 days', '8-14 days', '>14 days']
def h(x): return 'not available' if pd.isna(x) else f'{x:.0f} h'
def build(split, task, F):
    C = SP.cycles(F, task); rows = np.where(C.any(axis=1).to_numpy())[0]
    c = pd.read_parquet(D + f'{split}/{TASKDIR[task]}/cases.parquet', columns=['case_key', 'subject_id', 'stay_id', 'intime', 'evidence_cutoff_time', 'evidence_cutoff_hours', 'native_probabilities'])
    c['case_key'] = c.case_key.astype(str); allc = c; c = c.set_index('case_key').loc[F.case_key.iloc[rows]].reset_index()
    c['r'] = rows; c['t0'] = us(c.intime); c['cut'] = us(c.evidence_cutoff_time); c['stay_id'] = c.stay_id.astype('int64'); c['subject_id'] = c.subject_id.astype('int64')
    out = pd.DataFrame({'case_key': F.case_key, **{k: '' for k in C.columns}})
    # C1
    ch = pd.read_parquet(ST + 'chart.parquet', columns=['stay_id', 'itemid', 'charttime', 'storetime', 'valuenum', 'value'], filters=[('itemid', 'in', [220739, 223900, 223901])])
    ch['t'] = us(ch.charttime); ch['ts'] = np.maximum(ch.t, us(ch.storetime).fillna(ch.t)); j = ch.merge(c[['r', 'stay_id', 't0', 'cut']], on='stay_id'); j = j[(j.t >= j.t0) & (j.ts <= j.cut)]
    w = j.pivot_table(index=['r', 't'], columns='itemid', values='valuenum', aggfunc='min').dropna(subset=[220739, 223901])
    e = j[j.itemid == 223900].assign(ett=lambda d: d.value.astype(str).str.contains('ETT')).groupby(['r', 't']).ett.any(); w['ett'] = e.reindex(w.index).fillna(False).astype(bool).to_numpy()
    w['v'] = np.where(w.ett, (-0.3756 + 0.5713 * w[223901] + 0.4233 * w[220739]).clip(1, 5), w.get(223900, np.nan)); w = w.dropna(subset=['v']); w['gcs'] = w[220739] + w[223901] + w.v
    w = w.reset_index(); best = w.loc[w.groupby('r').gcs.idxmax()].set_index('r'); cutm = c.set_index('r').cut
    Q = pd.read_parquet(ST + 'procedureevents.parquet'); Q = Q[Q.itemid == 225792].copy(); Q['s'] = us(Q.starttime); Q['e'] = us(Q.endtime)
    q = Q.merge(c[['r', 'stay_id', 'cut']], on='stay_id'); q = q[q.s <= q.cut]; vstart = q.groupby('r').s.min(); vend_last = q.groupby('r').e.max()
    pre = w.merge(vstart.rename('vs'), left_on='r', right_index=True); pre = pre[pre.t < pre.vs].groupby('r').gcs.min()
    sd = pd.read_parquet(ST + 'sedatives.parquet'); sd['s'] = us(sd.starttime); sd['e'] = us(sd.endtime); s2 = sd.merge(c[['r', 'stay_id', 'cut']], on='stay_id'); s2 = s2[(s2.s <= s2.cut) & (s2.rate > 0)]
    now = s2[s2.e >= s2.cut]; first = s2.groupby('r').s.min()
    for r in rows[C.C1_consciousness.to_numpy()[rows]]:
        drugs = sorted({'propofol' if i == 222168 else 'dexmedetomidine' for i in now.itemid[now.r == r]})
        out.iat[r, out.columns.get_loc('C1_consciousness')] = (f"best GCS since ICU admission {best.gcs.get(r, np.nan):.1f} ({h((cutm[r] - best.t.get(r, pd.NaT)).total_seconds() / 3600 if r in best.index else np.nan)} ago); "
            f"lowest GCS before ventilation started: {('%.1f' % pre[r]) if r in pre.index else 'no GCS recorded before ventilation'}; sedative infusion running now: {', '.join(drugs) if drugs else 'none of propofol/dexmedetomidine'}"
            f"{'' if r not in first.index else '; sedation started ' + h((cutm[r] - first[r]).total_seconds() / 3600) + ' ago'}; ventilation started {h((cutm[r] - vstart[r]).total_seconds() / 3600) if r in vstart.index else 'not recorded'} ago.")
    # C2
    L = pd.read_parquet(ST + 'labs.parquet', columns=['subject_id', 'hadm_id', 'itemid', 'charttime', 'storetime', 'valuenum']); L = L[L.itemid.isin([50813, 50912])].dropna(subset=['valuenum']).copy(); L['t'] = us(L.charttime); L['ts'] = us(L.storetime).fillna(L.t)
    lj = L[L.itemid == 50813].merge(c[['r', 'subject_id', 'cut']], on='subject_id'); lj = lj[(lj.t >= lj.cut - pd.Timedelta(hours=48)) & (lj.ts <= lj.cut)].sort_values('t')
    I = pd.read_parquet(ST + 'inputevents.parquet'); I['s'] = us(I.starttime); I['e'] = us(I.endtime); ij = I.merge(c[['r', 'stay_id', 'cut']], on='stay_id'); ij = ij[(ij.s < ij.cut) & (ij.e > ij.cut - pd.Timedelta(hours=24)) & (ij.rate > 0)]
    for r in rows[C.C2_perfusion.to_numpy()[rows]]:
        x = lj[lj.r == r]; seq = ', '.join(f"{v:.1f} ({(cutm[r] - t).total_seconds() / 3600:.0f} h ago)" for v, t in zip(x.valuenum, x.t)) or 'none'
        ne = ij[(ij.r == r) & (ij.itemid == 221906)]; ne6 = ne[ne.e > cutm[r] - pd.Timedelta(hours=6)].rate.max(); ne18 = ne[ne.s < cutm[r] - pd.Timedelta(hours=6)].rate.max()
        epi = ((ij.r == r) & (ij.itemid == 221289) & (ij.e >= cutm[r])).any()
        out.iat[r, out.columns.get_loc('C2_perfusion')] = f"lactate in the last 48 h (oldest first): {seq}; norepinephrine max last 6 h {0 if pd.isna(ne6) else ne6:.2f} vs {0 if pd.isna(ne18) else ne18:.2f} mcg/kg/min in the 18 h before; epinephrine running now: {'yes' if epi else 'no'}."
    # C3
    adm = pd.read_parquet(ST + 'admissions.parquet'); adm['admittime'] = us(adm.admittime); icu = pd.read_parquet(ST + 'icustays.parquet').set_index('stay_id')
    c['hadm'] = c.stay_id.map(icu.hadm_id); c['at'] = c.hadm.map(adm.set_index('hadm_id').admittime)
    cj = L[L.itemid == 50912].merge(c[['r', 'subject_id', 'hadm', 'at', 'cut']], on='subject_id')
    base = cj[(cj.t < cj['at']) & (cj.t >= cj['at'] - pd.Timedelta(days=365))].groupby('r').valuenum.min(); firstc = cj[(cj.hadm_id == cj.hadm) & (cj.ts <= cj.cut)].sort_values('t').groupby('r').valuenum.first()
    for r in rows[C.C3_kidney.to_numpy()[rows]]:
        out.iat[r, out.columns.get_loc('C3_kidney')] = f"baseline creatinine (lowest in earlier admissions within a year): {('%.1f' % base[r]) if r in base.index else 'no earlier value'}; first creatinine of this admission: {('%.1f' % firstc[r]) if r in firstc.index else 'not available'}."
    # C4
    if task != 'ihm':
        A = allc[['stay_id', 'evidence_cutoff_hours', 'native_probabilities']].copy(); A['stay_id'] = A.stay_id.astype('int64'); A['hh'] = A.evidence_cutoff_hours.astype(float)
        A = A[A.stay_id.isin(c.stay_id)]; byst = {s: g.sort_values('hh') for s, g in A.groupby('stay_id')}
        class _A:   # nearest native output within 3 h of the asked hour, from earlier rows of the same stay
            @staticmethod
            def get(k):
                g = byst.get(k[0])
                if g is None: return None
                d = (g.hh - k[1]).abs(); i = d.idxmin() if len(d) else None
                return None if i is None or d[i] > 3 else g.native_probabilities[i]
        A = _A
    for r in rows[C.C4_native_opinion.to_numpy()[rows]]:
        cr = c.set_index('r').loc[r]; txt = f"ventilation started {h((cr.cut - vstart[r]).total_seconds() / 3600) if r in vstart.index else 'not recorded'} ago"
        if task != 'ihm':
            hh = int(round(float(cr.evidence_cutoff_hours))); parts = []
            for back in (12, 24):
                v = A.get((int(cr.stay_id), hh - back))
                if v is None: parts.append(f'{back} h earlier: not available')
                else:
                    v = np.asarray(v, float).ravel(); parts.append(f"{back} h earlier: {v[0]:.2f}" if task == 'decomp' else f"{back} h earlier: most likely bucket {BUCKETS[int(v.argmax())]}")
            txt = 'native output ' + '; '.join(parts) + '; ' + txt
        out.iat[r, out.columns.get_loc('C4_native_opinion')] = txt + '.'
    # C5
    Rr = S.Records(P=ST); kk = c[['r', 'subject_id', 'stay_id']]; cut = c.cut.to_numpy()
    a = Rr.window(kk, (c.cut - pd.Timedelta(hours=24)).to_numpy(), cut, cut); b = Rr.window(kk, np.maximum((c.cut - pd.Timedelta(hours=48)).to_numpy(), c.t0.to_numpy()), (c.cut - pd.Timedelta(hours=24)).to_numpy(), cut)
    pe = I.merge(c[['r', 'stay_id', 'cut']], on='stay_id'); pe = pe[(pe.s < pe.cut) & (pe.rate > 0)]; vp_end = pe.groupby('r').e.max()
    for r in rows[C.C5_trajectory.to_numpy()[rows]]:
        parts = ', '.join(f"{k} {int(b.at[r, k])}->{int(a.at[r, k])}" for k in ['resp', 'coag', 'liver', 'cv', 'renal'])
        vs = 'vasopressors running now' if F.vasopressor_running_at_cutoff.iat[r] == 1 else (f'vasopressors stopped {h((cutm[r] - vp_end[r]).total_seconds() / 3600)} ago' if r in vp_end.index else 'no vasopressors')
        vv = 'ventilated now' if F.invasive_ventilation_at_cutoff.iat[r] == 1 else (f'ventilation ended {h((cutm[r] - vend_last[r]).total_seconds() / 3600)} ago' if r in vend_last.index else 'not ventilated')
        out.iat[r, out.columns.get_loc('C5_trajectory')] = f"SOFA parts the 24 h before -> last 24 h (CNS shown above): {parts}; {vs}; {vv}."
    return out
