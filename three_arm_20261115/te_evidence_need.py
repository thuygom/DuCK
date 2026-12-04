#!/usr/bin/env python3
"""Transfer entropy of the Evidence Need (2026-11-16; code only; Train/Valid only; aggregates only).
One-step TE(X -> Y) = I(Y_after ; X | Y_before) = H(Y_after | Y_before) - H(Y_after | Y_before, X), estimated by cross-fitted log-loss (patient-grouped 5 folds):
  base model  : Y_after from the conditioning strata only (label/deadlock x native decision), Laplace-smoothed frequencies
  full model  : Y_after from the strata + X (TF-IDF of the delivered evidence text, logistic regression)
  TE (bits per point) = mean(logloss_base - logloss_full) / ln 2 ; null = TE_NPERM (default 100) permutations of X within strata; p = share of null >= observed.
X = the evidence the SCC arm received: Pheno = clause observations (positive/negative/context) + label-routed blocks; Decomp = the closed cycles' Evidence Need strings.
Targets: S decision (received X), G decision (did not receive X; background flow of the same information through other channels), and truth (information X carries about the answer).
DeltaTE = TE(X->S) - TE(X->G) = information flow attributable to delivering the Evidence Need. TE alone is not a performance contribution (wrong-direction flow also counts)."""
import glob, json, os, sys
import numpy as np, pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from scipy.sparse import hstack, csr_matrix
HERE = os.path.dirname(os.path.abspath(__file__)); R = os.path.dirname(HERE)
def cv_te(y, strata, docs, groups, rng=None):
    y = np.asarray(y).astype(int); S = pd.get_dummies(pd.Series(strata).astype(str)).to_numpy(float); n = len(y); lb = np.zeros(n); lf = np.zeros(n)
    if len(np.unique(y)) < 2: return 0.0
    for tr, te in GroupKFold(5).split(S, y, groups):
        # base: smoothed frequency of y within stratum
        st_tr, st_te = np.asarray(strata)[tr], np.asarray(strata)[te]; p1 = {s: (y[tr][st_tr == s].sum() + 1) / ((st_tr == s).sum() + 2) for s in np.unique(st_tr)}
        pb = np.clip(np.array([p1.get(s, (y[tr].sum() + 1) / (len(tr) + 2)) for s in st_te]), 1e-6, 1 - 1e-6)
        vec = TfidfVectorizer(max_features=3000, ngram_range=(1, 2), min_df=2, sublinear_tf=True); Xtr = vec.fit_transform(np.asarray(docs)[tr]); Xte = vec.transform(np.asarray(docs)[te])
        Ztr, Zte = hstack([Xtr, csr_matrix(S[tr] * 3)]).tocsr(), hstack([Xte, csr_matrix(S[te] * 3)]).tocsr()
        if len(np.unique(y[tr])) < 2: pf = np.full(len(te), y[tr][0], float)
        else: pf = LogisticRegression(C=1.0, max_iter=2000).fit(Ztr, y[tr]).predict_proba(Zte)[:, 1]
        pf = np.clip(pf, 1e-6, 1 - 1e-6); yt = y[te]
        lb[te] = -(yt * np.log(pb) + (1 - yt) * np.log(1 - pb)); lf[te] = -(yt * np.log(pf) + (1 - yt) * np.log(1 - pf))
    return float((lb - lf).mean() / np.log(2))
def te_with_null(y, strata, docs, groups, nperm=int(os.environ.get('TE_NPERM', '100')), seed=0):
    obs = cv_te(y, strata, docs, groups); rng = np.random.default_rng(seed); st = np.asarray(strata); null = []
    for _ in range(nperm):
        d = np.asarray(docs, dtype=object).copy()
        for s in np.unique(st): ix = np.where(st == s)[0]; d[ix] = d[rng.permutation(ix)]
        null.append(cv_te(y, strata, d, groups))
    null = np.array(null); return {'te_bits': round(obs, 4), 'null_mean': round(float(null.mean()), 4), 'te_minus_null': round(obs - float(null.mean()), 4), 'p': round(float((null >= obs).mean()), 3)}
def pheno():
    sys.path.insert(0, os.path.join(R, 'prompt_lab_20261115')); import lab, tasks.pheno as T
    VS, VG = lab.load_variant('pheno', 'r_route_long_nohist'), lab.load_variant('pheno', 'g_record'); rows = []
    for split in ('train', 'valid'):
        P = T.points(split); Y = T.labels(split)
        for r in P.itertuples():
            b = T.bundle(split, r.key); fs, fg = os.path.join(lab.vdir('pheno', VS, split), r.key + '.json'), os.path.join(lab.vdir('pheno', VG, split), r.key + '.json')
            if not (os.path.exists(fs) and os.path.exists(fg)): continue
            nat = bool(r.native_positive); dec = lambda v, f: (lambda z: nat if z == 'leave' else z == 'positive')(v.conclude(json.load(open(f))['out'], b))
            bl = dict(b.get('blocks') or {}); bl.update(b.get('blocks_long') or {}); routed = {'Cardiac_dysrhythmias': ['rhythm_text'], 'Congestive_heart_failure_nonhypertensive': ['cxr_reports', 'bedside_respiratory', 'bedside_circulation']}.get(r.label, [])
            x = ' '.join([bl.get('positive_evidence', ''), bl.get('negative_evidence', ''), bl.get('context', '')] + [bl.get(k, '') for k in routed])
            rows.append({'sid': int(r.subject_id), 'stratum': f'{r.label}|{nat}', 'x': x, 'S': dec(VS, fs), 'G': dec(VG, fg), 'truth': Y[r.key], 'nat': nat})
    return pd.DataFrame(rows)
def decomp():
    os.environ['FRAME'] = 'lf'; M = os.path.join(R, 'medmod_three_tasks_20261113'); sys.path.insert(0, M); sys.path.insert(0, HERE)
    import llm_judge_v4 as J, scc_en as E, deadlock_census as DC, prog_arms as A
    F = J.load('valid', 'decomp'); y = DC.labels('valid', 'decomp', F).astype(bool); C, _ = A.points('decomp', F); EN = E.build('valid', 'decomp', F)
    def outs(d): return {json.load(open(f))['case_key']: json.load(open(f))['out'] for f in glob.glob(os.path.join(d, '*.json'))}
    RS, RG = outs(os.path.join(M, '_private', 'scc_native_n1', 'decomp_valid')), outs(os.path.join(HERE, '_private', 'G_noen_decomp_valid')); rows = []
    for i in np.where(C.any(axis=1).to_numpy())[0]:
        k = F.case_key.iloc[i]
        if k not in RS or k not in RG: continue
        cyc = [c for c in C.columns if C.iloc[i][c]]; nat = F.native_p.iloc[i] >= .5
        rows.append({'sid': int(F.subject_id.iloc[i]), 'stratum': f"{'+'.join(cyc)}|{nat}", 'x': ' '.join(EN.iloc[i][c] for c in cyc), 'S': float(RS[k]['probability_of_death']) >= .5, 'G': float(RG[k]['probability_of_death']) >= .5, 'truth': bool(y[i]), 'nat': nat})
    return pd.DataFrame(rows)
if __name__ == '__main__':
    out = {'method': __doc__.split('\n')[1], 'note': 'Train/Valid only; S/G arms thinking OFF (Pheno: r_route_long_nohist vs g_record; Decomp: n1 vs G without EN)'}
    for name, fn in (('pheno', pheno), ('decomp', decomp)):
        D = fn(); g = D.sid.to_numpy(); st = D.stratum.to_numpy(); docs = D.x.to_numpy()
        r = {'points': len(D), 'changed_S': int((D.S != D.nat).sum()), 'changed_G': int((D.G != D.nat).sum())}
        for tgt in ('S', 'G', 'truth'): r[f'TE(X->{tgt})'] = te_with_null(D[tgt].to_numpy(), st, docs, g)
        r['DeltaTE(S-G)'] = round(r['TE(X->S)']['te_minus_null'] - r['TE(X->G)']['te_minus_null'], 4)
        # where the transferred information went: TE restricted to points S changed (fixed vs broken)
        out[name] = r; print(name, json.dumps(r), flush=True)
    json.dump(out, open(os.path.join(HERE, 'TE_EVIDENCE_NEED_DEV.json'), 'w'), indent=1)
