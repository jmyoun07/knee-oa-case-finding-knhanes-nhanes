# -*- coding: utf-8 -*-
"""Reproduce the nested CV on the development target and keep out-of-fold predictions."""
import sys, os, io
import numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import log_loss

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from metrics import wauc, wauprc, wbrier, cal_slope, oe

A = sys.argv[1]
d = pd.read_parquet(A + '/kn_cohort.parquet')
CONT = ['age', 'bmi', 'waist', 'srh', 'ncomorb']
BIN = ['male', 'active']
GRID = [0.0001, 0.001, 0.01, 0.1, 1, 10, 100]


def design(tr, te):
    """Fit preprocessing on tr, apply to both. Returns (Xtr, Xte)."""
    out = []
    med = {c: tr[c].median() for c in CONT}
    sd = {}
    for frame in (tr, te):
        cols = []
        for c in CONT:
            v = frame[c].fillna(med[c]).astype(float)
            cols.append(v)
        cols = pd.concat(cols, axis=1)
        cols.columns = CONT
        out.append(cols)
    for c in CONT:
        mu = out[0][c].mean(); s = out[0][c].std(ddof=0) or 1.0
        sd[c] = (mu, s)
        for o in out:
            o[c] = (o[c] - mu) / s
    for i, frame in enumerate((tr, te)):
        for c in BIN:
            mode = tr[c].mode()
            out[i][c] = frame[c].fillna(mode.iloc[0] if len(mode) else 0.0).astype(float).values
        emode = tr['edu'].mode()
        e = frame['edu'].fillna(emode.iloc[0] if len(emode) else 2.0)
        out[i]['edu_mid'] = (e.values == 1).astype(float)
        out[i]['edu_high'] = (e.values == 2).astype(float)
    return out[0].values, out[1].values


def fit(X, y, C):
    m = LogisticRegression(penalty='l2', C=C, solver='lbfgs', max_iter=5000)
    m.fit(X, y)
    return m


y = d.y_dev.values
g = d.cluster.values
w = d.wt.values
oof_all = np.zeros((10, len(d)))
rows = []
for rep, seed in enumerate(range(20260720, 20260730)):
    outer = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
    oof = np.zeros(len(d))
    for tri, tei in outer.split(d, y, groups=g):
        tr, te = d.iloc[tri], d.iloc[tei]
        inner = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
        best, bestll = None, np.inf
        for C in GRID:
            lls = []
            for itr, ite in inner.split(tr, y[tri], groups=g[tri]):
                Xa, Xb = design(tr.iloc[itr], tr.iloc[ite])
                try:
                    m = fit(Xa, y[tri][itr], C)
                    p = m.predict_proba(Xb)[:, 1]
                    lls.append(log_loss(y[tri][ite], p, labels=[0, 1]))
                except Exception:
                    lls.append(np.inf)
            ll = float(np.mean(lls))
            if ll < bestll:
                bestll, best = ll, C
        Xa, Xb = design(tr, te)
        m = fit(Xa, y[tri], best)
        oof[tei] = m.predict_proba(Xb)[:, 1]
    oof_all[rep] = oof
    rows.append(dict(rep=rep, seed=seed, auroc=wauc(y, oof, w), auprc=wauprc(y, oof, w),
                     brier=wbrier(y, oof, w), slope=cal_slope(y, oof, w)[0], oe=oe(y, oof, w),
                     meanp=float(np.average(oof, weights=w))))
    print('rep %d seed %d  wAUROC %.4f' % (rep, seed, rows[-1]['auroc']))

r = pd.DataFrame(rows)
print()
print('--- internal out-of-fold performance across 10 repetitions ---')
print('  weighted AUROC  mean %.4f  range %.4f-%.4f   [published 0.906, range 0.902-0.909]'
      % (r.auroc.mean(), r.auroc.min(), r.auroc.max()))
print('  weighted AUPRC  mean %.4f   [published 0.130]' % r.auprc.mean())
print('  Brier           mean %.5f  [published 0.01011]' % r.brier.mean())
print('  O:E             mean %.4f   [published 0.900]' % r.oe.mean())
print('  mean predicted  %.5f        [published 0.01212]' % r.meanp.mean())

d['p_oof'] = oof_all.mean(axis=0)
d['p_oof_rep0'] = oof_all[0]
d.to_parquet(A + '/kn_cohort_oof.parquet')
np.save(A + '/kn_oof_all.npy', oof_all)
r.to_csv(A + '/kn_cv_repeats.csv', index=False)
print('\nsaved out-of-fold predictions')
