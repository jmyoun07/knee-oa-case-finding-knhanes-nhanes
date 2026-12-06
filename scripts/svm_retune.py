# -*- coding: utf-8 -*-
"""Re-run the support vector machine with gamma included in the tuning grid."""
import sys, os, time, json, warnings
import numpy as np, pandas as pd
warnings.filterwarnings('ignore')
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from metrics import wauc, wauprc, wbrier, oe, cal_slope

from sklearn.svm import SVC
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import log_loss

A = sys.argv[1]
NREP = int(sys.argv[2]) if len(sys.argv) > 2 else 10
LOG = open(A + '/svm_retune_progress.txt', 'w', buffering=1)


def W(s):
    LOG.write(s + '\n'); print(s, flush=True)


kn = pd.read_parquet(A + '/kn_benchmark8.parquet')
nh = pd.read_parquet(A + '/nh_benchmark8.parquet')
CONT = ['age', 'bmi', 'waist', 'srh', 'ncomorb']
BIN = ['male', 'active']


def design(tr, te):
    med = {c: tr[c].median() for c in CONT}
    out = []
    for frame in (tr, te):
        out.append(pd.DataFrame({c: frame[c].fillna(med[c]).astype(float).values for c in CONT}))
    for c in CONT:
        mu = out[0][c].mean(); sd = out[0][c].std(ddof=0) or 1.0
        for o in out:
            o[c] = (o[c] - mu) / sd
    for i, frame in enumerate((tr, te)):
        for c in BIN:
            m = tr[c].mode()
            out[i][c] = frame[c].fillna(m.iloc[0] if len(m) else 0.0).astype(float).values
        em = tr['edu'].mode()
        e = frame['edu'].fillna(em.iloc[0] if len(em) else 2.0)
        out[i]['edu_mid'] = (e.values == 1).astype(float)
        out[i]['edu_high'] = (e.values == 2).astype(float)
    return out[0].values, out[1].values


GRID = [(1.0, 'scale'), (4.0, 'scale'), (1.0, 0.05), (4.0, 0.05)]


def mk(hp):
    C, gam = hp
    return SVC(C=C, kernel='rbf', gamma=gam, probability=True, random_state=0)


y = kn.y_dev.values
g = kn.cluster.values
w = kn.wt.values
t0 = time.time()
oof_all = np.zeros((NREP, len(kn)))
for rep, seed in enumerate(range(20260720, 20260720 + NREP)):
    outer = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
    oof = np.zeros(len(kn))
    for tri, tei in outer.split(kn, y, groups=g):
        tr, te = kn.iloc[tri], kn.iloc[tei]
        inner = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
        best, bll = GRID[0], np.inf
        for hp in GRID:
            lls = []
            for itr, ite in inner.split(tr, y[tri], groups=g[tri]):
                Xa, Xb = design(tr.iloc[itr], tr.iloc[ite])
                try:
                    m = mk(hp).fit(Xa, y[tri][itr])
                    lls.append(log_loss(y[tri][ite], m.predict_proba(Xb)[:, 1], labels=[0, 1]))
                except Exception:
                    lls.append(np.inf)
            ll = float(np.mean(lls))
            if ll < bll:
                bll, best = ll, hp
        Xa, Xb = design(tr, te)
        try:
            m = mk(best).fit(Xa, y[tri])
            oof[tei] = m.predict_proba(Xb)[:, 1]
        except Exception:
            oof[tei] = y[tri].mean()
    oof_all[rep] = oof
    W('  rep %2d done (%.0f s)' % (rep, time.time() - t0))

p_oof = oof_all.mean(axis=0)
kn['bm_Support vector machine'] = p_oof

best, bll = GRID[0], np.inf
inner = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=20260720)
for hp in GRID:
    lls = []
    for itr, ite in inner.split(kn, y, groups=g):
        Xa, Xb = design(kn.iloc[itr], kn.iloc[ite])
        try:
            m = mk(hp).fit(Xa, y[itr])
            lls.append(log_loss(y[ite], m.predict_proba(Xb)[:, 1], labels=[0, 1]))
        except Exception:
            lls.append(np.inf)
    ll = float(np.mean(lls))
    if ll < bll:
        bll, best = ll, hp
Xa, Xb = design(kn, nh)
m = mk(best).fit(Xa, y)
p_ext = m.predict_proba(Xb)[:, 1]
nh['bm_Support vector machine'] = p_ext

R = json.load(open(A + '/res_benchmark8.json'))
R['Support vector machine'] = dict(
    final_hp='C=%g, gamma=%s' % best,
    internal_auroc=wauc(y, p_oof, w),
    internal_auprc=wauprc(y, p_oof, w),
    external_auroc=wauc(nh.y.values, p_ext, nh.wt.values),
    external_auprc=wauprc(nh.y.values, p_ext, nh.wt.values),
    external_brier=wbrier(nh.y.values, p_ext, nh.wt.values),
    external_oe=oe(nh.y.values, p_ext, nh.wt.values),
    external_slope=cal_slope(nh.y.values, p_ext, nh.wt.values)[0],
    seconds=time.time() - t0, retuned=True)
json.dump(R, open(A + '/res_benchmark8.json', 'w'), indent=1, default=float)
kn.to_parquet(A + '/kn_benchmark8.parquet')
nh.to_parquet(A + '/nh_benchmark8.parquet')
W('>> SVM retuned: internal %.4f external %.4f hp %s (%.0f s)'
  % (R['Support vector machine']['internal_auroc'],
     R['Support vector machine']['external_auroc'], best, time.time() - t0))
W('DONE')
LOG.close()
