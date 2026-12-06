# -*- coding: utf-8 -*-
"""Korean frozen baselines: same nested CV procedure, fewer predictors."""
import sys, os
import numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import log_loss

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from metrics import wauc, ci

A = sys.argv[1]
d = pd.read_parquet(A + '/kn_cohort_oof.parquet')
GRID = [0.0001, 0.001, 0.01, 0.1, 1, 10, 100]
SETS = {
    'Age only': (['age'], [], False),
    'Age + sex': (['age'], ['male'], False),
    'Age + body mass index': (['age', 'bmi'], [], False),
    'Self-rated health only': (['srh'], [], False),
    'Self-rated health + physical activity': (['srh'], ['active'], False),
    'Full 8-item model': (['age', 'bmi', 'waist', 'srh', 'ncomorb'], ['male', 'active'], True),
}


def design(tr, te, cont, binv, edu):
    out = []
    med = {c: tr[c].median() for c in cont}
    for frame in (tr, te):
        cols = pd.DataFrame({c: frame[c].fillna(med[c]).astype(float).values for c in cont})
        out.append(cols)
    for c in cont:
        mu = out[0][c].mean(); sd = out[0][c].std(ddof=0) or 1.0
        for o in out:
            o[c] = (o[c] - mu) / sd
    for i, frame in enumerate((tr, te)):
        for c in binv:
            mode = tr[c].mode()
            out[i][c] = frame[c].fillna(mode.iloc[0] if len(mode) else 0.0).astype(float).values
        if edu:
            em = tr['edu'].mode()
            e = frame['edu'].fillna(em.iloc[0] if len(em) else 2.0)
            out[i]['edu_mid'] = (e.values == 1).astype(float)
            out[i]['edu_high'] = (e.values == 2).astype(float)
    return out[0].values, out[1].values


y = d.y_dev.values; g = d.cluster.values
res = {}
for name, (cont, binv, edu) in SETS.items():
    oof_all = np.zeros((10, len(d)))
    for rep, seed in enumerate(range(20260720, 20260730)):
        outer = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
        oof = np.zeros(len(d))
        for tri, tei in outer.split(d, y, groups=g):
            tr, te = d.iloc[tri], d.iloc[tei]
            inner = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
            best, bll = None, np.inf
            for C in GRID:
                lls = []
                for itr, ite in inner.split(tr, y[tri], groups=g[tri]):
                    Xa, Xb = design(tr.iloc[itr], tr.iloc[ite], cont, binv, edu)
                    try:
                        m = LogisticRegression(C=C, solver='lbfgs', max_iter=5000).fit(Xa, y[tri][itr])
                        lls.append(log_loss(y[tri][ite], m.predict_proba(Xb)[:, 1], labels=[0, 1]))
                    except Exception:
                        lls.append(np.inf)
                ll = float(np.mean(lls))
                if ll < bll:
                    bll, best = ll, C
            Xa, Xb = design(tr, te, cont, binv, edu)
            m = LogisticRegression(C=best, solver='lbfgs', max_iter=5000).fit(Xa, y[tri])
            oof[tei] = m.predict_proba(Xb)[:, 1]
        oof_all[rep] = oof
    d['p_' + name] = oof_all.mean(axis=0)
    res[name] = d['p_' + name].values
    print('done:', name)

s = d[d.lq1ht.notna()].copy()
s['y_mob'] = s.lq1ht.isin([3, 4]).astype(int)
w = s.wt.values


def psu_boot_auc(df, col, B=1000, seed=11):
    rng = np.random.default_rng(seed)
    keys = df[['stratum', 'cluster']].drop_duplicates()
    by = {k: gg[['stratum', 'cluster']].values for k, gg in keys.groupby('stratum')}
    idx = {tuple(k): np.flatnonzero((df.stratum.values == k[0]) & (df.cluster.values == k[1]))
           for k in keys.values}
    out = []
    for _ in range(B):
        parts = []
        for k, arr in by.items():
            for j in rng.integers(0, len(arr), len(arr)):
                parts.append(idx[tuple(arr[j])])
        ii = np.concatenate(parts)
        gg = df.iloc[ii]
        out.append(wauc(gg.y_mob.values, gg[col].values, gg.wt.values))
    return ci(np.array(out))


print()
print('--- KOREA: frozen baselines against the mobility-disability target ---')
for name in SETS:
    col = 'p_' + name
    a = wauc(s.y_mob.values, s[col].values, w)
    lo, hi = psu_boot_auc(s, col)
    print('  %-40s AUROC %.4f (%.3f-%.3f)' % (name, a, lo, hi))
d.to_parquet(A + '/kn_cohort_oof.parquet')
s.to_parquet(A + '/kn_mob_cohort.parquet')
