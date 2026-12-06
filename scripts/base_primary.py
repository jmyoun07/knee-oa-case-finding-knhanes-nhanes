# -*- coding: utf-8 -*-
"""Baselines evaluated against the primary (knee-osteoarthritis) target in each cohort."""
import sys, os, json
import numpy as np, pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from metrics import wauc, ci

A = sys.argv[1]
kn = pd.read_parquet(A + '/kn_cohort_oof.parquet').rename(
    columns={'stratum': 'stra', 'cluster': 'psu'})
nh = pd.read_parquet(A + '/nh_cohort.parquet')
nb = pd.read_parquet(sys.argv[2] + '/results/posthoc/baseline_external_predictions.parquet')
nh['y'] = ((nh.mcq160a == 1) & (nh.mcq195 == 1) & nh.fnq440.isin([3, 4])).astype(int)

NAMES = ['Age only', 'Age + sex', 'Age + body mass index', 'Self-rated health only',
         'Self-rated health + physical activity', 'Full 8-item model']
US_COL = {'Age only': 'Age only', 'Age + sex': 'Age + sex', 'Age + body mass index': 'Age + BMI',
          'Self-rated health only': 'Self-rated health only',
          'Self-rated health + physical activity': 'Physical activity + self-rated health',
          'Full 8-item model': '8-predictor model'}


def psu_boot(df, col, ycol, B=1000, seed=11):
    rng = np.random.default_rng(seed)
    keys = df[['stra', 'psu']].drop_duplicates()
    by = {s: g[['stra', 'psu']].values for s, g in keys.groupby('stra')}
    idx = {tuple(k): np.flatnonzero((df.stra.values == k[0]) & (df.psu.values == k[1]))
           for k in keys.values}
    out = []
    for _ in range(B):
        parts = []
        for s, arr in by.items():
            for j in rng.integers(0, len(arr), len(arr)):
                parts.append(idx[tuple(arr[j])])
        g = df.iloc[np.concatenate(parts)]
        out.append(wauc(g[ycol].values, g[col].values, g.wt.values))
    return ci(np.array(out))


print('--- baselines against the primary target ---')
print('  %-40s %-26s %s' % ('model', 'Korea, internal (95% CI)', 'United States, external (95% CI)'))
R = {}
nh2 = nh.rename(columns={'stra': 'stra', 'psu': 'psu'})
for n in NAMES:
    kcol = 'p_' + n
    ka = wauc(kn.y_dev.values, kn[kcol].values, kn.wt.values)
    klo, khi = psu_boot(kn, kcol, 'y_dev')
    nh2['_p'] = nb[US_COL[n]].values
    ua = wauc(nh2.y.values, nh2._p.values, nh2.wt.values)
    ulo, uhi = psu_boot(nh2, '_p', 'y')
    print('  %-40s %.3f (%.3f-%.3f)        %.3f (%.3f-%.3f)' % (n, ka, klo, khi, ua, ulo, uhi))
    R[n] = dict(kr=ka, kr_lo=klo, kr_hi=khi, us=ua, us_lo=ulo, us_hi=uhi)
json.dump(R, open(A + '/res_baselines_primary.json', 'w'), indent=1, default=float)
