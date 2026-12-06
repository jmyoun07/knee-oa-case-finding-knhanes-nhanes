# -*- coding: utf-8 -*-
"""Confidence intervals and paired differences for the eight-algorithm benchmark."""
import sys, os, io, json
import numpy as np, pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from metrics import wauc, wauprc, wbrier, oe, cal_slope, ci

A = sys.argv[1]
log = io.open(A + '/bench_stats_report.txt', 'w', encoding='utf-8')


def W(s=''):
    log.write(s + '\n'); print(s)


kn = pd.read_parquet(A + '/kn_benchmark8.parquet')
nh = pd.read_parquet(A + '/nh_benchmark8.parquet')
BM = json.load(open(A + '/res_benchmark8.json'))
ORDER = ['Logistic regression', 'Ridge logistic regression', 'Elastic net logistic regression',
         'k-nearest neighbours', 'Support vector machine', 'Random forest',
         'Gradient boosting', 'Multilayer perceptron']
LABEL = {'Logistic regression': 'Logistic regression (unpenalised)',
         'Ridge logistic regression': 'Ridge logistic regression (selected)',
         'Elastic net logistic regression': 'Elastic net logistic regression',
         'k-nearest neighbours': 'k-nearest neighbours',
         'Support vector machine': 'Support vector machine (RBF kernel)',
         'Random forest': 'Random forest',
         'Gradient boosting': 'Gradient boosting (LightGBM)',
         'Multilayer perceptron': 'Multilayer perceptron'}

y_i, w_i = kn.y_dev.values, kn.wt.values
y_e, w_e = nh.y.values, nh.wt.values


def psu_boot(df, fn, B=2000, seed=20260720):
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
        try:
            out.append(fn(df.iloc[np.concatenate(parts)]))
        except Exception:
            pass
    return np.array(out, dtype=float)


ref = nh['bm_Ridge logistic regression'].values
R = {}
W('=== EIGHT-ALGORITHM BENCHMARK, primary outcome ===')
W('  %-38s %-8s %-24s %-7s %-7s %s'
  % ('algorithm', 'internal', 'external (95% CI)', 'AUPRC', 'slope', 'diff from ridge (95% CI)'))
for n in ORDER:
    pi = kn['bm_' + n].values
    pe = nh['bm_' + n].values
    ai = wauc(y_i, pi, w_i)
    ae = wauc(y_e, pe, w_e)
    d2 = pd.DataFrame(dict(y=y_e, p=pe, a=ref, wt=w_e, stra=nh.stra.values, psu=nh.psu.values))
    bs = psu_boot(d2, lambda g: (wauc(g.y.values, g.p.values, g.wt.values),
                                 wauc(g.y.values, g.a.values, g.wt.values)
                                 - wauc(g.y.values, g.p.values, g.wt.values)), B=2000)
    lo, hi = ci(bs[:, 0])
    dlo, dhi = ci(bs[:, 1])
    dest = wauc(y_e, ref, w_e) - ae
    ap = wauprc(y_e, pe, w_e)
    sl = cal_slope(y_e, pe, w_e)[0]
    isref = (n == 'Ridge logistic regression')
    W('  %-38s %-8.4f %.4f (%.3f-%.3f)       %-7.3f %-7.3f %s'
      % (LABEL[n], ai, ae, lo, hi, ap, sl,
         'reference' if isref else '%+.3f (%+.3f to %+.3f)' % (dest, dlo, dhi)))
    R[n] = dict(label=LABEL[n], internal=ai, external=ae, lo=lo, hi=hi, auprc=ap, slope=sl,
                brier=wbrier(y_e, pe, w_e), oe=oe(y_e, pe, w_e),
                diff=(None if isref else dest), dlo=(None if isref else dlo),
                dhi=(None if isref else dhi),
                hp=BM.get(n, {}).get('final_hp'))
W('')
W('ridge reproduction check: internal %.4f (published 0.906), external %.4f (published 0.8475)'
  % (R['Ridge logistic regression']['internal'], R['Ridge logistic regression']['external']))
json.dump(R, open(A + '/res_bench_stats.json', 'w'), indent=1, default=float)
log.close()
