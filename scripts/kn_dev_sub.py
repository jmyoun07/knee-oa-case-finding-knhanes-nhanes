# -*- coding: utf-8 -*-
"""Internal (development-target) subgroups, calibration and utility in KNHANES."""
import sys, os, io, json
import numpy as np, pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from metrics import wauc, wauprc, wbrier, oe, cal_slope, thr_metrics, logit, wlogit_fit, ci

A = sys.argv[1]
d = pd.read_parquet(A + '/kn_cohort_oof.parquet').rename(
    columns={'stratum': 'stra', 'cluster': 'psu'})
y = d.y_dev.values; p = d.p_oof.values; w = d.wt.values
log = io.open(A + '/kn_dev_report.txt', 'w', encoding='utf-8')


def W(s=''):
    log.write(s + '\n'); print(s)


def psu_boot(df, fn, B=1000, seed=20260720):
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


R = {}
W('=== KNHANES internal, development target (n=%d, %d events) ===' % (len(d), int(y.sum())))
W('  AUROC %.4f  AUPRC %.4f  Brier %.5f  O:E %.3f  slope %.3f  mean predicted %.3f%%'
  % (wauc(y, p, w), wauprc(y, p, w), wbrier(y, p, w), oe(y, p, w), cal_slope(y, p, w)[0],
     np.average(p, weights=w) * 100))
W('')
W('--- internal risk strata ---')
bands = [(0, 0.01), (0.01, 0.025), (0.025, 0.05), (0.05, 0.10), (0.10, 1.01)]
for lo_, hi_ in bands:
    m = (p >= lo_) & (p < hi_)
    if m.sum() == 0:
        continue
    W('    %-10s n=%5d  %5.1f%% of adults  observed %5.2f%%  holds %5.1f%% of cases'
      % ('%.1f-%.0f%%' % (lo_ * 100, min(hi_, 1) * 100), int(m.sum()),
         w[m].sum() / w.sum() * 100, np.average(y[m], weights=w[m]) * 100,
         (w[m] * y[m]).sum() / (w * y).sum() * 100))
W('')
W('--- internal subgroups ---')
rows = []
for nm, m in [('Men', d.male == 1), ('Women', d.male == 0),
              ('Age 40-59', d.age < 60), ('Age 60-79', d.age >= 60)]:
    m = m.fillna(False).values
    s = d[m]
    d3 = pd.DataFrame(dict(y=s.y_dev.values, p=s.p_oof.values, wt=s.wt.values,
                           stra=s.stra.values, psu=s.psu.values))
    bs = psu_boot(d3, lambda g: wauc(g.y.values, g.p.values, g.wt.values))
    lo, hi = ci(bs)
    rows.append(dict(sub=nm, n=int(m.sum()), ev=int(s.y_dev.sum()),
                     auroc=wauc(s.y_dev.values, s.p_oof.values, s.wt.values), lo=lo, hi=hi))
    W('    %-11s n=%5d ev=%4d  AUROC %.4f (%.3f-%.3f)'
      % (nm, m.sum(), int(s.y_dev.sum()), rows[-1]['auroc'], lo, hi))
R['subgroups'] = rows
R['internal'] = dict(auroc=wauc(y, p, w), auprc=wauprc(y, p, w), brier=wbrier(y, p, w),
                     oe=oe(y, p, w), slope=cal_slope(y, p, w)[0],
                     meanp=float(np.average(p, weights=w)))
json.dump(R, open(A + '/res_kn_dev.json', 'w'), indent=1, default=float)
log.close()
