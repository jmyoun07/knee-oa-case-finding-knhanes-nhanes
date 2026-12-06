# -*- coding: utf-8 -*-
"""Clinical-utility analyses with activity-limiting knee osteoarthritis as the primary target."""
import sys, os, io, json
import numpy as np, pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from metrics import (wauc, wauprc, wbrier, oe, cal_slope, thr_metrics, logit, wlogit_fit, ci)

A = sys.argv[1]
log = io.open(A + '/oa_utility_report.txt', 'w', encoding='utf-8')


def W(s=''):
    log.write(s + '\n'); print(s)


kn = pd.read_parquet(A + '/kn_mob_cohort.parquet')     # Korea, out-of-fold p_oof
nh = pd.read_parquet(A + '/nh_cohort.parquet')         # US, frozen p
kn = kn.rename(columns={'stratum': 'stra', 'cluster': 'psu'})
kn['y'] = ((kn.dm2 == 1) & kn.lq1ht.isin([3, 4])).astype(int)
nh['y'] = ((nh.mcq160a == 1) & (nh.mcq195 == 1) & nh.fnq440.isin([3, 4])).astype(int)
COH = [('Korea', kn, 'p_oof'), ('United States', nh, 'p')]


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


R = {}
W('=== PRIMARY TARGET: activity-limiting knee osteoarthritis ===')
for name, df, pc in COH:
    y = df.y.values; p = df[pc].values; w = df.wt.values
    d2 = pd.DataFrame(dict(y=y, p=p, wt=w, stra=df.stra.values, psu=df.psu.values))
    bs = psu_boot(d2, lambda g: (wauc(g.y.values, g.p.values, g.wt.values),
                                 wauprc(g.y.values, g.p.values, g.wt.values),
                                 oe(g.y.values, g.p.values, g.wt.values),
                                 cal_slope(g.y.values, g.p.values, g.wt.values)[0]), B=2000)
    lo, hi = ci(bs[:, 0])
    W('  %-14s n=%5d ev=%4d wprev=%5.2f%%  AUROC %.4f (%.3f-%.3f)  AUPRC %.3f  Brier %.4f'
      % (name, len(df), int(y.sum()), np.average(y, weights=w) * 100,
         wauc(y, p, w), lo, hi, wauprc(y, p, w), wbrier(y, p, w)))
    W('                 mean predicted %.2f%%  O:E %.3f (%.2f-%.2f)  slope %.3f (%.2f-%.2f)'
      % (np.average(p, weights=w) * 100, oe(y, p, w), *ci(bs[:, 2]),
         cal_slope(y, p, w)[0], *ci(bs[:, 3])))
    R.setdefault(name, {})['primary'] = dict(
        n=len(df), ev=int(y.sum()), wprev=float(np.average(y, weights=w)),
        auroc=wauc(y, p, w), lo=lo, hi=hi, auprc=wauprc(y, p, w), brier=wbrier(y, p, w),
        meanp=float(np.average(p, weights=w)), oe=oe(y, p, w), oe_ci=list(ci(bs[:, 2])),
        slope=cal_slope(y, p, w)[0], slope_ci=list(ci(bs[:, 3])))

W('')
W('=== RECALIBRATION (intercept only, estimated out of sample) ===')
PCV = {}
for name, df, pc in COH:
    y = df.y.values; p = df[pc].values; w = df.wt.values; lp = logit(p)
    b = wlogit_fit(y, np.ones((len(y), 1)), w, offset=lp)[0]
    rng = np.random.default_rng(20260720)
    psus = df[['stra', 'psu']].drop_duplicates().values
    order = rng.permutation(len(psus))
    fold = {tuple(psus[j]): i % 10 for i, j in enumerate(order)}
    fid = np.array([fold[(a_, b_)] for a_, b_ in zip(df.stra.values, df.psu.values)])
    pcv = np.zeros(len(y))
    for k in range(10):
        tr, te = fid != k, fid == k
        a = wlogit_fit(y[tr], np.ones((tr.sum(), 1)), w[tr], offset=lp[tr])[0]
        pcv[te] = 1 / (1 + np.exp(-(lp[te] + a)))
    PCV[name] = pcv
    W('  %-14s correction %+.4f log-odds   after update: O:E %.3f  slope %.3f  AUROC %.4f'
      % (name, b, oe(y, pcv, w), cal_slope(y, pcv, w)[0], wauc(y, pcv, w)))
    R[name]['recal'] = dict(const=float(b), oe=oe(y, pcv, w),
                            slope=cal_slope(y, pcv, w)[0], auroc=wauc(y, pcv, w))

W('')
W('=== RISK STRATA (recalibrated) ===')
bands = [(0, 0.01), (0.01, 0.025), (0.025, 0.05), (0.05, 0.10), (0.10, 0.20), (0.20, 1.01)]
for name, df, pc in COH:
    y = df.y.values; w = df.wt.values; pcv = PCV[name]
    W('  %s' % name)
    rows = []
    for lo_, hi_ in bands:
        m = (pcv >= lo_) & (pcv < hi_)
        if m.sum() == 0:
            continue
        rows.append(dict(band='%.1f-%.0f%%' % (lo_ * 100, min(hi_, 1) * 100), n=int(m.sum()),
                         pop=float(w[m].sum() / w.sum()),
                         obs=float(np.average(y[m], weights=w[m])),
                         casesh=float((w[m] * y[m]).sum() / (w * y).sum())))
        W('      %-10s n=%5d  %5.1f%% of adults  observed %5.2f%%  holds %5.1f%% of cases'
          % (rows[-1]['band'], rows[-1]['n'], rows[-1]['pop'] * 100,
             rows[-1]['obs'] * 100, rows[-1]['casesh'] * 100))
    R[name]['strata'] = rows
    q = np.quantile(pcv, np.linspace(0, 1, 11)); q[0] = -1; q[-1] = 2
    dec = np.digitize(pcv, q[1:-1]); top = dec == 9; bot = dec < 5
    W('      top decile observed %.1f%% (holds %.1f%% of cases); bottom half %.2f%%'
      % (np.average(y[top], weights=w[top]) * 100,
         (w[top] * y[top]).sum() / (w * y).sum() * 100,
         np.average(y[bot], weights=w[bot]) * 100))
    R[name]['top_decile'] = dict(obs=float(np.average(y[top], weights=w[top])),
                                 case_share=float((w[top] * y[top]).sum() / (w * y).sum()),
                                 bottom_half=float(np.average(y[bot], weights=w[bot])))

W('')
W('=== OPERATING CHARACTERISTICS (recalibrated) ===')
for name, df, pc in COH:
    y = df.y.values; w = df.wt.values; pcv = PCV[name]
    W('  %s' % name)
    ops = []
    for tgt, lab in [(0.70, '70%'), (0.80, '80%'), (0.90, '90%')]:
        o = np.argsort(-pcv); cum = np.cumsum((w * y)[o]) / (w * y).sum()
        t = pcv[o][min(np.searchsorted(cum, tgt), len(o) - 1)]
        m = thr_metrics(y, pcv, w, t)
        ops.append(dict(target=lab, thr=float(t), **{k: float(v) for k, v in m.items()},
                        nna=float(1 / m['ppv'])))
        W('      sens %s: thr %5.2f%%  sens %5.1f%%  spec %5.1f%%  PPV %5.1f%%  NPV %5.1f%%  '
          'assessed %3.0f/1000  NNA %4.1f'
          % (lab, t * 100, m['sens'] * 100, m['spec'] * 100, m['ppv'] * 100, m['npv'] * 100,
             m['flag'] * 1000, 1 / m['ppv']))
    R[name]['operating'] = ops

W('')
W('=== SUBGROUPS (primary target) ===')
for name, df, pc in COH:
    W('  %s' % name)
    subs = [('Men', df.male == 1), ('Women', df.male == 0),
            ('Age 40-59', df.age < 60), ('Age 60-79', df.age >= 60)]
    rows = []
    for nm, m in subs:
        m = m.fillna(False).values
        s = df[m]
        d3 = pd.DataFrame(dict(y=s.y.values, p=s[pc].values, wt=s.wt.values,
                               stra=s.stra.values, psu=s.psu.values))
        bs = psu_boot(d3, lambda g: wauc(g.y.values, g.p.values, g.wt.values), B=1000)
        lo, hi = ci(bs)
        rows.append(dict(sub=nm, n=int(m.sum()), ev=int(s.y.sum()),
                         auroc=wauc(s.y.values, s[pc].values, s.wt.values), lo=lo, hi=hi))
        W('      %-11s n=%5d ev=%4d  AUROC %.4f (%.3f-%.3f)' % (nm, m.sum(), int(s.y.sum()),
                                                                rows[-1]['auroc'], lo, hi))
    R[name]['subgroups'] = rows

np.save(A + '/oa_pcv_korea.npy', PCV['Korea'])
np.save(A + '/oa_pcv_us.npy', PCV['United States'])
json.dump(R, open(A + '/res_oa_utility.json', 'w'), indent=1, default=float)
log.close()
