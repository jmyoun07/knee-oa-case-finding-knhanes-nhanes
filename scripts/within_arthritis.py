# -*- coding: utf-8 -*-
"""Does the model still help when the arthritis diagnosis is already known?"""
import sys, os, io, json
import numpy as np, pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from metrics import wauc, ci

A = sys.argv[1]
log = io.open(A + '/within_arthritis_report.txt', 'w', encoding='utf-8')


def W(s=''):
    log.write(s + '\n'); print(s)


nh = pd.read_parquet(A + '/nh_cohort.parquet')
nh['y'] = ((nh.mcq160a == 1) & (nh.mcq195 == 1) & nh.fnq440.isin([3, 4])).astype(int)
pcv = np.load(A + '/oa_pcv_us.npy')
nh['pcv'] = pcv
w_all = nh.wt.values
W0 = w_all.sum()
total_cases = (w_all * nh.y.values).sum()
W('whole cohort: %d adults, %d cases, %.1f cases per 1,000'
  % (len(nh), nh.y.sum(), total_cases / W0 * 1000))
W('')

art = nh[nh.mcq160a == 1].copy()
wa = art.wt.values
W('=== AMONG ADULTS WHO ALREADY REPORT AN ARTHRITIS DIAGNOSIS ===')
W('  n = %d (%.1f%% of adults, %.0f per 1,000)'
  % (len(art), wa.sum() / W0 * 100, wa.sum() / W0 * 1000))
W('  cases among them: %d (%.1f%% of this group; %.0f%% of all cases)'
  % (art.y.sum(), np.average(art.y, weights=wa) * 100,
     (wa * art.y.values).sum() / total_cases * 100))
a = wauc(art.y.values, art.pcv.values, wa)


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


bs = psu_boot(art, lambda g: wauc(g.y.values, g.pcv.values, g.wt.values))
lo, hi = ci(bs)
W('  model AUROC within this group: %.3f (95%% CI %.3f-%.3f)' % (a, lo, hi))
W('')
W('=== SAME BUDGET, THREE WAYS (per 1,000 adults in the whole population) ===')


def topk_within(df, frac_of_pop):
    """Highest-scoring members of df making up frac_of_pop of the WHOLE population."""
    o = np.argsort(-df.pcv.values)
    cw = np.cumsum(df.wt.values[o]) / W0
    k = np.searchsorted(cw, frac_of_pop)
    sel = np.zeros(len(df), bool)
    sel[o[:k + 1]] = True
    return sel


rows = []
for budget in (0.10, 0.20):
    # (a) model in the whole population
    o = np.argsort(-nh.pcv.values)
    cw = np.cumsum(w_all[o]) / W0
    k = np.searchsorted(cw, budget)
    sel = np.zeros(len(nh), bool); sel[o[:k + 1]] = True
    c_all = (w_all[sel] * nh.y.values[sel]).sum() / W0 * 1000
    # (b) model applied only within the arthritis-diagnosed group
    s2 = topk_within(art, budget)
    c_art = (wa[s2] * art.y.values[s2]).sum() / W0 * 1000
    ppv_art = (wa[s2] * art.y.values[s2]).sum() / wa[s2].sum()
    # (c) a random subset of the arthritis-diagnosed group (no ranking)
    share = budget / (wa.sum() / W0)
    c_rand = (wa * art.y.values).sum() / W0 * 1000 * min(share, 1.0)
    W('  budget %d%% of adults (%.0f assessed per 1,000):' % (budget * 100, budget * 1000))
    W('     model, whole population               %5.1f cases per 1,000' % c_all)
    W('     model, within arthritis-diagnosed     %5.1f cases per 1,000  (PPV %.1f%%)'
      % (c_art, ppv_art * 100))
    W('     arthritis-diagnosed, unranked         %5.1f cases per 1,000' % c_rand)
    rows.append(dict(budget=budget, model_all=c_all, model_within=c_art,
                     ppv_within=float(ppv_art), unranked=c_rand))
W('')
W('  assess ALL arthritis-diagnosed (334 per 1,000): %.1f cases per 1,000 (PPV %.1f%%)'
  % ((wa * art.y.values).sum() / W0 * 1000,
     (wa * art.y.values).sum() / wa.sum() * 100))
json.dump(dict(auroc_within=a, lo=lo, hi=hi,
               n=len(art), share=float(wa.sum() / W0),
               prev=float(np.average(art.y, weights=wa)), budgets=rows),
          open(A + '/res_within_arthritis.json', 'w'), indent=1, default=float)
log.close()
