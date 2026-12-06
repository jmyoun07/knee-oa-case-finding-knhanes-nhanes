# -*- coding: utf-8 -*-
"""Head-to-head screening strategies in the validation cohort, at matched budgets."""
import sys, os, io, json
import numpy as np, pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from metrics import wauc, ci, logit, wlogit_fit

A, REPO = sys.argv[1], sys.argv[2]
log = io.open(A + '/strategies_report.txt', 'w', encoding='utf-8')


def W(s=''):
    log.write(s + '\n'); print(s)


nh = pd.read_parquet(A + '/nh_cohort.parquet')
nh['y'] = ((nh.mcq160a == 1) & (nh.mcq195 == 1) & nh.fnq440.isin([3, 4])).astype(int)
base = pd.read_parquet(REPO + '/results/posthoc/baseline_external_predictions.parquet')
y = nh.y.values
w = nh.wt.values
W0 = w.sum()
prev = np.average(y, weights=w)
W('validation cohort n=%d, cases=%d, weighted prevalence %.2f%%' % (len(nh), y.sum(), prev * 100))
W('cases per 1,000 adults in the population: %.1f' % (prev * 1000))
W('')


def cv_recal(p):
    """Intercept-only update, estimated out of sample by PSU-grouped 10-fold CV."""
    lp = logit(p)
    rng = np.random.default_rng(20260720)
    psus = nh[['stra', 'psu']].drop_duplicates().values
    order = rng.permutation(len(psus))
    fold = {tuple(psus[j]): i % 10 for i, j in enumerate(order)}
    fid = np.array([fold[(a_, b_)] for a_, b_ in zip(nh.stra.values, nh.psu.values)])
    out = np.zeros(len(p))
    for k in range(10):
        tr, te = fid != k, fid == k
        a = wlogit_fit(y[tr], np.ones((tr.sum(), 1)), w[tr], offset=lp[tr])[0]
        out[te] = 1 / (1 + np.exp(-(lp[te] + a)))
    return out


SCORES = {
    'Full 8-item model': nh.p.values,
    'Age and body mass index': base['Age + BMI'].values,
    'Self-rated health and physical activity': base['Physical activity + self-rated health'].values,
    'Age alone': base['Age only'].values,
}
RECAL = {k: cv_recal(v) for k, v in SCORES.items()}


def topfrac(score, frac):
    """Select the highest-scoring adults making up `frac` of the weighted population."""
    o = np.argsort(-score)
    cw = np.cumsum(w[o]) / W0
    k = np.searchsorted(cw, frac)
    sel = np.zeros(len(score), bool)
    sel[o[:k + 1]] = True
    return sel


def summarise(sel):
    sw = w[sel].sum()
    cases = (w[sel] * y[sel]).sum()
    return dict(share=sw / W0, screened_per_1000=sw / W0 * 1000,
                cases_found_per_1000=cases / W0 * 1000,
                ppv=cases / sw if sw > 0 else np.nan,
                nna=sw / cases if cases > 0 else np.nan,
                capture=cases / (w * y).sum())


R = {}
for budget in (0.10, 0.20):
    W('=== SCREENING BUDGET: top %d%% of adults ===' % (budget * 100))
    W('  %-42s %7s %7s %7s %7s' % ('strategy', 'cases/1000', 'PPV', 'NNA', 'capture'))
    ref = None
    for name, sc in SCORES.items():
        s = summarise(topfrac(sc, budget))
        if ref is None:
            ref = s
        extra = s['cases_found_per_1000'] - ref['cases_found_per_1000']
        W('  %-42s %7.1f %6.1f%% %7.1f %6.1f%%%s'
          % (name, s['cases_found_per_1000'], s['ppv'] * 100, s['nna'], s['capture'] * 100,
             '' if name == 'Full 8-item model' else '   (%+.1f vs model)' % extra))
        R.setdefault('budget_%d' % (budget * 100), {})[name] = s
    W('')

W('=== FIXED CLINICAL RULES (no budget constraint) ===')
W('  %-42s %7s %7s %7s %7s' % ('strategy', 'screened/1000', 'cases/1000', 'PPV', 'NNA'))
RULES = {
    'Everyone with an arthritis diagnosis': (nh.mcq160a == 1).values,
    'Everyone aged 65 years or more': (nh.age >= 65).values,
    'Everyone with body mass index 30 or more': (nh.bmi >= 30).fillna(False).values,
    'Everyone (assess all)': np.ones(len(nh), bool),
}
for name, sel in RULES.items():
    s = summarise(sel)
    W('  %-42s %10.0f %9.1f %6.1f%% %7.1f'
      % (name, s['screened_per_1000'], s['cases_found_per_1000'], s['ppv'] * 100, s['nna']))
    R.setdefault('rules', {})[name] = s

W('')
W('=== MATCHED-WORKLOAD COMPARISON against the arthritis-diagnosis rule ===')
art = summarise((nh.mcq160a == 1).values)
mod = summarise(topfrac(RECAL['Full 8-item model'], art['share']))
W('  Screening the same number of adults (%.0f per 1,000):' % art['screened_per_1000'])
W('    arthritis-diagnosis rule  finds %.1f cases per 1,000 (PPV %.1f%%)'
  % (art['cases_found_per_1000'], art['ppv'] * 100))
W('    model                     finds %.1f cases per 1,000 (PPV %.1f%%)'
  % (mod['cases_found_per_1000'], mod['ppv'] * 100))
W('    difference                %+.1f cases per 1,000' % (mod['cases_found_per_1000']
                                                           - art['cases_found_per_1000']))
R['matched_vs_arthritis'] = dict(rule=art, model=mod)

W('')
W('=== DECISION CURVE INPUTS (recalibrated scores) ===')
ts = np.round(np.arange(0.02, 0.21, 0.01), 3)
dca = {}
for name in ['Full 8-item model', 'Age and body mass index']:
    p = RECAL[name]
    vals = []
    for t in ts:
        pos = p >= t
        tpw = (w * (pos & (y == 1))).sum() / W0
        fpw = (w * (pos & (y == 0))).sum() / W0
        vals.append(tpw - fpw * (t / (1 - t)))
    dca[name] = vals
dca['Assess all'] = [prev - (1 - prev) * (t / (1 - t)) for t in ts]
dca['thresholds'] = list(ts)
R['dca'] = dca
for t, a, b, c in zip(ts, dca['Full 8-item model'], dca['Age and body mass index'], dca['Assess all']):
    if round(t * 100) in (5, 10, 15, 20):
        W('  threshold %2.0f%%: model %+.1f, age+BMI %+.1f, assess all %+.1f net cases per 1,000'
          % (t * 100, a * 1000, b * 1000, c * 1000))

np.save(A + '/recal_agebmi.npy', RECAL['Age and body mass index'])
json.dump(R, open(A + '/res_strategies.json', 'w'), indent=1, default=float)
log.close()
