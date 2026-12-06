# -*- coding: utf-8 -*-
"""Side-by-side Korea/US decomposition using identical comparator definitions."""
import sys, os, io, json
import numpy as np, pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from metrics import wauc, wauprc, ci

A = sys.argv[1]
log = io.open(A + '/compare_report.txt', 'w', encoding='utf-8')


def W(s=''):
    log.write(s + '\n'); print(s)


kn = pd.read_parquet(A + '/kn_mob_cohort.parquet')      # Korea, has LQ_1HT, p_oof
nh = pd.read_parquet(A + '/nh_cohort.parquet')          # US
nh['y_mob'] = nh.fnq440.isin([3, 4]).astype(int)
nh['y_oa_mob'] = ((nh.mcq160a == 1) & (nh.mcq195 == 1) & nh.fnq440.isin([3, 4])).astype(int)
# kn_mob_cohort.parquet carries y_mob but not y_oa_mob, so derive it here with the
# same definition oa_utility.py uses, and this script then runs on its own.
if 'y_oa_mob' not in kn.columns:
    kn['y_oa_mob'] = ((kn.dm2 == 1) & kn.lq1ht.isin([3, 4])).astype(int)

# --- arthritis status, harmonised ---
# Korea: DM1_dg any arthritis; DM2_dg osteoarthritis; DM3_dg rheumatoid
kn['art_any'] = (kn.dm1 == 1) | (kn.dm2 == 1) | (kn.dm3 == 1)
kn['art_oa'] = (kn.dm2 == 1)
kn['art_other'] = kn.art_any & ~kn.art_oa
# US: MCQ160A any arthritis; MCQ195==1 osteoarthritis type
nh['art_any'] = (nh.mcq160a == 1)
nh['art_oa'] = (nh.mcq160a == 1) & (nh.mcq195 == 1)
nh['art_other'] = nh.art_any & ~nh.art_oa

W('=== ARTHRITIS ASCERTAINMENT, adults 40-79 (unweighted counts) ===')
for nm, df in [('Korea (n=%d)' % len(kn), kn), ('US    (n=%d)' % len(nh), nh)]:
    W('  %-18s any arthritis %5d (%4.1f%%) | osteoarthritis %5d (%4.1f%%) | other type %4d (%4.1f%%)'
      % (nm, df.art_any.sum(), df.art_any.mean() * 100,
         df.art_oa.sum(), df.art_oa.mean() * 100,
         df.art_other.sum(), df.art_other.mean() * 100))


def boot_auc(ycase, p, B=3000, seed=7):
    """Case-vs-comparator AUROC with bootstrap CI, unweighted."""
    rng = np.random.default_rng(seed)
    est = wauc(ycase, p, np.ones(len(p)))
    ic, inc = np.flatnonzero(ycase == 1), np.flatnonzero(ycase == 0)
    if len(ic) < 5 or len(inc) < 5:
        return est, np.nan, np.nan
    bb = []
    for _ in range(B):
        ii = np.concatenate([rng.choice(ic, len(ic), True), rng.choice(inc, len(inc), True)])
        bb.append(wauc(ycase[ii], p[ii], np.ones(len(ii))))
    lo, hi = ci(np.array(bb))
    return est, lo, hi


W('')
W('=== WITHIN SEVERE MOBILITY LIMITATION: can the score identify osteoarthritis? ===')
W('    (cases = osteoarthritis diagnosed; all individuals already have severe limitation)')
W('')
W('  %-8s %-34s %5s %5s   %s' % ('country', 'comparator group', 'case', 'comp', 'AUROC (95% CI)'))
OUT = {}
for cname, df, pcol in [('Korea', kn, 'p_oof'), ('US', nh, 'p')]:
    sev = df[df.y_mob == 1]
    p = sev[pcol].values
    oa = sev.art_oa.values.astype(int)
    rows = [
        ('all comparators', np.ones(len(sev), bool)),
        ('comparators with another arthritis type', oa.astype(bool) | sev.art_other.values),
        ('comparators with no arthritis at all', oa.astype(bool) | (~sev.art_any.values)),
    ]
    for lab, sel in rows:
        yy = oa[sel]; pp = p[sel]
        est, lo, hi = boot_auc(yy, pp)
        W('  %-8s %-34s %5d %5d   %.3f (%.3f-%.3f)'
          % (cname, lab[:34], int(yy.sum()), int((yy == 0).sum()), est, lo, hi))
        OUT.setdefault(cname, {})[lab] = dict(est=est, lo=lo, hi=hi,
                                              ncase=int(yy.sum()), ncomp=int((yy == 0).sum()))
    W('')

W('=== FUNCTIONAL vs DIAGNOSTIC TARGET, same score, each country ===')
W('  %-8s %-40s %6s %7s  %s' % ('country', 'target', 'events', 'wprev', 'AUROC'))
for cname, df, pcol in [('Korea', kn, 'p_oof'), ('US', nh, 'p')]:
    w = df.wt.values; p = df[pcol].values
    for lab, y in [('mobility disability, any cause', df.y_mob.values),
                   ('osteoarthritis-attributed mobility disability', df.y_oa_mob.values)]:
        W('  %-8s %-40s %6d %6.2f%%  %.4f'
          % (cname, lab[:40], int(y.sum()), np.average(y, weights=w) * 100, wauc(y, p, w)))
    OUT.setdefault(cname, {})['func_minus_dx'] = float(
        wauc(df.y_mob.values, p, w) - wauc(df.y_oa_mob.values, p, w))
    W('  %-8s %-40s %6s %7s  %+.4f' % ('', 'difference (functional - diagnostic)', '', '',
                                       OUT[cname]['func_minus_dx']))
    W('')

W('=== SCORE AMONG ADULTS WITH NO ARTHRITIS DIAGNOSIS (mobility target) ===')
for cname, df, pcol in [('Korea', kn, 'p_oof'), ('US', nh, 'p')]:
    m = ~df.art_any.values
    ss = df[m]
    W('  %-8s n=%5d  events=%4d  AUROC %.4f'
      % (cname, len(ss), int(ss.y_mob.sum()),
         wauc(ss.y_mob.values, ss[pcol].values, ss.wt.values)))
json.dump(OUT, open(A + '/res_compare.json', 'w'), indent=1, default=float)
log.close()
