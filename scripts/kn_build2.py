# -*- coding: utf-8 -*-
"""Rebuild the KNHANES cohort with corrected codings, verify everything, add the mobility target."""
import sys, os, io
import numpy as np, pandas as pd, pyreadstat

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from metrics import wauc

DD, POOLED, OUTDIR = sys.argv[1], sys.argv[2], sys.argv[3]
kn = pd.read_parquet(POOLED)

# educ (학력) is a separate variable from edu; merge it in
educ = []
for f in ['HN19_all.sav', 'HN20_all.sav', 'HN21_all.sav']:
    t, _ = pyreadstat.read_sav(os.path.join(DD, f), usecols=['ID', 'educ'])
    t['_src'] = f[2:4]
    educ.append(t)
kn = kn.merge(pd.concat(educ, ignore_index=True), on=['ID', '_src'], how='left')

kn['wt'] = kn['wt_itvex'] / 3.0
kn['stratum'] = kn['_src'].astype(str) + '_' + kn['kstrata'].astype(str)
kn['cluster'] = kn['_src'].astype(str) + '_' + kn['psu'].astype(str)


def clean(s, v):
    return s.where(s.isin(v))


male = clean(kn['sex'], [1, 2]).map({1: 1.0, 2: 0.0})
age = kn['age'].astype(float)
bmi = kn['HE_BMI'].astype(float)
waist = kn['HE_wc'].astype(float)
srh = clean(kn['D_1_1'], [1, 2, 3, 4, 5]).astype(float)

ec = clean(kn['educ'], list(range(1, 9)))
edu = pd.Series(np.nan, index=kn.index)
edu[ec <= 4] = 0.0
edu[ec == 5] = 1.0
edu[ec >= 6] = 2.0


def yesno(s):
    return clean(s, [0, 1]).astype(float)


cancer_cols = ['DC1_dg', 'DC2_dg', 'DC3_dg', 'DC4_dg', 'DC5_dg', 'DC6_dg', 'DC7_dg', 'DC11_dg']
canc = pd.concat([yesno(kn[c]) for c in cancer_cols], axis=1)
any_cancer = canc.max(axis=1)
any_cancer[canc.isna().all(axis=1)] = np.nan
ncomorb = yesno(kn['DI3_dg']) + yesno(kn['DJ4_dg']) + any_cancer


def lt_min(yn, days, hh, mm):
    """Leisure-time minutes per week. BE3_* 여부: 1=yes, 2=no (8/9 = inapplicable/unknown)."""
    yn = yn.where(yn.isin([1, 2]))
    days = days.where(days.between(1, 7))
    hh = hh.where(hh.between(0, 23))
    mm = mm.where(mm.between(0, 59))
    dur = hh.fillna(0) * 60 + mm.fillna(0)
    dur = dur.where(~(hh.isna() & mm.isna()))
    out = pd.Series(np.nan, index=yn.index)
    out[yn == 2] = 0.0
    ok = (yn == 1) & days.notna() & dur.notna()
    out[ok] = days[ok] * dur[ok]
    return out


vig = lt_min(kn['BE3_75'], kn['BE3_76'], kn['BE3_77'], kn['BE3_78'])
mod = lt_min(kn['BE3_85'], kn['BE3_86'], kn['BE3_87'], kn['BE3_88'])
mvpa = mod + 2 * vig
active = (mvpa >= 150).astype(float)
active[mvpa.isna()] = np.nan

dm2 = clean(kn['DM2_dg'], [0, 1])
lq400 = clean(kn['LQ4_00'], [1, 2])
lq403 = clean(kn['LQ4_03'], [0, 1])
lq428 = clean(kn['LQ4_28'], [0, 1])

df = pd.DataFrame(dict(
    ID=kn['ID'], year=kn['_src'], wt=kn['wt'], stratum=kn['stratum'], cluster=kn['cluster'],
    age=age, male=male, bmi=bmi, waist=waist, srh=srh, edu=edu, ncomorb=ncomorb,
    active=active, mvpa=mvpa, dm2=dm2, lq400=lq400, lq403=lq403, lq428=lq428,
    dm1=clean(kn['DM1_dg'], [0, 1]), dm3=clean(kn['DM3_dg'], [0, 1]),
    lq1ht=clean(kn['LQ_1HT'], [1, 2, 3, 4]),
))

log = io.open(OUTDIR + '/kn_build_report.txt', 'w', encoding='utf-8')


def W(s=''):
    log.write(s + '\n'); print(s)


elig = (df.age >= 40) & (df.age <= 79)
reason_ok = df.lq403.notna() | df.lq428.notna()
tgt_ok = df.dm2.notna() & df.lq400.notna() & (reason_ok | (df.lq400 == 2))
coh = elig & tgt_ok
d = df[coh].copy().reset_index(drop=True)
d['y_dev'] = ((d.dm2 == 1) & (d.lq400 == 1) & ((d.lq403 == 1) | (d.lq428 == 1))).astype(int)

W('=== KNHANES DEVELOPMENT COHORT, REBUILT FROM RAW SPSS ===')
W('adults 40-79                       %6d   [published 12,720]' % int(elig.sum()))
W('target items observed              %6d   [published 11,459]' % len(d))
W('development events                 %6d   [published 184]' % int(d.y_dev.sum()))
W('weighted prevalence                %.4f%%  [published 1.09%%]'
  % (np.average(d.y_dev, weights=d.wt) * 100))
W('')
W('--- weighted case mix [published] ---')


def wm(col):
    m = d[col].notna()
    return np.average(d[col][m], weights=d.wt[m])


for c, pub in [('age', 56.33), ('bmi', 24.31), ('waist', 85.44), ('srh', 2.882),
               ('ncomorb', 0.113), ('male', 0.4893), ('active', 0.1623)]:
    W('  %-9s %8.4f   [%.4f]' % (c, wm(c), pub))
m = d.edu.notna()
for k, lab, pub in [(0, 'low', 0.2444), (1, 'middle', 0.3560), (2, 'high', 0.3995)]:
    W('  edu %-6s %8.4f   [%.4f]' % (lab, np.average((d.edu[m] == k), weights=d.wt[m]), pub))
W('')
W('--- predictor missingness %% [published] ---')
for c, pub in [('bmi', 0.846), ('waist', 0.471), ('active', 0.079), ('edu', 0.166),
               ('srh', 0.0), ('ncomorb', 0.0)]:
    W('  %-9s %7.3f%%   [%.3f%%]' % (c, d[c].isna().mean() * 100, pub))

# frozen score in-sample
MED = dict(age=59.0, bmi=24.004, waist=85.4, srh=3.0, ncomorb=0.0)
X = d.copy()
for k, v in MED.items():
    X[k] = X[k].fillna(v)
X['male'] = X['male'].fillna(0.0); X['active'] = X['active'].fillna(0.0); X['edu'] = X['edu'].fillna(2.0)
mid = (X.edu == 1).astype(float); hi = (X.edu == 2).astype(float)
eta = (-14.746608 + 0.066878 * X.age + 0.089731 * X.bmi + 0.011020 * X.waist
       + 1.078028 * X.srh + 0.051202 * X.ncomorb - 0.858485 * X.male
       - 0.820832 * X.active - 0.373752 * mid - 0.683683 * hi)
d['p_frozen'] = 1 / (1 + np.exp(-eta))
W('')
W('--- frozen equation applied in-sample (apparent) ---')
W('  weighted AUROC          %.4f   [published out-of-fold 0.906]'
  % wauc(d.y_dev.values, d.p_frozen.values, d.wt.values))
W('  weighted mean predicted %.5f   [published out-of-fold 0.01219]'
  % np.average(d.p_frozen, weights=d.wt))

# ---------------- Korean mobility target ----------------
W('')
W('=== KOREAN MOBILITY TARGET (HINT-8 stair-climbing item, LQ_1HT) ===')
W('LQ_1HT is a 4-level item; 1 = best, 4 = worst (HINT-8 convention).')
W('Available in 2019 and 2021; not fielded in 2020.')
has = d.lq1ht.notna()
W('')
W('  year |  cohort n | LQ_1HT observed | level 3 | level 4 | 3+4  | weighted prev')
for yr in ['19', '20', '21']:
    s = d[d.year == yr]
    o = s[s.lq1ht.notna()]
    if len(o) == 0:
        W('   %s  |   %5d   |        0        |    -    |    -    |   -  |      -' % (yr, len(s)))
        continue
    ev = o.lq1ht.isin([3, 4])
    W('   %s  |   %5d   |      %5d      |  %4d   |  %4d   | %4d | %.2f%%'
      % (yr, len(s), len(o), int((o.lq1ht == 3).sum()), int((o.lq1ht == 4).sum()),
         int(ev.sum()), np.average(ev, weights=o.wt) * 100))
sub = d[has].copy()
sub['y_mob'] = sub.lq1ht.isin([3, 4]).astype(int)
W('')
W('  pooled 2019+2021: n = %d, events = %d, weighted prevalence %.2f%%'
  % (len(sub), int(sub.y_mob.sum()), np.average(sub.y_mob, weights=sub.wt) * 100))
W('  [NHANES comparison: n = 3,819, events = 410, weighted prevalence 8.90%]')
W('')
W('--- monotonicity check across LQ_1HT levels (direction of the scale) ---')
W('  level |    n | mean age | mean SRH | %% OA dx | %% activity-limited | %% men')
for lv, g in sub.groupby('lq1ht'):
    W('    %d   | %4d |   %5.1f  |   %.2f   |  %5.1f%% |       %5.1f%%       | %5.1f%%'
      % (lv, len(g), g.age.mean(), g.srh.mean(), (g.dm2 == 1).mean() * 100,
         (g.lq400 == 1).mean() * 100, (g.male == 1).mean() * 100))

d.to_parquet(OUTDIR + '/kn_cohort.parquet')
W('')
W('saved -> kn_cohort.parquet (n=%d)' % len(d))
log.close()
