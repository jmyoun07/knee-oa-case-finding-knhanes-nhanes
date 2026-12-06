# -*- coding: utf-8 -*-
"""Load the needed KNHANES columns and probe candidate mobility items."""
import sys, os, io
import numpy as np, pandas as pd, pyreadstat

DD = sys.argv[1]
OUT = io.open(sys.argv[2], 'w', encoding='utf-8')
FILES = ['HN19_all.sav', 'HN20_all.sav', 'HN21_all.sav']

BASE = ['ID', 'year', 'wt_itvex', 'kstrata', 'psu', 'sex', 'age', 'HE_BMI', 'HE_wc',
        'edu', 'D_1_1', 'DM2_dg', 'DM1_dg', 'DM3_dg',
        'LQ4_00', 'LQ4_03', 'LQ4_28',
        'DI3_dg', 'DJ4_dg', 'DC1_dg', 'DC2_dg', 'DC3_dg', 'DC4_dg', 'DC5_dg', 'DC6_dg',
        'DC7_dg', 'DC11_dg', 'DC12_dg',
        'BE3_75', 'BE3_76', 'BE3_77', 'BE3_78', 'BE3_85', 'BE3_86', 'BE3_87', 'BE3_88',
        'LQ_1HT', 'LQ_2HT', 'LQ_3HT', 'LQ_4HT', 'LQ_5HT', 'LQ_6HT', 'LQ_7HT', 'LQ_8HT',
        'LQ_1EQL', 'LQ_2EQL', 'LQ_3EQL', 'LQ_4EQL', 'LQ_5EQL', 'EQ5D',
        'LQ1_sb', 'LQ2_ab']


def fix(s):
    try:
        return s.encode('latin-1').decode('cp949')
    except Exception:
        return s


frames = []
vallabs = {}
for f in FILES:
    _, m = pyreadstat.read_sav(os.path.join(DD, f), metadataonly=True)
    have = [c for c in BASE if c in m.column_names]
    df, m2 = pyreadstat.read_sav(os.path.join(DD, f), usecols=have)
    for c in BASE:
        if c not in df.columns:
            df[c] = np.nan
    df['_src'] = f[2:4]
    frames.append(df[BASE + ['_src']])
    # value labels
    for c, lname in m2.variable_to_label.items():
        d = m2.value_labels.get(lname, {})
        if c in ('LQ_1HT', 'LQ_1EQL', 'LQ4_00', 'DM2_dg', 'BE3_75', 'BE3_85', 'edu', 'D_1_1'):
            vallabs.setdefault(c, {}).update({k: fix(v) for k, v in d.items()})
    OUT.write('loaded %s: %d rows, %d of %d requested cols present\n' % (f, len(df), len(have), len(BASE)))

kn = pd.concat(frames, ignore_index=True)
OUT.write('\nTOTAL rows: %d\n' % len(kn))
OUT.write('by year: %s\n' % kn.groupby('_src').size().to_dict())

OUT.write('\n--- VALUE LABELS ---\n')
for c, d in vallabs.items():
    OUT.write('  %s: %s\n' % (c, {k: v for k, v in sorted(d.items())}))

ad = kn[(kn.age >= 40) & (kn.age <= 79)]
OUT.write('\nadults 40-79: %d  (by year %s)\n' % (len(ad), ad.groupby('_src').size().to_dict()))

OUT.write('\n--- CANDIDATE MOBILITY ITEMS, distribution among adults 40-79 ---\n')
for v in ['LQ_1HT', 'LQ_1EQL', 'LQ_3EQL', 'LQ4_00']:
    OUT.write('\n  %s  (%s)\n' % (v, vallabs.get(v, {})))
    for yr in ['19', '20', '21']:
        sub = ad[ad._src == yr][v]
        OUT.write('    %s: n_obs=%5d  missing=%5d  dist=%s\n' %
                  (yr, int(sub.notna().sum()), int(sub.isna().sum()),
                   sub.value_counts(dropna=False).sort_index().to_dict()))

OUT.write('\n--- LQ_1HT x LQ4_00 cross-tab (40-79, years with LQ_1HT) ---\n')
s = ad[ad.LQ_1HT.notna()]
OUT.write(str(pd.crosstab(s.LQ_1HT, s.LQ4_00, dropna=False)) + '\n')
OUT.write('\n--- LQ_1HT x DM2_dg ---\n')
OUT.write(str(pd.crosstab(s.LQ_1HT, s.DM2_dg, dropna=False)) + '\n')
kn.to_parquet(sys.argv[3])
OUT.write('\nsaved pooled frame -> %s\n' % sys.argv[3])
OUT.close()
print('done')
