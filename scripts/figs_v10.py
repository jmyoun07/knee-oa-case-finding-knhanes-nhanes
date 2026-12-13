# -*- coding: utf-8 -*-
"""Figures for v10.

Figure 2 of v9 carried seven panels. The Maturitas guide sets no limit on the
number of figures for an original article, so it is split here into three:
clinical utility (Fig. 2), discrimination and calibration (Fig. 3) and the
algorithm benchmark (Fig. 4). The old Figure 3 becomes Figure 5, with its two
panels given an identical frame and an identical row pitch.
"""
import sys, os, json
import numpy as np, pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

A, OUT = sys.argv[1], sys.argv[2]
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 8, 'axes.linewidth': 0.8,
                     'axes.spines.top': False, 'axes.spines.right': False,
                     'xtick.major.width': 0.8, 'ytick.major.width': 0.8})
KR, US, GREY, GOLD, GREEN = '#1b5e8c', '#c0392b', '#7f8c8d', '#b7860b', '#148f77'

kn = pd.read_parquet(A + '/kn_cohort_oof.parquet')
nh = pd.read_parquet(A + '/nh_cohort.parquet')
nh['y'] = ((nh.mcq160a == 1) & (nh.mcq195 == 1) & nh.fnq440.isin([3, 4])).astype(int)
CMP = json.load(open(A + '/res_compare.json'))
OU = json.load(open(A + '/res_oa_utility.json'))
KD = json.load(open(A + '/res_kn_dev.json'))
BM = json.load(open(A + '/res_bench_stats.json'))
ST = json.load(open(A + '/res_strategies.json'))
pcv_us = np.load(A + '/oa_pcv_us.npy')
SELECTED = 'Ridge logistic regression'

# One geometry reused by every multi-panel figure, so each panel frame is
# identical in width and height across Figures 2, 3 and 5.
PW, PH, PB = 0.235, 0.620, 0.255
COL3 = (0.070, 0.435, 0.755)


def wroc(y, p, w):
    o = np.argsort(-np.asarray(p)); y = np.asarray(y)[o]; w = np.asarray(w)[o]
    tp = np.cumsum(y * w); fp = np.cumsum((1 - y) * w)
    return np.concatenate([[0], fp / fp[-1]]), np.concatenate([[0], tp / tp[-1]])


def title(ax, t):
    ax.set_title(t, loc='left', fontsize=8.3, fontweight='bold')


# ===================== FIGURE 1: design and flow =====================
fig = plt.figure(figsize=(7.2, 4.6))
ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, 100); ax.set_ylim(0, 100); ax.axis('off')


def box(x, y, w, h, text, fc='#ffffff', ec=GREY, fs=6.4, bold=False):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0.5,rounding_size=1.2',
                                linewidth=0.9, edgecolor=ec, facecolor=fc))
    ax.text(x + w / 2, y + h / 2, text, ha='center', va='center', fontsize=fs,
            fontweight='bold' if bold else 'normal', linespacing=1.45)


def arrow(x1, y1, x2, y2, color=GREY, lw=1.1):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle='-|>', mutation_scale=8,
                                 linewidth=lw, color=color, shrinkA=0, shrinkB=0))


ax.text(2, 95.5, 'Development  |  Korea (KNHANES 2019-2021)', fontsize=8, fontweight='bold', color=KR)
ax.text(53, 95.5, 'External validation  |  United States (NHANES 2021-23)', fontsize=7.3,
        fontweight='bold', color=US)
ax.plot([51.5, 51.5], [4, 93], color='#cccccc', lw=0.8, ls='--')

box(3, 83, 45, 7.5, 'Adults aged 40-79 years\nn = 12,720', fc='#eef4f9', ec=KR)
arrow(25.5, 83, 25.5, 80, KR)
box(3, 71.5, 45, 8, 'Outcome items recorded\nn = 11,459   (184 events, 1.1% weighted)',
    fc='#eef4f9', ec=KR)
arrow(25.5, 71.5, 25.5, 68.5, KR)
box(3, 58, 45, 10.5,
    'Outcome: activity-limiting knee osteoarthritis\nphysician-diagnosed osteoarthritis + activity limitation\n'
    'attributed to knee or leg problems',
    fc='#ffffff', ec=KR)
arrow(25.5, 58, 25.5, 55, KR)
box(3, 44, 45, 11,
    '8 algorithms compared, 8 non-imaging items\n10 x nested 5-fold cross-validation by PSU\n'
    'ridge logistic regression selected, internal AUROC 0.906',
    fc='#ffffff', ec=KR)
arrow(25.5, 44, 25.5, 41, KR)
ax.add_patch(FancyBboxPatch((4, 32), 43, 8.5, boxstyle='round,pad=0.5,rounding_size=1.2',
                            linewidth=1.2, edgecolor=GREEN, facecolor='#e8f6f2'))
ax.text(25.5, 36.2, 'MODEL LOCKED\ncoefficients, imputation values and threshold fixed',
        ha='center', va='center', fontsize=6.2, color='#0e6b59', fontweight='bold', linespacing=1.5)

box(56, 83, 42, 7.5, 'MEC-examined adults aged 40-79 years\nn = 4,163', fc='#fdeeec', ec=US)
arrow(77, 83, 77, 80, US)
box(56, 71.5, 42, 8, 'Outcome items recorded\nn = 3,819   (186 events, 4.0% weighted)',
    fc='#fdeeec', ec=US)
arrow(77, 71.5, 77, 68.5, US)
box(56, 58, 42, 10.5,
    'Outcome: activity-limiting knee osteoarthritis\nphysician-diagnosed osteoarthritis type + severe\n'
    'difficulty walking or climbing steps',
    fc='#ffffff', ec=US)
ax.add_patch(FancyArrowPatch((47.5, 36.2), (77, 36.2), arrowstyle='-|>', mutation_scale=11,
                             linewidth=1.8, color=GREEN, shrinkA=0, shrinkB=0))
ax.plot([77, 77], [36.2, 58], color=GREEN, lw=1.4, zorder=0)
ax.text(62, 37.8, 'applied without refitting', ha='center', fontsize=6, color='#0e6b59',
        style='italic')

# Main results strip. Clinical utility leads; the 0.47 contrast is not a
# headline number and is reported with its interval in Fig. 5 instead.
ax.add_patch(FancyBboxPatch((3, 5), 95, 22, boxstyle='round,pad=0.6,rounding_size=1.5',
                            linewidth=1.0, edgecolor='#999999', facecolor='#fafafa'))
ax.text(50.5, 24.2, 'Main results', ha='center', fontsize=7.6, fontweight='bold')
res = [(18, '19.4 vs 15.8', 'cases found per 1,000 at a 10% screening\nbudget, model vs age and body mass index', GREEN),
       (50.5, 'AUROC  0.906', 'internal, Korea', KR),
       (83, 'AUROC  0.848', 'external, United States', US)]
for x, a, b, c in res:
    ax.text(x, 18.5, a, ha='center', fontsize=9.6, fontweight='bold', color=c)
    ax.text(x, 13.0, b, ha='center', fontsize=6.3, color='#333333', linespacing=1.4)
ax.text(50.5, 7.6, 'The model finds the adults whose walking is limited; it does not establish that '
                   'osteoarthritis is the cause.',
        ha='center', fontsize=6.6, color='#333333', style='italic')
fig.savefig(OUT + '/figure_1_design.png', dpi=600)
plt.close(fig)

# ===================== FIGURE 2: clinical utility =====================
fig = plt.figure(figsize=(7.2, 2.9))

ax = fig.add_axes([COL3[0], PB, PW, PH])
st = OU['United States']['strata']
labs = ['<1%', '1-2.5%', '2.5-5%', '5-10%', '10-20%', '20%+']
xb = np.arange(len(st))
ax.bar(xb, [s['obs'] * 100 for s in st], 0.62, color=US)
for i, s in enumerate(st):
    ax.text(i, s['obs'] * 100 + 0.6, '%.0f%%' % (s['pop'] * 100), ha='center', fontsize=5.4,
            color='#555555')
ax.set_xticks(xb); ax.set_xticklabels(labs[:len(st)], fontsize=5.8, rotation=30, ha='right')
ax.set_ylim(0, 29)
ax.set_ylabel('Observed prevalence (%)')
ax.set_xlabel('Recalibrated risk stratum', labelpad=1)
title(ax, 'A  Risk strata')

ax = fig.add_axes([COL3[1], PB, PW, PH])
b10 = ST['budget_10']
names = ['Full 8-item model', 'Self-rated health and physical activity',
         'Age and body mass index', 'Age alone']
short = ['Full model', 'Health + activity', 'Age + BMI', 'Age alone']
yy = np.arange(len(names))[::-1].astype(float)
for n, s, yi in zip(names, short, yy):
    v = b10[n]['cases_found_per_1000']
    ax.barh(yi, v, 0.6, color=US if n == 'Full 8-item model' else '#aac8dd')
    ax.text(v + 0.4, yi, '%.1f' % v, va='center', fontsize=6.4)
ax.set_yticks(yy); ax.set_yticklabels(short, fontsize=6.4)
ax.set_xlim(0, 24)
ax.set_xlabel('Cases found per 1,000 adults')
title(ax, 'B  Screening the top 10%')

ax = fig.add_axes([COL3[2], PB, PW, PH])
ts = np.array(ST['dca']['thresholds'])
ax.plot(ts * 100, np.array(ST['dca']['Full 8-item model']) * 1000, color=US, lw=1.7,
        label='Full model')
ax.plot(ts * 100, np.array(ST['dca']['Age and body mass index']) * 1000, color='#6f9fc0',
        lw=1.4, label='Age + BMI')
ax.plot(ts * 100, np.array(ST['dca']['Assess all']) * 1000, color=GREY, lw=1.0, ls='--',
        label='Assess all')
ax.axhline(0, color='#999999', lw=1.0, ls=':')
ax.set_ylim(-25, 25)
ax.set_xlabel('Threshold probability (%)'); ax.set_ylabel('Net cases found per 1,000')
ax.legend(fontsize=5.8, frameon=False)
title(ax, 'C  Net benefit')

fig.savefig(OUT + '/figure_2_utility.png', dpi=600)
plt.close(fig)

# ===================== FIGURE 3: discrimination and calibration =====================
fig = plt.figure(figsize=(7.2, 2.9))

ax = fig.add_axes([COL3[0], PB, PW, PH])
x, y = wroc(kn.y_dev.values, kn.p_oof.values, kn.wt.values)
ax.plot(x, y, color=KR, lw=1.7, label='Internal, Korea (0.906)')
x, y = wroc(nh.y.values, nh.p.values, nh.wt.values)
ax.plot(x, y, color=US, lw=1.7, label='External, US (0.848)')
ax.plot([0, 1], [0, 1], color='#bbbbbb', lw=0.8, ls=':')
ax.set_xlim(0, 1); ax.set_ylim(0, 1)
ax.set_xlabel('1 - specificity'); ax.set_ylabel('Sensitivity')
ax.legend(fontsize=6.0, loc='lower right', frameon=False, handlelength=1.4)
title(ax, 'A  Discrimination')

ax = fig.add_axes([COL3[1], PB, PW, PH])
yv = nh.y.values; w = nh.wt.values
for pp, c, ls, mk, lab in [(nh.p.values, GOLD, ':', 'x', 'Before update'),
                           (pcv_us, GREEN, '-', 'o', 'After update')]:
    q = np.quantile(pp, np.linspace(0, 1, 11)); q[0] = -1; q[-1] = 2
    dd = np.digitize(pp, q[1:-1])
    xs = [np.average(pp[dd == i], weights=w[dd == i]) for i in range(10)]
    ys = [np.average(yv[dd == i], weights=w[dd == i]) for i in range(10)]
    ax.plot(xs, ys, marker=mk, ls=ls, color=c, lw=1.3, ms=3.2, label=lab)
ax.plot([0, 0.3], [0, 0.3], color='#bbbbbb', lw=0.8, ls=':')
ax.set_xlim(0, 0.3); ax.set_ylim(0, 0.3)
ax.set_xlabel('Predicted probability'); ax.set_ylabel('Observed proportion')
ax.legend(fontsize=6.0, frameon=False, loc='upper left')
title(ax, 'B  Calibration, external')

ax = fig.add_axes([COL3[2], PB, PW, PH])
ks = {s['sub']: s for s in KD['subgroups']}
us = {s['sub']: s for s in OU['United States']['subgroups']}
pairs = ['Men', 'Women', 'Age 40-59', 'Age 60-79']
yy = np.arange(len(pairs))[::-1].astype(float)
for nm, yi in zip(pairs, yy):
    k, u = ks.get(nm), us.get(nm)
    if k:
        ax.plot([k['lo'], k['hi']], [yi + 0.15, yi + 0.15], color=KR, lw=1.5)
        ax.plot(k['auroc'], yi + 0.15, 'o', color=KR, ms=3.8)
    if u:
        ax.plot([u['lo'], u['hi']], [yi - 0.15, yi - 0.15], color=US, lw=1.5)
        ax.plot(u['auroc'], yi - 0.15, 's', color=US, ms=3.6)
ax.set_yticks(yy); ax.set_yticklabels(pairs, fontsize=6.2)
ax.set_ylim(-0.6, len(pairs) - 0.4)
ax.set_xlim(0.74, 0.96); ax.set_xlabel('AUROC (95% CI)')
ax.plot([], [], 'o', color=KR, ms=3.8, label='Korea')
ax.plot([], [], 's', color=US, ms=3.6, label='United States')
ax.legend(fontsize=5.4, frameon=False, loc='lower right', handlelength=1.0,
          labelspacing=0.3, borderpad=0.1, handletextpad=0.4)
title(ax, 'C  Subgroups')

fig.savefig(OUT + '/figure_3_performance.png', dpi=600)
plt.close(fig)

# ===================== FIGURE 4: algorithm benchmark =====================
fig = plt.figure(figsize=(6.6, 3.0))
ax = fig.add_axes([0.345, 0.155, 0.625, 0.795])
order = sorted(BM.keys(), key=lambda n: BM[n]['external'])
yy = np.arange(len(order)).astype(float)
for n, yi in zip(order, yy):
    if n == SELECTED:
        ax.axhspan(yi - 0.45, yi + 0.45, color='#fdf6e3', zorder=0)
    ax.plot([BM[n]['lo'], BM[n]['hi']], [yi - 0.17, yi - 0.17], color=US, lw=1.4)
    ax.plot(BM[n]['internal'], yi + 0.17, 'o', color=KR, ms=4.0)
    ax.plot(BM[n]['external'], yi - 0.17, 's', color=US, ms=3.8)
ax.set_yticks(yy); ax.set_yticklabels([BM[n]['label'] for n in order], fontsize=6.6)
ax.set_ylim(-0.6, len(order) - 0.4)
ax.set_xlim(0.60, 0.95); ax.set_xlabel('Survey-weighted AUROC')
ax.plot([], [], 'o', color=KR, ms=4.0, label='Internal, Korea')
ax.plot([], [], 's', color=US, ms=3.8, label='External, United States')
ax.legend(fontsize=6.2, frameon=False, loc='lower right')
fig.savefig(OUT + '/figure_4_benchmark.png', dpi=600)
plt.close(fig)

# ===================== FIGURE 5: what the model detects =====================
# Both panels get the same frame (width PW5, height PH5) and the same row
# pitch of 1.0 on a shared y range, so the two read as an even pair.
fig = plt.figure(figsize=(7.2, 3.0))
PW5, PH5, PB5 = 0.270, 0.640, 0.250
YLIM = (-0.6, 2.4)

ax = fig.add_axes([0.235, PB5, PW5, PH5])
rows = [('Activity-limiting knee\nosteoarthritis (primary)', 0.898, 0.875, 0.918,
         0.848, 0.827, 0.868),
        ('Activity-limiting mobility\ndisability, any cause', 0.835, 0.816, 0.853,
         0.852, 0.830, 0.874),
        ('Any walking or stair\ndifficulty', 0.764, 0.752, 0.776, 0.821, 0.807, 0.832)]
yy = np.array([2.0, 1.0, 0.0])
for (lab, ke, kl, kh, ue, ul, uh), yi in zip(rows, yy):
    ax.plot([kl, kh], [yi + 0.15, yi + 0.15], color=KR, lw=1.7)
    ax.plot(ke, yi + 0.15, 'o', color=KR, ms=4.4)
    ax.plot([ul, uh], [yi - 0.15, yi - 0.15], color=US, lw=1.7)
    ax.plot(ue, yi - 0.15, 's', color=US, ms=4.2)
ax.axvline(0.8, color='#999999', lw=0.7, ls='--')
ax.set_yticks(yy); ax.set_yticklabels([r[0] for r in rows], fontsize=6.3)
ax.set_ylim(*YLIM)
ax.set_xlim(0.72, 0.95); ax.set_xlabel('Survey-weighted AUROC (95% CI)', fontsize=7)
ax.plot([], [], 'o-', color=KR, ms=4.4, lw=1.7, label='Korea')
ax.plot([], [], 's-', color=US, ms=4.2, lw=1.7, label='United States')
ax.legend(fontsize=6, frameon=False, loc='upper left')
title(ax, 'A  Performance by outcome')

ax = fig.add_axes([0.650, PB5, PW5, PH5])
contrasts = [('vs another\narthritis type', 'comparators with another arthritis type'),
             ('vs no arthritis\nat all', 'comparators with no arthritis at all')]
# Evenly placed at one third and two thirds of the same y range, one unit
# apart, so the row pitch and the margins match panel A.
yy = np.array([1.4, 0.4])
for (lab, key), yi in zip(contrasts, yy):
    k = CMP['Korea'][key]; u = CMP['US'][key]
    ax.plot([k['lo'], k['hi']], [yi + 0.15, yi + 0.15], color=KR, lw=1.7)
    ax.plot(k['est'], yi + 0.15, 'o', color=KR, ms=4.4)
    ax.plot([u['lo'], u['hi']], [yi - 0.15, yi - 0.15], color=US, lw=1.7)
    ax.plot(u['est'], yi - 0.15, 's', color=US, ms=4.2)
ax.axvline(0.5, color='#999999', lw=0.9, ls=':')
ax.text(0.5, YLIM[1] - 0.12, 'chance', ha='center', va='top', fontsize=5.8, color='#777777')
ax.set_yticks(yy); ax.set_yticklabels([c[0] for c in contrasts], fontsize=6.3)
ax.set_ylim(*YLIM)
ax.set_xlim(0.38, 0.80)
ax.set_xlabel('AUROC (95% CI) for identifying\nosteoarthritis', fontsize=7)
title(ax, 'B  Within severe limitation')

fig.savefig(OUT + '/figure_5_what_it_detects.png', dpi=600)
plt.close(fig)
print('figures 1-5 written to', OUT)
