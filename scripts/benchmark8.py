# -*- coding: utf-8 -*-
"""Eight-algorithm benchmark under one nested cross-validation pipeline.

Internal: 10 repetitions of nested 5-fold StratifiedGroupKFold grouped by PSU,
inner 5-fold hyperparameter selection by log loss, all preprocessing fitted inside
the training fold. External: hyperparameter re-selected on the full development set
by the same inner procedure, model fitted on the full development set, applied to
NHANES without refitting.
"""
import sys, os, time, json, warnings
import numpy as np, pandas as pd
warnings.filterwarnings('ignore')
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from metrics import wauc, wauprc, wbrier, oe, cal_slope

from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import log_loss
import lightgbm as lgb

A = sys.argv[1]
NREP = int(sys.argv[2]) if len(sys.argv) > 2 else 10
LOG = open(A + '/benchmark8_progress.txt', 'w', buffering=1)


def W(s):
    LOG.write(s + '\n'); print(s, flush=True)


kn = pd.read_parquet(A + '/kn_cohort_oof.parquet')
nh = pd.read_parquet(A + '/nh_cohort.parquet')
nh['y'] = ((nh.mcq160a == 1) & (nh.mcq195 == 1) & nh.fnq440.isin([3, 4])).astype(int)
CONT = ['age', 'bmi', 'waist', 'srh', 'ncomorb']
BIN = ['male', 'active']


def design(tr, te):
    """Fit preprocessing on tr, apply to tr and te."""
    med = {c: tr[c].median() for c in CONT}
    out = []
    for frame in (tr, te):
        cols = pd.DataFrame({c: frame[c].fillna(med[c]).astype(float).values for c in CONT})
        out.append(cols)
    for c in CONT:
        mu = out[0][c].mean(); sd = out[0][c].std(ddof=0) or 1.0
        for o in out:
            o[c] = (o[c] - mu) / sd
    for i, frame in enumerate((tr, te)):
        for c in BIN:
            m = tr[c].mode()
            out[i][c] = frame[c].fillna(m.iloc[0] if len(m) else 0.0).astype(float).values
        em = tr['edu'].mode()
        e = frame['edu'].fillna(em.iloc[0] if len(em) else 2.0)
        out[i]['edu_mid'] = (e.values == 1).astype(float)
        out[i]['edu_high'] = (e.values == 2).astype(float)
    return out[0].values, out[1].values


def mk(name, hp):
    if name == 'Logistic regression':
        return LogisticRegression(C=1e6, solver='lbfgs', max_iter=5000)
    if name == 'Ridge logistic regression':
        return LogisticRegression(C=hp, solver='lbfgs', max_iter=5000)
    if name == 'Elastic net logistic regression':
        return LogisticRegression(penalty='elasticnet', l1_ratio=0.5, C=hp, solver='saga',
                                  max_iter=5000)
    if name == 'k-nearest neighbours':
        return KNeighborsClassifier(n_neighbors=hp, n_jobs=-1)
    if name == 'Support vector machine':
        return SVC(C=hp, kernel='rbf', gamma='scale', probability=True, random_state=0)
    if name == 'Random forest':
        return RandomForestClassifier(n_estimators=300, min_samples_leaf=hp, n_jobs=-1,
                                      random_state=0)
    if name == 'Gradient boosting':
        return lgb.LGBMClassifier(n_estimators=200, learning_rate=0.05, num_leaves=hp,
                                  verbose=-1, n_jobs=-1, random_state=0)
    if name == 'Multilayer perceptron':
        return MLPClassifier(hidden_layer_sizes=(hp,), alpha=1e-3, max_iter=800, random_state=0)
    raise ValueError(name)


GRID = {
    'Logistic regression': [None],
    'Ridge logistic regression': [0.1, 1.0, 10.0],
    'Elastic net logistic regression': [0.1, 1.0, 10.0],
    'k-nearest neighbours': [25, 50, 100],
    'Support vector machine': [0.5, 1.0, 4.0],
    'Random forest': [10, 20, 50],
    'Gradient boosting': [7, 15, 31],
    'Multilayer perceptron': [8, 16, 32],
}
ORDER = ['Logistic regression', 'Ridge logistic regression', 'Elastic net logistic regression',
         'k-nearest neighbours', 'Support vector machine', 'Random forest',
         'Gradient boosting', 'Multilayer perceptron']

y = kn.y_dev.values
g = kn.cluster.values
w = kn.wt.values
RES = {}
W('rows %d, cases %d, repetitions %d' % (len(kn), y.sum(), NREP))

for name in ORDER:
    t0 = time.time()
    grid = GRID[name]
    oof_all = np.zeros((NREP, len(kn)))
    chosen = []
    for rep, seed in enumerate(range(20260720, 20260720 + NREP)):
        outer = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
        oof = np.zeros(len(kn))
        for tri, tei in outer.split(kn, y, groups=g):
            tr, te = kn.iloc[tri], kn.iloc[tei]
            best, bll = grid[0], np.inf
            if len(grid) > 1:
                inner = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
                for hp in grid:
                    lls = []
                    for itr, ite in inner.split(tr, y[tri], groups=g[tri]):
                        Xa, Xb = design(tr.iloc[itr], tr.iloc[ite])
                        try:
                            m = mk(name, hp).fit(Xa, y[tri][itr])
                            lls.append(log_loss(y[tri][ite], m.predict_proba(Xb)[:, 1],
                                                labels=[0, 1]))
                        except Exception:
                            lls.append(np.inf)
                    ll = float(np.mean(lls))
                    if ll < bll:
                        bll, best = ll, hp
            Xa, Xb = design(tr, te)
            try:
                m = mk(name, best).fit(Xa, y[tri])
                oof[tei] = m.predict_proba(Xb)[:, 1]
            except Exception:
                oof[tei] = y[tri].mean()
            chosen.append(best)
        oof_all[rep] = oof
        W('  %-32s rep %2d done (%.0f s elapsed)' % (name, rep, time.time() - t0))
    p_oof = oof_all.mean(axis=0)
    kn['bm_' + name] = p_oof

    # final model: re-select on the full development set, fit, apply to NHANES
    best, bll = grid[0], np.inf
    if len(grid) > 1:
        inner = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=20260720)
        for hp in grid:
            lls = []
            for itr, ite in inner.split(kn, y, groups=g):
                Xa, Xb = design(kn.iloc[itr], kn.iloc[ite])
                try:
                    m = mk(name, hp).fit(Xa, y[itr])
                    lls.append(log_loss(y[ite], m.predict_proba(Xb)[:, 1], labels=[0, 1]))
                except Exception:
                    lls.append(np.inf)
            ll = float(np.mean(lls))
            if ll < bll:
                bll, best = ll, hp
    Xa, Xb = design(kn, nh)
    m = mk(name, best).fit(Xa, y)
    p_ext = m.predict_proba(Xb)[:, 1]
    nh['bm_' + name] = p_ext

    RES[name] = dict(
        final_hp=(None if best is None else float(best)),
        internal_auroc=wauc(y, p_oof, w),
        internal_auprc=wauprc(y, p_oof, w),
        external_auroc=wauc(nh.y.values, p_ext, nh.wt.values),
        external_auprc=wauprc(nh.y.values, p_ext, nh.wt.values),
        external_brier=wbrier(nh.y.values, p_ext, nh.wt.values),
        external_oe=oe(nh.y.values, p_ext, nh.wt.values),
        external_slope=cal_slope(nh.y.values, p_ext, nh.wt.values)[0],
        seconds=time.time() - t0)
    W('  >> %-32s internal %.4f  external %.4f  hp %s  (%.0f s)'
      % (name, RES[name]['internal_auroc'], RES[name]['external_auroc'],
         best, RES[name]['seconds']))
    json.dump(RES, open(A + '/res_benchmark8.json', 'w'), indent=1, default=float)

kn.to_parquet(A + '/kn_benchmark8.parquet')
nh.to_parquet(A + '/nh_benchmark8.parquet')
W('DONE')
LOG.close()
