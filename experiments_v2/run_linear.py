"""Linear text models on the 25 shared folds.

sbert_lr            SBERT (all-MiniLM-L6-v2) + logistic regression, no class weights   [main]
sbert_lr_weighted   same with balanced class weights (first-revision setting)          [supplement]
tfidf_lr            TF-IDF + logistic regression, no class weights
tfidf_svm           TF-IDF + linear SVM, no class weights; score-based output
specter2_lr         SPECTER2 (proximity adapter, CLS, 768-d; see embed_specter2.py) + LR, no class weights

LR: C chosen from 11 log-spaced values (1e-3..1e2) by validation log loss; then Platt scaling
fitted on the validation fold. SVM: C chosen by validation average precision; its output
(logistic transform of the margin) is treated as a score, so no calibration is applied.
TF-IDF: unigrams+bigrams, min_df 2, max 30,000 features, sublinear tf, fitted on training texts.
Usage: python run_linear.py case1|case2 [model ...]
"""
import sys, warnings
from pathlib import Path
import numpy as np
from scipy.special import expit
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, log_loss
from sklearn.svm import LinearSVC
from common import C_GRID, load_case, evaluate, platt_fit, platt_apply, save_fold, fold_done, summarise

warnings.filterwarnings('ignore')
MODELS = ['sbert_lr', 'sbert_lr_weighted', 'tfidf_lr', 'tfidf_svm']


def fit_fold(case, D, model, tr, va, te):
    """Fit one model on the training indices tr (C chosen on va); return the fold payload without fold/model keys.
    Also used by run_learning_curve.py with a subsampled tr."""
    y = D['y']
    if model.startswith('sbert'):
        X = D['E']; Xtr, Xva, Xte = X[tr], X[va], X[te]
    elif model == 'specter2_lr':
        X = np.load(Path(__file__).parent / 'features' / f'{case}_specter2.npy'); assert len(X) == len(y)
        Xtr, Xva, Xte = X[tr], X[va], X[te]
    else:
        vec = TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=30000, sublinear_tf=True)
        Xtr = vec.fit_transform([D['texts'][i] for i in tr])
        Xva = vec.transform([D['texts'][i] for i in va]); Xte = vec.transform([D['texts'][i] for i in te])
    cw = 'balanced' if model == 'sbert_lr_weighted' else None
    best, crit = None, None
    for C in C_GRID:
        if model == 'tfidf_svm':
            m = LinearSVC(C=C, class_weight=cw, max_iter=20000).fit(Xtr, y[tr])
            v = -average_precision_score(y[va], m.decision_function(Xva))
        else:
            m = LogisticRegression(C=C, class_weight=cw, max_iter=5000).fit(Xtr, y[tr])
            v = log_loss(y[va], m.predict_proba(Xva)[:, 1], labels=[0, 1])
        if crit is None or v < crit - 1e-12:
            best, crit, bm = C, v, m
    if model == 'tfidf_svm':
        p_te = expit(bm.decision_function(Xte)); p_va = expit(bm.decision_function(Xva))
        return {'C': float(best), 'probabilistic': False,
                'val_index': va.tolist(), 'y_val': y[va].tolist(), 'score_val': p_va.tolist(),
                'test_index': te.tolist(), 'y': y[te].tolist(), 'score': p_te.tolist(),
                'metrics': evaluate(y[te], p_te, probabilistic=False)}
    else:
        p_va = bm.predict_proba(Xva)[:, 1]; p_te = bm.predict_proba(Xte)[:, 1]
        ab = platt_fit(p_va, y[va]); p_cal = platt_apply(p_te, ab)
        return {'C': float(best), 'probabilistic': True, 'platt': ab,
                'val_index': va.tolist(), 'y_val': y[va].tolist(), 'p_val_raw': p_va.tolist(),
                'test_index': te.tolist(), 'y': y[te].tolist(), 'p_raw': p_te.tolist(), 'p_cal': p_cal.tolist(),
                'metrics_raw': evaluate(y[te], p_te), 'metrics_calibrated': evaluate(y[te], p_cal)}


def run(case, models):
    D = load_case(case); y = D['y']
    for model in models:
        for s in D['splits']:
            f = s['fold']
            if fold_done(case, model, f):
                continue
            tr, va, te = map(np.array, (s['train'], s['val'], s['test']))
            payload = {'fold': f, 'model': model, **fit_fold(case, D, model, tr, va, te)}
            save_fold(case, model, f, payload)
        out = summarise(case, model)
        print(f'== {case} {model}')
        for variant, vals in out.items():
            keys = ['roc_auc', 'average_precision', 'wss_at_0.95', 'tnr_at_recall_0.95', 'brier', 'log_loss',
                    'calibration_intercept', 'calibration_slope', 'recall_at_0.5', 'f1_at_0.5', 'mean_predicted']
            print('  ' + variant + ': ' + '  '.join(f'{k}={vals[k][0]:.3f}±{vals[k][1]:.3f}' for k in keys if k in vals))


if __name__ == '__main__':
    run(sys.argv[1], sys.argv[2:] or MODELS)
