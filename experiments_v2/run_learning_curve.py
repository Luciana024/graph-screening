"""Learning curves (Review comment 6): performance with fewer labelled articles.

Within each of the 25 folds, the training set is subsampled (stratified, seed 20261112 + 100*fold
+ round(100*fraction)) to 5, 10, 20 or 40% of the candidate pool; validation and test sets are
unchanged. The full training set (64%) is the main experiment. Models and tuning are as in the
main experiment:
  sbert_lr        logistic regression, no class weights, C by validation log loss, Platt scaling
  gnn_sage_none   GraphSAGE without edges (MLP), grid by validation log loss, Platt scaling
  gnn_sage_combined_k10   GraphSAGE on citation + semantic (k = 10) edges, same grid
  label_propagation_combined_k10   label spreading from the subsampled training labels only
  tfidf_lr, tfidf_svm, specter2_lr   as run_linear.fit_fold (TF-IDF vocabulary fitted on the subsampled training texts)
  finetuned_sbert   as run_finetune_sbert.fit_predict (early stopping on the unchanged validation fold)
The semantic rankings and the zero-shot language model use no training labels, so they are constant in the training share.
In the transductive graph models, articles removed from the training set stay in the graph as
unlabelled nodes. Results: results/<case>/lc_<model>_p<percent>/fold_XX.json
Usage: python run_learning_curve.py case model fraction [first last]
       python run_learning_curve.py case summary
"""
import json, sys, time, warnings
import numpy as np
import torch
from scipy import stats
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, log_loss
from sklearn.model_selection import train_test_split
from common import C_GRID, RESULTS, load_case, evaluate, platt_fit, platt_apply, save_fold, fold_done, summarise

warnings.filterwarnings('ignore')
FRACTIONS = [0.05, 0.10, 0.20, 0.40]
MODELS = ['sbert_lr', 'gnn_sage_none', 'gnn_sage_combined_k10', 'label_propagation_combined_k10',
          'tfidf_lr', 'tfidf_svm', 'specter2_lr', 'finetuned_sbert']


def subsample(train, y, frac, n_total, seed):
    n = int(round(frac * n_total))
    sub, _ = train_test_split(train, train_size=n, stratify=y[train], random_state=seed)
    return np.sort(sub)


def fit_lr(X, y, tr, va):
    best = None
    for C in C_GRID:
        m = LogisticRegression(C=C, max_iter=5000).fit(X[tr], y[tr])
        v = log_loss(y[va], m.predict_proba(X[va])[:, 1], labels=[0, 1])
        if best is None or v < best[0] - 1e-12:
            best = (v, C, m)
    return best[1], best[2].predict_proba(X)[:, 1]


def run(case, model, frac, first=0, last=24):
    D = load_case(case); y = D['y']; n = len(y)
    name = f'lc_{model}_p{int(round(frac * 100)):02d}'
    if model.startswith('gnn'):
        from run_gnn import GRID, edge_index, train_one
        X = torch.tensor(D['E']); ei = edge_index(case, model.replace('gnn_sage_', ''))
    if model.startswith('label'):
        from run_label_propagation import BETAS, adjacency, spread
        S = adjacency(case, 'combined_k10', n)
    for s in D['splits'][first:last + 1]:
        f = s['fold']
        if fold_done(case, name, f):
            continue
        t0 = time.time()
        va, te = np.array(s['val']), np.array(s['test'])
        tr = subsample(np.array(s['train']), y, frac, n, 20261112 + 100 * f + int(round(frac * 100)))
        info = {'n_train': int(len(tr)), 'positives_train': int(y[tr].sum())}
        if model in ('tfidf_lr', 'tfidf_svm', 'specter2_lr'):
            from run_linear import fit_fold
            out = fit_fold(case, D, model, tr, va, te)
            payload = {'fold': f, 'model': name, 'fraction': frac, **info, **out}
            save_fold(case, name, f, payload)
            print(f'{case} {name} fold {f}: n_train {len(tr)} ({info["positives_train"]} relevant)  {time.time() - t0:.0f}s', flush=True)
            continue
        if model == 'sbert_lr':
            C, prob = fit_lr(D['E'], y, tr, va); info['C'] = float(C); probabilistic = True
        elif model == 'finetuned_sbert':
            from run_finetune_sbert import fit_predict
            from common import local_snapshot
            ep, hist, p_va, p_te = fit_predict(D, local_snapshot('sentence-transformers/all-MiniLM-L6-v2'), tr, va, te, f)
            prob = np.zeros(n); prob[va] = p_va; prob[te] = p_te
            info.update(best_epoch=ep, val_loss_by_epoch=hist); probabilistic = True
        elif model.startswith('gnn'):
            runs = [(h, p, lr) + train_one('sage', X, ei, y, torch.tensor(tr), torch.tensor(va), h, p, lr, 20261112 + f)
                    for h, p, lr in GRID]
            h, p, lr, vl, ep, prob = min(runs, key=lambda r: r[3])
            info.update(setting=[h, p, lr], best_epoch=ep); probabilistic = True
        else:
            Y = np.zeros((n, 2)); Y[tr, y[tr]] = 1; prior = y[tr].mean(); best = None
            for b in BETAS:
                F = spread(S, Y, b); tot = F.sum(1)
                sc = np.where(tot > 1e-12, F[:, 1] / np.maximum(tot, 1e-12), prior)
                ap = average_precision_score(y[va], sc[va])
                if best is None or ap > best[0] + 1e-12:
                    best = (ap, b, sc)
            info['beta'] = best[1]; prob = best[2]; probabilistic = False
        payload = {'fold': f, 'model': name, 'fraction': frac, 'probabilistic': probabilistic, **info,
                   'val_index': va.tolist(), 'y_val': y[va].tolist(), 'test_index': te.tolist(), 'y': y[te].tolist()}
        if probabilistic:
            ab = platt_fit(prob[va], y[va]); pc = platt_apply(prob[te], ab)
            payload.update(platt=ab, p_val_raw=prob[va].tolist(), p_raw=prob[te].tolist(), p_cal=pc.tolist(),
                           metrics_raw=evaluate(y[te], prob[te]), metrics_calibrated=evaluate(y[te], pc))
        else:
            payload.update(score_val=prob[va].tolist(), score=prob[te].tolist(), metrics=evaluate(y[te], prob[te], probabilistic=False))
        save_fold(case, name, f, payload)
        print(f'{case} {name} fold {f}: n_train {len(tr)} ({info["positives_train"]} relevant)  {time.time() - t0:.0f}s', flush=True)
    if all(fold_done(case, name, k) for k in range(25)):
        summarise(case, name)


def fold_metric(case, name, k):
    out = []
    for fp in sorted((RESULTS / case / name).glob('fold_*.json')):
        r = json.loads(fp.read_text())
        m = r['metrics_calibrated'] if (r['probabilistic'] and k == 'brier') else (r['metrics_raw'] if r['probabilistic'] else r['metrics'])
        out.append(m.get(k, np.nan))
    return np.array(out)


def summary(case):
    D = load_case(case); n = len(D['y']); n_test = len(D['splits'][0]['test'])
    pts = [(f, f'p{int(round(f * 100)):02d}') for f in FRACTIONS] + [(0.64, 'full')]
    name = lambda m, tag: m if tag == 'full' else f'lc_{m}_{tag}'
    rows = []
    for f, tag in pts:
        row = {'fraction': f}
        for m in MODELS:
            if len(list((RESULTS / case / name(m, tag)).glob('fold_*.json'))) < 25:
                continue
            for k in ['average_precision', 'wss_at_0.95', 'roc_auc', 'brier']:
                v = fold_metric(case, name(m, tag), k)
                row[f'{m}|{k}'] = (float(np.nanmean(v)), float(np.nanstd(v, ddof=1)))
        a, b = name('gnn_sage_combined_k10', tag), name('gnn_sage_none', tag)
        if all(len(list((RESULTS / case / x).glob('fold_*.json'))) == 25 for x in (a, b)):
            n_train = int(round(f * n))
            for k in ['average_precision', 'wss_at_0.95', 'brier']:
                d = fold_metric(case, a, k) - fold_metric(case, b, k); J = len(d)
                se = np.sqrt((1 / J + n_test / n_train) * d.var(ddof=1)); t = stats.t.ppf(.975, J - 1)
                row[f'delta_sage_minus_mlp|{k}'] = (float(d.mean()), float(d.mean() - t * se), float(d.mean() + t * se))
        rows.append(row)
    (RESULTS / f'learning_curve_{case}.json').write_text(json.dumps(rows, indent=1))
    for row in rows:
        print(f"-- {case} training fraction {row['fraction']:.2f}")
        for m in MODELS:
            if f'{m}|average_precision' in row:
                g = lambda k: f"{row[f'{m}|{k}'][0]:.3f}" if f'{m}|{k}' in row and not np.isnan(row[f'{m}|{k}'][0]) else '--'
                print(f'   {m:32s} AP {g("average_precision")}  WSS95 {g("wss_at_0.95")}  AUC {g("roc_auc")}  Brier {g("brier")}')
        for k in ['average_precision', 'wss_at_0.95', 'brier']:
            if f'delta_sage_minus_mlp|{k}' in row:
                m_, lo, hi = row[f'delta_sage_minus_mlp|{k}']
                print(f'   GraphSAGE - MLP  delta {k}: {m_:+.3f} [{lo:+.3f}, {hi:+.3f}]')


if __name__ == '__main__':
    case, what = sys.argv[1], sys.argv[2]
    if what == 'summary':
        summary(case)
    else:
        a = sys.argv[4:]
        run(case, what, float(sys.argv[3]), *(map(int, a) if a else ()))
