"""Graph-only baseline: label spreading (Zhou et al., 2004) from training labels, no text.

F = (1 - beta) (I - beta S)^-1 Y, with S = D^-1/2 A D^-1/2 on the undirected graph
(pairs linked by both edge types count twice, as in GraphSAGE aggregation). Y holds
one-hot training labels; validation and test nodes start at zero. Score = F_rel / (F_rel + F_irr);
nodes that receive no label mass get the training prevalence. beta in {0.5, 0.7, 0.9, 0.99}
is chosen by validation average precision. Output is a score (no probability metrics).
Usage: python run_label_propagation.py case1|case2 [graph ...]
"""
import sys
import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import cg
from sklearn.metrics import average_precision_score
from common import load_case, load_edges, evaluate, save_fold, fold_done, summarise

BETAS = [0.5, 0.7, 0.9, 0.99]
GRAPHS = ['citation', 'semantic_k10', 'combined_k10']


def adjacency(case, graph, n):
    if graph.startswith('combined'):
        e = np.vstack([load_edges(case, 'citation'), load_edges(case, graph.replace('combined', 'semantic'))])
    else:
        e = load_edges(case, graph)
    A = sp.coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(n, n)).tocsr()
    A = A + A.T  # duplicates (pairs in both edge types) are summed -> weight 2
    d = np.asarray(A.sum(1)).ravel(); dinv = np.where(d > 0, 1 / np.sqrt(np.maximum(d, 1e-12)), 0)
    return sp.diags(dinv) @ A @ sp.diags(dinv)


def spread(S, Y, beta):
    M = sp.identity(S.shape[0], format='csr') - beta * S
    F = np.column_stack([cg(M, Y[:, c], rtol=1e-8, maxiter=2000)[0] for c in range(2)]) * (1 - beta)
    return F


def run(case, graphs):
    D = load_case(case); y = D['y']; n = len(y)
    for graph in graphs:
        model = f'label_propagation_{graph}'
        S = adjacency(case, graph, n)
        for s in D['splits']:
            f = s['fold']
            if fold_done(case, model, f):
                continue
            tr, va, te = map(np.array, (s['train'], s['val'], s['test']))
            Y = np.zeros((n, 2)); Y[tr, y[tr]] = 1
            prior = y[tr].mean(); best = None
            for b in BETAS:
                F = spread(S, Y, b); tot = F.sum(1)
                score = np.where(tot > 1e-12, F[:, 1] / np.maximum(tot, 1e-12), prior)
                ap = average_precision_score(y[va], score[va])
                if best is None or ap > best[0] + 1e-12:
                    best = (ap, b, score)
            _, b, score = best
            save_fold(case, model, f, {'fold': f, 'model': model, 'graph': graph, 'beta': b, 'probabilistic': False,
                                       'val_index': va.tolist(), 'y_val': y[va].tolist(), 'score_val': score[va].tolist(),
                                       'test_index': te.tolist(), 'y': y[te].tolist(), 'score': score[te].tolist(),
                                       'no_label_mass_test': int(np.sum(np.isclose(score[te], prior))),
                                       'metrics': evaluate(y[te], score[te], probabilistic=False)})
        out = summarise(case, model)['metrics']
        print(f'== {case} {model}: ' + '  '.join(f'{k}={out[k][0]:.3f}±{out[k][1]:.3f}'
                                              for k in ['roc_auc', 'average_precision', 'wss_at_0.95', 'tnr_at_recall_0.95']))


if __name__ == '__main__':
    run(sys.argv[1], sys.argv[2:] or GRAPHS)
