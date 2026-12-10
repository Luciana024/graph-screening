"""Core graph table: predictive information (label propagation, graph only) versus complementary
information (GraphSAGE with SBERT features minus the same model without edges).

Deltas are paired over the 25 folds (scores before calibration for AUC, AP and WSS; Brier after
Platt scaling), with 95% intervals from the corrected resampled t-test (Nadeau and Bengio).
Usage: python make_graph_table.py case1 [case2]
"""
import json, sys
import numpy as np
from scipy import stats
from common import RESULTS, load_case

GRAPHS = [('semantic_k10', 'SBERT semantic'), ('tfidf_k10', 'TF--IDF semantic'),
          ('citation', 'Direct citation'), ('bc3', 'Bibliographic coupling'), ('combined_k10', 'Citation + SBERT semantic')]
KEYS = [('roc_auc', 'raw'), ('average_precision', 'raw'), ('wss_at_0.95', 'raw'), ('brier', 'calibrated')]


def fold_values(case, model, key, variant):
    out = []
    for f in sorted((RESULTS / case / model).glob('fold_*.json')):
        r = json.loads(f.read_text())
        m = r.get(f'metrics_{variant}', r.get('metrics'))
        out.append(m[key])
    assert len(out) == 25, (case, model, len(out))
    return np.array(out)


def paired(case, a, b, key, variant, n_train, n_test):
    d = fold_values(case, a, key, variant) - fold_values(case, b, key, variant)
    se = np.sqrt((1 / len(d) + n_test / n_train) * d.var(ddof=1)); t = stats.t.ppf(.975, len(d) - 1)
    return d.mean(), d.mean() - t * se, d.mean() + t * se


def main(cases):
    lines = []
    for case in cases:
        D = load_case(case); n_train = len(D['splits'][0]['train']); n_test = len(D['splits'][0]['test'])
        print(f'## {case}')
        for g, label in GRAPHS:
            lp = f'label_propagation_{g}'
            lp_auc = fold_values(case, lp, 'roc_auc', 'raw').mean() if (RESULTS / case / lp).exists() else float('nan')
            cells = []
            for k, v in KEYS:
                m, lo, hi = paired(case, f'gnn_sage_{g}', 'gnn_sage_none', k, v, n_train, n_test)
                star = '*' if lo > 0 or hi < 0 else ''
                cells.append(f'{m:+.3f} [{lo:+.3f}, {hi:+.3f}]{star}')
            print(f'  {label:28s} LP AUC {lp_auc:.3f} | ' + ' | '.join(f'Δ{k} {c}' for (k, _), c in zip(KEYS, cells)))
            lines.append((case, label, lp_auc, cells))
    (RESULTS / 'graph_core_table.json').write_text(json.dumps(lines, indent=1))


if __name__ == '__main__':
    main(sys.argv[1:])
