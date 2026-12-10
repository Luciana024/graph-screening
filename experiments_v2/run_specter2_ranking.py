"""SPECTER2 semantic ranking: the SBERT seed-based ranking with SPECTER2 as the encoder.

Seeds and candidates: SPECTER2 (proximity adapter) CLS embeddings, L2-normalised. One centroid
per seed group (mean of unit seed vectors, renormalised); score = maximum cosine similarity to
the centroids, min-max scaled over the candidate pool. No labels are used. Score-based output.
Usage: python run_specter2_ranking.py case1|case2
"""
import json, sys
from pathlib import Path
import numpy as np
from common import load_case, evaluate, save_fold, fold_done, summarise

FEAT = Path(__file__).parent / 'features'


def main(case):
    D = load_case(case); y = D['y']
    E = np.load(FEAT / f'{case}_specter2.npy'); E /= np.linalg.norm(E, axis=1, keepdims=True)
    S = np.load(FEAT / f'{case}_specter2_seeds.npy'); S /= np.linalg.norm(S, axis=1, keepdims=True)
    groups = json.loads((FEAT / f'{case}_specter2_seeds.json').read_text())['groups']
    centres = []
    for g in sorted(set(groups)):
        c = S[[i for i, x in enumerate(groups) if x == g]].mean(0); centres.append(c / np.linalg.norm(c))
    raw = (E @ np.array(centres).T).max(1); score = (raw - raw.min()) / (raw.max() - raw.min())
    np.save(FEAT / f'{case}_specter2_ranking_scores.npy', score)
    model = 'specter2_seed_ranking'
    for s in D['splits']:
        va, te = np.array(s['val']), np.array(s['test'])
        if not fold_done(case, model, s['fold']):
            save_fold(case, model, s['fold'], {'fold': s['fold'], 'model': model, 'probabilistic': False,
                                               'val_index': va.tolist(), 'y_val': y[va].tolist(), 'score_val': score[va].tolist(),
                                               'test_index': te.tolist(), 'y': y[te].tolist(), 'score': score[te].tolist(),
                                               'metrics': evaluate(y[te], score[te], probabilistic=False)})
    out = summarise(case, model)['metrics']
    print(f'== {case} {model}: ' + '  '.join(f'{k}={out[k][0]:.3f}±{out[k][1]:.3f}'
                                          for k in ['roc_auc', 'average_precision', 'wss_at_0.95', 'tnr_at_recall_0.95']))


if __name__ == '__main__':
    main(sys.argv[1])
