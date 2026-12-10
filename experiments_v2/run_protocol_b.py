"""Protocol B (supplementary): seed papers join every training fold as fixed positive examples.

Everything else is identical to the main protocol (A): the same 25 folds; validation and test
sets contain candidate articles only, and seeds are never evaluated; C, hyperparameters,
checkpoints, Platt scaling and thresholds are chosen on the candidate validation fold.
Graphs are rebuilt over candidates + seeds with the main rules: citation edges (DOI in
Case Study 1, OpenAlex identifier in Case Studies 2 and 3), semantic edges by kNN (k = 10,
union) on the same SBERT vectors, and combined = citation list + semantic list (pairs linked by
both count twice). Seed texts and vectors use the same encoders as the candidates.
Models: SBERT+LR, TF-IDF+LR, TF-IDF+SVM (score), SPECTER2+LR, SBERT+MLP (GraphSAGE without
edges), GraphSAGE on citation-only, semantic-only and combined graphs.
Results: experiments_v2/results/<case>/protocolB_<model>/fold_XX.json (same format as protocol A).
Usage: python run_protocol_b.py case1|case2|case3 [model ...]
"""
import json, re, sys, time, warnings
from pathlib import Path
import numpy as np
import torch
from scipy.special import expit
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, log_loss
from sklearn.svm import LinearSVC
from common import (ROOT, SYNERGY, C_GRID, load_case, evaluate, platt_fit, platt_apply, save_fold, fold_done,
                    summarise, synergy_seeds)

warnings.filterwarnings('ignore')
sys.path.insert(0, str(ROOT / 'graph_knn/code'))
from build_graphs_case1 import knn_adjacency, DOI
MODELS = ['sbert_lr', 'tfidf_lr', 'tfidf_svm', 'specter2_lr', 'gnn_sage_none', 'gnn_sage_citation',
          'gnn_sage_semantic_k10', 'gnn_sage_combined_k10']
FEAT = Path(__file__).parent / 'features'


def seed_data(case, D):
    """Seed texts, SBERT vectors, SPECTER2 vectors and the citation matrix over candidates + seeds."""
    n = len(D['y'])
    if case == 'case1':
        rows = json.loads((ROOT / 'data_v2/case1/evaluation_datasets.json').read_text())['case1']
        seeds = json.loads((ROOT / 'data_v2/case1/seeds.json').read_text())['case1']
        stext = [(s['TI'] + ' ' + s['AB']).strip() for s in seeds]
        S = np.load(ROOT / 'seed_tiab_ranking/results/case1/seed_embeddings.npy').astype(np.float32)
        allrows = rows + seeds; by = {r['doi']: i for i, r in enumerate(allrows)}
        C = np.zeros((n + len(seeds),) * 2, bool)
        for i, r in enumerate(allrows):
            for ref in re.findall(DOI, r.get('CR', '')):
                j = by.get(ref.lower().strip())
                if j is not None and j != i:
                    C[i, j] = C[j, i] = True
    else:
        sd = synergy_seeds(case); stext = [(t + ' ' + a).strip() for _, t, a, _ in sd]
        S = np.load(SYNERGY[case]['split'] / f'{case}_minilm_seeds.npy').astype(np.float32)
        ids = D['ids'] + [x[0] for x in sd]; idx = {k: i for i, k in enumerate(ids)}
        C = np.zeros((len(ids),) * 2, bool)
        for line in open(SYNERGY[case]['records'].parent / 'references.jsonl', encoding='utf-8'):
            r = json.loads(line); a = idx.get(r['openalex_id'])
            if a is None:
                continue
            for b in r['referenced_works']:
                j = idx.get(b)
                if j is not None and j != a:
                    C[a, j] = C[j, a] = True
    # check: candidate-candidate citation edges identical to the main graph
    main = np.load(ROOT / f'graph_knn/results/{case}/edges_citation.npy'); M = np.zeros((n, n), bool)
    M[main[:, 0], main[:, 1]] = True; M |= M.T
    assert np.array_equal(C[:n, :n], M), 'candidate citation edges differ from the main graph'
    SP = np.load(FEAT / f'{case}_specter2_seeds.npy').astype(np.float32)
    assert len(stext) == len(S) == len(SP)
    return stext, S, SP, C


def run(case, models):
    D = load_case(case); y0 = D['y']; n = len(y0)
    stext, S, SP, C = seed_data(case, D); ns = len(stext)
    E = np.vstack([D['E'], S]); y = np.r_[y0, np.ones(ns, dtype=int)]; seeds = np.arange(n, n + ns)
    texts = D['texts'] + stext
    SPE = np.vstack([np.load(FEAT / f'{case}_specter2.npy').astype(np.float32), SP])
    F = E.astype(np.float64); F /= np.linalg.norm(F, axis=1, keepdims=True); A = knn_adjacency(F, 10)
    cp = np.argwhere(np.triu(C, 1)); sp = np.argwhere(np.triu(A, 1))
    graphs = {'none': np.empty((0, 2), int), 'citation': cp, 'semantic_k10': sp, 'combined_k10': np.vstack([cp, sp])}
    info = {'case': case, 'candidates': n, 'seeds': ns, 'citation_edges': len(cp), 'semantic_edges': len(sp),
            'edges_touching_seeds': int(np.triu(C | A, 1)[:, n:].sum() + np.triu(C | A, 1)[n:, :n].sum()),
            'seed_citation_edges': int(np.triu(C, 1)[:, n:].sum())}
    out = ROOT / 'experiments_v2/results' / case; out.mkdir(parents=True, exist_ok=True)
    (out / 'protocolB_info.json').write_text(json.dumps(info, indent=1)); print(info, flush=True)
    for model in models:
        name = 'protocolB_' + model
        if model.startswith('gnn'):
            from run_gnn import GRID, train_one
            g = graphs[model.replace('gnn_sage_', '')]
            ei = torch.tensor(np.ascontiguousarray(np.vstack([g, g[:, ::-1]]).T), dtype=torch.long)
            X = torch.tensor(E)
        for s in D['splits']:
            f = s['fold']
            if fold_done(case, name, f):
                continue
            t0 = time.time()
            tr = np.r_[s['train'], seeds]; va = np.array(s['val']); te = np.array(s['test'])
            extra = {'n_train': int(len(tr)), 'n_train_positive': int(y[tr].sum()), 'seeds_in_train': ns}
            if model in ('sbert_lr', 'specter2_lr', 'tfidf_lr', 'tfidf_svm'):
                if model.startswith('tfidf'):
                    vec = TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=30000, sublinear_tf=True)
                    Xtr = vec.fit_transform([texts[i] for i in tr]); Xva = vec.transform([texts[i] for i in va]); Xte = vec.transform([texts[i] for i in te])
                else:
                    Z = E if model == 'sbert_lr' else SPE; Xtr, Xva, Xte = Z[tr], Z[va], Z[te]
                best = None
                for Cc in C_GRID:
                    if model == 'tfidf_svm':
                        m = LinearSVC(C=Cc, max_iter=20000).fit(Xtr, y[tr]); v = -average_precision_score(y[va], m.decision_function(Xva))
                    else:
                        m = LogisticRegression(C=Cc, max_iter=5000).fit(Xtr, y[tr]); v = log_loss(y[va], m.predict_proba(Xva)[:, 1], labels=[0, 1])
                    if best is None or v < best[0] - 1e-12:
                        best = (v, float(Cc), m)
                _, Cc, m = best; extra['C'] = Cc
                if model == 'tfidf_svm':
                    pv, pt = expit(m.decision_function(Xva)), expit(m.decision_function(Xte))
                    save_fold(case, name, f, {'fold': f, 'model': name, 'probabilistic': False, **extra,
                                              'val_index': va.tolist(), 'y_val': y[va].tolist(), 'score_val': pv.tolist(),
                                              'test_index': te.tolist(), 'y': y[te].tolist(), 'score': pt.tolist(),
                                              'metrics': evaluate(y[te], pt, probabilistic=False)})
                    continue
                pv, pt = m.predict_proba(Xva)[:, 1], m.predict_proba(Xte)[:, 1]
            else:
                runs = [(h, p, lr) + train_one('sage', X, ei, y, torch.tensor(tr), torch.tensor(va), h, p, lr, 20261112 + f)
                        for h, p, lr in GRID]
                h, p, lr, vl, ep, prob = min(runs, key=lambda r: r[3])
                extra.update(setting=[h, p, lr], best_epoch=ep, val_log_loss=vl); pv, pt = prob[va], prob[te]
            ab = platt_fit(pv, y[va]); pc = platt_apply(pt, ab)
            save_fold(case, name, f, {'fold': f, 'model': name, 'probabilistic': True, **extra, 'platt': ab,
                                      'val_index': va.tolist(), 'y_val': y[va].tolist(), 'p_val_raw': pv.tolist(),
                                      'test_index': te.tolist(), 'y': y[te].tolist(), 'p_raw': pt.tolist(), 'p_cal': pc.tolist(),
                                      'metrics_raw': evaluate(y[te], pt), 'metrics_calibrated': evaluate(y[te], pc)})
            if model.startswith('gnn'):
                print(f'{case} {name} fold {f}: {time.time() - t0:.0f}s', flush=True)
        o = summarise(case, name); x = o.get('metrics_raw', o.get('metrics'))
        print(f'== {case} {name}: ' + '  '.join(f'{k}={x[k][0]:.3f}' for k in ['roc_auc', 'average_precision', 'wss_at_0.95', 'brier'] if k in x), flush=True)


if __name__ == '__main__':
    run(sys.argv[1], sys.argv[2:] or MODELS)
