"""Sensitivity of the SBERT semantic ranking to the choice and number of seed papers (Figure S1).

Seeds and candidates use the main encoding (title + abstract, all-MiniLM-L6-v2, 256 tokens).
For each subset size: every single seed (size 1), and 20 distinct random subsets for 3, 5 and 10
seeds (random seed 20261112), plus the complete seed set. Within a subset, one centroid per
seed group present (case1: application domains; case2: direct / indirect; case3: one group);
score = maximum cosine similarity, min-max scaled over the candidates. Each subset is evaluated
on the 25 test folds; results are means across folds, then summarised across subsets.
Usage: python run_seed_sensitivity.py case1|case2|case3
"""
import csv, json, sys
import numpy as np
from common import ROOT, SYNERGY, RESULTS, load_case, evaluate, synergy_seeds

SIZES = [1, 3, 5, 10]


def seeds_and_groups(case):
    if case == 'case1':
        seeds = json.loads((ROOT / 'data_v2/case1/seeds.json').read_text())['case1']
        grp = {r['DI']: r['domain'] for r in csv.DictReader(open(
            ROOT / '_first_revision_archive/seed_direction_centroids/results/case1/seed_grouping_16.csv', encoding='utf-8-sig'))}
        S = np.load(ROOT / 'seed_tiab_ranking/results/case1/seed_embeddings.npy')
        return S, [grp[s['doi']] for s in seeds]
    S = np.load(SYNERGY[case]['split'] / f'{case}_minilm_seeds.npy')
    return S, [g for *_, g in synergy_seeds(case)]


def score(E, S, groups, idx):
    cents = []
    for g in sorted({groups[i] for i in idx}):
        c = S[[i for i in idx if groups[i] == g]].mean(0); cents.append(c / np.linalg.norm(c))
    raw = (E @ np.array(cents).T).max(1)
    return (raw - raw.min()) / (raw.max() - raw.min())


def main(case):
    D = load_case(case); y = D['y']; E = D['E'] / np.linalg.norm(D['E'], axis=1, keepdims=True)
    S, groups = seeds_and_groups(case); S = S / np.linalg.norm(S, axis=1, keepdims=True); ns = len(S)
    rng = np.random.default_rng(20261112); subsets = {}
    for k in SIZES:
        if k == 1:
            subsets[1] = [[i] for i in range(ns)]
        elif k < ns:
            seen = set()
            while len(seen) < 20:
                seen.add(tuple(sorted(rng.choice(ns, k, replace=False).tolist())))
            subsets[k] = [list(s) for s in sorted(seen)]
    subsets[ns] = [list(range(ns))]
    res = {}
    for k, subs in subsets.items():
        vals = []
        for idx in subs:
            sc = score(E, S, groups, idx)
            m = [evaluate(y[np.array(s['test'])], sc[np.array(s['test'])], probabilistic=False) for s in D['splits']]
            vals.append({key: float(np.mean([x[key] for x in m])) for key in ('roc_auc', 'average_precision', 'wss_at_0.95')})
        res[k] = {key: (float(np.mean([v[key] for v in vals])), float(np.std([v[key] for v in vals], ddof=1)) if len(vals) > 1 else 0.0,
                        float(np.min([v[key] for v in vals])), float(np.max([v[key] for v in vals])))
                  for key in vals[0]} | {'n_subsets': len(subs)}
        print(f'{case} seeds={k:2d} ({len(subs)} subsets): ' + '  '.join(f'{key}={res[k][key][0]:.3f}±{res[k][key][1]:.3f}'
                                                                        for key in ('roc_auc', 'average_precision', 'wss_at_0.95')))
    (RESULTS / case).mkdir(parents=True, exist_ok=True)
    (RESULTS / case / 'seed_sensitivity.json').write_text(json.dumps({'n_seeds': ns, 'results': {str(k): v for k, v in res.items()}}, indent=1))


if __name__ == '__main__':
    main(sys.argv[1])
