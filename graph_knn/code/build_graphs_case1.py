"""Case Study 1 graphs for the second revision (Review comment 3).

Semantic edges: k nearest neighbours by cosine similarity of the frozen all-MiniLM-L6-v2
title+abstract embeddings, symmetrised by union (i-j kept if j is among i's k nearest
neighbours or i among j's). k = 10 is the main setting, fixed before any model was run;
k = 5 and 20 are for the sensitivity analysis. Citation edges: unchanged DOI rule
(an edge if the DOI of one candidate appears in the reference list of the other).
No labels are used to build any graph. Labels are used only for the descriptive
homophily statistics reported in Table 1.

Outputs (graph_knn/results/case1/):
  edges_<graph>.npy   unique undirected edges, int64 array of shape (m, 2), i < j
  graph_statistics.csv, table1_case1.tex
"""
import csv, json, re
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / 'data_v2/case1'
OUT = ROOT / 'graph_knn/results/case1'
KS = [5, 10, 20]
DOI = r'10\.\d{4,9}/[^\s;,)]+'


def knn_adjacency(E, k):
    S = E @ E.T
    np.fill_diagonal(S, -np.inf)
    nn = np.argsort(-S, axis=1, kind='stable')[:, :k]
    A = np.zeros(S.shape, bool)
    A[np.repeat(np.arange(len(E)), k), nn.ravel()] = True
    return A | A.T


def stats(A, y):
    n = len(y); A = A.copy(); np.fill_diagonal(A, False)
    deg = A.sum(1); m = int(np.triu(A, 1).sum()); iso = deg == 0
    same = (A[np.ix_(y == 1, y == 1)].sum() + A[np.ix_(y == 0, y == 0)].sum()) / 2
    h = same / m
    d1, d0 = deg[y == 1].sum(), deg[y == 0].sum()
    e = (d1 / (2 * m)) ** 2 + (d0 / (2 * m)) ** 2
    with np.errstate(invalid='ignore', divide='ignore'):
        share = A[:, y == 1].sum(1) / deg
    return {'edges': m, 'mean_degree': deg.mean(), 'median_degree': float(np.median(deg)),
            'isolated': int(iso.sum()), 'isolated_rel': int(iso[y == 1].sum()), 'isolated_irr': int(iso[y == 0].sum()),
            'h': h, 'e': e, 'r': (h - e) / (1 - e),
            'relnb_rel': float(np.nanmean(share[y == 1])), 'relnb_irr': float(np.nanmean(share[y == 0]))}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rows = json.loads((SOURCE / 'evaluation_datasets.json').read_text())['case1']
    E = np.load(SOURCE / 'case1_minilm_documents.npy').astype(np.float64)
    E /= np.linalg.norm(E, axis=1, keepdims=True)
    y = np.array([r['class'] for r in rows]); n = len(y)
    by = {r['doi']: i for i, r in enumerate(rows)}

    C = np.zeros((n, n), bool)
    for i, r in enumerate(rows):
        for ref in re.findall(DOI, r['CR']):
            j = by.get(ref.lower().strip())
            if j is not None and j != i:
                C[i, j] = C[j, i] = True
    meta = {'missing_doi': sum(not r['doi'] for r in rows),
            'missing_reflist': sum(not r['CR'].strip() for r in rows),
            'reflist_without_doi': sum(bool(r['CR'].strip()) and not re.search(DOI, r['CR']) for r in rows)}

    graphs = {'citation': C}
    for k in KS:
        S = knn_adjacency(E, k)
        graphs[f'semantic_k{k}'] = S
        graphs[f'combined_k{k}'] = S | C
    out = []
    for name, A in graphs.items():
        iu = np.argwhere(np.triu(A, 1)).astype(np.int64)
        np.save(OUT / f'edges_{name}.npy', iu)
        s = {'graph': name, **stats(A, y)}
        if name.startswith('combined'):
            S = graphs[name.replace('combined', 'semantic')]
            s['shared'] = int(np.triu(S & C, 1).sum()); s['citation_only_new'] = int(np.triu(C & ~S, 1).sum())
        out.append(s)
    keys = sorted({k for s in out for k in s}, key=lambda k: list(out[-1]).index(k) if k in out[-1] else 99)
    with (OUT / 'graph_statistics.csv').open('w', newline='', encoding='utf-8-sig') as f:
        w = csv.DictWriter(f, fieldnames=keys); w.writeheader(); w.writerows(out)
    (OUT / 'metadata.json').write_text(json.dumps({'n': n, 'relevant': int(y.sum()), **meta}, indent=2))
    for s in out:
        print(' | '.join(f'{k}={v:.3f}' if isinstance(v, float) else f'{k}={v}' for k, v in s.items()))
    print(meta, 'n', n, 'relevant', int(y.sum()))


if __name__ == '__main__':
    main()
